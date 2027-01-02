import { test } from "node:test";
import assert from "node:assert/strict";
import { createServer } from "node:http";
import {
  chmodSync,
  existsSync,
  mkdtempSync,
  readdirSync,
  readFileSync,
  renameSync,
  rmSync,
  statSync,
  unlinkSync,
  utimesSync,
  writeFileSync,
} from "node:fs";
import os from "node:os";
import path from "node:path";
import { spawn } from "node:child_process";
import React, { Suspense, lazy } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { build as esbuild } from "esbuild";
import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { StdioClientTransport } from "@modelcontextprotocol/sdk/client/stdio.js";
import { chromium } from "playwright";
import {
  McpResourceCache,
  validateWorkbenchHtml,
  type McpResourceFsOps,
  type McpResourceIdentity,
} from "../src/server/mcp-resource-cache.js";
import {
  planDeepLinkPrefetch,
  prefetchForWorkbenchTarget,
  preloadChunksForTarget,
} from "../src/ui/chunk-prefetch.js";
import {
  claimBootstrapProjects,
  claimBootstrapSnapshot,
  peekBootstrapProjects,
  peekBootstrapSnapshot,
  primeWorkbenchBootstrap,
  resetWorkbenchBootstrap,
} from "../src/ui/workbench-bootstrap.js";
import {
  launchRequest,
  launchSequence,
  receiveLaunch,
  resetLaunchForTests,
} from "../src/ui/workbench-launch.js";
import { WorkbenchLoadingFallback } from "../src/ui/WorkbenchFallback.js";
import { studioVersionMarker } from "../src/shared/version.js";

function validWorkbenchHtml(tag: string) {
  return `<!doctype html><html lang="zh-CN"><head><title>${tag}</title></head><body><div id="root"></div><script type="module">console.log(${JSON.stringify(tag)});</script></body></html>`;
}

function makeDeferred<T = void>() {
  let resolve!: (value: T | PromiseLike<T>) => void;
  let reject!: (reason?: unknown) => void;
  const promise = new Promise<T>((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

test("D4 P1-5: McpResourceCache 命中内存缓存并在原子替换、同长覆写、权限拒绝及删除时立即失效", () => {
  const dir = mkdtempSync(path.join(os.tmpdir(), "studio-d4-cache-"));
  const filePath = path.join(dir, "index.html");
  try {
    const htmlV1 = validWorkbenchHtml("v1-alpha");
    const htmlV2 = validWorkbenchHtml("v2-bravo");
    const htmlV3 = validWorkbenchHtml("v3-gamma");
    assert.equal(Buffer.byteLength(htmlV1), Buffer.byteLength(htmlV2));
    assert.equal(Buffer.byteLength(htmlV2), Buffer.byteLength(htmlV3));

    writeFileSync(filePath, htmlV1, "utf8");
    const cache = new McpResourceCache(filePath);

    // 1. Cold miss loads file and computes SHA-256
    const first = cache.read();
    assert.equal(first.cacheHit, false);
    assert.equal(first.text, htmlV1);
    assert.equal(first.sha256.length, 64);
    assert.deepEqual(cache.stats(), {
      hits: 0,
      misses: 1,
      reloads: 0,
      currentSha256: first.sha256,
    });

    // 2. Repeated reads hit memory cache without reloading
    for (let i = 0; i < 10; i++) {
      const hit = cache.read();
      assert.equal(hit.cacheHit, true);
      assert.equal(hit.text, first.text);
      assert.equal(hit.sha256, first.sha256);
    }
    assert.equal(cache.stats().hits, 10);
    assert.equal(cache.stats().misses, 1);

    // 3. Hot-update via atomic rename (same byte length, new inode) invalidates immediately
    const staged = path.join(dir, "index.html.tmp");
    writeFileSync(staged, htmlV2, "utf8");
    renameSync(staged, filePath);

    const afterRename = cache.read();
    assert.equal(afterRename.cacheHit, false);
    assert.equal(afterRename.text, htmlV2);
    assert.notEqual(afterRename.sha256, first.sha256);
    assert.equal(cache.stats().reloads, 1);
    assert.equal(cache.read().cacheHit, true);

    // 4. Hot-update via in-place overwrite (same inode & same byte length) invalidates immediately
    writeFileSync(filePath, htmlV3, "utf8");
    const nextSec = Math.floor(Date.now() / 1000) + 5;
    utimesSync(filePath, nextSec, nextSec);

    const afterOverwrite = cache.read();
    assert.equal(afterOverwrite.cacheHit, false);
    assert.equal(afterOverwrite.text, htmlV3);
    assert.notEqual(afterOverwrite.sha256, afterRename.sha256);
    assert.equal(cache.stats().reloads, 2);

    // 5. EACCES permission denied clears cache and throws, then recovers after restoring permissions
    if (process.getuid?.() !== 0) {
      chmodSync(filePath, 0o000);
      try {
        assert.throws(() => cache.read(), /EACCES|permission denied/i);
        assert.equal(cache.stats().currentSha256, null);
      } finally {
        chmodSync(filePath, 0o644);
      }
      const recovered = cache.read();
      assert.equal(recovered.cacheHit, false);
      assert.equal(recovered.text, htmlV3);
      assert.equal(cache.read().cacheHit, true);
    }

    // 6. Missing file after deletion clears cache and throws (zero stale reads)
    unlinkSync(filePath);
    assert.throws(() => cache.read());
    assert.equal(cache.stats().currentSha256, null);
  } finally {
    try {
      chmodSync(filePath, 0o644);
    } catch {}
    rmSync(dir, { recursive: true, force: true });
  }
});

test("D4 P1-5: 并发双原子替换（A→B→C）绝不把旧内容绑定到新身份，且拒绝缓存 0 字节与半截 HTML", () => {
  // 1. Deterministic A -> B -> C double replacement during read
  const htmlA = validWorkbenchHtml("build-A");
  const htmlB = validWorkbenchHtml("build-B");
  const htmlC = validWorkbenchHtml("build-C");
  const versions = [
    {
      buf: Buffer.from(htmlA, "utf8"),
      id: {
        dev: 1n,
        ino: 101n,
        size: BigInt(Buffer.byteLength(htmlA)),
        mtimeNs: 1000n,
        ctimeNs: 1000n,
      },
    },
    {
      buf: Buffer.from(htmlB, "utf8"),
      id: {
        dev: 1n,
        ino: 102n,
        size: BigInt(Buffer.byteLength(htmlB)),
        mtimeNs: 2000n,
        ctimeNs: 2000n,
      },
    },
    {
      buf: Buffer.from(htmlC, "utf8"),
      id: {
        dev: 1n,
        ino: 103n,
        size: BigInt(Buffer.byteLength(htmlC)),
        mtimeNs: 3000n,
        ctimeNs: 3000n,
      },
    },
  ];
  let activeVersion = 0;
  let nextFd = 1;
  const openFds = new Map<number, { buf: Buffer; id: McpResourceIdentity }>();
  let readCalls = 0;
  const fsOps: McpResourceFsOps = {
    statPath: () => versions[activeVersion].id,
    openRead: () => {
      const fd = nextFd++;
      openFds.set(fd, versions[activeVersion]);
      return fd;
    },
    statFd: (fd) => openFds.get(fd)!.id,
    readFd: (fd) => {
      readCalls += 1;
      // Mid-read #1: path atomically flips A -> B
      if (readCalls === 1) activeVersion = 1;
      // Mid-read #2: path atomically flips B -> C (old bug bound B's bytes to C's identity!)
      if (readCalls === 2) activeVersion = 2;
      return openFds.get(fd)!.buf;
    },
    closeFd: (fd) => {
      openFds.delete(fd);
    },
  };

  const cache = new McpResourceCache("/virtual/dist/mcp/index.html", { fsOps });
  const result = cache.read();
  assert.equal(
    readCalls,
    3,
    "Must retry until path identity and fd identity match",
  );
  assert.equal(result.text, htmlC, "Must return C, never stale B bound to C");
  assert.equal(result.identity.ino, 103n);
  // Subsequent hit must ALSO return C (not B!)
  const hit = cache.read();
  assert.equal(hit.cacheHit, true);
  assert.equal(hit.text, htmlC);

  // 2. Unbounded churn exceeds maxReadAttempts -> clears cache & throws explicitly
  let churnIno = 200n;
  const churnOps: McpResourceFsOps = {
    statPath: () => ({
      dev: 1n,
      ino: churnIno,
      size: BigInt(Buffer.byteLength(htmlA)),
      mtimeNs: churnIno * 10n,
      ctimeNs: churnIno * 10n,
    }),
    openRead: () => 1,
    statFd: () => ({
      dev: 1n,
      ino: churnIno,
      size: BigInt(Buffer.byteLength(htmlA)),
      mtimeNs: churnIno * 10n,
      ctimeNs: churnIno * 10n,
    }),
    readFd: () => {
      churnIno += 1n;
      return Buffer.from(htmlA, "utf8");
    },
    closeFd: () => {},
  };
  const churnCache = new McpResourceCache("/virtual/churn.html", {
    maxReadAttempts: 3,
    fsOps: churnOps,
  });
  assert.throws(() => churnCache.read(), /并发替换/);
  assert.equal(churnCache.stats().currentSha256, null);

  // 3. Reject 0-byte and truncated HTML without poisoning cache
  const dir = mkdtempSync(path.join(os.tmpdir(), "studio-d4-trunc-"));
  const filePath = path.join(dir, "index.html");
  try {
    writeFileSync(filePath, htmlA, "utf8");
    const realCache = new McpResourceCache(filePath);
    assert.equal(realCache.read().text, htmlA);

    // Truncate to 0 bytes
    writeFileSync(filePath, "", "utf8");
    assert.throws(() => realCache.read(), /0 字节|为空/);
    assert.equal(realCache.stats().currentSha256, null);

    // Half-written HTML (still contains #root, cut off mid-script)
    const truncated =
      '<!doctype html><html lang="zh-CN"><head></head><body><div id="root"></div><script type="module">const a = 1;';
    assert.ok(validateWorkbenchHtml(truncated) !== null);
    writeFileSync(filePath, truncated, "utf8");
    assert.throws(() => realCache.read(), /截断|不完整|缺少闭合/);
    assert.equal(realCache.stats().currentSha256, null);

    // Mismatched trusted SHA-256 digest is also rejected
    writeFileSync(filePath, htmlB, "utf8");
    const digestCache = new McpResourceCache(filePath, {
      expectedSha256: () => "0".repeat(64),
    });
    assert.throws(() => digestCache.read(), /摘要不匹配/);
    assert.equal(digestCache.stats().currentSha256, null);

    // Recovery once valid HTML is written
    const recovered = realCache.read();
    assert.equal(recovered.cacheHit, false);
    assert.equal(recovered.text, htmlB);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('D4 P1-5 (Round 2): 真实构建 dist/mcp/index.html 仅删首个 <div id="root"></div> 时服务端连续拒收清槽、恢复后冷读再命中，绝不被内联脚本字面量冒充', () => {
  // 1. Inline script carrying a literal '<div id="root"></div>' and HTML comment in <body> must NOT pass
  const spoofedByScript =
    '<!doctype html><html lang="zh-CN"><head><title>spoof</title></head><body><!-- <div id="root"></div> --><script type="module">const x = "<div id=\\"root\\"></div>";</script></body></html>';
  assert.ok(
    validateWorkbenchHtml(spoofedByScript) !== null,
    "Script literal and HTML comment must never spoof a real <body> #root mount node",
  );

  // 2. Real built dist/mcp/index.html mutated with ONLY a single replace (never replaceAll!)
  assert.ok(
    existsSync("dist/mcp/index.html"),
    "dist/mcp/index.html must exist",
  );
  const realHtml = readFileSync("dist/mcp/index.html", "utf8");
  assert.equal(validateWorkbenchHtml(realHtml), null);

  const brokenHtml = realHtml.replace('<div id="root"></div>', "");
  assert.notEqual(
    brokenHtml,
    realHtml,
    "Single replace must remove the real <body> mount div",
  );
  assert.ok(
    validateWorkbenchHtml(brokenHtml) !== null,
    "Real built HTML missing <body> #root must fail validation even with inline script intact",
  );

  const dir = mkdtempSync(path.join(os.tmpdir(), "studio-d4-r2-noroot-"));
  const filePath = path.join(dir, "index.html");
  try {
    writeFileSync(filePath, realHtml, "utf8");
    const cache = new McpResourceCache(filePath);
    const warmCold = cache.read();
    assert.equal(warmCold.cacheHit, false);
    const warmHit = cache.read();
    assert.equal(warmHit.cacheHit, true);

    // Atomically swap in broken HTML (only first <div id="root"></div> removed)
    const brokenTmp = path.join(dir, "broken.tmp");
    writeFileSync(brokenTmp, brokenHtml, "utf8");
    renameSync(brokenTmp, filePath);

    // Both 1st and 2nd consecutive reads must throw and keep cache slot empty
    assert.throws(() => cache.read(), /#root|挂载容器/);
    assert.equal(cache.stats().currentSha256, null);
    assert.throws(() => cache.read(), /#root|挂载容器/);
    assert.equal(cache.stats().currentSha256, null);

    // Atomically restore valid HTML -> cold read succeeds, then next read hits cache
    const restoreTmp = path.join(dir, "restore.tmp");
    writeFileSync(restoreTmp, realHtml, "utf8");
    renameSync(restoreTmp, filePath);

    const restoredCold = cache.read();
    assert.equal(restoredCold.cacheHit, false);
    assert.equal(restoredCold.text, realHtml);
    const restoredHit = cache.read();
    assert.equal(restoredHit.cacheHit, true);
    assert.equal(restoredHit.sha256, warmCold.sha256);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test("D4: 深链接分包预取计划与延迟闸门真并行预加载验证", async () => {
  assert.deepEqual(planDeepLinkPrefetch({}), {
    workspace: false,
    characterWorkflow: false,
    resourceDialogs: false,
  });
  assert.deepEqual(planDeepLinkPrefetch({ projectId: "p1", nodeId: "n1" }), {
    workspace: true,
    characterWorkflow: false,
    resourceDialogs: false,
  });
  assert.deepEqual(
    planDeepLinkPrefetch({ projectId: "p1", runId: "run1", nodeKey: "rig" }),
    { workspace: true, characterWorkflow: true, resourceDialogs: false },
  );
  assert.deepEqual(planDeepLinkPrefetch({ projectId: "p1", taskId: "t1" }), {
    workspace: true,
    characterWorkflow: false,
    resourceDialogs: true,
  });

  // Deferred gates prove BOTH loaders start concurrently BEFORE either resolves!
  const wsGate = makeDeferred<void>();
  const charGate = makeDeferred<void>();
  const started: string[] = [];
  const preloadPromise = preloadChunksForTarget(
    { projectId: "p1", runId: "run1", nodeKey: "rig" },
    {
      workspace: () => {
        started.push("workspace");
        return wsGate.promise;
      },
      characterWorkflow: () => {
        started.push("characterWorkflow");
        return charGate.promise;
      },
      resourceDialogs: async () => {
        started.push("resourceDialogs");
      },
    },
  );
  // Both must have started synchronously before either gate resolves!
  assert.deepEqual(started, ["workspace", "characterWorkflow"]);
  let settled = false;
  void preloadPromise.then(() => {
    settled = true;
  });
  wsGate.resolve();
  await Promise.resolve();
  assert.equal(
    settled,
    false,
    "Must wait until characterWorkflow gate resolves too",
  );
  charGate.resolve();
  const plan = await preloadPromise;
  assert.equal(settled, true);
  assert.equal(plan.workspace, true);
  assert.equal(plan.characterWorkflow, true);

  // Fire-and-forget prefetch swallows loader rejection cleanly
  const failPlan = prefetchForWorkbenchTarget(
    { projectId: "p1", taskId: "t1" },
    {
      workspace: () => Promise.reject(new Error("mock network error")),
      characterWorkflow: () => Promise.resolve(),
      resourceDialogs: () => Promise.reject(new Error("mock dialog error")),
    },
  );
  assert.equal(failPlan.workspace, true);
  assert.equal(failPlan.resourceDialogs, true);
});

test("D4: 首屏引导缓存消费后立刻释放大快照引用，且 launchSequence 单调递增防旧握手覆写", () => {
  resetWorkbenchBootstrap();
  const fakeProject = {
    id: "p_boot",
    name: "引导项目",
    root: "/tmp/p_boot",
    engine: "godot" as const,
    collection: "",
    archived: false,
    available: true,
    updatedAt: "2026-12-31T00:00:00.000Z",
    createdAt: "2026-12-31T00:00:00.000Z",
  };
  const fakeSnapshot = {
    project: fakeProject,
    canvases: [],
    assets: [],
    runs: [],
    tasks: [],
    exports: [],
    reviews: [],
    events: [],
  } as unknown as Parameters<typeof primeWorkbenchBootstrap>[0]["snapshot"];

  primeWorkbenchBootstrap({ projects: [fakeProject], snapshot: fakeSnapshot });
  assert.equal(peekBootstrapProjects()?.length, 1);
  assert.equal(peekBootstrapSnapshot("p_boot")?.project.id, "p_boot");

  // Claim consumes AND releases retained references immediately
  assert.equal(claimBootstrapProjects(), true);
  assert.equal(claimBootstrapProjects(), false);
  assert.equal(peekBootstrapProjects(), undefined);

  assert.equal(claimBootstrapSnapshot("p_boot"), true);
  assert.equal(claimBootstrapSnapshot("p_boot"), false);
  assert.equal(peekBootstrapSnapshot("p_boot"), undefined);
  resetWorkbenchBootstrap();

  // P1-6 launchSequence monotonic counter
  resetLaunchForTests({ projectId: "projA", view: "canvas" });
  const seqBefore = launchSequence();
  assert.equal(launchRequest().projectId, "projA");
  assert.equal(
    receiveLaunch({ projectId: "projB", view: "character", runId: "runB" }),
    true,
  );
  assert.ok(
    launchSequence() > seqBefore,
    "New host navigation must advance launchSequence",
  );
  assert.equal(launchRequest().projectId, "projB");
  assert.equal(launchRequest().view, "character");
  resetLaunchForTests({});
});

test("D4: 按需懒加载占位与回退渲染安全可用", () => {
  const fallbackHtml = renderToStaticMarkup(
    React.createElement(WorkbenchLoadingFallback, {
      label: "正在加载角色工作流…",
    }),
  );
  assert.match(fallbackHtml, /workbench-lazy-fallback/);
  assert.match(fallbackHtml, /正在加载角色工作流…/);

  const PendingLazy = lazy(
    () => new Promise<{ default: React.ComponentType }>(() => {}),
  );
  const suspenseHtml = renderToStaticMarkup(
    React.createElement(
      Suspense,
      {
        fallback: React.createElement(WorkbenchLoadingFallback, {
          label: "正在打开项目工作台…",
        }),
      },
      React.createElement(PendingLazy),
    ),
  );
  assert.match(suspenseHtml, /workbench-lazy-fallback/);
  assert.match(suspenseHtml, /正在打开项目工作台…/);
});

test("D4: 源码入口边界、HTTP 首取 JS 体积守门（≥20% 降幅）与 MCP 离线单文件契约", () => {
  const appSrc = readFileSync("src/ui/App.tsx", "utf8");
  assert.doesNotMatch(
    appSrc,
    /import\s+.*from\s+["']\.\/CharacterWorkflowPage["']/,
    "App.tsx must not statically import CharacterWorkflowPage",
  );
  assert.doesNotMatch(
    appSrc,
    /import\s+.*from\s+["']\.\/Workspace["']/,
    "App.tsx must not statically import Workspace",
  );
  assert.doesNotMatch(
    appSrc,
    /import\s+.*from\s+["']@xyflow\/react["']/,
    "App.tsx must not statically import @xyflow/react",
  );

  assert.ok(
    existsSync("dist/mcp/index.html"),
    "dist/mcp/index.html should exist",
  );
  const mcpHtml = readFileSync("dist/mcp/index.html", "utf8");
  assert.equal(
    validateWorkbenchHtml(mcpHtml),
    null,
    "Built MCP HTML must pass integrity check",
  );
  assert.ok(
    mcpHtml.includes(studioVersionMarker),
    "MCP single-file HTML must contain studioVersionMarker",
  );
  assert.ok(
    mcpHtml.includes("workbench-boot-shell"),
    "MCP single-file HTML must include lightweight boot loading feedback",
  );
  assert.doesNotMatch(mcpHtml, /<script[^>]+src=/i);
  assert.doesNotMatch(mcpHtml, /<link[^>]+rel=["']stylesheet["']/i);

  if (existsSync("dist/ui/index.html")) {
    const httpIndex = readFileSync("dist/ui/index.html", "utf8");
    const assetsDir = "dist/ui/assets";
    const assetFiles = readdirSync(assetsDir);

    let initialJsBytes = 0;
    let entryContainsMarker = false;
    const initialJsFiles: string[] = [];
    for (const file of assetFiles) {
      if (!file.endsWith(".js")) continue;
      const escaped = file.replace(/\./g, "\\.");
      const referenced =
        new RegExp(`<script[^>]*${escaped}`).test(httpIndex) ||
        new RegExp(`modulepreload[^>]*${escaped}`).test(httpIndex);
      if (referenced) {
        const abs = path.join(assetsDir, file);
        initialJsBytes += statSync(abs).size;
        initialJsFiles.push(file);
        if (readFileSync(abs, "utf8").includes(studioVersionMarker)) {
          entryContainsMarker = true;
        }
      }
    }

    assert.ok(
      initialJsFiles.length > 0,
      "HTTP index.html must reference entry JS",
    );
    assert.ok(
      entryContainsMarker,
      "HTTP entry JS must preserve studioVersionMarker for check-distribution",
    );

    const BASELINE_INITIAL_JS = 827_772;
    const MAX_ALLOWED_INITIAL_JS = Math.floor(BASELINE_INITIAL_JS * 0.8);
    assert.ok(
      initialJsBytes <= MAX_ALLOWED_INITIAL_JS,
      `HTTP initial JS (${initialJsBytes} B) exceeded >=20% reduction gate (${MAX_ALLOWED_INITIAL_JS} B vs baseline ${BASELINE_INITIAL_JS} B)`,
    );
    assert.ok(assetFiles.some((f) => /^Workspace-.*\.js$/.test(f)));
    assert.ok(assetFiles.some((f) => /^CharacterWorkflowPage-.*\.js$/.test(f)));
    assert.ok(assetFiles.some((f) => /^MarkdownContent-.*\.js$/.test(f)));
  }
});

test(
  "D4 Round 1 真实浏览器回归：P1-1 菜单视口/键盘、P1-2 切画布取消、P1-3 分包 404 恢复、P1-4 冷进角色页保草稿、P1-6 晚到 studio_open 不覆写新导航",
  {
    skip:
      !existsSync("dist/ui/index.html") || !existsSync("dist/mcp/index.html"),
  },
  async () => {
    const dir = mkdtempSync(path.join(os.tmpdir(), "studio-d4-r1-browser-"));
    let httpProc: ReturnType<typeof spawn> | undefined;
    let mcpClient: Client | undefined;
    let browser: Awaited<ReturnType<typeof chromium.launch>> | undefined;
    let hostServer: ReturnType<typeof createServer> | undefined;
    try {
      const probe = createServer();
      await new Promise<void>((r) => probe.listen(0, "127.0.0.1", r));
      const port = (probe.address() as { port: number }).port;
      await new Promise<void>((r) => probe.close(() => r()));
      const origin = `http://127.0.0.1:${port}`;
      const env = {
        ...process.env,
        STUDIO_HOME: path.join(dir, "registry"),
        PORT: String(port),
      };

      httpProc = spawn(
        process.execPath,
        ["node_modules/tsx/dist/cli.mjs", "src/server/http.ts", "--production"],
        { env, stdio: "pipe" },
      );
      await new Promise<void>((resolve, reject) => {
        const proc = httpProc!;
        let stdoutBuf = "";
        const cleanup = () => {
          clearTimeout(timer);
          proc.stdout?.off("data", onData);
          proc.off("exit", onExit);
          proc.off("error", onError);
        };
        const timer = setTimeout(() => {
          cleanup();
          reject(new Error("HTTP startup timeout"));
        }, 15000);
        timer.unref?.();
        const onData = (d: Buffer) => {
          stdoutBuf += String(d);
          if (stdoutBuf.includes("Open Game Studio →")) {
            cleanup();
            resolve();
          }
        };
        const onExit = (code: number | null, signal: NodeJS.Signals | null) => {
          cleanup();
          reject(new Error(`HTTP exited ${code ?? signal}`));
        };
        const onError = (err: Error) => {
          cleanup();
          reject(err);
        };
        proc.stdout?.on("data", onData);
        proc.once("exit", onExit);
        proc.once("error", onError);
      });

      mcpClient = new Client({ name: "d4-r1-test", version: "1.0.0" });
      await mcpClient.connect(
        new StdioClientTransport({
          command: process.execPath,
          args: ["node_modules/tsx/dist/cli.mjs", "src/server/mcp.ts"],
          env,
          stderr: "pipe",
        }),
      );

      browser = await chromium.launch({ headless: true });
      // Seed Project A (with 2 canvases) and Project B (with a character workflow run)
      const callToolResult = async <T = Record<string, unknown>>(
        name: string,
        args: Record<string, unknown>,
      ): Promise<T> =>
        (
          (await mcpClient!.callTool({ name, arguments: args }))
            .structuredContent as { result: T }
        ).result;
      const projA = await callToolResult<{ id: string }>("project_manage", {
        action: "create",
        name: "项目甲A",
        root: path.join(dir, "projA"),
      });
      const canvasB = await callToolResult<{ id: string }>("canvas_manage", {
        projectId: projA.id,
        action: "create",
        name: "画布乙B",
      });
      const projB = await callToolResult<{ id: string }>("project_manage", {
        action: "create",
        name: "项目乙B",
        root: path.join(dir, "projB"),
      });
      const runB = await callToolResult<{
        id: string;
        dag: Array<{ key: string; stageGroup: string }>;
      }>("studio_ui_request", {
        path: `/api/projects/${projB.id}/character-workflow/create`,
        method: "POST",
        body: { characterName: "目标角色乙" },
      });
      const openB = await callToolResult<{ nodeKey: string }>("studio_open", {
        projectId: projB.id,
        runId: runB.id,
        nodeKey: runB.dag.find((n) => n.stageGroup === "rig")!.key,
      });

      // === P1-1: ResourceMenu in viewport, fixed, auto-focused, ArrowDown works, wide dialog class ===
      {
        const ctx = await browser.newContext({
          locale: "zh-CN",
          viewport: { width: 1440, height: 960 },
        });
        const page = await ctx.newPage();
        await page.goto(`${origin}/?projectId=${projA.id}&view=canvas`);
        await page.locator(".workspace").waitFor();
        await page
          .getByRole("button", { name: "添加资源", exact: true })
          .click();
        const menu = page.getByRole("menu", { name: "添加资源", exact: true });
        await menu.waitFor();
        const geom = await menu.evaluate((el) => {
          const st = getComputedStyle(el);
          const mr = el.getBoundingClientRect();
          const first = el.querySelector('button[role="menuitem"]');
          const fr = first?.getBoundingClientRect();
          return {
            className: el.className,
            position: st.position,
            top: mr.top,
            bottom: mr.bottom,
            left: mr.left,
            right: mr.right,
            firstTop: fr?.top ?? -1,
            firstBottom: fr?.bottom ?? 99999,
            firstFocused: document.activeElement === first,
            iw: window.innerWidth,
            ih: window.innerHeight,
          };
        });
        assert.equal(geom.className, "resource-add-menu");
        assert.equal(geom.position, "fixed");
        assert.ok(geom.top >= 0 && geom.bottom <= geom.ih + 1);
        assert.ok(geom.left >= 0 && geom.right <= geom.iw + 1);
        assert.ok(geom.firstTop >= 0 && geom.firstBottom <= geom.ih + 1);
        assert.equal(geom.firstFocused, true);
        await page.keyboard.press("ArrowDown");
        const secondFocused = await menu.evaluate((el) => {
          const items = el.querySelectorAll('button[role="menuitem"]');
          return document.activeElement === items[1];
        });
        assert.equal(secondFocused, true);
        // Open DocumentEditor, verify wide dialog class, and verify unmount explicitly calls dialog.close()
        await page.keyboard.press("ArrowUp");
        await menu
          .getByRole("menuitem", { name: /文档\s*编写 Markdown/ })
          .click();
        const docDialog = page.getByRole("dialog", {
          name: "新建文档",
          exact: true,
        });
        await docDialog.waitFor();
        assert.match(
          (await docDialog.getAttribute("class")) || "",
          /resource-dialog-wide/,
        );
        await docDialog.evaluate((el) => {
          const dialogEl = el as HTMLDialogElement;
          const w = window as unknown as {
            __dialogCloseCalls: number;
            __closedDialogRef: HTMLDialogElement;
          };
          w.__dialogCloseCalls = 0;
          const origClose = dialogEl.close.bind(dialogEl);
          dialogEl.close = () => {
            w.__dialogCloseCalls += 1;
            origClose();
          };
          w.__closedDialogRef = dialogEl;
        });
        await docDialog
          .getByRole("button", { name: "取消", exact: true })
          .click();
        assert.equal(await docDialog.count(), 0);
        const closeState = await page.evaluate(() => {
          const w = window as unknown as {
            __dialogCloseCalls: number;
            __closedDialogRef?: HTMLDialogElement;
          };
          return {
            calls: w.__dialogCloseCalls,
            open: w.__closedDialogRef?.open,
          };
        });
        assert.equal(
          closeState.calls,
          1,
          "ResourceDialog cleanup must explicitly invoke dialog.close()",
        );
        assert.equal(closeState.open, false);
        await ctx.close();
      }

      // === P1-2: Switching canvas while ResourceDialogs chunk is delayed cancels pending action ===
      {
        const ctx = await browser.newContext({
          locale: "zh-CN",
          viewport: { width: 1440, height: 960 },
        });
        const page = await ctx.newPage();
        await page.route("**/assets/ResourceDialogs-*.js", async (route) => {
          await new Promise((r) => setTimeout(r, 900));
          await route.continue();
        });
        await page.goto(`${origin}/?projectId=${projA.id}&view=canvas`);
        await page.locator(".workspace").waitFor();
        await page
          .getByRole("button", { name: "添加资源", exact: true })
          .click();
        await page
          .getByRole("menu", { name: "添加资源", exact: true })
          .getByRole("menuitem", { name: /文档\s*编写 Markdown/ })
          .click();
        // Cancelable loading modal appears immediately while chunk is in flight
        const loadingDialog = page.getByRole("dialog", {
          name: "正在加载…",
          exact: true,
        });
        await loadingDialog.waitFor();
        await loadingDialog
          .getByRole("button", { name: "取消", exact: true })
          .click();
        assert.equal(await loadingDialog.count(), 0);

        // Now trigger again and switch canvas BEFORE the delayed chunk resolves
        await page
          .getByRole("button", { name: "添加资源", exact: true })
          .click();
        await page
          .getByRole("menu", { name: "添加资源", exact: true })
          .getByRole("menuitem", { name: /文档\s*编写 Markdown/ })
          .click();
        await loadingDialog.waitFor();
        // Switch canvas programmatically via select (simulating clicking sidebar canvas link)
        await page.evaluate((targetCanvasId) => {
          const select = document.querySelector<HTMLSelectElement>(
            'select[aria-label="切换画布"]',
          );
          if (!select) throw new Error("missing canvas selector");
          const nativeSetter = Object.getOwnPropertyDescriptor(
            HTMLSelectElement.prototype,
            "value",
          )!.set!;
          nativeSetter.call(select, targetCanvasId);
          select.dispatchEvent(new Event("change", { bubbles: true }));
        }, canvasB.id);
        await page.waitForTimeout(1100);
        // Must NOT open DocumentEditor on Canvas B!
        assert.equal(
          await page
            .getByRole("dialog", { name: "新建文档", exact: true })
            .count(),
          0,
          "Delayed document dialog from Canvas A must be cancelled on switching to Canvas B",
        );
        const snapAfter = (await (
          await fetch(`${origin}/api/projects/${projA.id}`)
        ).json()) as { canvases: Array<{ id: string; nodes: unknown[] }> };
        assert.equal(
          snapAfter.canvases.find((c) => c.id === canvasB.id)!.nodes.length,
          0,
        );
        await ctx.close();
      }

      // === P1-3: Workspace-*.js and CharacterWorkflowPage-*.js 404 show recoverable UI & retry ===
      {
        // Case A: Workspace-*.js 404 -> #root preserved + recoverable -> retry succeeds
        const ctxA = await browser.newContext({
          locale: "zh-CN",
          viewport: { width: 1440, height: 960 },
        });
        const pageA = await ctxA.newPage();
        let failWorkspace = true;
        await pageA.route(/\/assets\/Workspace-[^/?]+\.js/, async (route) => {
          if (failWorkspace) {
            await route.fulfill({ status: 404, body: "Not Found" });
          } else {
            await route.continue();
          }
        });
        await pageA.goto(`${origin}/?projectId=${projA.id}`);
        await pageA
          .locator(".workbench-chunk-error")
          .waitFor({ timeout: 10000 });
        assert.ok(
          (await pageA.locator("#root > *").count()) > 0,
          "#root must NOT unmount to blank page on Workspace chunk 404",
        );
        assert.ok(
          await pageA
            .getByRole("button", { name: "返回项目列表", exact: true })
            .isVisible(),
        );
        assert.ok(
          await pageA
            .getByRole("button", { name: "刷新页面", exact: true })
            .isVisible(),
        );
        failWorkspace = false;
        await pageA
          .getByRole("button", { name: "重试加载", exact: true })
          .click();
        await pageA.locator(".workspace").waitFor({ timeout: 10000 });
        await ctxA.close();

        // Case B: CharacterWorkflowPage-*.js 404 -> Workspace stays intact + local ErrorBoundary -> retry succeeds
        const ctxB = await browser.newContext({
          locale: "zh-CN",
          viewport: { width: 1440, height: 960 },
        });
        const pageB = await ctxB.newPage();
        let failChar = true;
        await pageB.route(
          /\/assets\/CharacterWorkflowPage-[^/?]+\.js/,
          async (route) => {
            if (failChar) {
              await route.fulfill({ status: 404, body: "Not Found" });
            } else {
              await route.continue();
            }
          },
        );
        await pageB.goto(`${origin}/?projectId=${projB.id}&view=character`);
        await pageB.locator(".workspace").waitFor({ timeout: 10000 });
        await pageB
          .locator(".workbench-chunk-error")
          .waitFor({ timeout: 10000 });
        assert.ok((await pageB.locator("#root > *").count()) > 0);
        failChar = false;
        await pageB
          .getByRole("button", { name: "重试加载", exact: true })
          .click();
        await pageB
          .getByRole("combobox", { name: "切换角色工作流运行" })
          .waitFor({ timeout: 10000 });
        await ctxB.close();
      }

      // === P1-4: Cold load CharacterWorkflowPage -> draft preserved across theme toggle re-render ===
      {
        const ctx = await browser.newContext({
          locale: "zh-CN",
          viewport: { width: 1440, height: 960 },
        });
        const page = await ctx.newPage();
        let charakuruRequests = 0;
        page.on("request", (req) => {
          if (req.url().includes("/api/charakuru/local-projects")) {
            charakuruRequests += 1;
          }
        });
        await page.route(
          "**/assets/CharacterWorkflowPage-*.js",
          async (route) => {
            await new Promise((r) => setTimeout(r, 450));
            await route.continue();
          },
        );
        await page.goto(`${origin}/?projectId=${projB.id}&view=canvas`);
        await page.locator(".workspace").waitFor();
        await page
          .getByRole("button", { name: "角色工作流", exact: true })
          .click();
        await page
          .getByRole("button", { name: "新建角色", exact: true })
          .waitFor({ timeout: 10000 });
        await page
          .getByRole("button", { name: "新建角色", exact: true })
          .click();
        const nameInput = page
          .locator("input[placeholder*='巡林者'], input[placeholder*='角色']")
          .first();
        await nameInput.waitFor();
        await nameInput.fill("MY DRAFT");
        const countBeforeTheme = charakuruRequests;

        // Toggle theme -> triggers App -> Workspace parent re-render!
        await page
          .getByRole("button", { name: "切换主题", exact: true })
          .click();
        await page.waitForTimeout(200);
        assert.equal(
          await nameInput.count(),
          1,
          "Draft form must NOT unmount on parent re-render",
        );
        assert.equal(
          await nameInput.inputValue(),
          "MY DRAFT",
          "Unsaved draft text must survive parent re-render",
        );
        assert.equal(
          charakuruRequests,
          countBeforeTheme,
          "CharacterWorkflowPage must NOT re-mount and re-fetch local-projects",
        );
        await ctx.close();
      }

      // === P1-6: Delayed studio_open for Project A must NOT overwrite newer host navigation to Project B ===
      {
        const resource = await mcpClient!.readResource({
          uri: "ui://game-studio/workbench",
        });
        const savedLaunchScript = `<script type="application/json" id="studio-launch">${JSON.stringify({ projectId: projA.id, view: "canvas" })}</script>`;
        const htmlWithSavedA = (
          resource.contents[0] as { text: string }
        ).text.replace("</head>", `${savedLaunchScript}</head>`);
        const hostBuild = await esbuild({
          stdin: {
            contents: `
import { AppBridge, PostMessageTransport } from "@modelcontextprotocol/ext-apps/app-bridge";
const iframe = document.querySelector("iframe");
const bridge = new AppBridge(
  null,
  { name: "race-host", version: "1.0.0" },
  { serverTools: {}, serverResources: {}, downloadFile: {}, updateModelContext: { text: {} }, message: { text: {} } },
  { hostContext: { theme: "dark", displayMode: "fullscreen" } }
);
window.__sendLaunchB = async (args, result) => {
  await bridge.sendToolInput({ arguments: args });
  await bridge.sendToolResult({ content: [], structuredContent: { result } });
};
bridge.oncalltool = async (args) => (await fetch("/tool", { method: "POST", body: JSON.stringify(args) })).json();
bridge.onreadresource = async (args) => (await fetch("/read-resource", { method: "POST", body: JSON.stringify(args) })).json();
await bridge.connect(new PostMessageTransport(iframe.contentWindow, iframe.contentWindow));
iframe.srcdoc = await (await fetch("/resource")).text();
`,
            resolveDir: process.cwd(),
          },
          bundle: true,
          write: false,
          format: "esm",
          minify: true,
        });
        const csp = `default-src 'none'; script-src 'unsafe-inline' blob:; style-src 'unsafe-inline'; img-src blob: data:; font-src data:; connect-src blob: ${origin}; media-src blob:; worker-src blob:`;
        const polledProjectIds: string[] = [];
        const realMcpHtml = readFileSync("dist/mcp/index.html", "utf8");
        const brokenReloadHtml = realMcpHtml.replace(
          '<div id="root"></div>',
          "",
        );
        let reloadReadCount = 0;
        let releaseOpenA!: () => void;
        const openAStarted = makeDeferred<void>();
        const openAGate = new Promise<void>((res) => {
          releaseOpenA = res;
        });

        hostServer = createServer(async (req, res) => {
          try {
            if (req.url === "/resource") {
              res.setHeader("Content-Type", "text/html");
              res.end(
                htmlWithSavedA.replace(
                  "<head>",
                  `<head><meta http-equiv="Content-Security-Policy" content="${csp}">`,
                ),
              );
            } else if (req.url === "/read-resource") {
              reloadReadCount += 1;
              res.setHeader("Content-Type", "application/json");
              // Return real built dist/mcp/index.html with ONLY the first <body> #root removed
              res.end(
                JSON.stringify({
                  contents: [
                    {
                      uri: "ui://game-studio/workbench",
                      mimeType: "text/html;profile=mcp-app",
                      text: brokenReloadHtml,
                    },
                  ],
                }),
              );
            } else if (req.url === "/tool") {
              let body = "";
              for await (const chunk of req) body += chunk;
              const args = JSON.parse(body);
              const reqPath: string = args.arguments?.path || "";
              const pollMatch = reqPath.match(
                /^\/api\/projects\/([\w-]+)\/(change-version|delta)/,
              );
              if (pollMatch) polledProjectIds.push(pollMatch[1]);
              if (
                reqPath === "/api/tools/studio_open" &&
                args.arguments?.body?.projectId === projA.id
              ) {
                openAStarted.resolve();
                await openAGate;
              }
              res.setHeader("Content-Type", "application/json");
              res.end(JSON.stringify(await mcpClient!.callTool(args)));
            } else {
              res.setHeader("Content-Type", "text/html");
              res.end(
                `<html><body style="margin:0"><iframe title="race-app" sandbox="allow-scripts allow-downloads" style="width:100%;height:100vh;border:0"></iframe><script type="module">${hostBuild.outputFiles[0].text.replaceAll("</script", "<\\/script")}</script></body></html>`,
              );
            }
          } catch (err) {
            res.statusCode = 500;
            res.end(JSON.stringify({ error: String(err) }));
          }
        });
        await new Promise<void>((r) => hostServer!.listen(0, "127.0.0.1", r));
        const hostOrigin = `http://127.0.0.1:${(hostServer.address() as { port: number }).port}`;

        const ctx = await browser.newContext({
          locale: "zh-CN",
          viewport: { width: 1440, height: 960 },
        });
        const page = await ctx.newPage();
        const mcpPageErrors: string[] = [];
        page.on("pageerror", (err) => mcpPageErrors.push(err.message));
        await page.goto(`${hostOrigin}/`);
        // Wait until iframe has started studio_open for Project A
        await openAStarted.promise;
        // While A's studio_open is blocked, host navigates to Project B's character workflow
        await page.evaluate(
          ({ args, result }) =>
            (
              window as unknown as {
                __sendLaunchB: (a: unknown, r: unknown) => void;
              }
            ).__sendLaunchB(args, result),
          {
            args: {
              projectId: projB.id,
              runId: runB.id,
              nodeKey: openB.nodeKey,
            },
            result: openB,
          },
        );
        await page.waitForTimeout(150);
        // Now release stale Project A studio_open response
        releaseOpenA();

        const ui = page.frameLocator("iframe");
        await ui
          .locator(
            `[data-workflow-node="${openB.nodeKey}"][aria-current="step"]`,
          )
          .waitFor({ timeout: 10000 });
        await page.waitForTimeout(1200);
        // Confirm UI stayed on Project B character view and never reverted to Project A
        assert.equal(
          await ui.locator(".breadcrumb-project").textContent(),
          "项目乙B",
          "Stale studio_open for Project A must never overwrite Project B",
        );
        assert.ok(
          polledProjectIds.every((id) => id === projB.id),
          `Live sync must only poll Project B, saw: ${JSON.stringify(polledProjectIds)}`,
        );

        // Round 2 P1-5 client check: clicking reload when resource is real HTML missing <body> #root
        // must reject before Blob navigation and keep the existing workbench fully usable!
        const reloadBtn = ui.getByRole("button", { name: /重新加载工作台/ });
        await reloadBtn.click();
        await ui
          .getByRole("alert")
          .filter({ hasText: "重新加载失败" })
          .waitFor({ timeout: 10000 });
        assert.equal(reloadReadCount, 1);
        assert.deepEqual(
          mcpPageErrors,
          [],
          "Rejected broken reload must produce 0 page errors",
        );
        assert.ok(
          (await ui.locator("#root > *").count()) > 0,
          "Existing workbench #root must remain mounted after rejecting broken reload HTML",
        );
        assert.equal(
          await ui.locator(".breadcrumb-project").textContent(),
          "项目乙B",
        );
        assert.equal(await reloadBtn.isEnabled(), true);
        await ctx.close();
      }
    } finally {
      await browser?.close().catch(() => {});
      if (hostServer) {
        hostServer.closeAllConnections?.();
        await new Promise<void>((r) => hostServer!.close(() => r()));
      }
      await mcpClient?.close().catch(() => {});
      if (
        httpProc &&
        httpProc.exitCode === null &&
        httpProc.signalCode === null
      ) {
        const proc = httpProc;
        await new Promise<void>((resolve) => {
          const finish = () => {
            clearTimeout(timer);
            resolve();
          };
          const timer = setTimeout(() => {
            proc.off("exit", finish);
            if (proc.exitCode === null && proc.signalCode === null) {
              proc.kill("SIGKILL");
            }
            resolve();
          }, 3000);
          timer.unref?.();
          proc.once("exit", finish);
          proc.kill("SIGTERM");
        });
      }
      rmSync(dir, { recursive: true, force: true });
    }
  },
);
