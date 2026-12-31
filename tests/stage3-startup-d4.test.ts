import { test } from "node:test";
import assert from "node:assert/strict";
import {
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
import React, { Suspense, lazy } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { McpResourceCache } from "../src/server/mcp-resource-cache.js";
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
import { WorkbenchLoadingFallback } from "../src/ui/WorkbenchFallback.js";
import { studioVersionMarker } from "../src/shared/version.js";

test("D4: McpResourceCache 命中内存缓存并在原子替换、同长原地覆写及删除时立即失效", () => {
  const dir = mkdtempSync(path.join(os.tmpdir(), "studio-d4-cache-"));
  const filePath = path.join(dir, "index.html");
  try {
    writeFileSync(filePath, "<!doctype html><html>v1-alpha</html>", "utf8");
    const cache = new McpResourceCache(filePath);

    // 1. Cold miss loads file and computes SHA-256
    const first = cache.read();
    assert.equal(first.cacheHit, false);
    assert.equal(first.text, "<!doctype html><html>v1-alpha</html>");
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
    assert.equal(cache.stats().reloads, 0);

    // 3. Hot-update via atomic rename (same byte length, new inode) invalidates immediately
    const staged = path.join(dir, "index.html.tmp");
    writeFileSync(staged, "<!doctype html><html>v2-bravo</html>", "utf8");
    assert.equal(
      Buffer.byteLength("<!doctype html><html>v1-alpha</html>"),
      Buffer.byteLength("<!doctype html><html>v2-bravo</html>"),
    );
    renameSync(staged, filePath);

    const afterRename = cache.read();
    assert.equal(afterRename.cacheHit, false);
    assert.equal(afterRename.text, "<!doctype html><html>v2-bravo</html>");
    assert.notEqual(afterRename.sha256, first.sha256);
    assert.equal(cache.stats().reloads, 1);

    // Subsequent read hits new cache entry
    const afterRenameHit = cache.read();
    assert.equal(afterRenameHit.cacheHit, true);
    assert.equal(afterRenameHit.sha256, afterRename.sha256);

    // 4. Hot-update via in-place overwrite (same inode & same byte length) invalidates immediately
    writeFileSync(filePath, "<!doctype html><html>v3-gamma</html>", "utf8");
    // Advance mtime explicitly so filesystems with coarse mtime still show identity change
    const nextSec = Math.floor(Date.now() / 1000) + 5;
    utimesSync(filePath, nextSec, nextSec);

    const afterOverwrite = cache.read();
    assert.equal(afterOverwrite.cacheHit, false);
    assert.equal(afterOverwrite.text, "<!doctype html><html>v3-gamma</html>");
    assert.notEqual(afterOverwrite.sha256, afterRename.sha256);
    assert.equal(cache.stats().reloads, 2);

    // 5. Hot-update with identical content (new inode) refreshes identity while keeping SHA-256
    const sameContentTmp = path.join(dir, "index.same.tmp");
    writeFileSync(sameContentTmp, "<!doctype html><html>v3-gamma</html>", "utf8");
    renameSync(sameContentTmp, filePath);
    const afterSameContent = cache.read();
    assert.equal(afterSameContent.cacheHit, false);
    assert.equal(afterSameContent.sha256, afterOverwrite.sha256);
    assert.equal(cache.read().cacheHit, true);

    // 6. Missing file after deletion clears cache and throws (zero stale reads)
    unlinkSync(filePath);
    assert.throws(() => cache.read());
    assert.equal(cache.stats().currentSha256, null);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test("D4: 深链接分包预取计划与并发预加载覆盖首页、画布、角色工作流与任务目标", async () => {
  // Home route prefetches no lazy chunks
  assert.deepEqual(planDeepLinkPrefetch({}), {
    workspace: false,
    characterWorkflow: false,
    resourceDialogs: false,
  });
  assert.deepEqual(planDeepLinkPrefetch(undefined), {
    workspace: false,
    characterWorkflow: false,
    resourceDialogs: false,
  });

  // Canvas / asset / macro-step deep links prefetch only Workspace
  assert.deepEqual(
    planDeepLinkPrefetch({ projectId: "p1", nodeId: "n1" }),
    { workspace: true, characterWorkflow: false, resourceDialogs: false },
  );
  assert.deepEqual(
    planDeepLinkPrefetch({ projectId: "p1", assetId: "a1", revisionId: "r1" }),
    { workspace: true, characterWorkflow: false, resourceDialogs: false },
  );
  assert.deepEqual(
    planDeepLinkPrefetch({ projectId: "p1", runId: "run1", stepKey: "s1" }),
    { workspace: true, characterWorkflow: false, resourceDialogs: false },
  );

  // Character workflow deep links prefetch Workspace + CharacterWorkflowPage in parallel
  assert.deepEqual(
    planDeepLinkPrefetch({ projectId: "p1", view: "character" }),
    { workspace: true, characterWorkflow: true, resourceDialogs: false },
  );
  assert.deepEqual(
    planDeepLinkPrefetch({ projectId: "p1", runId: "run1", nodeKey: "rig" }),
    { workspace: true, characterWorkflow: true, resourceDialogs: false },
  );

  // Task deep link prefetches Workspace + ResourceDialogs in parallel
  assert.deepEqual(
    planDeepLinkPrefetch({ projectId: "p1", taskId: "t1" }),
    { workspace: true, characterWorkflow: false, resourceDialogs: true },
  );

  // Verify parallel execution and error isolation
  const called: string[] = [];
  const plan = await preloadChunksForTarget(
    { projectId: "p1", runId: "run1", nodeKey: "rig" },
    {
      workspace: async () => {
        called.push("workspace");
      },
      characterWorkflow: async () => {
        called.push("characterWorkflow");
      },
      resourceDialogs: async () => {
        called.push("resourceDialogs");
      },
    },
  );
  assert.equal(plan.workspace, true);
  assert.equal(plan.characterWorkflow, true);
  assert.deepEqual(called.sort(), ["characterWorkflow", "workspace"]);

  // Fire-and-forget prefetch swallows loader rejection cleanly without unhandled rejection
  const failPlan = prefetchForWorkbenchTarget(
    { projectId: "p1", taskId: "t1" },
    {
      workspace: () => Promise.reject(new Error("mock network error")),
      characterWorkflow: () => Promise.resolve(),
      resourceDialogs: () => Promise.reject(new Error("mock dialog error")),
    },
  );
  assert.deepEqual(failPlan, {
    workspace: true,
    characterWorkflow: false,
    resourceDialogs: true,
  });
});

test("D4: 首屏引导缓存（workbench-bootstrap）支持单次消费复用且不阻碍后续刷新", () => {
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
  } as any;

  primeWorkbenchBootstrap({
    projects: [fakeProject],
    snapshot: fakeSnapshot,
  });

  assert.equal(peekBootstrapProjects()?.length, 1);
  assert.equal(peekBootstrapSnapshot("p_boot")?.project.id, "p_boot");

  // StrictMode-safe: repeated peeks before claim return same data
  assert.equal(peekBootstrapProjects()?.[0].id, "p_boot");
  assert.equal(claimBootstrapProjects(), true);
  assert.equal(claimBootstrapProjects(), false);
  assert.equal(peekBootstrapProjects(), undefined);

  assert.equal(claimBootstrapSnapshot("p_boot"), true);
  assert.equal(claimBootstrapSnapshot("p_boot"), false);
  assert.equal(peekBootstrapSnapshot("p_boot"), undefined);
  resetWorkbenchBootstrap();
});

test("D4: 按需懒加载占位与回退渲染安全可用", () => {
  const fallbackHtml = renderToStaticMarkup(
    React.createElement(WorkbenchLoadingFallback, {
      label: "正在加载角色工作流…",
    }),
  );
  assert.match(fallbackHtml, /workbench-lazy-fallback/);
  assert.match(fallbackHtml, /正在加载角色工作流…/);

  // Verify Suspense gracefully renders fallback when a lazy component is pending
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
  // 1. Static import hygiene: App.tsx must not statically import CharacterWorkflowPage or Workspace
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

  // 2. MCP single-file HTML contract (built by pretest / build)
  assert.ok(
    existsSync("dist/mcp/index.html"),
    "dist/mcp/index.html should exist",
  );
  const mcpHtml = readFileSync("dist/mcp/index.html", "utf8");
  assert.ok(
    mcpHtml.includes(studioVersionMarker),
    "MCP single-file HTML must contain studioVersionMarker",
  );
  assert.ok(
    mcpHtml.includes("workbench-boot-shell"),
    "MCP single-file HTML must include lightweight boot loading feedback",
  );
  assert.doesNotMatch(
    mcpHtml,
    /<script[^>]+src=/i,
    "MCP single-file HTML must remain offline self-contained without external script src",
  );
  assert.doesNotMatch(
    mcpHtml,
    /<link[^>]+rel=["']stylesheet["']/i,
    "MCP single-file HTML must remain offline self-contained without external stylesheet links",
  );

  // 3. HTTP Vite bundle first-fetch JS gate (when dist/ui/index.html is built)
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

    assert.ok(initialJsFiles.length > 0, "HTTP index.html must reference entry JS");
    assert.ok(
      entryContainsMarker,
      "HTTP entry JS must preserve studioVersionMarker for check-distribution",
    );

    // Baseline e83848cf initial JS = 827,772 B; >= 20% reduction gate => <= 662,217 B
    const BASELINE_INITIAL_JS = 827_772;
    const MAX_ALLOWED_INITIAL_JS = Math.floor(BASELINE_INITIAL_JS * 0.8);
    assert.ok(
      initialJsBytes <= MAX_ALLOWED_INITIAL_JS,
      `HTTP initial JS (${initialJsBytes} B) exceeded >=20% reduction gate (${MAX_ALLOWED_INITIAL_JS} B vs baseline ${BASELINE_INITIAL_JS} B)`,
    );

    // Verify lazy feature chunks are split out from entry JS
    assert.ok(
      assetFiles.some((f) => /^Workspace-.*\.js$/.test(f)),
      "Workspace must be emitted as a lazy chunk",
    );
    assert.ok(
      assetFiles.some((f) => /^CharacterWorkflowPage-.*\.js$/.test(f)),
      "CharacterWorkflowPage must be emitted as a lazy chunk",
    );
    assert.ok(
      assetFiles.some((f) => /^MarkdownContent-.*\.js$/.test(f)),
      "MarkdownContent (react-markdown/remark-gfm) must be emitted as a lazy chunk",
    );
  }
});
