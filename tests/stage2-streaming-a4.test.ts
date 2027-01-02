import { test } from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { spawn } from "node:child_process";
import { once } from "node:events";
import http from "node:http";
import { createServer } from "node:net";
import {
  mkdirSync,
  mkdtempSync,
  readdirSync,
  rmSync,
  writeFileSync,
} from "node:fs";
import os from "node:os";
import path from "node:path";
import { StudioCore } from "../src/server/core.js";
import { uiRequest } from "../src/server/ui.js";

test("A4: 12 文件批内查重目录遍历 12 → 1 遍，保留项目文件优先/零复制语义与暖索引命中", () => {
  const dir = mkdtempSync(path.join(os.tmpdir(), "studio-stage2-a4-dedup-"));
  let dirWalks = 0;
  let warmHits = 0;
  const core = new StudioCore(path.join(dir, "registry"), {
    onDedupDirWalk: () => {
      dirWalks++;
    },
    onDedupHashRead: (_file, cacheHit) => {
      if (cacheHit) warmHits++;
    },
  });
  try {
    const project = core.projectManage({
      action: "create",
      name: "A4 查重测试",
      root: path.join(dir, "project"),
    });
    const assetsDir = path.join(project.root, "art");
    mkdirSync(assetsDir, { recursive: true });
    const extDir = path.join(dir, "external");
    mkdirSync(extDir, { recursive: true });

    // Create 12 project files and 12 external copies (6 matching existing, 6 brand new)
    const extPaths: string[] = [];
    for (let i = 0; i < 12; i++) {
      const content = Buffer.from(
        `batch-dedup-payload-${i}-${"x".repeat(i * 17)}`,
      );
      if (i < 6) {
        writeFileSync(path.join(assetsDir, `item_${i}.txt`), content);
      }
      const extPath = path.join(extDir, `item_${i}.txt`);
      writeFileSync(extPath, content);
      extPaths.push(extPath);
    }

    dirWalks = 0;
    const rev1 = core.importPaths(project.id, extPaths, {
      allowExternalCopy: true,
    });
    // Strictly 1 directory walk for all 12 files (down from 12!)
    assert.equal(dirWalks, 1);
    // First 6 reused existing project files zero-copy
    for (let i = 0; i < 6; i++) {
      assert.equal(rev1.files[i].relativePath, `art/item_${i}.txt`);
    }
    for (let i = 6; i < 12; i++) {
      assert.ok(rev1.files[i].relativePath.startsWith(".game-studio/assets/"));
    }

    // Second batch of 12 via importFiles -> also 1 walk, and hits warm hash cache!
    dirWalks = 0;
    warmHits = 0;
    const rev2 = core.importFiles(
      project.id,
      Array.from({ length: 12 }, (_, i) => ({
        name: `item_${i}.txt`,
        bytes: Buffer.from(`batch-dedup-payload-${i}-${"x".repeat(i * 17)}`),
      })),
    );
    assert.equal(dirWalks, 1);
    assert.ok(
      warmHits >= 6,
      `expected warm hash cache hits >= 6, got ${warmHits}`,
    );
    for (let i = 0; i < 6; i++) {
      assert.equal(rev2.files[i].relativePath, `art/item_${i}.txt`);
    }
  } finally {
    core.close();
    rmSync(dir, { recursive: true, force: true });
  }
});

test("A4: MCP 有界分块上传（session/chunk/commit/abort）正常提交与取消/超限零残留", async () => {
  const dir = mkdtempSync(path.join(os.tmpdir(), "studio-stage2-a4-mcp-"));
  const core = new StudioCore(path.join(dir, "registry"));
  try {
    const project = core.projectManage({
      action: "create",
      name: "A4 MCP 分块上传",
      root: path.join(dir, "project"),
    });
    const payload = Buffer.from("A4_CHUNKED_LINE\n".repeat(120_000)); // ~1.92 MB
    const expectedSha = createHash("sha256").update(payload).digest("hex");

    const init = (await uiRequest(core, {
      path: `/api/projects/${project.id}/import/session`,
      method: "POST",
      body: {
        files: [{ name: "chunked.txt", sizeBytes: payload.length }],
        name: "分块文档",
      },
    })) as { sessionId: string; chunkSize: number };

    for (let offset = 0; offset < payload.length; offset += init.chunkSize) {
      const slice = payload.subarray(
        offset,
        Math.min(offset + init.chunkSize, payload.length),
      );
      await uiRequest(core, {
        path: `/api/projects/${project.id}/import/chunk`,
        method: "POST",
        body: {
          sessionId: init.sessionId,
          fileIndex: 0,
          offset,
          base64: slice.toString("base64"),
        },
      });
    }

    const rev = (await uiRequest(core, {
      path: `/api/projects/${project.id}/import/commit`,
      method: "POST",
      body: { sessionId: init.sessionId },
    })) as { files: Array<{ sha256: string; sizeBytes: number }> };
    assert.equal(rev.files[0].sha256, expectedSha);
    assert.equal(rev.files[0].sizeBytes, payload.length);

    // Abort mid-upload leaves zero temp directories
    const initAbort = (await uiRequest(core, {
      path: `/api/projects/${project.id}/import/session`,
      method: "POST",
      body: {
        files: [{ name: "aborted.txt", sizeBytes: 1024 * 1024 }],
      },
    })) as { sessionId: string };
    await uiRequest(core, {
      path: `/api/projects/${project.id}/import/chunk`,
      method: "POST",
      body: {
        sessionId: initAbort.sessionId,
        fileIndex: 0,
        offset: 0,
        base64: Buffer.alloc(64 * 1024, "a").toString("base64"),
      },
    });
    await uiRequest(core, {
      path: `/api/projects/${project.id}/import/abort`,
      method: "POST",
      body: { sessionId: initAbort.sessionId },
    });

    // Reject >200 MiB upfront before writing any chunk
    await assert.rejects(
      () =>
        uiRequest(core, {
          path: `/api/projects/${project.id}/import/session`,
          method: "POST",
          body: {
            files: [
              { name: "a.bin", sizeBytes: 110 * 1024 * 1024 },
              { name: "b.bin", sizeBytes: 110 * 1024 * 1024 },
            ],
          },
        }),
      /超过 200 MB/,
    );

    const workDir = path.join(project.root, ".game-studio", "work");
    assert.deepEqual(readdirSync(workDir), []);
  } finally {
    core.close();
    rmSync(dir, { recursive: true, force: true });
  }
});

test("A4: HTTP 流式上传、超过 200 MiB 即时拒绝零残留，且连续大文件流式导入额外 RSS < 64 MiB", async () => {
  const dir = mkdtempSync(path.join(os.tmpdir(), "studio-stage2-a4-http-"));
  const registry = path.join(dir, "registry");
  const core = new StudioCore(registry);
  const probe = createServer();
  await new Promise<void>((resolve) => probe.listen(0, "127.0.0.1", resolve));
  const port = (probe.address() as { port: number }).port;
  await new Promise<void>((resolve) => probe.close(() => resolve()));

  const child = spawn(
    process.execPath,
    ["node_modules/tsx/dist/cli.mjs", "src/server/http.ts", "--production"],
    {
      env: {
        ...process.env,
        STUDIO_HOME: registry,
        PORT: String(port),
      },
      stdio: "pipe",
    },
  );
  try {
    await new Promise<void>((resolve, reject) => {
      const timeout = setTimeout(
        () => reject(new Error("HTTP startup timed out")),
        15000,
      );
      child.stdout.on("data", (data) => {
        if (String(data).includes("Game Studio →")) {
          clearTimeout(timeout);
          resolve();
        }
      });
      child.once("exit", () => {
        clearTimeout(timeout);
        reject(new Error("HTTP exited early"));
      });
    });

    const project = core.projectManage({
      action: "create",
      name: "A4 HTTP 流式",
      root: path.join(dir, "project"),
    });

    // 1. Valid streaming multipart upload of 8 MiB file
    const validSize = 8 * 1024 * 1024;
    const validBuf = Buffer.alloc(validSize, "M");
    const validForm = new FormData();
    validForm.append("files", new Blob([validBuf]), "streamed-8m.txt");
    const okRes = await fetch(
      `http://127.0.0.1:${port}/api/projects/${project.id}/import`,
      { method: "POST", body: validForm },
    );
    assert.equal(okRes.status, 200);
    const okJson = (await okRes.json()) as {
      files: Array<{ sizeBytes: number }>;
    };
    assert.equal(okJson.files[0].sizeBytes, validSize);

    // 2. Streaming multipart > 200 MiB (two 105 MiB parts = 210 MiB): rejected immediately on stream!
    const boundary = "----Stage2A4OverLimitBoundary";
    const overLimitStatus = await new Promise<{ status: number; body: string }>(
      (resolve, reject) => {
        const req = http.request(
          {
            hostname: "127.0.0.1",
            port,
            path: `/api/projects/${project.id}/import`,
            method: "POST",
            headers: {
              "Content-Type": `multipart/form-data; boundary=${boundary}`,
            },
          },
          (res) => {
            let body = "";
            res.on("data", (d) => (body += d));
            res.on("end", () => resolve({ status: res.statusCode || 0, body }));
          },
        );
        req.on("error", () => {
          // Socket may close early once server rejects over-limit stream — wait for response or ignore EPIPE/ECONNRESET
        });
        const chunk = Buffer.alloc(1024 * 1024, "X"); // 1 MiB reusable chunk
        const writePart = async (name: string, mibCount: number) => {
          req.write(
            `--${boundary}\r\nContent-Disposition: form-data; name="files"; filename="${name}"\r\nContent-Type: text/plain\r\n\r\n`,
          );
          for (let i = 0; i < mibCount; i++) {
            if (req.destroyed) return;
            if (!req.write(chunk)) {
              await once(req, "drain").catch(() => {});
            }
          }
          if (!req.destroyed) req.write("\r\n");
        };
        (async () => {
          try {
            await writePart("part1.txt", 105);
            await writePart("part2.txt", 105);
            if (!req.destroyed) req.end(`--${boundary}--\r\n`);
          } catch {}
        })().catch(reject);
      },
    );
    assert.equal(overLimitStatus.status, 400);
    assert.match(overLimitStatus.body, /200 MB/);

    // Allow server cleanup tick
    await new Promise((r) => setTimeout(r, 150));
    const workDir = path.join(project.root, ".game-studio", "work");
    const leftovers = readdirSync(workDir).filter((n) =>
      n.startsWith(".http-upload-"),
    );
    assert.deepEqual(leftovers, [], "over-limit upload must leave 0 temp dirs");

    // 3. Large streaming importPaths RSS measurement (32 MiB binary MP4 header -> extra RSS < 64 MiB)
    const extBig = path.join(dir, "big-32m.mp4");
    const bigHeader = Buffer.alloc(1024 * 1024, 0);
    Buffer.from([0, 0, 0, 24, 0x66, 0x74, 0x79, 0x70]).copy(bigHeader, 0); // ftyp box
    writeFileSync(extBig, bigHeader);
    for (let i = 1; i < 32; i++) {
      writeFileSync(extBig, bigHeader, { flag: "a" });
    }
    const rssBefore = process.memoryUsage().rss;
    const revBig = core.importPaths(project.id, [extBig], {
      allowExternalCopy: true,
    });
    const rssAfter = process.memoryUsage().rss;
    const rssDeltaMiB = (rssAfter - rssBefore) / (1024 * 1024);
    assert.equal(revBig.files[0].sizeBytes, 32 * 1024 * 1024);
    assert.equal(revBig.files[0].mime, "video/mp4");
    assert.ok(
      rssDeltaMiB < 64,
      `streaming 32 MiB importPaths extra RSS should stay < 64 MiB, got ${rssDeltaMiB.toFixed(1)} MiB`,
    );
  } finally {
    child.kill("SIGTERM");
    await once(child, "exit");
    core.close();
    rmSync(dir, { recursive: true, force: true });
  }
});
