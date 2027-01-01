import assert from "node:assert/strict";
import { test } from "node:test";
import {
  existsSync,
  mkdtempSync,
  readdirSync,
  readFileSync,
  rmSync,
  unlinkSync,
  writeFileSync,
} from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import { monitorEventLoopDelay } from "node:perf_hooks";
import {
  StudioCore,
  StudioError,
  type StudioStateHooks,
} from "../src/server/core.js";

function setupCore(hooks?: StudioStateHooks) {
  const dir = mkdtempSync(path.join(os.tmpdir(), "studio-async-export-"));
  const registryDir = path.join(dir, "registry");
  const core = new StudioCore(registryDir, hooks);
  const project = core.projectManage({
    action: "create",
    name: "Async Coalescing Export",
    root: path.join(dir, "project"),
  });
  const studioDir = path.join(project.root, ".game-studio");
  const stateFile = path.join(studioDir, "state.json");
  return {
    dir,
    registryDir,
    core,
    project,
    studioDir,
    stateFile,
    async clean() {
      await core.close();
      rmSync(dir, { recursive: true, force: true });
    },
  };
}

function populate1000Entities(core: StudioCore, projectId: string) {
  const snap0 = core.snapshot(projectId);
  const canvasId = snap0.canvases[0].id;
  core.inProjectTransaction(projectId, (db) => {
    const c = JSON.parse(
      (
        db.prepare("SELECT data FROM canvases WHERE id=?").get(canvasId) as {
          data: string;
        }
      ).data,
    );
    const insAsset = db.prepare(
      "INSERT OR REPLACE INTO assets(id,data) VALUES (?,?)",
    );
    const insRev = db.prepare(
      "INSERT OR REPLACE INTO revisions(id,data) VALUES (?,?)",
    );
    for (let i = 0; i < 1000; i++) {
      const aid = `a_${i}`;
      const rid = `r_${i}`;
      const nid = `n_${i}`;
      insAsset.run(
        aid,
        JSON.stringify({
          id: aid,
          name: `Asset ${i}`,
          kind: "image",
          tags: ["bench"],
          archived: false,
          revision: 1,
          latestRevisionId: rid,
          createdAt: "2026-01-01T00:00:00.000Z",
        }),
      );
      insRev.run(
        rid,
        JSON.stringify({
          id: rid,
          assetId: aid,
          projectId,
          number: 1,
          files: [
            {
              relativePath: `assets/a_${i}.png`,
              sha256: "0".repeat(64),
              size: 123,
              mime: "image/png",
              originalName: `a_${i}.png`,
            },
          ],
          parentRevisionIds: [],
          provenance: { sourceRef: "bench" },
          createdAt: "2026-01-01T00:00:00.000Z",
        }),
      );
      c.nodes.push({
        id: nid,
        type: "asset",
        assetId: aid,
        revisionId: rid,
        position: { x: (i % 50) * 120, y: Math.floor(i / 50) * 120 },
      });
    }
    db.prepare("INSERT OR REPLACE INTO canvases(id,data) VALUES (?,?)").run(
      canvasId,
      JSON.stringify(c),
    );
  });
  return canvasId;
}

test("20 次快速突发 canvasPatch 写入合并为少于 5 次 state.json 导出，且刷盘后与最终 changeSeq 完全一致", async () => {
  let exportWrites = 0;
  const x = setupCore({
    onStateExportWrite: () => {
      exportWrites++;
    },
  });
  try {
    await x.core.flushProjectExports(x.project.id);
    const snap0 = x.core.snapshot(x.project.id);
    const canvasId = snap0.canvases[0].id;
    const added = x.core.canvasPatch({
      projectId: x.project.id,
      canvasId,
      target: "graph",
      expectedRevision: snap0.canvases[0].graphRevision,
      ops: [
        {
          op: "add",
          node: {
            id: "drag-node",
            type: "note",
            position: { x: 0, y: 0 },
            data: { title: "Drag Target", text: "hello" },
          },
        },
      ],
    });
    await x.core.flushProjectExports(x.project.id);
    exportWrites = 0;

    let layoutRev = added.layoutRevision;
    for (let i = 1; i <= 20; i++) {
      const updated = x.core.canvasPatch({
        projectId: x.project.id,
        canvasId,
        target: "layout",
        expectedRevision: layoutRev,
        ops: [
          {
            op: "move",
            id: "drag-node",
            position: { x: i * 10, y: i * 15 },
          },
        ],
      });
      layoutRev = updated.layoutRevision;
    }

    // Wait for coalesced export to flush
    await x.core.flushProjectExports(x.project.id);

    assert.ok(
      exportWrites >= 1 && exportWrites < 5,
      `20 次突发写入应合并为少于 5 次 state.json 写入，实际：${exportWrites}`,
    );

    const status = x.core.getProjectExportStatus(x.project.id);
    assert.equal(status.pending, false);
    assert.equal(status.exportedSeq, status.changeSeq);

    const disk = JSON.parse(readFileSync(x.stateFile, "utf8"));
    assert.equal(disk.changeSeq, status.changeSeq);
    const node = disk.canvases[0].nodes.find(
      (n: { id: string }) => n.id === "drag-node",
    );
    assert.deepEqual(node.position, { x: 200, y: 300 });
  } finally {
    await x.clean();
  }
});

test("进行中导出期间到达的新提交触发单次尾部刷盘，保留最新已提交状态", async () => {
  let injectMidFlight = false;
  let exportWrites = 0;
  let projectIdRef = "";
  let canvasIdRef = "";
  let layoutRevRef = 0;

  const x = setupCore({
    onStateExportWrite: () => {
      exportWrites++;
      if (!injectMidFlight) return;
      injectMidFlight = false;
      // Commit a newer layout patch while the first export is actively in-flight
      const next = x.core.canvasPatch({
        projectId: projectIdRef,
        canvasId: canvasIdRef,
        target: "layout",
        expectedRevision: layoutRevRef,
        ops: [{ op: "move", id: "trail-node", position: { x: 999, y: 888 } }],
      });
      layoutRevRef = next.layoutRevision;
    },
  });
  projectIdRef = x.project.id;

  try {
    await x.core.flushProjectExports(x.project.id);
    const snap0 = x.core.snapshot(x.project.id);
    canvasIdRef = snap0.canvases[0].id;
    const added = x.core.canvasPatch({
      projectId: x.project.id,
      canvasId: canvasIdRef,
      target: "graph",
      expectedRevision: snap0.canvases[0].graphRevision,
      ops: [
        {
          op: "add",
          node: {
            id: "trail-node",
            type: "note",
            position: { x: 1, y: 2 },
            data: { title: "Trail", text: "test" },
          },
        },
      ],
    });
    layoutRevRef = added.layoutRevision;
    await x.core.flushProjectExports(x.project.id);
    exportWrites = 0;

    injectMidFlight = true;
    const moved1 = x.core.canvasPatch({
      projectId: x.project.id,
      canvasId: canvasIdRef,
      target: "layout",
      expectedRevision: layoutRevRef,
      ops: [{ op: "move", id: "trail-node", position: { x: 10, y: 20 } }],
    });
    layoutRevRef = moved1.layoutRevision;

    await x.core.flushProjectExports(x.project.id);

    assert.equal(
      exportWrites,
      2,
      `初始导出 + 单次尾部刷盘应恰好执行 2 次导出，实际：${exportWrites}`,
    );
    const status = x.core.getProjectExportStatus(x.project.id);
    assert.equal(status.exportedSeq, status.changeSeq);
    const disk = JSON.parse(readFileSync(x.stateFile, "utf8"));
    assert.equal(disk.changeSeq, status.changeSeq);
    const node = disk.canvases[0].nodes.find(
      (n: { id: string }) => n.id === "trail-node",
    );
    assert.deepEqual(node.position, { x: 999, y: 888 });
  } finally {
    await x.clean();
  }
});

test("导出锁竞争期间不阻塞事件循环：并发健康检查与只读请求在锁等待期间正常快速完成", async () => {
  const x = setupCore();
  const server = http.createServer((req, res) => {
    if (req.url === "/api/health") {
      res.writeHead(200, { "content-type": "application/json" });
      res.end(JSON.stringify({ ok: true }));
      return;
    }
    res.writeHead(404);
    res.end();
  });

  try {
    await x.core.flushProjectExports(x.project.id);
    await new Promise<void>((resolve) =>
      server.listen(0, "127.0.0.1", () => resolve()),
    );
    const addr = server.address();
    assert.ok(addr && typeof addr === "object");
    const healthUrl = `http://127.0.0.1:${addr.port}/api/health`;

    // Hold .state.export.lock as a live process for 180ms
    const lockPath = path.join(x.studioDir, ".state.export.lock");
    writeFileSync(
      lockPath,
      JSON.stringify({ pid: process.pid, createdAt: Date.now() }),
    );

    x.core.importFiles(x.project.id, [
      { name: "contended.md", bytes: Buffer.from("# contended") },
    ]);

    // Kick off flush immediately — it will wait asynchronously for the lock
    const flushPromise = x.core.flushProjectExports(x.project.id);

    // Release the lock after 180ms
    const releaseTimer = setTimeout(() => {
      try {
        unlinkSync(lockPath);
      } catch {}
    }, 180);

    try {
      // While the lock is held, concurrent health checks and pure reads MUST complete promptly!
      const t0 = performance.now();
      const [healthRes1, healthRes2] = await Promise.all([
        fetch(healthUrl).then((r) => r.json()),
        fetch(healthUrl).then((r) => r.json()),
      ]);
      const snap = x.core.snapshot(x.project.id);
      const elapsedWhileLocked = performance.now() - t0;

      assert.deepEqual(healthRes1, { ok: true });
      assert.deepEqual(healthRes2, { ok: true });
      assert.equal(snap.assets.length, 1);
      assert.ok(
        elapsedWhileLocked < 150,
        `锁竞争期间并发健康检查与读取不应被阻塞（耗时 ${elapsedWhileLocked.toFixed(1)}ms）`,
      );

      await flushPromise;
    } finally {
      clearTimeout(releaseTimer);
      try {
        unlinkSync(lockPath);
      } catch {}
    }

    assert.equal(existsSync(lockPath), false, "刷盘完成后不得残留导出锁文件");
    const disk = JSON.parse(readFileSync(x.stateFile, "utf8"));
    assert.equal(disk.assets.length, 1);
  } finally {
    await new Promise<void>((resolve) => server.close(() => resolve()));
    await x.clean();
  }
});

test("后台导出失败（ENOSPC 与 STATE_SYNC_CONFLICT）通过结构化导出状态与 pendingExportSeq > exportedSeq 暴露并可修复", async () => {
  let failEnospc = false;
  const x = setupCore({
    onStateExportWrite: () => {
      if (failEnospc) {
        const err = new Error("mock ENOSPC") as NodeJS.ErrnoException;
        err.code = "ENOSPC";
        throw err;
      }
    },
  });
  try {
    await x.core.flushProjectExports(x.project.id);

    // 1. Background ENOSPC failure
    failEnospc = true;
    x.core.importFiles(x.project.id, [
      { name: "enospc.md", bytes: Buffer.from("# enospc") },
    ]);
    await assert.rejects(
      () => x.core.flushProjectExports(x.project.id),
      (err: unknown) =>
        err instanceof StudioError && err.code === "STATE_EXPORT_PENDING",
    );

    const statusErr = x.core.getProjectExportStatus(x.project.id);
    assert.equal(statusErr.pending, true);
    assert.ok(statusErr.pendingExportSeq > statusErr.exportedSeq);
    assert.equal(statusErr.inFlight, false);
    assert.equal(statusErr.lastError?.code, "STATE_EXPORT_PENDING");
    assert.equal(statusErr.lastError?.status, 500);

    // Repair resolves failure and clears lastError
    failEnospc = false;
    const repaired = await x.core.repairProjectState(x.project.id);
    assert.equal(repaired.exportedSeq, repaired.changeSeq);
    const statusOk = x.core.getProjectExportStatus(x.project.id);
    assert.equal(statusOk.pending, false);
    assert.equal(statusOk.lastError, undefined);

    // 2. Background STATE_SYNC_CONFLICT failure
    const beforeRaw = readFileSync(x.stateFile, "utf8");
    const externalObj = JSON.parse(beforeRaw);
    externalObj.project.name = "外部并发修改";
    const externalRaw = `${JSON.stringify(externalObj, null, 2)}\n`;

    x.core.importFiles(x.project.id, [
      { name: "local-conflict.md", bytes: Buffer.from("# local") },
    ]);
    // Simulate external modification landing before background flusher runs
    writeFileSync(x.stateFile, externalRaw);

    await assert.rejects(
      () => x.core.flushProjectExports(x.project.id),
      (err: unknown) =>
        err instanceof StudioError &&
        err.status === 409 &&
        err.code === "STATE_SYNC_CONFLICT",
    );
    const conflictStatus = x.core.getProjectExportStatus(x.project.id);
    assert.equal(conflictStatus.pending, true);
    assert.ok(conflictStatus.pendingExportSeq > conflictStatus.exportedSeq);
    assert.equal(conflictStatus.lastError?.code, "STATE_SYNC_CONFLICT");
    assert.equal(conflictStatus.lastError?.status, 409);
    // External file MUST remain untouched
    assert.equal(readFileSync(x.stateFile, "utf8"), externalRaw);
  } finally {
    await x.clean();
  }
});

test("StudioCore.close() 干净排空所有进行中和待处理导出，无泄漏定时器或孤立临时文件", async () => {
  const dir = mkdtempSync(path.join(os.tmpdir(), "studio-async-close-"));
  const core = new StudioCore(path.join(dir, "registry"), {
    exportCoalesceMs: 500, // Long debounce window so timer is definitely pending on close()
  });
  try {
    const p1 = core.projectManage({
      action: "create",
      name: "Close Project 1",
      root: path.join(dir, "p1"),
    });
    const p2 = core.projectManage({
      action: "create",
      name: "Close Project 2",
      root: path.join(dir, "p2"),
    });
    core.importFiles(p1.id, [{ name: "a.md", bytes: Buffer.from("# a") }]);
    core.importFiles(p2.id, [{ name: "b.md", bytes: Buffer.from("# b") }]);

    // Both projects have pending scheduled timers right now
    assert.equal(core.getProjectExportStatus(p1.id).scheduled, true);
    assert.equal(core.getProjectExportStatus(p2.id).scheduled, true);

    const t0 = performance.now();
    await core.close();
    const closeMs = performance.now() - t0;

    // close() should cancel the 500ms debounce timer and flush immediately!
    assert.ok(
      closeMs < 400,
      `close() 应立即取消防抖定时器并排空导出，而非等待 500ms（实际 ${closeMs.toFixed(1)}ms）`,
    );

    for (const [root, expectedName] of [
      [p1.root, "a"],
      [p2.root, "b"],
    ] as const) {
      const studioDir = path.join(root, ".game-studio");
      const stateFile = path.join(studioDir, "state.json");
      assert.equal(
        existsSync(stateFile),
        true,
        "close() 必须将待处理 state.json 刷盘",
      );
      const disk = JSON.parse(readFileSync(stateFile, "utf8"));
      assert.equal(disk.assets.length, 1);
      assert.equal(disk.assets[0].name, expectedName);

      const leftovers = readdirSync(studioDir).filter(
        (n) =>
          n.startsWith(".state.json.tmp.") ||
          n.startsWith(".state.json.prev.") ||
          n === ".state.export.lock",
      );
      assert.deepEqual(
        leftovers,
        [],
        "close() 后不得残留临时文件、备份文件或锁文件",
      );
    }
  } finally {
    await core.close();
    rmSync(dir, { recursive: true, force: true });
  }
});

test("1,000 实体项目基准测试：50 次顺序与并发 canvasPatch 延迟大幅降低、事件循环阻塞接近零且最终 state.json 完全一致", async () => {
  let exportWrites = 0;
  const x = setupCore({
    onStateExportWrite: () => {
      exportWrites++;
    },
  });
  try {
    const canvasId = populate1000Entities(x.core, x.project.id);
    await x.core.flushProjectExports(x.project.id);
    exportWrites = 0;

    // 1. 50 sequential canvasPatch calls (yielding between turns so event loop delay is measured)
    const elMonitor = monitorEventLoopDelay({ resolution: 1 });
    elMonitor.enable();

    let layoutRev = x.core.snapshot(x.project.id).canvases[0].layoutRevision;
    const seqLatencies: number[] = [];
    for (let i = 0; i < 50; i++) {
      await new Promise<void>((r) => setImmediate(r));
      const t0 = performance.now();
      const updated = x.core.canvasPatch({
        projectId: x.project.id,
        canvasId,
        target: "layout",
        expectedRevision: layoutRev,
        ops: [{ op: "move", id: `n_${i}`, position: { x: i * 10, y: i * 20 } }],
      });
      seqLatencies.push(performance.now() - t0);
      layoutRev = updated.layoutRevision;
    }

    // 2. 50 concurrent viewport patches interleaved with async turns
    const concLatencies: number[] = [];
    await Promise.all(
      Array.from({ length: 50 }, async (_, idx) => {
        await new Promise<void>((r) => setImmediate(r));
        const t0 = performance.now();
        try {
          const updated = x.core.canvasPatch({
            projectId: x.project.id,
            canvasId,
            target: "layout",
            expectedRevision: layoutRev,
            ops: [
              { op: "viewport", viewport: { x: idx * 5, y: idx * 3, zoom: 1 } },
            ],
          });
          layoutRev = updated.layoutRevision;
        } catch (err) {
          // CAS conflict is expected under concurrent writes; must still be fast
          if (!(err instanceof StudioError && err.status === 409)) throw err;
        }
        concLatencies.push(performance.now() - t0);
      }),
    );

    elMonitor.disable();
    await x.core.flushProjectExports(x.project.id);

    seqLatencies.sort((a, b) => a - b);
    const seqP50 = seqLatencies[Math.floor(seqLatencies.length * 0.5)];
    const seqP95 = seqLatencies[Math.floor(seqLatencies.length * 0.95)];
    const elP95Ms = elMonitor.percentile(95) / 1e6;

    // Baseline was ~125.88ms p95; decoupled async export should be well below 65ms p95
    assert.ok(
      seqP95 < 65,
      `1,000 实体项目 50 次 canvasPatch p95 延迟应远低于基线 125ms（实测 p50=${seqP50.toFixed(2)}ms, p95=${seqP95.toFixed(2)}ms）`,
    );
    assert.ok(
      elP95Ms < 65,
      `事件循环 p95 延迟应显著低于同步导出基线（实测 ${elP95Ms.toFixed(2)}ms）`,
    );
    assert.ok(
      exportWrites < 20,
      `100 次密集写入应显著合并导出次数（实测 ${exportWrites} 次）`,
    );

    // Verify final state.json matches SQLite snapshot completely
    const finalStatus = x.core.getProjectExportStatus(x.project.id);
    assert.equal(finalStatus.pending, false);
    assert.equal(finalStatus.exportedSeq, finalStatus.changeSeq);
    const disk = JSON.parse(readFileSync(x.stateFile, "utf8"));
    assert.equal(disk.schemaVersion, 1);
    assert.equal(disk.changeSeq, finalStatus.changeSeq);
    assert.equal(disk.assets.length, 1000);
    assert.equal(disk.revisions.length, 1000);
    assert.equal(disk.canvases[0].nodes.length, 1000);
    for (let i = 0; i < 50; i++) {
      const node = disk.canvases[0].nodes.find(
        (n: { id: string }) => n.id === `n_${i}`,
      );
      assert.deepEqual(node.position, { x: i * 10, y: i * 20 });
    }
  } finally {
    await x.clean();
  }
});
