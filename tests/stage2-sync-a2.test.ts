import { test } from "node:test";
import assert from "node:assert/strict";
import {
  mkdtempSync,
  readFileSync,
  rmSync,
  statSync,
  utimesSync,
  writeFileSync,
} from "node:fs";
import os from "node:os";
import path from "node:path";
import { StudioCore } from "../src/server/core.js";
import {
  legacyFullTableChangeDigest,
  projectChangeVersion,
  ProjectChangeHub,
} from "../src/server/codex-collaboration.js";
import {
  claimDagNode,
  createStandaloneCharacterRun,
  reportDagNodeProgress,
} from "../src/server/character-workflow.js";
import { applySnapshotDelta } from "../src/shared/snapshot-sync.js";

const TINY_PNG = Buffer.from(
  "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aM2cAAAAASUVORK5CYII=",
  "base64",
);

function setupA2Fixture() {
  const dir = mkdtempSync(path.join(os.tmpdir(), "studio-stage2-a2-"));
  const sqlLog: string[] = [];
  const core = new StudioCore(path.join(dir, "registry"), {
    onDbSql: (sql) => sqlLog.push(sql),
  });
  const project = core.projectManage({
    action: "create",
    name: "A2 增量同步",
    root: path.join(dir, "project"),
  });
  return {
    dir,
    core,
    project,
    sqlLog,
    clean() {
      core.close();
      rmSync(dir, { recursive: true, force: true });
    },
  };
}

test("A2 影子对照：完整变更序列、删除、心跳与元数据修改下增量合并与全量快照 100% 逐字段一致，常态四表摘要扫描 0 次", () => {
  const fx = setupA2Fixture();
  try {
    let clientSnap = fx.core.snapshot(fx.project.id);
    assert.ok(clientSnap.sync);
    let lastLegacy = legacyFullTableChangeDigest(
      fx.core,
      fx.project.id,
    ).version;
    let lastNew = projectChangeVersion(fx.core, fx.project.id).version;

    const assertShadowSync = (
      stepLabel: string,
      expectMetaChanged: boolean,
      expectDeltaMode: "delta" | "full" = "delta",
    ) => {
      const nextLegacy = legacyFullTableChangeDigest(
        fx.core,
        fx.project.id,
      ).version;
      const nextNew = projectChangeVersion(fx.core, fx.project.id).version;
      // 0 missed changes relative to legacy full-table digest
      if (nextLegacy !== lastLegacy) {
        assert.notEqual(
          nextNew,
          lastNew,
          `[${stepLabel}] legacy digest changed but new lightweight version missed it`,
        );
      }
      const delta = fx.core.snapshotDelta(fx.project.id, clientSnap.sync);
      assert.equal(
        delta.mode,
        expectDeltaMode,
        `[${stepLabel}] expected mode=${expectDeltaMode}, got ${delta.mode}`,
      );
      assert.equal(
        delta.projectMetaChanged,
        expectMetaChanged,
        `[${stepLabel}] unexpected projectMetaChanged=${delta.projectMetaChanged}`,
      );
      clientSnap = applySnapshotDelta(clientSnap, delta);
      const fullSnap = fx.core.snapshot(fx.project.id);
      assert.deepEqual(
        clientSnap,
        fullSnap,
        `[${stepLabel}] incremental snapshot drifted from full snapshot`,
      );
      lastLegacy = nextLegacy;
      lastNew = nextNew;
    };

    // 1. Import asset
    const rev1 = fx.core.importFiles(fx.project.id, [
      { name: "hero.png", bytes: TINY_PNG },
    ]);
    assertShadowSync("importFiles", false);

    // 2. Rename asset
    fx.core.assetManage({
      projectId: fx.project.id,
      assetId: rev1.assetId,
      expectedRevision: 1,
      name: "英雄原画",
      tags: ["角色", "主视觉"],
    });
    assertShadowSync("assetManage", false);

    // 3. Patch canvas graph + layout
    const canvasId = clientSnap.canvases[0].id;
    fx.core.canvasPatch({
      projectId: fx.project.id,
      canvasId,
      target: "graph",
      expectedRevision: 0,
      ops: [
        {
          op: "add",
          node: {
            id: "n_asset_1",
            type: "asset",
            position: { x: 10, y: 20 },
            data: {
              title: "英雄原画",
              assetId: rev1.assetId,
              revisionId: rev1.id,
            },
          },
        },
      ],
    });
    assertShadowSync("canvasPatch.graph", false);

    // 4. Create generation task
    fx.core.generationCreate({
      projectId: fx.project.id,
      canvasId,
      expectedRevision: 1,
      kind: "image",
      name: "二创草图",
      prompt: "奇幻骑士立绘",
      inputNodeIds: ["n_asset_1"],
      idempotencyKey: "a2-gen-key-1",
      position: { x: 240, y: 20 },
      settings: {},
    });
    assertShadowSync("generationCreate", false);

    // 5. Create character run + claim + DAG heartbeat (liveSeq without run.revision bump!)
    const run = createStandaloneCharacterRun(fx.core, {
      projectId: fx.project.id,
      sourceImageRevisionId: rev1.id,
    });
    assertShadowSync("createRun", false);

    const claimed = claimDagNode(fx.core, {
      projectId: fx.project.id,
      runId: run.id,
      nodeKey: "head_multiview",
      agentId: "agent-a2",
    });
    assertShadowSync("claimDagNode", false);

    const lease = claimed.dag!.find((n) => n.key === "head_multiview")!.lease!;
    reportDagNodeProgress(fx.core, {
      projectId: fx.project.id,
      runId: run.id,
      nodeKey: "head_multiview",
      agentId: "agent-a2",
      attemptId: lease.attemptId,
      leaseGeneration: lease.leaseGeneration,
      progress: 42,
      message: "正在生成多视图",
    });
    assertShadowSync("dagHeartbeat(liveSeq)", false);

    // 6. Export bundle
    fx.core.exportBundle({
      projectId: fx.project.id,
      revisionIds: [rev1.id],
      idempotencyKey: "a2-export-key-1",
    });
    assertShadowSync("exportBundle", false);

    // 7. Project metadata update -> MUST set projectMetaChanged=true
    fx.core.projectManage({
      action: "update",
      projectId: fx.project.id,
      name: "A2 改名后项目",
    });
    assertShadowSync("projectManage.update", true);

    // 8. Entity deletion inside transaction -> delta deletes[] removes it cleanly
    const extraCanvas = fx.core.canvasManage({
      projectId: fx.project.id,
      action: "create",
      name: "临时画布",
    });
    assertShadowSync("canvasManage.create", false);
    fx.core.inProjectTransaction(fx.project.id, (db) => {
      db.prepare("DELETE FROM canvases WHERE id=?").run(extraCanvas.id);
    });
    assertShadowSync("canvasDelete", false);

    // 9. Steady-state lightweight polling MUST execute ZERO 4-table full JSON digest scans
    fx.sqlLog.length = 0;
    for (let i = 0; i < 10; i++) {
      const v = projectChangeVersion(fx.core, fx.project.id);
      assert.equal(v.version, lastNew);
      assert.equal(v.externalStateVerified, false);
    }
    const fourTableScans = fx.sqlLog.filter(
      (sql) =>
        sql.includes("json_extract(data, '$.graphRevision')") ||
        sql.includes("FROM assets ORDER BY id") ||
        sql.includes("FROM canvases ORDER BY id"),
    );
    assert.equal(
      fourTableScans.length,
      0,
      `steady-state must do 0 four-table scans, saw ${fourTableScans.length}`,
    );
  } finally {
    fx.clean();
  }
});

test("A2: 单项目单共享监听器（5 订阅复用 1 轮询）+ 外部同尺寸 state.json 替换与游标过期安全回退全量", async () => {
  const fx = setupA2Fixture();
  const other = new StudioCore(path.join(fx.dir, "registry"));
  const hub = new ProjectChangeHub(fx.core, 40, 30);
  try {
    // 1. 5 SSE subscribers share 1 watcher
    const received: string[][] = [[], [], [], [], []];
    const unsubs = received.map((bucket) =>
      hub.subscribe(fx.project.id, {
        onChange: (state) => bucket.push(state.version),
      }),
    );
    assert.equal(hub.getStats().watchedProjects, 1);
    assert.equal(hub.getStats().totalSubscribers, 5);
    const pollsBefore = hub.getStats().pollCount;

    // Cross-process mutation from `other` core
    other.canvasManage({
      projectId: fx.project.id,
      action: "create",
      name: "跨进程新画布",
    });

    await new Promise((r) => setTimeout(r, 140));
    for (let i = 0; i < 5; i++) {
      assert.ok(
        received[i].length >= 2,
        `subscriber ${i} should receive cross-process update`,
      );
      assert.equal(
        received[i][received[i].length - 1],
        received[0][received[0].length - 1],
      );
    }
    // Shared watcher polled only a few times total (not 5x per subscriber)
    const pollsDelta = hub.getStats().pollCount - pollsBefore;
    assert.ok(pollsDelta <= 6, `expected shared polling, got ${pollsDelta}`);

    for (const unsub of unsubs) unsub();
    assert.equal(hub.getStats().watchedProjects, 0);
    assert.equal(hub.getStats().totalSubscribers, 0);

    // 2. External SAME-SIZE state.json replacement (even with spoofed mtime via verifyExternalState!)
    let snap = fx.core.snapshot(fx.project.id);
    const stateFile = path.join(fx.project.root, ".game-studio", "state.json");
    const raw = readFileSync(stateFile, "utf8");
    const beforeStat = statSync(stateFile);
    assert.ok(raw.includes("跨进程新画布"));
    // Same byte length replacement ("跨进程新画布" -> "外部同长画布")
    const replaced = raw.replace("跨进程新画布", "外部同长画布");
    assert.equal(
      Buffer.byteLength(replaced, "utf8"),
      Buffer.byteLength(raw, "utf8"),
    );
    writeFileSync(stateFile, replaced, "utf8");
    // Spoof identical mtime/atime to test both identity hint & low-frequency/foreground verify!
    utimesSync(stateFile, beforeStat.atime, beforeStat.mtime);

    const verifiedCursor = projectChangeVersion(fx.core, fx.project.id, {
      verifyExternalState: true,
    });
    assert.notEqual(verifiedCursor.syncEpoch, snap.sync!.syncEpoch);
    assert.notEqual(verifiedCursor.version, snap.sync!.version);

    // Client with old syncEpoch MUST cleanly fall back to full snapshot
    const resyncDelta = fx.core.snapshotDelta(fx.project.id, snap.sync);
    assert.equal(resyncDelta.mode, "full");
    snap = applySnapshotDelta(snap, resyncDelta);
    assert.deepEqual(snap, fx.core.snapshot(fx.project.id));
    assert.ok(snap.canvases.some((c) => c.name === "外部同长画布"));

    // 3. Stale/future/gap cursor safely falls back to full snapshot
    const futureFallback = fx.core.snapshotDelta(fx.project.id, {
      changeSeq: snap.sync!.changeSeq + 99,
      liveSeq: snap.sync!.liveSeq,
      syncEpoch: snap.sync!.syncEpoch,
    });
    assert.equal(futureFallback.mode, "full");
    assert.equal(futureFallback.reason, "cursor_out_of_range");
    assert.deepEqual(
      applySnapshotDelta(snap, futureFallback),
      fx.core.snapshot(fx.project.id),
    );
  } finally {
    hub.close();
    other.close();
    fx.clean();
  }
});
