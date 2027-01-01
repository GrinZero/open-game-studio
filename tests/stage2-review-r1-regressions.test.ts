import { test } from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { DatabaseSync } from "node:sqlite";
import {
  existsSync,
  mkdirSync,
  mkdtempSync,
  readdirSync,
  readFileSync,
  realpathSync,
  renameSync,
  rmSync,
  statSync,
  utimesSync,
  writeFileSync,
} from "node:fs";
import os from "node:os";
import path from "node:path";
import {
  StudioCore,
  StudioError,
  type BatchImportEntry,
  type StudioStateHooks,
} from "../src/server/core.js";
import {
  claimDagNode,
  createStandaloneCharacterRun,
  decideDagGate,
  reportDagNodeProgress,
  submitDagNodeOutput,
  updateMonsterConfig,
} from "../src/server/character-workflow.js";
import { projectChangeVersion } from "../src/server/codex-collaboration.js";
import { uiRequest } from "../src/server/ui.js";
import { applySnapshotDelta } from "../src/shared/snapshot-sync.js";
import { AssetTransferManager } from "../src/server/transfer-handles.js";
import { BoundedUploadSessionManager } from "../src/server/upload-sessions.js";

const TINY_PNG = Buffer.from(
  "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aM2cAAAAASUVORK5CYII=",
  "base64",
);
const FAKE_BLEND = Buffer.from("BLENDER-v306-ROUND1-REVIEW-FIX");
const FAKE_NPZ = Buffer.concat([
  Buffer.from([0x50, 0x4b, 0x03, 0x04]),
  Buffer.alloc(32, 7),
]);

function makeMinimalGlb(tag: string): Buffer {
  const jsonText = JSON.stringify({
    asset: { version: "2.0", generator: tag },
  });
  const padLen = (4 - (Buffer.byteLength(jsonText) % 4)) % 4;
  const jsonBuf = Buffer.from(jsonText + " ".repeat(padLen));
  const totalLen = 12 + 8 + jsonBuf.length;
  const header = Buffer.alloc(12);
  header.write("glTF", 0, "ascii");
  header.writeUInt32LE(2, 4);
  header.writeUInt32LE(totalLen, 8);
  const chunkHead = Buffer.alloc(8);
  chunkHead.writeUInt32LE(jsonBuf.length, 0);
  chunkHead.writeUInt32LE(0x4e4f534a, 4);
  return Buffer.concat([header, chunkHead, jsonBuf]);
}

function sha256(buf: Buffer | string): string {
  return createHash("sha256").update(buf).digest("hex");
}

test("R1 P0-1: 快照发布 STATE_SYNC_CONFLICT / 确认阶段异常 / STATE_EXPORT_PENDING 均不删除已提交资产文件，且彻底清理 batch_ 暂存", async () => {
  for (const mode of ["conflict", "after_rename", "export_pending"] as const) {
    const dir = mkdtempSync(path.join(os.tmpdir(), `studio-r1-p0-1-${mode}-`));
    let armed = false;
    const hooks: StudioStateHooks = {
      onBeforeAtomicSwap: ({ stateFile }) => {
        if (!armed || mode !== "conflict") return;
        armed = false;
        writeFileSync(stateFile, `${readFileSync(stateFile, "utf8")} `, "utf8");
      },
      onStateExportAfterRenameBeforeConfirm: () => {
        if (!armed || mode !== "after_rename") return;
        armed = false;
        throw new Error("simulated confirm crash");
      },
      onStateExportWrite: () => {
        if (!armed || mode !== "export_pending") return;
        armed = false;
        throw new Error("simulated ENOSPC write failure");
      },
    };
    const core = new StudioCore(path.join(dir, "registry"), hooks);
    try {
      const project = core.projectManage({
        action: "create",
        name: `P0-1-${mode}`,
        root: path.join(dir, "project"),
      });
      const src = core.importFiles(project.id, [
        { name: "src.png", bytes: TINY_PNG },
      ]);
      const run = createStandaloneCharacterRun(core, {
        projectId: project.id,
        sourceImageRevisionId: src.id,
      });
      const claimed = claimDagNode(core, {
        projectId: project.id,
        runId: run.id,
        nodeKey: "head_multiview",
        agentId: "agent-p01",
      });
      const lease = claimed.dag!.find(
        (n) => n.key === "head_multiview",
      )!.lease!;
      const refs: string[] = [];
      const expectedBySlot: Buffer[] = [];
      for (const slot of ["f", "l", "r", "b"]) {
        const bytes = Buffer.concat([
          TINY_PNG,
          Buffer.from(`p01-${mode}-${slot}`),
        ]);
        const p = path.join(dir, `${slot}.png`);
        writeFileSync(p, bytes);
        refs.push(p);
        expectedBySlot.push(bytes);
      }

      await core.flushProjectExports(project.id);
      armed = true;
      submitDagNodeOutput(core, {
        projectId: project.id,
        runId: run.id,
        nodeKey: "head_multiview",
        agentId: "agent-p01",
        attemptId: lease.attemptId,
        leaseGeneration: lease.leaseGeneration,
        expectedRevision: claimed.revision,
        fileRefs: refs,
      });
      await assert.rejects(() => core.flushProjectExports(project.id));

      // Inspect studio.db directly (read-only): SQLite committed node + all 4 revisions!
      const db = new DatabaseSync(
        path.join(project.root, ".game-studio", "studio.db"),
        { readOnly: true },
      );
      try {
        const runRow = JSON.parse(
          (
            db.prepare("SELECT data FROM runs WHERE id=?").get(run.id) as {
              data: string;
            }
          ).data,
        );
        const node = runRow.dag.find(
          (n: { key: string }) => n.key === "head_multiview",
        );
        assert.equal(node.status, "succeeded");
        assert.equal(node.outputRevisionIds.length, 4);

        for (let i = 0; i < 4; i++) {
          const revId = node.outputRevisionIds[i];
          const rev = JSON.parse(
            (
              db
                .prepare("SELECT data FROM revisions WHERE id=?")
                .get(revId) as { data: string }
            ).data,
          );
          const diskFile = path.join(project.root, rev.files[0].relativePath);
          assert.ok(
            existsSync(diskFile),
            `[${mode}] committed asset file #${i} must survive export error: ${diskFile}`,
          );
          assert.deepEqual(readFileSync(diskFile), expectedBySlot[i]);
        }
      } finally {
        db.close();
      }

      // Zero batch_* staging directories left behind in .game-studio/work
      const workDir = path.join(project.root, ".game-studio", "work");
      const batchLeftovers = existsSync(workDir)
        ? readdirSync(workDir).filter((n) => n.startsWith("batch_"))
        : [];
      assert.deepEqual(
        batchLeftovers,
        [],
        `[${mode}] batch_* staging dir must be cleaned even after export error`,
      );
    } finally {
      await core.close();
      rmSync(dir, { recursive: true, force: true });
    }
  }
});

test("R1 P0-2: 并发查重绝不引用另一事务未提交文件 + 暖命中同尺寸覆盖绝不登记陈旧摘要", () => {
  const dir = mkdtempSync(path.join(os.tmpdir(), "studio-r1-p0-2-"));
  const coreA = new StudioCore(path.join(dir, "registry"));
  const coreB = new StudioCore(path.join(dir, "registry"));
  try {
    const project = coreA.projectManage({
      action: "create",
      name: "P0-2 查重竞态",
      root: path.join(dir, "project"),
    });

    // Scenario 1: Tx A moves shared.png into .game-studio/assets BEFORE commit;
    // Tx B prepares identical shared.png concurrently; Tx A rolls back & cleans up;
    // Tx B commits and its registered file MUST exist with exact content!
    const sharedBytes = Buffer.concat([
      TINY_PNG,
      Buffer.from("shared-concurrent"),
    ]);
    const extSharedA = path.join(dir, "shared.png");
    writeFileSync(extSharedA, sharedBytes);

    const prepA = coreA.prepareBatchImport(project.id, [
      { filePaths: [extSharedA], allowExternalCopy: true, name: "A-shared" },
    ]);
    let prepB: ReturnType<StudioCore["prepareBatchImport"]> | undefined;

    assert.throws(() => {
      let aCommitted = false;
      try {
        coreA.inProjectTransaction(
          project.id,
          (db, p) => {
            coreA.commitBatchImportInTransaction(db, p, prepA);
            // At this exact instant A's target dir exists inside .game-studio/assets/, NOT yet committed!
            prepB = coreB.prepareBatchImport(project.id, [
              {
                filePaths: [extSharedA],
                allowExternalCopy: true,
                name: "B-shared",
              },
            ]);
            throw new Error("simulated Tx A failure before COMMIT");
          },
          {
            onCommitted: () => {
              aCommitted = true;
            },
          },
        );
      } catch (e) {
        if (!aCommitted) prepA.cleanup();
        throw e;
      }
    }, /simulated Tx A failure/);

    assert.ok(prepB);
    const revsB = coreB.inProjectTransaction(project.id, (db, p) =>
      coreB.commitBatchImportInTransaction(db, p, prepB!),
    );
    rmSync(prepB!.batchDir, { recursive: true, force: true });
    const bDiskPath = path.join(project.root, revsB[0].files[0].relativePath);
    assert.ok(
      existsSync(bDiskPath),
      `Tx B committed file must exist after Tx A rolled back: ${bDiskPath}`,
    );
    assert.deepEqual(readFileSync(bDiskPath), sharedBytes);

    // Scenario 2: Warm-cache hit followed by same-size overwrite with spoofed identical mtime
    const artDir = path.join(project.root, "art");
    mkdirSync(artDir, { recursive: true });
    const artFile = path.join(artDir, "same-size.txt");
    const contentV1 = Buffer.from("ALPHA_CONTENT_123456");
    const contentV2 = Buffer.from("OMEGA_CONTENT_654321");
    assert.equal(contentV1.length, contentV2.length);
    writeFileSync(artFile, contentV1);

    // First import populates warm cache for art/same-size.txt -> contentV1
    const firstRev = coreA.importFiles(project.id, [
      { name: "same-size.txt", bytes: contentV1 },
    ]);
    assert.equal(firstRev.files[0].relativePath, "art/same-size.txt");

    // Overwrite art/same-size.txt in-place with same size & spoof exact previous mtime!
    const origStat = statSync(artFile);
    writeFileSync(artFile, contentV2);
    utimesSync(artFile, origStat.atime, origStat.mtime);

    // Second import submits contentV1 again -> must NOT trust stale warm hash; DB SHA must equal disk bytes!
    const secondRev = coreA.importFiles(project.id, [
      { name: "same-size.txt", bytes: contentV1 },
    ]);
    const actualDiskPath = path.join(
      project.root,
      secondRev.files[0].relativePath,
    );
    assert.equal(
      sha256(readFileSync(actualDiskPath)),
      secondRev.files[0].sha256,
      "registered SHA-256 must 100% match actual bytes on disk",
    );
    assert.equal(secondRev.files[0].sha256, sha256(contentV1));
  } finally {
    coreA.close();
    coreB.close();
    rmSync(dir, { recursive: true, force: true });
  }
});

test("R1 P0-3: 本地蒙皮旧输入产物在省略 expectedRevision 时仍被 409 拒绝，不污染新输入且不推进 Gate 1", () => {
  const dir = mkdtempSync(path.join(os.tmpdir(), "studio-r1-p0-3-"));
  const core = new StudioCore(path.join(dir, "registry"));
  try {
    const project = core.projectManage({
      action: "create",
      name: "P0-3 输入签名绑定",
      root: path.join(dir, "project"),
    });
    const glbA = core.importFiles(project.id, [
      { name: "model_a.glb", bytes: makeMinimalGlb("model-A") },
    ]);
    const glbB = core.importFiles(project.id, [
      { name: "model_b.glb", bytes: makeMinimalGlb("model-B") },
    ]);
    const run0 = createStandaloneCharacterRun(core, {
      projectId: project.id,
      templateId: "monster_vnext",
      characterName: "熔岩兽",
      archetype: "biped",
      sourceModelRevisionId: glbA.id,
    });

    // Intake A -> claim monster_rig_skinning on A
    const c1 = claimDagNode(core, {
      projectId: project.id,
      runId: run0.id,
      nodeKey: "monster_intake",
      agentId: "agent-intake",
    });
    const l1 = c1.dag!.find((n) => n.key === "monster_intake")!.lease!;
    submitDagNodeOutput(core, {
      projectId: project.id,
      runId: run0.id,
      nodeKey: "monster_intake",
      agentId: "agent-intake",
      attemptId: l1.attemptId,
      leaseGeneration: l1.leaseGeneration,
      revisionIds: [glbA.id],
    });
    const skinClaimed = claimDagNode(core, {
      projectId: project.id,
      runId: run0.id,
      nodeKey: "monster_rig_skinning",
      agentId: "local-monster-runner",
    });
    const skinLease = skinClaimed.dag!.find(
      (n) => n.key === "monster_rig_skinning",
    )!.lease!;

    // While skinning runs on A, re-submit intake with GLB B (different SHA -> changes upstream inputStamp!)
    const c2 = claimDagNode(core, {
      projectId: project.id,
      runId: run0.id,
      nodeKey: "monster_intake",
      agentId: "agent-intake-2",
    });
    const l2 = c2.dag!.find((n) => n.key === "monster_intake")!.lease!;
    submitDagNodeOutput(core, {
      projectId: project.id,
      runId: run0.id,
      nodeKey: "monster_intake",
      agentId: "agent-intake-2",
      attemptId: l2.attemptId,
      leaseGeneration: l2.leaseGeneration,
      revisionIds: [glbB.id],
    });

    // Prepare 3 local skinning outputs from old A attempt
    const blendPath = path.join(dir, "rig.blend");
    const npzPath = path.join(dir, "rig.npz");
    const repPath = path.join(dir, "gate1.json");
    writeFileSync(blendPath, FAKE_BLEND);
    writeFileSync(npzPath, FAKE_NPZ);
    writeFileSync(repPath, JSON.stringify({ passed: true }));
    const entries: BatchImportEntry[] = [
      {
        filePaths: [blendPath],
        fileNames: ["rig_vnext_geodesic.blend"],
        allowExternalCopy: true,
        name: "rig",
        runId: run0.id,
      },
      {
        filePaths: [npzPath],
        fileNames: ["vnext_rig_data.npz"],
        allowExternalCopy: true,
        name: "npz",
        runId: run0.id,
      },
      {
        filePaths: [repPath],
        fileNames: ["gate1_rig_report.json"],
        allowExternalCopy: true,
        name: "rep",
        runId: run0.id,
      },
    ];

    const assetsBefore = core.snapshot(project.id).assets.length;
    // Submit OMITTING expectedRevision via extraBatchEntries -> MUST 409 reject!
    assert.throws(
      () =>
        submitDagNodeOutput(
          core,
          {
            projectId: project.id,
            runId: run0.id,
            nodeKey: "monster_rig_skinning",
            agentId: "local-monster-runner",
            attemptId: skinLease.attemptId,
            leaseGeneration: skinLease.leaseGeneration,
            revisionIds: [],
          },
          entries,
        ),
      (err: unknown) => err instanceof StudioError && err.status === 409,
    );
    // Also OMITTING expectedRevision via external fileRefs -> MUST 409 reject!
    assert.throws(
      () =>
        submitDagNodeOutput(core, {
          projectId: project.id,
          runId: run0.id,
          nodeKey: "monster_rig_skinning",
          agentId: "local-monster-runner",
          attemptId: skinLease.attemptId,
          leaseGeneration: skinLease.leaseGeneration,
          fileRefs: [blendPath, npzPath, repPath],
        }),
      (err: unknown) => err instanceof StudioError && err.status === 409,
    );

    const after = core.snapshot(project.id);
    assert.equal(
      after.assets.length,
      assetsBefore,
      "rejected stale attempt must create 0 assets",
    );
    const runAfter = after.runs.find((r) => r.id === run0.id)!;
    const skinNode = runAfter.dag!.find(
      (n) => n.key === "monster_rig_skinning",
    )!;
    const gate1 = runAfter.dag!.find((n) => n.key === "monster_rig_gate")!;
    assert.notEqual(skinNode.status, "succeeded");
    assert.notEqual(gate1.status, "awaiting_review");
    assert.equal(runAfter.dagState!.monster!.sourceModelRevisionId, glbB.id);
  } finally {
    core.close();
    rmSync(dir, { recursive: true, force: true });
  }
});

test("R1 P1-1: 同游标绝不返回陈旧项目元数据 + relocate 旋转 syncEpoch 使增量与全量 exports[].path 一致", () => {
  const dir = mkdtempSync(path.join(os.tmpdir(), "studio-r1-p1-1-"));
  let renameBeforeBegin = false;
  const other = new StudioCore(path.join(dir, "registry"));
  let projectId = "";
  const core = new StudioCore(path.join(dir, "registry"), {
    onDbSql: (sql) => {
      if (renameBeforeBegin && sql === "BEGIN") {
        renameBeforeBegin = false;
        other.projectManage({
          action: "update",
          projectId,
          name: "after-rename",
        });
      }
    },
  });
  try {
    const project = core.projectManage({
      action: "create",
      name: "before-rename",
      root: path.join(dir, "project-v1"),
    });
    projectId = project.id;
    const rev = core.importFiles(project.id, [
      { name: "doc.txt", bytes: Buffer.from("export-me") },
    ]);
    core.exportBundle({
      projectId: project.id,
      revisionIds: [rev.id],
      idempotencyKey: "r1-p1-1-export",
    });
    let clientSnap = core.snapshot(project.id);

    // Concurrent rename fires AFTER registry lookup and BEFORE delta BEGIN
    renameBeforeBegin = true;
    const delta = core.snapshotDelta(project.id, clientSnap.sync);
    clientSnap = applySnapshotDelta(clientSnap, delta);
    const fullSnap = core.snapshot(project.id);
    assert.equal(clientSnap.project.name, "after-rename");
    assert.deepEqual(clientSnap, fullSnap);

    // Relocate directory -> syncEpoch must rotate so exports[0].path updates to new root!
    const newRoot = path.join(dir, "project-v2");
    renameSync(project.root, newRoot);
    core.projectManage({
      action: "relocate",
      projectId: project.id,
      root: newRoot,
    });
    const relocDelta = core.snapshotDelta(project.id, clientSnap.sync);
    assert.equal(relocDelta.mode, "full");
    clientSnap = applySnapshotDelta(clientSnap, relocDelta);
    const fullAfterReloc = core.snapshot(project.id);
    assert.equal(clientSnap.exports[0].path, fullAfterReloc.exports[0].path);
    assert.ok(clientSnap.exports[0].path.startsWith(realpathSync(newRoot)));
    assert.deepEqual(clientSnap, fullAfterReloc);
  } finally {
    core.close();
    other.close();
    rmSync(dir, { recursive: true, force: true });
  }
});

test("R1 P1-2: 缺失 liveSeq、滚动升级未归档心跳与窗口内缺失日志行均安全回退全量，绝不当 noop 推进游标", async () => {
  const dir = mkdtempSync(path.join(os.tmpdir(), "studio-r1-p1-2-"));
  const core = new StudioCore(path.join(dir, "registry"));
  try {
    const project = core.projectManage({
      action: "create",
      name: "P1-2 日志完整性",
      root: path.join(dir, "project"),
    });
    const src = core.importFiles(project.id, [
      { name: "s.png", bytes: TINY_PNG },
    ]);
    const run = createStandaloneCharacterRun(core, {
      projectId: project.id,
      sourceImageRevisionId: src.id,
    });
    const claimed = claimDagNode(core, {
      projectId: project.id,
      runId: run.id,
      nodeKey: "head_multiview",
      agentId: "agent-hb",
    });
    const lease = claimed.dag!.find((n) => n.key === "head_multiview")!.lease!;
    let clientSnap = core.snapshot(project.id);

    // 1. Heartbeat progress=41, query delta OMITTING liveSeq -> MUST fall back to full (never noop!)
    reportDagNodeProgress(core, {
      projectId: project.id,
      runId: run.id,
      nodeKey: "head_multiview",
      agentId: "agent-hb",
      attemptId: lease.attemptId,
      leaseGeneration: lease.leaseGeneration,
      progress: 41,
      message: "step-41",
    });
    const missingLiveDelta = core.snapshotDelta(project.id, {
      changeSeq: clientSnap.sync!.changeSeq,
      syncEpoch: clientSnap.sync!.syncEpoch,
      projectMetaSeq: clientSnap.sync!.projectMetaSeq,
    });
    assert.equal(missingLiveDelta.mode, "full");
    // Also via uiRequest query string missing liveSeq
    const uiMissingLive = (await uiRequest(core, {
      path: `/api/projects/${project.id}/delta?changeSeq=${clientSnap.sync!.changeSeq}&syncEpoch=${clientSnap.sync!.syncEpoch}`,
      method: "GET",
    })) as { mode: string };
    assert.equal(uiMissingLive.mode, "full");
    clientSnap = applySnapshotDelta(clientSnap, missingLiveDelta);
    assert.equal(
      clientSnap.runs[0].dag!.find((n) => n.key === "head_multiview")!.lease!
        .progress,
      41,
    );

    // 2. Rolling-upgrade simulation: legacy writer updates dag_node_heartbeats to 72 & bumps liveSeq
    // WITHOUT writing live_commits/live_change_runs, then new server creates a canvas!
    const rawDb = new DatabaseSync(
      path.join(project.root, ".game-studio", "studio.db"),
    );
    try {
      const hbRow = rawDb
        .prepare("SELECT id, data FROM dag_node_heartbeats WHERE run_id=?")
        .get(run.id) as { id: string; data: string };
      const hb = JSON.parse(hbRow.data);
      hb.progress = 72;
      hb.message = "legacy-72";
      rawDb
        .prepare("UPDATE dag_node_heartbeats SET data=? WHERE id=?")
        .run(JSON.stringify(hb), hbRow.id);
      const nextLive =
        Number(
          (
            rawDb
              .prepare("SELECT value FROM meta WHERE key='liveSeq'")
              .get() as { value: string }
          ).value,
        ) + 1;
      rawDb
        .prepare("UPDATE meta SET value=? WHERE key='liveSeq'")
        .run(String(nextLive));
    } finally {
      rawDb.close();
    }
    core.canvasManage({
      projectId: project.id,
      action: "create",
      name: "滚动升级后画布",
    });
    const rollingDelta = core.snapshotDelta(project.id, clientSnap.sync);
    clientSnap = applySnapshotDelta(clientSnap, rollingDelta);
    const fullAfterRolling = core.snapshot(project.id);
    assert.equal(
      clientSnap.runs[0].dag!.find((n) => n.key === "head_multiview")!.lease!
        .progress,
      72,
    );
    assert.deepEqual(clientSnap, fullAfterRolling);

    // 3. Missing single entity_changes row inside window -> MUST fall back to full!
    const asset = clientSnap.assets[0];
    core.assetManage({
      projectId: project.id,
      assetId: asset.id,
      expectedRevision: asset.revision,
      name: "改名后资产",
    });
    const rawDb2 = new DatabaseSync(
      path.join(project.root, ".game-studio", "studio.db"),
    );
    try {
      rawDb2
        .prepare(
          "DELETE FROM entity_changes WHERE entity_type='assets' AND entity_id=?",
        )
        .run(asset.id);
    } finally {
      rawDb2.close();
    }
    const gapDelta = core.snapshotDelta(project.id, clientSnap.sync);
    assert.equal(gapDelta.mode, "full");
    assert.equal(gapDelta.reason, "delta_log_incomplete");
    clientSnap = applySnapshotDelta(clientSnap, gapDelta);
    assert.deepEqual(clientSnap, core.snapshot(project.id));
    assert.equal(
      clientSnap.assets.find((a) => a.id === asset.id)!.name,
      "改名后资产",
    );
  } finally {
    core.close();
    rmSync(dir, { recursive: true, force: true });
  }
});

test("R1 P1-3: 阶段 1 旧库首次纯读严格执行 0 条 DDL、触发器保持 0，首个写操作后平滑迁移", () => {
  const dir = mkdtempSync(path.join(os.tmpdir(), "studio-r1-p1-3-"));
  const setupCore = new StudioCore(path.join(dir, "registry"));
  let projectId = "";
  let projectRoot = "";
  try {
    const p = setupCore.projectManage({
      action: "create",
      name: "Stage1 旧库",
      root: path.join(dir, "project"),
    });
    projectId = p.id;
    projectRoot = p.root;
    setupCore.importFiles(p.id, [{ name: "a.png", bytes: TINY_PNG }]);
  } finally {
    setupCore.close();
  }

  // Strip Stage 2 tables & all triggers to recreate an exact Stage 1 DB schema!
  const dbPath = path.join(projectRoot, ".game-studio", "studio.db");
  const raw = new DatabaseSync(dbPath);
  try {
    const triggers = raw
      .prepare("SELECT name FROM sqlite_master WHERE type='trigger'")
      .all() as Array<{ name: string }>;
    for (const t of triggers) raw.exec(`DROP TRIGGER IF EXISTS ${t.name}`);
    raw.exec("DROP TABLE IF EXISTS entity_changes");
    raw.exec("DROP TABLE IF EXISTS change_commits");
    raw.exec("DROP TABLE IF EXISTS live_change_runs");
    raw.exec("DROP TABLE IF EXISTS live_commits");
    raw.exec("DROP INDEX IF EXISTS idx_revisions_asset_id");
    raw.prepare("DELETE FROM meta WHERE key='syncEpoch'").run();
  } finally {
    raw.close();
  }

  const sqls: string[] = [];
  const readerCore = new StudioCore(path.join(dir, "registry"), {
    onDbSql: (sql) => sqls.push(sql),
  });
  try {
    const cursor = projectChangeVersion(readerCore, projectId);
    const snap = readerCore.snapshot(projectId);
    const delta = readerCore.snapshotDelta(projectId, snap.sync);
    assert.equal(delta.mode, "full");
    assert.equal(readerCore.listRunningTasks(projectId).tasks.length, 0);
    assert.equal(
      readerCore.searchAssets(projectId, { query: "", cursor: 0, limit: 10 })
        .total,
      1,
    );

    // Verify ZERO DDL SQL ran on pure reads and trigger count is STILL 0!
    const ddlSqls = sqls.filter((s) =>
      /\b(CREATE\s+TRIGGER|CREATE\s+TABLE|CREATE\s+INDEX)\b/i.test(s),
    );
    assert.deepEqual(
      ddlSqls,
      [],
      "pure reads on Stage 1 DB must execute 0 DDL",
    );

    const roDb = new DatabaseSync(dbPath, { readOnly: true });
    try {
      const trigCount = Number(
        (
          roDb
            .prepare(
              "SELECT COUNT(*) AS n FROM sqlite_master WHERE type='trigger'",
            )
            .get() as { n: number }
        ).n,
      );
      assert.equal(trigCount, 0);
    } finally {
      roDb.close();
    }

    // First write migrates cleanly & rotates syncEpoch
    readerCore.canvasManage({
      projectId,
      action: "create",
      name: "迁移后首个画布",
    });
    const afterWriteCursor = projectChangeVersion(readerCore, projectId);
    assert.notEqual(afterWriteCursor.syncEpoch, cursor.syncEpoch);

    const roDb2 = new DatabaseSync(dbPath, { readOnly: true });
    try {
      const trigCount = Number(
        (
          roDb2
            .prepare(
              "SELECT COUNT(*) AS n FROM sqlite_master WHERE type='trigger'",
            )
            .get() as { n: number }
        ).n,
      );
      assert.ok(trigCount >= 24);
    } finally {
      roDb2.close();
    }
  } finally {
    readerCore.close();
    rmSync(dir, { recursive: true, force: true });
  }
});

test("R1 P1-4: context 冻结与写事务之间文档从 aaa -> bbb -> ccc 连续改写，prompt / inputSnapshot SHA / revisions SHA 三者严格同属 ccc", () => {
  const dir = mkdtempSync(path.join(os.tmpdir(), "studio-r1-p1-4-"));
  let docDiskPath = "";
  let overwriteOnWriteTx = false;
  const core = new StudioCore(path.join(dir, "registry"), {
    onDbSql: (sql) => {
      if (overwriteOnWriteTx && sql === "BEGIN IMMEDIATE") {
        overwriteOnWriteTx = false;
        writeFileSync(docDiskPath, "ccc", "utf8");
      }
    },
  });
  try {
    const project = core.projectManage({
      action: "create",
      name: "P1-4 context 一致性",
      root: path.join(dir, "project"),
    });
    const docPath = path.join(project.root, "design.md");
    writeFileSync(docPath, "aaa", "utf8");
    const rev = core.importPaths(project.id, ["design.md"]);
    docDiskPath = path.join(project.root, rev.files[0].relativePath);
    const canvasId = core.snapshot(project.id).canvases[0].id;
    core.canvasPatch({
      projectId: project.id,
      canvasId,
      target: "graph",
      expectedRevision: 0,
      ops: [
        {
          op: "add",
          node: {
            id: "n_doc",
            type: "asset",
            position: { x: 0, y: 0 },
            data: { title: "设计稿", assetId: rev.assetId, revisionId: rev.id },
          },
        },
      ],
    });

    // External edit aaa -> bbb; hook will overwrite to ccc right before Phase 2 BEGIN IMMEDIATE!
    writeFileSync(docDiskPath, "bbb", "utf8");
    overwriteOnWriteTx = true;

    const ctx = core.context(project.id, canvasId, ["n_doc"]);
    const shaCcc = sha256("ccc");
    assert.ok(
      ctx.inputSnapshot.prompt.includes("ccc"),
      `prompt must reflect final ccc, got: ${ctx.inputSnapshot.prompt}`,
    );
    assert.ok(!ctx.inputSnapshot.prompt.includes("bbb"));
    assert.equal(ctx.inputSnapshot.items[0].files![0].sha256, shaCcc);
    assert.equal(ctx.revisions[0].files[0].sha256, shaCcc);
  } finally {
    core.close();
    rmSync(dir, { recursive: true, force: true });
  }
});

test("R1 P1-5: 同尺寸合法编辑后首次桥接总读 ≤ 2.1× 文件大小（非 3×），且 200 MiB 400 片 @ 160ms 慢桥一次完成不断链", async () => {
  const dir = mkdtempSync(path.join(os.tmpdir(), "studio-r1-p1-5-"));
  let verifyBytes = 0;
  let chunkBytes = 0;
  const core = new StudioCore(path.join(dir, "registry"), {
    onVerifyBytesRead: (b) => {
      verifyBytes += b;
    },
    onChunkBytesRead: (b) => {
      chunkBytes += b;
    },
  });
  try {
    const project = core.projectManage({
      action: "create",
      name: "P1-5 首次编辑与慢桥",
      root: path.join(dir, "project"),
    });
    const sz = 4 * 1024 * 1024; // 4 MiB => 8 chunks of 512 KiB
    const filePath = path.join(project.root, "editable-4m.txt");
    writeFileSync(filePath, Buffer.alloc(sz, "A"));
    const rev = core.importPaths(project.id, ["editable-4m.txt"]);

    // Legitimate same-size edit on disk BEFORE first transfer
    const editedBytes = Buffer.alloc(sz, "B");
    writeFileSync(filePath, editedBytes);
    verifyBytes = 0;
    chunkBytes = 0;

    const route = `/api/projects/${project.id}/files/${rev.id}/0`;
    const meta = (await uiRequest(core, {
      path: `${route}/http`,
      method: "GET",
    })) as { transferId: string; sha256: string; total: number };
    assert.equal(meta.sha256, sha256(editedBytes));
    let off = 0;
    while (true) {
      const ch = (await uiRequest(core, {
        path: route,
        method: "GET",
        offset: off,
        transferId: meta.transferId,
      })) as { next: number; eof: boolean };
      off = ch.next;
      if (ch.eof) break;
    }
    // Phase 1 verified once (1x) + Phase 2 reused identity (0x) + bridge chunks (1x) => total 2.0x (NOT 3.0x)!
    assert.equal(
      verifyBytes,
      sz,
      `verify read after edit must be 1x (${sz}), got ${verifyBytes}`,
    );
    assert.equal(chunkBytes, sz);
    assert.ok(verifyBytes + chunkBytes <= sz * 2.05);

    // Slow bridge simulation: 400 chunks @ 160ms/chunk = 64s active transfer on default AssetTransferManager!
    // Use a 400-byte file with chunkSize=1 so we simulate 400 exact roundtrips with virtual clock (+160ms each) fast!
    const slowFile = path.join(project.root, "slow-400.txt");
    writeFileSync(slowFile, Buffer.alloc(400, "S"));
    const slowRev = core.importPaths(project.id, ["slow-400.txt"]);
    const verified = core.assetFileVerified(project.id, slowRev.id, 0);
    let clock = 1_000_000;
    const mgr = new AssetTransferManager({ now: () => clock });
    const failFn = (m: string, status = 400, code?: string): never => {
      throw new StudioError(status, m, code);
    };
    const handle = mgr.open({
      projectId: project.id,
      revisionId: slowRev.id,
      index: 0,
      projectRoot: verified.projectRoot,
      filePath: verified.file,
      identity: verified.identity,
      metadata: verified.metadata,
      failFn,
    });
    let offset = 0;
    let reads = 0;
    while (true) {
      clock += 160; // 160ms per chunk => 64s total across 400 chunks!
      const res = mgr.readChunk({
        handleId: handle.handleId,
        projectId: project.id,
        revisionId: slowRev.id,
        index: 0,
        offset,
        chunkSize: 1,
        failFn,
      });
      reads++;
      offset = res.next;
      if (res.eof) break;
    }
    assert.equal(reads, 400);
    assert.equal(mgr.getStats().activeHandles, 0);
  } finally {
    core.close();
    rmSync(dir, { recursive: true, force: true });
  }
});

test("R1 P1-6: MCP 分块上传 commit 前篡改 0.part 必须拒绝 + 解码前超长拦截 + 未 abort 断连后台自动回收 .part", async () => {
  const dir = mkdtempSync(path.join(os.tmpdir(), "studio-r1-p1-6-"));
  const core = new StudioCore(path.join(dir, "registry"));
  try {
    const project = core.projectManage({
      action: "create",
      name: "P1-6 分块上传校验与清理",
      root: path.join(dir, "project"),
    });
    const init = (await uiRequest(core, {
      path: `/api/projects/${project.id}/import/session`,
      method: "POST",
      body: { files: [{ name: "tamper.txt", sizeBytes: 3 }] },
    })) as { sessionId: string };
    await uiRequest(core, {
      path: `/api/projects/${project.id}/import/chunk`,
      method: "POST",
      body: {
        sessionId: init.sessionId,
        fileIndex: 0,
        offset: 0,
        base64: Buffer.from("abc").toString("base64"),
      },
    });

    // Tamper 0.part in-place (same size: abc -> xyz) before commit!
    const workDir = path.join(project.root, ".game-studio", "work");
    const uploadDir = path.join(workDir, `.upload-${init.sessionId}`);
    writeFileSync(path.join(uploadDir, "0.part"), "xyz", "utf8");

    await assert.rejects(
      () =>
        uiRequest(core, {
          path: `/api/projects/${project.id}/import/commit`,
          method: "POST",
          body: { sessionId: init.sessionId },
        }),
      (err: unknown) =>
        err instanceof StudioError &&
        err.status === 409 &&
        err.code === "UPLOAD_STAGED_TAMPERED",
    );
    assert.equal(core.snapshot(project.id).assets.length, 0);
    assert.equal(existsSync(uploadDir), false);

    // Oversized Base64 chunk rejected upfront
    const init2 = (await uiRequest(core, {
      path: `/api/projects/${project.id}/import/session`,
      method: "POST",
      body: { files: [{ name: "big.txt", sizeBytes: 2 * 1024 * 1024 }] },
    })) as { sessionId: string };
    await assert.rejects(
      () =>
        uiRequest(core, {
          path: `/api/projects/${project.id}/import/chunk`,
          method: "POST",
          body: {
            sessionId: init2.sessionId,
            fileIndex: 0,
            offset: 0,
            base64: "A".repeat(2 * 1024 * 1024),
          },
        }),
      /大小无效/,
    );

    // Background unref'd timer sweeps abandoned sessions WITHOUT any abort or API poll
    const mgr = new BoundedUploadSessionManager({
      idleTimeoutMs: 40,
      ttlMs: 200,
      sweepIntervalMs: 25,
    });
    const failFn = (m: string, status = 400, code?: string): never => {
      throw new StudioError(status, m, code);
    };
    const s = mgr.create({
      projectId: project.id,
      projectWorkDir: workDir,
      files: [{ name: "abandoned.txt", sizeBytes: 16 }],
      failFn,
    });
    mgr.appendChunk({
      projectId: project.id,
      sessionId: s.sessionId,
      fileIndex: 0,
      offset: 0,
      base64: Buffer.from("01234567").toString("base64"),
      failFn,
    });
    const abandonedDir = path.join(workDir, `.upload-${s.sessionId}`);
    assert.equal(existsSync(path.join(abandonedDir, "0.part")), true);

    await new Promise((r) => setTimeout(r, 140));
    assert.equal(
      existsSync(abandonedDir),
      false,
      "background sweep timer must reclaim abandoned .upload-* dir without abort",
    );
    mgr.clear();
  } finally {
    core.close();
    rmSync(dir, { recursive: true, force: true });
  }
});

test("R1 P1-7: exportBundle 在 rename 后、INSERT INTO exports 抛错回滚时彻底清理 exports/ 下孤儿目录", () => {
  const dir = mkdtempSync(path.join(os.tmpdir(), "studio-r1-p1-7-"));
  let failExportsInsert = false;
  const core = new StudioCore(path.join(dir, "registry"), {
    onDbSql: (sql) => {
      if (failExportsInsert && sql.includes("INSERT INTO exports")) {
        failExportsInsert = false;
        throw new Error("SQLITE_FULL: database or disk is full");
      }
    },
  });
  try {
    const project = core.projectManage({
      action: "create",
      name: "P1-7 导出回滚清理",
      root: path.join(dir, "project"),
    });
    const rev = core.importFiles(project.id, [
      { name: "asset.txt", bytes: Buffer.from("bundle-me") },
    ]);

    failExportsInsert = true;
    assert.throws(
      () =>
        core.exportBundle({
          projectId: project.id,
          revisionIds: [rev.id],
          idempotencyKey: "r1-p1-7-fail-key",
        }),
      /SQLITE_FULL/,
    );

    assert.equal(core.snapshot(project.id).exports.length, 0);
    const exportsDir = path.join(project.root, ".game-studio", "exports");
    const orphanExports = existsSync(exportsDir) ? readdirSync(exportsDir) : [];
    assert.deepEqual(
      orphanExports,
      [],
      "rolled-back exportBundle must leave 0 orphan directories in .game-studio/exports/",
    );
  } finally {
    core.close();
    rmSync(dir, { recursive: true, force: true });
  }
});

test("R2 P1 双向对照：合法重做蒙皮（updateMonsterConfig 换模型 / 重交 intake / Gate 1 返修）新租约提交均成功清除 stale，中途换输入原租约仍 409 拒绝", () => {
  const dir = mkdtempSync(path.join(os.tmpdir(), "studio-r2-p1-redo-"));
  const core = new StudioCore(path.join(dir, "registry"));
  try {
    const project = core.projectManage({
      action: "create",
      name: "R2 合法重做对照",
      root: path.join(dir, "project"),
    });
    const glbA = core.importFiles(project.id, [
      { name: "m_a.glb", bytes: makeMinimalGlb("redo-A") },
    ]);
    const glbB = core.importFiles(project.id, [
      { name: "m_b.glb", bytes: makeMinimalGlb("redo-B") },
    ]);
    const glbC = core.importFiles(project.id, [
      { name: "m_c.glb", bytes: makeMinimalGlb("redo-C") },
    ]);
    const run0 = createStandaloneCharacterRun(core, {
      projectId: project.id,
      templateId: "monster_vnext",
      characterName: "重做测试兽",
      archetype: "biped",
      sourceModelRevisionId: glbA.id,
    });

    const makeSkinEntries = (
      attemptId: string,
      tag: string,
    ): BatchImportEntry[] => {
      const attemptDir = path.join(
        project.root,
        "scratch",
        "work",
        run0.id,
        "vnext",
        attemptId,
      );
      mkdirSync(attemptDir, { recursive: true });
      const blendPath = path.join(attemptDir, "rig_vnext_geodesic.blend");
      const npzPath = path.join(attemptDir, "vnext_rig_data.npz");
      const repPath = path.join(attemptDir, "gate1_rig_report.json");
      writeFileSync(blendPath, Buffer.concat([FAKE_BLEND, Buffer.from(tag)]));
      writeFileSync(npzPath, Buffer.concat([FAKE_NPZ, Buffer.from(tag)]));
      writeFileSync(repPath, JSON.stringify({ passed: true, tag }));
      return [
        {
          filePaths: [blendPath],
          fileNames: ["rig_vnext_geodesic.blend"],
          allowExternalCopy: true,
          name: `rig-${tag}`,
          runId: run0.id,
        },
        {
          filePaths: [npzPath],
          fileNames: ["vnext_rig_data.npz"],
          allowExternalCopy: true,
          name: `npz-${tag}`,
          runId: run0.id,
        },
        {
          filePaths: [repPath],
          fileNames: ["gate1_rig_report.json"],
          allowExternalCopy: true,
          name: `rep-${tag}`,
          runId: run0.id,
        },
      ];
    };

    // Initial A intake -> first skinning submit -> Gate 1 awaiting_review
    const intakeClaimA = claimDagNode(core, {
      projectId: project.id,
      runId: run0.id,
      nodeKey: "monster_intake",
      agentId: "agent-intake",
    });
    const intakeLeaseA = intakeClaimA.dag!.find(
      (n) => n.key === "monster_intake",
    )!.lease!;
    submitDagNodeOutput(core, {
      projectId: project.id,
      runId: run0.id,
      nodeKey: "monster_intake",
      agentId: "agent-intake",
      attemptId: intakeLeaseA.attemptId,
      leaseGeneration: intakeLeaseA.leaseGeneration,
      revisionIds: [glbA.id],
    });
    const skinClaim1 = claimDagNode(core, {
      projectId: project.id,
      runId: run0.id,
      nodeKey: "monster_rig_skinning",
      agentId: "local-monster-runner",
    });
    const skinLease1 = skinClaim1.dag!.find(
      (n) => n.key === "monster_rig_skinning",
    )!.lease!;
    const afterSkin1 = submitDagNodeOutput(
      core,
      {
        projectId: project.id,
        runId: run0.id,
        nodeKey: "monster_rig_skinning",
        agentId: "local-monster-runner",
        attemptId: skinLease1.attemptId,
        leaseGeneration: skinLease1.leaseGeneration,
        expectedRevision: skinClaim1.revision,
        revisionIds: [],
      },
      makeSkinEntries(skinLease1.attemptId!, "attempt-1"),
    );
    assert.equal(
      afterSkin1.dag!.find((n) => n.key === "monster_rig_gate")!.status,
      "awaiting_review",
    );

    // Path ①: updateMonsterConfig swaps GLB A -> GLB B (marks monster_rig_skinning stale=true)
    const afterSwapB = updateMonsterConfig(core, {
      projectId: project.id,
      runId: run0.id,
      sourceModelRevisionId: glbB.id,
      expectedRevision: afterSkin1.revision,
    });
    assert.equal(
      afterSwapB.dag!.find((n) => n.key === "monster_rig_skinning")!.stale,
      true,
    );

    const skinClaim2 = claimDagNode(core, {
      projectId: project.id,
      runId: run0.id,
      nodeKey: "monster_rig_skinning",
      agentId: "local-monster-runner",
      expectedRevision: afterSwapB.revision,
    });
    const skinNode2Claimed = skinClaim2.dag!.find(
      (n) => n.key === "monster_rig_skinning",
    )!;
    const skinLease2 = skinNode2Claimed.lease!;
    assert.equal(skinLease2.claimedInputStamp, skinNode2Claimed.inputStamp);

    const afterSkin2 = submitDagNodeOutput(
      core,
      {
        projectId: project.id,
        runId: run0.id,
        nodeKey: "monster_rig_skinning",
        agentId: "local-monster-runner",
        attemptId: skinLease2.attemptId,
        leaseGeneration: skinLease2.leaseGeneration,
        expectedRevision: skinClaim2.revision,
        revisionIds: [],
      },
      makeSkinEntries(skinLease2.attemptId!, "attempt-2-B"),
    );
    const skinNode2Done = afterSkin2.dag!.find(
      (n) => n.key === "monster_rig_skinning",
    )!;
    const gate1AfterB = afterSkin2.dag!.find(
      (n) => n.key === "monster_rig_gate",
    )!;
    assert.equal(skinNode2Done.status, "succeeded");
    assert.equal(skinNode2Done.stale, false);
    assert.equal(
      skinNode2Done.completedInputStamp,
      skinNode2Claimed.inputStamp,
    );
    assert.equal(gate1AfterB.status, "awaiting_review");
    assert.equal(gate1AfterB.stale, false);

    // Path ②: Re-submit monster_intake with GLB C -> re-claim & submit skinning succeeds
    const intakeClaimC = claimDagNode(core, {
      projectId: project.id,
      runId: run0.id,
      nodeKey: "monster_intake",
      agentId: "agent-intake-c",
    });
    const intakeLeaseC = intakeClaimC.dag!.find(
      (n) => n.key === "monster_intake",
    )!.lease!;
    const afterIntakeC = submitDagNodeOutput(core, {
      projectId: project.id,
      runId: run0.id,
      nodeKey: "monster_intake",
      agentId: "agent-intake-c",
      attemptId: intakeLeaseC.attemptId,
      leaseGeneration: intakeLeaseC.leaseGeneration,
      revisionIds: [glbC.id],
    });
    assert.equal(
      afterIntakeC.dag!.find((n) => n.key === "monster_rig_skinning")!.stale,
      true,
    );

    const skinClaim3 = claimDagNode(core, {
      projectId: project.id,
      runId: run0.id,
      nodeKey: "monster_rig_skinning",
      agentId: "local-monster-runner",
      expectedRevision: afterIntakeC.revision,
    });
    const skinLease3 = skinClaim3.dag!.find(
      (n) => n.key === "monster_rig_skinning",
    )!.lease!;
    const afterSkin3 = submitDagNodeOutput(
      core,
      {
        projectId: project.id,
        runId: run0.id,
        nodeKey: "monster_rig_skinning",
        agentId: "local-monster-runner",
        attemptId: skinLease3.attemptId,
        leaseGeneration: skinLease3.leaseGeneration,
        expectedRevision: skinClaim3.revision,
        revisionIds: [],
      },
      makeSkinEntries(skinLease3.attemptId!, "attempt-3-C"),
    );
    assert.equal(
      afterSkin3.dag!.find((n) => n.key === "monster_rig_skinning")!.status,
      "succeeded",
    );
    assert.equal(
      afterSkin3.dag!.find((n) => n.key === "monster_rig_skinning")!.stale,
      false,
    );

    // Path ③: Gate 1 request_changes -> re-claim & submit skinning succeeds
    const afterReject = decideDagGate(core, {
      projectId: project.id,
      runId: run0.id,
      nodeKey: "monster_rig_gate",
      decision: "request_changes",
      comment: "肩部权重需要微调",
      expectedRevision: afterSkin3.revision,
    });
    assert.equal(
      afterReject.dag!.find((n) => n.key === "monster_rig_skinning")!.stale,
      true,
    );

    const skinClaim4 = claimDagNode(core, {
      projectId: project.id,
      runId: run0.id,
      nodeKey: "monster_rig_skinning",
      agentId: "local-monster-runner",
      expectedRevision: afterReject.revision,
    });
    const skinLease4 = skinClaim4.dag!.find(
      (n) => n.key === "monster_rig_skinning",
    )!.lease!;
    const afterSkin4 = submitDagNodeOutput(
      core,
      {
        projectId: project.id,
        runId: run0.id,
        nodeKey: "monster_rig_skinning",
        agentId: "local-monster-runner",
        attemptId: skinLease4.attemptId,
        leaseGeneration: skinLease4.leaseGeneration,
        expectedRevision: skinClaim4.revision,
        revisionIds: [],
      },
      makeSkinEntries(skinLease4.attemptId!, "attempt-4-rework"),
    );
    assert.equal(
      afterSkin4.dag!.find((n) => n.key === "monster_rig_skinning")!.status,
      "succeeded",
    );
    assert.equal(
      afterSkin4.dag!.find((n) => n.key === "monster_rig_skinning")!.stale,
      false,
    );

    // Negative guard ④: Claim on current input C, then mid-flight intake swap to A -> old lease MUST 409 (with & without expectedRevision)!
    const skinClaim5 = claimDagNode(core, {
      projectId: project.id,
      runId: run0.id,
      nodeKey: "monster_rig_skinning",
      agentId: "local-monster-runner",
    });
    const skinLease5 = skinClaim5.dag!.find(
      (n) => n.key === "monster_rig_skinning",
    )!.lease!;
    const intakeClaimA2 = claimDagNode(core, {
      projectId: project.id,
      runId: run0.id,
      nodeKey: "monster_intake",
      agentId: "agent-intake-midflight",
    });
    const intakeLeaseA2 = intakeClaimA2.dag!.find(
      (n) => n.key === "monster_intake",
    )!.lease!;
    submitDagNodeOutput(core, {
      projectId: project.id,
      runId: run0.id,
      nodeKey: "monster_intake",
      agentId: "agent-intake-midflight",
      attemptId: intakeLeaseA2.attemptId,
      leaseGeneration: intakeLeaseA2.leaseGeneration,
      revisionIds: [glbA.id],
    });
    const staleEntries = makeSkinEntries(
      skinLease5.attemptId!,
      "attempt-5-stale",
    );
    assert.throws(
      () =>
        submitDagNodeOutput(
          core,
          {
            projectId: project.id,
            runId: run0.id,
            nodeKey: "monster_rig_skinning",
            agentId: "local-monster-runner",
            attemptId: skinLease5.attemptId,
            leaseGeneration: skinLease5.leaseGeneration,
            revisionIds: [],
          },
          staleEntries,
        ),
      (err: unknown) => err instanceof StudioError && err.status === 409,
    );
    assert.throws(
      () =>
        submitDagNodeOutput(
          core,
          {
            projectId: project.id,
            runId: run0.id,
            nodeKey: "monster_rig_skinning",
            agentId: "local-monster-runner",
            attemptId: skinLease5.attemptId,
            leaseGeneration: skinLease5.leaseGeneration,
            expectedRevision: skinClaim5.revision,
            revisionIds: [],
          },
          staleEntries,
        ),
      (err: unknown) => err instanceof StudioError && err.status === 409,
    );
  } finally {
    core.close();
    rmSync(dir, { recursive: true, force: true });
  }
});

test("R2 边界打磨：upload-sessions 对 1 MiB + 1..5 字节超限单片全部在 Buffer.from 解码前精确拒绝", () => {
  const dir = mkdtempSync(path.join(os.tmpdir(), "studio-r2-b64-cap-"));
  const mgr = new BoundedUploadSessionManager();
  const failFn = (m: string, status = 400, code?: string): never => {
    throw new StudioError(status, m, code);
  };
  const origFrom = Buffer.from;
  try {
    const oneMiB = 1024 * 1024;
    for (const extra of [1, 2, 3, 4, 5]) {
      const encoded = origFrom(Buffer.alloc(oneMiB + extra, 65)).toString(
        "base64",
      );
      const s = mgr.create({
        projectId: "p1",
        projectWorkDir: dir,
        files: [{ name: `over_${extra}.txt`, sizeBytes: oneMiB + extra }],
        failFn,
      });
      let base64Decodes = 0;
      Buffer.from = ((...args: unknown[]) => {
        if (args[1] === "base64") base64Decodes++;
        return Reflect.apply(origFrom, Buffer, args) as Buffer;
      }) as typeof Buffer.from;
      try {
        assert.throws(
          () =>
            mgr.appendChunk({
              projectId: "p1",
              sessionId: s.sessionId,
              fileIndex: 0,
              offset: 0,
              base64: encoded,
              failFn,
            }),
          (err: unknown) => err instanceof StudioError && err.status === 400,
        );
      } finally {
        Buffer.from = origFrom;
      }
      assert.equal(
        base64Decodes,
        0,
        `1 MiB + ${extra} bytes chunk must be rejected BEFORE Buffer.from(..., 'base64')`,
      );
    }
  } finally {
    Buffer.from = origFrom;
    mgr.clear();
    rmSync(dir, { recursive: true, force: true });
  }
});
