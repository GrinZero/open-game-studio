import { test } from "node:test";
import assert from "node:assert/strict";
import {
  existsSync,
  mkdtempSync,
  readdirSync,
  rmSync,
  writeFileSync,
} from "node:fs";
import os from "node:os";
import path from "node:path";
import {
  StudioCore,
  StudioError,
  type BatchImportEntry,
} from "../src/server/core.js";
import {
  claimDagNode,
  createStandaloneCharacterRun,
  submitDagNodeOutput,
} from "../src/server/character-workflow.js";

const TINY_PNG = Buffer.from(
  "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aM2cAAAAASUVORK5CYII=",
  "base64",
);
const FAKE_BLEND = Buffer.from("BLENDER-v306-BATCH-COMMIT-TEST");
const FAKE_NPZ = Buffer.concat([
  Buffer.from([0x50, 0x4b, 0x03, 0x04]),
  Buffer.alloc(32, 1),
]);

function makeMinimalGlb(): Buffer {
  const jsonText = JSON.stringify({ asset: { version: "2.0" } });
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

test("A1 批提交：外部 4 个 fileRefs 与本地蒙皮 5 项产物均合并为单次原子提交（changeSeq +1、state.json 导出 1 次）", async () => {
  const dir = mkdtempSync(path.join(os.tmpdir(), "studio-stage2-a1-batch-"));
  let exportCount = 0;
  const core = new StudioCore(path.join(dir, "registry"), {
    onStateExportWrite: () => {
      exportCount++;
    },
  });
  try {
    const project = core.projectManage({
      action: "create",
      name: "A1 批提交",
      root: path.join(dir, "project"),
    });
    const srcRev = core.importFiles(project.id, [
      { name: "source.png", bytes: TINY_PNG },
    ]);
    const run = createStandaloneCharacterRun(core, {
      projectId: project.id,
      sourceImageRevisionId: srcRev.id,
    });
    const claimed = claimDagNode(core, {
      projectId: project.id,
      runId: run.id,
      nodeKey: "head_multiview",
      agentId: "agent-batch",
    });
    const lease = claimed.dag!.find((n) => n.key === "head_multiview")!.lease!;

    // Stage 4 external files for head_multiview
    const extDir = path.join(dir, "ext-views");
    const refs: string[] = [];
    for (const slot of ["front", "left", "right", "back"]) {
      const p = path.join(dir, `${slot}.png`);
      // Distinct bytes so each registers as its own asset
      writeFileSync(p, Buffer.concat([TINY_PNG, Buffer.from(slot)]));
      refs.push(p);
    }
    void extDir;

    await core.flushProjectExports(project.id);
    const seqBefore = core.readSyncCursor(project.id).changeSeq;
    exportCount = 0;
    const submitted = submitDagNodeOutput(core, {
      projectId: project.id,
      runId: run.id,
      nodeKey: "head_multiview",
      agentId: "agent-batch",
      attemptId: lease.attemptId,
      leaseGeneration: lease.leaseGeneration,
      fileRefs: refs,
      expectedRevision: claimed.revision,
    });
    await core.flushProjectExports(project.id);
    const seqAfter = core.readSyncCursor(project.id).changeSeq;
    assert.equal(
      seqAfter - seqBefore,
      1,
      "4 external fileRefs + node update must commit in exactly 1 changeSeq",
    );
    assert.equal(
      exportCount,
      1,
      "4 external fileRefs + node update must trigger exactly 1 state.json export",
    );
    const node = submitted.dag!.find((n) => n.key === "head_multiview")!;
    assert.equal(node.status, "succeeded");
    assert.equal(node.outputRevisionIds.length, 4);

    // 5-artifact local skinning batch commit via extraBatchEntries on Monster vNext run
    const glbRev = core.importFiles(project.id, [
      { name: "monster.glb", bytes: makeMinimalGlb() },
    ]);
    const mRun = createStandaloneCharacterRun(core, {
      projectId: project.id,
      templateId: "monster_vnext",
      sourceModelRevisionId: glbRev.id,
      characterName: "石像鬼",
      archetype: "biped",
    });
    const intakeClaim = claimDagNode(core, {
      projectId: project.id,
      runId: mRun.id,
      nodeKey: "monster_intake",
      agentId: "runner-1",
    });
    const intakeLease = intakeClaim.dag!.find(
      (n) => n.key === "monster_intake",
    )!.lease!;
    submitDagNodeOutput(core, {
      projectId: project.id,
      runId: mRun.id,
      nodeKey: "monster_intake",
      agentId: "runner-1",
      attemptId: intakeLease.attemptId,
      leaseGeneration: intakeLease.leaseGeneration,
      revisionIds: [glbRev.id],
    });
    const skinClaim = claimDagNode(core, {
      projectId: project.id,
      runId: mRun.id,
      nodeKey: "monster_rig_skinning",
      agentId: "local-monster-runner",
    });
    const skinLease = skinClaim.dag!.find(
      (n) => n.key === "monster_rig_skinning",
    )!.lease!;

    const skinFiles = [
      {
        path: path.join(dir, "out_preview.glb"),
        name: "rig_preview.glb",
        bytes: makeMinimalGlb(),
      },
      {
        path: path.join(dir, "out_rig.blend"),
        name: "rig_vnext_geodesic.blend",
        bytes: FAKE_BLEND,
      },
      {
        path: path.join(dir, "out_data.npz"),
        name: "vnext_rig_data.npz",
        bytes: FAKE_NPZ,
      },
      {
        path: path.join(dir, "out_pads.json"),
        name: "contact_pads.json",
        bytes: Buffer.from('{"pads":[]}'),
      },
      {
        path: path.join(dir, "out_gate1.json"),
        name: "gate1_rig_report.json",
        bytes: Buffer.from('{"passed":true}'),
      },
    ];
    for (const f of skinFiles) writeFileSync(f.path, f.bytes);
    const batchEntries: BatchImportEntry[] = skinFiles.map((f) => ({
      filePaths: [f.path],
      fileNames: [f.name],
      allowExternalCopy: true,
      name: `石像鬼 - ${f.name}`,
      runId: mRun.id,
      sourceRef: "DAG:monster_rig_skinning",
    }));

    await core.flushProjectExports(project.id);
    const mSeqBefore = core.readSyncCursor(project.id).changeSeq;
    exportCount = 0;
    const mSubmitted = submitDagNodeOutput(
      core,
      {
        projectId: project.id,
        runId: mRun.id,
        nodeKey: "monster_rig_skinning",
        agentId: "local-monster-runner",
        attemptId: skinLease.attemptId,
        leaseGeneration: skinLease.leaseGeneration,
        expectedRevision: skinClaim.revision,
      },
      batchEntries,
    );
    await core.flushProjectExports(project.id);
    const mSeqAfter = core.readSyncCursor(project.id).changeSeq;
    assert.equal(
      mSeqAfter - mSeqBefore,
      1,
      "5 skinning artifacts + node update must commit in exactly 1 changeSeq",
    );
    assert.equal(exportCount, 1);
    assert.equal(
      mSubmitted.dag!.find((n) => n.key === "monster_rig_skinning")!
        .outputRevisionIds.length,
      5,
    );

    // Zero leftover batch staging directories
    const workDir = path.join(project.root, ".game-studio", "work");
    const leftovers = existsSync(workDir)
      ? readdirSync(workDir).filter((n) => n.startsWith("batch_"))
      : [];
    assert.deepEqual(leftovers, []);
  } finally {
    await core.close();
    rmSync(dir, { recursive: true, force: true });
  }
});

test("A1 批提交故障原子性：过期租约/冲突版本前置拒绝、中途失败零孤儿登记、绝不误删其他尝试文件", () => {
  const dir = mkdtempSync(path.join(os.tmpdir(), "studio-stage2-a1-fault-"));
  const coreA = new StudioCore(path.join(dir, "registry"));
  const coreB = new StudioCore(path.join(dir, "registry"));
  try {
    const project = coreA.projectManage({
      action: "create",
      name: "A1 批提交原子性",
      root: path.join(dir, "project"),
    });
    const srcRev = coreA.importFiles(project.id, [
      { name: "source.png", bytes: TINY_PNG },
    ]);
    const run = createStandaloneCharacterRun(coreA, {
      projectId: project.id,
      sourceImageRevisionId: srcRev.id,
    });

    // Claim head_multiview with agent A (gen 1)
    const claimedA = claimDagNode(coreA, {
      projectId: project.id,
      runId: run.id,
      nodeKey: "head_multiview",
      agentId: "agent-A",
      leaseSeconds: 60,
    });
    const leaseA = claimedA.dag!.find(
      (n) => n.key === "head_multiview",
    )!.lease!;

    // 1. Mid-batch validation failure on 3rd file (corrupt .png) -> 0 orphan assets/revisions & 0 batch dirs!
    const valid1 = path.join(dir, "ok1.png");
    const valid2 = path.join(dir, "ok2.png");
    const bad3 = path.join(dir, "corrupt3.png");
    writeFileSync(valid1, Buffer.concat([TINY_PNG, Buffer.from("v1")]));
    writeFileSync(valid2, Buffer.concat([TINY_PNG, Buffer.from("v2")]));
    writeFileSync(bad3, Buffer.from("NOT_A_PNG"));

    const assetsBefore = coreA.snapshot(project.id).assets.length;
    assert.throws(
      () =>
        submitDagNodeOutput(coreA, {
          projectId: project.id,
          runId: run.id,
          nodeKey: "head_multiview",
          agentId: "agent-A",
          attemptId: leaseA.attemptId,
          leaseGeneration: leaseA.leaseGeneration,
          fileRefs: [valid1, valid2, bad3],
        }),
      /格式无效/,
    );
    assert.equal(
      coreA.snapshot(project.id).assets.length,
      assetsBefore,
      "mid-batch failure must leave 0 orphan assets/revisions",
    );

    // 2. Stale lease pre-check rejects BEFORE importing/staging files!
    assert.throws(
      () =>
        submitDagNodeOutput(coreB, {
          projectId: project.id,
          runId: run.id,
          nodeKey: "head_multiview",
          agentId: "agent-stale",
          attemptId: "stale-attempt-id",
          leaseGeneration: 99,
          fileRefs: [valid1, valid2],
        }),
      (err: unknown) => err instanceof StudioError && err.status === 409,
    );
    assert.equal(coreA.snapshot(project.id).assets.length, assetsBefore);

    // 3. Stale expectedRevision pre-check on non-parallel node rejects BEFORE importing/staging!
    assert.throws(
      () =>
        submitDagNodeOutput(coreA, {
          projectId: project.id,
          runId: run.id,
          nodeKey: "source_illustration",
          expectedRevision: claimedA.revision - 1,
          fileRefs: [valid1, valid2],
        }),
      (err: unknown) => err instanceof StudioError && err.status === 409,
    );
    assert.equal(coreA.snapshot(project.id).assets.length, assetsBefore);

    // 4. Parallel sibling claim (body_multiview) bumps run.revision, and Agent A's parallel
    // track (head_multiview) STILL merges cleanly with its claimed expectedRevision!
    const claimedB = claimDagNode(coreB, {
      projectId: project.id,
      runId: run.id,
      nodeKey: "body_multiview",
      agentId: "agent-B",
    });
    const leaseB = claimedB.dag!.find(
      (n) => n.key === "body_multiview",
    )!.lease!;

    submitDagNodeOutput(coreA, {
      projectId: project.id,
      runId: run.id,
      nodeKey: "head_multiview",
      agentId: "agent-A",
      attemptId: leaseA.attemptId,
      leaseGeneration: leaseA.leaseGeneration,
      expectedRevision: claimedA.revision,
      fileRefs: [valid1, valid2],
    });
    const afterA = coreA.snapshot(project.id);
    assert.equal(afterA.assets.length, assetsBefore + 2);

    // Agent B tries bad batch -> fails cleanly and NEVER harms Agent A's committed assets!
    assert.throws(() =>
      submitDagNodeOutput(coreB, {
        projectId: project.id,
        runId: run.id,
        nodeKey: "body_multiview",
        agentId: "agent-B",
        attemptId: leaseB.attemptId,
        leaseGeneration: leaseB.leaseGeneration,
        fileRefs: [valid1, bad3],
      }),
    );
    const afterBFail = coreA.snapshot(project.id);
    assert.equal(afterBFail.assets.length, assetsBefore + 2);
    // Verify Agent A's committed files are still intact on disk!
    for (const revId of afterBFail.runs[0].dag!.find(
      (n) => n.key === "head_multiview",
    )!.outputRevisionIds) {
      assert.ok(coreA.assetFile(project.id, revId, 0).file);
    }

    const workDir = path.join(project.root, ".game-studio", "work");
    const leftovers = existsSync(workDir)
      ? readdirSync(workDir).filter((n) => n.startsWith("batch_"))
      : [];
    assert.deepEqual(leftovers, []);
  } finally {
    coreA.close();
    coreB.close();
    rmSync(dir, { recursive: true, force: true });
  }
});
