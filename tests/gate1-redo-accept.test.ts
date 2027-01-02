import { test } from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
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
  decideDagGate,
  skipDagNode,
  submitDagNodeOutput,
  updateMonsterConfig,
} from "../src/server/character-workflow.js";

function packGlb(doc: Record<string, unknown>, bin?: Buffer): Buffer {
  const raw = Buffer.from(JSON.stringify(doc), "utf8");
  const jsonPad = (4 - (raw.length % 4)) % 4;
  const jsonBody = Buffer.concat([raw, Buffer.alloc(jsonPad, 0x20)]);
  const jsonChunkHeader = Buffer.alloc(8);
  jsonChunkHeader.writeUInt32LE(jsonBody.length, 0);
  jsonChunkHeader.writeUInt32LE(0x4e4f534a, 4);

  const chunks = [jsonChunkHeader, jsonBody];
  if (bin && bin.length > 0) {
    const binPad = (4 - (bin.length % 4)) % 4;
    const binBody = Buffer.concat([bin, Buffer.alloc(binPad, 0x00)]);
    const binChunkHeader = Buffer.alloc(8);
    binChunkHeader.writeUInt32LE(binBody.length, 0);
    binChunkHeader.writeUInt32LE(0x004e4942, 4);
    chunks.push(binChunkHeader, binBody);
  }
  const bodyLen = chunks.reduce((s, c) => s + c.length, 0);
  const header = Buffer.alloc(12);
  header.write("glTF", 0, "ascii");
  header.writeUInt32LE(2, 4);
  header.writeUInt32LE(12 + bodyLen, 8);
  return Buffer.concat([header, ...chunks]);
}

function makeSkinnedGlbBytes(nodeName = "MonsterMesh"): Buffer {
  const pos = Buffer.from(new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]).buffer);
  const joints = Buffer.from(
    new Uint8Array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]).buffer,
  );
  const weights = Buffer.from(
    new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]).buffer,
  );
  const animTime = Buffer.from(new Float32Array([0, 1]).buffer);
  const animRot = Buffer.from(
    new Float32Array([0, 0, 0, 1, 0, 0.1, 0, 0.995]).buffer,
  );
  const bin = Buffer.concat([pos, joints, weights, animTime, animRot]);
  const doc = {
    asset: { version: "2.0", generator: "Gate1 Redo Regression Test" },
    scene: 0,
    scenes: [{ name: "Scene", nodes: [0, 1] }],
    nodes: [{ name: nodeName, mesh: 0, skin: 0 }, { name: "Root" }],
    buffers: [{ byteLength: bin.length }],
    bufferViews: [
      { buffer: 0, byteOffset: 0, byteLength: pos.length },
      { buffer: 0, byteOffset: pos.length, byteLength: joints.length },
      {
        buffer: 0,
        byteOffset: pos.length + joints.length,
        byteLength: weights.length,
      },
      {
        buffer: 0,
        byteOffset: pos.length + joints.length + weights.length,
        byteLength: animTime.length,
      },
      {
        buffer: 0,
        byteOffset:
          pos.length + joints.length + weights.length + animTime.length,
        byteLength: animRot.length,
      },
    ],
    accessors: [
      { bufferView: 0, componentType: 5126, count: 3, type: "VEC3" },
      { bufferView: 1, componentType: 5121, count: 3, type: "VEC4" },
      { bufferView: 2, componentType: 5126, count: 3, type: "VEC4" },
      { bufferView: 3, componentType: 5126, count: 2, type: "SCALAR" },
      { bufferView: 4, componentType: 5126, count: 2, type: "VEC4" },
    ],
    meshes: [
      {
        name: `${nodeName}_Mesh`,
        primitives: [
          { attributes: { POSITION: 0, JOINTS_0: 1, WEIGHTS_0: 2 } },
        ],
      },
    ],
    skins: [{ name: "Rig", joints: [1] }],
    animations: [
      {
        name: "trot_loop",
        samplers: [{ input: 3, output: 4, interpolation: "LINEAR" }],
        channels: [{ sampler: 0, target: { node: 1, path: "rotation" } }],
      },
    ],
  };
  return packGlb(doc, bin);
}

function makePngBytes(): Buffer {
  return Buffer.from(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aM2cAAAAASUVORK5CYII=",
    "base64",
  );
}

function sha256Hex(buf: Buffer): string {
  return createHash("sha256").update(buf).digest("hex");
}

function makeValidGate10Summary(
  glbSha256: string,
  archetype: "quadruped" | "biped" = "quadruped",
) {
  const req = archetype === "biped" ? ["L", "R"] : ["FL", "FR", "HL", "HR"];
  return {
    schema: "monster-vnext-10gate-audit-v3",
    passed: 10,
    total: 10,
    allPassed: true,
    glbSha256,
    solverEvidencePresent: true,
    stanceSampleCount: 96,
    p95FootSlipMms: 12.5,
    hasDeformableSkin: true,
    contactPadCoverage: {
      archetype,
      required: req,
      present: req,
      missing: [],
      stanceSampleCount: 96,
      complete: true,
    },
    maxStretchRatio: 1.06,
    minGroundClearanceMm: 0.8,
    loopClosureErrorMm: 0.001,
    childTranslationTracks: 0,
    childScaleTracks: 0,
    interpenetrationPairs: 0,
    items: Array.from({ length: 10 }, (_, i) => ({
      id: `G${String(i + 1).padStart(2, "0")}`,
      label: `Gate ${i + 1}`,
      passed: true,
      status: "pass" as const,
    })),
  };
}

function setup() {
  const dir = mkdtempSync(path.join(os.tmpdir(), "studio-gate1-redo-"));
  const core = new StudioCore(path.join(dir, "registry"));
  const project = core.projectManage({
    action: "create",
    name: "Gate 1 Redo 回归测试项目",
    root: path.join(dir, "game"),
    engine: "unity",
  });

  const makeSkinEntries = (
    runId: string,
    attemptId: string,
    tag: string,
    passed = true,
  ): BatchImportEntry[] => {
    const attemptDir = path.join(
      project.root,
      "scratch",
      "work",
      runId,
      "vnext",
      attemptId,
    );
    mkdirSync(attemptDir, { recursive: true });
    const blendPath = path.join(attemptDir, "rig_vnext_geodesic.blend");
    const npzPath = path.join(attemptDir, "vnext_rig_data.npz");
    const repPath = path.join(attemptDir, "gate1_rig_report.json");
    writeFileSync(blendPath, Buffer.from(`BLENDER-v300-${tag}`, "utf8"));
    writeFileSync(
      npzPath,
      Buffer.concat([
        Buffer.from([0x50, 0x4b, 0x03, 0x04]),
        Buffer.alloc(32, 7),
        Buffer.from(`NPZ-${tag}`, "utf8"),
      ]),
    );
    writeFileSync(
      repPath,
      JSON.stringify({
        schema: "monster-vnext-gate1-report-v2",
        passed,
        gate1_deformation_audit: { passed },
        tag,
      }),
    );
    return [
      {
        filePaths: [blendPath],
        fileNames: ["rig_vnext_geodesic.blend"],
        allowExternalCopy: true,
        name: `rig-${tag}`,
        runId,
      },
      {
        filePaths: [npzPath],
        fileNames: ["vnext_rig_data.npz"],
        allowExternalCopy: true,
        name: `npz-${tag}`,
        runId,
      },
      {
        filePaths: [repPath],
        fileNames: ["gate1_rig_report.json"],
        allowExternalCopy: true,
        name: `gate1-report-${tag}`,
        runId,
      },
    ];
  };

  return {
    dir,
    core,
    project,
    importGlb(name: string) {
      const bytes = makeSkinnedGlbBytes(name.replace(/\.glb$/, ""));
      const rev = core.importFiles(project.id, [{ name, bytes }]);
      return { ...rev, sha256: sha256Hex(bytes) };
    },
    importPng(name: string) {
      return core.importFiles(project.id, [{ name, bytes: makePngBytes() }]);
    },
    makeSkinEntries,
    claimAndSubmitSkin(runId: string, tag: string, passed = true) {
      const claimed = claimDagNode(core, {
        projectId: project.id,
        runId,
        nodeKey: "monster_rig_skinning",
        agentId: "local-monster-runner",
      });
      const lease = claimed.dag!.find(
        (n) => n.key === "monster_rig_skinning",
      )!.lease!;
      return submitDagNodeOutput(
        core,
        {
          projectId: project.id,
          runId,
          nodeKey: "monster_rig_skinning",
          agentId: "local-monster-runner",
          attemptId: lease.attemptId,
          leaseGeneration: lease.leaseGeneration,
          expectedRevision: claimed.revision,
          revisionIds: [],
          metrics: { gate1Passed: passed },
        },
        makeSkinEntries(runId, lease.attemptId!, tag, passed),
      );
    },
    clean() {
      core.close();
      rmSync(dir, { recursive: true, force: true });
    },
  };
}

test("正向闭环（Gate 1）：request_changes -> 上游重新认领并提交 -> Gate 1 清除 stale 并允许 accept 推进下游", () => {
  const x = setup();
  try {
    const staticGlb = x.importGlb("beast_static_v1.glb");
    const run0 = createStandaloneCharacterRun(x.core, {
      projectId: x.project.id,
      templateId: "monster_vnext",
      characterName: "返修测试兽",
      archetype: "quadruped",
      sourceModelRevisionId: staticGlb.id,
    });

    // Initial skinning -> Gate 1 enters awaiting_review with stale === false
    const afterSkin1 = x.claimAndSubmitSkin(run0.id, "skin-v1");
    const gate1Initial = afterSkin1.dag!.find(
      (n) => n.key === "monster_rig_gate",
    )!;
    assert.equal(gate1Initial.status, "awaiting_review");
    assert.equal(gate1Initial.stale, false);

    // Gate 1 request_changes -> Gate 1 becomes pending + stale, skinning becomes awaiting_agent + stale
    const afterReject = decideDagGate(x.core, {
      projectId: x.project.id,
      runId: run0.id,
      nodeKey: "monster_rig_gate",
      decision: "request_changes",
      comment: "左肩权重拉扯过大，请重新测地扩散蒙皮",
      expectedRevision: afterSkin1.revision,
    });
    const gate1Rejected = afterReject.dag!.find(
      (n) => n.key === "monster_rig_gate",
    )!;
    const skinRejected = afterReject.dag!.find(
      (n) => n.key === "monster_rig_skinning",
    )!;
    assert.equal(gate1Rejected.status, "pending");
    assert.equal(gate1Rejected.stale, true);
    assert.equal(skinRejected.stale, true);

    // While skinning has not been re-submitted, Gate 1 accept MUST fail with 409
    assert.throws(
      () =>
        decideDagGate(x.core, {
          projectId: x.project.id,
          runId: run0.id,
          nodeKey: "monster_rig_gate",
          decision: "accept",
        }),
      (err) => err instanceof StudioError && err.status === 409,
    );

    // Re-claim & re-submit skinning -> Gate 1 MUST return to awaiting_review with stale === false!
    const afterSkin2 = x.claimAndSubmitSkin(run0.id, "skin-v2-fixed");
    const skinDone2 = afterSkin2.dag!.find(
      (n) => n.key === "monster_rig_skinning",
    )!;
    const gate1Ready = afterSkin2.dag!.find(
      (n) => n.key === "monster_rig_gate",
    )!;
    assert.equal(skinDone2.status, "succeeded");
    assert.equal(skinDone2.stale, false);
    assert.equal(gate1Ready.status, "awaiting_review");
    assert.equal(
      gate1Ready.stale,
      false,
      "上游返修成功后 Gate 1 必须清除残留 stale",
    );

    // Gate 1 macro step must also have stale === false
    const rigGateMacro = afterSkin2.steps.find((s) => s.key === "rig_gate")!;
    assert.equal(rigGateMacro.status, "awaiting_review");
    assert.equal(rigGateMacro.stale, false);

    // Now Gate 1 accept MUST succeed (no false 409) and unlock downstream motion tracks!
    const afterAccept = decideDagGate(x.core, {
      projectId: x.project.id,
      runId: run0.id,
      nodeKey: "monster_rig_gate",
      decision: "accept",
      comment: "返修后肩部形变自然，Gate 1 通过",
      expectedRevision: afterSkin2.revision,
    });
    const gate1Accepted = afterAccept.dag!.find(
      (n) => n.key === "monster_rig_gate",
    )!;
    const trackA = afterAccept.dag!.find(
      (n) => n.key === "monster_track_retarget",
    )!;
    const trackB = afterAccept.dag!.find(
      (n) => n.key === "monster_track_video_recon",
    )!;
    assert.equal(gate1Accepted.status, "succeeded");
    assert.equal(gate1Accepted.stale, false);
    assert.equal(trackA.status, "awaiting_agent");
    assert.equal(trackB.status, "awaiting_agent");

    // Verify downstream node can actually be claimed and submitted
    const claimedA = claimDagNode(x.core, {
      projectId: x.project.id,
      runId: run0.id,
      nodeKey: "monster_track_retarget",
      agentId: "track-a-worker",
    });
    const leaseA = claimedA.dag!.find(
      (n) => n.key === "monster_track_retarget",
    )!.lease!;
    const trackAGlb = x.importGlb("track_a_v1.glb");
    const afterTrackA = submitDagNodeOutput(x.core, {
      projectId: x.project.id,
      runId: run0.id,
      nodeKey: "monster_track_retarget",
      agentId: "track-a-worker",
      attemptId: leaseA.attemptId,
      leaseGeneration: leaseA.leaseGeneration,
      revisionIds: [trackAGlb.id],
    });
    assert.equal(
      afterTrackA.dag!.find((n) => n.key === "monster_track_retarget")!.status,
      "succeeded",
    );
  } finally {
    x.clean();
  }
});

test("连续多轮返修闭环（Gate 1）：连续两次 request_changes -> 返修 -> 最终 accept 成功", () => {
  const x = setup();
  try {
    const staticGlb = x.importGlb("multi_redo_static.glb");
    const run0 = createStandaloneCharacterRun(x.core, {
      projectId: x.project.id,
      templateId: "monster_vnext",
      characterName: "二轮返修兽",
      archetype: "biped",
      sourceModelRevisionId: staticGlb.id,
    });

    // Round 1: skin -> reject -> re-skin
    const s1 = x.claimAndSubmitSkin(run0.id, "round-1");
    decideDagGate(x.core, {
      projectId: x.project.id,
      runId: run0.id,
      nodeKey: "monster_rig_gate",
      decision: "request_changes",
      comment: "第 1 轮返修：清理尾巴寄生骨",
      expectedRevision: s1.revision,
    });
    const s2 = x.claimAndSubmitSkin(run0.id, "round-2");
    const g1AfterR1 = s2.dag!.find((n) => n.key === "monster_rig_gate")!;
    assert.equal(g1AfterR1.status, "awaiting_review");
    assert.equal(g1AfterR1.stale, false);

    // Round 2: reject AGAIN -> re-skin AGAIN -> accept
    decideDagGate(x.core, {
      projectId: x.project.id,
      runId: run0.id,
      nodeKey: "monster_rig_gate",
      decision: "request_changes",
      comment: "第 2 轮返修：膝关节权重过渡继续平滑",
      expectedRevision: s2.revision,
    });
    const s3 = x.claimAndSubmitSkin(run0.id, "round-3");
    const g1AfterR2 = s3.dag!.find((n) => n.key === "monster_rig_gate")!;
    assert.equal(g1AfterR2.status, "awaiting_review");
    assert.equal(g1AfterR2.stale, false);

    const accepted = decideDagGate(x.core, {
      projectId: x.project.id,
      runId: run0.id,
      nodeKey: "monster_rig_gate",
      decision: "accept",
      comment: "两轮返修全部达标，通过 Gate 1",
      expectedRevision: s3.revision,
    });
    assert.equal(
      accepted.dag!.find((n) => n.key === "monster_rig_gate")!.status,
      "succeeded",
    );
    assert.equal(
      accepted.dag!.find((n) => n.key === "monster_rig_gate")!.stale,
      false,
    );
  } finally {
    x.clean();
  }
});

test("Gate 2 返修闭环（单轨跳过与双轨汇合）及上游变更负向校验", () => {
  const x = setup();
  try {
    // Subcase A: Single-track (Track A succeeded, Track B skipped) -> Gate 2 request_changes -> redo audit -> accept
    const staticA = x.importGlb("g2_single_static.glb");
    const runSingle = createStandaloneCharacterRun(x.core, {
      projectId: x.project.id,
      templateId: "monster_vnext",
      characterName: "单轨门禁兽",
      archetype: "quadruped",
      sourceModelRevisionId: staticA.id,
    });
    x.claimAndSubmitSkin(runSingle.id, "single-skin");
    decideDagGate(x.core, {
      projectId: x.project.id,
      runId: runSingle.id,
      nodeKey: "monster_rig_gate",
      decision: "accept",
      comment: "Gate 1 ok",
    });
    const taSingle = x.importGlb("single_track_a.glb");
    submitDagNodeOutput(x.core, {
      projectId: x.project.id,
      runId: runSingle.id,
      nodeKey: "monster_track_retarget",
      revisionIds: [taSingle.id],
    });
    skipDagNode(x.core, {
      projectId: x.project.id,
      runId: runSingle.id,
      nodeKey: "monster_track_video_recon",
      reason: "单轨 Track A",
    });
    const solvedSingle = x.importGlb("single_solved.glb");
    submitDagNodeOutput(x.core, {
      projectId: x.project.id,
      runId: runSingle.id,
      nodeKey: "monster_spatiotemporal_solve",
      revisionIds: [solvedSingle.id],
    });
    const baked1 = x.importGlb("single_baked_v1.glb");
    const afterAudit1 = submitDagNodeOutput(x.core, {
      projectId: x.project.id,
      runId: runSingle.id,
      nodeKey: "monster_10gate_audit",
      revisionIds: [baked1.id],
      payload: {
        gate10Summary: makeValidGate10Summary(baked1.sha256, "quadruped"),
      },
    });
    assert.equal(
      afterAudit1.dag!.find((n) => n.key === "monster_delivery_gate")!.status,
      "awaiting_review",
    );
    assert.equal(
      afterAudit1.dag!.find((n) => n.key === "monster_delivery_gate")!.stale,
      false,
    );

    // Reject Gate 2
    const afterRejectG2 = decideDagGate(x.core, {
      projectId: x.project.id,
      runId: runSingle.id,
      nodeKey: "monster_delivery_gate",
      decision: "request_changes",
      comment: "循环收尾轻微抖动，重烘 GLB",
      expectedRevision: afterAudit1.revision,
    });
    assert.equal(
      afterRejectG2.dag!.find((n) => n.key === "monster_delivery_gate")!.status,
      "pending",
    );
    assert.equal(
      afterRejectG2.dag!.find((n) => n.key === "monster_delivery_gate")!.stale,
      true,
    );
    assert.throws(
      () =>
        decideDagGate(x.core, {
          projectId: x.project.id,
          runId: runSingle.id,
          nodeKey: "monster_delivery_gate",
          decision: "accept",
        }),
      (err) => err instanceof StudioError && err.status === 409,
    );

    // Re-claim & re-submit monster_10gate_audit
    const claimedAudit = claimDagNode(x.core, {
      projectId: x.project.id,
      runId: runSingle.id,
      nodeKey: "monster_10gate_audit",
      agentId: "audit-worker",
      expectedRevision: afterRejectG2.revision,
    });
    const auditLease = claimedAudit.dag!.find(
      (n) => n.key === "monster_10gate_audit",
    )!.lease!;
    const baked2 = x.importGlb("single_baked_v2.glb");
    const afterAudit2 = submitDagNodeOutput(x.core, {
      projectId: x.project.id,
      runId: runSingle.id,
      nodeKey: "monster_10gate_audit",
      agentId: "audit-worker",
      attemptId: auditLease.attemptId,
      leaseGeneration: auditLease.leaseGeneration,
      expectedRevision: claimedAudit.revision,
      revisionIds: [baked2.id],
      payload: {
        gate10Summary: makeValidGate10Summary(baked2.sha256, "quadruped"),
      },
    });
    const g2Ready = afterAudit2.dag!.find(
      (n) => n.key === "monster_delivery_gate",
    )!;
    assert.equal(g2Ready.status, "awaiting_review");
    assert.equal(g2Ready.stale, false);

    const g2Accepted = decideDagGate(x.core, {
      projectId: x.project.id,
      runId: runSingle.id,
      nodeKey: "monster_delivery_gate",
      decision: "accept",
      comment: "返修后 10/10 通过放行",
      expectedRevision: afterAudit2.revision,
    });
    assert.equal(g2Accepted.status, "succeeded");
    assert.equal(
      g2Accepted.dag!.find((n) => n.key === "monster_delivery_gate")!.status,
      "succeeded",
    );
    assert.equal(
      g2Accepted.dag!.find((n) => n.key === "monster_delivery_gate")!.stale,
      false,
    );

    // Subcase B: Dual-track converged -> Gate 2 awaiting_review -> skip Track B invalidates Gate 2 (409) -> re-solve + re-audit -> accept succeeds
    const staticB = x.importGlb("g2_dual_static.glb");
    const runDual = createStandaloneCharacterRun(x.core, {
      projectId: x.project.id,
      templateId: "monster_vnext",
      characterName: "双轨门禁兽",
      archetype: "quadruped",
      sourceModelRevisionId: staticB.id,
    });
    x.claimAndSubmitSkin(runDual.id, "dual-skin");
    decideDagGate(x.core, {
      projectId: x.project.id,
      runId: runDual.id,
      nodeKey: "monster_rig_gate",
      decision: "accept",
      comment: "Gate 1 ok",
    });
    submitDagNodeOutput(x.core, {
      projectId: x.project.id,
      runId: runDual.id,
      nodeKey: "monster_track_retarget",
      revisionIds: [x.importGlb("dual_a.glb").id],
    });
    submitDagNodeOutput(x.core, {
      projectId: x.project.id,
      runId: runDual.id,
      nodeKey: "monster_track_video_recon",
      revisionIds: [x.importGlb("dual_b.glb").id],
    });
    submitDagNodeOutput(x.core, {
      projectId: x.project.id,
      runId: runDual.id,
      nodeKey: "monster_spatiotemporal_solve",
      revisionIds: [x.importGlb("dual_solved_v1.glb").id],
    });
    const dualBaked1 = x.importGlb("dual_baked_v1.glb");
    const dualAtG2 = submitDagNodeOutput(x.core, {
      projectId: x.project.id,
      runId: runDual.id,
      nodeKey: "monster_10gate_audit",
      revisionIds: [dualBaked1.id],
      payload: {
        gate10Summary: makeValidGate10Summary(dualBaked1.sha256, "quadruped"),
      },
    });
    assert.equal(
      dualAtG2.dag!.find((n) => n.key === "monster_delivery_gate")!.status,
      "awaiting_review",
    );
    assert.equal(
      dualAtG2.dag!.find((n) => n.key === "monster_delivery_gate")!.stale,
      false,
    );

    // Skipping Track B while Gate 2 is awaiting_review MUST mark Gate 2 stale and reject accept with 409!
    const afterSkipTrackB = skipDagNode(x.core, {
      projectId: x.project.id,
      runId: runDual.id,
      nodeKey: "monster_track_video_recon",
      reason: "切回单轨重算",
      expectedRevision: dualAtG2.revision,
    });
    const g2AfterSkip = afterSkipTrackB.dag!.find(
      (n) => n.key === "monster_delivery_gate",
    )!;
    assert.equal(g2AfterSkip.status, "pending");
    assert.equal(g2AfterSkip.stale, true);
    assert.throws(
      () =>
        decideDagGate(x.core, {
          projectId: x.project.id,
          runId: runDual.id,
          nodeKey: "monster_delivery_gate",
          decision: "accept",
        }),
      (err) => err instanceof StudioError && err.status === 409,
    );

    // Re-solve & re-audit -> Gate 2 clears stale and accepts cleanly
    submitDagNodeOutput(x.core, {
      projectId: x.project.id,
      runId: runDual.id,
      nodeKey: "monster_spatiotemporal_solve",
      revisionIds: [x.importGlb("dual_solved_v2.glb").id],
    });
    const dualBaked2 = x.importGlb("dual_baked_v2.glb");
    const dualAtG2Redo = submitDagNodeOutput(x.core, {
      projectId: x.project.id,
      runId: runDual.id,
      nodeKey: "monster_10gate_audit",
      revisionIds: [dualBaked2.id],
      payload: {
        gate10Summary: makeValidGate10Summary(dualBaked2.sha256, "quadruped"),
      },
    });
    assert.equal(
      dualAtG2Redo.dag!.find((n) => n.key === "monster_delivery_gate")!.status,
      "awaiting_review",
    );
    assert.equal(
      dualAtG2Redo.dag!.find((n) => n.key === "monster_delivery_gate")!.stale,
      false,
    );
    const dualAccepted = decideDagGate(x.core, {
      projectId: x.project.id,
      runId: runDual.id,
      nodeKey: "monster_delivery_gate",
      decision: "accept",
      comment: "单轨重算后通过 Gate 2",
      expectedRevision: dualAtG2Redo.revision,
    });
    assert.equal(dualAccepted.status, "succeeded");
  } finally {
    x.clean();
  }
});

test("负向安全回归（绝不误放 409）：Gate 1 awaiting_review 期间任意上游变更立即标 stale=true 且 accept 严格返回 409", () => {
  const x = setup();
  try {
    const glbA = x.importGlb("guard_a.glb");
    const glbB = x.importGlb("guard_b.glb");
    const glbC = x.importGlb("guard_c.glb");
    const run0 = createStandaloneCharacterRun(x.core, {
      projectId: x.project.id,
      templateId: "monster_vnext",
      characterName: "安全护栏兽",
      archetype: "quadruped",
      sourceModelRevisionId: glbA.id,
    });

    // Helper: assert Gate 1 is blocked with stale=true and HTTP 409 on accept
    const assertGate1StaleAndBlocked409 = (run: typeof run0, label: string) => {
      const gate1 = run.dag!.find((n) => n.key === "monster_rig_gate")!;
      assert.equal(
        gate1.stale,
        true,
        `${label}: Gate 1 必须立即标为 stale=true`,
      );
      assert.notEqual(
        gate1.status,
        "awaiting_review",
        `${label}: Gate 1 不应停留在可放行 awaiting_review`,
      );
      assert.throws(
        () =>
          decideDagGate(x.core, {
            projectId: x.project.id,
            runId: run.id,
            nodeKey: "monster_rig_gate",
            decision: "accept",
          }),
        (err) => err instanceof StudioError && err.status === 409,
        `${label}: accept 必须严格返回 409`,
      );
    };

    // 1) Reach Gate 1 awaiting_review (stale=false) -> swap model via updateMonsterConfig -> MUST stale=true & 409!
    const ready1 = x.claimAndSubmitSkin(run0.id, "guard-skin-1");
    assert.equal(
      ready1.dag!.find((n) => n.key === "monster_rig_gate")!.status,
      "awaiting_review",
    );
    assert.equal(
      ready1.dag!.find((n) => n.key === "monster_rig_gate")!.stale,
      false,
    );

    const afterSwapModel = updateMonsterConfig(x.core, {
      projectId: x.project.id,
      runId: run0.id,
      sourceModelRevisionId: glbB.id,
      expectedRevision: ready1.revision,
    });
    assertGate1StaleAndBlocked409(
      afterSwapModel,
      "updateMonsterConfig 更换模型",
    );

    // 2) Re-skin on GLB B -> Gate 1 ready again -> change archetype/topology via updateMonsterConfig -> MUST stale=true & 409!
    const ready2 = x.claimAndSubmitSkin(run0.id, "guard-skin-2");
    assert.equal(
      ready2.dag!.find((n) => n.key === "monster_rig_gate")!.status,
      "awaiting_review",
    );
    assert.equal(
      ready2.dag!.find((n) => n.key === "monster_rig_gate")!.stale,
      false,
    );

    const afterChangeConfig = updateMonsterConfig(x.core, {
      projectId: x.project.id,
      runId: run0.id,
      archetype: "biped",
      topologySpec: { forwardAxis: "-Y" },
      expectedRevision: ready2.revision,
    });
    assertGate1StaleAndBlocked409(
      afterChangeConfig,
      "updateMonsterConfig 修改原型/拓扑",
    );

    // 3) Re-skin -> Gate 1 ready -> re-submit monster_intake with GLB C -> MUST stale=true & 409!
    const ready3 = x.claimAndSubmitSkin(run0.id, "guard-skin-3");
    assert.equal(
      ready3.dag!.find((n) => n.key === "monster_rig_gate")!.status,
      "awaiting_review",
    );
    assert.equal(
      ready3.dag!.find((n) => n.key === "monster_rig_gate")!.stale,
      false,
    );

    const intakeClaim = claimDagNode(x.core, {
      projectId: x.project.id,
      runId: run0.id,
      nodeKey: "monster_intake",
      agentId: "intake-agent",
    });
    const intakeLease = intakeClaim.dag!.find(
      (n) => n.key === "monster_intake",
    )!.lease!;
    const afterIntakeChange = submitDagNodeOutput(x.core, {
      projectId: x.project.id,
      runId: run0.id,
      nodeKey: "monster_intake",
      agentId: "intake-agent",
      attemptId: intakeLease.attemptId,
      leaseGeneration: intakeLease.leaseGeneration,
      revisionIds: [glbC.id],
    });
    assertGate1StaleAndBlocked409(
      afterIntakeChange,
      "monster_intake 提交新模型",
    );

    // 4) Re-skin -> Gate 1 ready -> re-submit monster_intake with SAME GLB C but DIFFERENT archetype -> MUST stale=true & 409!
    const ready4 = x.claimAndSubmitSkin(run0.id, "guard-skin-4");
    assert.equal(
      ready4.dag!.find((n) => n.key === "monster_rig_gate")!.status,
      "awaiting_review",
    );
    assert.equal(
      ready4.dag!.find((n) => n.key === "monster_rig_gate")!.stale,
      false,
    );

    const intakeClaim2 = claimDagNode(x.core, {
      projectId: x.project.id,
      runId: run0.id,
      nodeKey: "monster_intake",
      agentId: "intake-agent",
    });
    const intakeLease2 = intakeClaim2.dag!.find(
      (n) => n.key === "monster_intake",
    )!.lease!;
    const afterIntakeConfigOnly = submitDagNodeOutput(x.core, {
      projectId: x.project.id,
      runId: run0.id,
      nodeKey: "monster_intake",
      agentId: "intake-agent",
      attemptId: intakeLease2.attemptId,
      leaseGeneration: intakeLease2.leaseGeneration,
      revisionIds: [glbC.id],
      payload: { archetype: "winged" },
    });
    assertGate1StaleAndBlocked409(
      afterIntakeConfigOnly,
      "monster_intake 修改原型配置",
    );

    // 5) Re-skin -> Gate 1 ready -> upstream re-claimed (running, not yet completed) -> MUST stale=true & 409!
    const ready5 = x.claimAndSubmitSkin(run0.id, "guard-skin-5");
    assert.equal(
      ready5.dag!.find((n) => n.key === "monster_rig_gate")!.status,
      "awaiting_review",
    );
    assert.equal(
      ready5.dag!.find((n) => n.key === "monster_rig_gate")!.stale,
      false,
    );

    const whileRerunning = claimDagNode(x.core, {
      projectId: x.project.id,
      runId: run0.id,
      nodeKey: "monster_rig_skinning",
      agentId: "local-monster-runner",
    });
    assertGate1StaleAndBlocked409(whileRerunning, "上游蒙皮重跑未完成");

    // Finish that in-flight re-run cleanly -> Gate 1 becomes awaiting_review & stale=false -> accept succeeds!
    const runningLease = whileRerunning.dag!.find(
      (n) => n.key === "monster_rig_skinning",
    )!.lease!;
    const ready6 = submitDagNodeOutput(
      x.core,
      {
        projectId: x.project.id,
        runId: run0.id,
        nodeKey: "monster_rig_skinning",
        agentId: "local-monster-runner",
        attemptId: runningLease.attemptId,
        leaseGeneration: runningLease.leaseGeneration,
        expectedRevision: whileRerunning.revision,
        revisionIds: [],
        metrics: { gate1Passed: true },
      },
      x.makeSkinEntries(run0.id, runningLease.attemptId!, "guard-skin-6", true),
    );
    const gate1Final = ready6.dag!.find((n) => n.key === "monster_rig_gate")!;
    assert.equal(gate1Final.status, "awaiting_review");
    assert.equal(gate1Final.stale, false);
    const accepted = decideDagGate(x.core, {
      projectId: x.project.id,
      runId: run0.id,
      nodeKey: "monster_rig_gate",
      decision: "accept",
      comment: "最新有效输入核验通过",
      expectedRevision: ready6.revision,
    });
    assert.equal(
      accepted.dag!.find((n) => n.key === "monster_rig_gate")!.status,
      "succeeded",
    );
  } finally {
    x.clean();
  }
});

test("多父依赖审核门（character_whole candidates_gate）返修：仅单侧完成仍 409，双侧均完成后清除 stale 并放行", () => {
  const x = setup();
  try {
    const img = x.importPng("hero_ref.png");
    const run0 = createStandaloneCharacterRun(x.core, {
      projectId: x.project.id,
      characterName: "双亲审核测试角色",
      sourceImageRevisionId: img.id,
    });

    // Advance through multiview -> images_gate -> head_candidates & body_candidates -> candidates_gate
    submitDagNodeOutput(x.core, {
      projectId: x.project.id,
      runId: run0.id,
      nodeKey: "head_multiview",
      revisionIds: [img.id],
    });
    submitDagNodeOutput(x.core, {
      projectId: x.project.id,
      runId: run0.id,
      nodeKey: "body_multiview",
      revisionIds: [img.id],
    });
    submitDagNodeOutput(x.core, {
      projectId: x.project.id,
      runId: run0.id,
      nodeKey: "balance_three_views",
      revisionIds: [img.id],
    });
    decideDagGate(x.core, {
      projectId: x.project.id,
      runId: run0.id,
      nodeKey: "images_gate",
      decision: "accept",
      comment: "视图通过",
    });
    const head1 = x.importGlb("head_1.glb");
    const body1 = x.importGlb("body_1.glb");
    submitDagNodeOutput(x.core, {
      projectId: x.project.id,
      runId: run0.id,
      nodeKey: "head_candidates",
      revisionIds: [head1.id],
    });
    const atCandGate = submitDagNodeOutput(x.core, {
      projectId: x.project.id,
      runId: run0.id,
      nodeKey: "body_candidates",
      revisionIds: [body1.id],
    });
    assert.equal(
      atCandGate.dag!.find((n) => n.key === "candidates_gate")!.status,
      "awaiting_review",
    );

    // Reject candidates_gate -> BOTH head_candidates & body_candidates marked stale
    const afterReject = decideDagGate(x.core, {
      projectId: x.project.id,
      runId: run0.id,
      nodeKey: "candidates_gate",
      decision: "request_changes",
      comment: "重新生成头身候选",
      expectedRevision: atCandGate.revision,
    });
    assert.equal(
      afterReject.dag!.find((n) => n.key === "candidates_gate")!.stale,
      true,
    );

    // Re-submit ONLY head_candidates -> body_candidates still stale -> candidates_gate MUST remain pending/stale & 409!
    const head2 = x.importGlb("head_2.glb");
    const afterHeadOnly = submitDagNodeOutput(x.core, {
      projectId: x.project.id,
      runId: run0.id,
      nodeKey: "head_candidates",
      revisionIds: [head2.id],
    });
    const gateAfterHeadOnly = afterHeadOnly.dag!.find(
      (n) => n.key === "candidates_gate",
    )!;
    assert.equal(gateAfterHeadOnly.status, "pending");
    assert.equal(gateAfterHeadOnly.stale, true);
    assert.throws(
      () =>
        decideDagGate(x.core, {
          projectId: x.project.id,
          runId: run0.id,
          nodeKey: "candidates_gate",
          decision: "accept",
        }),
      (err) => err instanceof StudioError && err.status === 409,
    );

    // Now re-submit body_candidates -> BOTH deps fresh -> candidates_gate enters awaiting_review with stale=false -> accept succeeds!
    const body2 = x.importGlb("body_2.glb");
    const afterBoth = submitDagNodeOutput(x.core, {
      projectId: x.project.id,
      runId: run0.id,
      nodeKey: "body_candidates",
      revisionIds: [body2.id],
    });
    const gateReady = afterBoth.dag!.find((n) => n.key === "candidates_gate")!;
    assert.equal(gateReady.status, "awaiting_review");
    assert.equal(gateReady.stale, false);

    const accepted = decideDagGate(x.core, {
      projectId: x.project.id,
      runId: run0.id,
      nodeKey: "candidates_gate",
      decision: "accept",
      comment: "返修候选通过",
      expectedRevision: afterBoth.revision,
    });
    assert.equal(
      accepted.dag!.find((n) => n.key === "candidates_gate")!.status,
      "succeeded",
    );
  } finally {
    x.clean();
  }
});

test("Round 1 P0：显式传回同 sourceModelRevisionId 且改 topologySpec 时 4 种时点均标脏撤租约并 409，同配置重复保存无副作用", () => {
  const x = setup();
  try {
    const modelM = x.importGlb("same_model_p0.glb");

    // 1) 时点①：Gate 1 返修后再进入 awaiting_review，传相同 modelM + 改 forwardAxis -> 必须标脏并 409；重复传同配置则无副作用
    const runWaiting = createStandaloneCharacterRun(x.core, {
      projectId: x.project.id,
      templateId: "monster_vnext",
      characterName: "P0待审兽",
      archetype: "quadruped",
      sourceModelRevisionId: modelM.id,
    });
    const wSkin1 = x.claimAndSubmitSkin(runWaiting.id, "p0-w-1");
    decideDagGate(x.core, {
      projectId: x.project.id,
      runId: runWaiting.id,
      nodeKey: "monster_rig_gate",
      decision: "request_changes",
      comment: "初次返修",
      expectedRevision: wSkin1.revision,
    });
    const wSkin2 = x.claimAndSubmitSkin(runWaiting.id, "p0-w-2");
    assert.equal(
      wSkin2.dag!.find((n) => n.key === "monster_rig_gate")!.status,
      "awaiting_review",
    );
    assert.equal(
      wSkin2.dag!.find((n) => n.key === "monster_rig_gate")!.stale,
      false,
    );

    // 同模型 ID + 同配置重复保存：无副作用，不标脏，不阻断审核
    const wNoop = updateMonsterConfig(x.core, {
      projectId: x.project.id,
      runId: runWaiting.id,
      sourceModelRevisionId: modelM.id,
      archetype: "quadruped",
      topologySpec: { forwardAxis: "+Z", upAxis: "+Y" },
      expectedRevision: wSkin2.revision,
    });
    assert.equal(
      wNoop.dag!.find((n) => n.key === "monster_rig_skinning")!.status,
      "succeeded",
    );
    assert.equal(
      wNoop.dag!.find((n) => n.key === "monster_rig_skinning")!.stale,
      false,
    );
    assert.equal(
      wNoop.dag!.find((n) => n.key === "monster_rig_gate")!.status,
      "awaiting_review",
    );
    assert.equal(
      wNoop.dag!.find((n) => n.key === "monster_rig_gate")!.stale,
      false,
    );

    // 同模型 ID + 改 topologySpec.forwardAxis -> 必须失效旧蒙皮与 Gate 1 并 409
    const wChanged = updateMonsterConfig(x.core, {
      projectId: x.project.id,
      runId: runWaiting.id,
      sourceModelRevisionId: modelM.id,
      topologySpec: { forwardAxis: "-Y" },
      expectedRevision: wNoop.revision,
    });
    assert.equal(wChanged.dagState!.monster!.topologySpec?.forwardAxis, "-Y");
    assert.equal(
      wChanged.dag!.find((n) => n.key === "monster_rig_skinning")!.stale,
      true,
    );
    assert.equal(
      wChanged.dag!.find((n) => n.key === "monster_rig_skinning")!.status,
      "awaiting_agent",
    );
    assert.equal(
      wChanged.dag!.find((n) => n.key === "monster_rig_gate")!.status,
      "pending",
    );
    assert.equal(
      wChanged.dag!.find((n) => n.key === "monster_rig_gate")!.stale,
      true,
    );
    assert.throws(
      () =>
        decideDagGate(x.core, {
          projectId: x.project.id,
          runId: runWaiting.id,
          nodeKey: "monster_rig_gate",
          decision: "accept",
          expectedRevision: wChanged.revision,
        }),
      (err) => err instanceof StudioError && err.status === 409,
    );
    // 重新蒙皮后可正常通过
    const wSkin3 = x.claimAndSubmitSkin(runWaiting.id, "p0-w-3-negY");
    const wAccepted = decideDagGate(x.core, {
      projectId: x.project.id,
      runId: runWaiting.id,
      nodeKey: "monster_rig_gate",
      decision: "accept",
      comment: "新朝向重绑通过",
      expectedRevision: wSkin3.revision,
    });
    assert.equal(
      wAccepted.dag!.find((n) => n.key === "monster_rig_gate")!.status,
      "succeeded",
    );

    // 2) 时点②：返修认领在途（提交前）传相同 modelM + 改 forwardAxis -> 撤销在途租约，旧令牌提交 409，Gate 1 409
    const runInflight = createStandaloneCharacterRun(x.core, {
      projectId: x.project.id,
      templateId: "monster_vnext",
      characterName: "P0在途兽",
      archetype: "quadruped",
      sourceModelRevisionId: modelM.id,
    });
    const infSkin1 = x.claimAndSubmitSkin(runInflight.id, "p0-inf-1");
    decideDagGate(x.core, {
      projectId: x.project.id,
      runId: runInflight.id,
      nodeKey: "monster_rig_gate",
      decision: "request_changes",
      comment: "打回返修",
      expectedRevision: infSkin1.revision,
    });
    const infClaim = claimDagNode(x.core, {
      projectId: x.project.id,
      runId: runInflight.id,
      nodeKey: "monster_rig_skinning",
      agentId: "local-monster-runner",
    });
    const infLease = infClaim.dag!.find(
      (n) => n.key === "monster_rig_skinning",
    )!.lease!;
    const oldTopologyEntries = x.makeSkinEntries(
      runInflight.id,
      infLease.attemptId!,
      "old-topology",
    );

    // 同模型 ID + 同配置重复保存不撤销在途租约
    const infNoop = updateMonsterConfig(x.core, {
      projectId: x.project.id,
      runId: runInflight.id,
      sourceModelRevisionId: modelM.id,
      topologySpec: { forwardAxis: "+Z" },
      expectedRevision: infClaim.revision,
    });
    assert.equal(
      infNoop.dag!.find((n) => n.key === "monster_rig_skinning")!.status,
      "running",
    );
    assert.equal(
      infNoop.dag!.find((n) => n.key === "monster_rig_skinning")!.lease
        ?.attemptId,
      infLease.attemptId,
    );

    // 同模型 ID + 改 forwardAxis 必须撤销在途租约
    const infChanged = updateMonsterConfig(x.core, {
      projectId: x.project.id,
      runId: runInflight.id,
      sourceModelRevisionId: modelM.id,
      topologySpec: { forwardAxis: "-Y" },
      expectedRevision: infNoop.revision,
    });
    assert.equal(
      infChanged.dag!.find((n) => n.key === "monster_rig_skinning")!.lease,
      undefined,
    );
    assert.equal(
      infChanged.dag!.find((n) => n.key === "monster_rig_skinning")!.status,
      "awaiting_agent",
    );
    assert.equal(
      infChanged.dag!.find((n) => n.key === "monster_rig_skinning")!.stale,
      true,
    );
    assert.equal(
      infChanged.dag!.find((n) => n.key === "monster_rig_gate")!.stale,
      true,
    );

    // 旧在途租约即使省略 expectedRevision 也必须 409 拒绝
    assert.throws(
      () =>
        submitDagNodeOutput(
          x.core,
          {
            projectId: x.project.id,
            runId: runInflight.id,
            nodeKey: "monster_rig_skinning",
            agentId: "local-monster-runner",
            attemptId: infLease.attemptId,
            leaseGeneration: infLease.leaseGeneration,
            revisionIds: [],
          },
          oldTopologyEntries,
        ),
      (err) => err instanceof StudioError && err.status === 409,
    );
    assert.throws(
      () =>
        decideDagGate(x.core, {
          projectId: x.project.id,
          runId: runInflight.id,
          nodeKey: "monster_rig_gate",
          decision: "accept",
          expectedRevision: infChanged.revision,
        }),
      (err) => err instanceof StudioError && err.status === 409,
    );

    // 3) 时点③：Gate 1 已通过（succeeded）后传相同 modelM + 改 topologySpec -> Gate 1 标脏并重置，无法继续认领下游或直接 accept
    const runAccepted = createStandaloneCharacterRun(x.core, {
      projectId: x.project.id,
      templateId: "monster_vnext",
      characterName: "P0已通过兽",
      archetype: "quadruped",
      sourceModelRevisionId: modelM.id,
    });
    const accSkin1 = x.claimAndSubmitSkin(runAccepted.id, "p0-acc-1");
    const accG1 = decideDagGate(x.core, {
      projectId: x.project.id,
      runId: runAccepted.id,
      nodeKey: "monster_rig_gate",
      decision: "accept",
      comment: "通过 Gate 1",
      expectedRevision: accSkin1.revision,
    });
    assert.equal(
      accG1.dag!.find((n) => n.key === "monster_rig_gate")!.status,
      "succeeded",
    );

    const accChanged = updateMonsterConfig(x.core, {
      projectId: x.project.id,
      runId: runAccepted.id,
      sourceModelRevisionId: modelM.id,
      topologySpec: { forwardAxis: "-Y" },
      expectedRevision: accG1.revision,
    });
    assert.equal(
      accChanged.dag!.find((n) => n.key === "monster_rig_skinning")!.stale,
      true,
    );
    assert.equal(
      accChanged.dag!.find((n) => n.key === "monster_rig_gate")!.status,
      "pending",
    );
    assert.equal(
      accChanged.dag!.find((n) => n.key === "monster_rig_gate")!.stale,
      true,
    );
    assert.throws(
      () =>
        decideDagGate(x.core, {
          projectId: x.project.id,
          runId: runAccepted.id,
          nodeKey: "monster_rig_gate",
          decision: "accept",
          expectedRevision: accChanged.revision,
        }),
      (err) => err instanceof StudioError && err.status === 409,
    );
    assert.throws(
      () =>
        claimDagNode(x.core, {
          projectId: x.project.id,
          runId: runAccepted.id,
          nodeKey: "monster_track_retarget",
          agentId: "track-a",
        }),
      (err) => err instanceof StudioError && err.status === 409,
    );

    // 4) 时点④：双轨 Gate 2 待审（awaiting_review）时传相同 modelM + 改 topologySpec -> Gate 1/2 标脏重置且 Gate 2 accept 严格返回 409（非 400）
    const runG2 = createStandaloneCharacterRun(x.core, {
      projectId: x.project.id,
      templateId: "monster_vnext",
      characterName: "P0门禁二兽",
      archetype: "quadruped",
      sourceModelRevisionId: modelM.id,
    });
    x.claimAndSubmitSkin(runG2.id, "p0-g2-skin");
    decideDagGate(x.core, {
      projectId: x.project.id,
      runId: runG2.id,
      nodeKey: "monster_rig_gate",
      decision: "accept",
      comment: "Gate 1 ok",
    });
    submitDagNodeOutput(x.core, {
      projectId: x.project.id,
      runId: runG2.id,
      nodeKey: "monster_track_retarget",
      revisionIds: [x.importGlb("p0_g2_a.glb").id],
    });
    submitDagNodeOutput(x.core, {
      projectId: x.project.id,
      runId: runG2.id,
      nodeKey: "monster_track_video_recon",
      revisionIds: [x.importGlb("p0_g2_b.glb").id],
    });
    submitDagNodeOutput(x.core, {
      projectId: x.project.id,
      runId: runG2.id,
      nodeKey: "monster_spatiotemporal_solve",
      revisionIds: [x.importGlb("p0_g2_solve.glb").id],
    });
    const g2Baked = x.importGlb("p0_g2_baked.glb");
    const atG2 = submitDagNodeOutput(x.core, {
      projectId: x.project.id,
      runId: runG2.id,
      nodeKey: "monster_10gate_audit",
      revisionIds: [g2Baked.id],
      payload: {
        gate10Summary: makeValidGate10Summary(g2Baked.sha256, "quadruped"),
      },
    });

    // 同模型 ID + 同配置重复保存不破坏 Gate 2 与 gate10Summary
    const g2Noop = updateMonsterConfig(x.core, {
      projectId: x.project.id,
      runId: runG2.id,
      sourceModelRevisionId: modelM.id,
      topologySpec: { forwardAxis: "+Z" },
      expectedRevision: atG2.revision,
    });
    assert.equal(
      g2Noop.dag!.find((n) => n.key === "monster_delivery_gate")!.status,
      "awaiting_review",
    );
    assert.equal(
      g2Noop.dag!.find((n) => n.key === "monster_delivery_gate")!.stale,
      false,
    );
    assert.ok(g2Noop.dagState!.monster!.gate10Summary);

    // 同模型 ID + 改 topologySpec -> Gate 1/2 标脏重置且 Gate 2 accept 严格返回 409（绝不落入 400）
    const g2Changed = updateMonsterConfig(x.core, {
      projectId: x.project.id,
      runId: runG2.id,
      sourceModelRevisionId: modelM.id,
      topologySpec: { forwardAxis: "-Y" },
      expectedRevision: g2Noop.revision,
    });
    assert.equal(
      g2Changed.dag!.find((n) => n.key === "monster_rig_gate")!.status,
      "pending",
    );
    assert.equal(
      g2Changed.dag!.find((n) => n.key === "monster_rig_gate")!.stale,
      true,
    );
    assert.equal(
      g2Changed.dag!.find((n) => n.key === "monster_delivery_gate")!.status,
      "pending",
    );
    assert.equal(
      g2Changed.dag!.find((n) => n.key === "monster_delivery_gate")!.stale,
      true,
    );
    assert.equal(g2Changed.dagState!.monster!.gate10Summary, undefined);
    assert.throws(
      () =>
        decideDagGate(x.core, {
          projectId: x.project.id,
          runId: runG2.id,
          nodeKey: "monster_delivery_gate",
          decision: "accept",
          expectedRevision: g2Changed.revision,
        }),
      (err) => err instanceof StudioError && err.status === 409,
    );
  } finally {
    x.clean();
  }
});

test("Round 1 P1：Gate 1 初次返修后首轮双轨 A/B 并行提交可正常合并（无 409），真实旧产物打回仍标脏且一般旧版本仍 409", () => {
  const x = setup();
  try {
    const model = x.importGlb("p1_parallel_static.glb");
    const run0 = createStandaloneCharacterRun(x.core, {
      projectId: x.project.id,
      templateId: "monster_vnext",
      characterName: "P1并行兽",
      archetype: "quadruped",
      sourceModelRevisionId: model.id,
    });

    // 初次蒙皮 -> Gate 1 request_changes（此时下游 A/B 从未运行且无产物）
    const skin1 = x.claimAndSubmitSkin(run0.id, "p1-skin-1");
    const rejected1 = decideDagGate(x.core, {
      projectId: x.project.id,
      runId: run0.id,
      nodeKey: "monster_rig_gate",
      decision: "request_changes",
      comment: "返修权重",
      expectedRevision: skin1.revision,
    });
    assert.equal(
      rejected1.dag!.find((n) => n.key === "monster_track_retarget")!.stale,
      false,
    );
    assert.equal(
      rejected1.dag!.find((n) => n.key === "monster_track_video_recon")!.stale,
      false,
    );
    assert.equal(
      rejected1.dag!.find((n) => n.key === "monster_delivery_gate")!.stale,
      false,
    );

    // 重新蒙皮并 accept Gate 1
    const skin2 = x.claimAndSubmitSkin(run0.id, "p1-skin-2");
    const accepted1 = decideDagGate(x.core, {
      projectId: x.project.id,
      runId: run0.id,
      nodeKey: "monster_rig_gate",
      decision: "accept",
      comment: "返修通过，开始双轨制作",
      expectedRevision: skin2.revision,
    });
    assert.equal(
      accepted1.dag!.find((n) => n.key === "monster_track_retarget")!.stale,
      false,
    );
    assert.equal(
      accepted1.dag!.find((n) => n.key === "monster_track_video_recon")!.stale,
      false,
    );

    // 并行认领 Track A 与 Track B
    const claimA = claimDagNode(x.core, {
      projectId: x.project.id,
      runId: run0.id,
      nodeKey: "monster_track_retarget",
      agentId: "agent-track-a",
      agentName: "Track A",
    });
    const leaseA = claimA.dag!.find(
      (n) => n.key === "monster_track_retarget",
    )!.lease!;
    const claimB = claimDagNode(x.core, {
      projectId: x.project.id,
      runId: run0.id,
      nodeKey: "monster_track_video_recon",
      agentId: "agent-track-b",
      agentName: "Track B",
    });
    const leaseB = claimB.dag!.find(
      (n) => n.key === "monster_track_video_recon",
    )!.lease!;
    const revWhenBClaimed = claimB.revision;
    assert.equal(
      claimB.dag!.find((n) => n.key === "monster_track_retarget")!.stale,
      false,
    );
    assert.equal(
      claimB.dag!.find((n) => n.key === "monster_track_video_recon")!.stale,
      false,
    );

    // A 先提交升版，B 携认领期 expectedRevision 与有效令牌并行提交必须合并成功（无 409）
    const revA = x.importGlb("p1_track_a_v1.glb");
    const revB = x.importGlb("p1_track_b_v1.glb");
    const afterA = submitDagNodeOutput(x.core, {
      projectId: x.project.id,
      runId: run0.id,
      nodeKey: "monster_track_retarget",
      agentId: "agent-track-a",
      attemptId: leaseA.attemptId,
      leaseGeneration: leaseA.leaseGeneration,
      revisionIds: [revA.id],
    });
    assert.equal(afterA.revision, revWhenBClaimed + 1);

    const afterB = submitDagNodeOutput(x.core, {
      projectId: x.project.id,
      runId: run0.id,
      nodeKey: "monster_track_video_recon",
      agentId: "agent-track-b",
      attemptId: leaseB.attemptId,
      leaseGeneration: leaseB.leaseGeneration,
      expectedRevision: revWhenBClaimed,
      revisionIds: [revB.id],
    });
    assert.equal(
      afterB.dag!.find((n) => n.key === "monster_track_retarget")!.status,
      "succeeded",
    );
    assert.equal(
      afterB.dag!.find((n) => n.key === "monster_track_video_recon")!.status,
      "succeeded",
    );
    assert.ok(afterB.dagState!.monster!.motionRevisionIds.includes(revA.id));
    assert.ok(afterB.dagState!.monster!.motionRevisionIds.includes(revB.id));

    // 一般旧版本提交（如非并行节点 monster_spatiotemporal_solve 携带过期 expectedRevision）仍严格返回 409
    const solveClaim = claimDagNode(x.core, {
      projectId: x.project.id,
      runId: run0.id,
      nodeKey: "monster_spatiotemporal_solve",
      agentId: "solver-agent",
    });
    const solveLease = solveClaim.dag!.find(
      (n) => n.key === "monster_spatiotemporal_solve",
    )!.lease!;
    assert.throws(
      () =>
        submitDagNodeOutput(x.core, {
          projectId: x.project.id,
          runId: run0.id,
          nodeKey: "monster_spatiotemporal_solve",
          agentId: "solver-agent",
          attemptId: solveLease.attemptId,
          leaseGeneration: solveLease.leaseGeneration,
          expectedRevision: solveClaim.revision - 1,
          revisionIds: [x.importGlb("p1_solve_stale_rev.glb").id],
        }),
      (err) => err instanceof StudioError && err.status === 409,
    );

    // 真实旧产物打回验证：当 A/B 均已产生真实产物后再次对 Gate 1 执行 request_changes，
    // 有旧产物的 A/B 必须保留 stale=true，未完成过的 monster_10gate_audit / monster_delivery_gate 保持 stale=false
    const rejectedAfterTracks = decideDagGate(x.core, {
      projectId: x.project.id,
      runId: run0.id,
      nodeKey: "monster_rig_gate",
      decision: "request_changes",
      comment: "发现绑定问题，作废已有双轨产物",
      expectedRevision: solveClaim.revision,
    });
    assert.equal(
      rejectedAfterTracks.dag!.find((n) => n.key === "monster_track_retarget")!
        .stale,
      true,
    );
    assert.equal(
      rejectedAfterTracks.dag!.find(
        (n) => n.key === "monster_track_video_recon",
      )!.stale,
      true,
    );
    assert.equal(
      rejectedAfterTracks.dag!.find(
        (n) => n.key === "monster_spatiotemporal_solve",
      )!.lease,
      undefined,
    );
    assert.equal(
      rejectedAfterTracks.dag!.find(
        (n) => n.key === "monster_spatiotemporal_solve",
      )!.stale,
      false,
    );
    assert.equal(
      rejectedAfterTracks.dag!.find((n) => n.key === "monster_10gate_audit")!
        .stale,
      false,
    );
    assert.equal(
      rejectedAfterTracks.dag!.find((n) => n.key === "monster_delivery_gate")!
        .stale,
      false,
    );
  } finally {
    x.clean();
  }
});
