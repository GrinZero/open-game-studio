import { test } from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { existsSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import path from "node:path";
import os from "node:os";
import { StudioCore, StudioError } from "../src/server/core.js";
import { dispatch } from "../src/server/operations.js";
import { prepareCharacterSession } from "../src/server/codex-collaboration.js";
import {
  advanceDagNode,
  claimDagNode,
  createStandaloneCharacterRun,
  decideDagGate,
  dispatchCharacterWorkflowRoute,
  listClaimableDagNodes,
  skipDagNode,
  submitDagNodeOutput,
} from "../src/server/character-workflow.js";
import {
  MONSTER_VNEXT_DAG_TEMPLATE,
  resolveWorkflowTemplateId,
} from "../src/shared/character-dag.js";
import {
  characterCodexContext,
  nodeGuidance,
  stageGuidance,
} from "../src/shared/character-workflow-guidance.js";

function makeGlbBytes(
  nodeName = "MonsterMesh",
  mode: "valid_skinned" | "empty_arrays" | "shell" = "valid_skinned",
): Buffer {
  if (mode === "shell") {
    const doc = {
      asset: { version: "2.0", generator: "Empty Shell Test" },
      scene: 0,
      scenes: [{ name: "Scene", nodes: [0] }],
      nodes: [{ name: nodeName }],
    };
    return packGlb(doc);
  }
  if (mode === "empty_arrays") {
    const doc = {
      asset: { version: "2.0", generator: "Empty Arrays Test" },
      scene: 0,
      scenes: [{ name: "Scene", nodes: [0] }],
      nodes: [{ name: nodeName, mesh: 0, skin: 0 }, { name: "Root" }],
      meshes: [{ name: `${nodeName}_Mesh`, primitives: [] }],
      skins: [{ name: "Rig", joints: [1] }],
      animations: [{ name: "trot_loop", channels: [], samplers: [] }],
    };
    return packGlb(doc);
  }

  // Real minimal valid skinned GLB with actual BIN chunk:
  // 3 vertices (POSITION VEC3 float32, JOINTS_0 VEC4 uint8, WEIGHTS_0 VEC4 float32),
  // 2 animation keyframes (time SCALAR float32, rotation VEC4 float32).
  const pos = Buffer.from(new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]).buffer); // 36 bytes
  const joints = Buffer.from(
    new Uint8Array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]).buffer,
  ); // 12 bytes
  const weights = Buffer.from(
    new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]).buffer,
  ); // 48 bytes
  const animTime = Buffer.from(new Float32Array([0, 1]).buffer); // 8 bytes
  const animRot = Buffer.from(
    new Float32Array([0, 0, 0, 1, 0, 0.1, 0, 0.995]).buffer,
  ); // 32 bytes
  const bin = Buffer.concat([pos, joints, weights, animTime, animRot]);
  const doc = {
    asset: { version: "2.0", generator: "Monster vNext Real Minimal Test" },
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

function sha256Hex(buf: Buffer): string {
  return createHash("sha256").update(buf).digest("hex");
}

function makeValidGate10Summary(glbSha256: string, archetype = "quadruped") {
  const req = archetype === "biped" ? ["L", "R"] : ["FL", "FR", "HL", "HR"];
  return {
    schema: "monster-vnext-10gate-audit-v3",
    passed: 10,
    total: 10,
    allPassed: true,
    glbSha256,
    solverEvidencePresent: true,
    stanceSampleCount: 96,
    p95FootSlipMms: 14.2,
    hasDeformableSkin: true,
    contactPadCoverage: {
      archetype,
      required: req,
      present: req,
      missing: [],
      stanceSampleCount: 96,
      complete: true,
    },
    maxStretchRatio: 1.07,
    minGroundClearanceMm: 0.9,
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

function makePngBytes(): Buffer {
  return Buffer.from(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aM2cAAAAASUVORK5CYII=",
    "base64",
  );
}

function setup() {
  const dir = mkdtempSync(path.join(os.tmpdir(), "studio-monster-dag-"));
  const core = new StudioCore(path.join(dir, "config"));
  const project = core.projectManage({
    action: "create",
    name: "Monster vNext 测试工坊",
    root: path.join(dir, "game"),
    engine: "unity",
  });
  return {
    dir,
    core,
    project,
    importGlb(
      name: string,
      mode: "valid_skinned" | "empty_arrays" | "shell" = "valid_skinned",
    ) {
      const bytes = makeGlbBytes(name.replace(/\.glb$/, ""), mode);
      const rev = core.importFiles(project.id, [{ name, bytes }]);
      return { ...rev, sha256: sha256Hex(bytes) };
    },
    importGate1Report(passed = true, name = "gate1_rig_report.json") {
      const payload = {
        schema: "monster-vnext-gate1-report-v2",
        passed,
        gate1_deformation_audit: { passed },
      };
      return core.importFiles(project.id, [
        { name, bytes: Buffer.from(JSON.stringify(payload, null, 2), "utf8") },
      ]);
    },
    importPng(name: string) {
      return core.importFiles(project.id, [{ name, bytes: makePngBytes() }]);
    },
    clean() {
      core.close();
      rmSync(dir, { recursive: true, force: true });
    },
  };
}

function prepareMonsterReadyForGate2(
  x: ReturnType<typeof setup>,
  bakedGlb: { id: string; sha256: string },
  gate10Summary: Record<string, unknown>,
  archetype: "quadruped" | "biped" = "quadruped",
) {
  const staticGlb = x.importGlb("static.glb");
  const run0 = createStandaloneCharacterRun(x.core, {
    projectId: x.project.id,
    templateId: "monster_vnext",
    characterName: "门禁验证怪",
    archetype,
    sourceModelRevisionId: staticGlb.id,
  });
  const rigV1 = x.importGlb("rig.glb");
  const g1 = x.importGate1Report(true);
  submitDagNodeOutput(x.core, {
    projectId: x.project.id,
    runId: run0.id,
    nodeKey: "monster_rig_skinning",
    revisionIds: [rigV1.id, g1.id],
    metrics: { gate1Passed: true },
  });
  decideDagGate(x.core, {
    projectId: x.project.id,
    runId: run0.id,
    nodeKey: "monster_rig_gate",
    decision: "accept",
    comment: "Gate 1 通过",
  });
  const trackA = x.importGlb("track_a.glb");
  submitDagNodeOutput(x.core, {
    projectId: x.project.id,
    runId: run0.id,
    nodeKey: "monster_track_retarget",
    revisionIds: [trackA.id],
  });
  skipDagNode(x.core, {
    projectId: x.project.id,
    runId: run0.id,
    nodeKey: "monster_track_video_recon",
    reason: "仅跑 Track A 单轨",
  });
  const solved = x.importGlb("solved.glb");
  submitDagNodeOutput(x.core, {
    projectId: x.project.id,
    runId: run0.id,
    nodeKey: "monster_spatiotemporal_solve",
    revisionIds: [solved.id],
  });
  return submitDagNodeOutput(x.core, {
    projectId: x.project.id,
    runId: run0.id,
    nodeKey: "monster_10gate_audit",
    revisionIds: [bakedGlb.id],
    payload: { gate10Summary },
  });
}

test("Monster vNext 全生命周期：单轨 skipped 实际可认领、清理旧输出、Gate 1/2 完整闭环", async () => {
  const x = setup();
  try {
    const staticGlb = x.importGlb("lava_beast_static.glb");
    const run0 = createStandaloneCharacterRun(x.core, {
      projectId: x.project.id,
      templateId: "monster_vnext",
      characterName: "熔岩巨兽",
      archetype: "quadruped",
      sourceModelRevisionId: staticGlb.id,
    });

    assert.equal(run0.templateId, "monster_vnext");
    assert.equal(run0.templateVersion, "monster-vnext-v1.0.0");
    assert.equal(resolveWorkflowTemplateId(run0), "monster_vnext");
    assert.equal(run0.dag?.length, 8);
    assert.deepEqual(
      run0.dag?.map((n) => n.key),
      MONSTER_VNEXT_DAG_TEMPLATE.map((n) => n.key),
    );
    assert.ok(stageGuidance("monster_vnext", "monster_rig").task.length > 0);

    // Review node cannot be claimed or submitted directly
    assert.throws(
      () =>
        claimDagNode(x.core, {
          projectId: x.project.id,
          runId: run0.id,
          nodeKey: "monster_delivery_gate",
        }),
      /禁止认领/,
    );
    assert.throws(
      () =>
        dispatch(x.core, "workflow_submit_artifact", {
          projectId: x.project.id,
          runId: run0.id,
          stepKey: "monster_delivery_gate",
          revisionIds: [staticGlb.id],
          expectedRevision: run0.revision,
        }),
      /禁止通过 submit/,
    );

    const rigV1 = x.importGlb("lava_beast_rig_v1.glb");
    const g1 = x.importGate1Report(true);
    submitDagNodeOutput(x.core, {
      projectId: x.project.id,
      runId: run0.id,
      nodeKey: "monster_rig_skinning",
      revisionIds: [rigV1.id, g1.id],
      metrics: {
        boneCount: 50,
        geodesicDiffusionSec: 0.45,
        maxInfluences: 4,
        gate1Passed: true,
      },
      payload: { removedParasiticBones: ["Pair1_1.L", "Tail5"] },
    });

    const afterGate1 = decideDagGate(x.core, {
      projectId: x.project.id,
      runId: run0.id,
      nodeKey: "monster_rig_gate",
      decision: "accept",
      comment: "Gate 1 初审通过",
    });

    // Skip forbidden on core nodes
    assert.throws(
      () =>
        skipDagNode(x.core, {
          projectId: x.project.id,
          runId: run0.id,
          nodeKey: "monster_rig_skinning",
        }),
      /禁止跳过/,
    );
    assert.throws(
      () =>
        skipDagNode(x.core, {
          projectId: x.project.id,
          runId: run0.id,
          nodeKey: "monster_spatiotemporal_solve",
        }),
      /禁止跳过/,
    );

    // Single-track A + skipped B -> claimable, guidance ready, AND actual claim succeeds!
    const retargetV1 = x.importGlb("track_a_retarget_v1.glb");
    const videoOld = x.importGlb("track_b_old.glb");
    submitDagNodeOutput(x.core, {
      projectId: x.project.id,
      runId: run0.id,
      nodeKey: "monster_track_retarget",
      revisionIds: [retargetV1.id],
    });
    // First fill both tracks, then skip B -> old B output MUST be stripped from solve inputs
    submitDagNodeOutput(x.core, {
      projectId: x.project.id,
      runId: run0.id,
      nodeKey: "monster_track_video_recon",
      revisionIds: [videoOld.id],
    });
    const afterSkipB = skipDagNode(x.core, {
      projectId: x.project.id,
      runId: run0.id,
      nodeKey: "monster_track_video_recon",
      reason: "单轨 Track A 运行",
    });
    // Skipping the OTHER track too MUST be rejected (409)
    assert.throws(
      () =>
        skipDagNode(x.core, {
          projectId: x.project.id,
          runId: run0.id,
          nodeKey: "monster_track_retarget",
        }),
      /禁止同时跳过/,
    );
    const solveAfterSkipB = afterSkipB.dag!.find(
      (n) => n.key === "monster_spatiotemporal_solve",
    )!;
    assert.equal(solveAfterSkipB.status, "awaiting_agent");
    assert.deepEqual(solveAfterSkipB.inputRevisionIds, [retargetV1.id]);
    assert.equal(
      nodeGuidance(afterSkipB, "monster_spatiotemporal_solve").ready,
      true,
    );
    const claimable = listClaimableDagNodes(x.core, {
      projectId: x.project.id,
      runId: run0.id,
    });
    assert.ok(
      claimable.nodes.some(
        (n) => n.node.key === "monster_spatiotemporal_solve",
      ),
    );

    // Actually claim solve!
    const claimedSolve = claimDagNode(x.core, {
      projectId: x.project.id,
      runId: run0.id,
      nodeKey: "monster_spatiotemporal_solve",
      agentId: "solver-worker",
      agentName: "Solver",
    });
    const solveLease = claimedSolve.dag!.find(
      (n) => n.key === "monster_spatiotemporal_solve",
    )!.lease!;

    // Empty submission on Monster output node MUST be rejected
    assert.throws(
      () =>
        submitDagNodeOutput(x.core, {
          projectId: x.project.id,
          runId: run0.id,
          nodeKey: "monster_spatiotemporal_solve",
          agentId: "solver-worker",
          attemptId: solveLease.attemptId,
          leaseGeneration: solveLease.leaseGeneration,
          revisionIds: [],
        }),
      /禁止空提交/,
    );

    const solvedGlb = x.importGlb("lava_beast_solved.glb");
    submitDagNodeOutput(x.core, {
      projectId: x.project.id,
      runId: run0.id,
      nodeKey: "monster_spatiotemporal_solve",
      agentId: "solver-worker",
      attemptId: solveLease.attemptId,
      leaseGeneration: solveLease.leaseGeneration,
      revisionIds: [solvedGlb.id],
    });
    const bakedGlb = x.importGlb("lava_beast_baked_clean.glb", "valid_skinned");
    const afterAudit = submitDagNodeOutput(x.core, {
      projectId: x.project.id,
      runId: run0.id,
      nodeKey: "monster_10gate_audit",
      revisionIds: [bakedGlb.id],
      payload: {
        gate10Summary: makeValidGate10Summary(bakedGlb.sha256, "quadruped"),
      },
    });

    // Exporting BEFORE Gate 2 accept MUST be rejected!
    assert.throws(
      () =>
        x.core.exportBundle({
          projectId: x.project.id,
          runId: run0.id,
          revisionIds: [bakedGlb.id],
          expectedRevision: afterAudit.revision,
          idempotencyKey: "export-before-accept",
        }),
      /必须先通过 Gate 2/,
    );

    // Production advanceDagNode on monster_10gate_audit MUST NOT fabricate fake GLBs
    await assert.rejects(
      () =>
        advanceDagNode(x.core, {
          projectId: x.project.id,
          runId: run0.id,
          nodeKey: "monster_10gate_audit",
          executor: "local",
        }),
      /禁止生成占位 GLB|未检测到本地/,
    );

    // Accept Gate 2 -> run succeeds -> formal export of exact accepted revision succeeds!
    const finished = decideDagGate(x.core, {
      projectId: x.project.id,
      runId: run0.id,
      nodeKey: "monster_delivery_gate",
      decision: "accept",
      comment: "真实 10/10 证据核验通过，入库放行",
    });
    assert.equal(finished.status, "succeeded");
    const exported = x.core.exportBundle({
      projectId: x.project.id,
      runId: run0.id,
      revisionIds: [bakedGlb.id],
      expectedRevision: finished.revision,
      idempotencyKey: "export-after-accept-ok",
    });
    assert.equal(exported.validation.visual, "passed");

    // Raw download without runId MUST stay visual: "not_verified"
    const rawDownload = x.core.exportBundle({
      projectId: x.project.id,
      revisionIds: [bakedGlb.id],
      idempotencyKey: "raw-no-runid-export",
    });
    assert.equal(rawDownload.validation.visual, "not_verified");

    // Re-audit with new GLB B MUST update delivery inputs AND invalidate prior approval!
    const bakedGlbB = x.importGlb("lava_beast_baked_B.glb", "valid_skinned");
    const afterReAudit = submitDagNodeOutput(x.core, {
      projectId: x.project.id,
      runId: run0.id,
      nodeKey: "monster_10gate_audit",
      revisionIds: [bakedGlbB.id],
      payload: {
        gate10Summary: makeValidGate10Summary(bakedGlbB.sha256, "quadruped"),
      },
    });
    assert.equal(afterReAudit.status, "active");
    assert.deepEqual(
      afterReAudit.steps.find((s) => s.key === "delivery")!.inputRevisionIds,
      [bakedGlbB.id],
    );
    // Exporting old A or unapproved B MUST both fail
    assert.throws(
      () =>
        x.core.exportBundle({
          projectId: x.project.id,
          runId: run0.id,
          revisionIds: [bakedGlb.id],
          expectedRevision: afterReAudit.revision,
          idempotencyKey: "export-stale-A",
        }),
      /完全一致|必须先通过 Gate 2/,
    );
    assert.throws(
      () =>
        x.core.exportBundle({
          projectId: x.project.id,
          runId: run0.id,
          revisionIds: [bakedGlbB.id],
          expectedRevision: afterReAudit.revision,
          idempotencyKey: "export-unapproved-B",
        }),
      /必须先通过 Gate 2/,
    );
    void afterGate1;
  } finally {
    x.clean();
  }
});

test("Monster vNext Gate 2 对抗负例：空壳数组、字段冲突、字符串布尔、残缺/重复 G 项、重交 {} 清缓存", () => {
  const x = setup();
  try {
    const cases: Array<{
      name: string;
      glbMode?: "valid_skinned" | "empty_arrays" | "shell";
      mutate: (s: Record<string, unknown>) => Record<string, unknown>;
    }> = [
      {
        name: "7/10",
        mutate: (s) => ({ ...s, passed: 7, allPassed: false }),
      },
      {
        name: "empty_items_missing_p95",
        mutate: (s) => {
          const copy: Record<string, unknown> = {
            ...s,
            items: [],
            hasDeformableSkin: false,
          };
          delete copy.p95FootSlipMms;
          return copy;
        },
      },
      {
        name: "invalid_status_and_string_bool",
        mutate: (s) => ({
          ...s,
          items: [{ id: "G01", label: "G01", status: "FAIL", passed: true }],
          contactPadCoverage: {
            ...(s.contactPadCoverage as Record<string, unknown>),
            complete: "false",
          },
        }),
      },
      {
        name: "alias_conflict",
        mutate: (s) => ({
          ...s,
          all_passed: false,
          solver_evidence_present: false,
          p95_foot_slip_mms: 999,
        }),
      },
      {
        name: "duplicate_gate_id",
        mutate: (s) => {
          const items = [...(s.items as Array<Record<string, unknown>>)];
          items[9] = { ...items[0] };
          return { ...s, items };
        },
      },
      {
        name: "empty_arrays_fake_skinned_glb",
        glbMode: "empty_arrays",
        mutate: (s) => s,
      },
      {
        name: "shell_glb",
        glbMode: "shell",
        mutate: (s) => s,
      },
    ];

    for (const c of cases) {
      const glb = x.importGlb(`${c.name}.glb`, c.glbMode || "valid_skinned");
      const summary = c.mutate(makeValidGate10Summary(glb.sha256, "quadruped"));
      const run = prepareMonsterReadyForGate2(x, glb, summary);
      assert.throws(
        () =>
          decideDagGate(x.core, {
            projectId: x.project.id,
            runId: run.id,
            nodeKey: "monster_delivery_gate",
            decision: "accept",
          }),
        (err) => err instanceof StudioError && err.status === 400,
        `case ${c.name} must be rejected by Gate 2`,
      );
    }

    // Re-submitting {} after a valid pass MUST clear previous gate10Summary and block accept!
    const validGlb = x.importGlb("clear_cache.glb", "valid_skinned");
    const run = prepareMonsterReadyForGate2(
      x,
      validGlb,
      makeValidGate10Summary(validGlb.sha256, "quadruped"),
    );
    submitDagNodeOutput(x.core, {
      projectId: x.project.id,
      runId: run.id,
      nodeKey: "monster_10gate_audit",
      revisionIds: [validGlb.id],
      payload: {},
    });
    assert.throws(
      () =>
        decideDagGate(x.core, {
          projectId: x.project.id,
          runId: run.id,
          nodeKey: "monster_delivery_gate",
          decision: "accept",
        }),
      /缺少 10 项门禁审计报告/,
    );
  } finally {
    x.clean();
  }
});

test("Monster vNext 与默认 23 节点 character_whole 模板同库共存无冲突", () => {
  const x = setup();
  try {
    const img = x.importPng("hero.png");
    const glb = x.importGlb("dragon.glb");

    const charRun = createStandaloneCharacterRun(x.core, {
      projectId: x.project.id,
      characterName: "星铸少女",
      sourceImageRevisionId: img.id,
    });
    const monsterRun = createStandaloneCharacterRun(x.core, {
      projectId: x.project.id,
      templateId: "monster_vnext",
      characterName: "苍穹飞龙",
      archetype: "winged",
      sourceModelRevisionId: glb.id,
    });

    assert.equal(charRun.templateVersion, "character-v1.0.0");
    assert.equal(charRun.dag?.length, 23);
    assert.equal(monsterRun.templateVersion, "monster-vnext-v1.0.0");
    assert.equal(monsterRun.dag?.length, 8);

    const monsterSession = prepareCharacterSession(x.core, x.project.id, {
      runId: monsterRun.id,
      nodeKey: "monster_rig_skinning",
      expectedRevision: monsterRun.revision,
      referenceRevisionIds: [glb.id],
      prompt: "按飞翼生物原型清理寄生翼骨并完成测地蒙皮",
    });
    assert.ok(
      monsterSession.workbenchUrl.includes("nodeKey=monster_rig_skinning"),
    );

    const snap = x.core.snapshot(x.project.id);
    assert.equal(nodeGuidance(monsterRun, "monster_rig_skinning").ready, true);
    const ctx = characterCodexContext(snap, monsterRun, "monster_rig_skinning");
    assert.match(ctx.characterTarget!.request, /monster_vnext/);
  } finally {
    x.clean();
  }
});

test("Monster vNext 接受真实 CLI v3 audit.json 并在 Gate 2 accept 后正式导出", () => {
  const x = setup();
  try {
    const baked = x.importGlb("valid_cli_audit.glb", "valid_skinned");
    const cliAuditPayload = {
      schema: "monster-vnext-10gate-audit-v3",
      glb_sha256: baked.sha256,
      solver_evidence_present: true,
      contact_pad_coverage: {
        archetype: "biped",
        required: ["L", "R"],
        present: ["L", "R"],
        missing: [],
        stance_sample_count: 64,
        complete: true,
      },
      binary_channels: {
        non_root_translation_channels: 0,
        scale_channels: 0,
      },
      roundtrip: {
        real_anim_p99_edge_stretch: 1.09,
        real_mesh_max_floor_pen_mm: 0.1,
        loop_closure_mesh_vert_err_mm: 0.001,
        has_deformable_skin: true,
      },
      gates: {
        schema: "monster-vnext-10gate-audit-v3",
        all_passed: true,
        passed_count: 10,
        total_gates: 10,
        p95_foot_slip_mms: 11.4,
        gates: Object.fromEntries(
          Array.from({ length: 10 }, (_, i) => [
            `G${String(i + 1).padStart(2, "0")}`,
            { pass: true, status: "pass", value: "ok", threshold: "ok" },
          ]),
        ),
      },
    };
    const run = prepareMonsterReadyForGate2(
      x,
      baked,
      cliAuditPayload as unknown as Record<string, unknown>,
      "biped",
    );
    const accepted = decideDagGate(x.core, {
      projectId: x.project.id,
      runId: run.id,
      nodeKey: "monster_delivery_gate",
      decision: "accept",
      comment: "CLI v3 audit accepted",
    });
    const bundle = x.core.exportBundle({
      projectId: x.project.id,
      runId: run.id,
      revisionIds: [baked.id],
      expectedRevision: accepted.revision,
      idempotencyKey: "monster-valid-export-001",
    });
    assert.equal(bundle.validation.technical, "passed");
    assert.equal(bundle.validation.visual, "passed");

    const draft = createStandaloneCharacterRun(x.core, {
      projectId: x.project.id,
      templateId: "monster_vnext",
      characterName: "草案怪",
      archetype: "quadruped",
    });
    const glb = x.importGlb("arachnid_boss.glb");
    const configured = dispatchCharacterWorkflowRoute(
      x.core,
      x.project.id,
      "update-monster-config",
      {
        runId: draft.id,
        sourceModelRevisionId: glb.id,
        expectedRevision: draft.revision,
      },
    ) as typeof draft;
    assert.equal(configured.dag![0].status, "succeeded");
  } finally {
    x.clean();
  }
});

test(
  "Monster vNext 本地异步 advanceDagNode(local) 实测 Spirit 蒙皮与完整注册",
  { timeout: 120_000 },
  async (t) => {
    const spiritPath =
      "/Users/bugyaluwang/project/starforger/scratch/work/chr_26c9d9ce024a459b8188599d20e46be3/rig/rig_f5704bb14621481488a03b7ab253524b/g1_diagnostics/candidate_1_full.glb";
    const bpBase = path.join(
      os.homedir(),
      ".local/share/codex-integrations/game-studio-local",
    );
    if (!existsSync(spiritPath) || !existsSync(bpBase)) {
      t.skip("local Spirit GLB or blender-python unavailable");
      return;
    }
    const x = setup();
    try {
      const rev = x.core.importPaths(x.project.id, [spiritPath], {
        name: "Thorn Spirit Static",
        allowExternalCopy: true,
      });
      const run = createStandaloneCharacterRun(x.core, {
        projectId: x.project.id,
        templateId: "monster_vnext",
        characterName: "Thorn Spirit Async",
        archetype: "biped",
        sourceModelRevisionId: rev.id,
      });
      const afterSkin = await advanceDagNode(x.core, {
        projectId: x.project.id,
        runId: run.id,
        nodeKey: "monster_rig_skinning",
        executor: "local",
      });
      const skinNode = afterSkin.dag!.find(
        (n) => n.key === "monster_rig_skinning",
      )!;
      assert.equal(skinNode.status, "succeeded");
      assert.equal(skinNode.metrics?.gate1Passed, true);
      assert.ok(skinNode.outputRevisionIds.length >= 4);
      assert.ok(afterSkin.dagState?.monster?.activePreviewRevisionId);
      const previewRev = x.core
        .snapshot(x.project.id)
        .assets.flatMap((a) => a.revisions)
        .find(
          (r) => r.id === afterSkin.dagState!.monster!.activePreviewRevisionId,
        );
      assert.ok(previewRev?.files[0]?.name.endsWith(".glb"));
    } finally {
      x.clean();
    }
  },
);

test("Round 2 #1/#3: 未改写长键名真实 CLI audit_*.json 全流程通过，长短键冲突与多 GLB 夹带被拒绝", () => {
  const base =
    "/Users/bugyaluwang/Library/Application Support/orca/chat-scratch/931adb3b37e9fcef520df57db1a0eab3/monster-workflow-phase2";
  const samples: Array<{
    archetype: "quadruped" | "biped";
    glb: string;
    audit: string;
  }> = [
    {
      archetype: "quadruped",
      glb: path.join(base, "hunter_q2/trot.glb"),
      audit: path.join(base, "hunter_q2/audit_trot.json"),
    },
    {
      archetype: "biped",
      glb: path.join(base, "spirit/biped_walk.glb"),
      audit: path.join(base, "spirit/audit_biped_walk.json"),
    },
    {
      archetype: "biped",
      glb: path.join(base, "spirit/biped_run.glb"),
      audit: path.join(base, "spirit/audit_biped_run.json"),
    },
  ];
  const x = setup();
  try {
    for (let idx = 0; idx < samples.length; idx++) {
      const s = samples[idx];
      if (!existsSync(s.glb) || !existsSync(s.audit)) continue;
      const glbRev = x.core.importPaths(x.project.id, [s.glb], {
        allowExternalCopy: true,
      });
      const auditRev = x.core.importPaths(x.project.id, [s.audit], {
        allowExternalCopy: true,
      });
      const staticGlb = x.importGlb(`static_${idx}.glb`);
      const run0 = createStandaloneCharacterRun(x.core, {
        projectId: x.project.id,
        templateId: "monster_vnext",
        characterName: `CLI样本_${idx}`,
        archetype: s.archetype,
        sourceModelRevisionId: staticGlb.id,
      });
      const rig = x.importGlb(`rig_${idx}.glb`);
      const g1 = x.importGate1Report(true, `gate1_${idx}.json`);
      submitDagNodeOutput(x.core, {
        projectId: x.project.id,
        runId: run0.id,
        nodeKey: "monster_rig_skinning",
        revisionIds: [rig.id, g1.id],
      });
      decideDagGate(x.core, {
        projectId: x.project.id,
        runId: run0.id,
        nodeKey: "monster_rig_gate",
        decision: "accept",
      });
      const ta = x.importGlb(`ta_${idx}.glb`);
      submitDagNodeOutput(x.core, {
        projectId: x.project.id,
        runId: run0.id,
        nodeKey: "monster_track_retarget",
        revisionIds: [ta.id],
      });
      skipDagNode(x.core, {
        projectId: x.project.id,
        runId: run0.id,
        nodeKey: "monster_track_video_recon",
      });
      const solved = x.importGlb(`solved_${idx}.glb`);
      submitDagNodeOutput(x.core, {
        projectId: x.project.id,
        runId: run0.id,
        nodeKey: "monster_spatiotemporal_solve",
        revisionIds: [solved.id],
      });

      // Unmodified raw CLI audit JSON (with G01_zero_child_translation_tracks..G10_* long keys!)
      const rawAuditJson = JSON.parse(readFileSync(s.audit, "utf8"));
      submitDagNodeOutput(x.core, {
        projectId: x.project.id,
        runId: run0.id,
        nodeKey: "monster_10gate_audit",
        revisionIds: [glbRev.id, auditRev.id],
        payload: { gate10Summary: rawAuditJson },
      });
      const accepted = decideDagGate(x.core, {
        projectId: x.project.id,
        runId: run0.id,
        nodeKey: "monster_delivery_gate",
        decision: "accept",
      });
      assert.equal(accepted.status, "succeeded");
      const bundle = x.core.exportBundle({
        projectId: x.project.id,
        runId: run0.id,
        revisionIds: [glbRev.id],
        expectedRevision: accepted.revision,
        idempotencyKey: `cli-real-export-${idx}`,
      });
      assert.equal(bundle.validation.visual, "passed");
    }

    // Long + short key conflict (G01 and G01_zero_child_translation_tracks both present) MUST fail!
    const goodGlb = x.importGlb("dup_key.glb");
    const conflictSummary = makeValidGate10Summary(goodGlb.sha256, "quadruped");
    conflictSummary.items.push({
      id: "G01_zero_child_translation_tracks",
      label: "dup",
      passed: true,
      status: "pass",
    });
    const runDup = prepareMonsterReadyForGate2(x, goodGlb, conflictSummary);
    assert.throws(
      () =>
        decideDagGate(x.core, {
          projectId: x.project.id,
          runId: runDup.id,
          nodeKey: "monster_delivery_gate",
          decision: "accept",
        }),
      /重复|冲突/,
    );

    // Multi-GLB smuggling inside ONE revision MUST fail BOTH accept and exportBundle!
    const goodBytes = makeGlbBytes("good", "valid_skinned");
    const shellBytes = makeGlbBytes("unreviewed", "shell");
    const multiRev = x.core.importFiles(x.project.id, [
      { name: "good.glb", bytes: goodBytes },
      { name: "unreviewed.glb", bytes: shellBytes },
    ]);
    const runMulti = prepareMonsterReadyForGate2(
      x,
      { id: multiRev.id, sha256: sha256Hex(goodBytes) },
      makeValidGate10Summary(sha256Hex(goodBytes), "quadruped"),
    );
    assert.throws(
      () =>
        decideDagGate(x.core, {
          projectId: x.project.id,
          runId: runMulti.id,
          nodeKey: "monster_delivery_gate",
          decision: "accept",
        }),
      /多份 \.glb|夹带/,
    );
  } finally {
    x.clean();
  }
});

test(
  "Round 2 #2/#6: Gate 1 失败硬阻断 accept 与下游认领；显式 -Y 参数正常执行",
  { timeout: 120_000 },
  async (t) => {
    const x = setup();
    try {
      // Part A: Explicit failed Gate 1 JSON report blocks accept & Track A/B claim
      const staticGlb = x.importGlb("g1_fail_static.glb");
      const runFail = createStandaloneCharacterRun(x.core, {
        projectId: x.project.id,
        templateId: "monster_vnext",
        characterName: "Gate1失败怪",
        archetype: "quadruped",
        sourceModelRevisionId: staticGlb.id,
      });
      const rig = x.importGlb("g1_fail_rig.glb");
      const badG1 = x.importGate1Report(false, "gate1_rig_report.json");
      const afterBadSkin = submitDagNodeOutput(x.core, {
        projectId: x.project.id,
        runId: runFail.id,
        nodeKey: "monster_rig_skinning",
        revisionIds: [rig.id, badG1.id],
      });
      assert.equal(
        afterBadSkin.dag!.find((n) => n.key === "monster_rig_skinning")!.status,
        "failed",
      );
      assert.throws(
        () =>
          decideDagGate(x.core, {
            projectId: x.project.id,
            runId: runFail.id,
            nodeKey: "monster_rig_gate",
            decision: "accept",
          }),
        /Gate 1 硬阻断|上游依赖/,
      );
      assert.throws(
        () =>
          claimDagNode(x.core, {
            projectId: x.project.id,
            runId: runFail.id,
            nodeKey: "monster_track_retarget",
          }),
        /前置 DAG 节点尚未完成/,
      );

      // Part B: Explicit forwardAxis="-Y" on real Spirit GLB must not fail argparse!
      const spiritPath =
        "/Users/bugyaluwang/project/starforger/scratch/work/chr_26c9d9ce024a459b8188599d20e46be3/rig/rig_f5704bb14621481488a03b7ab253524b/g1_diagnostics/candidate_1_full.glb";
      const bpBase = path.join(
        os.homedir(),
        ".local/share/codex-integrations/game-studio-local",
      );
      if (!existsSync(spiritPath) || !existsSync(bpBase)) {
        t.skip("local Spirit GLB or blender-python unavailable");
        return;
      }
      const rev = x.core.importPaths(x.project.id, [spiritPath], {
        name: "Spirit -Y",
        allowExternalCopy: true,
      });
      const runNegY = createStandaloneCharacterRun(x.core, {
        projectId: x.project.id,
        templateId: "monster_vnext",
        characterName: "Spirit NegY",
        archetype: "biped",
        sourceModelRevisionId: rev.id,
      });
      dispatchCharacterWorkflowRoute(
        x.core,
        x.project.id,
        "update-monster-config",
        {
          runId: runNegY.id,
          topologySpec: { forwardAxis: "-Y" },
          expectedRevision: runNegY.revision,
        },
      );
      const afterNegY = await advanceDagNode(x.core, {
        projectId: x.project.id,
        runId: runNegY.id,
        nodeKey: "monster_rig_skinning",
        executor: "local",
      });
      assert.equal(
        afterNegY.dag!.find((n) => n.key === "monster_rig_skinning")!.status,
        "succeeded",
      );
      assert.equal(
        afterNegY.dag!.find((n) => n.key === "monster_rig_skinning")!.metrics
          ?.gate1Passed,
        true,
      );
    } finally {
      x.clean();
    }
  },
);
