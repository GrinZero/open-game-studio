import assert from "node:assert/strict";
import { test } from "node:test";
import { EventEmitter } from "node:events";
import {
  chmodSync,
  existsSync,
  mkdirSync,
  mkdtempSync,
  rmSync,
  statSync,
  utimesSync,
  writeFileSync,
} from "node:fs";
import os from "node:os";
import path from "node:path";
import type { ChildProcess } from "node:child_process";
import { StudioCore, StudioError } from "../src/server/core.js";
import {
  claimDagNode,
  createStandaloneCharacterRun,
  decideDagGate,
  failDagNode,
  inspectLocalMonsterRuntime,
  reportDagNodeProgress,
  runLocalChildProcess,
  submitDagNodeOutput,
} from "../src/server/character-workflow.js";

function makeMinimalGlb(name = "Monster"): Buffer {
  const doc = {
    asset: { version: "2.0", generator: "A1 Concurrency Test" },
    scene: 0,
    scenes: [{ name: "Scene", nodes: [0] }],
    nodes: [{ name }],
  };
  const raw = Buffer.from(JSON.stringify(doc), "utf8");
  const pad = (4 - (raw.length % 4)) % 4;
  const body = Buffer.concat([raw, Buffer.alloc(pad, 0x20)]);
  const header = Buffer.alloc(20);
  header.write("glTF", 0, "ascii");
  header.writeUInt32LE(2, 4);
  header.writeUInt32LE(20 + body.length, 8);
  header.writeUInt32LE(body.length, 12);
  header.writeUInt32LE(0x4e4f534a, 16);
  return Buffer.concat([header, body]);
}

function setupMonsterRunPastGate1() {
  const dir = mkdtempSync(path.join(os.tmpdir(), "studio-a1-"));
  const registryDir = path.join(dir, "registry");
  const coreA = new StudioCore(registryDir);
  const coreB = new StudioCore(registryDir);
  const project = coreA.projectManage({
    action: "create",
    name: "A1 并发验证",
    root: path.join(dir, "project"),
  });
  const srcGlb = coreA.importFiles(project.id, [
    { name: "monster.glb", bytes: makeMinimalGlb("MonsterMesh") },
  ]);
  const run0 = createStandaloneCharacterRun(coreA, {
    projectId: project.id,
    templateId: "monster_vnext",
    characterName: "四足并发测试怪",
    archetype: "quadruped",
    sourceModelRevisionId: srcGlb.id,
  });
  const blendRev = coreA.importFiles(project.id, [
    { name: "rig.blend", bytes: Buffer.from("BLENDER-v300-rig-test") },
  ]);
  const reportRev = coreA.importFiles(project.id, [
    {
      name: "gate1_rig_report.json",
      bytes: Buffer.from(
        JSON.stringify({
          schema: "monster-vnext-gate1-report-v1",
          passed: true,
          gate1_deformation_audit: { passed: true },
        }),
      ),
    },
  ]);
  const claimedSkin = claimDagNode(coreA, {
    projectId: project.id,
    runId: run0.id,
    nodeKey: "monster_rig_skinning",
    agentId: "skin-agent",
    agentName: "Skin Agent",
  });
  const skinLease = claimedSkin.dag!.find(
    (n) => n.key === "monster_rig_skinning",
  )!.lease!;
  submitDagNodeOutput(coreA, {
    projectId: project.id,
    runId: run0.id,
    nodeKey: "monster_rig_skinning",
    agentId: "skin-agent",
    attemptId: skinLease.attemptId,
    leaseGeneration: skinLease.leaseGeneration,
    revisionIds: [blendRev.id, reportRev.id],
    metrics: { gate1Passed: true },
  });
  const runReady = decideDagGate(coreA, {
    projectId: project.id,
    runId: run0.id,
    nodeKey: "monster_rig_gate",
    decision: "accept",
    comment: "Gate 1 OK",
  });

  return {
    dir,
    registryDir,
    coreA,
    coreB,
    project,
    run: runReady,
    stateFile: path.join(project.root, ".game-studio", "state.json"),
    clean() {
      coreA.close();
      coreB.close();
      rmSync(dir, { recursive: true, force: true });
    },
  };
}

test("A1 并发认领：100 轮双实例竞争同一节点仅 1 有效租约，迟到 report/fail/submit 全部拒绝（0 过期写）", () => {
  const x = setupMonsterRunPastGate1();
  try {
    let prevGen = 0;
    let staleWritesAllowed = 0;

    for (let round = 0; round < 100; round++) {
      const candidates = [
        { core: x.coreA, agentId: `worker-a-${round}`, agentName: "Worker A" },
        { core: x.coreB, agentId: `worker-b-${round}`, agentName: "Worker B" },
      ];
      if (round % 2 === 1) candidates.reverse();

      const winners: Array<{
        core: StudioCore;
        agentId: string;
        attemptId: string;
        leaseGeneration: number;
      }> = [];
      let conflictCount = 0;

      for (const c of candidates) {
        try {
          const claimed = claimDagNode(c.core, {
            projectId: x.project.id,
            runId: x.run.id,
            nodeKey: "monster_track_retarget",
            agentId: c.agentId,
            agentName: c.agentName,
            leaseSeconds: 60,
          });
          const lease = claimed.dag!.find(
            (n) => n.key === "monster_track_retarget",
          )!.lease!;
          assert.ok(lease.attemptId);
          assert.ok(
            typeof lease.leaseGeneration === "number" &&
              lease.leaseGeneration > prevGen,
          );
          winners.push({
            core: c.core,
            agentId: c.agentId,
            attemptId: lease.attemptId!,
            leaseGeneration: lease.leaseGeneration!,
          });
        } catch (err) {
          assert.ok(err instanceof StudioError && err.status === 409);
          conflictCount++;
        }
      }

      assert.equal(winners.length, 1, `第 ${round} 轮必须恰好有 1 个有效租约`);
      assert.equal(conflictCount, 1);
      const winner = winners[0];
      prevGen = winner.leaseGeneration;

      // 合法心跳上报不得递增主 run.revision，也不得触发 state.json 改写
      const revBeforeHb = x.coreA
        .snapshot(x.project.id)
        .runs.find((r) => r.id === x.run.id)!.revision;
      const past = new Date(Date.now() - 30_000);
      utimesSync(x.stateFile, past, past);
      const statBeforeHb = statSync(x.stateFile);

      const hbRun = reportDagNodeProgress(winner.core, {
        projectId: x.project.id,
        runId: x.run.id,
        nodeKey: "monster_track_retarget",
        agentId: winner.agentId,
        attemptId: winner.attemptId,
        leaseGeneration: winner.leaseGeneration,
        progress: 55,
        message: `round ${round}`,
      });
      assert.equal(hbRun.revision, revBeforeHb, "心跳进度不得递增整条 run 主版本");
      assert.equal(
        hbRun.dag!.find((n) => n.key === "monster_track_retarget")!.lease!
          .progress,
        55,
      );
      assert.equal(
        statSync(x.stateFile).mtimeMs,
        statBeforeHb.mtimeMs,
        "心跳进度不得改写 state.json",
      );

      // 结束本轮（fail 后下一轮可重新认领，用于验证旧 attemptId/leaseGeneration 全部被拒）
      failDagNode(winner.core, {
        projectId: x.project.id,
        runId: x.run.id,
        nodeKey: "monster_track_retarget",
        agentId: winner.agentId,
        attemptId: winner.attemptId,
        leaseGeneration: winner.leaseGeneration,
        error: `round-${round}-retry`,
      });

      // 用上一轮已失效的 attemptId 发起迟到 report / fail / submit，必须全部 409
      for (const staleCall of [
        () =>
          reportDagNodeProgress(winner.core, {
            projectId: x.project.id,
            runId: x.run.id,
            nodeKey: "monster_track_retarget",
            agentId: winner.agentId,
            attemptId: winner.attemptId,
            leaseGeneration: winner.leaseGeneration,
            progress: 99,
          }),
        () =>
          failDagNode(winner.core, {
            projectId: x.project.id,
            runId: x.run.id,
            nodeKey: "monster_track_retarget",
            agentId: winner.agentId,
            attemptId: winner.attemptId,
            leaseGeneration: winner.leaseGeneration,
            error: "stale failure",
          }),
        () =>
          submitDagNodeOutput(winner.core, {
            projectId: x.project.id,
            runId: x.run.id,
            nodeKey: "monster_track_retarget",
            agentId: winner.agentId,
            attemptId: winner.attemptId,
            leaseGeneration: winner.leaseGeneration,
            revisionIds: [],
          }),
      ]) {
        try {
          staleCall();
          staleWritesAllowed++;
        } catch (err) {
          assert.ok(err instanceof StudioError && err.status === 409);
        }
      }
    }

    assert.equal(staleWritesAllowed, 0, "100 轮中过期写入必须严格为 0");
    assert.equal(prevGen, 100);
  } finally {
    x.clean();
  }
});

test("A1 双轨并行提交：Track A 与 Track B 并发认领并先后提交，两者产物均完整留存", () => {
  const x = setupMonsterRunPastGate1();
  try {
    const revA = x.coreA.importFiles(x.project.id, [
      { name: "track_a_motion.json", bytes: Buffer.from('{"track":"A"}') },
    ]);
    const revB = x.coreB.importFiles(x.project.id, [
      { name: "track_b_motion.json", bytes: Buffer.from('{"track":"B"}') },
    ]);

    const claimA = claimDagNode(x.coreA, {
      projectId: x.project.id,
      runId: x.run.id,
      nodeKey: "monster_track_retarget",
      agentId: "agent-track-a",
      agentName: "Track A",
    });
    const leaseA = claimA.dag!.find(
      (n) => n.key === "monster_track_retarget",
    )!.lease!;

    const claimB = claimDagNode(x.coreB, {
      projectId: x.project.id,
      runId: x.run.id,
      nodeKey: "monster_track_video_recon",
      agentId: "agent-track-b",
      agentName: "Track B",
    });
    const leaseB = claimB.dag!.find(
      (n) => n.key === "monster_track_video_recon",
    )!.lease!;
    const revWhenBClaimed = claimB.revision;

    // Worker A 先提交，推动 run.revision + 1
    const afterA = submitDagNodeOutput(x.coreA, {
      projectId: x.project.id,
      runId: x.run.id,
      nodeKey: "monster_track_retarget",
      agentId: "agent-track-a",
      attemptId: leaseA.attemptId,
      leaseGeneration: leaseA.leaseGeneration,
      revisionIds: [revA.id],
      note: "Track A 完成",
    });
    assert.equal(afterA.revision, revWhenBClaimed + 1);

    // Worker B 带着认领时的旧 expectedRevision + 有效 attemptId 提交：应重验本节点后安全合并，保留 A 与 B 双方产物
    const afterB = submitDagNodeOutput(x.coreB, {
      projectId: x.project.id,
      runId: x.run.id,
      nodeKey: "monster_track_video_recon",
      agentId: "agent-track-b",
      attemptId: leaseB.attemptId,
      leaseGeneration: leaseB.leaseGeneration,
      expectedRevision: revWhenBClaimed,
      revisionIds: [revB.id],
      note: "Track B 完成",
    });

    const nodeA = afterB.dag!.find((n) => n.key === "monster_track_retarget")!;
    const nodeB = afterB.dag!.find((n) => n.key === "monster_track_video_recon")!;
    assert.equal(nodeA.status, "succeeded");
    assert.equal(nodeB.status, "succeeded");
    assert.deepEqual(nodeA.outputRevisionIds, [revA.id]);
    assert.deepEqual(nodeB.outputRevisionIds, [revB.id]);
    assert.ok(afterB.dagState!.monster!.retargetRevisionIds.includes(revA.id));
    assert.ok(afterB.dagState!.monster!.videoReconRevisionIds.includes(revB.id));
    assert.ok(afterB.dagState!.monster!.motionRevisionIds.includes(revA.id));
    assert.ok(afterB.dagState!.monster!.motionRevisionIds.includes(revB.id));

    // A/B 完成后迟到失败回调必须被拦截（0 覆盖）
    assert.throws(
      () =>
        failDagNode(x.coreA, {
          projectId: x.project.id,
          runId: x.run.id,
          nodeKey: "monster_track_retarget",
          agentId: "agent-track-a",
          attemptId: leaseA.attemptId,
          leaseGeneration: leaseA.leaseGeneration,
          error: "late failure after success",
        }),
      (err) => err instanceof StudioError && err.status === 409,
    );
  } finally {
    x.clean();
  }
});

test("A1 子进程与 timer 修复：同步 spawn 抛错不触发 TDZ、超时等待 close 或明确记录停止未确认", async () => {
  // 1. 同步 spawn 抛错（旧实现会在 finish 内访问未初始化的 timer 抛 ReferenceError）
  const syncErrRes = await runLocalChildProcess({
    workerKey: "test:sync-throw",
    command: "nonexistent",
    args: [],
    timeoutMs: 1000,
    spawnImpl: (() => {
      throw new Error("sync spawn boom");
    }) as any,
  });
  assert.equal(syncErrRes.spawnErr, "sync spawn boom");
  assert.equal(syncErrRes.timedOut, false);
  assert.equal(syncErrRes.stopConfirmed, true);

  // 2. 真实子进程超时后 SIGKILL -> 等待 close 确认停止
  const timedOutConfirmed = await runLocalChildProcess({
    workerKey: "test:timeout-confirmed",
    command: process.execPath,
    args: ["-e", "setTimeout(() => {}, 10000)"],
    timeoutMs: 80,
    killGraceMs: 1000,
  });
  assert.equal(timedOutConfirmed.timedOut, true);
  assert.equal(timedOutConfirmed.stopConfirmed, true);
  assert.match(timedOutConfirmed.spawnErr || "", /本地执行超时/);

  // 3. 模拟子进程忽略 kill（close 永不触发）-> 明确返回 stopConfirmed=false 且不挂死
  const unconfirmed = await runLocalChildProcess({
    workerKey: "test:timeout-unconfirmed",
    command: "stub",
    args: [],
    timeoutMs: 30,
    killGraceMs: 50,
    spawnImpl: (() => {
      const fake = new EventEmitter() as unknown as ChildProcess;
      (fake as any).pid = 999999;
      (fake as any).stderr = new EventEmitter();
      (fake as any).kill = () => true; // never emits close
      return fake;
    }) as any,
  });
  assert.equal(unconfirmed.timedOut, true);
  assert.equal(unconfirmed.stopConfirmed, false);
  assert.match(unconfirmed.spawnErr || "", /进程停止未确认/);
});

test("D1 环境解析对齐：显式配置 -> 当前包环境 -> 已验证登记环境，纯只读不建 venv、不跨 checkout", () => {
  const dir = mkdtempSync(path.join(os.tmpdir(), "studio-d1-"));
  try {
    const repoRoot = path.join(dir, "repo");
    const localBase = path.join(dir, "registered-runtime");
    const makeExec = (p: string) => {
      mkdirSync(path.dirname(p), { recursive: true });
      writeFileSync(p, "#!/bin/sh\nexit 0\n");
      chmodSync(p, 0o755);
      return p;
    };

    const pkgSop = path.join(
      repoRoot,
      "packages/monster/skills/monster-workflow/scripts/sop_vnext.py",
    );
    mkdirSync(path.dirname(pkgSop), { recursive: true });
    writeFileSync(pkgSop, "# sop\n");

    const regBp = makeExec(
      path.join(localBase, "blender-python-3.11", "bin", "python"),
    );
    mkdirSync(
      path.join(
        localBase,
        "blender-python-3.11",
        "lib",
        "python3.11",
        "site-packages",
        "bpy",
      ),
      { recursive: true },
    );

    // 1. 无显式配置、无包内 venv -> 回退到已验证登记环境，且绝不自动建 .venv
    const r1 = inspectLocalMonsterRuntime({
      repoRoot,
      env: {},
      localRuntimeBaseDir: localBase,
    });
    assert.equal(r1.sopScript, pkgSop);
    assert.equal(r1.sopScriptSource, "package");
    assert.equal(r1.monsterPython, undefined);
    assert.equal(r1.blenderPython, regBp);
    assert.equal(r1.blenderPythonSource, "registered-runtime:blender-python-3.11");
    assert.equal(
      existsSync(path.join(repoRoot, "packages/monster/.venv")),
      false,
      "只读查询期严禁自动创建 .venv",
    );

    // 2. 当前包环境优先于已验证登记环境
    const pkgPy = makeExec(path.join(repoRoot, "packages/monster/.venv/bin/python"));
    const pkgBp = makeExec(
      path.join(repoRoot, "packages/monster/.blender-venv/bin/python"),
    );
    const r2 = inspectLocalMonsterRuntime({
      repoRoot,
      env: {},
      localRuntimeBaseDir: localBase,
    });
    assert.equal(r2.monsterPython, pkgPy);
    assert.equal(r2.monsterPythonSource, "package-venv");
    assert.equal(r2.blenderPython, pkgBp);
    assert.equal(r2.blenderPythonSource, "package-blender-venv");

    // 3. 显式配置优先于当前包环境
    const envPy = makeExec(path.join(dir, "custom/python"));
    const envBp = makeExec(path.join(dir, "custom/blender-python"));
    const r3 = inspectLocalMonsterRuntime({
      repoRoot,
      env: { MONSTER_PYTHON: envPy, MONSTER_BLENDER_PYTHON: envBp },
      localRuntimeBaseDir: localBase,
    });
    assert.equal(r3.monsterPython, envPy);
    assert.equal(r3.monsterPythonSource, "env:MONSTER_PYTHON");
    assert.equal(r3.blenderPython, envBp);
    assert.equal(r3.blenderPythonSource, "env:MONSTER_BLENDER_PYTHON");
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});
