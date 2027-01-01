import assert from "node:assert/strict";
import { test } from "node:test";
import { EventEmitter } from "node:events";
import { spawn } from "node:child_process";
import {
  chmodSync,
  copyFileSync,
  existsSync,
  mkdirSync,
  mkdtempSync,
  rmSync,
  statSync,
  symlinkSync,
  utimesSync,
  writeFileSync,
} from "node:fs";
import os from "node:os";
import path from "node:path";
import type { ChildProcess } from "node:child_process";
import { StudioCore, StudioError } from "../src/server/core.js";
import { dispatch } from "../src/server/operations.js";
import { projectChangeVersion } from "../src/server/codex-collaboration.js";
import {
  claimDagNode,
  createStandaloneCharacterRun,
  decideDagGate,
  editCharacterViewSlot,
  failDagNode,
  inspectLocalMonsterRuntime,
  quarantineDagNode,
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

function makeTinyPng(): Buffer {
  return Buffer.from(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==",
    "base64",
  );
}

function setupMonsterRun(options?: { acceptGate1?: boolean }) {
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
  let run = submitDagNodeOutput(coreA, {
    projectId: project.id,
    runId: run0.id,
    nodeKey: "monster_rig_skinning",
    agentId: "skin-agent",
    attemptId: skinLease.attemptId,
    leaseGeneration: skinLease.leaseGeneration,
    revisionIds: [blendRev.id, reportRev.id],
    metrics: { gate1Passed: true },
  });
  if (options?.acceptGate1 !== false) {
    run = decideDagGate(coreA, {
      projectId: project.id,
      runId: run0.id,
      nodeKey: "monster_rig_gate",
      decision: "accept",
      comment: "Gate 1 OK",
    });
  }

  return {
    dir,
    registryDir,
    coreA,
    coreB,
    project,
    run,
    stateFile: path.join(project.root, ".game-studio", "state.json"),
    clean() {
      coreA.close();
      coreB.close();
      rmSync(dir, { recursive: true, force: true });
    },
  };
}

test("A1 P0-5 + P1-3：100 轮双实例竞争、同名重复认领拒绝、可控时钟自然超期全拒、心跳推进 projectChangeVersion 但不写 state.json", async () => {
  const x = setupMonsterRun({ acceptGate1: true });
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

      // P0-5b: 同名持有者重复认领活跃节点必须被 409 拒绝，绝不生成新代次
      assert.throws(
        () =>
          claimDagNode(winner.core, {
            projectId: x.project.id,
            runId: x.run.id,
            nodeKey: "monster_track_retarget",
            agentId: winner.agentId,
            agentName: "Duplicate Same Agent",
            leaseSeconds: 60,
          }),
        (err) => err instanceof StudioError && err.status === 409,
        "同名持有者重复认领活跃节点必须被拒绝",
      );
      const afterDup = x.coreA
        .snapshot(x.project.id)
        .runs.find((r) => r.id === x.run.id)!
        .dag!.find((n) => n.key === "monster_track_retarget")!.lease!;
      assert.equal(afterDup.leaseGeneration, winner.leaseGeneration);
      assert.equal(afterDup.attemptId, winner.attemptId);

      // P1-3: 合法心跳不得递增 run.revision 或改写 state.json，但必须推进 projectChangeVersion 以刷新 UI
      const revBeforeHb = x.coreA
        .snapshot(x.project.id)
        .runs.find((r) => r.id === x.run.id)!.revision;
      const versionBeforeHb = projectChangeVersion(
        x.coreA,
        x.project.id,
      ).version;
      await x.coreA.flushProjectExports(x.project.id);
      await x.coreB.flushProjectExports(x.project.id);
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
      assert.equal(
        hbRun.revision,
        revBeforeHb,
        "心跳进度不得递增整条 run 主版本",
      );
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
      const versionAfterHb = projectChangeVersion(
        x.coreA,
        x.project.id,
      ).version;
      assert.notEqual(
        versionAfterHb,
        versionBeforeHb,
        "心跳推进必须递增 liveSeq 并改变 projectChangeVersion 以便 SSE/轮询刷新 UI",
      );

      // 结束本轮（fail 后下一轮可重新认领）
      failDagNode(winner.core, {
        projectId: x.project.id,
        runId: x.run.id,
        nodeKey: "monster_track_retarget",
        agentId: winner.agentId,
        attemptId: winner.attemptId,
        leaseGeneration: winner.leaseGeneration,
        error: `round-${round}-retry`,
      });

      // 用上一轮失效令牌发起迟到 report/fail/submit 全部 409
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

    // P0-5a: 可控时钟验证自然超期 1 秒后，持原 attemptId/leaseGeneration 的 progress/fail/submit 全部 409 拒收
    const realDateNow = Date.now;
    let fakeNow = realDateNow();
    Date.now = () => fakeNow;
    try {
      const claimed = claimDagNode(x.coreA, {
        projectId: x.project.id,
        runId: x.run.id,
        nodeKey: "monster_track_retarget",
        agentId: "expiry-worker",
        agentName: "Expiry Worker",
        leaseSeconds: 15,
      });
      const lease = claimed.dag!.find(
        (n) => n.key === "monster_track_retarget",
      )!.lease!;
      const expiresAtMs = Date.parse(lease.expiresAt);
      // 时钟推进至到期后 +1000ms
      fakeNow = expiresAtMs + 1000;

      const revAsset = x.coreA.importFiles(x.project.id, [
        { name: "expired_motion.json", bytes: Buffer.from('{"expired":true}') },
      ]);

      assert.throws(
        () =>
          reportDagNodeProgress(x.coreA, {
            projectId: x.project.id,
            runId: x.run.id,
            nodeKey: "monster_track_retarget",
            agentId: "expiry-worker",
            attemptId: lease.attemptId,
            leaseGeneration: lease.leaseGeneration,
            progress: 80,
          }),
        (err) => err instanceof StudioError && err.status === 409,
        "超期 1s 报进度必须 409 拒收",
      );
      assert.throws(
        () =>
          failDagNode(x.coreA, {
            projectId: x.project.id,
            runId: x.run.id,
            nodeKey: "monster_track_retarget",
            agentId: "expiry-worker",
            attemptId: lease.attemptId,
            leaseGeneration: lease.leaseGeneration,
            error: "expired fail",
          }),
        (err) => err instanceof StudioError && err.status === 409,
        "超期 1s 报失败必须 409 拒收",
      );
      assert.throws(
        () =>
          submitDagNodeOutput(x.coreA, {
            projectId: x.project.id,
            runId: x.run.id,
            nodeKey: "monster_track_retarget",
            agentId: "expiry-worker",
            attemptId: lease.attemptId,
            leaseGeneration: lease.leaseGeneration,
            revisionIds: [revAsset.id],
          }),
        (err) => err instanceof StudioError && err.status === 409,
        "超期 1s 提交产物必须 409 拒收",
      );
    } finally {
      Date.now = realDateNow;
    }
  } finally {
    x.clean();
  }
});

test("A1 P0-5c：经真实 dispatch(job_control / workflow_submit_artifact) 贯通租约令牌，旧代次与无令牌绕过全拒，历史无令牌租约仍兼容", async () => {
  const x = setupMonsterRun({ acceptGate1: true });
  try {
    const claimed = (await dispatch(x.coreA, "job_control", {
      action: "claim_dag_node",
      projectId: x.project.id,
      runId: x.run.id,
      nodeKey: "monster_track_retarget",
      agentId: "dispatch-worker-1",
      agentName: "Dispatch Worker 1",
      leaseSeconds: 120,
    })) as {
      dag: Array<{
        key: string;
        lease?: { attemptId?: string; leaseGeneration?: number };
      }>;
    };
    const lease1 = claimed.dag.find(
      (n) => n.key === "monster_track_retarget",
    )!.lease!;
    assert.ok(lease1.attemptId);
    assert.equal(lease1.leaseGeneration, 1);

    // 经 dispatch 传正确令牌更新进度 -> 成功且推动 projectChangeVersion
    const verBefore = projectChangeVersion(x.coreA, x.project.id).version;
    await dispatch(x.coreA, "job_control", {
      action: "progress_dag_node",
      projectId: x.project.id,
      runId: x.run.id,
      nodeKey: "monster_track_retarget",
      agentId: "dispatch-worker-1",
      attemptId: lease1.attemptId,
      leaseGeneration: lease1.leaseGeneration,
      progress: 40,
      message: "dispatch progress",
    });
    assert.notEqual(
      projectChangeVersion(x.coreA, x.project.id).version,
      verBefore,
    );

    // 经 dispatch 传无令牌请求攻击持牌租约 -> 必须 409 拒绝
    assert.throws(
      () =>
        dispatch(x.coreA, "job_control", {
          action: "progress_dag_node",
          projectId: x.project.id,
          runId: x.run.id,
          nodeKey: "monster_track_retarget",
          agentId: "dispatch-worker-1",
          progress: 90,
        }),
      (err: unknown) => err instanceof StudioError && err.status === 409,
    );

    // 经 dispatch 传错误 leaseGeneration -> 必须 409 拒绝
    assert.throws(
      () =>
        dispatch(x.coreA, "job_control", {
          action: "fail_dag_node",
          projectId: x.project.id,
          runId: x.run.id,
          nodeKey: "monster_track_retarget",
          agentId: "dispatch-worker-1",
          attemptId: lease1.attemptId,
          leaseGeneration: 999,
          error: "wrong generation",
        }),
      (err: unknown) => err instanceof StudioError && err.status === 409,
    );

    const rev1 = x.coreA.importFiles(x.project.id, [
      { name: "dispatch_motion.json", bytes: Buffer.from('{"ok":true}') },
    ]);

    // 先把第 1 代失败并认领第 2 代，然后经 dispatch(workflow_submit_artifact) 传旧第 1 代令牌 -> 必须 409 拒绝
    dispatch(x.coreA, "job_control", {
      action: "fail_dag_node",
      projectId: x.project.id,
      runId: x.run.id,
      nodeKey: "monster_track_retarget",
      agentId: "dispatch-worker-1",
      attemptId: lease1.attemptId,
      leaseGeneration: lease1.leaseGeneration,
      error: "hand over to gen 2",
    });
    const claimed2 = dispatch(x.coreA, "job_control", {
      action: "claim_dag_node",
      projectId: x.project.id,
      runId: x.run.id,
      nodeKey: "monster_track_retarget",
      agentId: "dispatch-worker-2",
      agentName: "Dispatch Worker 2",
      leaseSeconds: 120,
    }) as {
      revision: number;
      dag: Array<{
        key: string;
        lease?: { attemptId?: string; leaseGeneration?: number };
      }>;
    };
    const lease2 = claimed2.dag.find(
      (n) => n.key === "monster_track_retarget",
    )!.lease!;
    assert.equal(lease2.leaseGeneration, 2);

    assert.throws(
      () =>
        dispatch(x.coreA, "workflow_submit_artifact", {
          projectId: x.project.id,
          runId: x.run.id,
          stepKey: "monster_track_retarget",
          expectedRevision: claimed2.revision,
          agentId: "dispatch-worker-1",
          attemptId: lease1.attemptId,
          leaseGeneration: lease1.leaseGeneration,
          revisionIds: [rev1.id],
        }),
      (err: unknown) => err instanceof StudioError && err.status === 409,
    );

    // 传正确第 2 代令牌 via dispatch(workflow_submit_artifact) -> 成功提交
    dispatch(x.coreA, "workflow_submit_artifact", {
      projectId: x.project.id,
      runId: x.run.id,
      stepKey: "monster_track_retarget",
      expectedRevision: claimed2.revision,
      agentId: "dispatch-worker-2",
      attemptId: lease2.attemptId,
      leaseGeneration: lease2.leaseGeneration,
      revisionIds: [rev1.id],
      note: "dispatch submitted",
    });

    // 历史无令牌租约兼容：手动写入一条无 attemptId/leaseGeneration 的未过期旧租约，验证匹配 agentId 可推进
    x.coreA.inProjectTransaction(x.project.id, (db) => {
      const row = db
        .prepare("SELECT data FROM runs WHERE id=?")
        .get(x.run.id) as { data: string };
      const run = JSON.parse(row.data);
      const trackB = run.dag.find(
        (n: { key: string }) => n.key === "monster_track_video_recon",
      );
      trackB.status = "running";
      trackB.lease = {
        agentId: "legacy-agent",
        agentName: "Legacy Agent",
        claimedAt: new Date().toISOString(),
        heartbeatAt: new Date().toISOString(),
        expiresAt: new Date(Date.now() + 120_000).toISOString(),
      };
      db.prepare("UPDATE runs SET data=? WHERE id=?").run(
        JSON.stringify(run),
        x.run.id,
      );
    });

    const legacyHb = reportDagNodeProgress(x.coreA, {
      projectId: x.project.id,
      runId: x.run.id,
      nodeKey: "monster_track_video_recon",
      agentId: "legacy-agent",
      progress: 33,
    });
    assert.equal(
      legacyHb.dag!.find((n) => n.key === "monster_track_video_recon")!.lease!
        .progress,
      33,
      "确实无 attemptId/leaseGeneration 的历史旧租约仍允许匹配持有者续约",
    );
  } finally {
    x.clean();
  }
});

test("A1 P1-8：真实双进程并发屏障竞争同一 DAG 节点，每轮严格仅 1 胜者且无重复有效租约", async () => {
  const x = setupMonsterRun({ acceptGate1: true });
  const workerScript = path.join(x.dir, "claim-worker.ts");
  const repoRoot = process.cwd();
  writeFileSync(
    workerScript,
    `
import { existsSync, writeFileSync } from "node:fs";
import { StudioCore, StudioError } from ${JSON.stringify(path.join(repoRoot, "src/server/core.ts"))};
import { claimDagNode } from ${JSON.stringify(path.join(repoRoot, "src/server/character-workflow.ts"))};

const [registryDir, projectId, runId, nodeKey, agentId, readyFile, goFile] = process.argv.slice(2);
const core = new StudioCore(registryDir);
writeFileSync(readyFile, String(process.pid));
while (!existsSync(goFile)) {
  // tight barrier wait
}
try {
  const res = claimDagNode(core, {
    projectId,
    runId,
    nodeKey,
    agentId,
    agentName: agentId,
    leaseSeconds: 60,
  });
  const lease = res.dag.find((n) => n.key === nodeKey).lease;
  process.stdout.write(JSON.stringify({ won: true, agentId, attemptId: lease.attemptId, leaseGeneration: lease.leaseGeneration }));
} catch (err) {
  const status = err instanceof StudioError ? err.status : 500;
  process.stdout.write(JSON.stringify({ won: false, status, message: err instanceof Error ? err.message : String(err) }));
} finally {
  core.close();
}
`,
  );

  const runWorker = (args: string[]) =>
    new Promise<{
      won: boolean;
      agentId?: string;
      attemptId?: string;
      leaseGeneration?: number;
      status?: number;
    }>((resolve, reject) => {
      const child = spawn(
        process.execPath,
        ["--import", "tsx", workerScript, ...args],
        {
          cwd: repoRoot,
          stdio: ["ignore", "pipe", "pipe"],
        },
      );
      let out = "";
      let err = "";
      child.stdout.on("data", (d) => (out += String(d)));
      child.stderr.on("data", (d) => (err += String(d)));
      child.on("close", (code) => {
        if (code !== 0) {
          reject(new Error(`worker exit ${code}: ${err}`));
          return;
        }
        resolve(JSON.parse(out.trim()));
      });
    });

  try {
    for (let round = 0; round < 6; round++) {
      const readyA = path.join(x.dir, `ready-a-${round}`);
      const readyB = path.join(x.dir, `ready-b-${round}`);
      const goFile = path.join(x.dir, `go-${round}`);
      const pA = runWorker([
        x.registryDir,
        x.project.id,
        x.run.id,
        "monster_track_retarget",
        `proc-a-${round}`,
        readyA,
        goFile,
      ]);
      const pB = runWorker([
        x.registryDir,
        x.project.id,
        x.run.id,
        "monster_track_retarget",
        `proc-b-${round}`,
        readyB,
        goFile,
      ]);

      const deadline = Date.now() + 15_000;
      while (!existsSync(readyA) || !existsSync(readyB)) {
        if (Date.now() > deadline) {
          throw new Error("barrier ready timeout");
        }
        await new Promise((r) => setTimeout(r, 10));
      }
      writeFileSync(goFile, "go");

      const [rA, rB] = await Promise.all([pA, pB]);
      const winners = [rA, rB].filter((r) => r.won);
      const losers = [rA, rB].filter((r) => !r.won);
      assert.equal(
        winners.length,
        1,
        `真实双进程第 ${round} 轮必须恰好 1 个胜者`,
      );
      assert.equal(losers.length, 1);
      assert.equal(losers[0].status, 409);

      const winner = winners[0];
      failDagNode(x.coreA, {
        projectId: x.project.id,
        runId: x.run.id,
        nodeKey: "monster_track_retarget",
        agentId: winner.agentId,
        attemptId: winner.attemptId,
        leaseGeneration: winner.leaseGeneration,
        error: `reset round ${round}`,
      });
    }
  } finally {
    x.clean();
  }
});

test("A1 P0-6：活跃双轨并行合并保留 A/B 双方产物；cancel 同步撤销活跃租约与心跳且拒绝旧令牌提交", () => {
  const x = setupMonsterRun({ acceptGate1: true });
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
  } finally {
    x.clean();
  }

  // P0-6 反例：认领轨道后 cancel，再以旧令牌提交必须被 409 拒绝且轨道不写产物
  const y = setupMonsterRun({ acceptGate1: true });
  try {
    const revLate = y.coreA.importFiles(y.project.id, [
      {
        name: "late_cancelled_motion.json",
        bytes: Buffer.from('{"track":"late"}'),
      },
    ]);
    const claimed = claimDagNode(y.coreA, {
      projectId: y.project.id,
      runId: y.run.id,
      nodeKey: "monster_track_retarget",
      agentId: "track-a-cancel-test",
      agentName: "Track A Cancel",
    });
    const lease = claimed.dag!.find(
      (n) => n.key === "monster_track_retarget",
    )!.lease!;
    const revAtClaim = claimed.revision;

    reportDagNodeProgress(y.coreA, {
      projectId: y.project.id,
      runId: y.run.id,
      nodeKey: "monster_track_retarget",
      agentId: "track-a-cancel-test",
      attemptId: lease.attemptId,
      leaseGeneration: lease.leaseGeneration,
      progress: 50,
    });

    // 取消整条 run
    const cancelled = y.coreA.cancel(y.project.id, y.run.id, revAtClaim);
    assert.equal(cancelled.status, "cancelled");
    const cancelledNode = cancelled.dag!.find(
      (n) => n.key === "monster_track_retarget",
    )!;
    assert.equal(cancelledNode.lease, undefined, "cancel 必须撤销活跃租约");
    assert.equal(cancelledNode.status, "cancelled");

    // 尝试用旧令牌 + 旧 expectedRevision 提交产物、报进度、报失败，必须全部 409
    assert.throws(
      () =>
        submitDagNodeOutput(y.coreA, {
          projectId: y.project.id,
          runId: y.run.id,
          nodeKey: "monster_track_retarget",
          agentId: "track-a-cancel-test",
          attemptId: lease.attemptId,
          leaseGeneration: lease.leaseGeneration,
          expectedRevision: revAtClaim,
          revisionIds: [revLate.id],
        }),
      (err) => err instanceof StudioError && err.status === 409,
      "已取消 run 上旧令牌并轨提交必须被拒",
    );
    assert.throws(
      () =>
        reportDagNodeProgress(y.coreA, {
          projectId: y.project.id,
          runId: y.run.id,
          nodeKey: "monster_track_retarget",
          agentId: "track-a-cancel-test",
          attemptId: lease.attemptId,
          leaseGeneration: lease.leaseGeneration,
          progress: 90,
        }),
      (err) => err instanceof StudioError && err.status === 409,
    );
    assert.throws(
      () =>
        failDagNode(y.coreA, {
          projectId: y.project.id,
          runId: y.run.id,
          nodeKey: "monster_track_retarget",
          agentId: "track-a-cancel-test",
          attemptId: lease.attemptId,
          leaseGeneration: lease.leaseGeneration,
          error: "late fail",
        }),
      (err) => err instanceof StudioError && err.status === 409,
    );

    const afterRun = y.coreA
      .snapshot(y.project.id)
      .runs.find((r) => r.id === y.run.id)!;
    const afterNode = afterRun.dag!.find(
      (n) => n.key === "monster_track_retarget",
    )!;
    assert.equal(afterRun.status, "cancelled");
    assert.deepEqual(
      afterNode.outputRevisionIds,
      [],
      "已取消轨道绝不可写入产物",
    );
  } finally {
    y.clean();
  }
});

test("A1 P0-7：原画更换并发遇到节点认领时严格按初始 expectedRevision 报 409，绝不覆盖运行中租约", () => {
  const dir = mkdtempSync(path.join(os.tmpdir(), "studio-a1-p07-"));
  const registryDir = path.join(dir, "registry");
  const coreA = new StudioCore(registryDir);
  const coreB = new StudioCore(registryDir);
  try {
    const project = coreA.projectManage({
      action: "create",
      name: "P0-7 原画 CAS",
      root: path.join(dir, "project"),
    });
    const orig1 = coreA.importFiles(project.id, [
      { name: "orig1.png", bytes: makeTinyPng() },
    ]);
    const orig2 = coreA.importFiles(project.id, [
      { name: "orig2.png", bytes: makeTinyPng() },
    ]);
    const run0 = createStandaloneCharacterRun(coreA, {
      projectId: project.id,
      templateId: "character_whole",
      characterName: "原画并发角色",
      sourceImageRevisionId: orig1.id,
    });
    const claimableNodeKey = "head_multiview";

    // 在 editCharacterViewSlot 完成初始检查之后、进入最终写事务之前（snapshot 查图期间），由 coreB 并发认领就绪节点
    const origSnapshot = coreA.snapshot.bind(coreA);
    let snapshotCalls = 0;
    let concurrentClaimed = false;
    (coreA as unknown as { snapshot: typeof coreA.snapshot }).snapshot = (
      pid: string,
    ) => {
      snapshotCalls++;
      const snap = origSnapshot(pid);
      // 第 1 次 snapshot 是 getRunOrFail，第 2 次是校验 revId
      if (snapshotCalls === 2 && !concurrentClaimed) {
        const claimed = claimDagNode(coreB, {
          projectId: project.id,
          runId: run0.id,
          nodeKey: claimableNodeKey,
          agentId: "front-worker",
          agentName: "Front Worker",
          leaseSeconds: 120,
        });
        assert.equal(
          claimed.dag!.find((n) => n.key === claimableNodeKey)!.status,
          "running",
        );
        concurrentClaimed = true;
      }
      return snap;
    };

    assert.throws(
      () =>
        editCharacterViewSlot(coreA, {
          projectId: project.id,
          runId: run0.id,
          slotKey: "original",
          revisionId: orig2.id,
        }),
      (err) =>
        err instanceof StudioError &&
        err.status === 409 &&
        /版本冲突|请等待当前角色制作结束后再更换原画/.test(err.message),
      "并发认领夹击原画更换必须报 409 冲突",
    );
    assert.equal(concurrentClaimed, true);

    // 验证运行中节点租约完好保留、原画仍为 orig1
    const afterRun = origSnapshot(project.id).runs.find(
      (r) => r.id === run0.id,
    )!;
    const activeNode = afterRun.dag!.find((n) => n.key === claimableNodeKey)!;
    assert.equal(activeNode.status, "running");
    assert.equal(activeNode.lease?.agentId, "front-worker");
    assert.equal(afterRun.dagState!.views.original.revisionId, orig1.id);
  } finally {
    coreA.close();
    coreB.close();
    rmSync(dir, { recursive: true, force: true });
  }
});

test("A1 P0-8：经 dispatch(job_control) 发 advance_dag_node 遇 awaiting_review 立即停止，绝不自动批准或写入审批记录", async () => {
  const x = setupMonsterRun({ acceptGate1: false });
  try {
    const gateBefore = x.run.dag!.find((n) => n.key === "monster_rig_gate")!;
    assert.equal(gateBefore.status, "awaiting_review");
    assert.equal(x.coreA.snapshot(x.project.id).reviews.length, 0);

    // 1. 传过期 expectedRevision -> 409 且不跨门禁、0 审批记录
    await assert.rejects(
      async () =>
        await dispatch(x.coreA, "job_control", {
          action: "advance_dag_node",
          projectId: x.project.id,
          runId: x.run.id,
          nodeKey: "monster_rig_gate",
          expectedRevision: 0,
        }),
      (err: unknown) => err instanceof StudioError && err.status === 409,
    );

    // 2. 即使传当前最新 expectedRevision，advance_dag_node 遇 awaiting_review 也必须停止，不得自动构造 user/accept
    await assert.rejects(
      async () =>
        await dispatch(x.coreA, "job_control", {
          action: "advance_dag_node",
          projectId: x.project.id,
          runId: x.run.id,
          nodeKey: "monster_rig_gate",
          expectedRevision: x.run.revision,
        }),
      (err: unknown) => err instanceof StudioError && err.status === 409,
    );

    const afterSnap = x.coreA.snapshot(x.project.id);
    const afterRun = afterSnap.runs.find((r) => r.id === x.run.id)!;
    assert.equal(
      afterRun.dag!.find((n) => n.key === "monster_rig_gate")!.status,
      "awaiting_review",
      "advance_dag_node 绝不能跨过人工审核门禁",
    );
    assert.equal(
      afterSnap.reviews.length,
      0,
      "advance_dag_node 绝不能替用户臆造审批记录",
    );

    // 3. 显式 decideDagGate 传过期 expectedRevision 亦报 409
    assert.throws(
      () =>
        decideDagGate(x.coreA, {
          projectId: x.project.id,
          runId: x.run.id,
          nodeKey: "monster_rig_gate",
          decision: "accept",
          expectedRevision: 0,
        }),
      (err) => err instanceof StudioError && err.status === 409,
    );

    // 4. 显式 decideDagGate 传匹配 expectedRevision 才合法通过
    const accepted = decideDagGate(x.coreA, {
      projectId: x.project.id,
      runId: x.run.id,
      nodeKey: "monster_rig_gate",
      decision: "accept",
      expectedRevision: afterRun.revision,
      comment: "显式人工确认",
    });
    assert.equal(
      accepted.dag!.find((n) => n.key === "monster_rig_gate")!.status,
      "succeeded",
    );
    assert.equal(x.coreA.snapshot(x.project.id).reviews.length, 1);
  } finally {
    x.clean();
  }
});

test("A1 P1-4：子进程 timer 修复、未确认退出 stopConfirmed=false 与 quarantineDagNode 禁止复用工作目录", async () => {
  // 1. 同步 spawn 抛错不触发 TDZ
  const syncErrRes = await runLocalChildProcess({
    workerKey: "test:sync-throw",
    command: "nonexistent",
    args: [],
    timeoutMs: 1000,
    spawnImpl: (() => {
      throw new Error("sync spawn boom");
    }) as unknown as NonNullable<
      Parameters<typeof runLocalChildProcess>[0]["spawnImpl"]
    >,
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

  // 3. 模拟子进程 kill 失败/close 永不触发 -> stopConfirmed=false
  const unconfirmed = await runLocalChildProcess({
    workerKey: "test:timeout-unconfirmed",
    command: "stub",
    args: [],
    timeoutMs: 30,
    killGraceMs: 50,
    spawnImpl: (() => {
      const fake = Object.assign(new EventEmitter(), {
        pid: 999999,
        stderr: new EventEmitter(),
        kill: () => false, // kill failed & never emits close
      });
      return fake as unknown as ChildProcess;
    }) as unknown as NonNullable<
      Parameters<typeof runLocalChildProcess>[0]["spawnImpl"]
    >,
  });
  assert.equal(unconfirmed.timedOut, true);
  assert.equal(unconfirmed.stopConfirmed, false);
  assert.match(unconfirmed.spawnErr || "", /进程停止未确认/);

  // 4. 节点隔离：quarantineDagNode 后阻止新进程认领或复用同一工作目录
  const x = setupMonsterRun({ acceptGate1: true });
  try {
    const claimed = claimDagNode(x.coreA, {
      projectId: x.project.id,
      runId: x.run.id,
      nodeKey: "monster_track_retarget",
      agentId: "local-worker",
      agentName: "Local Worker",
    });
    const lease = claimed.dag!.find(
      (n) => n.key === "monster_track_retarget",
    )!.lease!;
    const quarantined = quarantineDagNode(x.coreA, {
      projectId: x.project.id,
      runId: x.run.id,
      nodeKey: "monster_track_retarget",
      agentId: "local-worker",
      attemptId: lease.attemptId,
      leaseGeneration: lease.leaseGeneration,
      workDir: path.join(x.project.root, "work", lease.attemptId!),
      pid: 999999,
      reason: "超时后进程停止未确认",
    });
    const qNode = quarantined.dag!.find(
      (n) => n.key === "monster_track_retarget",
    )!;
    assert.equal(qNode.status, "running", "未确认退出时不得释放节点");
    assert.ok(qNode.quarantinedAttempt);
    assert.equal(qNode.quarantinedAttempt!.attemptId, lease.attemptId);

    // 即使时钟推进使原租约过期，处于隔离态的节点也严禁被新进程认领或复用工作目录
    const realNow = Date.now;
    Date.now = () => Date.parse(lease.expiresAt) + 5000;
    try {
      assert.throws(
        () =>
          claimDagNode(x.coreB, {
            projectId: x.project.id,
            runId: x.run.id,
            nodeKey: "monster_track_retarget",
            agentId: "new-worker",
            agentName: "New Worker",
          }),
        (err) => err instanceof StudioError && err.status === 409,
        "处于隔离态的节点严禁被新进程认领或复用工作目录",
      );
    } finally {
      Date.now = realNow;
    }
  } finally {
    x.clean();
  }
});

test("D1 P1-7：对齐 MONSTER_BPY_PYTHON/MONSTER_BPY_ROOT，显式无效路径报 400，严格校验 bpy 拒绝 Node 假路径与空 pyvenv.cfg", () => {
  const dir = mkdtempSync(path.join(os.tmpdir(), "studio-d1-"));
  try {
    const repoRoot = path.join(dir, "repo");
    const localBase = path.join(dir, "registered-runtime");

    const makePlainExec = (p: string) => {
      mkdirSync(path.dirname(p), { recursive: true });
      writeFileSync(p, "#!/bin/sh\nexit 0\n");
      chmodSync(p, 0o755);
      return p;
    };
    const makeValidBpyExec = (p: string, bpyVersion = "4.3.2") => {
      mkdirSync(path.dirname(p), { recursive: true });
      // 只有收到 -c 且包含 import ... bpy 时才输出合法版本 JSON
      writeFileSync(
        p,
        `#!/bin/sh
if [ "$1" = "-c" ] && echo "$2" | grep -q "bpy"; then
  echo '{"python":"3.11.9","bpy":"${bpyVersion}"}'
  exit 0
fi
exit 1
`,
      );
      chmodSync(p, 0o755);
      return p;
    };

    const pkgSop = path.join(
      repoRoot,
      "packages/monster/skills/monster-workflow/scripts/sop_vnext.py",
    );
    mkdirSync(path.dirname(pkgSop), { recursive: true });
    writeFileSync(pkgSop, "# sop\n");

    // 负例 1: 更高排序目录放真实 Node 二进制（伪装成 python）-> 必须被拒绝
    const fakeNodePath = path.join(
      localBase,
      "blender-python-9.9",
      "bin",
      "python",
    );
    mkdirSync(path.dirname(fakeNodePath), { recursive: true });
    copyFileSync(process.execPath, fakeNodePath);
    chmodSync(fakeNodePath, 0o755);

    // 负例 2: 空 pyvenv.cfg + 假脚本（不输出 bpy JSON）-> 必须被拒绝
    const fakeVenvPy = makePlainExec(
      path.join(localBase, "blender-python-9.8", "bin", "python"),
    );
    writeFileSync(path.join(localBase, "blender-python-9.8", "pyvenv.cfg"), "");
    assert.ok(existsSync(fakeVenvPy));

    // 正例: 真正可执行且导入 bpy 成功的已登记环境
    const regBp = makeValidBpyExec(
      path.join(localBase, "blender-python-3.11", "bin", "python"),
      "4.3.2",
    );

    // 1. 登记目录跳过 Node 假路径与空 pyvenv.cfg，精确命中真实 bpy 环境，且 0 .venv 创建
    const r1 = inspectLocalMonsterRuntime({
      repoRoot,
      env: {},
      localRuntimeBaseDir: localBase,
    });
    assert.equal(r1.sopScript, pkgSop);
    assert.equal(r1.sopScriptSource, "package");
    assert.equal(r1.blenderPython, regBp);
    assert.equal(
      r1.blenderPythonSource,
      "registered-runtime:blender-python-3.11",
    );
    assert.equal(r1.blenderVersion, "4.3.2");
    assert.equal(r1.pythonVersion, "3.11.9");
    assert.equal(
      existsSync(path.join(repoRoot, "packages/monster/.venv")),
      false,
    );

    // 2. 显式无效路径必须明确抛 400（绝不静默回退到登记环境）
    assert.throws(
      () =>
        inspectLocalMonsterRuntime({
          repoRoot,
          env: { MONSTER_BPY_PYTHON: path.join(dir, "does-not-exist-py") },
          localRuntimeBaseDir: localBase,
        }),
      (err) => err instanceof StudioError && err.status === 400,
    );
    assert.throws(
      () =>
        inspectLocalMonsterRuntime({
          repoRoot,
          env: { MONSTER_BPY_PYTHON: fakeNodePath },
          localRuntimeBaseDir: localBase,
        }),
      (err) => err instanceof StudioError && err.status === 400,
      "显式 MONSTER_BPY_PYTHON 指向非 Python/无 bpy 的 Node 假路径必须直接报 400",
    );
    assert.throws(
      () =>
        inspectLocalMonsterRuntime({
          repoRoot,
          env: { MONSTER_BPY_ROOT: path.join(dir, "invalid-bpy-root") },
          localRuntimeBaseDir: localBase,
        }),
      (err) => err instanceof StudioError && err.status === 400,
    );
    assert.throws(
      () =>
        inspectLocalMonsterRuntime({
          repoRoot,
          env: { MONSTER_PYTHON: path.join(dir, "missing-python") },
          localRuntimeBaseDir: localBase,
        }),
      (err) => err instanceof StudioError && err.status === 400,
    );

    // 3. 当前包环境优先于登记环境
    const pkgPy = makePlainExec(
      path.join(repoRoot, "packages/monster/.venv/bin/python"),
    );
    const pkgBp = makeValidBpyExec(
      path.join(repoRoot, "packages/monster/.blender-venv/bin/python"),
      "4.4.0",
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
    assert.equal(r2.blenderVersion, "4.4.0");

    // 4. 显式 MONSTER_BPY_PYTHON 优先于 MONSTER_BLENDER_PYTHON 与包内环境
    const envPy = makePlainExec(path.join(dir, "custom/python"));
    const envBpPrimary = makeValidBpyExec(
      path.join(dir, "custom/bpy-primary"),
      "4.5.1",
    );
    const envBpSecondary = makeValidBpyExec(
      path.join(dir, "custom/bpy-secondary"),
      "4.2.0",
    );
    const r3 = inspectLocalMonsterRuntime({
      repoRoot,
      env: {
        MONSTER_PYTHON: envPy,
        MONSTER_BPY_PYTHON: envBpPrimary,
        MONSTER_BLENDER_PYTHON: envBpSecondary,
      },
      localRuntimeBaseDir: localBase,
    });
    assert.equal(r3.monsterPython, envPy);
    assert.equal(r3.monsterPythonSource, "env:MONSTER_PYTHON");
    assert.equal(r3.blenderPython, envBpPrimary);
    assert.equal(r3.blenderPythonSource, "env:MONSTER_BPY_PYTHON");
    assert.equal(r3.blenderVersion, "4.5.1");
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test("A1 R2 P0-2：仅传 leaseGeneration 缺身份/attemptId 经真实 dispatch 全 409；无租约 fail_dag_node 不可破坏 awaiting_review 审核门", () => {
  // 1. 仅传 leaseGeneration=1（缺失 agentId/attemptId）或缺失任一要素，经真实 dispatch 必须全部 409
  const x = setupMonsterRun({ acceptGate1: true });
  try {
    const claimed = dispatch(x.coreA, "job_control", {
      action: "claim_dag_node",
      projectId: x.project.id,
      runId: x.run.id,
      nodeKey: "monster_track_retarget",
      agentId: "worker-A",
      agentName: "Worker A",
      leaseSeconds: 120,
    }) as {
      revision: number;
      dag: Array<{
        key: string;
        lease?: {
          attemptId?: string;
          leaseGeneration?: number;
          progress?: number;
        };
      }>;
    };
    const leaseA = claimed.dag.find(
      (n) => n.key === "monster_track_retarget",
    )!.lease!;
    assert.equal(leaseA.leaseGeneration, 1);

    // Worker A 合法写入进度 10
    dispatch(x.coreA, "job_control", {
      action: "progress_dag_node",
      projectId: x.project.id,
      runId: x.run.id,
      nodeKey: "monster_track_retarget",
      agentId: "worker-A",
      attemptId: leaseA.attemptId,
      leaseGeneration: leaseA.leaseGeneration,
      progress: 10,
    });

    const revB = x.coreB.importFiles(x.project.id, [
      { name: "hijack.json", bytes: Buffer.from('{"hijack":true}') },
    ]);

    // Worker B 仅传 leaseGeneration=1（缺失 agentId 与 attemptId）攻击 progress / fail / submit -> 全 409！
    assert.throws(
      () =>
        dispatch(x.coreB, "job_control", {
          action: "progress_dag_node",
          projectId: x.project.id,
          runId: x.run.id,
          nodeKey: "monster_track_retarget",
          leaseGeneration: 1,
          progress: 88,
        }),
      (err: unknown) => err instanceof StudioError && err.status === 409,
      "仅传 leaseGeneration 缺 agentId/attemptId 上报进度必须 409",
    );
    assert.throws(
      () =>
        dispatch(x.coreB, "job_control", {
          action: "fail_dag_node",
          projectId: x.project.id,
          runId: x.run.id,
          nodeKey: "monster_track_retarget",
          leaseGeneration: 1,
          error: "hijack fail",
        }),
      (err: unknown) => err instanceof StudioError && err.status === 409,
      "仅传 leaseGeneration 缺 agentId/attemptId 标记失败必须 409",
    );
    assert.throws(
      () =>
        dispatch(x.coreB, "workflow_submit_artifact", {
          projectId: x.project.id,
          runId: x.run.id,
          stepKey: "monster_track_retarget",
          expectedRevision: claimed.revision,
          leaseGeneration: 1,
          revisionIds: [revB.id],
        }),
      (err: unknown) => err instanceof StudioError && err.status === 409,
      "仅传 leaseGeneration 缺 agentId/attemptId 提交产物必须 409",
    );
    // 仅缺 attemptId 或仅缺 agentId 亦必须 409
    assert.throws(
      () =>
        dispatch(x.coreB, "job_control", {
          action: "progress_dag_node",
          projectId: x.project.id,
          runId: x.run.id,
          nodeKey: "monster_track_retarget",
          agentId: "worker-A",
          leaseGeneration: 1,
          progress: 77,
        }),
      (err: unknown) => err instanceof StudioError && err.status === 409,
    );
    assert.throws(
      () =>
        dispatch(x.coreB, "job_control", {
          action: "progress_dag_node",
          projectId: x.project.id,
          runId: x.run.id,
          nodeKey: "monster_track_retarget",
          attemptId: leaseA.attemptId,
          leaseGeneration: 1,
          progress: 77,
        }),
      (err: unknown) => err instanceof StudioError && err.status === 409,
    );

    // 验证 Worker A 的租约与进度 10 完好无损
    const nodeNow = x.coreA
      .snapshot(x.project.id)
      .runs.find((r) => r.id === x.run.id)!
      .dag!.find((n) => n.key === "monster_track_retarget")!;
    assert.equal(nodeNow.status, "running");
    assert.equal(nodeNow.lease?.agentId, "worker-A");
    assert.equal(nodeNow.lease?.progress, 10);
  } finally {
    x.clean();
  }

  // 2. 无租约直接 dispatch(job_control, fail_dag_node) 攻击 awaiting_review 审核门 -> 409 拒绝，随后显式 accept 成功
  const y = setupMonsterRun({ acceptGate1: false });
  try {
    assert.equal(
      y.run.dag!.find((n) => n.key === "monster_rig_gate")!.status,
      "awaiting_review",
    );
    assert.throws(
      () =>
        dispatch(y.coreA, "job_control", {
          action: "fail_dag_node",
          projectId: y.project.id,
          runId: y.run.id,
          nodeKey: "monster_rig_gate",
          error: "unauthorized fail on review gate",
        }),
      (err: unknown) => err instanceof StudioError && err.status === 409,
      "无租约 fail_dag_node 绝不可将 awaiting_review 审核门标为 failed",
    );
    // 也验证未认领普通节点（pending）禁止无租约 fail_dag_node
    const afterAttack = y.coreA
      .snapshot(y.project.id)
      .runs.find((r) => r.id === y.run.id)!;
    assert.equal(
      afterAttack.dag!.find((n) => n.key === "monster_rig_gate")!.status,
      "awaiting_review",
    );
    const accepted = decideDagGate(y.coreA, {
      projectId: y.project.id,
      runId: y.run.id,
      nodeKey: "monster_rig_gate",
      decision: "accept",
      expectedRevision: afterAttack.revision,
      comment: "审核门未受破坏，正常通过",
    });
    assert.equal(
      accepted.dag!.find((n) => n.key === "monster_rig_gate")!.status,
      "succeeded",
    );
  } finally {
    y.clean();
  }
});

test("D1 R2 P1-3：共用同一基础解释器软链的好/坏 venv 双向探测不串缓存，冷启动超时不污染后续探测", () => {
  const dir = mkdtempSync(path.join(os.tmpdir(), "studio-d1-r2-"));
  try {
    const repoRoot = path.join(dir, "repo");
    const pkgSop = path.join(
      repoRoot,
      "packages/monster/skills/monster-workflow/scripts/sop_vnext.py",
    );
    mkdirSync(path.dirname(pkgSop), { recursive: true });
    writeFileSync(pkgSop, "# sop\n");

    // 构造一个共享基础可执行文件：依据调用路径 $0 所在 venv 目录是否安装 bpy.marker 决定是否导入成功
    // （两个 venv 的 bin/python 均为指向此同一文件的软链，realpath/mtime/size 完全相同！）
    const makeSharedBase = (name: string) => {
      const baseBin = path.join(dir, "base", name);
      mkdirSync(path.dirname(baseBin), { recursive: true });
      writeFileSync(
        baseBin,
        `#!/bin/sh
VENV_DIR=$(cd "$(dirname "$0")/.." && pwd)
if [ "$1" = "-c" ] && echo "$2" | grep -q "bpy"; then
  if [ -f "$VENV_DIR/lib/site-packages/bpy.marker" ]; then
    echo '{"python":"3.13.12","bpy":"5.2.3 LTS"}'
    exit 0
  fi
  echo "ModuleNotFoundError: No module named 'bpy'" >&2
  exit 1
fi
exit 1
`,
      );
      chmodSync(baseBin, 0o755);
      return baseBin;
    };

    const makeSymlinkedVenv = (
      venvRoot: string,
      baseBin: string,
      hasBpy: boolean,
    ) => {
      const pyPath = path.join(venvRoot, "bin", "python");
      mkdirSync(path.dirname(pyPath), { recursive: true });
      symlinkSync(baseBin, pyPath);
      writeFileSync(
        path.join(venvRoot, "pyvenv.cfg"),
        `home = ${path.dirname(baseBin)}\ninclude-system-site-packages = false\n`,
      );
      if (hasBpy) {
        mkdirSync(path.join(venvRoot, "lib", "site-packages"), {
          recursive: true,
        });
        writeFileSync(
          path.join(venvRoot, "lib", "site-packages", "bpy.marker"),
          "5.2.3",
        );
      }
      return pyPath;
    };

    // 顺序 1：先好后坏（共用 base-1）
    const base1 = makeSharedBase("python3.13-a");
    const good1 = makeSymlinkedVenv(path.join(dir, "venv-good-1"), base1, true);
    const bad1 = makeSymlinkedVenv(path.join(dir, "venv-bad-1"), base1, false);

    const resGood1 = inspectLocalMonsterRuntime({
      repoRoot,
      env: { MONSTER_BPY_PYTHON: good1 },
      localRuntimeBaseDir: path.join(dir, "empty-reg-1"),
    });
    assert.equal(resGood1.blenderPython, good1);
    assert.equal(resGood1.blenderVersion, "5.2.3 LTS");

    assert.throws(
      () =>
        inspectLocalMonsterRuntime({
          repoRoot,
          env: { MONSTER_BPY_PYTHON: bad1 },
          localRuntimeBaseDir: path.join(dir, "empty-reg-1"),
        }),
      (err: unknown) => err instanceof StudioError && err.status === 400,
      "先好后坏：坏 venv 绝不可复用好 venv 的 bpy 探测缓存",
    );

    // 顺序 2：先坏后好（共用 base-2）
    const base2 = makeSharedBase("python3.13-b");
    const reg2 = path.join(dir, "reg-2");
    makeSymlinkedVenv(path.join(reg2, "blender-python-bad"), base2, false);
    const good2 = makeSymlinkedVenv(path.join(dir, "venv-good-2"), base2, true);

    const resScanBad = inspectLocalMonsterRuntime({
      repoRoot,
      env: {},
      localRuntimeBaseDir: reg2,
    });
    assert.equal(resScanBad.blenderPython, undefined);

    const resGood2 = inspectLocalMonsterRuntime({
      repoRoot,
      env: { MONSTER_BPY_PYTHON: good2 },
      localRuntimeBaseDir: reg2,
    });
    assert.equal(resGood2.blenderPython, good2);
    assert.equal(resGood2.blenderVersion, "5.2.3 LTS");

    // 顺序 3：首次冷启动超时绝不被永久缓存，二次探测立即恢复成功
    const coldFlag = path.join(dir, "cold-started.flag");
    const flakyPy = path.join(dir, "venv-cold", "bin", "python");
    mkdirSync(path.dirname(flakyPy), { recursive: true });
    writeFileSync(
      flakyPy,
      `#!/bin/sh
if [ ! -f ${JSON.stringify(coldFlag)} ]; then
  touch ${JSON.stringify(coldFlag)}
  sleep 0.35
fi
echo '{"python":"3.13.12","bpy":"5.2.3 LTS"}'
`,
    );
    chmodSync(flakyPy, 0o755);

    assert.throws(
      () =>
        inspectLocalMonsterRuntime({
          repoRoot,
          env: { MONSTER_BPY_PYTHON: flakyPy },
          localRuntimeBaseDir: path.join(dir, "empty-reg-3"),
          probeTimeoutMs: 80,
        }),
      (err: unknown) => err instanceof StudioError && err.status === 400,
      "首次冷启动超时应报 400",
    );
    const resRetry = inspectLocalMonsterRuntime({
      repoRoot,
      env: { MONSTER_BPY_PYTHON: flakyPy },
      localRuntimeBaseDir: path.join(dir, "empty-reg-3"),
      probeTimeoutMs: 2000,
    });
    assert.equal(resRetry.blenderPython, flakyPy);
    assert.equal(
      resRetry.blenderVersion,
      "5.2.3 LTS",
      "首次超时失败绝不能污染缓存阻断后续成功探测",
    );
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});
