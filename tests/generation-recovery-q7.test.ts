import assert from "node:assert/strict";
import { test } from "node:test";
import {
  mkdirSync,
  mkdtempSync,
  rmSync,
  statSync,
  utimesSync,
  writeFileSync,
} from "node:fs";
import os from "node:os";
import path from "node:path";
import { StudioCore } from "../src/server/core.js";
import {
  reconcileGenerations,
  writeGenerationResultAtomically,
} from "../src/server/generation.js";

const TINY_PNG = Buffer.from(
  "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aM2cAAAAASUVORK5CYII=",
  "base64",
);

function createTask(core: StudioCore, projectId: string, key: string) {
  const canvas = core.snapshot(projectId).canvases[0];
  return core.generationCreate({
    projectId,
    canvasId: canvas.id,
    expectedRevision: canvas.graphRevision,
    kind: "image",
    name: `任务-${key}`,
    prompt: "生成一张测试贴图",
    inputNodeIds: [],
    position: { x: 100, y: 100 },
    idempotencyKey: `q7-key-${key}`,
  });
}

test("Q7 空闲项目 360 轮后台对账（模拟 1 小时）：全快照 0 次、state.json 写入 0 次，且走状态表达式索引", async () => {
  const dir = mkdtempSync(path.join(os.tmpdir(), "studio-q7-idle-"));
  let exportWrites = 0;
  const core = new StudioCore(path.join(dir, "registry"), {
    onStateExportWrite: () => {
      exportWrites++;
    },
  });
  try {
    const project = core.projectManage({
      action: "create",
      name: "空闲项目",
      root: path.join(dir, "idle-project"),
    });
    await core.flushProjectExports(project.id);
    const stateFile = path.join(project.root, ".game-studio", "state.json");
    const past = new Date(Date.now() - 60_000);
    utimesSync(stateFile, past, past);
    const statBefore = statSync(stateFile);
    exportWrites = 0;

    const planText = core.inProjectRead(project.id, (db) => {
      const plan = db
        .prepare(
          "EXPLAIN QUERY PLAN SELECT data FROM tasks WHERE json_extract(data, '$.status') = 'running'",
        )
        .all() as Array<{ detail?: string }>;
      return plan.map((r) => r.detail || "").join(" | ");
    });
    assert.match(planText, /idx_tasks_status/);

    let snapshotCalls = 0;
    const origSnapshot = core.snapshot.bind(core);
    core.snapshot = ((id: string) => {
      snapshotCalls++;
      return origSnapshot(id);
    }) as typeof core.snapshot;

    reconcileGenerations(core, { fullSweep: true });
    for (let tick = 1; tick <= 360; tick++) {
      reconcileGenerations(core, { fullSweep: tick % 6 === 0 });
    }

    assert.equal(snapshotCalls, 0);
    assert.equal(exportWrites, 0);
    assert.equal(statSync(stateFile).mtimeMs, statBefore.mtimeMs);
  } finally {
    core.close();
    rmSync(dir, { recursive: true, force: true });
  }
});

test("Q7 坏库与正常库并存隔离：单项目 SQLite 损坏不阻断其余健康项目恢复", () => {
  const dir = mkdtempSync(path.join(os.tmpdir(), "studio-q7-isolate-"));
  const core = new StudioCore(path.join(dir, "registry"));
  try {
    const broken = core.projectManage({
      action: "create",
      name: "损坏项目",
      root: path.join(dir, "broken"),
    });
    const healthy = core.projectManage({
      action: "create",
      name: "健康项目",
      root: path.join(dir, "healthy"),
    });

    const t = createTask(core, healthy.id, "healthy-recover");
    core.generationUpdate(
      healthy.id,
      t.id,
      0,
      { status: "running", workerPid: 2147483647 },
      ["draft"],
    );
    const outDir = path.join(healthy.root, ".game-studio", "generated", t.id);
    mkdirSync(outDir, { recursive: true });
    const outPng = path.join(outDir, "ok.png");
    writeFileSync(outPng, TINY_PNG);
    writeGenerationResultAtomically(path.join(outDir, "result.json"), {
      fileRefs: [outPng],
      summary: "健康项目恢复成功",
    });

    writeFileSync(
      path.join(broken.root, ".game-studio", "studio.db"),
      Buffer.from("NOT_A_VALID_SQLITE_DATABASE_HEADER"),
    );

    const errors: Array<{ projectId: string; error: unknown }> = [];
    reconcileGenerations(core, {
      fullSweep: true,
      onProjectError: (projectId, error) => {
        errors.push({ projectId, error });
      },
    });

    assert.equal(errors.length, 1);
    assert.equal(errors[0].projectId, broken.id);
    assert.equal(core.generationGet(healthy.id, t.id).task.status, "succeeded");
  } finally {
    core.close();
    rmSync(dir, { recursive: true, force: true });
  }
});

test("Q7 P0-9：写 running 后登记 workerPid 前插入对账不误杀；活进程半截 result.json 不标失败、完稿后正常结算", () => {
  const dir = mkdtempSync(path.join(os.tmpdir(), "studio-q7-p09-"));
  const registryDir = path.join(dir, "registry");
  const starterCore = new StudioCore(registryDir);
  const reconcilerCore = new StudioCore(registryDir);
  try {
    const project = starterCore.projectManage({
      action: "create",
      name: "启动宽限与半截结果保护",
      root: path.join(dir, "p09-proj"),
    });

    // 1. 模拟启动器刚写 running + startupGraceUntil，尚未写 workerPid 时，另一进程介入对账
    const tStarting = createTask(starterCore, project.id, "starting-grace");
    const claimed = starterCore.generationUpdate(
      project.id,
      tStarting.id,
      0,
      {
        status: "running",
        startedByPid: process.pid,
        startupGraceUntil: new Date(Date.now() + 30_000).toISOString(),
      },
      ["draft"],
    );
    reconcileGenerations(reconcilerCore, { fullSweep: true });
    assert.equal(
      starterCore.generationGet(project.id, tStarting.id).task.status,
      "running",
      "启动宽限期内的任务绝不能被另一进程误判为 interrupted",
    );
    // 原启动器随后登记 workerPid 的 CAS 必须正常成功
    const withPid = starterCore.generationUpdate(
      project.id,
      tStarting.id,
      claimed.revision,
      { workerPid: process.pid },
      ["running"],
    );
    assert.equal(withPid.workerPid, process.pid);

    // 2. 活进程正在写半截 result.json ("{") 时对账 -> 不得标 failed；完稿后下一次对账正常结算 succeeded
    const outDir = path.join(
      project.root,
      ".game-studio",
      "generated",
      tStarting.id,
    );
    mkdirSync(outDir, { recursive: true });
    const outPng = path.join(outDir, "final.png");
    writeFileSync(outPng, TINY_PNG);
    const resultPath = path.join(outDir, "result.json");
    writeFileSync(resultPath, "{");

    reconcileGenerations(reconcilerCore, { fullSweep: false });
    assert.equal(
      starterCore.generationGet(project.id, tStarting.id).task.status,
      "running",
      "活进程写半截 result.json 时绝不能立刻标为 failed",
    );

    // 原子发布完整 result.json 后，下一次对账正常结算为 succeeded
    writeGenerationResultAtomically(resultPath, {
      fileRefs: [outPng],
      summary: "原子发布完稿",
    });
    reconcileGenerations(reconcilerCore, { fullSweep: false });
    assert.equal(
      starterCore.generationGet(project.id, tStarting.id).task.status,
      "succeeded",
    );
  } finally {
    starterCore.close();
    reconcilerCore.close();
    rmSync(dir, { recursive: true, force: true });
  }
});

test("Q7 P1-2：空查询返回后、写回 stamp 前另一连接启任务，下一轮轻轮询立即发现（不盲等 5 轮）", () => {
  const dir = mkdtempSync(path.join(os.tmpdir(), "studio-q7-p12-"));
  const registryDir = path.join(dir, "registry");
  const httpCore = new StudioCore(registryDir);
  const peerCore = new StudioCore(registryDir);
  try {
    const project = httpCore.projectManage({
      action: "create",
      name: "P1-2 Stamp 窗口",
      root: path.join(dir, "p12-proj"),
    });

    let peerTaskId = "";
    // 第 1 轮初始化扫描：在 listRunningTasks 返回空集后、写回 stamp 前，让 peerCore 启动并完成一个任务
    reconcileGenerations(httpCore, {
      fullSweep: true,
      onAfterListTasks: (_projectId, tasks) => {
        assert.equal(tasks.length, 0);
        const t = createTask(peerCore, project.id, "mid-window");
        peerTaskId = t.id;
        peerCore.generationUpdate(
          project.id,
          t.id,
          0,
          { status: "running", workerPid: 2147483647 },
          ["draft"],
        );
        const outDir = path.join(
          project.root,
          ".game-studio",
          "generated",
          t.id,
        );
        mkdirSync(outDir, { recursive: true });
        const outPng = path.join(outDir, "mid.png");
        writeFileSync(outPng, TINY_PNG);
        writeGenerationResultAtomically(path.join(outDir, "result.json"), {
          fileRefs: [outPng],
          summary: "窗口期跨进程产物",
        });
      },
    });
    assert.ok(peerTaskId);
    assert.equal(
      httpCore.generationGet(project.id, peerTaskId).task.status,
      "running",
    );

    // 紧接着的下一轮轻轮询（fullSweep=false）必须立即发现并恢复，而不能因为缓存了新 stamp 被跳过！
    reconcileGenerations(httpCore, { fullSweep: false });
    assert.equal(
      httpCore.generationGet(project.id, peerTaskId).task.status,
      "succeeded",
      "查询窗口期新启任务必须在下一轮轻量轮询立即发现并结算",
    );
  } finally {
    httpCore.close();
    peerCore.close();
    rmSync(dir, { recursive: true, force: true });
  }
});

test("Q7 R2 P1-2：本轮非空结算任务 A 期间另一连接启动并发布任务 B，下一轮轻轮询立即发现并结算 B（不漏 5 轮）", () => {
  const dir = mkdtempSync(path.join(os.tmpdir(), "studio-q7-r2-p12-"));
  const registryDir = path.join(dir, "registry");
  const httpCore = new StudioCore(registryDir);
  const peerCore = new StudioCore(registryDir);
  try {
    const project = httpCore.projectManage({
      action: "create",
      name: "P1-2 非空结算窗口",
      root: path.join(dir, "p12-nonempty"),
    });

    // 1. 先准备任务 A（running + 已有完整产物 result.json）
    const taskA = createTask(httpCore, project.id, "task-A");
    httpCore.generationUpdate(
      project.id,
      taskA.id,
      0,
      { status: "running", workerPid: 2147483647 },
      ["draft"],
    );
    const outDirA = path.join(
      project.root,
      ".game-studio",
      "generated",
      taskA.id,
    );
    mkdirSync(outDirA, { recursive: true });
    const pngA = path.join(outDirA, "a.png");
    writeFileSync(pngA, TINY_PNG);
    writeGenerationResultAtomically(path.join(outDirA, "result.json"), {
      fileRefs: [pngA],
      summary: "产物 A",
    });

    // 2. 第 1 轮对账：listRunningTasks 返回 [A]（非空）后、结算 A 前，由 peerCore 启动并原子发布完整产物 B
    let taskBId = "";
    reconcileGenerations(httpCore, {
      fullSweep: true,
      onAfterListTasks: (_projectId, tasks) => {
        assert.equal(tasks.length, 1);
        assert.equal(tasks[0].id, taskA.id);
        const taskB = createTask(peerCore, project.id, "task-B");
        taskBId = taskB.id;
        peerCore.generationUpdate(
          project.id,
          taskB.id,
          0,
          { status: "running", workerPid: 2147483647 },
          ["draft"],
        );
        const outDirB = path.join(
          project.root,
          ".game-studio",
          "generated",
          taskB.id,
        );
        mkdirSync(outDirB, { recursive: true });
        const pngB = path.join(outDirB, "b.png");
        writeFileSync(pngB, TINY_PNG);
        writeGenerationResultAtomically(path.join(outDirB, "result.json"), {
          fileRefs: [pngB],
          summary: "产物 B",
        });
      },
    });
    assert.ok(taskBId);
    assert.equal(
      httpCore.generationGet(project.id, taskA.id).task.status,
      "succeeded",
      "本轮应已结算任务 A",
    );
    assert.equal(
      httpCore.generationGet(project.id, taskBId).task.status,
      "running",
      "任务 B 在本轮 listRunningTasks 之后启动，尚未结算",
    );

    // 3. 紧接着的下一轮轻轮询（fullSweep=false）必须立即发现并结算 B，绝不能因为缓存 stampAfter 漏扫 5 轮！
    reconcileGenerations(httpCore, { fullSweep: false });
    assert.equal(
      httpCore.generationGet(project.id, taskBId).task.status,
      "succeeded",
      "非空结算 A 后，并发新启任务 B 必须在下一轮轻轮询立即发现并结算",
    );
  } finally {
    httpCore.close();
    peerCore.close();
    rmSync(dir, { recursive: true, force: true });
  }
});
