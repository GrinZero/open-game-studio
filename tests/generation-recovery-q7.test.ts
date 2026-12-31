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
import { reconcileGenerations } from "../src/server/generation.js";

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

test("Q7 空闲项目 360 轮后台对账（模拟 1 小时）：全快照 0 次、state.json 写入 0 次，且走状态表达式索引", () => {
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
    const stateFile = path.join(project.root, ".game-studio", "state.json");
    const past = new Date(Date.now() - 60_000);
    utimesSync(stateFile, past, past);
    const statBefore = statSync(stateFile);
    exportWrites = 0;

    // 确认 tasks 状态表达式索引存在并被 SQLite 查询计划命中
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

    // 启动 1 次全量 + 模拟 1 小时 360 次 10 秒轮询（每 60 秒 1 次低频兜底）
    reconcileGenerations(core, { fullSweep: true });
    for (let tick = 1; tick <= 360; tick++) {
      reconcileGenerations(core, { fullSweep: tick % 6 === 0 });
    }

    assert.equal(snapshotCalls, 0, "后台恢复绝不能再调用全项目 snapshot()");
    assert.equal(exportWrites, 0, "空闲项目 360 轮后台恢复 state.json 写入必须为 0");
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

    // 在健康项目中创建一个已产出结果的 running 任务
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
    writeFileSync(
      path.join(outDir, "result.json"),
      JSON.stringify({ fileRefs: [outPng], summary: "健康项目恢复成功" }),
    );

    // 破坏第一个项目的 SQLite 数据库文件（但保留文件存在）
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
    assert.equal(
      core.generationGet(healthy.id, t.id).task.status,
      "succeeded",
      "坏库异常必须被隔离，不能阻断健康项目任务恢复",
    );
  } finally {
    core.close();
    rmSync(dir, { recursive: true, force: true });
  }
});

test("Q7 跨进程任务启动发现：外部进程启动任务后，非 fullSweep 轻量轮询即时发现并恢复，中断任务拒绝自动重派", () => {
  const dir = mkdtempSync(path.join(os.tmpdir(), "studio-q7-cross-"));
  const registryDir = path.join(dir, "registry");
  const httpCore = new StudioCore(registryDir);
  const peerCore = new StudioCore(registryDir);
  try {
    const project = httpCore.projectManage({
      action: "create",
      name: "跨进程恢复",
      root: path.join(dir, "cross-proj"),
    });

    // 先完成一次初始化轮询，此时项目不在活跃集合中
    reconcileGenerations(httpCore, { fullSweep: true });

    // 另一进程（peerCore）创建并启动两个任务：一个完成落盘，一个进程已死
    const tDone = createTask(peerCore, project.id, "peer-done");
    peerCore.generationUpdate(
      project.id,
      tDone.id,
      0,
      { status: "running", workerPid: 2147483647 },
      ["draft"],
    );
    const outDir = path.join(
      project.root,
      ".game-studio",
      "generated",
      tDone.id,
    );
    mkdirSync(outDir, { recursive: true });
    const outPng = path.join(outDir, "peer.png");
    writeFileSync(outPng, TINY_PNG);
    writeFileSync(
      path.join(outDir, "result.json"),
      JSON.stringify({ fileRefs: [outPng], summary: "跨进程产物" }),
    );

    const tDead = createTask(peerCore, project.id, "peer-dead");
    peerCore.generationUpdate(
      project.id,
      tDead.id,
      0,
      { status: "running", workerPid: 2147483647 },
      ["draft"],
    );

    // 仅运行非 fullSweep 的普通 10s 轮询：通过文件指纹变化自动发现并恢复
    reconcileGenerations(httpCore, { fullSweep: false });

    assert.equal(httpCore.generationGet(project.id, tDone.id).task.status, "succeeded");
    assert.equal(httpCore.generationGet(project.id, tDead.id).task.status, "interrupted");
  } finally {
    httpCore.close();
    peerCore.close();
    rmSync(dir, { recursive: true, force: true });
  }
});
