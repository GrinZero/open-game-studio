import assert from "node:assert/strict";
import { test } from "node:test";
import { readFileSync } from "node:fs";
import type { NodeChange } from "@xyflow/react";
import { attachRevisionsByAssetId } from "../src/server/core.js";
import {
  applyCanvasNodeChanges,
  buildAssetLookupIndex,
  buildLatestRunByInstanceMap,
  buildTaskMap,
  reconcileEnrichedNodes,
} from "../src/ui/canvas-nodes.js";
import type {
  Asset,
  AssetRevision,
  GenerationTask,
  StudioNode,
  WorkflowRun,
} from "../src/shared/types.js";

test("Q8 服务端 3,000 资产 × 12,000 版本分桶：保留原有顺序语义且中位耗时显著优于二次扫描", () => {
  const N = 3000;
  const assets: Asset[] = [];
  const revisions: AssetRevision[] = [];
  for (let i = 0; i < N; i++) {
    assets.push({
      id: `a_${i}`,
      name: `Asset ${i}`,
      kind: "image",
      tags: [],
      archived: false,
      revision: 1,
      latestRevisionId: `rev_${i}_3`,
      createdAt: "2026-01-01T00:00:00.000Z",
      revisions: [],
    });
  }
  for (let j = 0; j < 4; j++) {
    for (let i = N - 1; i >= 0; i--) {
      revisions.push({
        id: `rev_${i}_${j}`,
        assetId: `a_${i}`,
        projectId: "p1",
        number: j + 1,
        files: [],
        parentRevisionIds: [],
        provenance: { sourceRef: "bench" },
        createdAt: "2026-01-01T00:00:00.000Z",
      });
    }
  }

  const bucketed = attachRevisionsByAssetId(assets, revisions);
  assert.equal(bucketed.length, N);
  for (const idx of [0, 1, 500, 1499, 2999]) {
    const expectedIds = revisions
      .filter((r) => r.assetId === assets[idx].id)
      .map((r) => r.id);
    assert.deepEqual(
      bucketed[idx].revisions.map((r) => r.id),
      expectedIds,
    );
  }

  const times: number[] = [];
  for (let i = -3; i < 15; i++) {
    const t0 = performance.now();
    attachRevisionsByAssetId(assets, revisions);
    const dt = performance.now() - t0;
    if (i >= 0) times.push(dt);
  }
  times.sort((a, b) => a - b);
  const medianMs = times[Math.floor(times.length / 2)];
  assert.ok(
    medianMs < 20,
    `3,000×12,000 分桶中位耗时应远小于 20ms（实测 ${medianMs.toFixed(3)}ms）`,
  );
});

test("Q8 P1-6：Workspace.tsx 已用 useCallback 固定 onNote 回调，模拟父级选中重渲染未变节点 data 复用率 100%，拖动帧 p95 < 16ms", () => {
  // 静态源码门禁：确保 Workspace.tsx 不再在 CanvasBoard 上传递每次重渲染新建的内联 onNote 箭头函数
  const workspaceSrc = readFileSync("src/ui/Workspace.tsx", "utf8");
  assert.match(workspaceSrc, /const handleCanvasNote = useCallback\(/);
  assert.match(workspaceSrc, /onNote=\{handleCanvasNote\}/);
  assert.doesNotMatch(workspaceSrc, /<CanvasBoard[\s\S]*?onNote=\{\(position/);

  const N = 1000;
  const assets: Asset[] = [];
  const tasks: GenerationTask[] = [];
  const runs: WorkflowRun[] = [];
  const canvasNodes: StudioNode[] = [];

  for (let i = 0; i < N; i++) {
    const rev: AssetRevision = {
      id: `rev_${i}`,
      assetId: `a_${i}`,
      projectId: "p1",
      number: 1,
      files: [],
      parentRevisionIds: [],
      provenance: { sourceRef: "test" },
      createdAt: "2026-01-01T00:00:00.000Z",
    };
    assets.push({
      id: `a_${i}`,
      name: `Asset ${i}`,
      kind: "image",
      tags: [],
      archived: false,
      revision: 1,
      latestRevisionId: rev.id,
      createdAt: "2026-01-01T00:00:00.000Z",
      revisions: [rev],
    });
    if (i % 10 === 0) {
      tasks.push({
        id: `task_${i}`,
        projectId: "p1",
        canvasId: "c1",
        nodeId: `n_${i}`,
        kind: "image",
        name: `Task ${i}`,
        prompt: "p",
        settings: {},
        inputSnapshot: {
          graphRevision: 0,
          targetNodeIds: [],
          revisionIds: [],
          prompt: "",
          items: [],
        },
        status: "draft",
        revision: 0,
        idempotencyKey: `k_${i}`,
        createdAt: "2026-01-01T00:00:00.000Z",
        updatedAt: "2026-01-01T00:00:00.000Z",
      });
    }
    if (i % 20 === 0) {
      runs.push(
        {
          id: `run_${i}_old`,
          projectId: "p1",
          instanceId: `inst_${i}`,
          canvasId: "c1",
          templateId: "character_whole",
          templateVersion: "1",
          graphRevision: 1,
          status: "cancelled",
          revision: 1,
          inputRevisionIds: [],
          steps: [],
          cost: { status: "not_applicable", estimate: null, reason: "test" },
          createdAt: "2026-01-01T00:00:00.000Z",
          updatedAt: "2026-01-01T00:00:00.000Z",
        },
        {
          id: `run_${i}_latest`,
          projectId: "p1",
          instanceId: `inst_${i}`,
          canvasId: "c1",
          templateId: "character_whole",
          templateVersion: "1",
          graphRevision: 1,
          status: "active",
          revision: 2,
          inputRevisionIds: [],
          steps: [],
          cost: { status: "not_applicable", estimate: null, reason: "test" },
          createdAt: "2026-01-01T00:00:00.000Z",
          updatedAt: "2026-01-01T00:00:00.000Z",
        },
      );
    }
    canvasNodes.push({
      id: `n_${i}`,
      type: i % 20 === 0 ? "workflow" : i % 10 === 0 ? "generation" : "asset",
      position: { x: (i % 50) * 260, y: Math.floor(i / 50) * 220 },
      data: {
        title: `Node ${i}`,
        assetId: `a_${i}`,
        revisionId: `rev_${i}`,
        taskId: i % 10 === 0 ? `task_${i}` : undefined,
        instanceId: i % 20 === 0 ? `inst_${i}` : undefined,
      },
    });
  }

  // 模拟真实父级重渲染：selected 变化导致父组件重跑，但 memoized 回调与未变数据引用保持稳定
  const assetIndex = buildAssetLookupIndex(assets);
  const taskById = buildTaskMap(tasks);
  const latestRunByInstanceId = buildLatestRunByInstanceMap(runs);
  const stableOnNote = () => {};
  const stableResizeStart = () => {};
  const stableResizeEnd = () => {};

  const renderParent = (
    prevNodes: ReturnType<typeof reconcileEnrichedNodes>,
    selectedIds: string[],
    onNoteProp: typeof stableOnNote,
  ) =>
    reconcileEnrichedNodes(prevNodes, canvasNodes, {
      assetIndex,
      taskById,
      latestRunByInstanceId,
      selectedSet: new Set(selectedIds),
      projectId: "p1",
      saving: false,
      onResizeStart: stableResizeStart,
      onResizeEnd: stableResizeEnd,
      onNote: onNoteProp,
    });

  const initial = renderParent([], [], stableOnNote).map((node) => ({
    ...node,
    measured: { width: 220, height: 180 },
  }));

  assert.equal((initial[0].data.run as WorkflowRun).id, "run_0_latest");
  assert.equal((initial[0].data.revision as AssetRevision).id, "rev_0");
  assert.equal((initial[10].data.task as GenerationTask).id, "task_10");

  // 1. 稳定 onNote（修复后行为）：选中前 5%（50 节点），950 个未变节点复用节点对象，1000 个节点均复用 data
  const selected5Pct = Array.from({ length: 50 }, (_, i) => `n_${i}`);
  const afterSelectStable = renderParent(initial, selected5Pct, stableOnNote);
  let reusedNodes = 0;
  let reusedData = 0;
  for (let i = 0; i < N; i++) {
    assert.deepEqual(afterSelectStable[i].measured, {
      width: 220,
      height: 180,
    });
    if (afterSelectStable[i] === initial[i]) reusedNodes++;
    if (afterSelectStable[i].data === initial[i].data) reusedData++;
  }
  assert.equal(reusedNodes, 950);
  assert.equal(reusedData, 1000);

  // 2. 对照验证：若传了新建内联 onNote（回归前缺陷），data 复用会跌到 0（证明断言可证伪）
  const afterSelectUnstable = renderParent(initial, selected5Pct, () => {});
  let unstableReusedData = 0;
  for (let i = 0; i < N; i++) {
    if (afterSelectUnstable[i].data === initial[i].data) unstableReusedData++;
  }
  assert.equal(unstableReusedData, 0);

  // 3. 尺寸变更 Set 精确更新 customSize
  const dimChanges: NodeChange[] = [
    {
      id: "n_5",
      type: "dimensions",
      dimensions: { width: 420, height: 300 },
      setAttributes: true,
    },
    {
      id: "n_6",
      type: "dimensions",
      dimensions: { width: 220, height: 180 },
      setAttributes: false,
    },
  ];
  const afterDim = applyCanvasNodeChanges(dimChanges, afterSelectStable);
  assert.equal(afterDim[5].data.customSize, true);
  assert.equal(afterDim[6].data.customSize, false);
  assert.equal(afterDim[100], afterSelectStable[100]);

  // 4. 完整拖动帧开销（包含位置变更 + 选区重同步）p95 < 16ms
  const dragChanges: NodeChange[] = Array.from({ length: 50 }, (_, i) => ({
    id: `n_${i}`,
    type: "position" as const,
    position: { x: i * 260 + 12, y: 12 },
    dragging: true,
  }));
  const samples: number[] = [];
  let cur = afterSelectStable;
  for (let i = -3; i < 25; i++) {
    const t0 = performance.now();
    cur = applyCanvasNodeChanges(dragChanges, cur);
    const dt = performance.now() - t0;
    if (i >= 0) samples.push(dt);
  }
  samples.sort((a, b) => a - b);
  const p95 = samples[Math.floor(samples.length * 0.95)];
  assert.ok(
    p95 < 16,
    `1,000 节点 5% 选中拖动 p95 应 < 16ms（实测 ${p95.toFixed(3)}ms）`,
  );
});
