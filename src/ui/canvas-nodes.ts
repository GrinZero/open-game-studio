import { applyNodeChanges, type Node, type NodeChange } from "@xyflow/react";
import type {
  Asset,
  AssetRevision,
  GenerationTask,
  StudioNode,
  WorkflowRun,
} from "../shared/types";

export interface AssetLookupIndex {
  assetById: Map<string, Asset>;
  revisionByAssetAndId: Map<string, AssetRevision>;
}

export function buildAssetLookupIndex(assets: Asset[]): AssetLookupIndex {
  const assetById = new Map<string, Asset>();
  const revisionByAssetAndId = new Map<string, AssetRevision>();
  for (const asset of assets) {
    assetById.set(asset.id, asset);
    for (const rev of asset.revisions) {
      revisionByAssetAndId.set(`${asset.id}:${rev.id}`, rev);
    }
  }
  return { assetById, revisionByAssetAndId };
}

export function buildTaskMap(
  tasks: GenerationTask[] | undefined,
): Map<string, GenerationTask> {
  const map = new Map<string, GenerationTask>();
  if (!tasks) return map;
  for (const task of tasks) {
    map.set(task.id, task);
  }
  return map;
}

export function buildLatestRunByInstanceMap(
  runs: WorkflowRun[],
): Map<string, WorkflowRun> {
  const map = new Map<string, WorkflowRun>();
  for (const run of runs) {
    // Later runs overwrite earlier ones, matching runs.filter(...).at(-1).
    map.set(run.instanceId, run);
  }
  return map;
}

export interface NodeEnrichContext {
  assetIndex: AssetLookupIndex;
  taskById: Map<string, GenerationTask>;
  latestRunByInstanceId: Map<string, WorkflowRun>;
  selectedSet: Set<string>;
  projectId: string;
  saving?: boolean;
  onResizeStart: () => void;
  onResizeEnd: (
    id: string,
    rect: { x: number; y: number; width: number; height: number },
  ) => void;
  onNote: (
    pos: { x: number; y: number },
    node: StudioNode,
    readOnly?: boolean,
  ) => void;
  onReadNode?: (id: string) => void;
}

const sourceMetaByData = new WeakMap<
  Record<string, unknown>,
  {
    nodeId: string;
    posX: number;
    posY: number;
    onNote: NodeEnrichContext["onNote"];
    onReadNode: NodeEnrichContext["onReadNode"];
  }
>();

function sameNodeDataFields(
  prevData: Record<string, unknown>,
  nextSource: StudioNode["data"],
): boolean {
  return (
    prevData.title === nextSource.title &&
    prevData.assetId === nextSource.assetId &&
    prevData.revisionId === nextSource.revisionId &&
    prevData.text === nextSource.text &&
    prevData.instanceId === nextSource.instanceId &&
    prevData.taskId === nextSource.taskId
  );
}

export function reconcileEnrichedNodes(
  previousNodes: Node[],
  canvasNodes: StudioNode[],
  ctx: NodeEnrichContext,
): Node[] {
  const prevById = new Map<string, Node>();
  for (const prev of previousNodes) {
    prevById.set(prev.id, prev);
  }

  let changedAny = previousNodes.length !== canvasNodes.length;
  const nextNodes: Node[] = new Array(canvasNodes.length);

  for (let i = 0; i < canvasNodes.length; i++) {
    const n = canvasNodes[i];
    const prev = prevById.get(n.id);
    const isSelected = ctx.selectedSet.has(n.id);
    const customSize = n.width !== undefined;
    const asset = n.data.assetId
      ? ctx.assetIndex.assetById.get(n.data.assetId)
      : undefined;
    const revision =
      asset && n.data.revisionId
        ? ctx.assetIndex.revisionByAssetAndId.get(
            `${asset.id}:${n.data.revisionId}`,
          )
        : undefined;
    const task = n.data.taskId ? ctx.taskById.get(n.data.taskId) : undefined;
    const run = n.data.instanceId
      ? ctx.latestRunByInstanceId.get(n.data.instanceId)
      : undefined;

    let data: Record<string, unknown>;
    const prevData = prev?.data as Record<string, unknown> | undefined;
    const prevSourceMeta = prevData ? sourceMetaByData.get(prevData) : undefined;
    const sameFields = prevData ? sameNodeDataFields(prevData, n.data) : false;
    const sameReadCallback = Boolean(
      prevSourceMeta &&
        prevSourceMeta.nodeId === n.id &&
        prevSourceMeta.onNote === ctx.onNote &&
        prevSourceMeta.onReadNode === ctx.onReadNode &&
        (ctx.onReadNode !== undefined ||
          n.type !== "note" ||
          (sameFields &&
            prev?.width === n.width &&
            prev?.height === n.height &&
            prevSourceMeta.posX === n.position.x &&
            prevSourceMeta.posY === n.position.y)),
    );
    const canReuseData = Boolean(
      prevData &&
        sameFields &&
        prevData.customSize === customSize &&
        prevData.onResizeStart === ctx.onResizeStart &&
        prevData.onResizeEnd === ctx.onResizeEnd &&
        prevData.asset === asset &&
        prevData.revision === revision &&
        prevData.projectId === ctx.projectId &&
        prevData.task === task &&
        prevData.run === run &&
        sameReadCallback,
    );

    if (canReuseData && prevData) {
      data = prevData;
    } else {
      const onRead =
        prevData &&
        sameReadCallback &&
        typeof prevData.onRead === "function"
          ? prevData.onRead
          : ctx.onReadNode
            ? () => ctx.onReadNode!(n.id)
            : () => ctx.onNote(n.position, n, true);
      data = {
        ...n.data,
        customSize,
        onResizeStart: ctx.onResizeStart,
        onResizeEnd: ctx.onResizeEnd,
        asset,
        revision,
        projectId: ctx.projectId,
        onRead,
        task,
        run,
      };
      sourceMetaByData.set(data, {
        nodeId: n.id,
        posX: n.position.x,
        posY: n.position.y,
        onNote: ctx.onNote,
        onReadNode: ctx.onReadNode,
      });
    }

    const prevStyle = prev?.style as
      | { width?: unknown; height?: unknown }
      | undefined;
    const nextHasStyle = Boolean(n.width && n.height);
    const sameStyle = nextHasStyle
      ? prevStyle?.width === n.width && prevStyle?.height === n.height
      : prevStyle === undefined;

    if (
      prev &&
      prev.type === n.type &&
      prev.position.x === n.position.x &&
      prev.position.y === n.position.y &&
      prev.width === n.width &&
      prev.height === n.height &&
      Boolean(prev.selected) === isSelected &&
      sameStyle &&
      prev.data === data
    ) {
      nextNodes[i] = prev;
      if (previousNodes[i] !== prev) changedAny = true;
    } else {
      changedAny = true;
      nextNodes[i] = {
        ...n,
        selected: isSelected,
        style: nextHasStyle ? { width: n.width, height: n.height } : undefined,
        data,
        // Retain React Flow's ResizeObserver measurements in O(1) to avoid hiding unchanged nodes.
        measured: prev?.measured,
      } as Node;
    }
  }

  return changedAny ? nextNodes : previousNodes;
}

export function applyCanvasNodeChanges(
  changes: NodeChange[],
  currentNodes: Node[],
): Node[] {
  let resizedIds: Set<string> | undefined;
  for (const change of changes) {
    if (change.type === "dimensions" && change.setAttributes) {
      if (!resizedIds) resizedIds = new Set<string>();
      resizedIds.add(change.id);
    }
  }
  const applied = applyNodeChanges(changes, currentNodes);
  if (!resizedIds || resizedIds.size === 0) return applied;
  return applied.map((node) =>
    resizedIds.has(node.id) && node.data?.customSize !== true
      ? { ...node, data: { ...node.data, customSize: true } }
      : node,
  );
}
