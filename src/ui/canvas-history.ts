import type { Canvas, StudioEdge, StudioNode } from "../shared/types";

export const MAX_CANVAS_HISTORY = 50;

export type CanvasPatchTarget = "graph" | "layout";

export type CanvasPatchOp = Record<string, unknown>;

export interface CanvasHistoryCommand {
  target: CanvasPatchTarget;
  undoOps: CanvasPatchOp[];
  redoOps: CanvasPatchOp[];
  label?: string;
}

export interface CanvasHistoryStack {
  undo: CanvasHistoryCommand[];
  redo: CanvasHistoryCommand[];
}

export type CanvasHistoryMap = Record<string, CanvasHistoryStack>;

export interface NodeLayoutSnapshot {
  id: string;
  position: { x: number; y: number };
  width?: number;
  height?: number;
}

export type CanvasHistoryShortcut = "undo" | "redo" | null;

export function emptyCanvasHistoryStack(): CanvasHistoryStack {
  return { undo: [], redo: [] };
}

export function getCanvasHistoryStack(
  map: CanvasHistoryMap,
  canvasId: string | undefined,
): CanvasHistoryStack {
  if (!canvasId) return emptyCanvasHistoryStack();
  return map[canvasId] || emptyCanvasHistoryStack();
}

export function pushCanvasHistory(
  map: CanvasHistoryMap,
  canvasId: string,
  command: CanvasHistoryCommand | null | undefined,
  maxDepth = MAX_CANVAS_HISTORY,
): CanvasHistoryMap {
  if (
    !command ||
    command.undoOps.length === 0 ||
    command.redoOps.length === 0
  ) {
    return map;
  }
  const current = getCanvasHistoryStack(map, canvasId);
  const nextUndo = [...current.undo, structuredClone(command)].slice(-maxDepth);
  return {
    ...map,
    [canvasId]: {
      undo: nextUndo,
      redo: [],
    },
  };
}

export function peekCanvasHistory(
  map: CanvasHistoryMap,
  canvasId: string | undefined,
  direction: "undo" | "redo",
): CanvasHistoryCommand | undefined {
  const stack = getCanvasHistoryStack(map, canvasId);
  return direction === "undo" ? stack.undo.at(-1) : stack.redo.at(-1);
}

export function commitCanvasHistoryStep(
  map: CanvasHistoryMap,
  canvasId: string,
  direction: "undo" | "redo",
  maxDepth = MAX_CANVAS_HISTORY,
): CanvasHistoryMap {
  const current = getCanvasHistoryStack(map, canvasId);
  if (direction === "undo") {
    const command = current.undo.at(-1);
    if (!command) return map;
    return {
      ...map,
      [canvasId]: {
        undo: current.undo.slice(0, -1),
        redo: [...current.redo, command].slice(-maxDepth),
      },
    };
  }
  const command = current.redo.at(-1);
  if (!command) return map;
  return {
    ...map,
    [canvasId]: {
      undo: [...current.undo, command].slice(-maxDepth),
      redo: current.redo.slice(0, -1),
    },
  };
}

export function clearCanvasHistory(
  map: CanvasHistoryMap,
  canvasId: string,
): CanvasHistoryMap {
  if (!(canvasId in map)) return map;
  const next = { ...map };
  delete next[canvasId];
  return next;
}

export function isReversibleNodeType(type: StudioNode["type"]): boolean {
  return type === "asset" || type === "note";
}

export function buildAddNodesCommand(
  nodes: StudioNode[],
  edges: StudioEdge[] = [],
  label = "添加节点",
): CanvasHistoryCommand | null {
  if (!nodes.length) return null;
  if (nodes.some((n) => !isReversibleNodeType(n.type))) return null;
  const clonedNodes = nodes.map((node) => structuredClone(node));
  const clonedEdges = edges.map((edge) => structuredClone(edge));
  return {
    target: "graph",
    label,
    redoOps: [
      ...clonedNodes.map((node) => ({ op: "add", node })),
      ...clonedEdges.map((edge) => ({ op: "connect", edge })),
    ],
    undoOps: clonedNodes.map((node) => ({ op: "remove", id: node.id })),
  };
}

export function buildRemoveElementsCommand(
  canvas: Canvas,
  nodeIds: string[],
  edgeIds: string[] = [],
  label = "删除元素",
): { command: CanvasHistoryCommand | null; blockedNodes: StudioNode[] } {
  const requestedNodeIds = new Set(nodeIds);
  const removedNodes = canvas.nodes.filter((n) => requestedNodeIds.has(n.id));
  const blockedNodes = removedNodes.filter(
    (n) => !isReversibleNodeType(n.type),
  );
  if (blockedNodes.length > 0) {
    return { command: null, blockedNodes };
  }

  const removedNodeIds = new Set(removedNodes.map((n) => n.id));
  const requestedEdgeIds = new Set(edgeIds);
  const affectedEdges: StudioEdge[] = [];
  const standaloneEdgeIds: string[] = [];

  for (const edge of canvas.edges) {
    const incident =
      removedNodeIds.has(edge.source) || removedNodeIds.has(edge.target);
    const explicit = requestedEdgeIds.has(edge.id);
    if (incident || explicit) {
      affectedEdges.push(structuredClone(edge));
      if (!incident && explicit) {
        standaloneEdgeIds.push(edge.id);
      }
    }
  }

  if (!removedNodes.length && !affectedEdges.length) {
    return { command: null, blockedNodes: [] };
  }

  const clonedNodes = removedNodes.map((node) => structuredClone(node));
  const redoOps: CanvasPatchOp[] = [
    ...clonedNodes.map((node) => ({ op: "remove", id: node.id })),
    ...standaloneEdgeIds.map((id) => ({ op: "disconnect", id })),
  ];
  const undoOps: CanvasPatchOp[] = [
    ...clonedNodes.map((node) => ({ op: "add", node })),
    ...affectedEdges.map((edge) => ({ op: "connect", edge })),
  ];

  return {
    command: {
      target: "graph",
      label,
      undoOps,
      redoOps,
    },
    blockedNodes: [],
  };
}

export function buildNoteEditCommand(
  node: StudioNode | undefined,
  next: { title?: string; text?: string },
  label = "编辑便签",
): CanvasHistoryCommand | null {
  if (!node || node.type !== "note") return null;
  const titleChanged =
    next.title !== undefined && next.title !== node.data.title;
  const textChanged =
    next.text !== undefined && next.text !== (node.data.text ?? "");
  if (!titleChanged && !textChanged) return null;

  const redoOp: CanvasPatchOp = { op: "note", id: node.id };
  const undoOp: CanvasPatchOp = { op: "note", id: node.id };
  if (next.title !== undefined) {
    redoOp.title = next.title;
    undoOp.title = node.data.title;
  }
  if (next.text !== undefined) {
    redoOp.text = next.text;
    undoOp.text = node.data.text ?? "";
  }
  return {
    target: "graph",
    label,
    undoOps: [undoOp],
    redoOps: [redoOp],
  };
}

export function buildConnectEdgeCommand(
  edge: StudioEdge,
  label = "建立连线",
): CanvasHistoryCommand {
  const cloned = structuredClone(edge);
  return {
    target: "graph",
    label,
    undoOps: [{ op: "disconnect", id: cloned.id }],
    redoOps: [{ op: "connect", edge: cloned }],
  };
}

export function buildDisconnectEdgesCommand(
  canvas: Canvas,
  edgeIds: string[],
  label = "断开连线",
): CanvasHistoryCommand | null {
  const ids = new Set(edgeIds);
  const removedEdges = canvas.edges
    .filter((edge) => ids.has(edge.id))
    .map((edge) => structuredClone(edge));
  if (!removedEdges.length) return null;
  return {
    target: "graph",
    label,
    undoOps: removedEdges.map((edge) => ({ op: "connect", edge })),
    redoOps: removedEdges.map((edge) => ({ op: "disconnect", id: edge.id })),
  };
}

export function captureLayoutSnapshot(canvas: Canvas): NodeLayoutSnapshot[] {
  return canvas.nodes.map(({ id, position, width, height }) => ({
    id,
    position: { x: position.x, y: position.y },
    width,
    height,
  }));
}

export function buildMoveNodesCommand(
  before: NodeLayoutSnapshot[],
  moved: Array<{ id: string; position: { x: number; y: number } }>,
  label = "移动节点",
): CanvasHistoryCommand | null {
  const prevById = new Map(before.map((item) => [item.id, item]));
  const undoOps: CanvasPatchOp[] = [];
  const redoOps: CanvasPatchOp[] = [];
  for (const item of moved) {
    const prev = prevById.get(item.id);
    if (!prev) continue;
    if (
      prev.position.x === item.position.x &&
      prev.position.y === item.position.y
    ) {
      continue;
    }
    undoOps.push({
      op: "move",
      id: item.id,
      position: { x: prev.position.x, y: prev.position.y },
    });
    redoOps.push({
      op: "move",
      id: item.id,
      position: { x: item.position.x, y: item.position.y },
    });
  }
  if (!undoOps.length) return null;
  return {
    target: "layout",
    label,
    undoOps,
    redoOps,
  };
}

export function buildResizeNodeCommand(
  prev: NodeLayoutSnapshot | undefined,
  id: string,
  next: {
    width: number | null;
    height: number | null;
    position?: { x: number; y: number };
  },
  label = "调整节点大小",
): CanvasHistoryCommand | null {
  if (!prev) return null;
  const prevWidth = prev.width ?? null;
  const prevHeight = prev.height ?? null;
  const sizeChanged = prevWidth !== next.width || prevHeight !== next.height;
  const positionChanged =
    next.position !== undefined &&
    (prev.position.x !== next.position.x ||
      prev.position.y !== next.position.y);
  if (!sizeChanged && !positionChanged) return null;

  const undoOps: CanvasPatchOp[] = [
    { op: "resize", id, width: prevWidth, height: prevHeight },
  ];
  const redoOps: CanvasPatchOp[] = [
    { op: "resize", id, width: next.width, height: next.height },
  ];
  if (next.position) {
    undoOps.push({
      op: "move",
      id,
      position: { x: prev.position.x, y: prev.position.y },
    });
    redoOps.push({
      op: "move",
      id,
      position: { x: next.position.x, y: next.position.y },
    });
  }
  return {
    target: "layout",
    label,
    undoOps,
    redoOps,
  };
}

export function resolveCanvasHistoryShortcut(event: {
  key: string;
  ctrlKey: boolean;
  metaKey: boolean;
  shiftKey: boolean;
  altKey: boolean;
}): CanvasHistoryShortcut {
  if (event.altKey) return null;
  if (!event.ctrlKey && !event.metaKey) return null;
  const key = event.key.toLowerCase();
  if (key === "z") {
    return event.shiftKey ? "redo" : "undo";
  }
  if (key === "y" && !event.shiftKey) {
    return "redo";
  }
  return null;
}

export interface ShortcutTargetLike {
  tagName?: string;
  isContentEditable?: boolean;
  getAttribute?: (name: string) => string | null;
  closest?: (selector: string) => unknown;
}

export function shouldIgnoreCanvasHistoryShortcut(
  target: ShortcutTargetLike | EventTarget | null,
  hasOpenModal: boolean,
  hasOpenDialogElement = false,
): boolean {
  if (hasOpenModal || hasOpenDialogElement) return true;
  if (!target || typeof target !== "object") return false;
  const el = target as ShortcutTargetLike;
  const tag = el.tagName?.toUpperCase();
  if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") {
    return true;
  }
  if (el.isContentEditable) return true;
  const contentEditable = el.getAttribute?.("contenteditable");
  if (contentEditable === "" || contentEditable === "true") {
    return true;
  }
  if (
    typeof el.closest === "function" &&
    el.closest(
      'input, textarea, select, [contenteditable=""], [contenteditable="true"], dialog, [role="dialog"]',
    )
  ) {
    return true;
  }
  return false;
}

export function isCanvasConflictError(error: unknown): boolean {
  const message =
    error instanceof Error ? error.message : String(error ?? "");
  const lower = message.toLowerCase();
  return (
    message.includes("版本冲突") ||
    /\b409\b/.test(lower) ||
    lower.includes("conflict")
  );
}

export function formatCanvasHistoryError(
  direction: "undo" | "redo",
  error: unknown,
): { message: string; isConflict: boolean } {
  const action = direction === "undo" ? "撤销" : "重做";
  const isConflict = isCanvasConflictError(error);
  if (isConflict) {
    return {
      isConflict: true,
      message: `${action}失败：画布已被其他操作更新，已刷新最新状态`,
    };
  }
  const detail =
    error instanceof Error ? error.message.trim() : String(error ?? "").trim();
  return {
    isConflict: false,
    message: detail ? `${action}失败：${detail}` : `${action}失败，请重试`,
  };
}
