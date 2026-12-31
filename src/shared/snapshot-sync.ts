import type {
  Asset,
  Canvas,
  ExportBundle,
  GenerationTask,
  Project,
  ProjectSnapshot,
  ReviewDecision,
  WorkflowRun,
} from "./types.js";

export interface ProjectSyncCursor {
  changeSeq: number;
  liveSeq: number;
  syncEpoch: string;
  projectMetaSeq: number;
  version: string;
}

export interface ProjectChangeVersionResponse extends ProjectSyncCursor {
  externalStateVerified?: boolean;
}

export interface SnapshotDeltaChanges {
  assets: Asset[];
  canvases: Canvas[];
  tasks: GenerationTask[];
  runs: WorkflowRun[];
  reviews: ReviewDecision[];
  exports: ExportBundle[];
}

export interface SnapshotDeltaDeletes {
  assets: string[];
  canvases: string[];
  tasks: string[];
  runs: string[];
  reviews: string[];
  exports: string[];
}

export type SnapshotDeltaResponse =
  | {
      mode: "full";
      reason?: string;
      cursor: ProjectSyncCursor;
      projectMetaChanged: boolean;
      snapshot: ProjectSnapshot;
    }
  | {
      mode: "noop";
      cursor: ProjectSyncCursor;
      projectMetaChanged: boolean;
    }
  | {
      mode: "delta";
      cursor: ProjectSyncCursor;
      projectMetaChanged: boolean;
      project?: Project;
      upserts: SnapshotDeltaChanges;
      deletes: SnapshotDeltaDeletes;
    };

function mergeById<T extends { id: string }>(
  prev: T[],
  upserts: T[],
  deletes: string[],
): T[] {
  if (!upserts.length && !deletes.length) return prev;
  const deleteSet = new Set(deletes);
  const upsertMap = new Map(upserts.map((item) => [item.id, item]));
  const next: T[] = [];
  const seen = new Set<string>();
  for (const item of prev) {
    if (deleteSet.has(item.id)) continue;
    const replaced = upsertMap.get(item.id);
    if (replaced !== undefined) {
      next.push(replaced);
      seen.add(item.id);
    } else {
      next.push(item);
      seen.add(item.id);
    }
  }
  for (const item of upserts) {
    if (!seen.has(item.id) && !deleteSet.has(item.id)) {
      next.push(item);
      seen.add(item.id);
    }
  }
  return next;
}

export function applySnapshotDelta(
  prev: ProjectSnapshot | undefined,
  delta: SnapshotDeltaResponse,
): ProjectSnapshot {
  if (delta.mode === "full") {
    return {
      ...delta.snapshot,
      sync: delta.cursor,
    };
  }
  if (!prev) {
    throw new Error("增量快照合并需要已有基准快照");
  }
  if (delta.mode === "noop") {
    return {
      ...prev,
      sync: delta.cursor,
    };
  }
  return {
    project: delta.project ? { ...delta.project } : prev.project,
    assets: mergeById(prev.assets, delta.upserts.assets, delta.deletes.assets),
    canvases: mergeById(
      prev.canvases,
      delta.upserts.canvases,
      delta.deletes.canvases,
    ),
    tasks: mergeById(
      prev.tasks ?? [],
      delta.upserts.tasks,
      delta.deletes.tasks,
    ),
    runs: mergeById(prev.runs, delta.upserts.runs, delta.deletes.runs),
    reviews: mergeById(
      prev.reviews,
      delta.upserts.reviews,
      delta.deletes.reviews,
    ),
    exports: mergeById(
      prev.exports,
      delta.upserts.exports,
      delta.deletes.exports,
    ),
    sync: delta.cursor,
  };
}
