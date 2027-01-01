import type { WorkbenchTarget } from "../shared/workbench-target";

export type ChunkLoaders = {
  workspace: () => Promise<unknown>;
  characterWorkflow: () => Promise<unknown>;
  resourceDialogs: () => Promise<unknown>;
};

export type DeepLinkPrefetchPlan = {
  workspace: boolean;
  characterWorkflow: boolean;
  resourceDialogs: boolean;
};

type WorkspaceModule = typeof import("./Workspace");
type CharacterWorkflowModule = typeof import("./CharacterWorkflowPage");
type CodexHandoffModule = typeof import("./CodexHandoff");
type ProjectCoverModule = typeof import("./ProjectCover");
type MarkdownContentModule = typeof import("./MarkdownContent");
type ResourceDialogsModule = typeof import("./ResourceDialogs");

type ChunkEntry<T> = {
  mod?: T;
  promise?: Promise<T>;
  failedAssetUrl?: string;
  retryNonce: number;
};

function extractSameOriginAssetUrl(error: unknown): string | undefined {
  if (typeof location === "undefined") return undefined;
  const message = error instanceof Error ? error.message : String(error ?? "");
  const match = message.match(/https?:\/\/[^\s'"]+\/assets\/[^\s'"?]+\.js/);
  if (!match) return undefined;
  try {
    const parsed = new URL(match[0]);
    if (
      parsed.origin === location.origin &&
      parsed.pathname.includes("/assets/")
    ) {
      return `${parsed.origin}${parsed.pathname}`;
    }
  } catch {
    return undefined;
  }
  return undefined;
}

function normalizeChunkModule<T>(raw: unknown): T {
  if (raw && typeof raw === "object") {
    for (const value of Object.values(raw as Record<string, unknown>)) {
      if (
        value &&
        typeof value === "object" &&
        (value as Record<symbol, unknown>)[Symbol.toStringTag] === "Module"
      ) {
        return value as T;
      }
    }
  }
  return raw as T;
}

function createChunkLoader<T>(importer: () => Promise<T>) {
  const entry: ChunkEntry<T> = { retryNonce: 0 };
  const getLoaded = () => entry.mod;
  const load = (): Promise<T> => {
    if (entry.mod) return Promise.resolve(entry.mod);
    if (!entry.promise) {
      const attempt = entry.failedAssetUrl
        ? (import(
            /* @vite-ignore */ `${entry.failedAssetUrl}?retry=${++entry.retryNonce}`
          ).then((raw) => normalizeChunkModule<T>(raw)) as Promise<T>)
        : importer();
      entry.promise = attempt
        .then((mod) => {
          entry.mod = mod;
          entry.failedAssetUrl = undefined;
          return mod;
        })
        .catch((error) => {
          entry.promise = undefined;
          const url = extractSameOriginAssetUrl(error);
          if (url) entry.failedAssetUrl = url;
          throw error;
        });
    }
    return entry.promise;
  };
  return { getLoaded, load };
}

const workspaceChunk = createChunkLoader<WorkspaceModule>(
  () => import("./Workspace"),
);
const characterWorkflowChunk = createChunkLoader<CharacterWorkflowModule>(
  () => import("./CharacterWorkflowPage"),
);
const codexHandoffChunk = createChunkLoader<CodexHandoffModule>(
  () => import("./CodexHandoff"),
);
const projectCoverModalChunk = createChunkLoader<ProjectCoverModule>(
  () => import("./ProjectCover"),
);
const markdownContentChunk = createChunkLoader<MarkdownContentModule>(
  () => import("./MarkdownContent"),
);
const resourceDialogsChunk = createChunkLoader<ResourceDialogsModule>(
  () => import("./ResourceDialogs"),
);

export const getLoadedWorkspace = workspaceChunk.getLoaded;
export const loadWorkspace = workspaceChunk.load;

export const getLoadedCharacterWorkflowPage = characterWorkflowChunk.getLoaded;
export const loadCharacterWorkflowPage = characterWorkflowChunk.load;

export const getLoadedCodexHandoff = codexHandoffChunk.getLoaded;
export const loadCodexHandoff = codexHandoffChunk.load;

export const getLoadedProjectCoverModal = projectCoverModalChunk.getLoaded;
export const loadProjectCoverModal = projectCoverModalChunk.load;

export const getLoadedMarkdownContent = markdownContentChunk.getLoaded;
export const loadMarkdownContent = markdownContentChunk.load;

export const getLoadedResourceDialogs = resourceDialogsChunk.getLoaded;
export const loadResourceDialogs = resourceDialogsChunk.load;

export function planDeepLinkPrefetch(
  target: WorkbenchTarget | undefined,
): DeepLinkPrefetchPlan {
  if (!target?.projectId) {
    return {
      workspace: false,
      characterWorkflow: false,
      resourceDialogs: false,
    };
  }
  const wantsCharacter =
    target.view === "character" ||
    Boolean(target.nodeKey) ||
    (Boolean(target.runId) && !target.stepKey && target.view !== "canvas");
  const wantsResourceDialogs = Boolean(target.taskId);
  return {
    workspace: true,
    characterWorkflow: wantsCharacter,
    resourceDialogs: wantsResourceDialogs,
  };
}

export function prefetchForWorkbenchTarget(
  target: WorkbenchTarget | undefined,
  loaders: ChunkLoaders = {
    workspace: loadWorkspace,
    characterWorkflow: loadCharacterWorkflowPage,
    resourceDialogs: loadResourceDialogs,
  },
): DeepLinkPrefetchPlan {
  const plan = planDeepLinkPrefetch(target);
  if (plan.workspace) void loaders.workspace().catch(() => {});
  if (plan.characterWorkflow) void loaders.characterWorkflow().catch(() => {});
  if (plan.resourceDialogs) void loaders.resourceDialogs().catch(() => {});
  return plan;
}

export async function preloadChunksForTarget(
  target: WorkbenchTarget | undefined,
  loaders: ChunkLoaders = {
    workspace: loadWorkspace,
    characterWorkflow: loadCharacterWorkflowPage,
    resourceDialogs: loadResourceDialogs,
  },
): Promise<DeepLinkPrefetchPlan> {
  const plan = planDeepLinkPrefetch(target);
  const tasks: Promise<unknown>[] = [];
  if (plan.workspace) tasks.push(loaders.workspace());
  if (plan.characterWorkflow) tasks.push(loaders.characterWorkflow());
  if (plan.resourceDialogs) tasks.push(loaders.resourceDialogs());
  if (tasks.length) await Promise.all(tasks);
  return plan;
}
