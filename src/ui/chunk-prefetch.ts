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

let workspacePromise: Promise<WorkspaceModule> | undefined;
let workspaceModule: WorkspaceModule | undefined;
let characterWorkflowPromise: Promise<CharacterWorkflowModule> | undefined;
let characterWorkflowModule: CharacterWorkflowModule | undefined;
let codexHandoffPromise: Promise<CodexHandoffModule> | undefined;
let projectCoverModalPromise: Promise<ProjectCoverModule> | undefined;
let markdownContentPromise: Promise<MarkdownContentModule> | undefined;
let resourceDialogsPromise: Promise<ResourceDialogsModule> | undefined;
let resourceDialogsModule: ResourceDialogsModule | undefined;

export function getLoadedWorkspace(): WorkspaceModule | undefined {
  return workspaceModule;
}

export function getLoadedCharacterWorkflowPage():
  | CharacterWorkflowModule
  | undefined {
  return characterWorkflowModule;
}

export function getLoadedResourceDialogs(): ResourceDialogsModule | undefined {
  return resourceDialogsModule;
}

export function loadWorkspace() {
  if (workspaceModule) return Promise.resolve(workspaceModule);
  if (!workspacePromise) {
    workspacePromise = import("./Workspace")
      .then((mod) => {
        workspaceModule = mod;
        return mod;
      })
      .catch((error) => {
        workspacePromise = undefined;
        throw error;
      });
  }
  return workspacePromise;
}

export function loadCharacterWorkflowPage() {
  if (characterWorkflowModule) return Promise.resolve(characterWorkflowModule);
  if (!characterWorkflowPromise) {
    characterWorkflowPromise = import("./CharacterWorkflowPage")
      .then((mod) => {
        characterWorkflowModule = mod;
        return mod;
      })
      .catch((error) => {
        characterWorkflowPromise = undefined;
        throw error;
      });
  }
  return characterWorkflowPromise;
}

export function loadCodexHandoff() {
  if (!codexHandoffPromise) {
    codexHandoffPromise = import("./CodexHandoff").catch((error) => {
      codexHandoffPromise = undefined;
      throw error;
    });
  }
  return codexHandoffPromise;
}

export function loadProjectCoverModal() {
  if (!projectCoverModalPromise) {
    projectCoverModalPromise = import("./ProjectCover").catch((error) => {
      projectCoverModalPromise = undefined;
      throw error;
    });
  }
  return projectCoverModalPromise;
}

export function loadMarkdownContent() {
  if (!markdownContentPromise) {
    markdownContentPromise = import("./MarkdownContent").catch((error) => {
      markdownContentPromise = undefined;
      throw error;
    });
  }
  return markdownContentPromise;
}

export function loadResourceDialogs() {
  if (resourceDialogsModule) return Promise.resolve(resourceDialogsModule);
  if (!resourceDialogsPromise) {
    resourceDialogsPromise = import("./ResourceDialogs")
      .then((mod) => {
        resourceDialogsModule = mod;
        return mod;
      })
      .catch((error) => {
        resourceDialogsPromise = undefined;
        throw error;
      });
  }
  return resourceDialogsPromise;
}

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
