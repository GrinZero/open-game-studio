import {
  readWorkbenchTarget,
  targetFields,
  type WorkbenchTarget,
} from "../shared/workbench-target";

const specificTargetFields: readonly (keyof WorkbenchTarget)[] = [
  "canvasId",
  "nodeId",
  "assetId",
  "revisionId",
  "runId",
  "nodeKey",
  "stepKey",
  "taskId",
];

function hasSpecificTarget(t: WorkbenchTarget): boolean {
  return specificTargetFields.some((field) => Boolean(t[field]));
}

// Per-window launch intent. Never use a global last-opened project.
function initialTarget(): {
  target: WorkbenchTarget;
  restoredFromReload: boolean;
} {
  const saved =
    typeof document !== "undefined"
      ? document.getElementById("studio-launch")?.textContent
      : undefined;
  if (saved) {
    try {
      return {
        target: readWorkbenchTarget(JSON.parse(saved)),
        restoredFromReload: true,
      };
    } catch {
      /* fall back to URL */
    }
  }
  return {
    target: readWorkbenchTarget(
      typeof location !== "undefined"
        ? Object.fromEntries(new URLSearchParams(location.search))
        : {},
    ),
    restoredFromReload: false,
  };
}
const boot = initialTarget();
let target = boot.target;
let restoredFromReload = boot.restoredFromReload;
let navigationId: string | undefined;
let launchSeq = 0;
const listeners = new Set<() => void>();

export function launchRequest() {
  return target;
}
export function launchProject() {
  return target.projectId;
}
export function launchSequence() {
  return launchSeq;
}
export function launchCanvas(project: string) {
  return project === target.projectId ? target.canvasId : undefined;
}
export function characterLaunch(project: string) {
  return project === target.projectId &&
    (target.view === "character" || (target.runId && !target.stepKey))
    ? target
    : undefined;
}
export function subscribeLaunch(listener: () => void) {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}
export function receiveLaunch(value: unknown): boolean {
  if (!value || typeof value !== "object") return false;
  const data = value as {
    target?: unknown;
    project?: { project?: { id?: string } };
    projectId?: string;
    navigationId?: string;
    [key: string]: unknown;
  };
  const next = readWorkbenchTarget(data.target || data);
  next.projectId ||= data.project?.project?.id;
  if (!next.projectId) return false;
  // Hosts replay initial open arguments (e.g. { projectId } or { projectId, view })
  // when a reloaded iframe connects. Keep the more specific target restored from
  // that iframe's saved #studio-launch payload unless the host sends a real new
  // navigation (different project, navigationId, structured target, or specific entity).
  if (
    next.projectId === target.projectId &&
    !data.navigationId &&
    !data.target &&
    (Object.keys(next).length === 1 ||
      (restoredFromReload &&
        hasSpecificTarget(target) &&
        !hasSpecificTarget(next)))
  ) {
    return false;
  }
  const same = targetFields.every((field) => next[field] === target[field]);
  if (same && (!data.navigationId || data.navigationId === navigationId))
    return false;
  target = next;
  restoredFromReload = false;
  navigationId = data.navigationId;
  launchSeq += 1;
  for (const listener of listeners) listener();
  return true;
}

export function resetLaunchForTests(
  initial: WorkbenchTarget = {},
  options?: { restoredFromReload?: boolean },
) {
  target = readWorkbenchTarget(initial);
  restoredFromReload = Boolean(options?.restoredFromReload);
  navigationId = undefined;
  launchSeq = 0;
  listeners.clear();
}
