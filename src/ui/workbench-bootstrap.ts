import type { Project, ProjectSnapshot } from "../shared/types";
import type { WorkbenchTarget } from "../shared/workbench-target";
import { request } from "./api";

type BootstrapState = {
  projects?: Project[];
  projectsConsumed: boolean;
  projectsPromise?: Promise<Project[]>;
  snapshots: Map<string, ProjectSnapshot>;
  consumedSnapshots: Set<string>;
  snapshotPromises: Map<string, Promise<ProjectSnapshot>>;
};

const state: BootstrapState = {
  projectsConsumed: false,
  snapshots: new Map(),
  consumedSnapshots: new Set(),
  snapshotPromises: new Map(),
};

export function primeWorkbenchBootstrap(data: {
  projects?: Project[];
  snapshot?: ProjectSnapshot;
}) {
  if (Array.isArray(data.projects)) {
    state.projects = data.projects;
    state.projectsConsumed = false;
    state.projectsPromise = undefined;
  }
  if (data.snapshot?.project?.id) {
    state.snapshots.set(data.snapshot.project.id, data.snapshot);
    state.consumedSnapshots.delete(data.snapshot.project.id);
    state.snapshotPromises.delete(data.snapshot.project.id);
  }
}

export function prefetchHttpBootstrap(target: WorkbenchTarget | undefined) {
  if (!state.projects && !state.projectsPromise) {
    const p = request<Project[]>("/api/projects").catch((error) => {
      if (state.projectsPromise === p) state.projectsPromise = undefined;
      throw error;
    });
    // Prevent unhandled rejection when caller does not consume before failure.
    p.catch(() => {});
    state.projectsPromise = p;
  }
  const projectId = target?.projectId;
  if (
    projectId &&
    !state.snapshots.has(projectId) &&
    !state.snapshotPromises.has(projectId)
  ) {
    const p = request<ProjectSnapshot>(`/api/projects/${projectId}`).catch(
      (error) => {
        if (state.snapshotPromises.get(projectId) === p) {
          state.snapshotPromises.delete(projectId);
        }
        throw error;
      },
    );
    p.catch(() => {});
    state.snapshotPromises.set(projectId, p);
  }
}

export function peekBootstrapProjects(): Project[] | undefined {
  return state.projectsConsumed ? undefined : state.projects;
}

export function claimBootstrapProjects(): boolean {
  if (!state.projects || state.projectsConsumed) return false;
  state.projectsConsumed = true;
  // Release retained reference immediately once consumed by mounted App state.
  state.projects = undefined;
  return true;
}

export function takePrefetchedProjectsPromise():
  | Promise<Project[]>
  | undefined {
  const p = state.projectsPromise;
  state.projectsPromise = undefined;
  return p;
}

export function peekBootstrapSnapshot(
  projectId: string | undefined,
): ProjectSnapshot | undefined {
  if (!projectId || state.consumedSnapshots.has(projectId)) return undefined;
  return state.snapshots.get(projectId);
}

export function claimBootstrapSnapshot(projectId: string): boolean {
  if (
    !state.snapshots.has(projectId) ||
    state.consumedSnapshots.has(projectId)
  ) {
    return false;
  }
  state.consumedSnapshots.add(projectId);
  // Release large initial snapshot from module memory immediately after claim.
  state.snapshots.delete(projectId);
  return true;
}

export function takePrefetchedSnapshotPromise(
  projectId: string,
): Promise<ProjectSnapshot> | undefined {
  const p = state.snapshotPromises.get(projectId);
  state.snapshotPromises.delete(projectId);
  return p;
}

export function resetWorkbenchBootstrap() {
  state.projects = undefined;
  state.projectsConsumed = false;
  state.projectsPromise = undefined;
  state.snapshots.clear();
  state.consumedSnapshots.clear();
  state.snapshotPromises.clear();
}
