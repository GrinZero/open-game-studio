import {
  resolveWorkbenchTarget,
  type WorkbenchTarget,
} from "../shared/workbench-target";
import { CodexReferenceBar } from "./CodexReferences";
import { VersionBadge } from "./VersionBadge";
import {
  launchProject,
  launchRequest,
  subscribeLaunch,
} from "./workbench-launch";
import {
  applySnapshotDelta,
  type SnapshotDeltaResponse,
} from "../shared/snapshot-sync";
import { useCallback, useEffect, useRef, useState } from "react";
import {
  Plus,
  ArrowUpRight,
  FolderOpen,
  Search,
  LayoutGrid,
  Image as ImageIcon,
  ChevronRight,
  X,
  PanelLeftClose,
  PanelLeftOpen,
  AlertTriangle,
  Archive,
  CheckCircle2,
  Folder,
  Loader2,
  Sun,
  Moon,
} from "lucide-react";
import type { Project, ProjectSnapshot } from "../shared/types";
import { call, request, isEmbeddedApp, reloadWorkbench } from "./api";
import { useTheme } from "./theme";
import { projectPath } from "../shared/project-location";
import { ProjectCoverImage } from "./ProjectCoverImage";
import {
  Badge,
  Brand,
  Modal,
  WorkbenchLoadingFallback,
  engineName,
  stamp,
  useResponsivePanel,
} from "./ui-primitives";
import {
  getLoadedProjectCoverModal,
  getLoadedWorkspace,
  loadProjectCoverModal,
  loadWorkspace,
  prefetchForWorkbenchTarget,
  preloadChunksForTarget,
} from "./chunk-prefetch";
import {
  claimBootstrapProjects,
  claimBootstrapSnapshot,
  peekBootstrapProjects,
  peekBootstrapSnapshot,
  takePrefetchedProjectsPromise,
  takePrefetchedSnapshotPromise,
} from "./workbench-bootstrap";
import { ChunkErrorPanel, StableLazyView } from "./LazyBoundary";

const loadWorkspaceDefault = () =>
  loadWorkspace().then((m) => ({ default: m.Workspace }));
const loadProjectCoverModalDefault = () =>
  loadProjectCoverModal().then((m) => ({ default: m.ProjectCoverModal }));

function resolveInitialBootstrap(initialProjectId: string | undefined): {
  snapshot?: ProjectSnapshot;
  loadedLaunch?: { target: WorkbenchTarget; epoch: number };
  error: string;
} {
  if (!initialProjectId) return { error: "" };
  const bootSnapshot = peekBootstrapSnapshot(initialProjectId);
  if (!bootSnapshot) return { error: "" };
  try {
    const intent = launchRequest();
    const target = resolveWorkbenchTarget(
      bootSnapshot,
      intent.projectId === initialProjectId
        ? intent
        : { projectId: initialProjectId },
    );
    return {
      snapshot: bootSnapshot,
      loadedLaunch: { target, epoch: 0 },
      error: "",
    };
  } catch (e) {
    return {
      error: e instanceof Error ? e.message : String(e),
    };
  }
}

export function App() {
  const { resolvedTheme, toggleTheme } = useTheme();
  const [projectId, setProjectId] = useState<string | undefined>(launchProject);
  const initialBoot = (() => {
    const initialProjects = peekBootstrapProjects();
    const resolved = resolveInitialBootstrap(projectId);
    return { initialProjects, resolved };
  })();
  const [projects, setProjects] = useState<Project[]>(
    () => initialBoot.initialProjects || [],
  );
  const [snapshot, setSnapshot] = useState<ProjectSnapshot | undefined>(
    () => initialBoot.resolved.snapshot,
  );
  const [launchEpoch, setLaunchEpoch] = useState(0);
  const [workspaceAttempt, setWorkspaceAttempt] = useState(0);
  const [loadedLaunch, setLoadedLaunch] = useState<
    | {
        target: WorkbenchTarget;
        epoch: number;
      }
    | undefined
  >(() => initialBoot.resolved.loadedLaunch);
  const activeLaunch = useRef(0);
  const activeProject = useRef(projectId);
  activeProject.current = projectId;
  const snapshotRef = useRef(snapshot);
  snapshotRef.current = snapshot;
  const syncRequestId = useRef(0);
  const [homeNavigation, setHomeNavigation] = useResponsivePanel(
    "(max-width: 1100px)",
  );
  const homeToggleRef = useRef<HTMLButtonElement>(null);
  const homeCloseRef = useRef<HTMLButtonElement>(null);
  const [projectsLoading, setProjectsLoading] = useState(
    () => !initialBoot.initialProjects,
  );
  const [targetLoading, setTargetLoading] = useState(
    () =>
      Boolean(
        projectId &&
          !initialBoot.resolved.snapshot &&
          !initialBoot.resolved.error,
      ),
  );
  const [workspaceLoadError, setWorkspaceLoadError] = useState<unknown>();
  const [error, setError] = useState(() => initialBoot.resolved.error || "");
  const [toast, setToast] = useState("");
  const [newProject, setNewProject] = useState<"create" | "link" | null>(null);
  const [relocateProject, setRelocateProject] = useState<Project>();
  const [coverProject, setCoverProject] = useState<Project>();
  const [group, setGroup] = useState("全部项目");
  const [query, setQuery] = useState("");
  const [archived, setArchived] = useState(false);

  useEffect(
    () =>
      subscribeLaunch(() => {
        prefetchForWorkbenchTarget(launchRequest());
        setWorkspaceLoadError(undefined);
        setProjectId(launchProject());
        activeLaunch.current += 1;
        setLaunchEpoch(activeLaunch.current);
      }),
    [],
  );
  useEffect(() => {
    if (
      !homeNavigation ||
      projectId ||
      !window.matchMedia("(max-width: 1100px)").matches
    )
      return;
    homeCloseRef.current?.focus();
    function dismiss(event: KeyboardEvent) {
      if (event.key === "Escape") {
        setHomeNavigation(false);
        homeToggleRef.current?.focus();
      }
    }
    window.addEventListener("keydown", dismiss);
    return () => window.removeEventListener("keydown", dismiss);
  }, [homeNavigation, projectId, setHomeNavigation]);
  function closeHomeNavigation() {
    if (window.matchMedia("(max-width: 1100px)").matches)
      setHomeNavigation(false);
  }

  const notify = useCallback((s: string) => {
    setToast(s);
  }, []);

  useEffect(() => {
    if (toast) {
      const timer = setTimeout(() => setToast(""), 3500);
      return () => clearTimeout(timer);
    }
  }, [toast]);

  const refreshProjects = useCallback(async () => {
    setProjects(await request<Project[]>("/api/projects"));
  }, []);

  const syncProject = useCallback(
    async (options?: { forceFull?: boolean; verifyExternal?: boolean }) => {
      if (!projectId) {
        await refreshProjects();
        return;
      }
      const epoch = activeLaunch.current;
      const reqId = ++syncRequestId.current;
      const current = snapshotRef.current;
      const cursor =
        current && current.project.id === projectId ? current.sync : undefined;
      if (cursor && !options?.forceFull) {
        const params = new URLSearchParams({
          changeSeq: String(cursor.changeSeq),
          liveSeq: String(cursor.liveSeq),
          syncEpoch: cursor.syncEpoch,
          projectMetaSeq: String(cursor.projectMetaSeq),
        });
        const delta = await request<SnapshotDeltaResponse>(
          `/api/projects/${projectId}/delta?${params}`,
        );
        if (
          activeProject.current !== projectId ||
          epoch !== activeLaunch.current ||
          reqId < syncRequestId.current
        ) {
          return;
        }
        if (delta.mode !== "noop") {
          setSnapshot((prev) => applySnapshotDelta(prev, delta));
        } else if (delta.cursor) {
          setSnapshot((prev) =>
            prev ? { ...prev, sync: delta.cursor } : prev,
          );
        }
        if (delta.projectMetaChanged) {
          await refreshProjects();
        }
        return;
      }
      const next = await request<ProjectSnapshot>(`/api/projects/${projectId}`);
      if (
        activeProject.current === projectId &&
        epoch === activeLaunch.current &&
        reqId >= syncRequestId.current
      ) {
        setSnapshot(next);
      }
      await refreshProjects();
    },
    [projectId, refreshProjects],
  );

  const refresh = useCallback(async () => {
    await syncProject({ forceFull: false });
  }, [syncProject]);

  useEffect(() => {
    if (claimBootstrapProjects()) {
      setProjectsLoading(false);
      return;
    }
    const prefetched = takePrefetchedProjectsPromise();
    const load = prefetched
      ? prefetched.then((list) => setProjects(list))
      : refreshProjects();
    load
      .catch((e) => setError(e.message))
      .finally(() => setProjectsLoading(false));
  }, [refreshProjects]);

  useEffect(() => {
    if (!projectId) {
      setSnapshot(undefined);
      setLoadedLaunch(undefined);
      setWorkspaceLoadError(undefined);
      setTargetLoading(false);
      return;
    }
    const intent = launchRequest();
    const effectiveIntent =
      intent.projectId === projectId ? intent : { projectId };
    if (
      launchEpoch === 0 &&
      workspaceAttempt === 0 &&
      getLoadedWorkspace() &&
      claimBootstrapSnapshot(projectId)
    ) {
      prefetchForWorkbenchTarget(effectiveIntent);
      setTargetLoading(false);
      return;
    }
    let disposed = false;
    const reqId = ++syncRequestId.current;
    setTargetLoading(true);
    setWorkspaceLoadError(undefined);
    const pendingSnapshot =
      (launchEpoch === 0 && workspaceAttempt === 0
        ? takePrefetchedSnapshotPromise(projectId)
        : undefined) || request<ProjectSnapshot>(`/api/projects/${projectId}`);
    // Keep snapshot & chunk loading parallel; track chunk errors explicitly so
    // a 404 on Workspace-*.js renders a recoverable error UI rather than
    // crashing #root.
    const pendingWorkspace = loadWorkspace().then(
      () => ({ ok: true as const }),
      (chunkErr: unknown) => ({ ok: false as const, error: chunkErr }),
    );
    const pendingExtraChunks = preloadChunksForTarget(effectiveIntent).catch(
      () => undefined,
    );
    Promise.all([pendingSnapshot, pendingWorkspace, pendingExtraChunks])
      .then(async ([s, wsResult]) => {
        if (disposed || reqId < syncRequestId.current) return;
        const latestIntent = launchRequest();
        const target = resolveWorkbenchTarget(
          s,
          latestIntent.projectId === projectId ? latestIntent : { projectId },
        );
        if (!wsResult.ok) {
          setWorkspaceLoadError(wsResult.error);
          setSnapshot(undefined);
          setLoadedLaunch(undefined);
          return;
        }
        // Best-effort preload of resolved sub-view chunks; if CharacterWorkflowPage
        // fails to fetch, Workspace still mounts and its local ChunkErrorBoundary
        // handles recovery cleanly without unmounting #root.
        await preloadChunksForTarget(target).catch(() => undefined);
        if (disposed || reqId < syncRequestId.current) return;
        setLoadedLaunch({ target, epoch: launchEpoch });
        setSnapshot(s);
        setWorkspaceLoadError(undefined);
        setError("");
      })
      .catch((e) => {
        if (!disposed) {
          setSnapshot(undefined);
          setLoadedLaunch(undefined);
          setError(e instanceof Error ? e.message : String(e));
        }
      })
      .finally(() => {
        if (!disposed) setTargetLoading(false);
      });
    return () => {
      disposed = true;
    };
  }, [projectId, launchEpoch, workspaceAttempt]);

  async function perform(task: () => Promise<unknown>) {
    try {
      await task();
      await refresh();
    } catch (e) {
      setError((e as Error).message);
      throw e;
    }
  }

  const returnToProjects = useCallback(() => {
    setWorkspaceLoadError(undefined);
    setProjectId(undefined);
    void refreshProjects().catch(() => {});
  }, [refreshProjects]);

  const groups = [
    ...new Set(projects.map((p) => p.collection).filter(Boolean)),
  ];
  const filtered = projects.filter(
    (p) =>
      p.archived === archived &&
      (group === "全部项目" || p.collection === group) &&
      p.name.toLowerCase().includes(query.toLowerCase()),
  );

  const showingWorkspace = Boolean(
    snapshot && projectId && snapshot.project.id === projectId && loadedLaunch,
  );
  const showingWorkspaceError = Boolean(projectId && workspaceLoadError);
  const showingTargetLoading = Boolean(
    projectId && targetLoading && !showingWorkspace && !showingWorkspaceError,
  );

  return (
    <div
      className={`app-shell${homeNavigation ? "" : " home-navigation-collapsed"}`}
    >
      <CodexReferenceBar />
      {showingWorkspace && snapshot && projectId && loadedLaunch ? (
        <StableLazyView
          key={`${projectId}:${loadedLaunch.epoch}`}
          getLoaded={() => getLoadedWorkspace()?.Workspace}
          load={loadWorkspaceDefault}
          fallback={<WorkbenchLoadingFallback label="正在打开项目工作台…" />}
          errorTitle="无法加载项目工作台"
          onBack={returnToProjects}
          componentProps={{
            launch: loadedLaunch.target,
            snapshot,
            refresh,
            onBack: returnToProjects,
            perform,
            notify,
            resolvedTheme,
            toggleTheme,
          }}
        />
      ) : showingWorkspaceError ? (
        <main className="home-main">
          <header className="home-top">
            <div className="home-location">
              <div className="breadcrumbs">
                <span>工作台</span>
                <ChevronRight size={13} />
                <strong>加载中断</strong>
              </div>
              <VersionBadge />
            </div>
          </header>
          <ChunkErrorPanel
            title="无法加载项目工作台"
            error={workspaceLoadError}
            onRetry={() => setWorkspaceAttempt((n) => n + 1)}
            onReload={() => {
              void reloadWorkbench().catch(() => window.location.reload());
            }}
            onBack={returnToProjects}
          />
        </main>
      ) : showingTargetLoading ? (
        <main className="home-main">
          <header className="home-top">
            <div className="home-location">
              <div className="breadcrumbs">
                <span>工作台</span>
                <ChevronRight size={13} />
                <strong>正在打开项目…</strong>
              </div>
              <VersionBadge />
            </div>
          </header>
          <WorkbenchLoadingFallback label="正在打开项目工作台…" />
        </main>
      ) : (
        <>
          {homeNavigation && (
            <button
              className="home-backdrop"
              aria-label="关闭项目列表导航"
              tabIndex={-1}
              onClick={() => {
                setHomeNavigation(false);
                homeToggleRef.current?.focus();
              }}
            />
          )}
          <aside
            className="home-sidebar"
            id="home-navigation"
            hidden={!homeNavigation}
            aria-label="项目列表导航"
          >
            <div className="workspace-brand">
              <Brand />
              <button
                ref={homeCloseRef}
                className="icon-button"
                aria-label="收起项目列表导航"
                onClick={() => {
                  setHomeNavigation(false);
                  homeToggleRef.current?.focus();
                }}
              >
                <PanelLeftClose size={16} />
              </button>
            </div>
            <button
              className={
                !archived && group === "全部项目"
                  ? "side-item active"
                  : "side-item"
              }
              onClick={() => {
                setGroup("全部项目");
                setArchived(false);
                closeHomeNavigation();
              }}
            >
              <LayoutGrid size={15} />
              全部项目<span>{projects.filter((p) => !p.archived).length}</span>
            </button>
            <div className="side-heading">项目集</div>
            {groups.map((g) => (
              <button
                className={
                  !archived && group === g ? "side-item active" : "side-item"
                }
                key={g}
                onClick={() => {
                  setGroup(g);
                  setArchived(false);
                  closeHomeNavigation();
                }}
              >
                <Folder size={15} />
                {g}
              </button>
            ))}
            <button
              className={archived ? "side-item active" : "side-item"}
              onClick={() => {
                setArchived(true);
                setGroup("全部项目");
                closeHomeNavigation();
              }}
            >
              <Archive size={15} />
              已归档
            </button>
            <div className="sidebar-bottom">
              <div
                style={{
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "space-between",
                }}
              >
                <div className="local-status">
                  <i />
                  本地工作台
                </div>
                <button
                  className="icon-button"
                  title="切换主题"
                  aria-label="切换主题"
                  onClick={toggleTheme}
                >
                  {resolvedTheme === "dark" ? (
                    <Sun size={14} />
                  ) : (
                    <Moon size={14} />
                  )}
                </button>
              </div>
              <span className="mono muted" style={{ fontSize: "10px" }}>
                OPEN GAME STUDIO · ALPHA
              </span>
            </div>
          </aside>
          <main className="home-main">
            <header className="home-top">
              <div className="home-location">
                <button
                  ref={homeToggleRef}
                  className="icon-button"
                  aria-label={
                    homeNavigation ? "收起项目列表导航" : "展开项目列表导航"
                  }
                  aria-expanded={homeNavigation}
                  aria-controls="home-navigation"
                  onClick={() => setHomeNavigation(!homeNavigation)}
                >
                  {homeNavigation ? (
                    <PanelLeftClose size={16} />
                  ) : (
                    <PanelLeftOpen size={16} />
                  )}
                </button>
                <div className="breadcrumbs">
                  <span>工作台</span>
                  <ChevronRight size={13} />
                  <strong>{archived ? "已归档项目" : group}</strong>
                </div>
                <VersionBadge />
              </div>
              <div className="home-actions">
                <label className="search compact">
                  <Search size={13} />
                  <input
                    placeholder="搜索项目…"
                    value={query}
                    onChange={(e) => setQuery(e.target.value)}
                  />
                </label>
                <button
                  className="button small"
                  onClick={() => setNewProject("link")}
                >
                  <FolderOpen size={14} />
                  关联已有项目
                </button>
                <button
                  className="button small primary"
                  onClick={() => setNewProject("create")}
                >
                  <Plus size={14} />
                  新建项目
                </button>
              </div>
            </header>
            <section className="projects-section">
              <div className="section-head">
                <h2>
                  {archived ? "已归档项目" : group}
                  <span>({filtered.length})</span>
                </h2>
              </div>
              {projectsLoading ? (
                <div className="empty-state">
                  <Loader2 className="spin" size={20} />
                  <p>正在读取工作台…</p>
                </div>
              ) : (
                <div className="project-grid">
                  {filtered.map((p) => (
                    <article className="project-card" key={p.id}>
                      <button
                        className="project-card-open"
                        onPointerEnter={() => {
                          if (p.available) void loadWorkspace().catch(() => {});
                        }}
                        onFocus={() => {
                          if (p.available) void loadWorkspace().catch(() => {});
                        }}
                        onClick={() =>
                          p.available
                            ? setProjectId(p.id)
                            : setRelocateProject(p)
                        }
                      >
                        <div className="project-card-cover">
                          <ProjectCoverImage
                            projectId={p.id}
                            projectName={p.name}
                            cover={p.available ? p.cover : undefined}
                            alt={`${p.name}封面`}
                          />
                        </div>
                        <div className="project-card-info">
                          <div className="project-card-header">
                            <div
                              style={{
                                display: "flex",
                                gap: "6px",
                                alignItems: "center",
                              }}
                            >
                              <Badge tone="blue">{engineName[p.engine]}</Badge>
                              {p.collection && <Badge>{p.collection}</Badge>}
                              {!p.available && (
                                <Badge tone="amber">目录丢失</Badge>
                              )}
                            </div>
                            <span
                              className="muted mono"
                              style={{ fontSize: "11px" }}
                            >
                              {stamp(p.updatedAt)}
                            </span>
                          </div>
                          <div className="project-card-title">
                            <h3>{p.name}</h3>
                            <ArrowUpRight size={16} className="card-arrow" />
                          </div>
                          <div
                            className="project-card-path mono"
                            title={p.root}
                          >
                            {p.root}
                          </div>
                        </div>
                      </button>
                      <button
                        className="button small project-card-cover-action"
                        aria-label={`${p.name}：${p.cover ? "更换封面" : "设置封面"}`}
                        disabled={!p.available}
                        onClick={() => setCoverProject(p)}
                      >
                        <ImageIcon size={13} />
                        {p.cover ? "更换封面" : "设置封面"}
                      </button>
                    </article>
                  ))}
                  {!archived && (
                    <button
                      className="new-project-card"
                      onClick={() => setNewProject("create")}
                    >
                      <Plus size={20} />
                      <strong>开始一个新项目</strong>
                    </button>
                  )}
                </div>
              )}
            </section>
          </main>
        </>
      )}
      {newProject && (
        <ProjectModal
          mode={newProject}
          onClose={() => setNewProject(null)}
          onCreate={async (data) => {
            try {
              const p = await call<Project>("project_manage", data);
              await refreshProjects();
              setNewProject(null);
              setProjectId(p.id);
              notify("项目已创建并打开");
            } catch (e) {
              setError((e as Error).message);
            }
          }}
        />
      )}
      {relocateProject && (
        <RelocateProjectModal
          project={relocateProject}
          onClose={() => setRelocateProject(undefined)}
          onRelocate={async (root) => {
            const relocated = await call<Project>("project_manage", {
              action: "relocate",
              projectId: relocateProject.id,
              root,
            });
            await refreshProjects();
            setRelocateProject(undefined);
            setProjectId(relocated.id);
            notify("项目目录已重新定位");
          }}
        />
      )}
      {coverProject && (
        <StableLazyView
          key={coverProject.id}
          getLoaded={() => getLoadedProjectCoverModal()?.ProjectCoverModal}
          load={loadProjectCoverModalDefault}
          fallback={
            <Modal
              title="正在加载封面设置…"
              onClose={() => setCoverProject(undefined)}
            >
              <WorkbenchLoadingFallback label="正在加载封面设置…" />
            </Modal>
          }
          errorTitle="无法加载项目封面窗口"
          compactError
          onClose={() => setCoverProject(undefined)}
          componentProps={{
            project: coverProject,
            onClose: () => setCoverProject(undefined),
            onSaved: async () => {
              await refreshProjects();
              notify("项目封面已保存");
            },
          }}
        />
      )}
      {error && (
        <div className="error-toast" role="alert">
          <AlertTriangle size={15} />
          <div>{error}</div>
          <button onClick={() => setError("")} aria-label="关闭错误">
            <X size={14} />
          </button>
        </div>
      )}
      {toast && (
        <div className="toast" role="status">
          <CheckCircle2 size={15} />
          {toast}
        </div>
      )}
    </div>
  );
}

function ProjectModal({
  mode,
  onCreate,
  onClose,
}: {
  mode: "create" | "link";
  onCreate: (a: unknown) => Promise<void>;
  onClose: () => void;
}) {
  const [name, setName] = useState("");
  const [root, setRoot] = useState("");
  const [createSubdirectory, setCreateSubdirectory] = useState(false);
  const [picking, setPicking] = useState(false);
  const [pickerError, setPickerError] = useState("");
  const [engine, setEngine] = useState("godot");
  const [collection, setCollection] = useState("");
  const [busy, setBusy] = useState(false);
  const finalRoot =
    mode === "create" && createSubdirectory && root
      ? projectPath(root, name)
      : root;
  const chooseDirectory = async () => {
    setPickerError("");
    setPicking(true);
    try {
      const result = await request<{ path: string | null }>(
        "/api/directories/pick",
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            mode,
            initialPath: root || undefined,
          }),
        },
      );
      if (result.path) {
        setRoot(result.path);
      }
    } catch (error) {
      setPickerError((error as Error).message);
    } finally {
      setPicking(false);
    }
  };
  const create = async () => {
    setBusy(true);
    try {
      await onCreate({
        action: mode,
        name,
        root: finalRoot,
        engine,
        collection,
      });
    } finally {
      setBusy(false);
    }
  };

  return (
    <Modal
      title={mode === "create" ? "新建项目" : "关联已有项目"}
      dismissible={!(busy || picking)}
      onClose={onClose}
    >
      <form
        onSubmit={async (e) => {
          e.preventDefault();
          if (busy || picking) return;
          await create();
        }}
      >
        <label className="field">
          项目名称
          <input
            autoFocus
            required
            value={name}
            maxLength={120}
            disabled={busy || picking}
            onChange={(e) => setName(e.target.value)}
            placeholder="例如：星铸者"
          />
        </label>
        <div className="field">
          <label htmlFor="project-directory">
            {mode === "create" && createSubdirectory ? "父目录" : "项目目录"}
          </label>
          <div className="directory-input">
            <input
              id="project-directory"
              aria-describedby="project-directory-help"
              required
              value={root}
              maxLength={4096}
              disabled={busy || picking}
              onChange={(e) => setRoot(e.target.value)}
              placeholder={
                mode === "create"
                  ? createSubdirectory
                    ? "选择用于创建子文件夹的父目录"
                    : "选择或填写项目文件夹"
                  : "选择已有项目文件夹"
              }
            />
            <button
              type="button"
              className="button"
              disabled={busy || picking}
              onClick={chooseDirectory}
            >
              {picking ? (
                <Loader2 size={14} className="spin" />
              ) : (
                <FolderOpen size={14} />
              )}
              {picking ? "选择中…" : "选择文件夹"}
            </button>
          </div>
          <small id="project-directory-help">
            {mode === "create"
              ? createSubdirectory
                ? "将在父目录内按项目名称创建子文件夹。"
                : "直接使用此文件夹；目录不存在时会创建，已有文件保留。"
              : "选择已有游戏目录进行关联，不移动或重排原有文件。"}
          </small>
          {mode === "create" && (
            <label className="directory-option">
              <input
                type="checkbox"
                checked={createSubdirectory}
                disabled={busy || picking}
                onChange={(e) => setCreateSubdirectory(e.target.checked)}
              />
              按项目名称创建子文件夹
            </label>
          )}
          {root && (
            <div className="directory-preview">
              <span>最终项目路径</span>
              <output className="mono" aria-label="最终项目路径">
                {finalRoot}
              </output>
            </div>
          )}
          {pickerError && (
            <p className="directory-error" role="alert">
              {pickerError}
            </p>
          )}
        </div>
        <div className="form-row">
          <label className="field">
            目标引擎
            <select value={engine} onChange={(e) => setEngine(e.target.value)}>
              {Object.entries(engineName).map(([v, n]) => (
                <option key={v} value={v}>
                  {n}
                </option>
              ))}
            </select>
          </label>
          <label className="field">
            项目集（可选）
            <input
              value={collection}
              onChange={(e) => setCollection(e.target.value)}
              placeholder="例如：主线制作"
            />
          </label>
        </div>
        <div className="modal-footer">
          <button
            type="button"
            className="button small"
            disabled={busy || picking}
            onClick={onClose}
          >
            取消
          </button>
          <button
            className="button small primary"
            disabled={busy || picking || !name.trim() || !root.trim()}
            type={isEmbeddedApp() ? "button" : "submit"}
            onClick={isEmbeddedApp() ? create : undefined}
          >
            {busy ? <Loader2 className="spin" size={14} /> : <Plus size={14} />}{" "}
            {mode === "create" ? "创建项目" : "关联项目"}
          </button>
        </div>
      </form>
    </Modal>
  );
}

function RelocateProjectModal({
  project,
  onRelocate,
  onClose,
}: {
  project: Project;
  onRelocate: (root: string) => Promise<void>;
  onClose: () => void;
}) {
  const [root, setRoot] = useState(project.root);
  const [picking, setPicking] = useState(false);
  const [busy, setBusy] = useState(false);
  const [modalError, setModalError] = useState("");

  const chooseDirectory = async () => {
    setModalError("");
    setPicking(true);
    try {
      const result = await request<{ path: string | null }>(
        "/api/directories/pick",
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            mode: "link",
            initialPath: root || undefined,
          }),
        },
      );
      if (result.path) {
        setRoot(result.path);
      }
    } catch (error) {
      setModalError((error as Error).message);
    } finally {
      setPicking(false);
    }
  };

  const submit = async () => {
    const trimmed = root.trim();
    if (!trimmed) return;
    setModalError("");
    setBusy(true);
    try {
      await onRelocate(trimmed);
    } catch (error) {
      setModalError((error as Error).message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <Modal
      title="重新定位项目目录"
      dismissible={!(busy || picking)}
      onClose={onClose}
    >
      <form
        onSubmit={async (e) => {
          e.preventDefault();
          if (busy || picking) return;
          await submit();
        }}
      >
        <p className="modal-description">
          未能找到项目「{project.name}」的原始目录。请选择或输入移动后的新文件夹路径以恢复访问。
        </p>
        <div className="field">
          <label htmlFor="relocate-project-directory">新项目目录</label>
          <div className="directory-input">
            <input
              id="relocate-project-directory"
              aria-describedby="relocate-project-directory-help"
              autoFocus
              required
              value={root}
              maxLength={4096}
              disabled={busy || picking}
              onChange={(e) => setRoot(e.target.value)}
              placeholder="选择或填写项目的新文件夹绝对路径"
            />
            <button
              type="button"
              className="button"
              disabled={busy || picking}
              onClick={chooseDirectory}
            >
              {picking ? (
                <Loader2 size={14} className="spin" />
              ) : (
                <FolderOpen size={14} />
              )}
              {picking ? "选择中…" : "选择文件夹"}
            </button>
          </div>
          <small id="relocate-project-directory-help">
            原路径：<span className="mono">{project.root}</span>
          </small>
          {modalError && (
            <p className="directory-error" role="alert">
              {modalError}
            </p>
          )}
        </div>
        <div className="modal-footer">
          <button
            type="button"
            className="button small"
            disabled={busy || picking}
            onClick={onClose}
          >
            取消
          </button>
          <button
            className="button small primary"
            disabled={busy || picking || !root.trim()}
            type={isEmbeddedApp() ? "button" : "submit"}
            onClick={isEmbeddedApp() ? submit : undefined}
          >
            {busy ? (
              <Loader2 className="spin" size={14} />
            ) : (
              <FolderOpen size={14} />
            )}{" "}
            确认重定位
          </button>
        </div>
      </form>
    </Modal>
  );
}
