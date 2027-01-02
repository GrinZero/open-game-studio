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
  Sparkles,
  SlidersHorizontal,
  ChevronDown,
  Layers,
} from "lucide-react";
import type {
  Engine,
  Project,
  ProjectSnapshot,
  StarterTemplateSummary,
} from "../shared/types";
import { call, request, isEmbeddedApp, reloadWorkbench } from "./api";
import { useTheme } from "./theme";
import { projectPath } from "../shared/project-location";
import { ProjectCoverImage } from "./ProjectCoverImage";
import {
  Badge,
  Brand,
  ENGINE_IDS,
  LocaleSwitcher,
  Modal,
  WorkbenchLoadingFallback,
  getEngineName,
  stamp,
  useResponsivePanel,
} from "./ui-primitives";
import { useLocale } from "./i18n";
import { formatModalError, type PerformOptions } from "./modal-error";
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

const ALL_PROJECTS_GROUP = "__all__";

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
  const { locale, t } = useLocale();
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
  const [templates, setTemplates] = useState<StarterTemplateSummary[]>([]);
  const [creatingTemplateId, setCreatingTemplateId] = useState<string | null>(
    null,
  );
  const [customTemplate, setCustomTemplate] =
    useState<StarterTemplateSummary | null>(null);
  const [showTemplateGallery, setShowTemplateGallery] = useState(false);
  const [group, setGroup] = useState(ALL_PROJECTS_GROUP);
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

  useEffect(() => {
    let active = true;
    request<{ templates: StarterTemplateSummary[] }>("/api/templates")
      .then((res) => {
        if (active && Array.isArray(res?.templates)) {
          setTemplates(res.templates);
        }
      })
      .catch(() => {
        // Non-blocking: home screen remains usable even if templates fail to load.
      });
    return () => {
      active = false;
    };
  }, []);

  const createProjectFromTemplate = useCallback(
    async (options: {
      templateId: string;
      name?: string;
      root?: string;
      engine?: Engine;
      collection?: string;
    }) => {
      setError("");
      setCreatingTemplateId(options.templateId);
      try {
        const res = await request<{
          project: Project;
          templateId: string;
        }>("/api/projects/from-template", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            ...options,
            locale,
          }),
        });
        await refreshProjects();
        setCustomTemplate(null);
        setProjectId(res.project.id);
        notify(t("templates.createdToast", { name: res.project.name }));
      } catch (e) {
        setError((e as Error).message || t("templates.createError"));
      } finally {
        setCreatingTemplateId(null);
      }
    },
    [locale, notify, refreshProjects, t],
  );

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

  async function perform(
    task: () => Promise<unknown>,
    options?: PerformOptions,
  ) {
    try {
      await task();
      await refresh();
    } catch (e) {
      if (!options?.silentGlobalError) {
        setError(formatModalError(e));
      }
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
      (group === ALL_PROJECTS_GROUP || p.collection === group) &&
      p.name.toLowerCase().includes(query.toLowerCase()),
  );
  const currentGroupLabel = archived
    ? t("nav.archivedProjects")
    : group === ALL_PROJECTS_GROUP
      ? t("nav.allProjects")
      : group;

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
          fallback={<WorkbenchLoadingFallback label={t("nav.openingWorkspace")} />}
          errorTitle={t("nav.workspaceLoadError")}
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
                <span>{t("nav.workbench")}</span>
                <ChevronRight size={13} />
                <strong>{t("nav.loadingInterrupted")}</strong>
              </div>
              <VersionBadge />
            </div>
          </header>
          <ChunkErrorPanel
            title={t("nav.workspaceLoadError")}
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
                <span>{t("nav.workbench")}</span>
                <ChevronRight size={13} />
                <strong>{t("nav.openingProject")}</strong>
              </div>
              <VersionBadge />
            </div>
          </header>
          <WorkbenchLoadingFallback label={t("nav.openingWorkspace")} />
        </main>
      ) : (
        <>
          {homeNavigation && (
            <button
              className="home-backdrop"
              aria-label={t("nav.closeProjectListNav")}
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
            aria-label={t("nav.projectListNav")}
          >
            <div className="workspace-brand">
              <Brand />
              <button
                ref={homeCloseRef}
                className="icon-button"
                aria-label={t("nav.collapseProjectListNav")}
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
                !archived && group === ALL_PROJECTS_GROUP
                  ? "side-item active"
                  : "side-item"
              }
              onClick={() => {
                setGroup(ALL_PROJECTS_GROUP);
                setArchived(false);
                closeHomeNavigation();
              }}
            >
              <LayoutGrid size={15} />
              {t("nav.allProjects")}
              <span>{projects.filter((p) => !p.archived).length}</span>
            </button>
            <div className="side-heading">{t("nav.collections")}</div>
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
                setGroup(ALL_PROJECTS_GROUP);
                closeHomeNavigation();
              }}
            >
              <Archive size={15} />
              {t("nav.archived")}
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
                  {t("nav.localWorkbench")}
                </div>
                <div className="sidebar-controls">
                  <LocaleSwitcher />
                  <button
                    className="icon-button"
                    title={t("theme.toggle")}
                    aria-label={t("theme.toggle")}
                    onClick={toggleTheme}
                  >
                    {resolvedTheme === "dark" ? (
                      <Sun size={14} />
                    ) : (
                      <Moon size={14} />
                    )}
                  </button>
                </div>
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
                    homeNavigation
                      ? t("nav.collapseProjectListNav")
                      : t("nav.expandProjectListNav")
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
                  <span>{t("nav.workbench")}</span>
                  <ChevronRight size={13} />
                  <strong>{currentGroupLabel}</strong>
                </div>
                <VersionBadge />
              </div>
              <div className="home-actions">
                <label className="search compact">
                  <Search size={13} />
                  <input
                    placeholder={t("projects.searchPlaceholder")}
                    value={query}
                    onChange={(e) => setQuery(e.target.value)}
                  />
                </label>
                <button
                  className="button small"
                  onClick={() => setNewProject("link")}
                >
                  <FolderOpen size={14} />
                  {t("projects.linkExisting")}
                </button>
                <button
                  className="button small primary"
                  onClick={() => setNewProject("create")}
                >
                  <Plus size={14} />
                  {t("projects.newProject")}
                </button>
              </div>
            </header>
            <section className="projects-section">
              {!projectsLoading &&
                !archived &&
                templates.length > 0 &&
                projects.filter((p) => !p.archived).length === 0 && (
                  <StarterTemplateGallery
                    templates={templates}
                    creatingTemplateId={creatingTemplateId}
                    prominent
                    onUseTemplate={(tpl) =>
                      void createProjectFromTemplate({ templateId: tpl.id })
                    }
                    onCustomizeTemplate={(tpl) => setCustomTemplate(tpl)}
                  />
                )}
              {!projectsLoading &&
                !archived &&
                templates.length > 0 &&
                projects.filter((p) => !p.archived).length > 0 && (
                  <div className="starter-collapse-bar">
                    <div className="starter-collapse-header">
                      <div className="starter-collapse-title">
                        <Sparkles size={15} />
                        <strong>{t("templates.startFromTemplate")}</strong>
                        <span className="muted">
                          {t("templates.sectionSubtitle")}
                        </span>
                      </div>
                      <button
                        type="button"
                        className="button small"
                        aria-expanded={showTemplateGallery}
                        onClick={() => setShowTemplateGallery((v) => !v)}
                      >
                        {showTemplateGallery ? (
                          <ChevronDown size={14} />
                        ) : (
                          <ChevronRight size={14} />
                        )}
                        {showTemplateGallery
                          ? t("templates.hideGallery")
                          : t("templates.showGallery")}
                      </button>
                    </div>
                    {showTemplateGallery && (
                      <StarterTemplateGallery
                        templates={templates}
                        creatingTemplateId={creatingTemplateId}
                        onUseTemplate={(tpl) =>
                          void createProjectFromTemplate({ templateId: tpl.id })
                        }
                        onCustomizeTemplate={(tpl) => setCustomTemplate(tpl)}
                      />
                    )}
                  </div>
                )}
              <div className="section-head">
                <h2>
                  {currentGroupLabel}
                  <span>({filtered.length})</span>
                </h2>
              </div>
              {projectsLoading ? (
                <div className="empty-state">
                  <Loader2 className="spin" size={20} />
                  <p>{t("projects.loading")}</p>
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
                            alt={t("projects.coverAlt", { name: p.name })}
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
                              <Badge tone="blue">
                                {getEngineName(p.engine, locale)}
                              </Badge>
                              {p.collection && <Badge>{p.collection}</Badge>}
                              {!p.available && (
                                <Badge tone="amber">
                                  {t("projects.missingDirectory")}
                                </Badge>
                              )}
                            </div>
                            <span
                              className="muted mono"
                              style={{ fontSize: "11px" }}
                            >
                              {stamp(p.updatedAt, locale)}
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
                        aria-label={t("projects.coverActionAria", {
                          name: p.name,
                          action: p.cover
                            ? t("projects.changeCover")
                            : t("projects.setCover"),
                        })}
                        disabled={!p.available}
                        onClick={() => setCoverProject(p)}
                      >
                        <ImageIcon size={13} />
                        {p.cover
                          ? t("projects.changeCover")
                          : t("projects.setCover")}
                      </button>
                    </article>
                  ))}
                  {!archived && (
                    <button
                      className="new-project-card"
                      onClick={() => setNewProject("create")}
                    >
                      <Plus size={20} />
                      <strong>{t("projects.startNewProject")}</strong>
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
            const p = await call<Project>("project_manage", data);
            await refreshProjects();
            setNewProject(null);
            setProjectId(p.id);
            notify(t("projects.createdToast"));
          }}
        />
      )}
      {customTemplate && (
        <TemplateCustomizeModal
          template={customTemplate}
          busy={creatingTemplateId === customTemplate.id}
          onClose={() => setCustomTemplate(null)}
          onSubmit={(opts) => createProjectFromTemplate(opts)}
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
            notify(t("relocateModal.relocatedToast"));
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
              title={t("projects.loadingCoverModal")}
              onClose={() => setCoverProject(undefined)}
            >
              <WorkbenchLoadingFallback label={t("projects.loadingCoverModal")} />
            </Modal>
          }
          errorTitle={t("projects.coverModalError")}
          compactError
          onClose={() => setCoverProject(undefined)}
          componentProps={{
            project: coverProject,
            onClose: () => setCoverProject(undefined),
            onSaved: async () => {
              await refreshProjects();
              notify(t("projects.coverSavedToast"));
            },
          }}
        />
      )}
      {error && (
        <div className="error-toast" role="alert">
          <AlertTriangle size={15} />
          <div>{error}</div>
          <button onClick={() => setError("")} aria-label={t("projects.closeError")}>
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
  const { locale, t } = useLocale();
  const [name, setName] = useState("");
  const [root, setRoot] = useState("");
  const [createSubdirectory, setCreateSubdirectory] = useState(false);
  const [picking, setPicking] = useState(false);
  const [pickerError, setPickerError] = useState("");
  const [submitError, setSubmitError] = useState("");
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
        setSubmitError("");
      }
    } catch (error) {
      setPickerError(formatModalError(error));
    } finally {
      setPicking(false);
    }
  };
  const create = async () => {
    setSubmitError("");
    setBusy(true);
    try {
      await onCreate({
        action: mode,
        name,
        root: finalRoot,
        engine,
        collection,
      });
    } catch (error) {
      setSubmitError(formatModalError(error));
    } finally {
      setBusy(false);
    }
  };

  return (
    <Modal
      title={
        mode === "create"
          ? t("projectModal.titleCreate")
          : t("projectModal.titleLink")
      }
      dismissible={!(busy || picking)}
      error={submitError}
      onDismissError={() => setSubmitError("")}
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
          {t("projectModal.nameLabel")}
          <input
            autoFocus
            required
            value={name}
            maxLength={120}
            disabled={busy || picking}
            onChange={(e) => {
              setName(e.target.value);
              if (submitError) setSubmitError("");
            }}
            placeholder={t("projectModal.namePlaceholder")}
          />
        </label>
        <div className="field">
          <label htmlFor="project-directory">
            {mode === "create" && createSubdirectory
              ? t("projectModal.parentDirLabel")
              : t("projectModal.projectDirLabel")}
          </label>
          <div className="directory-input">
            <input
              id="project-directory"
              aria-describedby="project-directory-help"
              required
              value={root}
              maxLength={4096}
              disabled={busy || picking}
              onChange={(e) => {
                setRoot(e.target.value);
                if (submitError) setSubmitError("");
              }}
              placeholder={
                mode === "create"
                  ? createSubdirectory
                    ? t("projectModal.placeholderParent")
                    : t("projectModal.placeholderCreate")
                  : t("projectModal.placeholderLink")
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
              {picking
                ? t("projectModal.picking")
                : t("projectModal.pickFolder")}
            </button>
          </div>
          <small id="project-directory-help">
            {mode === "create"
              ? createSubdirectory
                ? t("projectModal.helpSubdir")
                : t("projectModal.helpCreate")
              : t("projectModal.helpLink")}
          </small>
          {mode === "create" && (
            <label className="directory-option">
              <input
                type="checkbox"
                checked={createSubdirectory}
                disabled={busy || picking}
                onChange={(e) => {
                  setCreateSubdirectory(e.target.checked);
                  if (submitError) setSubmitError("");
                }}
              />
              {t("projectModal.createSubdir")}
            </label>
          )}
          {root && (
            <div className="directory-preview">
              <span>{t("projectModal.finalPath")}</span>
              <output className="mono" aria-label={t("projectModal.finalPath")}>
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
            {t("projectModal.targetEngine")}
            <select
              value={engine}
              onChange={(e) => {
                setEngine(e.target.value);
                if (submitError) setSubmitError("");
              }}
            >
              {ENGINE_IDS.map((v) => (
                <option key={v} value={v}>
                  {getEngineName(v, locale)}
                </option>
              ))}
            </select>
          </label>
          <label className="field">
            {t("projectModal.collectionOptional")}
            <input
              value={collection}
              onChange={(e) => {
                setCollection(e.target.value);
                if (submitError) setSubmitError("");
              }}
              placeholder={t("projectModal.collectionPlaceholder")}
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
            {t("common.cancel")}
          </button>
          <button
            className="button small primary"
            disabled={busy || picking || !name.trim() || !root.trim()}
            type={isEmbeddedApp() ? "button" : "submit"}
            onClick={isEmbeddedApp() ? create : undefined}
          >
            {busy ? <Loader2 className="spin" size={14} /> : <Plus size={14} />}{" "}
            {mode === "create"
              ? t("projectModal.submitCreate")
              : t("projectModal.submitLink")}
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
  const { t } = useLocale();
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
      title={t("relocateModal.title")}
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
          {t("relocateModal.description", { name: project.name })}
        </p>
        <div className="field">
          <label htmlFor="relocate-project-directory">
            {t("relocateModal.newDirLabel")}
          </label>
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
              placeholder={t("relocateModal.placeholder")}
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
              {picking
                ? t("projectModal.picking")
                : t("projectModal.pickFolder")}
            </button>
          </div>
          <small id="relocate-project-directory-help">
            {t("relocateModal.originalPath")}{" "}
            <span className="mono">{project.root}</span>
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
            {t("common.cancel")}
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
            {t("relocateModal.confirm")}
          </button>
        </div>
      </form>
    </Modal>
  );
}

function StarterTemplateGallery({
  templates,
  creatingTemplateId,
  prominent = false,
  onUseTemplate,
  onCustomizeTemplate,
}: {
  templates: StarterTemplateSummary[];
  creatingTemplateId: string | null;
  prominent?: boolean;
  onUseTemplate: (tpl: StarterTemplateSummary) => void;
  onCustomizeTemplate: (tpl: StarterTemplateSummary) => void;
}) {
  const { locale, t } = useLocale();
  const busy = creatingTemplateId !== null;
  return (
    <div
      className={
        prominent ? "starter-gallery prominent" : "starter-gallery compact"
      }
      data-testid="starter-template-gallery"
    >
      {prominent && (
        <div className="starter-gallery-head">
          <div>
            <h2>
              <Sparkles size={16} />
              {t("templates.sectionTitle")}
            </h2>
            <p className="muted">{t("templates.sectionSubtitle")}</p>
          </div>
        </div>
      )}
      <div className="starter-grid">
        {templates.map((tpl) => {
          const isCreating = creatingTemplateId === tpl.id;
          const title = tpl.titles[locale];
          const description = tpl.descriptions[locale];
          const tag = tpl.tags[locale];
          const canvasLabel =
            tpl.canvasCount === 1
              ? t("templates.canvasCountSingle")
              : t("templates.canvasCount", { count: tpl.canvasCount });
          return (
            <article
              className="starter-card"
              key={tpl.id}
              data-template-id={tpl.id}
            >
              <button
                type="button"
                className="starter-card-launch"
                disabled={busy}
                onPointerEnter={() => {
                  void loadWorkspace().catch(() => {});
                }}
                onFocus={() => {
                  void loadWorkspace().catch(() => {});
                }}
                onClick={() => onUseTemplate(tpl)}
              >
                <div className="starter-card-preview">
                  <img src={tpl.previewUrl} alt={title} loading="lazy" />
                  <span className="starter-card-tag">{tag}</span>
                </div>
                <div className="starter-card-body">
                  <div className="starter-card-meta">
                    <Badge tone="blue">
                      {getEngineName(tpl.defaultEngine, locale)}
                    </Badge>
                    <span className="starter-card-stat">
                      <Layers size={12} />
                      {canvasLabel}
                    </span>
                    <span className="starter-card-stat">
                      {t("templates.nodeCount", { count: tpl.nodeCount })}
                    </span>
                  </div>
                  <div className="starter-card-title">
                    <h3>{title}</h3>
                    {isCreating ? (
                      <Loader2 size={15} className="spin" />
                    ) : (
                      <ArrowUpRight size={15} className="card-arrow" />
                    )}
                  </div>
                  <p className="starter-card-desc">{description}</p>
                </div>
              </button>
              <div className="starter-card-actions">
                <button
                  type="button"
                  className="button small primary"
                  disabled={busy}
                  onClick={() => onUseTemplate(tpl)}
                >
                  {isCreating ? (
                    <Loader2 size={13} className="spin" />
                  ) : (
                    <Sparkles size={13} />
                  )}
                  {isCreating
                    ? t("templates.creating")
                    : t("templates.useOneClick")}
                </button>
                <button
                  type="button"
                  className="button small"
                  disabled={busy}
                  aria-label={t("templates.customizePathAria", { title })}
                  onClick={() => onCustomizeTemplate(tpl)}
                >
                  <SlidersHorizontal size={13} />
                  {t("templates.customizePath")}
                </button>
              </div>
            </article>
          );
        })}
      </div>
    </div>
  );
}

function TemplateCustomizeModal({
  template,
  busy,
  onSubmit,
  onClose,
}: {
  template: StarterTemplateSummary;
  busy: boolean;
  onSubmit: (options: {
    templateId: string;
    name?: string;
    root?: string;
    engine?: Engine;
    collection?: string;
  }) => Promise<void>;
  onClose: () => void;
}) {
  const { locale, t } = useLocale();
  const [name, setName] = useState(template.defaultNames[locale]);
  const [root, setRoot] = useState("");
  const [engine, setEngine] = useState<Engine>(template.defaultEngine);
  const [collection, setCollection] = useState(
    template.defaultCollection[locale],
  );
  const [picking, setPicking] = useState(false);
  const [pickerError, setPickerError] = useState("");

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
            mode: "create",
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

  const submit = async () => {
    if (busy || picking) return;
    await onSubmit({
      templateId: template.id,
      name: name.trim() || undefined,
      root: root.trim() || undefined,
      engine,
      collection: collection.trim(),
    });
  };

  return (
    <Modal
      title={t("templateModal.title", { title: template.titles[locale] })}
      dismissible={!(busy || picking)}
      onClose={onClose}
    >
      <form
        onSubmit={async (e) => {
          e.preventDefault();
          await submit();
        }}
      >
        <label className="field">
          {t("templateModal.nameLabel")}
          <input
            autoFocus
            value={name}
            maxLength={120}
            disabled={busy || picking}
            onChange={(e) => setName(e.target.value)}
            placeholder={template.defaultNames[locale]}
          />
        </label>
        <div className="field">
          <label htmlFor="template-project-directory">
            {t("templateModal.rootLabel")}
          </label>
          <div className="directory-input">
            <input
              id="template-project-directory"
              aria-describedby="template-project-directory-help"
              value={root}
              maxLength={4096}
              disabled={busy || picking}
              onChange={(e) => setRoot(e.target.value)}
              placeholder={t("templateModal.rootPlaceholder")}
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
              {picking
                ? t("projectModal.picking")
                : t("projectModal.pickFolder")}
            </button>
          </div>
          <small id="template-project-directory-help">
            {t("templateModal.rootHelp")}
          </small>
          {pickerError && (
            <p className="directory-error" role="alert">
              {pickerError}
            </p>
          )}
        </div>
        <div className="field-row">
          <label className="field">
            {t("projectModal.targetEngine")}
            <select
              value={engine}
              disabled={busy || picking}
              onChange={(e) => setEngine(e.target.value as Engine)}
            >
              {ENGINE_IDS.map((id) => (
                <option key={id} value={id}>
                  {getEngineName(id, locale)}
                </option>
              ))}
            </select>
          </label>
          <label className="field">
            {t("projectModal.collectionOptional")}
            <input
              value={collection}
              maxLength={120}
              disabled={busy || picking}
              onChange={(e) => setCollection(e.target.value)}
              placeholder={t("projectModal.collectionPlaceholder")}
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
            {t("common.cancel")}
          </button>
          <button
            className="button small primary"
            disabled={busy || picking}
            type={isEmbeddedApp() ? "button" : "submit"}
            onClick={isEmbeddedApp() ? submit : undefined}
          >
            {busy ? (
              <Loader2 className="spin" size={14} />
            ) : (
              <Sparkles size={14} />
            )}
            {busy ? t("templates.creating") : t("templateModal.submit")}
          </button>
        </div>
      </form>
    </Modal>
  );
}
