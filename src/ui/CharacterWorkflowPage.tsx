import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import {
  ReactFlow,
  Background,
  Controls,
  Handle,
  Position,
  MarkerType,
  type Node,
  type Edge,
  type NodeProps,
} from "@xyflow/react";
import {
  Workflow,
  Play,
  Check,
  CheckCircle2,
  AlertTriangle,
  RefreshCw,
  Download,
  Sparkles,
  Layers,
  Box,
  Image as ImageIcon,
  Sliders,
  ShieldCheck,
  GitBranch,
  Copy,
  FolderOpen,
  ChevronRight,
  Cpu,
  Eye,
  Ruler,
  Bone,
  PackageCheck,
} from "lucide-react";
import type {
  Asset,
  AssetRevision,
  ProjectSnapshot,
  WorkflowRun,
} from "../shared/types";
import {
  CHARACTER_WHOLE_NODE_POSITIONS,
  MONSTER_ARCHETYPE_LABELS,
  MONSTER_VNEXT_NODE_POSITIONS,
  MULTIVIEW_SLOT_META,
  TEXTURE_GROUP_IDS,
  TEXTURE_GROUP_LABELS,
  getWorkflowTemplate,
  resolveWorkflowTemplateId,
  type CharacterDagNode,
  type CharacterStageGroup,
  type CharacterTemplateId,
  type MonsterArchetype,
  type MultiviewSlotKey,
  type TextureGroupId,
} from "../shared/character-dag";
import {
  call,
  downloadAssetFile,
  fileUrl,
  isEmbeddedApp,
  request,
  useAssetFileUrl,
} from "./api";
import { ModelPreview } from "./ModelPreview";
import {
  CharacterSourceDialog,
  CharacterTaskDialog,
} from "./CharacterCreationDialog";
import {
  CHARACTER_STAGE_GUIDANCE,
  nodeGuidance,
  viewNodeKey,
} from "./character-workflow-guidance";
import { VrmPreview, type VrmViewerSettings } from "./VrmPreview";
import { PreviewState } from "./PreviewState";
import { useI18n, type TranslationKey } from "./i18n";

function triggerDownload(projectId: string, revisionId: string, index = 0) {
  const route = fileUrl(projectId, revisionId, index);
  if (isEmbeddedApp()) {
    downloadAssetFile(route).catch(() => {});
  } else {
    window.open(`${route}?download=1`, "_blank", "noopener");
  }
}

function RevisionModelViewer({
  projectId,
  revisionId,
  name,
}: {
  projectId: string;
  revisionId: string;
  name: string;
}) {
  const { t } = useI18n();
  const { url, error, retry } = useAssetFileUrl(projectId, revisionId, 0);
  if (error) {
    return (
      <PreviewState
        kind="error"
        className="char-slot-placeholder"
        message={t("charWf.modelLoadError")}
        detail={error}
        onRetry={retry}
      />
    );
  }
  if (!url) {
    return (
      <PreviewState
        kind="loading"
        className="char-slot-placeholder"
        message={t("charWf.modelLoading")}
      />
    );
  }
  return (
    <ModelPreview
      src={url}
      name={name}
      interactive
      detailed
      onRetry={retry}
    />
  );
}

function RevisionVrmViewer({
  projectId,
  revisionId,
  name,
  settings,
  onSettingsChange,
}: {
  projectId: string;
  revisionId: string;
  name: string;
  settings: VrmViewerSettings;
  onSettingsChange: (change: Partial<VrmViewerSettings>) => void;
}) {
  const { t } = useI18n();
  const { url, error, retry } = useAssetFileUrl(projectId, revisionId, 0);
  if (error) {
    return (
      <PreviewState
        kind="error"
        className="char-slot-placeholder"
        message={t("charWf.vrmLoadError")}
        detail={error}
        onRetry={retry}
      />
    );
  }
  if (!url) {
    return (
      <PreviewState
        kind="loading"
        className="char-slot-placeholder"
        message={t("charWf.vrmLoading")}
      />
    );
  }
  return (
    <VrmPreview
      key={url}
      src={url}
      name={name}
      initialSettings={settings}
      onSettingsChange={onSettingsChange}
      onRetry={retry}
    />
  );
}

interface LocalCharakuruProjectInfo {
  id: string;
  name: string;
  archivePath: string;
  projectDir: string;
  hasVrm: boolean;
  hasBlend: boolean;
  updatedAt: string;
}

const DAG_NODE_POSITIONS: Record<string, { x: number; y: number }> = {
  ...CHARACTER_WHOLE_NODE_POSITIONS,
  ...MONSTER_VNEXT_NODE_POSITIONS,
};

const MONSTER_ARCHETYPE_OPTIONS: MonsterArchetype[] = [
  "quadruped",
  "biped",
  "winged",
  "manylegs",
  "aberrant",
];

function formatMetricValue(
  value: string | number | boolean,
  yesLabel: string,
  noLabel: string,
): string {
  if (typeof value === "boolean") return value ? yesLabel : noLabel;
  return String(value);
}

const statusLabelKeyMap: Record<string, TranslationKey> = {
  pending: "charWf.status.pending",
  awaiting_agent: "charWf.status.awaiting_agent",
  awaiting_manual: "charWf.status.awaiting_manual",
  awaiting_review: "charWf.status.awaiting_review",
  running: "charWf.status.running",
  succeeded: "charWf.status.succeeded",
  failed: "charWf.status.failed",
  cancelled: "charWf.status.cancelled",
};

function RevisionImageThumb({
  projectId,
  revisionId,
  alt,
  showGuides,
  emptyState,
}: {
  projectId: string;
  revisionId?: string;
  alt: string;
  showGuides?: boolean;
  emptyState?: ReactNode;
}) {
  const { t } = useI18n();
  const { url, error, retry } = useAssetFileUrl(projectId, revisionId, 0);
  const [imgError, setImgError] = useState(false);
  const [imgAttempt, setImgAttempt] = useState(0);

  useEffect(() => {
    setImgError(false);
  }, [url, revisionId]);

  if (!revisionId) {
    return (
      <PreviewState
        kind="empty"
        className="char-slot-placeholder"
        icon={<ImageIcon size={20} aria-hidden="true" />}
        message={emptyState || t("charWf.emptySlotDefault")}
      />
    );
  }
  const handleRetry = () => {
    setImgError(false);
    setImgAttempt((count) => count + 1);
    retry();
  };
  return (
    <div className="char-slot-img-wrap">
      {error || imgError ? (
        <PreviewState
          kind="error"
          className="char-slot-placeholder"
          message={t("charWf.imageLoadError")}
          detail={error || t("charWf.imageDecodeError")}
          onRetry={handleRetry}
        />
      ) : url ? (
        <img
          key={`${url}:${imgAttempt}`}
          src={url}
          alt={alt}
          loading="lazy"
          onError={() => setImgError(true)}
        />
      ) : (
        <PreviewState
          kind="loading"
          className="char-slot-placeholder"
          message={t("charWf.loading")}
        />
      )}
      {showGuides && url && !error && !imgError && (
        <div className="char-alignment-guides" aria-hidden="true">
          <span className="guide-line eye" title={t("charWf.guide.eye")} />
          <span
            className="guide-line shoulder"
            title={t("charWf.guide.shoulder")}
          />
          <span className="guide-line waist" title={t("charWf.guide.waist")} />
          <span className="guide-line knee" title={t("charWf.guide.knee")} />
        </div>
      )}
    </div>
  );
}

function CharacterSourcePicker({
  projectId,
  assets,
  value,
  disabled,
  onChange,
  onUpload,
}: {
  projectId: string;
  assets: Asset[];
  value: string;
  disabled: boolean;
  onChange: (revisionId: string) => void;
  onUpload: (file: File) => Promise<void>;
}) {
  const { t } = useI18n();
  return (
    <div className="char-source-picker">
      <label className="field">
        {t("charWf.artPicker.label")}
        <select
          aria-label={t("charWf.artPicker.label")}
          value={value}
          disabled={disabled}
          onChange={(e) => onChange(e.target.value)}
        >
          <option value="">{t("charWf.artPicker.placeholder")}</option>
          {assets.map((asset) => (
            <optgroup key={asset.id} label={asset.name}>
              {asset.revisions.map((rev) => (
                <option key={rev.id} value={rev.id}>
                  {asset.name} · v{rev.number}
                </option>
              ))}
            </optgroup>
          ))}
        </select>
      </label>
      <label className="field">
        {t("charWf.artPicker.uploadLabel")}
        <input
          aria-label={t("charWf.artPicker.uploadLabel")}
          type="file"
          accept="image/png,image/jpeg,image/webp"
          disabled={disabled}
          onChange={(e) => {
            const file = e.target.files?.[0];
            e.target.value = "";
            if (file) void onUpload(file);
          }}
        />
      </label>
      {value && (
        <RevisionImageThumb
          projectId={projectId}
          revisionId={value}
          alt={t("charWf.artPicker.previewAlt")}
        />
      )}
    </div>
  );
}

function DagFlowNodeCard({ data }: NodeProps) {
  const { t } = useI18n();
  const node = data.dagNode as CharacterDagNode;
  const active = Boolean(data.selectedNode);
  const isGate = node.mode === "review";
  const statusClass = node.stale
    ? "stale"
    : node.status === "succeeded"
      ? "succeeded"
      : node.status === "running"
        ? "running"
        : node.status.startsWith("awaiting_")
          ? "ready"
          : "pending";
  return (
    <div
      className={`char-dag-node ${statusClass} ${isGate ? "gate" : ""} ${active ? "selected" : ""}`}
    >
      <Handle type="target" position={Position.Left} />
      <div className="char-dag-node-head">
        <span className="char-dag-mode-tag">
          {isGate
            ? t("charWf.mode.review")
            : node.mode === "agent"
              ? t("charWf.mode.agent")
              : node.mode === "local"
                ? t("charWf.mode.local")
                : t("charWf.mode.manual")}
        </span>
        <span className={`char-dag-status-dot ${statusClass}`} />
      </div>
      <div className="char-dag-node-title">{node.title}</div>
      <div className="char-dag-node-meta">
        <span>
          {node.stale
            ? t("charWf.staleBadge")
            : statusLabelKeyMap[node.status]
              ? t(statusLabelKeyMap[node.status])
              : node.status}
        </span>
        {node.outputRevisionIds.length > 0 && (
          <span className="mono">×{node.outputRevisionIds.length}</span>
        )}
      </div>
      {node.lease && (
        <div className="char-dag-lease-bar">
          <div
            className="char-dag-lease-fill"
            style={{
              width: `${Math.min(100, Math.max(8, node.lease.progress))}%`,
            }}
          />
          <small>
            {node.lease.agentName} ({node.lease.progress}%)
          </small>
        </div>
      )}
      <Handle type="source" position={Position.Right} />
    </div>
  );
}

const dagNodeTypes = {
  charDag: DagFlowNodeCard,
};

export interface CharacterCreateDraft {
  revisionId: string;
  title?: string;
  kind?: Asset["kind"];
  requestId: number;
}

export function CharacterWorkflowPage({
  s,
  activeRunId,
  launchNodeKey,
  initialCreateDraft,
  onConsumeCreateDraft,
  onSelectRun,
  refresh,
  notify,
}: {
  s: ProjectSnapshot;
  activeRunId?: string;
  launchNodeKey?: string;
  initialCreateDraft?: CharacterCreateDraft;
  onConsumeCreateDraft?: () => void;
  onSelectRun: (runId: string) => void;
  refresh: () => Promise<void>;
  notify: (msg: string) => void;
}) {
  const { t } = useI18n();
  const runs = useMemo(() => [...s.runs].reverse(), [s.runs]);
  const run: WorkflowRun | undefined = useMemo(
    () =>
      runs.find((r) => r.id === activeRunId) ||
      runs.find((r) => r.status === "active") ||
      runs[0],
    [runs, activeRunId],
  );

  const templateId = resolveWorkflowTemplateId(run);
  const template = getWorkflowTemplate(templateId);
  const isMonster = templateId === "monster_vnext";
  const stageTabs = template.stageTabs;

  const launchedNode = run?.dag?.find((node) => node.key === launchNodeKey);
  const [activeStage, setActiveStage] = useState<CharacterStageGroup>(
    launchedNode?.stageGroup || template.defaultStage,
  );
  const [selectedNodeKey, setSelectedNodeKey] = useState<string>(
    launchedNode?.key || template.defaultNodeKey,
  );
  const effectiveStage: CharacterStageGroup = stageTabs.some(
    (tab) => tab.key === activeStage,
  )
    ? activeStage
    : launchedNode?.stageGroup &&
        stageTabs.some((tab) => tab.key === launchedNode.stageGroup)
      ? launchedNode.stageGroup
      : template.defaultStage;

  useEffect(() => {
    if (!run) return;
    const hit = launchNodeKey
      ? run.dag?.find((node) => node.key === launchNodeKey)
      : undefined;
    if (hit) {
      setActiveStage(hit.stageGroup);
      setSelectedNodeKey(hit.key);
      return;
    }
    if (!stageTabs.some((tab) => tab.key === activeStage)) {
      setActiveStage(template.defaultStage);
      setSelectedNodeKey(template.defaultNodeKey);
    }
  }, [run?.id, templateId, launchNodeKey]);

  const guideRef = useRef<HTMLLIElement>(null);
  useEffect(() => {
    guideRef.current?.scrollIntoView({ block: "center" });
  }, [launchNodeKey]);
  const [busy, setBusy] = useState(false);
  const [errorMsg, setErrorMsg] = useState("");
  const [localCharakuru, setLocalCharakuru] = useState<
    LocalCharakuruProjectInfo[]
  >([]);
  const [showFlow, setShowFlow] = useState(false);
  const [showCreateModal, setShowCreateModal] = useState(false);
  const [newTemplateId, setNewTemplateId] =
    useState<CharacterTemplateId>("character_whole");
  const [newCharName, setNewCharName] = useState(() =>
    t("charWf.defaultCharName"),
  );
  const [newCharPrompt, setNewCharPrompt] = useState(() =>
    t("charWf.defaultCharSpec"),
  );
  const [newCharImageRevId, setNewCharImageRevId] = useState("");
  const [newMonsterName, setNewMonsterName] = useState(() =>
    t("charWf.defaultMonsterName"),
  );
  const [newMonsterArchetype, setNewMonsterArchetype] =
    useState<MonsterArchetype>("quadruped");
  const [newMonsterModelRevId, setNewMonsterModelRevId] = useState("");
  const lastConsumedDraftRef = useRef<number | undefined>(undefined);

  useEffect(() => {
    if (
      !initialCreateDraft ||
      lastConsumedDraftRef.current === initialCreateDraft.requestId
    ) {
      return;
    }
    lastConsumedDraftRef.current = initialCreateDraft.requestId;
    setShowCreateModal(true);
    if (initialCreateDraft.kind === "model") {
      setNewTemplateId("monster_vnext");
      setNewMonsterModelRevId(initialCreateDraft.revisionId);
      if (initialCreateDraft.title?.trim()) {
        setNewMonsterName(initialCreateDraft.title.trim());
      }
    } else {
      setNewTemplateId("character_whole");
      setNewCharImageRevId(initialCreateDraft.revisionId);
      if (initialCreateDraft.title?.trim()) {
        setNewCharName(initialCreateDraft.title.trim());
      }
    }
    onConsumeCreateDraft?.();
  }, [initialCreateDraft, onConsumeCreateDraft]);
  const [newMonsterPrompt, setNewMonsterPrompt] = useState(() =>
    t("charWf.defaultMonsterSpec"),
  );
  const [monsterPreviewRevId, setMonsterPreviewRevId] = useState<string>("");
  const [sourcePickerRunId, setSourcePickerRunId] = useState<string>();
  const [replacementSourceRevId, setReplacementSourceRevId] = useState("");
  const [codexTarget, setCodexTarget] = useState<{
    runId: string;
    nodeKey: string;
    slotKey?: MultiviewSlotKey;
  }>();
  const [customCharakitPath, setCustomCharakitPath] = useState("");
  const [gateComment, setGateComment] = useState("");
  const [slotEditPrompts, setSlotEditPrompts] = useState<
    Record<string, string>
  >({});
  const [componentFilter, setComponentFilter] = useState<string>("all");

  useEffect(() => {
    setMonsterPreviewRevId("");
  }, [run?.id, effectiveStage]);

  useEffect(() => {
    request<{ projects: LocalCharakuruProjectInfo[] }>(
      "/api/charakuru/local-projects",
    )
      .then((res) => setLocalCharakuru(res.projects || []))
      .catch(() => setLocalCharakuru([]));
  }, []);

  const dagNodes = run?.dag || [];
  const state = run?.dagState;
  const selectedDagNode =
    dagNodes.find((n) => n.key === selectedNodeKey) || dagNodes[0];

  const flowNodes: Node[] = useMemo(
    () =>
      dagNodes.map((n) => ({
        id: n.key,
        type: "charDag",
        position: DAG_NODE_POSITIONS[n.key] || { x: 0, y: 0 },
        data: {
          dagNode: n,
          selectedNode: n.key === selectedDagNode?.key,
        },
        draggable: false,
      })),
    [dagNodes, selectedDagNode?.key],
  );

  const flowEdges: Edge[] = useMemo(
    () =>
      dagNodes.flatMap((n) =>
        n.dependsOn.map((dep) => ({
          id: `${dep}->${n.key}`,
          source: dep,
          target: n.key,
          animated: n.status === "running" || n.status.startsWith("awaiting_"),
          markerEnd: { type: MarkerType.ArrowClosed, width: 14, height: 14 },
          style: {
            stroke:
              n.status === "succeeded" && !n.stale
                ? "var(--success, #22c55e)"
                : n.status.startsWith("awaiting_")
                  ? "var(--accent, #3b82f6)"
                  : "var(--border-strong, #52525b)",
            strokeWidth: 1.75,
          },
        })),
      ),
    [dagNodes],
  );

  const imageAssets = useMemo(
    () => s.assets.filter((a) => !a.archived && a.kind === "image"),
    [s.assets],
  );

  const modelAssets = useMemo(
    () => s.assets.filter((a) => !a.archived && a.kind === "model"),
    [s.assets],
  );

  const revLookup = useMemo(() => {
    const map = new Map<string, { asset: Asset; rev: AssetRevision }>();
    for (const a of s.assets) {
      for (const r of a.revisions) map.set(r.id, { asset: a, rev: r });
    }
    return map;
  }, [s.assets]);

  function openSourceDialog() {
    if (!run) return;
    setReplacementSourceRevId(state?.views.original.revisionId || "");
    setErrorMsg("");
    setSourcePickerRunId(run.id);
  }

  function focusNode(key: string) {
    const node = dagNodes.find((item) => item.key === key);
    if (!node) return;
    setActiveStage(node.stageGroup);
    setSelectedNodeKey(key);
    document
      .getElementById("character-stage-guide")
      ?.scrollIntoView({ behavior: "smooth", block: "start" });
  }

  function openNodeTask(key: string, slotKey?: MultiviewSlotKey) {
    if (!run) return;
    const guidance = nodeGuidance(run, key);
    if (guidance.blockedBy.length) {
      focusNode(guidance.blockedBy[0]!.key);
      return;
    }
    if (guidance.running) {
      focusNode(key);
      return;
    }
    if (key === "source_illustration") {
      openSourceDialog();
      return;
    }
    if (key === "monster_intake") {
      focusNode("monster_intake");
      return;
    }
    setSelectedNodeKey(key);
    setActiveStage(guidance.node!.stageGroup);
    setCodexTarget({ runId: run.id, nodeKey: key, slotKey });
  }

  function emptyNode(key: string, slotKey?: MultiviewSlotKey) {
    if (!run) return null;
    const guidance = nodeGuidance(run, key);
    return (
      <span className="character-empty-guidance">
        <strong>
          {guidance.running
            ? t("charWf.stepStatus.running")
            : guidance.blockedBy.length
              ? t("charWf.stepStatus.blocked")
              : t("charWf.stepStatus.waiting")}
        </strong>
        <span>{guidance.reason}</span>
        <button
          type="button"
          className="button small"
          disabled={busy || guidance.running}
          onClick={() => openNodeTask(key, slotKey)}
        >
          {guidance.blockedBy.length
            ? t("charWf.stepAction.goUpstream")
            : key === "source_illustration"
              ? t("charWf.stepAction.pickArt")
              : t("charWf.stepAction.withCodex")}
        </button>
      </span>
    );
  }

  async function invokeAction<T = WorkflowRun>(
    action: string,
    body: Record<string, unknown>,
    successMsg?: string,
  ): Promise<T | undefined> {
    if (action === "advance-node") {
      openNodeTask(String(body.nodeKey));
      return undefined;
    }
    if (action === "edit-view" && !body.revisionId) {
      const slotKey = body.slotKey as MultiviewSlotKey;
      openNodeTask(viewNodeKey(slotKey), slotKey);
      return undefined;
    }
    setBusy(true);
    setErrorMsg("");
    try {
      const res = await request<T>(
        `/api/projects/${s.project.id}/character-workflow/${action}`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        },
      );
      await refresh();
      if (successMsg) notify(successMsg);
      return res;
    } catch (e) {
      setErrorMsg(e instanceof Error ? e.message : String(e));
      return undefined;
    } finally {
      setBusy(false);
    }
  }

  async function handleImportCharakit(archivePath?: string, name?: string) {
    const imported = await invokeAction<WorkflowRun>(
      "import-charakit",
      {
        archivePath: archivePath || customCharakitPath || undefined,
        characterName: name,
      },
      t("charWf.toast.migratedCharakit"),
    );
    if (imported?.id) {
      onSelectRun(imported.id);
    }
  }

  async function handleCreateRun() {
    if (!newCharImageRevId) {
      setErrorMsg(t("charWf.err.selectArtFirst"));
      return;
    }
    const created = await invokeAction<WorkflowRun>(
      "create",
      {
        templateId: "character_whole",
        characterName: newCharName.trim() || t("charWf.fallbackCharName"),
        stylePrompt: newCharPrompt,
        sourceImageRevisionId: newCharImageRevId || undefined,
      },
      t("charWf.toast.createdChar", { name: newCharName }),
    );
    if (created?.id) {
      onSelectRun(created.id);
      setShowCreateModal(false);
      setNewCharImageRevId("");
      setNewTemplateId("character_whole");
    }
  }

  async function handleCreateMonsterRun() {
    if (!newMonsterModelRevId) {
      setErrorMsg(t("charWf.err.selectMonsterFirst"));
      return;
    }
    const created = await invokeAction<WorkflowRun>(
      "create",
      {
        templateId: "monster_vnext",
        characterName: newMonsterName.trim() || t("charWf.fallbackMonsterName"),
        stylePrompt: newMonsterPrompt,
        sourceModelRevisionId: newMonsterModelRevId,
        archetype: newMonsterArchetype,
      },
      t("charWf.toast.createdMonster", { name: newMonsterName }),
    );
    if (created?.id) {
      onSelectRun(created.id);
      setActiveStage("monster_rig");
      setSelectedNodeKey("monster_rig_skinning");
      setShowCreateModal(false);
      setNewMonsterModelRevId("");
      setNewTemplateId("character_whole");
    }
  }

  async function handleGateDecision(
    nodeKey: string,
    decision: "accept" | "request_changes",
    defaultAcceptComment: string,
    successMsg: string,
  ) {
    if (!run) return;
    if (decision === "request_changes" && !gateComment.trim()) {
      setErrorMsg(t("charWf.err.rejectNeedsComment"));
      return;
    }
    const updated = await invokeAction<WorkflowRun>(
      "decide-gate",
      {
        runId: run.id,
        nodeKey,
        decision,
        comment:
          gateComment.trim() ||
          (decision === "accept" ? defaultAcceptComment : ""),
        expectedRevision: run.revision,
      },
      successMsg,
    );
    if (updated) {
      setGateComment("");
    }
  }

  async function handleExportMonsterBundle() {
    if (!run || !state?.monster) return;
    const revId =
      state.monster.bakedGlbRevisionId || state.monster.solvedMotionRevisionId;
    if (!revId) {
      openNodeTask("monster_10gate_audit");
      return;
    }
    setBusy(true);
    setErrorMsg("");
    try {
      await call("export_bundle", {
        projectId: s.project.id,
        runId: run.id,
        expectedRevision: run.revision,
        revisionIds: [revId],
        idempotencyKey: `monster-export-${run.id}-${run.revision}`,
      });
      await refresh();
      notify(t("charWf.toast.exportedMonster"));
    } catch (e) {
      setErrorMsg(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  async function uploadSourceImage(file: File, select: (id: string) => void) {
    setBusy(true);
    setErrorMsg("");
    try {
      const form = new FormData();
      form.append("files", file);
      const revision = await request<AssetRevision>(
        `/api/projects/${s.project.id}/import`,
        { method: "POST", body: form },
      );
      await refresh();
      select(revision.id);
    } catch (error) {
      setErrorMsg(error instanceof Error ? error.message : String(error));
    } finally {
      setBusy(false);
    }
  }

  function handleAutoAdvance() {
    if (!run) return;
    const next = dagNodes.find((node) => {
      const guidance = nodeGuidance(run, node.key);
      return guidance.ready && !guidance.complete;
    });
    if (next) {
      if (next.mode === "review") focusNode(next.key);
      else openNodeTask(next.key);
    }
  }

  async function handleSelectCandidate(
    source: "head" | "body",
    candidateId: string,
  ) {
    if (!run) return;
    const res = await invokeAction<{
      run: WorkflowRun;
      branched: boolean;
      parentRunId?: string;
    }>("select-candidate", {
      runId: run.id,
      source,
      candidateId,
    });
    if (res) {
      if (res.branched) {
        onSelectRun(res.run.id);
        notify(
          t("charWf.toast.branchedCandidate", {
            id: res.run.id.slice(0, 8),
            candidateId,
          }),
        );
      } else {
        notify(
          t("charWf.toast.selectedCandidate", {
            part: t(source === "head" ? "charWf.part.head" : "charWf.part.body"),
            candidateId,
          }),
        );
      }
    }
  }

  function handleSyncToCodex() {
    if (selectedDagNode) openNodeTask(selectedDagNode.key);
  }

  async function handleExportVrmBundle() {
    if (!run) return;
    setBusy(true);
    setErrorMsg("");
    try {
      const vrmRevId = state?.vrmDelivery.vrmRevisionId;
      if (!vrmRevId) {
        openNodeTask("vrm_export");
        return;
      }
      if (vrmRevId) {
        await call("export_bundle", {
          projectId: s.project.id,
          revisionIds: [vrmRevId],
          idempotencyKey: `vrm-export-${run.id}-${run.revision}`,
        });
      }
      await refresh();
      notify(t("charWf.toast.exportedVrm"));
    } catch (e) {
      setErrorMsg(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  const completedDagCount = dagNodes.filter(
    (n) => n.status === "succeeded" && !n.stale,
  ).length;

  return (
    <div className="content-page char-workflow-page">
      {/* Top Header */}
      <div className="char-page-header">
        <div className="char-page-title-block">
          <div className="char-title-row">
            <Workflow size={20} />
            <h1>{t("charWf.header.title")}</h1>
            <span className="char-badge accent">
              {completedDagCount} / {dagNodes.length || template.dag.length}{" "}
              {t("charWf.header.stepsDone")}
            </span>
            {isMonster && (
              <span className="char-badge branch">
                Monster vNext ·{" "}
                {MONSTER_ARCHETYPE_LABELS[state?.monster?.archetype || "quadruped"]}
              </span>
            )}
            {run?.branchFrom && (
              <button
                type="button"
                className="char-badge branch"
                title={t("charWf.header.switchParentTitle")}
                onClick={() => onSelectRun(run.branchFrom!.runId)}
              >
                <GitBranch size={12} />
                {t("charWf.header.branchedFrom", {
                  id: run.branchFrom.runId.slice(0, 8),
                })}
                {run.branchFrom.candidateId})
              </button>
            )}
            {state?.importedCharakit && (
              <span className="char-badge green">
                {t("charWf.header.migratedArchive", {
                  count: state.importedCharakit.fileCount,
                })}
              </span>
            )}
          </div>
          <p className="char-subtitle">
            {isMonster ? template.description : t("charWf.header.subtitle")}
          </p>
        </div>

        <div className="char-header-actions">
          {runs.length > 0 && (
            <select
              aria-label={t("charWf.header.switchRunAria")}
              className="char-run-select"
              value={run?.id || ""}
              onChange={(e) => onSelectRun(e.target.value)}
            >
              {runs.map((r) => (
                <option key={r.id} value={r.id}>
                  {resolveWorkflowTemplateId(r) === "monster_vnext"
                    ? "[Monster vNext] "
                    : ""}
                  {r.dagState?.characterName || t("charWf.header.title")} ·{" "}
                  {r.id.slice(0, 8)}
                  {r.branchFrom
                    ? t("charWf.header.branchTag", {
                        id: r.branchFrom.candidateId,
                      })
                    : ""}{" "}
                  (
                  {
                    (r.dag || []).filter(
                      (n) => n.status === "succeeded" && !n.stale,
                    ).length
                  }
                  {t("charWf.header.nodesCount", {
                    count: (r.dag || []).length,
                  })}
                </option>
              ))}
            </select>
          )}
          <button
            type="button"
            className="button small"
            onClick={() => {
              if (!showCreateModal) setNewTemplateId("character_whole");
              setShowCreateModal(!showCreateModal);
            }}
          >
            <Sparkles size={14} />
            {t("charWf.header.newCharBtn")}
          </button>
          {localCharakuru.length > 0 && (
            <button
              type="button"
              className="button small"
              disabled={busy}
              onClick={() =>
                handleImportCharakit(
                  localCharakuru[0].archivePath,
                  localCharakuru[0].name,
                )
              }
            >
              <FolderOpen size={14} />
              {t("charWf.header.importLocalCharakuru")}
            </button>
          )}
          <button
            type="button"
            className="button small"
            onClick={handleSyncToCodex}
          >
            <Copy size={14} />
            {t("charWf.header.codexCurrentStep")}
          </button>
          {run && (
            <button
              type="button"
              className="button small primary"
              disabled={busy}
              onClick={handleAutoAdvance}
            >
              <Play size={14} />
              {t("charWf.header.viewNextStep")}
            </button>
          )}
        </div>
      </div>

      {errorMsg && (
        <div className="char-alert error" role="alert">
          <AlertTriangle size={15} />
          <span>{errorMsg}</span>
        </div>
      )}

      {/* Create / Import Modal Drawer */}
      {showCreateModal && (
        <div className="char-drawer-card">
          <div className="char-drawer-head">
            <div className="char-drawer-head-left">
              <h3>{t("charWf.createPanel.title")}</h3>
              <div
                className="char-template-switcher"
                role="group"
                aria-label={t("charWf.createPanel.templateAria")}
              >
                <button
                  type="button"
                  className={`button small ${newTemplateId === "character_whole" ? "primary" : ""}`}
                  aria-pressed={newTemplateId === "character_whole"}
                  onClick={() => setNewTemplateId("character_whole")}
                >
                  {t("charWf.createPanel.tplCharacter")}
                </button>
                <button
                  type="button"
                  className={`button small ${newTemplateId === "monster_vnext" ? "primary" : ""}`}
                  aria-pressed={newTemplateId === "monster_vnext"}
                  onClick={() => setNewTemplateId("monster_vnext")}
                >
                  {t("charWf.createPanel.tplMonster")}
                </button>
              </div>
            </div>
            <button
              type="button"
              className="button small"
              onClick={() => setShowCreateModal(false)}
            >
              {t("charWf.createPanel.collapse")}
            </button>
          </div>
          {newTemplateId === "character_whole" ? (
            <div className="char-create-grid">
              <div className="char-create-col">
                <h4>{t("charWf.createPanel.charHeading")}</h4>
                <label className="field">
                  {t("charWf.createPanel.charNameLabel")}
                  <input
                    value={newCharName}
                    onChange={(e) => setNewCharName(e.target.value)}
                    placeholder={t("charWf.createPanel.charNamePlaceholder")}
                  />
                </label>
                <CharacterSourcePicker
                  projectId={s.project.id}
                  assets={imageAssets}
                  value={newCharImageRevId}
                  disabled={busy}
                  onChange={setNewCharImageRevId}
                  onUpload={(file) =>
                    uploadSourceImage(file, setNewCharImageRevId)
                  }
                />
                <label className="field">
                  {t("charWf.createPanel.styleSpecLabel")}
                  <textarea
                    rows={2}
                    value={newCharPrompt}
                    onChange={(e) => setNewCharPrompt(e.target.value)}
                  />
                </label>
                <button
                  type="button"
                  className="button small primary"
                  disabled={busy || !newCharImageRevId}
                  onClick={handleCreateRun}
                >
                  <Play size={14} />
                  {t("charWf.createPanel.createCharBtn")}
                </button>
              </div>
              <div className="char-create-col">
                <h4>{t("charWf.createPanel.charakitHeading")}</h4>
                {localCharakuru.map((item) => (
                  <div key={item.id} className="char-local-project-item">
                    <div>
                      <strong>{item.name}</strong>
                      <code className="mono">{item.archivePath}</code>
                      <small>
                        {item.hasVrm ? t("charWf.createPanel.hasVrm") : ""}
                        {item.hasBlend ? t("charWf.createPanel.hasBlend") : ""}
                      </small>
                    </div>
                    <button
                      type="button"
                      className="button small primary"
                      disabled={busy}
                      onClick={() =>
                        handleImportCharakit(item.archivePath, item.name)
                      }
                    >
                      {t("charWf.createPanel.importProjectBtn")}
                    </button>
                  </div>
                ))}
                <label className="field">
                  {t("charWf.createPanel.charakitPathLabel")}
                  <div style={{ display: "flex", gap: "8px" }}>
                    <input
                      value={customCharakitPath}
                      onChange={(e) => setCustomCharakitPath(e.target.value)}
                      placeholder="/path/to/project.charakit"
                    />
                    <button
                      type="button"
                      className="button small"
                      disabled={busy || !customCharakitPath.trim()}
                      onClick={() => handleImportCharakit(customCharakitPath)}
                    >
                      {t("charWf.createPanel.importArchiveBtn")}
                    </button>
                  </div>
                </label>
              </div>
            </div>
          ) : (
            <div className="char-create-grid">
              <div className="char-create-col">
                <h4>{t("charWf.createPanel.monsterHeading")}</h4>
                <label className="field">
                  {t("charWf.createPanel.monsterNameLabel")}
                  <input
                    aria-label={t("charWf.createPanel.monsterNameLabel")}
                    value={newMonsterName}
                    onChange={(e) => setNewMonsterName(e.target.value)}
                    placeholder={t("charWf.createPanel.monsterNamePlaceholder")}
                  />
                </label>
                <label className="field">
                  {t("charWf.createPanel.archetypeLabel")}
                  <select
                    aria-label={t("charWf.createPanel.archetypeAria")}
                    value={newMonsterArchetype}
                    disabled={busy}
                    onChange={(e) =>
                      setNewMonsterArchetype(e.target.value as MonsterArchetype)
                    }
                  >
                    {MONSTER_ARCHETYPE_OPTIONS.map((arch) => (
                      <option key={arch} value={arch}>
                        {MONSTER_ARCHETYPE_LABELS[arch]}
                      </option>
                    ))}
                  </select>
                </label>
                <label className="field">
                  {t("charWf.createPanel.staticGlbLabel")}
                  <select
                    aria-label={t("charWf.createPanel.staticGlbAria")}
                    value={newMonsterModelRevId}
                    disabled={busy}
                    onChange={(e) => setNewMonsterModelRevId(e.target.value)}
                  >
                    <option value="">
                      {t("charWf.createPanel.staticGlbPlaceholder")}
                    </option>
                    {modelAssets.map((asset) => (
                      <optgroup key={asset.id} label={asset.name}>
                        {asset.revisions.map((rev) => (
                          <option key={rev.id} value={rev.id}>
                            {asset.name} · v{rev.number}
                          </option>
                        ))}
                      </optgroup>
                    ))}
                  </select>
                </label>
                <label className="field">
                  {t("charWf.createPanel.uploadGlbLabel")}
                  <input
                    aria-label={t("charWf.createPanel.uploadGlbAria")}
                    type="file"
                    accept=".glb,.gltf,model/gltf-binary"
                    disabled={busy}
                    onChange={(e) => {
                      const file = e.target.files?.[0];
                      e.target.value = "";
                      if (file)
                        void uploadSourceImage(file, setNewMonsterModelRevId);
                    }}
                  />
                </label>
                <label className="field">
                  {t("charWf.createPanel.monsterSpecLabel")}
                  <textarea
                    rows={2}
                    value={newMonsterPrompt}
                    onChange={(e) => setNewMonsterPrompt(e.target.value)}
                  />
                </label>
                <button
                  type="button"
                  className="button small primary"
                  disabled={busy || !newMonsterModelRevId}
                  onClick={handleCreateMonsterRun}
                >
                  <Play size={14} />
                  {t("charWf.createPanel.createMonsterBtn")}
                </button>
              </div>
              <div className="char-create-col">
                <h4>{t("charWf.createPanel.monsterPreviewHeading")}</h4>
                <div className="monster-preview-stage">
                  {newMonsterModelRevId ? (
                    <RevisionModelViewer
                      projectId={s.project.id}
                      revisionId={newMonsterModelRevId}
                      name={
                        newMonsterName ||
                        t("charWf.createPanel.monsterPreviewFallback")
                      }
                    />
                  ) : (
                    <div className="char-slot-placeholder">
                      <Box size={24} />
                      <span>{t("charWf.createPanel.monsterPreviewEmpty")}</span>
                    </div>
                  )}
                </div>
                <p className="panel-hint">
                  {t("charWf.createPanel.monsterFlowSummary1")}
                  <strong>Gate 1</strong>
                  {t("charWf.createPanel.monsterFlowSummary2")}
                  <strong>Gate 2</strong>.
                </p>
              </div>
            </div>
          )}
        </div>
      )}

      {!run || !state ? (
        <div className="char-empty-hero">
          <Workflow size={40} />
          <h2>{t("charWf.empty.title")}</h2>
          <p>{t("charWf.empty.desc")}</p>
          <div
            style={{ display: "flex", gap: "12px", justifyContent: "center" }}
          >
            <button
              type="button"
              className="button primary"
              disabled={busy}
              onClick={() => setShowCreateModal(true)}
            >
              <Sparkles size={15} />
              {t("charWf.header.newCharBtn")}
            </button>
            {localCharakuru.length > 0 && (
              <button
                type="button"
                className="button"
                disabled={busy}
                onClick={() =>
                  handleImportCharakit(
                    localCharakuru[0].archivePath,
                    t("charWf.empty.charakuruDefaultName"),
                  )
                }
              >
                <FolderOpen size={15} />
                {t("charWf.empty.importCharakuruBtn", {
                  id: localCharakuru[0].id.slice(0, 8),
                })}
              </button>
            )}
          </div>
        </div>
      ) : (
        <>
          <section
            className="character-next-actions"
            aria-label={t("charWf.next.sectionAria")}
          >
            {isMonster ? (
              <div>
                <span className="character-guide-kicker">
                  {t("charWf.next.monsterKicker")}
                </span>
                <h2>
                  {state.monster?.sourceModelRevisionId
                    ? t("charWf.next.monsterTitleReady")
                    : t("charWf.next.monsterTitleInit")}
                </h2>
                <p>{t("charWf.next.monsterPipeline")}</p>
                {state.monster?.sourceModelRevisionId && (
                  <p>
                    {t("charWf.next.staticSourceLabel")}
                    <strong>
                      {revLookup.get(state.monster.sourceModelRevisionId)?.asset
                        .name || t("charWf.next.selectedGlbFallback")}
                    </strong>
                    {t("charWf.next.archetypePrefix")}
                    <strong>
                      {MONSTER_ARCHETYPE_LABELS[state.monster.archetype]}
                    </strong>
                  </p>
                )}
                <button
                  type="button"
                  className="button small"
                  onClick={() => focusNode("monster_intake")}
                >
                  {t("charWf.next.viewModelContractBtn")}
                </button>
              </div>
            ) : (
              <div>
                <span className="character-guide-kicker">
                  {t("charWf.next.charKicker")}
                </span>
                <h2>
                  {state.views.original.revisionId
                    ? t("charWf.next.charTitleReady")
                    : t("charWf.next.charTitleInit")}
                </h2>
                <p>{t("charWf.next.charPipeline")}</p>
                {state.views.original.revisionId && (
                  <p>
                    {t("charWf.next.currentArtLabel")}
                    <strong>
                      {revLookup.get(state.views.original.revisionId)?.asset
                        .name || t("charWf.next.selectedImgFallback")}
                    </strong>
                    {t("charWf.next.confirmArtSuffix")}
                  </p>
                )}
                <button
                  type="button"
                  className="button small"
                  onClick={openSourceDialog}
                >
                  {t("charWf.next.viewOrChangeArtBtn")}
                </button>
              </div>
            )}
            <div className="character-next-list">
              {dagNodes
                .filter((node) => {
                  const guidance = nodeGuidance(run, node.key);
                  return guidance.ready && !guidance.complete;
                })
                .slice(0, 3)
                .map((node) => (
                  <div key={node.key}>
                    <strong>{node.title}</strong>
                    <p>{nodeGuidance(run, node.key).reason}</p>
                    <button
                      type="button"
                      className="button small primary"
                      disabled={busy}
                      onClick={() =>
                        node.mode === "review"
                          ? focusNode(node.key)
                          : openNodeTask(node.key)
                      }
                    >
                      {node.mode === "review"
                        ? t("charWf.next.goReviewBtn")
                        : node.key === "source_illustration"
                          ? t("charWf.stepAction.pickArt")
                          : node.key === "monster_intake"
                            ? t("charWf.next.importMonsterBtn")
                            : t("charWf.next.codexMakeNode", {
                                title: node.title.replace("生成", ""),
                              })}
                    </button>
                  </div>
                ))}
              {!dagNodes.some((node) => {
                const guidance = nodeGuidance(run, node.key);
                return guidance.ready && !guidance.complete;
              }) && (
                <p>
                  {run.status === "succeeded"
                    ? t("charWf.next.doneBanner")
                    : t("charWf.next.runningBanner")}
                </p>
              )}
              <p className="panel-hint">{t("charWf.next.collabHint")}</p>
            </div>
          </section>
          <button
            type="button"
            className="button small character-flow-toggle"
            aria-expanded={showFlow}
            onClick={() => setShowFlow(!showFlow)}
          >
            {showFlow
              ? t("charWf.dag.toggleHide")
              : t("charWf.dag.toggleShow")}
          </button>
          {showFlow && (
            <>
              {/* Interactive DAG Graph + Node Inspector */}
              <div className="char-dag-board-wrap">
                <div className="char-dag-flow-canvas">
                  <div className="char-dag-board-toolbar">
                    <span>
                      <strong>{t("charWf.dag.title")}</strong> ·{" "}
                      {t("charWf.dag.subtitle")}
                    </span>
                    <div className="char-dag-legend">
                      <span>
                        <i className="dot succeeded" />{" "}
                        {t("charWf.dag.legendSucceeded")}
                      </span>
                      <span>
                        <i className="dot ready" />{" "}
                        {t("charWf.dag.legendReady")}
                      </span>
                      <span>
                        <i className="dot running" />{" "}
                        {t("charWf.dag.legendRunning")}
                      </span>
                      <span>
                        <i className="dot gate" /> {t("charWf.dag.legendGate")}
                      </span>
                      <span>
                        <i className="dot stale" />{" "}
                        {t("charWf.dag.legendStale")}
                      </span>
                    </div>
                  </div>
                  <ReactFlow
                    key={`${run.id}-${templateId}`}
                    nodes={flowNodes}
                    edges={flowEdges}
                    nodeTypes={dagNodeTypes}
                    fitView
                    minZoom={0.25}
                    maxZoom={1.5}
                    style={{ background: "var(--bg-surface)" }}
                    proOptions={{ hideAttribution: true }}
                    onNodeClick={(_e, node) => {
                      setSelectedNodeKey(node.id);
                      const found = dagNodes.find((d) => d.key === node.id);
                      if (found) setActiveStage(found.stageGroup);
                    }}
                  >
                    <Background gap={20} size={1} />
                    <Controls showInteractive={false} />
                  </ReactFlow>
                </div>

                {selectedDagNode && (
                  <div className="char-dag-node-inspector">
                    <div className="char-node-insp-head">
                      <div>
                        <span className="mono muted">
                          {selectedDagNode.key}
                        </span>
                        <h3>{selectedDagNode.title}</h3>
                      </div>
                      <span
                        className={`char-badge ${selectedDagNode.status === "succeeded" && !selectedDagNode.stale ? "green" : "accent"}`}
                      >
                        {selectedDagNode.stale
                          ? t("charWf.dag.staleAlert")
                          : statusLabelKeyMap[selectedDagNode.status]
                            ? t(statusLabelKeyMap[selectedDagNode.status])
                            : selectedDagNode.status}
                      </span>
                    </div>
                    <p className="char-node-desc">
                      {selectedDagNode.description}
                    </p>
                    <div className="char-node-kv">
                      <div>
                        <small>{t("charWf.dag.depsLabel")}</small>
                        <code className="mono">
                          {selectedDagNode.dependsOn.length
                            ? selectedDagNode.dependsOn.join(", ")
                            : t("charWf.dag.depsNone")}
                        </code>
                      </div>
                      <div>
                        <small>{t("charWf.dag.skillLabel")}</small>
                        <code className="mono">
                          {selectedDagNode.agentSkill ||
                            t("charWf.dag.skillManual")}
                        </code>
                      </div>
                      <div>
                        <small>{t("charWf.dag.ioLabel")}</small>
                        <code className="mono">
                          {t("charWf.dag.ioMeta", {
                            inputs: selectedDagNode.inputRevisionIds.length,
                          })}
                          {selectedDagNode.outputRevisionIds.length}
                        </code>
                      </div>
                    </div>
                    {selectedDagNode.metrics &&
                      Object.keys(selectedDagNode.metrics).length > 0 && (
                        <div className="char-node-kv">
                          {Object.entries(selectedDagNode.metrics).map(
                            ([mk, mv]) => (
                              <div key={mk}>
                                <small>{mk}</small>
                                <code className="mono">
                                  {formatMetricValue(
                                    mv,
                                    t("charWf.boolYes"),
                                    t("charWf.boolNo"),
                                  )}
                                </code>
                              </div>
                            ),
                          )}
                        </div>
                      )}
                    {selectedDagNode.lease && (
                      <div className="char-node-lease-box">
                        <strong>
                          {t("charWf.dag.leasePrefix", {
                            agent: selectedDagNode.lease.agentName,
                          })}
                          {selectedDagNode.lease.progress}%)
                        </strong>
                        <p>{selectedDagNode.lease.message}</p>
                      </div>
                    )}
                    <p className="character-node-guidance">
                      {nodeGuidance(run, selectedDagNode.key).reason}
                    </p>
                    {selectedDagNode.mode === "review" && (
                      <input
                        className="monster-gate-input"
                        value={gateComment}
                        onChange={(e) => setGateComment(e.target.value)}
                        placeholder={t("charWf.dag.reviewPlaceholder")}
                      />
                    )}
                    <div className="char-node-actions">
                      {selectedDagNode.mode !== "review" ? (
                        <button
                          type="button"
                          className="button small primary"
                          disabled={
                            busy || selectedDagNode.status === "running"
                          }
                          onClick={() => openNodeTask(selectedDagNode.key)}
                        >
                          <Cpu size={13} />
                          {nodeGuidance(run, selectedDagNode.key).blockedBy
                            .length
                            ? t("charWf.stepAction.goUpstream")
                            : selectedDagNode.key === "source_illustration"
                              ? t("charWf.stepAction.pickArt")
                              : selectedDagNode.key === "monster_intake"
                                ? t("charWf.next.viewModelContractBtn")
                                : t("charWf.dag.codexThisStep")}
                        </button>
                      ) : (
                        <>
                          <button
                            type="button"
                            className="button small primary"
                            disabled={
                              busy ||
                              !nodeGuidance(run, selectedDagNode.key).ready ||
                              nodeGuidance(run, selectedDagNode.key).complete
                            }
                            onClick={() =>
                              handleGateDecision(
                                selectedDagNode.key,
                                "accept",
                                t("charWf.dag.approveComment", {
                                  title: selectedDagNode.title,
                                }),
                                t("charWf.dag.approveToast", {
                                  title: selectedDagNode.title,
                                }),
                              )
                            }
                          >
                            <CheckCircle2 size={13} />
                            {t("charWf.dag.approveBtn")}
                          </button>
                          <button
                            type="button"
                            className="button small danger"
                            disabled={
                              busy ||
                              (!nodeGuidance(run, selectedDagNode.key).ready &&
                                !nodeGuidance(run, selectedDagNode.key)
                                  .complete)
                            }
                            onClick={() =>
                              handleGateDecision(
                                selectedDagNode.key,
                                "request_changes",
                                "",
                                t("charWf.dag.rejectToast", {
                                  title: selectedDagNode.title,
                                }),
                              )
                            }
                          >
                            <AlertTriangle size={13} />
                            {t("charWf.dag.rejectBtn")}
                          </button>
                        </>
                      )}
                    </div>
                  </div>
                )}
              </div>
            </>
          )}
          {/* Stage Navigation Tabs (dynamic per workflow template) */}
          <div className="char-stage-tabs" role="tablist">
            {stageTabs.map((tab) => {
              const stageNodes = dagNodes.filter(
                (n) => n.stageGroup === tab.key,
              );
              const doneCount = stageNodes.filter(
                (n) => n.status === "succeeded" && !n.stale,
              ).length;
              return (
                <button
                  key={tab.key}
                  type="button"
                  role="tab"
                  aria-selected={effectiveStage === tab.key}
                  className={`char-stage-tab ${effectiveStage === tab.key ? "active" : ""}`}
                  onClick={() => setActiveStage(tab.key)}
                >
                  <div className="char-stage-tab-top">
                    <strong>{tab.title}</strong>
                    <span className="mono">
                      {doneCount}/{stageNodes.length}
                    </span>
                  </div>
                  <small>{tab.subtitle}</small>
                </button>
              );
            })}
          </div>

          <section
            className="character-stage-guide"
            id="character-stage-guide"
            aria-label={t("charWf.stageGuide.aria")}
          >
            <h2>
              {stageTabs.find((tab) => tab.key === effectiveStage)?.title}
            </h2>
            <p>
              <strong>{t("charWf.stageGuide.todo")}</strong>
              {CHARACTER_STAGE_GUIDANCE[effectiveStage].task}
            </p>
            <p>
              <strong>{t("charWf.stageGuide.after")}</strong>
              {CHARACTER_STAGE_GUIDANCE[effectiveStage].after}
            </p>
            <ol className="character-stage-checklist">
              {dagNodes
                .filter((node) => node.stageGroup === effectiveStage)
                .map((node) => {
                  const guidance = nodeGuidance(run, node.key);
                  return (
                    <li
                      key={node.key}
                      ref={node.key === launchNodeKey ? guideRef : undefined}
                      data-workflow-node={node.key}
                      aria-current={
                        selectedNodeKey === node.key ? "step" : undefined
                      }
                      className={selectedNodeKey === node.key ? "current" : ""}
                    >
                      <span
                        className={`character-step-status ${guidance.complete ? "complete" : ""}`}
                      >
                        {guidance.complete ? (
                          <CheckCircle2 size={17} />
                        ) : guidance.running ? (
                          <RefreshCw size={17} />
                        ) : (
                          <span>
                            {node.mode === "review"
                              ? t("charWf.stageGuide.badgeReview")
                              : t("charWf.stageGuide.badgeMake")}
                          </span>
                        )}
                      </span>
                      <div>
                        <strong>{node.title}</strong>
                        <p>{guidance.reason}</p>
                      </div>
                      <button
                        type="button"
                        className="button small"
                        disabled={busy || guidance.running}
                        onClick={() =>
                          node.mode === "review" && guidance.ready
                            ? focusNode(node.key)
                            : openNodeTask(node.key)
                        }
                      >
                        {guidance.complete
                          ? t("charWf.stageGuide.btnAdjust")
                          : guidance.running
                            ? t("charWf.stageGuide.btnRunning")
                            : guidance.blockedBy.length
                              ? t("charWf.stepAction.goUpstream")
                              : node.mode === "review"
                                ? t("charWf.stageGuide.btnReview")
                                : node.key === "source_illustration"
                                  ? t("charWf.stageGuide.btnSelectOrGen")
                                  : node.key === "monster_intake"
                                    ? t("charWf.stageGuide.btnConfigModel")
                                    : t("charWf.stepAction.withCodex")}
                      </button>
                    </li>
                  );
                })}
            </ol>
          </section>

          {/* MONSTER VNEXT STAGE 1: Intake & Topology Contract */}
          {isMonster && effectiveStage === "monster_intake" && (
            <div className="char-workbench-panel">
              <div className="char-workbench-head">
                <div>
                  <h2>{t("charWf.m1.title")}</h2>
                  <p>{t("charWf.m1.desc")}</p>
                </div>
                <div className="char-workbench-controls">
                  {state.monster?.sourceModelRevisionId && (
                    <button
                      type="button"
                      className="button small"
                      onClick={() =>
                        triggerDownload(
                          s.project.id,
                          state.monster!.sourceModelRevisionId!,
                          0,
                        )
                      }
                    >
                      <Download size={14} />
                      {t("charWf.m1.downloadSource")}
                    </button>
                  )}
                  <button
                    type="button"
                    className="button small primary"
                    onClick={() => setActiveStage("monster_rig")}
                  >
                    <ChevronRight size={14} />
                    {t("charWf.m1.goStage2")}
                  </button>
                </div>
              </div>

              <div className="char-split-two">
                <div className="char-subpanel">
                  <h3>{t("charWf.m1.previewHeading")}</h3>
                  <div className="monster-preview-stage tall">
                    {state.monster?.sourceModelRevisionId ? (
                      <RevisionModelViewer
                        projectId={s.project.id}
                        revisionId={state.monster.sourceModelRevisionId}
                        name={t("charWf.m1.previewName", {
                          name: state.characterName,
                        })}
                      />
                    ) : (
                      <div className="char-slot-placeholder">
                        <Box size={28} />
                        <span>{t("charWf.m1.previewEmpty")}</span>
                      </div>
                    )}
                  </div>
                </div>

                <div className="char-subpanel">
                  <h3>{t("charWf.m1.configHeading")}</h3>
                  <div className="char-vrm-meta-form">
                    <label className="field">
                      {t("charWf.createPanel.archetypeLabel")}
                      <select
                        value={state.monster?.archetype || "quadruped"}
                        disabled={busy}
                        onChange={(e) =>
                          invokeAction(
                            "update-monster-config",
                            {
                              runId: run.id,
                              archetype: e.target.value,
                              expectedRevision: run.revision,
                            },
                            t("charWf.m1.toastArchetype"),
                          )
                        }
                      >
                        {MONSTER_ARCHETYPE_OPTIONS.map((arch) => (
                          <option key={arch} value={arch}>
                            {MONSTER_ARCHETYPE_LABELS[arch]}
                          </option>
                        ))}
                      </select>
                    </label>
                    <label className="field">
                      {t("charWf.m1.replaceGlbLabel")}
                      <select
                        value={state.monster?.sourceModelRevisionId || ""}
                        disabled={busy}
                        onChange={(e) => {
                          if (!e.target.value) return;
                          void invokeAction(
                            "update-monster-config",
                            {
                              runId: run.id,
                              sourceModelRevisionId: e.target.value,
                              expectedRevision: run.revision,
                            },
                            t("charWf.m1.toastModelUpdated"),
                          );
                        }}
                      >
                        <option value="">
                          {t("charWf.m1.selectGlbPlaceholder")}
                        </option>
                        {modelAssets.map((asset) => (
                          <optgroup key={asset.id} label={asset.name}>
                            {asset.revisions.map((rev) => (
                              <option key={rev.id} value={rev.id}>
                                {asset.name} · v{rev.number}
                              </option>
                            ))}
                          </optgroup>
                        ))}
                      </select>
                    </label>
                    <label className="field">
                      {t("charWf.m1.uploadNewGlbLabel")}
                      <input
                        type="file"
                        accept=".glb,.gltf,model/gltf-binary"
                        disabled={busy}
                        onChange={(e) => {
                          const file = e.target.files?.[0];
                          e.target.value = "";
                          if (!file) return;
                          void uploadSourceImage(file, (revId) => {
                            void invokeAction(
                              "update-monster-config",
                              {
                                runId: run.id,
                                sourceModelRevisionId: revId,
                                expectedRevision: run.revision,
                              },
                              t("charWf.m1.toastUploadedGlb"),
                            );
                          });
                        }}
                      />
                    </label>
                  </div>
                  <div className="char-node-kv">
                    <div>
                      <small>{t("charWf.m1.axesLabel")}</small>
                      <code className="mono">
                        {state.monster?.topologySpec?.forwardAxis || "+Z"} /{" "}
                        {state.monster?.topologySpec?.upAxis || "+Y"}
                      </code>
                    </div>
                    <div>
                      <small>{t("charWf.m1.revIdLabel")}</small>
                      <code className="mono">
                        {state.monster?.sourceModelRevisionId ||
                          t("charWf.m1.unbound")}
                      </code>
                    </div>
                  </div>
                </div>
              </div>
            </div>
          )}

          {/* MONSTER VNEXT STAGE 2: Rigging, Geodesic Skinning & Gate 1 */}
          {isMonster &&
            effectiveStage === "monster_rig" &&
            (() => {
              const rigNode = dagNodes.find(
                (n) => n.key === "monster_rig_skinning",
              );
              const gate1Node = dagNodes.find(
                (n) => n.key === "monster_rig_gate",
              );
              const gate1Guidance = nodeGuidance(run, "monster_rig_gate");
              const rigReviews = s.reviews.filter(
                (r) => r.runId === run.id && r.stepKey === "rig_gate",
              );
              const isGlbRev = (revId?: string) => {
                if (!revId) return false;
                const rev = s.assets
                  .flatMap((a) => a.revisions)
                  .find((r) => r.id === revId);
                return Boolean(
                  rev?.files.some((f) =>
                    /\.(glb|vrm)$/i.test(f.name || f.relativePath || ""),
                  ),
                );
              };
              const previewOptions = [
                isGlbRev(state.monster?.activePreviewRevisionId)
                  ? {
                      id: state.monster!.activePreviewRevisionId!,
                      label: t("charWf.m2.optRigPreview"),
                    }
                  : null,
                isGlbRev(state.monster?.rigRevisionId)
                  ? {
                      id: state.monster!.rigRevisionId!,
                      label: t("charWf.m2.optRigSkinned"),
                    }
                  : null,
                isGlbRev(state.monster?.hullRevisionId)
                  ? {
                      id: state.monster!.hullRevisionId!,
                      label: t("charWf.m2.optHull"),
                    }
                  : null,
                isGlbRev(state.monster?.sourceModelRevisionId)
                  ? {
                      id: state.monster!.sourceModelRevisionId!,
                      label: t("charWf.m2.optSource"),
                    }
                  : null,
              ]
                .filter((x): x is { id: string; label: string } => Boolean(x))
                .filter((x, i, arr) => arr.findIndex((y) => y.id === x.id) === i);
              const activePreview =
                (monsterPreviewRevId && isGlbRev(monsterPreviewRevId)
                  ? monsterPreviewRevId
                  : "") ||
                previewOptions[0]?.id ||
                "";
              return (
                <div className="char-workbench-panel">
                  <div className="char-workbench-head">
                    <div>
                      <h2>{t("charWf.m2.title")}</h2>
                      <p>{t("charWf.m2.desc")}</p>
                    </div>
                    <div className="char-workbench-controls">
                      <button
                        type="button"
                        className="button small"
                        disabled={
                          busy ||
                          !nodeGuidance(run, "monster_rig_skinning").ready
                        }
                        onClick={() => openNodeTask("monster_rig_skinning")}
                      >
                        <Bone size={14} />
                        {t("charWf.m2.runCodex")}
                      </button>
                      {state.monster?.rigRevisionId && (
                        <button
                          type="button"
                          className="button small"
                          onClick={() =>
                            triggerDownload(
                              s.project.id,
                              state.monster!.rigRevisionId!,
                              0,
                            )
                          }
                        >
                          <Download size={14} />
                          {t("charWf.m2.downloadRig")}
                        </button>
                      )}
                    </div>
                  </div>

                  <div className="char-split-two">
                    <div className="char-subpanel">
                      <div className="char-subpanel-head">
                        <h3>{t("charWf.m2.viewportHeading")}</h3>
                        <div className="monster-pill-bar">
                          {previewOptions.map((opt) => (
                            <button
                              key={opt.id}
                              type="button"
                              className={`button small ${activePreview === opt.id ? "primary" : ""}`}
                              onClick={() => setMonsterPreviewRevId(opt.id)}
                            >
                              {opt.label}
                            </button>
                          ))}
                        </div>
                      </div>
                      <div className="monster-preview-stage tall">
                        {activePreview ? (
                          <RevisionModelViewer
                            projectId={s.project.id}
                            revisionId={activePreview}
                            name={t("charWf.m2.viewportName", {
                              name: state.characterName,
                            })}
                          />
                        ) : (
                          <div className="char-slot-placeholder">
                            {emptyNode("monster_rig_skinning")}
                          </div>
                        )}
                      </div>
                    </div>

                    <div className="char-subpanel monster-gate-column">
                      <h3>{t("charWf.m2.metricsHeading")}</h3>
                      {rigNode?.metrics &&
                      Object.keys(rigNode.metrics).length > 0 ? (
                        <div className="monster-metrics-grid">
                          {Object.entries(rigNode.metrics).map(([k, v]) => (
                            <div key={k} className="monster-metric-card">
                              <small>{k}</small>
                              <strong className="mono">
                                {formatMetricValue(
                                  v,
                                  t("charWf.boolYes"),
                                  t("charWf.boolNo"),
                                )}
                              </strong>
                            </div>
                          ))}
                        </div>
                      ) : (
                        <p className="panel-hint">
                          {t("charWf.m2.metricsEmpty")}
                        </p>
                      )}

                      {state.monster?.removedParasiticBones &&
                        state.monster.removedParasiticBones.length > 0 && (
                          <div className="monster-parasitic-box">
                            <small>
                              {t("charWf.m2.parasiticBones", {
                                count:
                                  state.monster.removedParasiticBones.length,
                              })}
                            </small>
                            <div className="monster-tag-list">
                              {state.monster.removedParasiticBones.map((b) => (
                                <span key={b} className="char-badge">
                                  {b}
                                </span>
                              ))}
                            </div>
                          </div>
                        )}

                      <div className="monster-gate-card">
                        <div className="char-view-card-head">
                          <strong>
                            <ShieldCheck size={14} /> Gate 1 ·{" "}
                            {t("charWf.m2.gateTitle")}
                          </strong>
                          <span
                            className={`char-badge ${gate1Guidance.complete ? "green" : gate1Node?.stale ? "" : "accent"}`}
                          >
                            {gate1Guidance.complete
                              ? t("charWf.m2.gateApproved")
                              : gate1Node?.stale
                                ? t("charWf.m2.gateRejected")
                                : gate1Guidance.ready
                                  ? t("charWf.m2.gatePending")
                                  : t("charWf.m2.gateWaiting")}
                          </span>
                        </div>
                        <p className="panel-hint">{gate1Guidance.reason}</p>
                        <textarea
                          rows={2}
                          className="monster-gate-textarea"
                          value={gateComment}
                          onChange={(e) => setGateComment(e.target.value)}
                          placeholder={t("charWf.m2.gatePlaceholder")}
                        />
                        <div className="monster-gate-actions">
                          <button
                            type="button"
                            className="button small primary"
                            disabled={
                              busy ||
                              !gate1Guidance.ready ||
                              gate1Guidance.complete
                            }
                            onClick={() =>
                              handleGateDecision(
                                "monster_rig_gate",
                                "accept",
                                t("charWf.m2.gateApproveComment"),
                                t("charWf.m2.gateApproveToast"),
                              )
                            }
                          >
                            <Check size={14} />
                            {t("charWf.m2.gateApproveBtn")}
                          </button>
                          <button
                            type="button"
                            className="button small danger"
                            disabled={
                              busy ||
                              (!gate1Guidance.ready && !gate1Guidance.complete)
                            }
                            onClick={() =>
                              handleGateDecision(
                                "monster_rig_gate",
                                "request_changes",
                                "",
                                t("charWf.m2.gateRejectToast"),
                              )
                            }
                          >
                            <AlertTriangle size={14} />
                            {t("charWf.dag.rejectBtn")}
                          </button>
                        </div>
                        {rigReviews.length > 0 && (
                          <div className="monster-review-history">
                            <small>{t("charWf.m2.auditLog")}</small>
                            {rigReviews
                              .slice(-3)
                              .reverse()
                              .map((rev) => (
                                <div
                                  key={rev.id}
                                  className="monster-review-row"
                                >
                                  <span
                                    className={`char-badge ${rev.decision === "accept" ? "green" : ""}`}
                                  >
                                    {rev.decision === "accept"
                                      ? t("charWf.m2.decisionPass")
                                      : t("charWf.dag.rejectBtn")}
                                  </span>
                                  <span>{rev.comment}</span>
                                </div>
                              ))}
                          </div>
                        )}
                      </div>
                    </div>
                  </div>
                </div>
              );
            })()}

          {/* MONSTER VNEXT STAGE 3: Dual-Track Motion & Spatiotemporal Solve */}
          {isMonster &&
            effectiveStage === "monster_motion" &&
            (() => {
              const trackA = dagNodes.find(
                (n) => n.key === "monster_track_retarget",
              );
              const trackB = dagNodes.find(
                (n) => n.key === "monster_track_video_recon",
              );
              const solveNode = dagNodes.find(
                (n) => n.key === "monster_spatiotemporal_solve",
              );
              const isGlbRev = (revId?: string) => {
                if (!revId) return false;
                const rev = s.assets
                  .flatMap((a) => a.revisions)
                  .find((r) => r.id === revId);
                return Boolean(
                  rev?.files.some((f) =>
                    /\.(glb|vrm)$/i.test(f.name || f.relativePath || ""),
                  ),
                );
              };
              const motionCandidates = [
                isGlbRev(state.monster?.solvedMotionRevisionId)
                  ? {
                      id: state.monster!.solvedMotionRevisionId!,
                      label: t("charWf.m3.optSolved"),
                    }
                  : null,
                ...(state.monster?.retargetRevisionIds || [])
                  .filter((id) => isGlbRev(id))
                  .map((id, i) => ({
                    id,
                    label: t("charWf.m3.optTrackA", { index: i + 1 }),
                  })),
                ...(state.monster?.videoReconRevisionIds || [])
                  .filter((id) => isGlbRev(id))
                  .map((id, i) => ({
                    id,
                    label: t("charWf.m3.optTrackB", { index: i + 1 }),
                  })),
                isGlbRev(state.monster?.rigRevisionId)
                  ? {
                      id: state.monster!.rigRevisionId!,
                      label: t("charWf.m3.optRig"),
                    }
                  : null,
                isGlbRev(state.monster?.sourceModelRevisionId)
                  ? {
                      id: state.monster!.sourceModelRevisionId!,
                      label: t("charWf.m3.optSource"),
                    }
                  : null,
              ].filter((x): x is { id: string; label: string } => Boolean(x));
              const activePreview =
                (monsterPreviewRevId && isGlbRev(monsterPreviewRevId)
                  ? monsterPreviewRevId
                  : "") ||
                motionCandidates[0]?.id ||
                "";

              return (
                <div className="char-workbench-panel">
                  <div className="char-workbench-head">
                    <div>
                      <h2>{t("charWf.m3.title")}</h2>
                      <p>{t("charWf.m3.desc")}</p>
                    </div>
                    <div className="char-workbench-controls">
                      <button
                        type="button"
                        className="button small"
                        disabled={
                          busy ||
                          !nodeGuidance(run, "monster_track_retarget").ready
                        }
                        onClick={() => openNodeTask("monster_track_retarget")}
                      >
                        {t("charWf.m3.trackABtn")}
                      </button>
                      <button
                        type="button"
                        className="button small"
                        disabled={
                          busy ||
                          !nodeGuidance(run, "monster_track_video_recon").ready
                        }
                        onClick={() =>
                          openNodeTask("monster_track_video_recon")
                        }
                      >
                        {t("charWf.m3.trackBBtn")}
                      </button>
                      <button
                        type="button"
                        className="button small primary"
                        disabled={
                          busy ||
                          !nodeGuidance(run, "monster_spatiotemporal_solve")
                            .ready
                        }
                        onClick={() =>
                          openNodeTask("monster_spatiotemporal_solve")
                        }
                      >
                        <Cpu size={14} />
                        {t("charWf.m3.solverBtn")}
                      </button>
                    </div>
                  </div>

                  <div className="char-split-two">
                    {[
                      {
                        node: trackA,
                        key: "monster_track_retarget",
                        badge: t("charWf.m3.badgeA"),
                        revs: state.monster?.retargetRevisionIds || [],
                      },
                      {
                        node: trackB,
                        key: "monster_track_video_recon",
                        badge: t("charWf.m3.badgeB"),
                        revs: state.monster?.videoReconRevisionIds || [],
                      },
                    ].map(({ node, key, badge, revs }) => (
                      <div key={key} className="char-subpanel">
                        <div className="char-view-card-head">
                          <h3>
                            {badge} · {node?.title}
                          </h3>
                          <span
                            className={`char-badge ${node?.status === "succeeded" && !node.stale ? "green" : "accent"}`}
                          >
                            {node?.stale
                              ? t("charWf.staleBadge")
                              : statusLabelKeyMap[node?.status || "pending"]
                                ? t(statusLabelKeyMap[node?.status || "pending"])
                                : node?.status || "pending"}
                          </span>
                        </div>
                        <p className="panel-hint">{node?.description}</p>
                        {node?.metrics &&
                          Object.keys(node.metrics).length > 0 && (
                            <div className="monster-metrics-grid compact">
                              {Object.entries(node.metrics).map(([k, v]) => (
                                <div key={k} className="monster-metric-card">
                                  <small>{k}</small>
                                  <strong className="mono">
                                    {formatMetricValue(
                                      v,
                                      t("charWf.boolYes"),
                                      t("charWf.boolNo"),
                                    )}
                                  </strong>
                                </div>
                              ))}
                            </div>
                          )}
                        <div className="monster-tag-list">
                          {revs.length > 0 ? (
                            revs.map((rid, idx) => (
                              <button
                                key={rid}
                                type="button"
                                className={`button small ${activePreview === rid ? "primary" : ""}`}
                                onClick={() => setMonsterPreviewRevId(rid)}
                              >
                                <Eye size={12} />
                                {t("charWf.m3.previewArtifact", {
                                  index: idx + 1,
                                })}
                              </button>
                            ))
                          ) : (
                            <span className="panel-hint">
                              {nodeGuidance(run, key).reason}
                            </span>
                          )}
                          {node && node.status !== "skipped" && (
                            <button
                              type="button"
                              className="button small"
                              disabled={
                                busy ||
                                (key === "monster_track_retarget"
                                  ? trackB?.status === "skipped"
                                  : trackA?.status === "skipped")
                              }
                              onClick={() =>
                                invokeAction(
                                  "skip-node",
                                  {
                                    runId: run.id,
                                    nodeKey: key,
                                    reason: t("charWf.m3.skipReason", {
                                      badge,
                                    }),
                                    expectedRevision: run.revision,
                                  },
                                  t("charWf.m3.skipToast", { badge }),
                                )
                              }
                            >
                              {t("charWf.m3.skipBtn")}
                            </button>
                          )}
                        </div>
                      </div>
                    ))}
                  </div>

                  <div className="char-split-two">
                    <div className="char-subpanel">
                      <div className="char-subpanel-head">
                        <h3>{t("charWf.m3.viewportHeading")}</h3>
                        <div className="monster-pill-bar">
                          {motionCandidates.slice(0, 4).map((opt) => (
                            <button
                              key={opt.id}
                              type="button"
                              className={`button small ${activePreview === opt.id ? "primary" : ""}`}
                              onClick={() => setMonsterPreviewRevId(opt.id)}
                            >
                              {opt.label}
                            </button>
                          ))}
                        </div>
                      </div>
                      <div className="monster-preview-stage tall">
                        {activePreview ? (
                          <RevisionModelViewer
                            projectId={s.project.id}
                            revisionId={activePreview}
                            name={t("charWf.m3.viewportName", {
                              name: state.characterName,
                            })}
                          />
                        ) : (
                          <div className="char-slot-placeholder">
                            {emptyNode("monster_spatiotemporal_solve")}
                          </div>
                        )}
                      </div>
                    </div>

                    <div className="char-subpanel">
                      <div className="char-view-card-head">
                        <h3>{t("charWf.m3.solverHeading")}</h3>
                        <span
                          className={`char-badge ${solveNode?.status === "succeeded" && !solveNode.stale ? "green" : "accent"}`}
                        >
                          {solveNode?.stale
                            ? t("charWf.staleBadge")
                            : statusLabelKeyMap[solveNode?.status || "pending"]
                              ? t(
                                  statusLabelKeyMap[
                                    solveNode?.status || "pending"
                                  ],
                                )
                              : solveNode?.status || "pending"}
                        </span>
                      </div>
                      <p className="panel-hint">{t("charWf.m3.solverDesc")}</p>
                      {solveNode?.metrics &&
                      Object.keys(solveNode.metrics).length > 0 ? (
                        <div className="monster-metrics-grid">
                          {Object.entries(solveNode.metrics).map(([k, v]) => (
                            <div key={k} className="monster-metric-card">
                              <small>{k}</small>
                              <strong className="mono">
                                {formatMetricValue(
                                  v,
                                  t("charWf.boolYes"),
                                  t("charWf.boolNo"),
                                )}
                              </strong>
                            </div>
                          ))}
                        </div>
                      ) : (
                        <p className="panel-hint">
                          {nodeGuidance(run, "monster_spatiotemporal_solve").reason}
                        </p>
                      )}
                      {state.monster?.solvedMotionRevisionId && (
                        <button
                          type="button"
                          className="button small"
                          onClick={() =>
                            triggerDownload(
                              s.project.id,
                              state.monster!.solvedMotionRevisionId!,
                              0,
                            )
                          }
                        >
                          <Download size={14} />
                          {t("charWf.m3.downloadSolved")}
                        </button>
                      )}
                    </div>
                  </div>
                </div>
              );
            })()}

          {/* MONSTER VNEXT STAGE 4: 10-Gate Hard Audit & Gate 2 Final Delivery */}
          {isMonster &&
            effectiveStage === "monster_delivery" &&
            (() => {
              const auditNode = dagNodes.find(
                (n) => n.key === "monster_10gate_audit",
              );
              const gate2Node = dagNodes.find(
                (n) => n.key === "monster_delivery_gate",
              );
              const gate2Guidance = nodeGuidance(run, "monster_delivery_gate");
              const summary = state.monster?.gate10Summary;
              const deliveryReviews = s.reviews.filter(
                (r) => r.runId === run.id && r.stepKey === "delivery",
              );
              const finalRevId =
                state.monster?.bakedGlbRevisionId ||
                state.monster?.solvedMotionRevisionId ||
                state.monster?.rigRevisionId;

              return (
                <div className="char-workbench-panel">
                  <div className="char-workbench-head">
                    <div>
                      <h2>{t("charWf.m4.title")}</h2>
                      <p>{t("charWf.m4.desc")}</p>
                    </div>
                    <div className="char-workbench-controls">
                      <button
                        type="button"
                        className="button small"
                        disabled={
                          busy ||
                          !nodeGuidance(run, "monster_10gate_audit").ready
                        }
                        onClick={() => openNodeTask("monster_10gate_audit")}
                      >
                        <ShieldCheck size={14} />
                        {t("charWf.m4.runAuditBtn")}
                      </button>
                      {state.monster?.bakedGlbRevisionId && (
                        <button
                          type="button"
                          className="button small"
                          onClick={() =>
                            triggerDownload(
                              s.project.id,
                              state.monster!.bakedGlbRevisionId!,
                              0,
                            )
                          }
                        >
                          <Download size={14} />
                          {t("charWf.m4.downloadBaked")}
                        </button>
                      )}
                      {state.monster?.bakedGlbRevisionId && (
                        <button
                          type="button"
                          className="button small"
                          disabled={busy}
                          onClick={handleExportMonsterBundle}
                        >
                          <PackageCheck size={14} />
                          {t("charWf.m4.exportManifest")}
                        </button>
                      )}
                    </div>
                  </div>

                  <div className="char-split-two">
                    <div className="char-subpanel">
                      <h3>{t("charWf.m4.viewportHeading")}</h3>
                      <div className="monster-preview-stage tall">
                        {finalRevId ? (
                          <RevisionModelViewer
                            projectId={s.project.id}
                            revisionId={finalRevId}
                            name={t("charWf.m4.viewportName", {
                              name: state.characterName,
                            })}
                          />
                        ) : (
                          <div className="char-slot-placeholder">
                            {emptyNode("monster_10gate_audit")}
                          </div>
                        )}
                      </div>
                    </div>

                    <div className="char-subpanel monster-gate-column">
                      <div className="char-view-card-head">
                        <h3>{t("charWf.m4.auditHeading")}</h3>
                        <span
                          className={`char-badge ${summary?.allPassed ? "green" : summary ? "" : "accent"}`}
                        >
                          {summary
                            ? t("charWf.m4.passedCount", {
                                passed: summary.passed,
                                total: summary.total,
                              })
                            : statusLabelKeyMap[auditNode?.status || "pending"]
                              ? t(
                                  statusLabelKeyMap[
                                    auditNode?.status || "pending"
                                  ],
                                )
                              : auditNode?.status || "pending"}
                        </span>
                      </div>

                      {summary ? (
                        <>
                          <div className="monster-metrics-grid compact">
                            {summary.maxStretchRatio !== undefined && (
                              <div className="monster-metric-card">
                                <small>{t("charWf.m4.metricStretch")}</small>
                                <strong className="mono">
                                  {summary.maxStretchRatio}
                                </strong>
                              </div>
                            )}
                            {summary.minGroundClearanceMm !== undefined && (
                              <div className="monster-metric-card">
                                <small>{t("charWf.m4.metricGround")}</small>
                                <strong className="mono">
                                  {summary.minGroundClearanceMm} mm
                                </strong>
                              </div>
                            )}
                            {summary.loopClosureErrorMm !== undefined && (
                              <div className="monster-metric-card">
                                <small>{t("charWf.m4.metricLoop")}</small>
                                <strong className="mono">
                                  {summary.loopClosureErrorMm} mm
                                </strong>
                              </div>
                            )}
                            {summary.childTranslationTracks !== undefined && (
                              <div className="monster-metric-card">
                                <small>{t("charWf.m4.metricChildTrans")}</small>
                                <strong className="mono">
                                  {summary.childTranslationTracks}
                                </strong>
                              </div>
                            )}
                            {summary.childScaleTracks !== undefined && (
                              <div className="monster-metric-card">
                                <small>{t("charWf.m4.metricChildScale")}</small>
                                <strong className="mono">
                                  {summary.childScaleTracks}
                                </strong>
                              </div>
                            )}
                            {summary.interpenetrationPairs !== undefined && (
                              <div className="monster-metric-card">
                                <small>{t("charWf.m4.metricPenetration")}</small>
                                <strong className="mono">
                                  {summary.interpenetrationPairs}
                                </strong>
                              </div>
                            )}
                          </div>
                          {summary.items && summary.items.length > 0 && (
                            <div className="char-component-table-wrap">
                              <table className="char-table">
                                <thead>
                                  <tr>
                                    <th>{t("charWf.m4.colId")}</th>
                                    <th>{t("charWf.m4.colCheck")}</th>
                                    <th>{t("charWf.m4.colMeasured")}</th>
                                    <th>{t("charWf.m4.colThreshold")}</th>
                                    <th>{t("charWf.m4.colStatus")}</th>
                                  </tr>
                                </thead>
                                <tbody>
                                  {summary.items.map((item) => (
                                    <tr key={item.id}>
                                      <td className="mono">{item.id}</td>
                                      <td>{item.label}</td>
                                      <td className="mono">
                                        {item.value ?? "-"}
                                      </td>
                                      <td className="mono">
                                        {item.threshold ?? "-"}
                                      </td>
                                      <td>
                                        <span
                                          className={`char-badge ${item.passed ? "green" : ""}`}
                                        >
                                          {item.passed ? "PASS" : "FAIL"}
                                        </span>
                                      </td>
                                    </tr>
                                  ))}
                                </tbody>
                              </table>
                            </div>
                          )}
                        </>
                      ) : auditNode?.metrics &&
                        Object.keys(auditNode.metrics).length > 0 ? (
                        <div className="monster-metrics-grid">
                          {Object.entries(auditNode.metrics).map(([k, v]) => (
                            <div key={k} className="monster-metric-card">
                              <small>{k}</small>
                              <strong className="mono">
                                {formatMetricValue(
                                  v,
                                  t("charWf.boolYes"),
                                  t("charWf.boolNo"),
                                )}
                              </strong>
                            </div>
                          ))}
                        </div>
                      ) : (
                        <p className="panel-hint">
                          {nodeGuidance(run, "monster_10gate_audit").reason}
                        </p>
                      )}

                      <div className="monster-gate-card">
                        <div className="char-view-card-head">
                          <strong>
                            <PackageCheck size={14} /> Gate 2 ·{" "}
                            {t("charWf.m4.gateTitle")}
                          </strong>
                          <span
                            className={`char-badge ${gate2Guidance.complete ? "green" : gate2Node?.stale ? "" : "accent"}`}
                          >
                            {gate2Guidance.complete
                              ? t("charWf.m4.gateReleased")
                              : gate2Node?.stale
                                ? t("charWf.m2.gateRejected")
                                : gate2Guidance.ready
                                  ? t("charWf.m4.gatePending")
                                  : t("charWf.m4.gateWaiting")}
                          </span>
                        </div>
                        <p className="panel-hint">{gate2Guidance.reason}</p>
                        <textarea
                          rows={2}
                          className="monster-gate-textarea"
                          value={gateComment}
                          onChange={(e) => setGateComment(e.target.value)}
                          placeholder={t("charWf.m4.gatePlaceholder")}
                        />
                        <div className="monster-gate-actions">
                          <button
                            type="button"
                            className="button small primary"
                            disabled={
                              busy ||
                              !gate2Guidance.ready ||
                              gate2Guidance.complete
                            }
                            onClick={() =>
                              handleGateDecision(
                                "monster_delivery_gate",
                                "accept",
                                t("charWf.m4.gateApproveComment"),
                                t("charWf.m4.gateApproveToast"),
                              )
                            }
                          >
                            <CheckCircle2 size={14} />
                            {t("charWf.m4.gateApproveBtn")}
                          </button>
                          <button
                            type="button"
                            className="button small danger"
                            disabled={
                              busy ||
                              (!gate2Guidance.ready && !gate2Guidance.complete)
                            }
                            onClick={() =>
                              handleGateDecision(
                                "monster_delivery_gate",
                                "request_changes",
                                "",
                                t("charWf.m4.gateRejectToast"),
                              )
                            }
                          >
                            <AlertTriangle size={14} />
                            {t("charWf.dag.rejectBtn")}
                          </button>
                        </div>
                        {deliveryReviews.length > 0 && (
                          <div className="monster-review-history">
                            <small>{t("charWf.m4.releaseLog")}</small>
                            {deliveryReviews
                              .slice(-3)
                              .reverse()
                              .map((rev) => (
                                <div
                                  key={rev.id}
                                  className="monster-review-row"
                                >
                                  <span
                                    className={`char-badge ${rev.decision === "accept" ? "green" : ""}`}
                                  >
                                    {rev.decision === "accept"
                                      ? t("charWf.m4.decisionRelease")
                                      : t("charWf.dag.rejectBtn")}
                                  </span>
                                  <span>{rev.comment}</span>
                                </div>
                              ))}
                          </div>
                        )}
                      </div>
                    </div>
                  </div>
                </div>
              );
            })()}

          {/* STAGE 1: Reference & 8-View + 3 Balance Views */}
          {!isMonster && effectiveStage === "reference" && (
            <div className="char-workbench-panel">
              <div className="char-workbench-head">
                <div>
                  <h2>{t("charWf.c1.title")}</h2>
                  <p>{t("charWf.c1.desc")}</p>
                </div>
                <div className="char-workbench-controls">
                  <label className="char-toggle">
                    <input
                      type="checkbox"
                      checked={state.placement.showHorizontalGuides}
                      onChange={(e) =>
                        invokeAction("update-placement", {
                          runId: run.id,
                          showHorizontalGuides: e.target.checked,
                        })
                      }
                    />
                    {t("charWf.c1.showGuides")}
                  </label>
                  <button
                    type="button"
                    className="button small"
                    disabled={
                      busy || !nodeGuidance(run, "head_multiview").ready
                    }
                    onClick={() =>
                      invokeAction(
                        "advance-node",
                        { runId: run.id, nodeKey: "head_multiview" },
                        t("charWf.c1.toastHead"),
                      )
                    }
                  >
                    {t("charWf.c1.btnHead")}
                  </button>
                  <button
                    type="button"
                    className="button small"
                    disabled={
                      busy || !nodeGuidance(run, "body_multiview").ready
                    }
                    onClick={() =>
                      invokeAction(
                        "advance-node",
                        { runId: run.id, nodeKey: "body_multiview" },
                        t("charWf.c1.toastBody"),
                      )
                    }
                  >
                    {t("charWf.c1.btnBody")}
                  </button>
                  <button
                    type="button"
                    className="button small primary"
                    disabled={
                      busy ||
                      !nodeGuidance(run, "images_gate").ready ||
                      nodeGuidance(run, "images_gate").complete
                    }
                    onClick={() =>
                      invokeAction(
                        "decide-gate",
                        {
                          runId: run.id,
                          nodeKey: "images_gate",
                          decision: "accept",
                          comment: t("charWf.c1.approveComment"),
                        },
                        t("charWf.c1.approveToast"),
                      )
                    }
                  >
                    <Check size={14} />
                    {t("charWf.c1.approveBtn")}
                  </button>
                </div>
              </div>

              <div className="char-views-section">
                <h3>{t("charWf.c1.balanceHeading")}</h3>
                <div className="char-views-grid four">
                  {(
                    [
                      "original",
                      "balance_front",
                      "balance_left",
                      "balance_back",
                    ] as MultiviewSlotKey[]
                  ).map((slotKey) => {
                    const slot = state.views[slotKey];
                    return (
                      <div key={slotKey} className="char-view-card">
                        <div className="char-view-card-head">
                          <strong>{slot.label}</strong>
                          <span className="mono">{slot.resolution}</span>
                        </div>
                        <RevisionImageThumb
                          projectId={s.project.id}
                          revisionId={slot.revisionId}
                          emptyState={emptyNode(viewNodeKey(slotKey), slotKey)}
                          alt={slot.label}
                          showGuides={state.placement.showHorizontalGuides}
                        />
                        {slotKey === "original" ? (
                          <div className="char-source-actions">
                            <button
                              type="button"
                              className="button small"
                              disabled={busy}
                              onClick={openSourceDialog}
                            >
                              {slot.revisionId
                                ? t("charWf.c1.replaceArt")
                                : t("charWf.stepAction.pickArt")}
                            </button>
                          </div>
                        ) : slot.revisionId ? (
                          <div className="char-view-card-foot">
                            <input
                              value={slotEditPrompts[slotKey] || ""}
                              onChange={(e) =>
                                setSlotEditPrompts({
                                  ...slotEditPrompts,
                                  [slotKey]: e.target.value,
                                })
                              }
                              placeholder={t("charWf.c1.slotPromptPlaceholder")}
                            />
                            <button
                              type="button"
                              className="button small"
                              disabled={busy}
                              onClick={() =>
                                invokeAction(
                                  "edit-view",
                                  {
                                    runId: run.id,
                                    slotKey,
                                    editPrompt:
                                      slotEditPrompts[slotKey] ||
                                      t("charWf.c1.slotDefaultPrompt"),
                                  },
                                  t("charWf.c1.slotUpdatedToast", {
                                    label: slot.label,
                                  }),
                                )
                              }
                            >
                              {t("charWf.c1.adjustViewBtn")}
                            </button>
                          </div>
                        ) : null}
                      </div>
                    );
                  })}
                </div>

                <h3>{t("charWf.c1.headHeading")}</h3>
                <div className="char-views-grid four">
                  {(
                    [
                      "head_front",
                      "head_left",
                      "head_right",
                      "head_back",
                    ] as MultiviewSlotKey[]
                  ).map((slotKey) => {
                    const slot = state.views[slotKey];
                    return (
                      <div key={slotKey} className="char-view-card">
                        <div className="char-view-card-head">
                          <strong>{slot.label}</strong>
                          <span className="mono">{slot.resolution}</span>
                        </div>
                        <RevisionImageThumb
                          projectId={s.project.id}
                          revisionId={slot.revisionId}
                          emptyState={emptyNode(viewNodeKey(slotKey), slotKey)}
                          alt={slot.label}
                          showGuides={state.placement.showHorizontalGuides}
                        />
                        {slot.revisionId && (
                          <div className="char-view-card-foot">
                            <input
                              value={slotEditPrompts[slotKey] || ""}
                              onChange={(e) =>
                                setSlotEditPrompts({
                                  ...slotEditPrompts,
                                  [slotKey]: e.target.value,
                                })
                              }
                              placeholder={t("charWf.c1.headPromptPlaceholder")}
                            />
                            <button
                              type="button"
                              className="button small"
                              disabled={busy}
                              onClick={() =>
                                invokeAction(
                                  "edit-view",
                                  {
                                    runId: run.id,
                                    slotKey,
                                    editPrompt:
                                      slotEditPrompts[slotKey] ||
                                      t("charWf.c1.headDefaultPrompt"),
                                  },
                                  t("charWf.c1.headUpdatedToast", {
                                    label: slot.label,
                                  }),
                                )
                              }
                            >
                              {t("charWf.c1.adjustAngleBtn")}
                            </button>
                          </div>
                        )}
                      </div>
                    );
                  })}
                </div>

                <h3>{t("charWf.c1.bodyHeading")}</h3>
                <div className="char-views-grid four">
                  {(
                    [
                      "body_front",
                      "body_left",
                      "body_right",
                      "body_back",
                    ] as MultiviewSlotKey[]
                  ).map((slotKey) => {
                    const slot = state.views[slotKey];
                    return (
                      <div key={slotKey} className="char-view-card">
                        <div className="char-view-card-head">
                          <strong>{slot.label}</strong>
                          <span className="mono">{slot.resolution}</span>
                        </div>
                        <RevisionImageThumb
                          projectId={s.project.id}
                          revisionId={slot.revisionId}
                          emptyState={emptyNode(viewNodeKey(slotKey), slotKey)}
                          alt={slot.label}
                          showGuides={state.placement.showHorizontalGuides}
                        />
                        {slot.revisionId && (
                          <div className="char-view-card-foot">
                            <input
                              value={slotEditPrompts[slotKey] || ""}
                              onChange={(e) =>
                                setSlotEditPrompts({
                                  ...slotEditPrompts,
                                  [slotKey]: e.target.value,
                                })
                              }
                              placeholder={t("charWf.c1.bodyPromptPlaceholder")}
                            />
                            <button
                              type="button"
                              className="button small"
                              disabled={busy}
                              onClick={() =>
                                invokeAction(
                                  "edit-view",
                                  {
                                    runId: run.id,
                                    slotKey,
                                    editPrompt:
                                      slotEditPrompts[slotKey] ||
                                      t("charWf.c1.bodyDefaultPrompt"),
                                  },
                                  t("charWf.c1.bodyUpdatedToast", {
                                    label: slot.label,
                                  }),
                                )
                              }
                            >
                              {t("charWf.c1.adjustAngleBtn")}
                            </button>
                          </div>
                        )}
                      </div>
                    );
                  })}
                </div>
              </div>
            </div>
          )}

          {/* STAGE 2: Head ×4 & Body ×4 Candidates */}
          {!isMonster && effectiveStage === "candidate" && (
            <div className="char-workbench-panel">
              <div className="char-workbench-head">
                <div>
                  <h2>{t("charWf.c2.title")}</h2>
                  <p>{t("charWf.c2.desc")}</p>
                </div>
                <div className="char-workbench-controls">
                  <button
                    type="button"
                    className="button small"
                    disabled={
                      busy || !nodeGuidance(run, "head_candidates").ready
                    }
                    onClick={() =>
                      invokeAction(
                        "advance-node",
                        { runId: run.id, nodeKey: "head_candidates" },
                        t("charWf.c2.toastHead"),
                      )
                    }
                  >
                    {t("charWf.c2.btnHead")}
                  </button>
                  <button
                    type="button"
                    className="button small"
                    disabled={
                      busy || !nodeGuidance(run, "body_candidates").ready
                    }
                    onClick={() =>
                      invokeAction(
                        "advance-node",
                        { runId: run.id, nodeKey: "body_candidates" },
                        t("charWf.c2.toastBody"),
                      )
                    }
                  >
                    {t("charWf.c2.btnBody")}
                  </button>
                  <button
                    type="button"
                    className="button small primary"
                    disabled={
                      busy ||
                      !nodeGuidance(run, "candidates_gate").ready ||
                      nodeGuidance(run, "candidates_gate").complete ||
                      !state.selectedHeadCandidateId ||
                      !state.selectedBodyCandidateId
                    }
                    onClick={() =>
                      invokeAction(
                        "decide-gate",
                        {
                          runId: run.id,
                          nodeKey: "candidates_gate",
                          decision: "accept",
                          comment: t("charWf.c2.approveComment", {
                            head: state.selectedHeadCandidateId || "",
                            body: state.selectedBodyCandidateId || "",
                          }),
                        },
                        t("charWf.c2.approveToast"),
                      )
                    }
                  >
                    <Check size={14} />
                    {t("charWf.c2.approveBtn")}
                  </button>
                </div>
              </div>

              <h3>
                {t("charWf.c2.headHeading")}
                {state.selectedHeadCandidateId || t("charWf.c2.unselected")}
              </h3>
              <div className="char-candidates-grid">
                {state.headCandidates.map((cand) => {
                  const isSelected = state.selectedHeadCandidateId === cand.id;
                  return (
                    <div
                      key={cand.id}
                      className={`char-candidate-card ${isSelected ? "selected" : ""}`}
                    >
                      <div className="char-view-card-head">
                        <strong>{cand.label}</strong>
                        <span
                          className={`char-badge ${isSelected ? "green" : ""}`}
                        >
                          {isSelected ? t("charWf.c2.selectedBadge") : cand.status}
                        </span>
                      </div>
                      <div className="char-candidate-preview">
                        {cand.revisionId ? (
                          <RevisionModelViewer
                            projectId={s.project.id}
                            revisionId={cand.revisionId}
                            name={cand.label}
                          />
                        ) : (
                          <RevisionImageThumb
                            projectId={s.project.id}
                            alt={cand.label}
                            emptyState={emptyNode("head_candidates")}
                          />
                        )}
                        {cand.revisionId && (
                          <div className="char-candidate-overlay-stats">
                            <span>
                              {t("charWf.c2.verticesLabel")}
                              {cand.vertices?.toLocaleString() ||
                                t("charWf.c2.uncounted")}
                            </span>
                            <span>
                              {t("charWf.c2.facesLabel")}
                              {cand.faces?.toLocaleString() ||
                                t("charWf.c2.uncounted")}
                            </span>
                          </div>
                        )}
                      </div>
                      <p className="char-cand-summary">
                        {cand.summary ||
                          cand.topologyGrade ||
                          t("charWf.c2.headEmpty")}
                      </p>
                      <div className="char-cand-actions">
                        <button
                          type="button"
                          className={`button small ${isSelected ? "primary" : ""}`}
                          disabled={busy || isSelected || !cand.revisionId}
                          onClick={() => handleSelectCandidate("head", cand.id)}
                        >
                          {isSelected
                            ? t("charWf.c2.headSelectedBtn")
                            : t("charWf.c2.headSelectBtn")}
                        </button>
                        {cand.revisionId && (
                          <button
                            type="button"
                            className="button small"
                            onClick={() =>
                              triggerDownload(s.project.id, cand.revisionId!, 0)
                            }
                          >
                            <Download size={13} />
                          </button>
                        )}
                      </div>
                    </div>
                  );
                })}
              </div>

              <h3>
                {t("charWf.c2.bodyHeading")}
                {state.selectedBodyCandidateId || t("charWf.c2.unselected")}
              </h3>
              <div className="char-candidates-grid">
                {state.bodyCandidates.map((cand) => {
                  const isSelected = state.selectedBodyCandidateId === cand.id;
                  return (
                    <div
                      key={cand.id}
                      className={`char-candidate-card ${isSelected ? "selected" : ""}`}
                    >
                      <div className="char-view-card-head">
                        <strong>{cand.label}</strong>
                        <span
                          className={`char-badge ${isSelected ? "green" : ""}`}
                        >
                          {isSelected ? t("charWf.c2.selectedBadge") : cand.status}
                        </span>
                      </div>
                      <div className="char-candidate-preview">
                        {cand.revisionId ? (
                          <RevisionModelViewer
                            projectId={s.project.id}
                            revisionId={cand.revisionId}
                            name={cand.label}
                          />
                        ) : (
                          <RevisionImageThumb
                            projectId={s.project.id}
                            alt={cand.label}
                            emptyState={emptyNode("body_candidates")}
                          />
                        )}
                        {cand.revisionId && (
                          <div className="char-candidate-overlay-stats">
                            <span>
                              {t("charWf.c2.verticesLabel")}
                              {cand.vertices?.toLocaleString() ||
                                t("charWf.c2.uncounted")}
                            </span>
                            <span>
                              {t("charWf.c2.facesLabel")}
                              {cand.faces?.toLocaleString() ||
                                t("charWf.c2.uncounted")}
                            </span>
                          </div>
                        )}
                      </div>
                      <p className="char-cand-summary">
                        {cand.summary ||
                          cand.topologyGrade ||
                          t("charWf.c2.bodyEmpty")}
                      </p>
                      <div className="char-cand-actions">
                        <button
                          type="button"
                          className={`button small ${isSelected ? "primary" : ""}`}
                          disabled={busy || isSelected || !cand.revisionId}
                          onClick={() => handleSelectCandidate("body", cand.id)}
                        >
                          {isSelected
                            ? t("charWf.c2.bodySelectedBtn")
                            : t("charWf.c2.bodySelectBtn")}
                        </button>
                        {cand.revisionId && (
                          <button
                            type="button"
                            className="button small"
                            onClick={() =>
                              triggerDownload(s.project.id, cand.revisionId!, 0)
                            }
                          >
                            <Download size={13} />
                          </button>
                        )}
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          )}

          {/* STAGE 3: Mesh Segmentation, 5 Texture Groups & Independent Spring Groups */}
          {!isMonster && effectiveStage === "texture" && (
            <div className="char-workbench-panel">
              <div className="char-workbench-head">
                <div>
                  <h2>{t("charWf.c3.title")}</h2>
                  <p>
                    {t("charWf.c3.desc1", {
                      count: state.segmentation.components.length,
                      verts: state.segmentation.totalVertices.toLocaleString(),
                      faces: state.segmentation.totalFaces.toLocaleString(),
                    })}
                    SpringGroups.
                  </p>
                </div>
                <div className="char-workbench-controls">
                  <button
                    type="button"
                    className="button small"
                    disabled={
                      busy || !nodeGuidance(run, "mesh_segmentation").ready
                    }
                    onClick={() =>
                      invokeAction(
                        "advance-node",
                        { runId: run.id, nodeKey: "mesh_segmentation" },
                        t("charWf.c3.toastSeg"),
                      )
                    }
                  >
                    {t("charWf.c3.btnSeg")}
                  </button>
                  <button
                    type="button"
                    className="button small"
                    disabled={busy || !nodeGuidance(run, "uv_guide_prep").ready}
                    onClick={() =>
                      invokeAction(
                        "advance-node",
                        { runId: run.id, nodeKey: "uv_guide_prep" },
                        t("charWf.c3.toastUv"),
                      )
                    }
                  >
                    {t("charWf.c3.btnUv")}
                  </button>
                  <button
                    type="button"
                    className="button small primary"
                    disabled={
                      busy || !nodeGuidance(run, "mtoon_assembly").ready
                    }
                    onClick={() =>
                      invokeAction(
                        "advance-node",
                        { runId: run.id, nodeKey: "mtoon_assembly" },
                        t("charWf.c3.toastMtoon"),
                      )
                    }
                  >
                    <Layers size={14} />
                    {t("charWf.c3.btnMtoon")}
                  </button>
                </div>
              </div>

              <h3>{t("charWf.c3.groupsHeading")}</h3>
              <div className="char-texture-groups-grid">
                {TEXTURE_GROUP_IDS.map((gid) => {
                  const tg = state.textureGroups[gid];
                  return (
                    <div key={gid} className="char-tg-card">
                      <div className="char-view-card-head">
                        <strong>{tg.label}</strong>
                        <span
                          className={`char-badge ${tg.status === "retextured" ? "green" : "accent"}`}
                        >
                          {tg.status === "retextured"
                            ? t("charWf.c3.status4kDone")
                            : tg.status === "uv_ready"
                              ? t("charWf.c3.statusUvReady")
                              : t("charWf.c3.statusPending")}
                        </span>
                      </div>
                      <div className="char-tg-thumbs">
                        <div>
                          <small>{t("charWf.c3.uvGuideLabel")}</small>
                          <RevisionImageThumb
                            projectId={s.project.id}
                            revisionId={tg.uvGuideRevisionId}
                            alt={`${tg.label} UV Guide`}
                            emptyState={emptyNode("uv_guide_prep")}
                          />
                        </div>
                        <div>
                          <small>{t("charWf.c3.refTexLabel")}</small>
                          <RevisionImageThumb
                            projectId={s.project.id}
                            revisionId={tg.textureImageRevisionId}
                            alt={`${tg.label} Texture`}
                            emptyState={emptyNode(`retexture_${gid}`)}
                          />
                        </div>
                      </div>
                      <div className="char-tg-meta">
                        <span>
                          {t("charWf.c3.partsCount", {
                            count: tg.componentNames.length,
                          })}
                        </span>
                        <span>
                          {t("charWf.c3.resolution", { res: tg.resolution })}
                        </span>
                        <span>
                          {t("charWf.c3.shadeColor")}
                          <code>{tg.shadeColor}</code>
                        </span>
                      </div>
                      <button
                        type="button"
                        className="button small full"
                        disabled={
                          busy || !nodeGuidance(run, `retexture_${gid}`).ready
                        }
                        onClick={() =>
                          invokeAction(
                            "advance-node",
                            {
                              runId: run.id,
                              nodeKey: `retexture_${gid}`,
                            },
                            t("charWf.c3.toastRetex", { label: tg.label }),
                          )
                        }
                      >
                        {t("charWf.c3.btnRetex", { gid })}
                      </button>
                    </div>
                  );
                })}
              </div>

              <div className="char-split-two">
                <div className="char-subpanel">
                  <div className="char-subpanel-head">
                    <h3>
                      {t("charWf.c3.partsTableSummary", {
                        count: state.segmentation.components.length,
                      })}
                    </h3>
                    <select
                      value={componentFilter}
                      onChange={(e) => setComponentFilter(e.target.value)}
                    >
                      <option value="all">
                        {t("charWf.c3.allGroupsOption")}
                      </option>
                      {TEXTURE_GROUP_IDS.map((gid) => (
                        <option key={gid} value={gid}>
                          {TEXTURE_GROUP_LABELS[gid]}
                        </option>
                      ))}
                    </select>
                  </div>
                  <div className="char-component-table-wrap">
                    <table className="char-table">
                      <thead>
                        <tr>
                          <th>{t("charWf.c3.colPart")}</th>
                          <th>{t("charWf.c3.colSource")}</th>
                          <th>{t("charWf.c3.colVertsFaces")}</th>
                          <th>{t("charWf.c3.colTexGroup")}</th>
                          <th>{t("charWf.c3.colSpringGroup")}</th>
                        </tr>
                      </thead>
                      <tbody>
                        {state.segmentation.components
                          .filter(
                            (c) =>
                              componentFilter === "all" ||
                              c.textureGroup === componentFilter,
                          )
                          .slice(0, 40)
                          .map((comp) => (
                            <tr key={comp.id}>
                              <td className="mono">{comp.name}</td>
                              <td>
                                {comp.source === "head"
                                  ? t("charWf.c3.sourceHead")
                                  : t("charWf.c3.sourceBody")}
                              </td>
                              <td className="mono">
                                {comp.vertices} / {comp.faces}
                              </td>
                              <td>
                                <select
                                  value={comp.textureGroup}
                                  onChange={(e) =>
                                    invokeAction("update-classification", {
                                      runId: run.id,
                                      componentId: comp.id,
                                      textureGroup: e.target.value,
                                    })
                                  }
                                >
                                  {TEXTURE_GROUP_IDS.map((gid) => (
                                    <option key={gid} value={gid}>
                                      {gid}
                                    </option>
                                  ))}
                                </select>
                              </td>
                              <td>
                                <select
                                  value={comp.springGroupId || ""}
                                  onChange={(e) =>
                                    invokeAction("update-classification", {
                                      runId: run.id,
                                      componentId: comp.id,
                                      springGroupId: e.target.value || null,
                                    })
                                  }
                                >
                                  <option value="">
                                    {t("charWf.c3.fixedNoSpring")}
                                  </option>
                                  {state.springGroups.map((sg) => (
                                    <option key={sg.id} value={sg.id}>
                                      {sg.name}
                                    </option>
                                  ))}
                                </select>
                              </td>
                            </tr>
                          ))}
                      </tbody>
                    </table>
                  </div>
                </div>

                <div className="char-subpanel">
                  <h3>{t("charWf.c3.springHeading")}</h3>
                  <div className="char-spring-groups-list">
                    {state.springGroups.map((sg) => (
                      <div key={sg.id} className="char-spring-card">
                        <div className="char-view-card-head">
                          <strong>{sg.name}</strong>
                          <span className="char-badge">
                            {t("charWf.c3.springPartsCount", {
                              count: sg.componentNames.length,
                            })}
                          </span>
                        </div>
                        <div className="char-spring-sliders">
                          <label>
                            {t("charWf.c3.stiffness", { value: sg.stiffness })}
                            <input
                              type="range"
                              min="0.1"
                              max="2.5"
                              step="0.05"
                              value={sg.stiffness}
                              onChange={(e) =>
                                invokeAction("update-classification", {
                                  runId: run.id,
                                  springGroupUpdate: {
                                    id: sg.id,
                                    stiffness: Number(e.target.value),
                                  },
                                })
                              }
                            />
                          </label>
                          <label>
                            {t("charWf.c3.gravity", { value: sg.gravityPower })}
                            <input
                              type="range"
                              min="0"
                              max="1"
                              step="0.02"
                              value={sg.gravityPower}
                              onChange={(e) =>
                                invokeAction("update-classification", {
                                  runId: run.id,
                                  springGroupUpdate: {
                                    id: sg.id,
                                    gravityPower: Number(e.target.value),
                                  },
                                })
                              }
                            />
                          </label>
                          <label>
                            {t("charWf.c3.drag", { value: sg.dragForce })}
                            <input
                              type="range"
                              min="0.05"
                              max="1"
                              step="0.05"
                              value={sg.dragForce}
                              onChange={(e) =>
                                invokeAction("update-classification", {
                                  runId: run.id,
                                  springGroupUpdate: {
                                    id: sg.id,
                                    dragForce: Number(e.target.value),
                                  },
                                })
                              }
                            />
                          </label>
                        </div>
                        <small className="muted">
                          {t("charWf.c3.colliders", {
                            list: sg.colliderNames.join(", "),
                          })}
                        </small>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            </div>
          )}

          {/* STAGE 4: Proportions, Height Ruler & 61 Joint Markers */}
          {!isMonster && effectiveStage === "proportions" && (
            <div className="char-workbench-panel">
              <div className="char-workbench-head">
                <div>
                  <h2>{t("charWf.c4.title")}</h2>
                  <p>{t("charWf.c4.desc")}</p>
                </div>
                <div className="char-workbench-controls">
                  <button
                    type="button"
                    className={`button small ${state.placement.rigMode === "marker" ? "primary" : ""}`}
                    onClick={() =>
                      invokeAction("update-placement", {
                        runId: run.id,
                        rigMode: "marker",
                      })
                    }
                  >
                    {t("charWf.c4.markerRigMode")}
                  </button>
                  <button
                    type="button"
                    className={`button small ${state.placement.rigMode === "tripo" ? "primary" : ""}`}
                    onClick={() =>
                      invokeAction("update-placement", {
                        runId: run.id,
                        rigMode: "tripo",
                      })
                    }
                  >
                    {t("charWf.c4.tripoRigMode")}
                  </button>
                  <button
                    type="button"
                    className="button small primary"
                    disabled={
                      busy ||
                      !nodeGuidance(run, "proportions_gate").ready ||
                      nodeGuidance(run, "proportions_gate").complete
                    }
                    onClick={() =>
                      invokeAction(
                        "decide-gate",
                        {
                          runId: run.id,
                          nodeKey: "proportions_gate",
                          decision: "accept",
                          comment: t("charWf.c4.approveComment", {
                            height: state.placement.targetHeightMeters,
                            mode: state.placement.rigMode,
                          }),
                        },
                        t("charWf.c4.approveToast"),
                      )
                    }
                  >
                    <Check size={14} />
                    {t("charWf.c4.approveBtn")}
                  </button>
                </div>
              </div>

              <div className="char-split-two">
                <div className="char-subpanel">
                  <h3>{t("charWf.c4.rulerHeading")}</h3>
                  <div className="char-proportion-stage">
                    {state.placement.showHeightRuler && (
                      <div className="char-height-ruler">
                        <span>
                          {state.placement.targetHeightMeters.toFixed(2)}m{" "}
                          {t("charWf.c4.rulerTop")}
                        </span>
                        <span>
                          {(state.placement.targetHeightMeters * 0.82).toFixed(
                            2,
                          )}
                          {t("charWf.c4.rulerNeck")}
                        </span>
                        <span>
                          {(state.placement.targetHeightMeters * 0.56).toFixed(
                            2,
                          )}
                          {t("charWf.c4.rulerPelvis")}
                        </span>
                        <span>
                          {(state.placement.targetHeightMeters * 0.28).toFixed(
                            2,
                          )}
                          {t("charWf.c4.rulerKnee")}
                        </span>
                        <span>{t("charWf.c4.rulerGround")}</span>
                      </div>
                    )}
                    <div className="char-proportion-preview">
                      <RevisionImageThumb
                        projectId={s.project.id}
                        revisionId={state.views.balance_front.revisionId}
                        emptyState={emptyNode(
                          "balance_three_views",
                          "balance_front",
                        )}
                        alt={t("charWf.c4.balanceRefAlt")}
                        showGuides={true}
                      />
                    </div>
                  </div>

                  <div className="char-transform-controls">
                    <div className="char-transform-row">
                      <label>
                        {t("charWf.c4.targetHeight")}
                        <input
                          type="number"
                          step="0.01"
                          min="0.8"
                          max="2.5"
                          value={state.placement.targetHeightMeters}
                          onChange={(e) =>
                            invokeAction("update-placement", {
                              runId: run.id,
                              targetHeightMeters: Number(e.target.value),
                            })
                          }
                        />
                      </label>
                      <label className="char-toggle">
                        <input
                          type="checkbox"
                          checked={state.placement.linkHairWithHead}
                          onChange={(e) =>
                            invokeAction("update-placement", {
                              runId: run.id,
                              linkHairWithHead: e.target.checked,
                            })
                          }
                        />
                        {t("charWf.c4.hairFollowHead")}
                      </label>
                    </div>

                    {(["head", "hair", "body"] as const).map((partKey) => {
                      const pt = state.placement.parts[partKey];
                      return (
                        <div key={partKey} className="char-part-slider-box">
                          <strong>
                            {partKey === "head"
                              ? t("charWf.c4.partHead")
                              : partKey === "hair"
                                ? t("charWf.c4.partHair")
                                : t("charWf.c4.partBody")}
                            {t("charWf.c4.partTransform", {
                              y: pt.y,
                              scale: pt.scale,
                            })}
                          </strong>
                          <div className="char-part-inputs">
                            <label>
                              {t("charWf.c4.heightY")}
                              <input
                                type="number"
                                step="0.01"
                                value={pt.y}
                                onChange={(e) =>
                                  invokeAction("update-placement", {
                                    runId: run.id,
                                    parts: {
                                      [partKey]: {
                                        ...pt,
                                        y: Number(e.target.value),
                                      },
                                    },
                                  })
                                }
                              />
                            </label>
                            <label>
                              {t("charWf.c4.scaleLabel")}
                              <input
                                type="number"
                                step="0.05"
                                value={pt.scale}
                                onChange={(e) =>
                                  invokeAction("update-placement", {
                                    runId: run.id,
                                    parts: {
                                      [partKey]: {
                                        ...pt,
                                        scale: Number(e.target.value),
                                      },
                                    },
                                  })
                                }
                              />
                            </label>
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>

                <div className="char-subpanel">
                  <h3>
                    {t("charWf.c4.markersSummary", {
                      fingers: state.placement.fingerMarkers.length,
                    })}
                  </h3>
                  <div className="char-component-table-wrap">
                    <table className="char-table">
                      <thead>
                        <tr>
                          <th>{t("charWf.c4.colJoint")}</th>
                          <th>{t("charWf.c4.colX")}</th>
                          <th>{t("charWf.c4.colY")}</th>
                          <th>{t("charWf.c4.colZ")}</th>
                          <th>{t("charWf.c4.colConf")}</th>
                        </tr>
                      </thead>
                      <tbody>
                        {state.placement.bodyMarkers.map((m) => (
                          <tr key={m.key}>
                            <td>
                              <strong>{m.label}</strong>
                            </td>
                            <td className="mono">{m.x.toFixed(3)}</td>
                            <td className="mono">{m.y.toFixed(3)}</td>
                            <td className="mono">{m.z.toFixed(3)}</td>
                            <td>
                              <span className="char-badge green">
                                {Math.round(m.confidence * 100)}%
                              </span>
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              </div>
            </div>
          )}

          {/* STAGE 5: Humanoid Rig, Weight Transfer & 90-Frame Spring Verification */}
          {!isMonster && effectiveStage === "rig" && (
            <div className="char-workbench-panel">
              <div className="char-workbench-head">
                <div>
                  <h2>{t("charWf.c5.title")}</h2>
                  <p>
                    {t("charWf.c5.desc1", {
                      count: state.rigging.humanoidBoneCount,
                    })}
                    {state.rigging.weightTransfer.donorMesh})
                    {t("charWf.c5.desc2")}
                  </p>
                </div>
                <div className="char-workbench-controls">
                  <button
                    type="button"
                    className="button small"
                    disabled={busy || !nodeGuidance(run, "humanoid_rig").ready}
                    onClick={() =>
                      invokeAction(
                        "advance-node",
                        { runId: run.id, nodeKey: "humanoid_rig" },
                        t("charWf.c5.toastRig"),
                      )
                    }
                  >
                    {t("charWf.c5.btnRig")}
                  </button>
                  <button
                    type="button"
                    className="button small"
                    disabled={
                      busy || !nodeGuidance(run, "weight_transfer").ready
                    }
                    onClick={() =>
                      invokeAction(
                        "advance-node",
                        { runId: run.id, nodeKey: "weight_transfer" },
                        t("charWf.c5.toastWeights"),
                      )
                    }
                  >
                    {t("charWf.c5.btnWeights")}
                  </button>
                  <button
                    type="button"
                    className="button small"
                    disabled={busy || !nodeGuidance(run, "spring_verify").ready}
                    onClick={() =>
                      invokeAction(
                        "advance-node",
                        { runId: run.id, nodeKey: "spring_verify" },
                        t("charWf.c5.toastPhysics"),
                      )
                    }
                  >
                    {t("charWf.c5.btnPhysics")}
                  </button>
                  <button
                    type="button"
                    className="button small primary"
                    disabled={
                      busy ||
                      !nodeGuidance(run, "motion_gate").ready ||
                      nodeGuidance(run, "motion_gate").complete
                    }
                    onClick={() =>
                      invokeAction(
                        "decide-gate",
                        {
                          runId: run.id,
                          nodeKey: "motion_gate",
                          decision: "accept",
                          comment: t("charWf.c5.approveComment"),
                        },
                        t("charWf.c5.approveToast"),
                      )
                    }
                  >
                    <Check size={14} />
                    {t("charWf.c5.approveBtn")}
                  </button>
                </div>
              </div>

              <div className="char-split-two">
                <div className="char-subpanel">
                  <h3>{t("charWf.c5.physicsHeading")}</h3>
                  <table className="char-table">
                    <thead>
                      <tr>
                        <th>{t("charWf.c5.colChain")}</th>
                        <th>{t("charWf.c5.colBones")}</th>
                        <th>{t("charWf.c5.colPeak")}</th>
                        <th>{t("charWf.c5.colSettled")}</th>
                        <th>{t("charWf.c5.colHits")}</th>
                        <th>{t("charWf.c5.colVerdict")}</th>
                      </tr>
                    </thead>
                    <tbody>
                      {state.rigging.springVerification.chains.map((ch) => (
                        <tr key={ch.groupId}>
                          <td>
                            <strong>{ch.name}</strong>
                          </td>
                          <td className="mono">
                            {t("charWf.c5.boneCount", { count: ch.boneCount })}
                          </td>
                          <td className="mono">
                            {ch.peakDisplacementMeters} m
                          </td>
                          <td className="mono">
                            {t("charWf.c5.settledFrame", {
                              frame: ch.settledFrame,
                            })}
                          </td>
                          <td className="mono">
                            {t("charWf.c5.colliderHits", {
                              count: ch.colliderHits,
                            })}
                          </td>
                          <td>
                            <span
                              className={`char-badge ${ch.passed ? "green" : "accent"}`}
                            >
                              {ch.passed
                                ? t("charWf.c5.verdictPass")
                                : t("charWf.c5.verdictPending")}
                            </span>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>

                <div className="char-subpanel">
                  <h3>{t("charWf.c5.bonesHeading")}</h3>
                  <p className="muted">
                    {t("charWf.c5.donorLabel")}
                    <code>{state.rigging.weightTransfer.donorMesh}</code> ·{" "}
                    {t("charWf.c5.seamLabel")}
                    {state.rigging.weightTransfer.smoothedSeams.join(", ")}
                  </p>
                  <div className="char-component-table-wrap">
                    <table className="char-table">
                      <thead>
                        <tr>
                          <th>{t("charWf.c5.colVrmBone")}</th>
                          <th>{t("charWf.c5.colArmature")}</th>
                          <th>{t("charWf.c5.colMappedStatus")}</th>
                        </tr>
                      </thead>
                      <tbody>
                        {state.rigging.mappedBones.map((b) => (
                          <tr key={b.humanoidBone}>
                            <td className="mono">{b.humanoidBone}</td>
                            <td className="mono">{b.sourceBone}</td>
                            <td>
                              <span className="char-badge green">
                                {t("charWf.c5.mapped")}
                              </span>
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              </div>
            </div>
          )}

          {/* STAGE 6: VRM 1.0 Motion Preview & Metadata Delivery */}
          {!isMonster && effectiveStage === "delivery" && (
            <div className="char-workbench-panel">
              <div className="char-workbench-head">
                <div>
                  <h2>{t("charWf.c6.title")}</h2>
                  <p>{t("charWf.c6.desc")}</p>
                </div>
                <div className="char-workbench-controls">
                  {state.vrmDelivery.vrmRevisionId && (
                    <button
                      type="button"
                      className="button small"
                      onClick={() =>
                        triggerDownload(
                          s.project.id,
                          state.vrmDelivery.vrmRevisionId!,
                          0,
                        )
                      }
                    >
                      <Download size={14} />
                      {t("charWf.c6.downloadVrm")}
                    </button>
                  )}
                  {state.vrmDelivery.blendRevisionId && (
                    <button
                      type="button"
                      className="button small"
                      onClick={() =>
                        triggerDownload(
                          s.project.id,
                          state.vrmDelivery.blendRevisionId!,
                          0,
                        )
                      }
                    >
                      <Download size={14} />
                      {t("charWf.c6.downloadBlend")}
                    </button>
                  )}
                  <button
                    type="button"
                    className="button small primary"
                    disabled={busy}
                    onClick={handleExportVrmBundle}
                  >
                    <PackageCheck size={14} />
                    {t("charWf.c6.exportBundle")}
                  </button>
                </div>
              </div>

              <div className="char-split-two char-delivery-layout">
                <div className="char-subpanel">
                  <h3>{t("charWf.c6.stageHeading")}</h3>
                  {state.vrmDelivery.vrmRevisionId ? (
                    <RevisionVrmViewer
                      projectId={s.project.id}
                      revisionId={state.vrmDelivery.vrmRevisionId}
                      name={`${state.characterName}.vrm`}
                      settings={state.vrmDelivery}
                      onSettingsChange={(viewer) =>
                        invokeAction("update-vrm-meta", {
                          runId: run.id,
                          viewer,
                        })
                      }
                    />
                  ) : (
                    <div className="char-vrm-stage char-slot-placeholder">
                      {emptyNode("vrm_export")}
                    </div>
                  )}
                </div>

                <div className="char-subpanel">
                  <h3>{t("charWf.c6.metaHeading")}</h3>
                  <div className="char-vrm-meta-form">
                    <label className="field">
                      {t("charWf.c6.avatarName")}
                      <input
                        value={state.vrmDelivery.meta.name}
                        onChange={(e) =>
                          invokeAction("update-vrm-meta", {
                            runId: run.id,
                            meta: { name: e.target.value },
                          })
                        }
                      />
                    </label>
                    <label className="field">
                      {t("charWf.c6.version")}
                      <input
                        value={state.vrmDelivery.meta.version}
                        onChange={(e) =>
                          invokeAction("update-vrm-meta", {
                            runId: run.id,
                            meta: { version: e.target.value },
                          })
                        }
                      />
                    </label>
                    <label className="field">
                      {t("charWf.c6.authors")}
                      <input
                        value={state.vrmDelivery.meta.authors.join(", ")}
                        onChange={(e) =>
                          invokeAction("update-vrm-meta", {
                            runId: run.id,
                            meta: {
                              authors: e.target.value
                                .split(",")
                                .map((x) => x.trim())
                                .filter(Boolean),
                            },
                          })
                        }
                      />
                    </label>
                    <label className="field">
                      {t("charWf.c6.commercialUsage")}
                      <select
                        value={state.vrmDelivery.meta.commercialUsage}
                        onChange={(e) =>
                          invokeAction("update-vrm-meta", {
                            runId: run.id,
                            meta: { commercialUsage: e.target.value },
                          })
                        }
                      >
                        <option value="personalNonProfit">
                          {t("charWf.c6.usagePersonalNonProfit")}
                        </option>
                        <option value="personalProfit">
                          {t("charWf.c6.usagePersonalProfit")}
                        </option>
                        <option value="corporation">
                          {t("charWf.c6.usageCorporation")}
                        </option>
                      </select>
                    </label>
                    <label className="field">
                      {t("charWf.c6.modification")}
                      <select
                        value={state.vrmDelivery.meta.modify}
                        onChange={(e) =>
                          invokeAction("update-vrm-meta", {
                            runId: run.id,
                            meta: { modify: e.target.value },
                          })
                        }
                      >
                        <option value="prohibited">
                          {t("charWf.c6.modProhibited")}
                        </option>
                        <option value="allowModification">
                          {t("charWf.c6.modAllow")}
                        </option>
                        <option value="allowModificationRedistribution">
                          {t("charWf.c6.modRedist")}
                        </option>
                      </select>
                    </label>
                    <label className="field">
                      {t("charWf.c6.copyright")}
                      <input
                        value={state.vrmDelivery.meta.copyrightInformation}
                        onChange={(e) =>
                          invokeAction("update-vrm-meta", {
                            runId: run.id,
                            meta: { copyrightInformation: e.target.value },
                          })
                        }
                      />
                    </label>
                  </div>
                </div>
              </div>
            </div>
          )}
        </>
      )}
      {run && sourcePickerRunId === run.id && (
        <CharacterSourceDialog
          key={run.id}
          snapshot={s}
          run={run}
          selectedRevisionId={replacementSourceRevId}
          onSelect={setReplacementSourceRevId}
          onUpload={(file) =>
            uploadSourceImage(file, setReplacementSourceRevId)
          }
          busy={busy}
          error={errorMsg}
          notify={notify}
          onClose={() => setSourcePickerRunId(undefined)}
          onAdopt={async () => {
            const updated = await invokeAction(
              "edit-view",
              {
                runId: run.id,
                slotKey: "original",
                revisionId: replacementSourceRevId,
                expectedRevision: run.revision,
              },
              t("charWf.toast.artReplaced"),
            );
            if (updated) setSourcePickerRunId(undefined);
          }}
        />
      )}
      {run && codexTarget?.runId === run.id && (
        <CharacterTaskDialog
          key={`${run.id}:${codexTarget.nodeKey}:${codexTarget.slotKey || "group"}`}
          snapshot={s}
          run={run}
          nodeKey={codexTarget.nodeKey}
          slotKey={codexTarget.slotKey}
          initialPrompt={
            codexTarget.slotKey ? slotEditPrompts[codexTarget.slotKey] : ""
          }
          onClose={() => setCodexTarget(undefined)}
          notify={notify}
        />
      )}
    </div>
  );
}
