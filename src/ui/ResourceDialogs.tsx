import { useEffect, useRef, useState } from "react";
import { Check, FileText, Loader2, Play } from "lucide-react";
import type {
  Asset,
  AssetRevision,
  Canvas,
  GenerationKind,
  GenerationTask,
  ProjectSnapshot,
  StudioNode,
} from "../shared/types";
import { call, useAssetFileUrl } from "./api";
import {
  Markdown,
  ResourceDialog,
  getGenerationLabel,
  getTaskLabel,
} from "./ResourceComposer";
import { getKindName, translate, useLocale } from "./i18n";

export interface ResourceActionGuard {
  actionId: string;
  projectId: string;
  canvasId: string;
  isActive: () => boolean;
}

export function DocumentEditor({
  snapshot: s,
  canvas,
  node,
  at,
  guard,
  onClose,
  onSaved,
}: {
  snapshot: ProjectSnapshot;
  canvas: Canvas;
  node?: StudioNode;
  at: { x: number; y: number };
  guard?: ResourceActionGuard;
  onClose: () => void;
  onSaved: () => Promise<void>;
}) {
  const { t } = useLocale();
  const asset = s.assets.find((a) => a.id === node?.data.assetId);
  const r = asset?.revisions.find((r) => r.id === node?.data.revisionId);
  const { url, error: fileError } = useAssetFileUrl(s.project.id, r?.id);
  const [name, setName] = useState(
      () => node?.data.title || t("dialog.doc.defaultName"),
    ),
    [text, setText] = useState(() => (node ? "" : t("dialog.doc.defaultText"))),
    [mode, setMode] = useState("edit");
  const [busy, setBusy] = useState(false),
    [loading, setLoading] = useState(!!node),
    [error, setError] = useState("");
  const key = useRef(crypto.randomUUID());
  useEffect(() => {
    if (!url) return;
    const controller = new AbortController();
    fetch(url, { signal: controller.signal })
      .then((r) => {
        if (!r.ok) throw new Error(translate("dialog.doc.fetchFailed"));
        return r.text();
      })
      .then((t) => {
        setText(t);
        setLoading(false);
      })
      .catch((e) => {
        if (!controller.signal.aborted) setError(String(e));
      });
    return () => controller.abort();
  }, [url]);
  const save = async () => {
    if (
      guard &&
      (!guard.isActive() ||
        guard.projectId !== s.project.id ||
        guard.canvasId !== canvas.id)
    ) {
      onClose();
      return;
    }
    setBusy(true);
    setError("");
    try {
      await call("document_save", {
        projectId: guard ? guard.projectId : s.project.id,
        canvasId: guard ? guard.canvasId : canvas.id,
        expectedRevision: canvas.graphRevision,
        nodeId: node?.id || `n_${key.current}`,
        assetId: asset?.id,
        expectedLatestRevisionId: r?.id,
        name,
        text,
        position: at,
      });
      await onSaved();
      onClose();
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
    }
  };
  return (
    <ResourceDialog
      title={node ? t("dialog.doc.editTitle") : t("dialog.doc.createTitle")}
      onClose={onClose}
      wide
    >
      <div className="modal-body">
        <label className="field">
          {t("dialog.doc.nameLabel")}
          <input
            aria-label={t("dialog.doc.nameLabel")}
            maxLength={120}
            autoFocus
            value={name}
            onChange={(e) => setName(e.target.value)}
          />
        </label>
        <div className="document-editor-toolbar">
          <span>Markdown{r ? ` · v${r.number}` : ""}</span>
          <div>
            <button
              className={`button small ${mode === "edit" ? "primary" : ""}`}
              onClick={() => setMode("edit")}
            >
              {t("dialog.doc.modeEdit")}
            </button>
            <button
              className={`button small ${mode === "preview" ? "primary" : ""}`}
              onClick={() => setMode("preview")}
            >
              {t("dialog.doc.modePreview")}
            </button>
          </div>
        </div>
        {mode === "edit" ? (
          <textarea
            className="document-editor-input"
            aria-label={t("dialog.doc.contentLabel")}
            value={text}
            disabled={loading}
            onChange={(e) => setText(e.target.value)}
            maxLength={300000}
          />
        ) : (
          <div className="document-editor-preview">
            <Markdown text={text} />
          </div>
        )}
        {node && <p className="panel-hint">{t("dialog.doc.versionHint")}</p>}
        {(error || fileError) && (
          <p role="alert" className="resource-error">
            {error || fileError}
          </p>
        )}
      </div>
      <div className="modal-footer">
        <button className="button small" onClick={onClose}>
          {t("common.cancel")}
        </button>
        <button
          className="button small primary"
          disabled={busy || loading || !name.trim()}
          onClick={save}
        >
          {busy && <Loader2 size={14} className="spin" />}
          {t("dialog.doc.save")}
        </button>
      </div>
    </ResourceDialog>
  );
}

export function ResourceLibrary({
  snapshot,
  documentsOnly,
  guard,
  onChoose,
  onClose,
}: {
  snapshot: ProjectSnapshot;
  documentsOnly: boolean;
  guard?: ResourceActionGuard;
  onChoose: (asset: Asset, revision: AssetRevision) => Promise<void>;
  onClose: () => void;
}) {
  const { locale, t } = useLocale();
  const [query, setQuery] = useState(""),
    [kind, setKind] = useState("all"),
    [busy, setBusy] = useState(false),
    [error, setError] = useState("");
  const assets = snapshot.assets.filter(
    (a) =>
      !a.archived &&
      (!documentsOnly || a.kind === "document") &&
      (kind === "all" || a.kind === kind) &&
      `${a.name} ${a.tags.join(" ")}`
        .toLowerCase()
        .includes(query.toLowerCase()),
  );
  return (
    <ResourceDialog
      title={
        documentsOnly
          ? t("dialog.library.documentsTitle")
          : t("dialog.library.allTitle")
      }
      onClose={onClose}
      wide
    >
      <div className="modal-body">
        <div className="resource-library-filters">
          <input
            aria-label={t("dialog.library.searchAria")}
            autoFocus
            placeholder={t("dialog.library.searchPlaceholder")}
            value={query}
            onChange={(e) => setQuery(e.target.value)}
          />
          {!documentsOnly && (
            <select
              aria-label={t("dialog.library.kindAria")}
              value={kind}
              onChange={(e) => setKind(e.target.value)}
            >
              <option value="all">{t("dialog.library.allKinds")}</option>
              {["document", "image", "video", "model", "audio", "source"].map(
                (v) => (
                  <option value={v} key={v}>
                    {getKindName(v, locale)}
                  </option>
                ),
              )}
            </select>
          )}
        </div>
        <div className="resource-library-list">
          {assets.map((a) => (
            <LibraryRow
              key={a.id}
              asset={a}
              busy={busy}
              onChoose={async (r) => {
                if (
                  guard &&
                  (!guard.isActive() || guard.projectId !== snapshot.project.id)
                ) {
                  onClose();
                  return;
                }
                setBusy(true);
                setError("");
                try {
                  await onChoose(a, r);
                  onClose();
                } catch (e) {
                  setError(String(e));
                } finally {
                  setBusy(false);
                }
              }}
            />
          ))}
          {!assets.length && (
            <p className="dock-empty">
              {query
                ? t("dialog.library.emptySearch")
                : documentsOnly
                  ? t("dialog.library.emptyDocuments")
                  : t("dialog.library.emptyAssets")}
            </p>
          )}
        </div>
        {error && (
          <p role="alert" className="resource-error">
            {error}
          </p>
        )}
        <p className="panel-hint">{t("dialog.library.pinnedHint")}</p>
      </div>
    </ResourceDialog>
  );
}

function LibraryRow({
  asset,
  busy,
  onChoose,
}: {
  asset: Asset;
  busy: boolean;
  onChoose: (r: AssetRevision) => void;
}) {
  const { locale, t } = useLocale();
  const [revisionId, setRevisionId] = useState(asset.latestRevisionId);
  return (
    <div className="resource-library-row">
      <FileText size={20} />
      <span>
        <strong>{asset.name}</strong>
        <small>
          {getKindName(asset.kind, locale)} ·{" "}
          {t("dialog.library.revisionCount", {
            count: asset.revisions.length,
          })}
        </small>
      </span>
      <select
        aria-label={t("dialog.library.versionAria", { name: asset.name })}
        value={revisionId}
        onChange={(e) => setRevisionId(e.target.value)}
      >
        {asset.revisions.map((r) => (
          <option key={r.id} value={r.id}>
            v{r.number}
          </option>
        ))}
      </select>
      <button
        disabled={busy}
        className="button small"
        onClick={() =>
          onChoose(asset.revisions.find((r) => r.id === revisionId)!)
        }
      >
        {t("dialog.library.addReference")}
      </button>
    </div>
  );
}

export function GenerationComposer({
  snapshot: s,
  canvas,
  kind,
  inputNodeIds,
  at,
  guard,
  onClose,
  onSaved,
}: {
  snapshot: ProjectSnapshot;
  canvas: Canvas;
  kind: GenerationKind;
  inputNodeIds: string[];
  at: { x: number; y: number };
  guard?: ResourceActionGuard;
  onClose: () => void;
  onSaved: () => Promise<void>;
}) {
  const { locale, t } = useLocale();
  const kindLabel = getGenerationLabel(kind, locale);
  const [name, setName] = useState(() =>
      t("dialog.gen.defaultName", { kind: kindLabel }),
    ),
    [prompt, setPrompt] = useState(""),
    [refs, setRefs] = useState(inputNodeIds);
  const [ratio, setRatio] = useState("1:1"),
    [duration, setDuration] = useState(5),
    [animation, setAnimation] = useState("idle, walk, run"),
    [transparent, setTransparent] = useState(false);
  const [busy, setBusy] = useState(false),
    [error, setError] = useState(""),
    [available, setAvailable] = useState<boolean>();
  const idempotency = useRef(crypto.randomUUID()),
    createdTask = useRef<GenerationTask | undefined>(undefined);
  useEffect(() => {
    call<{ available: boolean }>("generation_capabilities", {})
      .then((c) => setAvailable(c.available))
      .catch((e) => {
        setAvailable(false);
        setError(String(e));
      });
  }, []);
  const eligible = canvas.nodes.filter(
    (n) => n.type === "asset" || n.type === "note",
  );
  const hasModel = refs.some(
    (id) =>
      s.assets.find(
        (a) => a.id === canvas.nodes.find((n) => n.id === id)?.data.assetId,
      )?.kind === "model",
  );
  const create = async (start: boolean) => {
    if (
      guard &&
      (!guard.isActive() ||
        guard.projectId !== s.project.id ||
        guard.canvasId !== canvas.id)
    ) {
      onClose();
      return;
    }
    setBusy(true);
    setError("");
    try {
      const targetProjectId = guard ? guard.projectId : s.project.id;
      const targetCanvasId = guard ? guard.canvasId : canvas.id;
      const t =
        createdTask.current ||
        (await call<GenerationTask>("generation_create", {
          projectId: targetProjectId,
          canvasId: targetCanvasId,
          expectedRevision: canvas.graphRevision,
          name,
          kind,
          prompt,
          inputNodeIds: refs,
          position: at,
          idempotencyKey: idempotency.current,
          settings: {
            ...(kind === "image" || kind === "video"
              ? { aspectRatio: ratio }
              : {}),
            ...(kind === "video" || kind === "audio" ? { duration } : {}),
            ...(kind === "animation" ? { animation } : {}),
            ...(kind === "image" ? { transparent } : {}),
          },
        }));
      createdTask.current = t;
      if (start)
        await call("generation_start", {
          projectId: targetProjectId,
          taskId: t.id,
          expectedRevision: t.revision,
        });
      await onSaved();
      onClose();
    } catch (e) {
      setError(String(e));
      await onSaved();
    } finally {
      setBusy(false);
    }
  };
  return (
    <ResourceDialog
      title={t("dialog.gen.title", { kind: kindLabel })}
      onClose={onClose}
    >
      <div className="modal-body">
        <label className="field">
          {t("dialog.gen.nameLabel")}
          <input
            aria-label={t("dialog.gen.nameLabel")}
            autoFocus
            value={name}
            maxLength={120}
            disabled={!!createdTask.current}
            onChange={(e) => setName(e.target.value)}
          />
        </label>
        <label className="field">
          {t("dialog.gen.promptLabel")}
          <textarea
            aria-label={t("dialog.gen.promptLabel")}
            rows={5}
            placeholder={
              kind === "animation"
                ? t("dialog.gen.promptPlaceholderAnimation")
                : t("dialog.gen.promptPlaceholderDefault")
            }
            value={prompt}
            maxLength={30000}
            disabled={!!createdTask.current}
            onChange={(e) => setPrompt(e.target.value)}
          />
        </label>
        <div className="resource-settings">
          {(kind === "image" || kind === "video") && (
            <label className="field">
              {t("dialog.gen.aspectRatio")}
              <select
                aria-label={t("dialog.gen.aspectRatio")}
                value={ratio}
                onChange={(e) => setRatio(e.target.value)}
              >
                {["1:1", "16:9", "9:16", "4:3"].map((r) => (
                  <option key={r}>{r}</option>
                ))}
              </select>
            </label>
          )}
          {(kind === "video" || kind === "audio") && (
            <label className="field">
              {t("dialog.gen.durationSeconds")}
              <input
                aria-label={t("dialog.gen.durationSeconds")}
                type="number"
                min={1}
                max={60}
                value={duration}
                onChange={(e) => setDuration(Number(e.target.value))}
              />
            </label>
          )}
          {kind === "animation" && (
            <label className="field">
              {t("dialog.gen.motions")}
              <input
                aria-label={t("dialog.gen.motions")}
                value={animation}
                onChange={(e) => setAnimation(e.target.value)}
              />
            </label>
          )}
          {kind === "image" && (
            <label className="checkbox-field">
              <input
                type="checkbox"
                checked={transparent}
                onChange={(e) => setTransparent(e.target.checked)}
              />
              {t("dialog.gen.transparentBg")}
            </label>
          )}
        </div>
        <div className="resource-references">
          <strong>{t("dialog.gen.referencesTitle")}</strong>
          {eligible.map((n) => (
            <label key={n.id}>
              <input
                type="checkbox"
                checked={refs.includes(n.id)}
                disabled={!!createdTask.current}
                onChange={(e) =>
                  setRefs((r) =>
                    e.target.checked
                      ? [...r, n.id]
                      : r.filter((id) => id !== n.id),
                  )
                }
              />
              <span>{n.data.title}</span>
              <small>
                {n.type === "note"
                  ? t("common.text")
                  : t("dialog.gen.pinnedVersion", {
                      version:
                        s.assets
                          .find((a) => a.id === n.data.assetId)
                          ?.revisions.find((r) => r.id === n.data.revisionId)
                          ?.number || "?",
                    })}
              </small>
            </label>
          ))}
          {!eligible.length && (
            <p className="panel-hint">{t("dialog.gen.referencesHint")}</p>
          )}
        </div>
        {kind === "animation" && !hasModel && (
          <p role="alert" className="resource-error">
            {t("dialog.gen.animationNeedsModel")}
          </p>
        )}
        <p className="panel-hint">{t("dialog.gen.codexHint")}</p>
        {available === false && (
          <p role="alert" className="resource-error">
            {t("dialog.gen.codexUnavailable")}
          </p>
        )}
        {error && (
          <p role="alert" className="resource-error">
            {error}
          </p>
        )}
      </div>
      <div className="modal-footer">
        <button
          className="button small"
          disabled={
            busy ||
            !name.trim() ||
            !prompt.trim() ||
            (kind === "animation" && !hasModel)
          }
          onClick={() => create(false)}
        >
          {t("dialog.gen.saveTask")}
        </button>
        <button
          className="button small primary"
          disabled={
            busy ||
            available !== true ||
            !name.trim() ||
            !prompt.trim() ||
            (kind === "animation" && !hasModel)
          }
          onClick={() => create(true)}
        >
          {busy ? <Loader2 size={14} className="spin" /> : <Play size={14} />}
          {t("dialog.gen.start")}
        </button>
      </div>
    </ResourceDialog>
  );
}

export function GenerationDetails({
  task,
  projectId,
  assets,
  onClose,
  onRefresh,
}: {
  task: GenerationTask;
  projectId: string;
  assets: Asset[];
  onClose: () => void;
  onRefresh: () => Promise<void>;
}) {
  const { locale, t } = useLocale();
  const [busy, setBusy] = useState(false),
    [error, setError] = useState("");
  const action = async (name: string, extra: object = {}) => {
    setBusy(true);
    setError("");
    try {
      await call(name, {
        projectId,
        taskId: task.id,
        expectedRevision: task.revision,
        ...extra,
      });
      await onRefresh();
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
    }
  };
  const [adoptId, setAdoptId] = useState("");
  const compatible = assets.filter(
    (a) =>
      !a.archived &&
      a.kind === (task.kind === "animation" ? "model" : task.kind),
  );
  const settingLabels: Record<string, string> = {
    aspectRatio: t("dialog.gen.settingAspectRatio"),
    duration: t("dialog.gen.settingDuration"),
    durationSec: t("dialog.gen.settingDuration"),
    animation: t("dialog.gen.settingAnimation"),
    transparent: t("dialog.gen.settingTransparent"),
    transparentBackground: t("dialog.gen.settingTransparent"),
    size: t("dialog.gen.settingSize"),
    quality: t("dialog.gen.settingQuality"),
    style: t("dialog.gen.settingStyle"),
  };
  const formattedSettings = Object.entries(task.settings || {})
    .filter(
      ([, value]) => value !== undefined && value !== null && value !== "",
    )
    .map(([key, value]) => {
      const label = settingLabels[key] || key;
      let display: string;
      if (typeof value === "boolean") {
        display = value ? t("dialog.gen.boolOn") : t("dialog.gen.boolOff");
      } else if (
        (key === "duration" || key === "durationSec") &&
        typeof value === "number"
      ) {
        display = t("dialog.gen.durationValue", { value });
      } else if (typeof value === "object") {
        display = JSON.stringify(value);
      } else {
        display = String(value);
      }
      return { key, label, display };
    });
  return (
    <ResourceDialog title={task.name} onClose={onClose}>
      <div className="modal-body">
        <div className="task-status-line">
          <span>{getGenerationLabel(task.kind, locale)}</span>
          <strong>{getTaskLabel(task.status, locale)}</strong>
        </div>
        <Markdown text={task.prompt} />
        <p className="panel-hint">{task.summary}</p>
        <h3>{t("dialog.gen.pinnedInputs")}</h3>
        {task.inputSnapshot.items.map((i, n) => (
          <p key={n}>
            {i.title}
            {i.version ? ` · v${i.version}` : ` · ${t("common.text")}`}
          </p>
        ))}
        {!task.inputSnapshot.items.length && (
          <p className="panel-hint">{t("dialog.gen.textOnlyHint")}</p>
        )}
        {formattedSettings.length > 0 && (
          <>
            <h3>{t("dialog.gen.settingsTitle")}</h3>
            <dl className="task-settings-list">
              {formattedSettings.map((item) => (
                <div key={item.key} className="task-settings-row">
                  <dt>{item.label}</dt>
                  <dd>{item.display}</dd>
                </div>
              ))}
            </dl>
          </>
        )}
        {(task.error || error) && (
          <p role="alert" className="resource-error">
            {error || task.error}
          </p>
        )}
        {(task.status === "failed" || task.status === "interrupted") && (
          <p className="panel-hint">{t("dialog.gen.failedHint")}</p>
        )}
        <details className="task-technical-details">
          <summary>{t("dialog.gen.technicalDetails")}</summary>
          <div className="task-technical-body">
            <div>
              <span>{t("dialog.gen.taskId")}</span>
              <code className="mono">{task.id}</code>
            </div>
            {(task.status === "failed" || task.status === "interrupted") && (
              <div>
                <span>{t("dialog.gen.localLogDir")}</span>
                <code className="mono">.game-studio/generated/{task.id}</code>
              </div>
            )}
            <pre className="task-settings">
              {JSON.stringify(task.settings, null, 2)}
            </pre>
          </div>
        </details>
        {["draft", "failed", "interrupted"].includes(task.status) && (
          <div className="resource-adopt">
            <label className="field">
              {t("dialog.gen.adoptLabel")}
              <select
                aria-label={t("dialog.gen.adoptLabel")}
                value={adoptId}
                onChange={(e) => setAdoptId(e.target.value)}
              >
                <option value="">{t("dialog.gen.adoptPlaceholder")}</option>
                {compatible.flatMap((a) =>
                  a.revisions.map((r) => (
                    <option key={r.id} value={r.id}>
                      {a.name} · v{r.number}
                    </option>
                  )),
                )}
              </select>
            </label>
            <button
              className="button small"
              disabled={busy || !adoptId}
              onClick={() =>
                action("generation_adopt", { revisionId: adoptId })
              }
            >
              <Check size={14} />
              {t("dialog.gen.adoptButton")}
            </button>
          </div>
        )}
      </div>
      <div className="modal-footer">
        {task.status === "draft" && (
          <button
            className="button small primary"
            disabled={busy}
            onClick={() => action("generation_start")}
          >
            <Play size={14} />
            {t("dialog.gen.start")}
          </button>
        )}
        {["draft", "running"].includes(task.status) && (
          <button
            className="button small"
            disabled={busy}
            onClick={() => action("generation_control", { action: "cancel" })}
          >
            {t("dialog.gen.stop")}
          </button>
        )}
        <button className="button small" onClick={onClose}>
          {t("common.close")}
        </button>
      </div>
    </ResourceDialog>
  );
}
