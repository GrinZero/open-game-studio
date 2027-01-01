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
  generationLabels,
  taskLabels,
} from "./ResourceComposer";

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
  const asset = s.assets.find((a) => a.id === node?.data.assetId);
  const r = asset?.revisions.find((r) => r.id === node?.data.revisionId);
  const { url, error: fileError } = useAssetFileUrl(s.project.id, r?.id);
  const [name, setName] = useState(node?.data.title || "制作说明"),
    [text, setText] = useState(node ? "" : "# 制作说明\n\n"),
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
        if (!r.ok) throw new Error("文档读取失败");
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
      title={node ? "编辑文档" : "新建文档"}
      onClose={onClose}
      wide
    >
      <div className="modal-body">
        <label className="field">
          文档名称
          <input
            aria-label="文档名称"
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
              编辑
            </button>
            <button
              className={`button small ${mode === "preview" ? "primary" : ""}`}
              onClick={() => setMode("preview")}
            >
              预览
            </button>
          </div>
        </div>
        {mode === "edit" ? (
          <textarea
            className="document-editor-input"
            aria-label="文档内容"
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
        {node && (
          <p className="panel-hint">
            保存为新版本，当前节点采用新版本；其他画布仍引用原版本。
          </p>
        )}
        {(error || fileError) && (
          <p role="alert" className="resource-error">
            {error || fileError}
          </p>
        )}
      </div>
      <div className="modal-footer">
        <button className="button small" onClick={onClose}>
          取消
        </button>
        <button
          className="button small primary"
          disabled={busy || loading || !name.trim()}
          onClick={save}
        >
          {busy && <Loader2 size={14} className="spin" />}保存文档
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
      title={documentsOnly ? "引用已有文档" : "从资源库添加"}
      onClose={onClose}
      wide
    >
      <div className="modal-body">
        <div className="resource-library-filters">
          <input
            aria-label="搜索资源库"
            autoFocus
            placeholder="搜索名称或标签…"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
          />
          {!documentsOnly && (
            <select
              aria-label="资源类型"
              value={kind}
              onChange={(e) => setKind(e.target.value)}
            >
              <option value="all">全部类型</option>
              {[
                ["document", "文档"],
                ["image", "图片"],
                ["video", "视频"],
                ["model", "3D 模型"],
                ["audio", "音频"],
                ["source", "源文件"],
              ].map(([v, label]) => (
                <option value={v} key={v}>
                  {label}
                </option>
              ))}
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
                  (!guard.isActive() ||
                    guard.projectId !== snapshot.project.id)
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
                ? "没有匹配的资源。"
                : documentsOnly
                  ? "项目内还没有文档，先新建文档或上传 Markdown 文件。"
                  : "资源库为空，先上传素材或创建资源。"}
            </p>
          )}
        </div>
        {error && (
          <p role="alert" className="resource-error">
            {error}
          </p>
        )}
        <p className="panel-hint">
          添加的是固定版本引用，同一资源可在多张画布复用。
        </p>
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
  const [revisionId, setRevisionId] = useState(asset.latestRevisionId);
  return (
    <div className="resource-library-row">
      <FileText size={20} />
      <span>
        <strong>{asset.name}</strong>
        <small>
          {asset.kind} · {asset.revisions.length} 个版本
        </small>
      </span>
      <select
        aria-label={`${asset.name}版本`}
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
        添加引用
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
  const [name, setName] = useState(`新${generationLabels[kind]}`),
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
    call("generation_capabilities", {})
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
    <ResourceDialog title={`制作${generationLabels[kind]}`} onClose={onClose}>
      <div className="modal-body">
        <label className="field">
          资源名称
          <input
            aria-label="资源名称"
            autoFocus
            value={name}
            maxLength={120}
            disabled={!!createdTask.current}
            onChange={(e) => setName(e.target.value)}
          />
        </label>
        <label className="field">
          制作描述
          <textarea
            aria-label="制作描述"
            rows={5}
            placeholder={
              kind === "animation"
                ? "描述骨架类型、动作、是否原地播放…"
                : "描述用途、风格、内容与质量要求…"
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
              画幅
              <select
                aria-label="画幅"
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
              时长（秒）
              <input
                aria-label="时长（秒）"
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
              动作
              <input
                aria-label="动作"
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
              透明背景
            </label>
          )}
        </div>
        <div className="resource-references">
          <strong>参考素材与文字</strong>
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
                  ? "文本"
                  : `固定版本 ${s.assets.find((a) => a.id === n.data.assetId)?.revisions.find((r) => r.id === n.data.revisionId)?.number || "?"}`}
              </small>
            </label>
          ))}
          {!eligible.length && (
            <p className="panel-hint">
              可先添加参考图、文档或文本，也可以直接根据描述制作。
            </p>
          )}
        </div>
        {kind === "animation" && !hasModel && (
          <p role="alert" className="resource-error">
            选择一个 3D 模型作为动画输入。
          </p>
        )}
        <p className="panel-hint">
          通过本机 Codex
          和已配置工具制作。提示词、设置与参考版本会保存；模型服务的登录、费用与可用能力由对应工具检查。
        </p>
        {available === false && (
          <p role="alert" className="resource-error">
            本机 Codex 暂不可用，可以保存任务后继续。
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
          保存任务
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
          开始制作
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
    aspectRatio: "画幅比例",
    duration: "时长",
    durationSec: "时长",
    animation: "动作内容",
    transparent: "透明背景",
    transparentBackground: "透明背景",
    size: "分辨率",
    quality: "质量",
    style: "风格",
  };
  const formattedSettings = Object.entries(task.settings || {})
    .filter(([, value]) => value !== undefined && value !== null && value !== "")
    .map(([key, value]) => {
      const label = settingLabels[key] || key;
      let display: string;
      if (typeof value === "boolean") {
        display = value ? "开启" : "关闭";
      } else if (
        (key === "duration" || key === "durationSec") &&
        typeof value === "number"
      ) {
        display = `${value} 秒`;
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
          <span>{generationLabels[task.kind]}</span>
          <strong>{taskLabels[task.status]}</strong>
        </div>
        <Markdown text={task.prompt} />
        <p className="panel-hint">{task.summary}</p>
        <h3>固定输入</h3>
        {task.inputSnapshot.items.map((i, n) => (
          <p key={n}>
            {i.title}
            {i.version ? ` · v${i.version}` : " · 文本"}
          </p>
        ))}
        {!task.inputSnapshot.items.length && (
          <p className="panel-hint">根据文字描述制作。</p>
        )}
        {formattedSettings.length > 0 && (
          <>
            <h3>制作参数</h3>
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
          <p className="panel-hint">
            本次制作未自动完成。如已有外部生成的成品，可在下方直接采用并回填结果；系统不会自动重复提交已发出的远端任务。
          </p>
        )}
        <details className="task-technical-details">
          <summary>技术详情</summary>
          <div className="task-technical-body">
            <div>
              <span>任务 ID</span>
              <code className="mono">{task.id}</code>
            </div>
            {(task.status === "failed" || task.status === "interrupted") && (
              <div>
                <span>本地记录目录</span>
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
              采用已导入产物
              <select
                aria-label="采用已导入产物"
                value={adoptId}
                onChange={(e) => setAdoptId(e.target.value)}
              >
                <option value="">选择固定资源版本…</option>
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
              回填任务结果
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
            开始制作
          </button>
        )}
        {["draft", "running"].includes(task.status) && (
          <button
            className="button small"
            disabled={busy}
            onClick={() => action("generation_control", { action: "cancel" })}
          >
            停止本地制作
          </button>
        )}
        <button className="button small" onClick={onClose}>
          关闭
        </button>
      </div>
    </ResourceDialog>
  );
}
