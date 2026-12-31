import {
  Suspense,
  lazy,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ComponentType,
  type ReactNode,
} from "react";
import { createPortal } from "react-dom";
import {
  FileText,
  FolderOpen,
  StickyNote,
  Image,
  Film,
  Box,
  PersonStanding,
  Upload,
  Music2,
  Code2,
  X,
  Loader2,
  AlertTriangle,
} from "lucide-react";
import { Handle, Position, type NodeProps } from "@xyflow/react";
import type {
  Asset,
  AssetRevision,
  GenerationKind,
  GenerationTask,
} from "../shared/types";
import { useAssetFileUrl } from "./api";
import {
  getLoadedMarkdownContent,
  loadMarkdownContent,
} from "./chunk-prefetch";
import { MarkdownErrorBoundary } from "./LazyBoundary";

export type AddResourceKind =
  | "document"
  | "existing-document"
  | "text"
  | GenerationKind
  | "upload"
  | "path"
  | "library"
  | "source";

export const resourceChoices: {
  kind: AddResourceKind;
  label: string;
  detail: string;
  icon: typeof FileText;
  section: string;
}[] = [
  {
    kind: "document",
    label: "文档",
    detail: "编写 Markdown 制作说明",
    icon: FileText,
    section: "文档",
  },
  {
    kind: "existing-document",
    label: "已有文档",
    detail: "引用项目内已有文档",
    icon: FolderOpen,
    section: "文档",
  },
  {
    kind: "text",
    label: "文本",
    detail: "可复用的提示词与便签",
    icon: StickyNote,
    section: "资源",
  },
  {
    kind: "image",
    label: "图片",
    detail: "根据描述与参考生成图片",
    icon: Image,
    section: "资源",
  },
  {
    kind: "video",
    label: "视频",
    detail: "根据描述与参考生成视频",
    icon: Film,
    section: "资源",
  },
  {
    kind: "model",
    label: "3D 模型",
    detail: "从文字或图片制作模型",
    icon: Box,
    section: "资源",
  },
  {
    kind: "animation",
    label: "3D 动画",
    detail: "给角色绑定骨架并添加动作",
    icon: PersonStanding,
    section: "资源",
  },
  {
    kind: "audio",
    label: "音频",
    detail: "制作音乐、音效或语音",
    icon: Music2,
    section: "资源",
  },
  {
    kind: "source",
    label: "源文件",
    detail: "导入代码或可编辑制作文件",
    icon: Code2,
    section: "资源",
  },
  {
    kind: "path",
    label: "引用本地路径",
    detail: "直接选择项目或本地文件路径，项目内零复制",
    icon: FolderOpen,
    section: "导入与引用",
  },
  {
    kind: "upload",
    label: "上传",
    detail: "从本机导入素材",
    icon: Upload,
    section: "导入与引用",
  },
  {
    kind: "library",
    label: "从资源库添加",
    detail: "复用项目资源的固定版本",
    icon: FolderOpen,
    section: "导入与引用",
  },
];

export const generationLabels: Record<GenerationKind, string> = {
  image: "图片",
  video: "视频",
  model: "3D 模型",
  animation: "3D 动画",
  audio: "音频",
};

export const taskLabels: Record<GenerationTask["status"], string> = {
  draft: "待制作",
  running: "制作中",
  succeeded: "已完成",
  failed: "制作失败",
  interrupted: "已中断",
  cancelled: "已停止",
};

export function ResourceMenu({
  position,
  onChoose,
  onClose,
}: {
  position: { x: number; y: number };
  onChoose: (kind: AddResourceKind) => void;
  onClose: () => void;
}) {
  const ref = useRef<HTMLDivElement>(null);
  const onCloseRef = useRef(onClose);
  onCloseRef.current = onClose;
  useEffect(() => {
    ref.current?.querySelector<HTMLButtonElement>("button")?.focus();
  }, []);
  useEffect(() => {
    const outside = (e: PointerEvent) => {
      if (!ref.current?.contains(e.target as Node)) onCloseRef.current();
    };
    document.addEventListener("pointerdown", outside, true);
    return () => document.removeEventListener("pointerdown", outside, true);
  }, []);
  return createPortal(
    <div
      ref={ref}
      className="resource-add-menu"
      role="menu"
      aria-label="添加资源"
      style={{
        left: Math.max(8, Math.min(position.x, window.innerWidth - 308)),
        top: Math.max(8, Math.min(position.y, window.innerHeight - 610)),
      }}
      onKeyDown={(e) => {
        if (e.key === "Escape" || e.key === "Tab") {
          onClose();
          return;
        }
        if (["ArrowUp", "ArrowDown", "Home", "End"].includes(e.key)) {
          e.preventDefault();
          const buttons = Array.from(
            ref.current!.querySelectorAll<HTMLButtonElement>("button"),
          );
          const i = buttons.indexOf(
            document.activeElement as HTMLButtonElement,
          );
          buttons[
            e.key === "Home"
              ? 0
              : e.key === "End"
                ? buttons.length - 1
                : (i + (e.key === "ArrowDown" ? 1 : -1) + buttons.length) %
                  buttons.length
          ]?.focus();
        }
      }}
    >
      {resourceChoices.map((choice, i) => (
        <div key={choice.kind}>
          {(i === 0 || resourceChoices[i - 1].section !== choice.section) && (
            <div className="resource-menu-section">{choice.section}</div>
          )}
          <button
            role="menuitem"
            onClick={() => {
              onClose();
              onChoose(choice.kind);
            }}
          >
            <choice.icon size={19} />
            <span>
              <strong>{choice.label}</strong>
              <small>{choice.detail}</small>
            </span>
          </button>
        </div>
      ))}
    </div>,
    document.body,
  );
}

export function ResourceDialog({
  title,
  onClose,
  children,
  wide = false,
}: {
  title: string;
  onClose: () => void;
  children: ReactNode;
  wide?: boolean;
}) {
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const dialog = ref.current;
    dialog?.showModal();
    return () => {
      if (dialog?.open) dialog.close();
    };
  }, []);
  return (
    <dialog
      ref={ref}
      className={
        wide ? "resource-dialog resource-dialog-wide" : "resource-dialog"
      }
      aria-label={title}
      onCancel={(e) => {
        e.preventDefault();
        onClose();
      }}
    >
      <div className="modal-head">
        <h2>{title}</h2>
        <button className="icon-button" aria-label="关闭" onClick={onClose}>
          <X size={18} />
        </button>
      </div>
      {children}
    </dialog>
  );
}

export function Markdown({ text }: { text: string }) {
  const [retryCount, setRetryCount] = useState(0);
  const [syncMarkdown] = useState<ComponentType<{ text: string }> | null>(
    () => getLoadedMarkdownContent()?.MarkdownContent ?? null,
  );
  const LazyMarkdown = useMemo(
    () => (syncMarkdown ? null : lazy(loadMarkdownContent)),
    [syncMarkdown, retryCount],
  );
  const SyncComponent = syncMarkdown;
  return (
    <div className="studio-markdown">
      <MarkdownErrorBoundary
        key={retryCount}
        text={text}
        onRetry={() => setRetryCount((n) => n + 1)}
      >
        {SyncComponent ? (
          <SyncComponent text={text} />
        ) : (
          <Suspense fallback={<pre className="markdown-fallback">{text}</pre>}>
            {LazyMarkdown ? <LazyMarkdown text={text} /> : null}
          </Suspense>
        )}
      </MarkdownErrorBoundary>
    </div>
  );
}

export function GenerationNode({ data, selected }: NodeProps) {
  const d = data as unknown as { title: string; task?: GenerationTask };
  const t = d.task;
  return (
    <div
      className={`studio-node generation-node ${selected ? "is-selected" : ""}`}
    >
      <Handle type="target" position={Position.Left} />
      <div className="node-heading">
        <span>{t ? generationLabels[t.kind] : "资源制作"}</span>
        {t?.status === "running" ? (
          <Loader2 size={15} className="spin" />
        ) : t?.status === "failed" ? (
          <AlertTriangle size={15} />
        ) : (
          <Box size={15} />
        )}
      </div>
      <strong>{d.title}</strong>
      <p>{t?.prompt}</p>
      <div className="generation-node-status">
        {t ? taskLabels[t.status] : "读取任务…"}
      </div>
      {t?.error && <small>{t.error}</small>}
    </div>
  );
}

export function CanvasDocumentPreview({
  projectId,
  revision,
}: {
  projectId: string;
  revision: AssetRevision;
}) {
  const { url, error } = useAssetFileUrl(projectId, revision.id);
  const [text, setText] = useState(""),
    [failed, setFailed] = useState(false);
  useEffect(() => {
    setText("");
    setFailed(false);
    if (!url) return;
    const ac = new AbortController();
    fetch(url, { signal: ac.signal })
      .then((r) => {
        if (!r.ok) throw new Error();
        return r.text();
      })
      .then((t) => setText(t.slice(0, 4000)))
      .catch(() => {
        if (!ac.signal.aborted) setFailed(true);
      });
    return () => ac.abort();
  }, [url]);
  return (
    <div className="canvas-document-preview nodrag nowheel">
      {error || failed ? (
        "无法读取文档"
      ) : text ? (
        <Markdown text={text} />
      ) : (
        "正在读取文档…"
      )}
    </div>
  );
}

export function CanvasMediaPreview({
  projectId,
  asset,
  revision,
  index,
}: {
  projectId: string;
  asset: Asset;
  revision: AssetRevision;
  index: number;
}) {
  const { url, error } = useAssetFileUrl(projectId, revision.id, index);
  const [failedUrl, setFailedUrl] = useState<string>();
  return (
    <div
      className="canvas-media-preview nodrag nowheel nopan"
      onPointerDown={(e) => e.stopPropagation()}
      onClick={(e) => e.stopPropagation()}
      onDoubleClick={(e) => e.stopPropagation()}
      onMouseDown={(e) => e.stopPropagation()}
    >
      {error || (url && failedUrl === url) ? (
        <span role="alert">无法播放媒体，请检查文件格式或编码</span>
      ) : !url ? (
        <Loader2 className="spin" size={20} />
      ) : revision.files[index]?.mime.startsWith("video/") ? (
        <video
          key={url}
          controls
          playsInline
          preload="metadata"
          src={url}
          aria-label={asset.name}
          onError={() => setFailedUrl(url)}
        />
      ) : (
        <>
          <Music2 size={32} />
          <audio
            key={url}
            onError={() => setFailedUrl(url)}
            controls
            preload="metadata"
            src={url}
            aria-label={asset.name}
          />
        </>
      )}
    </div>
  );
}
