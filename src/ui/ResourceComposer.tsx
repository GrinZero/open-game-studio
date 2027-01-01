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
import {
  getGenerationLabel,
  getTaskLabel,
  translate,
  useLocale,
  type Locale,
  type TranslationKey,
} from "./i18n";

export { getGenerationLabel, getTaskLabel };

export type AddResourceKind =
  | "document"
  | "existing-document"
  | "text"
  | GenerationKind
  | "upload"
  | "path"
  | "library"
  | "source";

type ResourceChoiceSpec = {
  kind: AddResourceKind;
  labelKey: TranslationKey;
  detailKey: TranslationKey;
  icon: typeof FileText;
  sectionKey: TranslationKey;
};

const RESOURCE_CHOICE_SPECS: ResourceChoiceSpec[] = [
  {
    kind: "document",
    labelKey: "resource.choice.document.label",
    detailKey: "resource.choice.document.detail",
    icon: FileText,
    sectionKey: "resource.section.documents",
  },
  {
    kind: "existing-document",
    labelKey: "resource.choice.existingDocument.label",
    detailKey: "resource.choice.existingDocument.detail",
    icon: FolderOpen,
    sectionKey: "resource.section.documents",
  },
  {
    kind: "text",
    labelKey: "resource.choice.text.label",
    detailKey: "resource.choice.text.detail",
    icon: StickyNote,
    sectionKey: "resource.section.assets",
  },
  {
    kind: "image",
    labelKey: "resource.choice.image.label",
    detailKey: "resource.choice.image.detail",
    icon: Image,
    sectionKey: "resource.section.assets",
  },
  {
    kind: "video",
    labelKey: "resource.choice.video.label",
    detailKey: "resource.choice.video.detail",
    icon: Film,
    sectionKey: "resource.section.assets",
  },
  {
    kind: "model",
    labelKey: "resource.choice.model.label",
    detailKey: "resource.choice.model.detail",
    icon: Box,
    sectionKey: "resource.section.assets",
  },
  {
    kind: "animation",
    labelKey: "resource.choice.animation.label",
    detailKey: "resource.choice.animation.detail",
    icon: PersonStanding,
    sectionKey: "resource.section.assets",
  },
  {
    kind: "audio",
    labelKey: "resource.choice.audio.label",
    detailKey: "resource.choice.audio.detail",
    icon: Music2,
    sectionKey: "resource.section.assets",
  },
  {
    kind: "source",
    labelKey: "resource.choice.source.label",
    detailKey: "resource.choice.source.detail",
    icon: Code2,
    sectionKey: "resource.section.assets",
  },
  {
    kind: "path",
    labelKey: "resource.choice.path.label",
    detailKey: "resource.choice.path.detail",
    icon: FolderOpen,
    sectionKey: "resource.section.import",
  },
  {
    kind: "upload",
    labelKey: "resource.choice.upload.label",
    detailKey: "resource.choice.upload.detail",
    icon: Upload,
    sectionKey: "resource.section.import",
  },
  {
    kind: "library",
    labelKey: "resource.choice.library.label",
    detailKey: "resource.choice.library.detail",
    icon: FolderOpen,
    sectionKey: "resource.section.import",
  },
];

export function getResourceChoices(locale?: Locale) {
  return RESOURCE_CHOICE_SPECS.map((spec) => ({
    kind: spec.kind,
    label: translate(spec.labelKey, undefined, locale),
    detail: translate(spec.detailKey, undefined, locale),
    icon: spec.icon,
    section: translate(spec.sectionKey, undefined, locale),
  }));
}

export function ResourceMenu({
  position,
  onChoose,
  onClose,
}: {
  position: { x: number; y: number };
  onChoose: (kind: AddResourceKind) => void;
  onClose: () => void;
}) {
  const { locale, t } = useLocale();
  const choices = useMemo(() => getResourceChoices(locale), [locale]);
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
      aria-label={t("resource.menuLabel")}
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
      {choices.map((choice, i) => (
        <div key={choice.kind}>
          {(i === 0 || choices[i - 1].section !== choice.section) && (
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
  const { t } = useLocale();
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
        <button
          className="icon-button"
          aria-label={t("common.close")}
          onClick={onClose}
        >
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
  const { locale, t } = useLocale();
  const d = data as unknown as { title: string; task?: GenerationTask };
  const task = d.task;
  return (
    <div
      className={`studio-node generation-node ${selected ? "is-selected" : ""}`}
    >
      <Handle type="target" position={Position.Left} />
      <div className="node-heading">
        <span>
          {task
            ? getGenerationLabel(task.kind, locale)
            : t("resource.node.defaultHeading")}
        </span>
        {task?.status === "running" ? (
          <Loader2 size={15} className="spin" />
        ) : task?.status === "failed" ? (
          <AlertTriangle size={15} />
        ) : (
          <Box size={15} />
        )}
      </div>
      <strong>{d.title}</strong>
      <p>{task?.prompt}</p>
      <div className="generation-node-status">
        {task
          ? getTaskLabel(task.status, locale)
          : t("resource.node.loadingTask")}
      </div>
      {task?.error && <small>{task.error}</small>}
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
  const { t } = useLocale();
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
        t("resource.doc.readFailed")
      ) : text ? (
        <Markdown text={text} />
      ) : (
        t("resource.doc.loading")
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
  const { t } = useLocale();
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
        <span role="alert">{t("resource.media.playFailed")}</span>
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
