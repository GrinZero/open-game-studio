import { useEffect, useRef, useState, type ReactNode } from "react";
import { createPortal } from "react-dom";
import { X } from "lucide-react";
import studioIcon from "../../assets/icon.svg";
export { WorkbenchLoadingFallback } from "./WorkbenchFallback";

export const uuid = (p = "n") =>
  `${p}_${crypto.randomUUID?.() || Array.from(crypto.getRandomValues(new Uint8Array(16)), (byte) => byte.toString(16).padStart(2, "0")).join("")}`;

export const stamp = (s: string) =>
  new Date(s).toLocaleDateString("zh-CN", { month: "short", day: "numeric" });

export const engineName: Record<string, string> = {
  godot: "Godot",
  unity: "Unity",
  unreal: "Unreal",
  other: "通用",
};

export const kindName: Record<string, string> = {
  image: "图片",
  model: "3D 模型",
  document: "文档",
  source: "源文件",
  audio: "音频",
  video: "视频",
};

export const statusName: Record<string, string> = {
  pending: "等待前置",
  awaiting_agent: "等待 Codex",
  awaiting_manual: "等待提交",
  awaiting_review: "待审核",
  succeeded: "已完成",
  cancelled: "已取消",
  active: "进行中",
};

export function IconButton({
  children,
  label,
  onClick,
  disabled = false,
  expanded,
  controls,
}: {
  children: ReactNode;
  label: string;
  onClick: () => void;
  disabled?: boolean;
  expanded?: boolean;
  controls?: string;
}) {
  return (
    <button
      type="button"
      className="icon-button"
      title={label}
      aria-label={label}
      aria-expanded={expanded}
      aria-controls={controls}
      onClick={onClick}
      disabled={disabled}
    >
      {children}
    </button>
  );
}

// Follow the available iframe width, while allowing a manual override until
// the layout crosses the breakpoint again. No storage is needed in the sandbox.
export function useResponsivePanel(query: string, initialOpen?: boolean) {
  const [open, setOpen] = useState(
    () => initialOpen ?? !window.matchMedia(query).matches,
  );
  useEffect(() => {
    const media = window.matchMedia(query);
    const update = () => setOpen(!media.matches);
    media.addEventListener("change", update);
    return () => media.removeEventListener("change", update);
  }, [query]);
  return [open, setOpen] as const;
}

export function Badge({
  children,
  tone = "muted",
}: {
  children: ReactNode;
  tone?: string;
}) {
  return <span className={`badge ${tone}`}>{children}</span>;
}

export function Modal({
  title,
  children,
  onClose,
  className,
  dismissible = true,
  closeOnBackdrop = true,
  portal = false,
  stopPropagation = false,
  header,
}: {
  title: string;
  children: ReactNode;
  onClose: () => void;
  className?: string;
  dismissible?: boolean;
  closeOnBackdrop?: boolean;
  portal?: boolean;
  stopPropagation?: boolean;
  header?: ReactNode;
}) {
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const dialog = ref.current;
    if (dialog && !dialog.open) dialog.showModal();
    return () => {
      if (dialog?.open) dialog.close();
    };
  }, []);
  const content = (
    <dialog
      ref={ref}
      className={className}
      aria-label={title}
      onCancel={(event) => {
        event.preventDefault();
        if (dismissible) onClose();
      }}
      onPointerDown={
        stopPropagation ? (event) => event.stopPropagation() : undefined
      }
      onClick={(event) => {
        if (stopPropagation) event.stopPropagation();
        if (
          dismissible &&
          closeOnBackdrop &&
          event.target === event.currentTarget
        ) {
          onClose();
        }
      }}
    >
      {header !== undefined ? (
        header
      ) : (
        <div className="modal-head">
          <h2>{title}</h2>
          <IconButton label="关闭" onClick={onClose} disabled={!dismissible}>
            <X size={16} />
          </IconButton>
        </div>
      )}
      {children}
    </dialog>
  );
  return portal ? createPortal(content, document.body) : content;
}

export function Brand() {
  return (
    <div className="brand">
      <div className="brand-mark">
        <img src={studioIcon} width={22} height={22} alt="" />
      </div>
      <div className="brand-info">
        <span className="brand-name">Open Game Studio</span>
        <span className="brand-tag mono">FOR CODEX</span>
      </div>
    </div>
  );
}
