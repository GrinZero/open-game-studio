import { useEffect, useRef, useState, type ReactNode } from "react";
import { createPortal } from "react-dom";
import { AlertTriangle, X } from "lucide-react";
import studioIcon from "../../assets/icon.svg";
import {
  formatShortDate,
  getEngineName,
  getKindName,
  getStatusName,
  useLocale,
} from "./i18n";
export { WorkbenchLoadingFallback } from "./WorkbenchFallback";
export { getEngineName, getKindName, getStatusName };

export const ENGINE_IDS = ["godot", "unity", "unreal", "other"] as const;

export const uuid = (p = "n") =>
  `${p}_${crypto.randomUUID?.() || Array.from(crypto.getRandomValues(new Uint8Array(16)), (byte) => byte.toString(16).padStart(2, "0")).join("")}`;

export const stamp = formatShortDate;

export function LocaleSwitcher() {
  const { locale, toggleLocale, t } = useLocale();
  const label =
    locale === "zh-CN" ? t("locale.switchToEn") : t("locale.switchToZh");
  const text = locale === "zh-CN" ? t("locale.shortEn") : t("locale.shortZh");
  return (
    <button
      type="button"
      className="icon-button locale-switcher"
      title={label}
      aria-label={label}
      data-locale-toggle=""
      onClick={toggleLocale}
    >
      {text}
    </button>
  );
}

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
  error,
  onDismissError,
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
  error?: string;
  onDismissError?: () => void;
}) {
  const { t } = useLocale();
  const ref = useRef<HTMLDialogElement>(null);
  const errorRef = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const dialog = ref.current;
    if (dialog && !dialog.open) dialog.showModal();
    return () => {
      if (dialog?.open) dialog.close();
    };
  }, []);
  useEffect(() => {
    if (error) {
      errorRef.current?.scrollIntoView({ block: "nearest" });
    }
  }, [error]);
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
          <IconButton
            label={t("common.close")}
            onClick={onClose}
            disabled={!dismissible}
          >
            <X size={16} />
          </IconButton>
        </div>
      )}
      {error && (
        <div ref={errorRef} className="modal-error" role="alert">
          <AlertTriangle size={15} aria-hidden="true" />
          <div className="modal-error-text">{error}</div>
          {onDismissError && (
            <button
              type="button"
              className="modal-error-dismiss"
              onClick={onDismissError}
              aria-label={t("projects.closeError")}
            >
              <X size={14} />
            </button>
          )}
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
