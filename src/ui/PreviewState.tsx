import type { ReactNode } from "react";
import { AlertTriangle, FileText, Loader2, RotateCcw } from "lucide-react";

export type PreviewStateKind = "loading" | "error" | "empty";

export interface PreviewStateProps {
  kind: PreviewStateKind;
  message: ReactNode;
  detail?: ReactNode;
  onRetry?: () => void;
  retryLabel?: string;
  icon?: ReactNode;
  className?: string;
  compact?: boolean;
  overlay?: boolean;
}

export function PreviewState({
  kind,
  message,
  detail,
  onRetry,
  retryLabel = "重试",
  icon,
  className = "",
  compact = false,
  overlay = false,
}: PreviewStateProps) {
  const iconSize = compact ? 16 : 20;
  const resolvedIcon =
    icon ??
    (kind === "error" ? (
      <AlertTriangle size={iconSize} aria-hidden="true" />
    ) : kind === "loading" ? (
      <Loader2 className="spin" size={iconSize} aria-hidden="true" />
    ) : (
      <FileText size={iconSize} aria-hidden="true" />
    ));

  const classes = [
    "preview-state",
    `is-${kind}`,
    overlay ? "is-overlay" : "",
    compact ? "is-compact" : "",
    className,
  ]
    .filter(Boolean)
    .join(" ");

  return (
    <div className={classes} role={kind === "error" ? "alert" : "status"}>
      {resolvedIcon}
      <span className="preview-state-message">{message}</span>
      {detail ? <span className="preview-state-detail">{detail}</span> : null}
      {kind === "error" && onRetry ? (
        <button
          type="button"
          className="button small preview-state-retry nodrag nowheel nopan"
          onPointerDown={(event) => event.stopPropagation()}
          onClick={(event) => {
            event.stopPropagation();
            onRetry();
          }}
        >
          <RotateCcw size={13} aria-hidden="true" />
          <span>{retryLabel}</span>
        </button>
      ) : null}
    </div>
  );
}
