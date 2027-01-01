import {
  Component,
  Suspense,
  createElement,
  lazy,
  useMemo,
  useState,
  type ComponentType,
  type ReactNode,
} from "react";
import { AlertTriangle, RefreshCw, RotateCcw } from "lucide-react";
import { reloadWorkbench } from "./api";
import { translate, useLocale } from "./i18n";

export function isChunkLoadError(error: unknown): boolean {
  const message =
    error instanceof Error ? error.message : String(error ?? "");
  return /dynamically imported module|chunkloaderror|loading chunk|failed to fetch|importing a module script failed/i.test(
    message,
  );
}

export function ChunkErrorPanel({
  title,
  error,
  onRetry,
  onReload,
  onBack,
  onClose,
  compact = false,
}: {
  title: string;
  error?: unknown;
  onRetry?: () => void;
  onReload?: () => void;
  onBack?: () => void;
  onClose?: () => void;
  compact?: boolean;
}) {
  const { t } = useLocale();
  const detail = isChunkLoadError(error)
    ? t("error.chunkLoad")
    : error instanceof Error && error.message
      ? error.message
      : t("error.moduleLoadFallback");

  return (
    <div
      className={`workbench-chunk-error${compact ? " is-compact" : ""}`}
      role="alert"
    >
      <div className="workbench-chunk-error-head">
        <AlertTriangle size={18} />
        <strong>{title}</strong>
      </div>
      <p>{detail}</p>
      <div className="workbench-chunk-error-actions">
        {onRetry && (
          <button
            type="button"
            className="button small primary"
            onClick={onRetry}
          >
            <RotateCcw size={14} />
            {t("error.retryLoad")}
          </button>
        )}
        {onReload && (
          <button type="button" className="button small" onClick={onReload}>
            <RefreshCw size={14} />
            {t("error.refreshPage")}
          </button>
        )}
        {onBack && (
          <button type="button" className="button small" onClick={onBack}>
            {t("nav.backToProjects")}
          </button>
        )}
        {onClose && (
          <button type="button" className="button small" onClick={onClose}>
            {t("common.close")}
          </button>
        )}
      </div>
    </div>
  );
}

type ChunkErrorBoundaryProps = {
  title: string;
  onRetry: () => void;
  onReload: () => void;
  onBack?: () => void;
  onClose?: () => void;
  compact?: boolean;
  children: ReactNode;
};

type ChunkErrorBoundaryState = {
  error: unknown;
};

export class ChunkErrorBoundary extends Component<
  ChunkErrorBoundaryProps,
  ChunkErrorBoundaryState
> {
  state: ChunkErrorBoundaryState = { error: undefined };

  static getDerivedStateFromError(error: unknown): ChunkErrorBoundaryState {
    return { error };
  }

  override render() {
    if (this.state.error !== undefined) {
      return (
        <ChunkErrorPanel
          title={this.props.title}
          error={this.state.error}
          compact={this.props.compact}
          onRetry={() => {
            this.setState({ error: undefined });
            this.props.onRetry();
          }}
          onReload={this.props.onReload}
          onBack={this.props.onBack}
          onClose={this.props.onClose}
        />
      );
    }
    return this.props.children;
  }
}

type MarkdownErrorBoundaryProps = {
  text: string;
  onRetry: () => void;
  children: ReactNode;
};

type MarkdownErrorBoundaryState = {
  hasError: boolean;
};

export class MarkdownErrorBoundary extends Component<
  MarkdownErrorBoundaryProps,
  MarkdownErrorBoundaryState
> {
  state: MarkdownErrorBoundaryState = { hasError: false };

  static getDerivedStateFromError(): MarkdownErrorBoundaryState {
    return { hasError: true };
  }

  override render() {
    if (this.state.hasError) {
      return (
        <div className="markdown-error-fallback">
          <pre className="markdown-fallback">{this.props.text}</pre>
          <button
            type="button"
            className="text-button"
            onClick={() => {
              this.setState({ hasError: false });
              this.props.onRetry();
            }}
          >
            {translate("error.retryMarkdown")}
          </button>
        </div>
      );
    }
    return this.props.children;
  }
}

/**
 * Stable lazy view host that:
 * 1. Locks mount mode (sync vs lazy) for the lifetime of this view instance so
 *    parent re-renders (e.g. theme toggles or live sync) never swap subtree
 *    element types and discard unsaved form drafts.
 * 2. Wraps rendering in a local ChunkErrorBoundary so chunk 404/network errors
 *    stay recoverable without unmounting #root.
 * 3. Recreates a fresh React.lazy instance on explicit retry so a rejected
 *    module promise never permanently poisons recovery.
 */
export function StableLazyView<P extends object>({
  getLoaded,
  load,
  fallback,
  errorTitle,
  onBack,
  onClose,
  compactError = false,
  componentProps,
}: {
  getLoaded: () => ComponentType<P> | undefined;
  load: () => Promise<{ default: ComponentType<P> }>;
  fallback: ReactNode;
  errorTitle: string;
  onBack?: () => void;
  onClose?: () => void;
  compactError?: boolean;
  componentProps: P;
}) {
  const [retryCount, setRetryCount] = useState(0);
  const [syncComponent] = useState<ComponentType<P> | null>(
    () => getLoaded() ?? null,
  );
  const LazyComponent = useMemo(
    () => (syncComponent ? null : lazy(load)),
    // Intentionally recreate lazy() only when the user clicks retry.
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [syncComponent, retryCount],
  );

  return (
    <ChunkErrorBoundary
      key={retryCount}
      title={errorTitle}
      compact={compactError}
      onRetry={() => setRetryCount((n) => n + 1)}
      onReload={() => {
        void reloadWorkbench().catch(() => window.location.reload());
      }}
      onBack={onBack}
      onClose={onClose}
    >
      {syncComponent ? (
        createElement(syncComponent, componentProps)
      ) : (
        <Suspense fallback={fallback}>
          {LazyComponent ? createElement(LazyComponent, componentProps) : null}
        </Suspense>
      )}
    </ChunkErrorBoundary>
  );
}
