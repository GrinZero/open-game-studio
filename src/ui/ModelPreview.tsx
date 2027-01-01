import { useEffect, useRef, useState } from "react";
import { Maximize2, X } from "lucide-react";
import { PreviewState } from "./PreviewState";
import { Modal } from "./ui-primitives";
import { useI18n } from "./i18n";

type ViewerElement = HTMLElement & {
  loaded?: boolean;
  availableAnimations?: string[];
  cameraOrbit: string;
  cameraTarget: string;
  fieldOfView: string;
};

export function ModelPreview({
  src,
  name,
  interactive = true,
  detailed = false,
  onRetry,
}: {
  src: string;
  name: string;
  interactive?: boolean;
  detailed?: boolean;
  onRetry?: () => void;
}) {
  const [remountKey, setRemountKey] = useState(0);
  const handleRetry = () => {
    setRemountKey((count) => count + 1);
    onRetry?.();
  };
  // A different immutable asset version or retry gets its own load and animation state.
  return (
    <ModelPreviewContent
      key={`${src}:${remountKey}`}
      src={src}
      name={name}
      interactive={interactive}
      detailed={detailed}
      onRetry={handleRetry}
    />
  );
}

function ModelPreviewContent({
  src,
  name,
  interactive,
  detailed,
  onRetry,
}: {
  src: string;
  name: string;
  interactive: boolean;
  detailed: boolean;
  onRetry: () => void;
}) {
  const { t } = useI18n();
  const [expanded, setExpanded] = useState(false);
  const [rotating, setRotating] = useState(true);
  const [playing, setPlaying] = useState(true);
  const viewerRef = useRef<ViewerElement>(null);
  const [ready, setReady] = useState(!!customElements.get("model-viewer"));
  const [loaded, setLoaded] = useState(false);
  const [progress, setProgress] = useState(0);
  const [error, setError] = useState("");
  const [clips, setClips] = useState<string[]>([]);
  const [clip, setClip] = useState("");

  useEffect(() => {
    if (ready) return;
    let active = true;
    import("@google/model-viewer")
      .then(() => {
        if (active) setReady(true);
      })
      .catch(() => {
        if (active) setError(t("modelPreview.viewerLoadError"));
      });
    return () => {
      active = false;
    };
  }, [ready]);

  useEffect(() => {
    const viewer = viewerRef.current;
    if (!ready || !viewer) return;
    const onLoad = () => {
      setLoaded(true);
      setError("");
      setClips(viewer.availableAnimations || []);
    };
    const onProgress = (event: Event) => {
      const total = (event as CustomEvent<{ totalProgress: number }>).detail
        ?.totalProgress;
      if (typeof total === "number")
        setProgress(Math.min(1, Math.max(0, total)));
    };
    const onError = (event: Event) => {
      const type = (event as CustomEvent<{ type?: string }>).detail?.type;
      setError(
        type === "webglcontextlost"
          ? t("modelPreview.webglLost")
          : t("modelPreview.loadError"),
      );
    };
    viewer.addEventListener("load", onLoad);
    viewer.addEventListener("progress", onProgress);
    viewer.addEventListener("error", onError);
    if (viewer.loaded) onLoad();
    return () => {
      viewer.removeEventListener("load", onLoad);
      viewer.removeEventListener("progress", onProgress);
      viewer.removeEventListener("error", onError);
    };
  }, [ready]);

  return (
    <div
      className={`model-preview nodrag nowheel nopan ${detailed ? "is-detailed" : ""} ${interactive ? "is-interactive" : "is-passive"}`}
      onPointerDown={(event) => event.stopPropagation()}
      onClick={(event) => event.stopPropagation()}
      onDoubleClick={(event) => event.stopPropagation()}
    >
      {ready && (
        <model-viewer
          ref={viewerRef}
          src={src}
          alt={name}
          loading="eager"
          camera-controls={interactive || undefined}
          auto-rotate={rotating || undefined}
          autoplay={playing || undefined}
          animation-name={clip || undefined}
          interaction-prompt="none"
          shadow-intensity="1"
          exposure="1.0"
          environment-image="neutral"
          tabIndex={interactive ? 0 : -1}
          aria-hidden={interactive ? undefined : true}
        />
      )}
      {!detailed && (
        <button
          className="model-preview-expand"
          aria-label={t("modelPreview.expandAria", { name })}
          title={t("modelPreview.expandTitle")}
          onClick={() => setExpanded(true)}
        >
          <Maximize2 size={16} />
        </button>
      )}
      {expanded && (
        <Modal
          title={t("modelPreview.dialogTitle", { name })}
          className="model-preview-dialog"
          portal
          stopPropagation
          onClose={() => setExpanded(false)}
          header={
            <header>
              <strong>{name}</strong>
              <button
                aria-label={t("modelPreview.closeAria")}
                onClick={() => setExpanded(false)}
              >
                <X size={20} />
              </button>
            </header>
          }
        >
          <ModelPreview src={src} name={name} detailed />
        </Modal>
      )}
      {detailed && (
        <div className="model-preview-tools">
          <button
            aria-pressed={rotating}
            onClick={() => setRotating(!rotating)}
          >
            {rotating
              ? t("modelPreview.autoRotateOn")
              : t("modelPreview.autoRotateOff")}
          </button>
          <button
            disabled={!clips.length}
            aria-pressed={playing}
            onClick={() => {
              setPlaying(!playing);
              const viewer = viewerRef.current as ViewerElement & {
                play(): void;
                pause(): void;
              };
              if (playing) viewer?.pause();
              else viewer?.play();
            }}
          >
            {playing
              ? t("modelPreview.pauseAnimation")
              : t("modelPreview.playAnimation")}
          </button>
          <button
            onClick={() => {
              const viewer = viewerRef.current;
              if (viewer) {
                viewer.cameraOrbit = "0deg 75deg auto";
                viewer.cameraTarget = "auto auto auto";
                viewer.fieldOfView = "auto";
              }
            }}
          >
            {t("modelPreview.resetView")}
          </button>
        </div>
      )}
      {(error || !loaded) && (
        <PreviewState
          kind={error ? "error" : "loading"}
          overlay
          compact
          className="model-preview-state"
          message={
            error ||
            (!ready
              ? t("modelPreview.loadingViewer")
              : progress > 0
                ? t("modelPreview.loadingProgress", {
                    percent: Math.round(progress * 100),
                  })
                : t("modelPreview.loadingModel"))
          }
          onRetry={error ? onRetry : undefined}
        />
      )}
      {loaded && !error && (
        <>
          <span className="model-preview-hint">
            {interactive
              ? t("modelPreview.hintInteractive")
              : t("modelPreview.hintPassive")}
          </span>
          {clips.length > 1 && (
            <select
              className="model-preview-clips nodrag nowheel nopan"
              aria-label={t("modelPreview.animationAria", { name })}
              value={clip || clips[0]}
              onPointerDown={(event) => event.stopPropagation()}
              onClick={(event) => event.stopPropagation()}
              onChange={(event) => setClip(event.target.value)}
            >
              {clips.map((name) => (
                <option key={name} value={name}>
                  {name}
                </option>
              ))}
            </select>
          )}
        </>
      )}
    </div>
  );
}

declare module "react" {
  namespace JSX {
    interface IntrinsicElements {
      "model-viewer": React.DetailedHTMLProps<
        React.HTMLAttributes<ViewerElement>,
        ViewerElement
      > & {
        src: string;
        alt: string;
        loading?: string;
        "camera-controls"?: boolean;
        "auto-rotate"?: boolean;
        autoplay?: boolean;
        "animation-name"?: string;
        "interaction-prompt"?: string;
        "shadow-intensity"?: string;
        exposure?: string;
        "environment-image"?: string;
      };
    }
  }
}
