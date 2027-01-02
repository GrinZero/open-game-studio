import { useEffect, useRef, useState } from "react";
import {
  Bone,
  Grid2X2,
  Pause,
  Play,
  RotateCcw,
  Upload,
} from "lucide-react";
import type { StageSettings, StageStatus, VrmStage } from "./vrm-stage";
import {
  getTestMotionLabel,
  TEST_DURATION,
  TEST_MOTIONS,
  type TestMotion,
} from "./vrm-test-motion";
import { PreviewState } from "./PreviewState";
import { useLocale } from "./i18n";

export type VrmViewerSettings = {
  motionClip: string;
  physicsEnabled: boolean;
  showBones: boolean;
  wireframe: boolean;
};
export function VrmPreview({
  src,
  name,
  initialSettings,
  onSettingsChange,
  onRetry,
}: {
  src: string;
  name: string;
  initialSettings: VrmViewerSettings;
  onSettingsChange: (change: Partial<VrmViewerSettings>) => void;
  onRetry?: () => void;
}) {
  const { locale, t } = useLocale();
  const hostRef = useRef<HTMLDivElement>(null);
  const stageRef = useRef<VrmStage | null>(null);
  const [stageAttempt, setStageAttempt] = useState(0);
  const [motion, setMotion] = useState(
    initialSettings.motionClip in TEST_MOTIONS
      ? initialSettings.motionClip
      : "walk_cycle_90f.vrma",
  );
  const [physics, setPhysics] = useState(initialSettings.physicsEnabled);
  const [bones, setBones] = useState(initialSettings.showBones);
  const [wireframe, setWireframe] = useState(initialSettings.wireframe);
  const [playing, setPlaying] = useState(true);
  const [time, setTime] = useState(0);
  const [customName, setCustomName] = useState("");
  const [importing, setImporting] = useState(false);
  const [importError, setImportError] = useState("");
  const [status, setStatus] = useState<StageStatus>({
    phase: "loading",
    message: "",
    springJoints: 0,
    duration: TEST_DURATION,
  });
  const current = useRef({
    settings: { motion, physics, bones, wireframe } as StageSettings,
    playing,
  });
  useEffect(() => {
    current.current.settings = { motion, physics, bones, wireframe };
    stageRef.current?.setSettings(current.current.settings);
  }, [motion, physics, bones, wireframe]);
  useEffect(() => {
    current.current.playing = playing;
    stageRef.current?.setPlaying(playing);
  }, [playing]);
  useEffect(() => {
    stageRef.current?.setLocale(locale);
  }, [locale]);
  useEffect(() => {
    let active = true;
    let stage: VrmStage | undefined;
    setStatus({
      phase: "loading",
      message: "",
      springJoints: 0,
      duration: TEST_DURATION,
    });
    setTime(0);
    import("./vrm-stage")
      .then(({ createVrmStage }) => {
        if (!active || !hostRef.current) return;
        stage = createVrmStage(
          hostRef.current,
          src,
          (status) => {
            if (active) setStatus(status);
          },
          (time) => {
            if (active) setTime(time);
          },
        );
        stage.setSettings(current.current.settings);
        stage.setPlaying(current.current.playing);
        stageRef.current = stage;
      })
      .catch((error) => {
        if (active)
          setStatus({
            phase: "error",
            message: t("vrm.startFailed", {
              message: error instanceof Error ? error.message : String(error),
            }),
            duration: TEST_DURATION,
            springJoints: 0,
          });
      });
    return () => {
      active = false;
      stageRef.current = null;
      stage?.dispose();
    };
  }, [src, stageAttempt]);
  const handleRetry = () => {
    setStageAttempt((count) => count + 1);
    onRetry?.();
  };
  const loaded = status.phase === "ready";
  const frames = Math.max(1, Math.round(status.duration * 30));
  const frame = Math.min(frames, Math.floor(time * 30) + 1);
  return (
    <section
      className="vrm-preview"
      aria-label={t("vrm.sectionAria", { name })}
    >
      <div className="vrm-preview-toolbar">
        <label className="vrm-motion-field">
          <span>{t("vrm.testMotion")}</span>
          <select
            aria-label={t("vrm.testMotion")}
            value={motion}
            disabled={importing}
            onChange={(event) => {
              const value = event.target.value;
              setMotion(value);
              setCustomName("");
              setImportError("");
              setPlaying(true);
              stageRef.current?.seek(0);
              onSettingsChange({ motionClip: value });
            }}
          >
            {(Object.keys(TEST_MOTIONS) as TestMotion[]).map((value) => (
              <option value={value} key={value}>
                {t("vrm.builtinOption", {
                  label: getTestMotionLabel(value, locale),
                })}
              </option>
            ))}
            {customName && <option value="__custom">{customName}</option>}
          </select>
        </label>
        <label
          className={`button small vrm-import ${!loaded || importing ? "is-disabled" : ""}`}
        >
          <Upload size={14} />
          {importing ? t("vrm.loadingMotion") : t("vrm.loadVrma")}
          <input
            type="file"
            accept=".vrma"
            aria-label={t("vrm.loadCustomVrmaAria")}
            disabled={!loaded || importing}
            onChange={async (event) => {
              const file = event.target.files?.[0];
              event.target.value = "";
              if (!file || !stageRef.current) return;
              setImporting(true);
              setImportError("");
              try {
                if (await stageRef.current.loadVrma(file)) {
                  setCustomName(file.name);
                  setMotion("__custom");
                  setPlaying(true);
                }
              } catch {
                setImportError(t("vrm.vrmaImportError"));
              } finally {
                setImporting(false);
              }
            }}
          />
        </label>
      </div>
      <div className="vrm-preview-viewport">
        <div ref={hostRef} className="vrm-render-host" />
        {loaded && (
          <>
            <span className="vrm-playback-badge" role="status">
              <i className={playing ? "is-playing" : ""} />
              {playing ? t("vrm.playing") : t("vrm.paused")} ·{" "}
              {motion === "__custom"
                ? customName
                : getTestMotionLabel(motion as TestMotion, locale)}
            </span>
            <span className="vrm-viewport-hint">{t("vrm.viewportHint")}</span>
          </>
        )}
        {!loaded && (
          <PreviewState
            kind={status.phase === "error" ? "error" : "loading"}
            overlay
            className="vrm-preview-message"
            message={status.message || t("vrm.loadingSkeleton")}
            onRetry={status.phase === "error" ? handleRetry : undefined}
          />
        )}
      </div>
      <div className="vrm-playback-controls">
        <button
          className="button small"
          disabled={!loaded}
          aria-label={playing ? t("vrm.pauseTestAria") : t("vrm.playTestAria")}
          onClick={() => setPlaying(!playing)}
        >
          {playing ? <Pause size={14} /> : <Play size={14} />}
          {playing ? t("vrm.pause") : t("vrm.play")}
        </button>
        <input
          type="range"
          aria-label={t("vrm.progressAria")}
          min="0"
          max={frames - 1}
          step="1"
          value={Math.min(frames - 1, frame - 1)}
          disabled={!loaded}
          onChange={(event) => {
            setPlaying(false);
            stageRef.current?.seek(Number(event.target.value) / 30);
          }}
        />
        <output aria-label={t("vrm.currentFrameAria")}>
          {t("vrm.frameCounter", {
            frame: String(frame).padStart(2, "0"),
            total: frames,
          })}
        </output>
        <button
          className="button small"
          disabled={!loaded}
          aria-label={t("vrm.replayAria")}
          title={t("vrm.replayTitle")}
          onClick={() => {
            stageRef.current?.seek(0);
            setPlaying(true);
          }}
        >
          <RotateCcw size={14} />
        </button>
      </div>
      <div className="vrm-view-controls">
        <button
          className={`button small ${physics ? "primary" : ""}`}
          disabled={!loaded || !status.springJoints}
          aria-pressed={physics && !!status.springJoints}
          onClick={() => {
            setPhysics(!physics);
            onSettingsChange({ physicsEnabled: !physics });
          }}
        >
          {t("vrm.physics", {
            state: !loaded
              ? t("vrm.physicsLoading")
              : !status.springJoints
                ? t("vrm.physicsNone")
                : physics
                  ? t("modelPreview.stateOn")
                  : t("modelPreview.stateOff"),
          })}
        </button>
        <button
          className="button small"
          disabled={!loaded}
          aria-pressed={bones}
          onClick={() => {
            setBones(!bones);
            onSettingsChange({ showBones: !bones });
          }}
        >
          <Bone size={14} />
          {t("vrm.bones")}
        </button>
        <button
          className="button small"
          disabled={!loaded}
          aria-pressed={wireframe}
          onClick={() => {
            setWireframe(!wireframe);
            onSettingsChange({ wireframe: !wireframe });
          }}
        >
          <Grid2X2 size={14} />
          {t("vrm.wireframe")}
        </button>
        <button
          className="button small vrm-reset-view"
          disabled={!loaded}
          onClick={() => stageRef.current?.resetView()}
        >
          {t("vrm.resetView")}
        </button>
      </div>
      <p className="vrm-preview-note">
        {motion === "__custom" ? t("vrm.noteCustom") : t("vrm.noteBuiltin")}
        {loaded &&
          t("vrm.springJointsSuffix", { count: status.springJoints })}
      </p>
      {importError && (
        <p className="vrm-import-error" role="alert">
          {importError}
        </p>
      )}
    </section>
  );
}
