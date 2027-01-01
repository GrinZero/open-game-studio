export interface VrmRenderFrameContext {
  now: number;
  delta: number;
  playing: boolean;
  forcePoseUpdate: boolean;
}

export interface VrmRenderControllerCallbacks {
  onRenderFrame: (ctx: VrmRenderFrameContext) => { cameraMoving: boolean };
  onLoopStateChange?: (active: boolean) => void;
  scheduleFrame?: (cb: (now: number) => void) => number;
  cancelFrame?: (id: number) => void;
  now?: () => number;
  settleFrameCount?: number;
}

export function createVrmRenderController(
  callbacks: VrmRenderControllerCallbacks,
) {
  const nowFn = callbacks.now ?? (() => performance.now());
  const scheduleFrame =
    callbacks.scheduleFrame ??
    ((cb: (now: number) => void) => window.requestAnimationFrame(cb));
  const cancelFrame =
    callbacks.cancelFrame ?? ((id: number) => window.cancelAnimationFrame(id));
  const defaultSettleFrames = callbacks.settleFrameCount ?? 2;

  let disposed = false;
  let playing = true;
  let pageVisible = true;
  let inViewport = true;
  let cameraInteracting = false;
  let needsRender = true;
  let poseDirty = true;
  let settleFrames = defaultSettleFrames;
  let loopActive = false;
  let rafId: number | null = null;
  let inTick = false;
  let previous = nowFn();
  let renderedFrames = 0;

  const canRun = () => !disposed && pageVisible && inViewport;
  const shouldKeepRunning = () =>
    canRun() &&
    (playing || cameraInteracting || needsRender || settleFrames > 0);

  const syncSchedule = () => {
    if (shouldKeepRunning()) {
      if (!loopActive) {
        // Always reset clock baseline on resume so delta never jumps after pause/background.
        previous = nowFn();
        loopActive = true;
        callbacks.onLoopStateChange?.(true);
      }
      // Never queue a second RAF while inside onFrame; onFrame schedules the next frame at its tail.
      if (!inTick && rafId === null) {
        rafId = scheduleFrame(onFrame);
      }
    } else {
      if (rafId !== null) {
        cancelFrame(rafId);
        rafId = null;
      }
      if (loopActive) {
        loopActive = false;
        callbacks.onLoopStateChange?.(false);
      }
    }
  };

  function onFrame(now: number) {
    rafId = null;
    if (!canRun()) {
      syncSchedule();
      return;
    }
    inTick = true;
    try {
      const delta = Math.min(Math.max(0, (now - previous) / 1000), 0.1);
      previous = now;
      // Separate explicit forced pose refreshes (seek/motion/load) from routine playback.
      const forcePoseUpdate = poseDirty;
      needsRender = false;
      poseDirty = false;
      const { cameraMoving } = callbacks.onRenderFrame({
        now,
        delta,
        playing,
        forcePoseUpdate,
      });
      renderedFrames++;
      if (!playing) {
        if (cameraInteracting || cameraMoving) {
          settleFrames = defaultSettleFrames;
        } else if (settleFrames > 0) {
          settleFrames--;
        }
      }
    } finally {
      inTick = false;
    }
    // Tail-schedule next frame ONLY if still needed after this frame completes.
    syncSchedule();
  }

  return {
    get loopActive() {
      return loopActive;
    },
    get hasScheduledFrame() {
      return rafId !== null;
    },
    get renderedFrames() {
      return renderedFrames;
    },
    get playing() {
      return playing;
    },
    requestRender(options?: { poseDirty?: boolean; settleFrames?: number }) {
      if (disposed) return;
      needsRender = true;
      if (options?.poseDirty) poseDirty = true;
      if (options?.settleFrames !== undefined) {
        settleFrames = Math.max(settleFrames, options.settleFrames);
      }
      syncSchedule();
    },
    setPlaying(value: boolean) {
      if (disposed) return;
      if (playing === value) {
        syncSchedule();
        return;
      }
      playing = value;
      if (playing) {
        previous = nowFn();
        needsRender = true;
      } else {
        needsRender = true;
        settleFrames = Math.max(settleFrames, 1);
      }
      syncSchedule();
    },
    setPageVisible(visible: boolean) {
      if (disposed || pageVisible === visible) return;
      pageVisible = visible;
      if (visible) {
        previous = nowFn();
        needsRender = true;
      }
      syncSchedule();
    },
    setInViewport(visible: boolean) {
      if (disposed || inViewport === visible) return;
      inViewport = visible;
      if (visible) {
        previous = nowFn();
        needsRender = true;
      }
      syncSchedule();
    },
    setCameraInteracting(interacting: boolean) {
      if (disposed) return;
      cameraInteracting = interacting;
      if (interacting) {
        needsRender = true;
        settleFrames = Math.max(settleFrames, defaultSettleFrames);
      } else {
        settleFrames = Math.max(settleFrames, defaultSettleFrames);
      }
      syncSchedule();
    },
    start() {
      syncSchedule();
    },
    dispose() {
      if (disposed) return;
      disposed = true;
      if (rafId !== null) {
        cancelFrame(rafId);
        rafId = null;
      }
      if (loopActive) {
        loopActive = false;
        callbacks.onLoopStateChange?.(false);
      }
    },
  };
}
