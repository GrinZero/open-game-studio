export interface VrmRenderFrameContext {
  now: number;
  delta: number;
  playing: boolean;
  poseDirty: boolean;
}

export interface VrmRenderControllerCallbacks {
  setLoopActive: (active: boolean) => void;
  onRenderFrame: (ctx: VrmRenderFrameContext) => { cameraMoving: boolean };
  now?: () => number;
  settleFrameCount?: number;
}

export function createVrmRenderController(
  callbacks: VrmRenderControllerCallbacks,
) {
  const nowFn = callbacks.now ?? (() => performance.now());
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
  let previous = nowFn();
  let renderedFrames = 0;

  const canRun = () => !disposed && pageVisible && inViewport;

  const syncLoop = () => {
    const shouldRun =
      canRun() &&
      (playing || cameraInteracting || needsRender || settleFrames > 0);
    if (shouldRun && !loopActive) {
      // Always reset clock baseline on resume so delta never jumps after pause/background.
      previous = nowFn();
      loopActive = true;
      callbacks.setLoopActive(true);
    } else if (!shouldRun && loopActive) {
      loopActive = false;
      callbacks.setLoopActive(false);
    }
  };

  return {
    get loopActive() {
      return loopActive;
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
      syncLoop();
    },
    setPlaying(value: boolean) {
      if (disposed) return;
      if (playing === value) {
        syncLoop();
        return;
      }
      playing = value;
      if (playing) {
        previous = nowFn();
        poseDirty = true;
        needsRender = true;
      } else {
        needsRender = true;
        settleFrames = Math.max(settleFrames, 1);
      }
      syncLoop();
    },
    setPageVisible(visible: boolean) {
      if (disposed || pageVisible === visible) return;
      pageVisible = visible;
      if (visible) {
        previous = nowFn();
        needsRender = true;
      }
      syncLoop();
    },
    setInViewport(visible: boolean) {
      if (disposed || inViewport === visible) return;
      inViewport = visible;
      if (visible) {
        previous = nowFn();
        needsRender = true;
      }
      syncLoop();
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
      syncLoop();
    },
    tick(now: number): boolean {
      if (!canRun()) {
        syncLoop();
        return false;
      }
      const delta = Math.min(Math.max(0, (now - previous) / 1000), 0.1);
      previous = now;
      const framePoseDirty = poseDirty || playing;
      needsRender = false;
      poseDirty = false;
      const { cameraMoving } = callbacks.onRenderFrame({
        now,
        delta,
        playing,
        poseDirty: framePoseDirty,
      });
      renderedFrames++;
      if (!playing) {
        if (cameraInteracting || cameraMoving) {
          settleFrames = defaultSettleFrames;
        } else if (settleFrames > 0) {
          settleFrames--;
        }
        syncLoop();
      }
      return true;
    },
    start() {
      syncLoop();
    },
    dispose() {
      if (disposed) return;
      disposed = true;
      if (loopActive) {
        loopActive = false;
        callbacks.setLoopActive(false);
      }
    },
  };
}
