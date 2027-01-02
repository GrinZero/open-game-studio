import assert from "node:assert/strict";
import { test } from "node:test";
import * as THREE from "three";
import {
  createVrmStage,
  type VrmStageRuntimeDeps,
} from "../src/ui/vrm-stage.js";

function createTestHarness() {
  let clock = 1000;
  let nextRafId = 1;
  const rafQueue = new Map<number, (now: number) => void>();
  const docListeners = new Map<string, Set<() => void>>();
  let visibilityState: DocumentVisibilityState = "visible";

  let activeRenderers = 0;
  let renderCalls = 0;
  let rendererDisposeCalls = 0;
  let contextLossCalls = 0;
  let controlsDisposeCalls = 0;
  let activeControlListeners = 0;
  let activeResizeObservers = 0;
  let activeIntersectionObservers = 0;
  let dampingMovesRemaining = 0;
  const vrmUpdateDeltas: number[] = [];
  const onTimeReports: number[] = [];
  let lastIntersectionCallback:
    | ((entries: Array<{ isIntersecting: boolean }>) => void)
    | undefined;
  let lastResizeCallback: (() => void) | undefined;

  const scheduleFrame = (cb: (now: number) => void): number => {
    const id = nextRafId++;
    rafQueue.set(id, cb);
    return id;
  };
  const cancelFrame = (id: number) => {
    rafQueue.delete(id);
  };
  const stepFrame = (dtMs = 1000 / 60): number => {
    clock += dtMs;
    const batch = [...rafQueue.entries()];
    rafQueue.clear();
    let executed = 0;
    for (const [, cb] of batch) {
      executed++;
      cb(clock);
    }
    return executed;
  };

  const makeHost = () => {
    const children: unknown[] = [];
    return {
      dataset: {} as Record<string, string>,
      append(el: unknown) {
        children.push(el);
      },
      getBoundingClientRect() {
        return { width: 640, height: 480 };
      },
      _children: children,
    } as unknown as HTMLDivElement;
  };

  const documentRef = {
    get visibilityState() {
      return visibilityState;
    },
    addEventListener(type: string, fn: () => void) {
      let set = docListeners.get(type);
      if (!set) {
        set = new Set();
        docListeners.set(type, set);
      }
      set.add(fn);
    },
    removeEventListener(type: string, fn: () => void) {
      docListeners.get(type)?.delete(fn);
    },
  } as unknown as NonNullable<VrmStageRuntimeDeps["documentRef"]>;

  class FakeResizeObserver {
    constructor(cb: () => void) {
      lastResizeCallback = cb;
    }
    observe() {
      activeResizeObservers++;
    }
    disconnect() {
      activeResizeObservers--;
    }
  }
  class FakeIntersectionObserver {
    constructor(cb: (entries: Array<{ isIntersecting: boolean }>) => void) {
      lastIntersectionCallback = cb;
    }
    observe() {
      activeIntersectionObservers++;
    }
    disconnect() {
      activeIntersectionObservers--;
    }
  }

  let controlEmitter: Map<string, Set<() => void>> = new Map();
  const deps: VrmStageRuntimeDeps = {
    scheduleFrame,
    cancelFrame,
    now: () => clock,
    documentRef,
    ResizeObserverCtor: FakeResizeObserver as unknown as typeof ResizeObserver,
    IntersectionObserverCtor:
      FakeIntersectionObserver as unknown as typeof IntersectionObserver,
    devicePixelRatio: 2,
    createRenderer: () => {
      activeRenderers++;
      let alive = true;
      const attrs: Record<string, string> = {};
      const domElement = {
        attributes: attrs,
        setAttribute(k: string, v: string) {
          attrs[k] = v;
        },
        remove() {},
      } as unknown as HTMLElement;
      return {
        domElement,
        outputColorSpace: "",
        setPixelRatio() {},
        setSize() {},
        render() {
          renderCalls++;
        },
        dispose() {
          if (alive) {
            alive = false;
            activeRenderers--;
            rendererDisposeCalls++;
          }
        },
        forceContextLoss() {
          contextLossCalls++;
        },
      };
    },
    createControls: (camera) => {
      controlEmitter = new Map();
      return {
        enableDamping: true,
        maxPolarAngle: Math.PI,
        minDistance: 0.5,
        maxDistance: 10,
        target: new THREE.Vector3(),
        update() {
          if (dampingMovesRemaining > 0) {
            dampingMovesRemaining--;
            camera.position.x += 0.05;
          }
        },
        dispose() {
          controlsDisposeCalls++;
        },
        addEventListener(type: string, listener: () => void) {
          let set = controlEmitter.get(type);
          if (!set) {
            set = new Set();
            controlEmitter.set(type, set);
          }
          set.add(listener);
          activeControlListeners++;
        },
        removeEventListener(type: string, listener: () => void) {
          if (controlEmitter.get(type)?.delete(listener)) {
            activeControlListeners--;
          }
        },
      };
    },
    loadVrm: async () => {
      const root = new THREE.Group();
      const mesh = new THREE.Mesh(
        new THREE.BoxGeometry(0.6, 1.7, 0.4),
        new THREE.MeshBasicMaterial(),
      );
      mesh.position.y = 0.85;
      root.add(mesh);
      const fakeVrm = {
        scene: root,
        meta: { metaVersion: "1" },
        humanoid: {
          resetNormalizedPose() {},
          getNormalizedBoneNode() {
            return new THREE.Object3D();
          },
        },
        springBoneManager: {
          joints: new Set([1, 2]),
          reset() {},
          update() {},
        },
        update(dt: number) {
          vrmUpdateDeltas.push(dt);
        },
      };
      return { scene: root, userData: { vrm: fakeVrm as unknown as never } };
    },
  };

  return {
    deps,
    makeHost,
    rafQueue,
    stepFrame,
    vrmUpdateDeltas,
    onTimeReports,
    get clock() {
      return clock;
    },
    advanceClock(ms: number) {
      clock += ms;
    },
    setDampingMoves(n: number) {
      dampingMovesRemaining = n;
    },
    emitControl(type: string) {
      for (const fn of controlEmitter.get(type) || []) fn();
    },
    setVisibility(state: DocumentVisibilityState) {
      visibilityState = state;
      for (const fn of docListeners.get("visibilitychange") || []) fn();
    },
    setIntersecting(isIntersecting: boolean) {
      lastIntersectionCallback?.([{ isIntersecting }]);
    },
    triggerResize() {
      lastResizeCallback?.();
    },
    stats: () => ({
      rafCount: rafQueue.size,
      renderCalls,
      activeRenderers,
      rendererDisposeCalls,
      contextLossCalls,
      controlsDisposeCalls,
      activeControlListeners,
      activeResizeObservers,
      activeIntersectionObservers,
      docVisibilityListeners: docListeners.get("visibilitychange")?.size ?? 0,
    }),
  };
}

test("Q11 P1-5：真实 VrmStage 自管单一 RAF——暂停收敛后队列严格为 0，恢复单帧只绘 1 次，播放期 onTime 节流", async () => {
  const h = createTestHarness();
  const host = h.makeHost();
  const stage = createVrmStage(
    host,
    "fake://model.vrm",
    () => {},
    (t) => h.onTimeReports.push(t),
    h.deps,
  );
  // 等待异步 VRM 加载完成
  await Promise.resolve();
  await Promise.resolve();

  // 1. 播放态连续渲染 60 帧（1 秒）：验证 onTime 节流为约 10 Hz（绝非 60 Hz 逐帧回调）
  h.onTimeReports.length = 0;
  for (let i = 0; i < 60; i++) {
    const executed = h.stepFrame(1000 / 60);
    assert.equal(executed, 1, "每帧严格只绘制 1 次");
  }
  assert.ok(
    h.onTimeReports.length >= 8 && h.onTimeReports.length <= 13,
    `播放 1 秒 onTime 应节流到约 10Hz，实测 ${h.onTimeReports.length} 次`,
  );

  // 2. 暂停并模拟 4 帧相机阻尼后静止 60 秒（3600 帧）：收敛后 RAF 队列必须严格为 0（彻底消除 Three.js 0.183.2 残留 RAF）
  h.setDampingMoves(4);
  stage.setPlaying(false);
  const beforePauseDraws = h.stats().renderCalls;
  for (let i = 0; i < 3600; i++) {
    if (h.rafQueue.size > 0) {
      h.stepFrame(1000 / 60);
    } else {
      h.advanceClock(1000 / 60);
    }
  }
  assert.equal(h.rafQueue.size, 0, "暂停阻尼收敛后 RAF 队列长度必须严格为 0");
  const pauseDraws = h.stats().renderCalls - beforePauseDraws;
  assert.ok(
    pauseDraws <= 10,
    `暂停后 60 秒静止绘制次数应仅含阻尼收敛帧，实测 ${pauseDraws} 次`,
  );

  // 3. 暂停状态下恢复播放：每显示帧严格只绘制 1 次（绝无双绘！）
  stage.setPlaying(true);
  assert.equal(h.rafQueue.size, 1, "恢复播放后 RAF 队列长度应严格为 1");
  const beforeResumeDraws = h.stats().renderCalls;
  const ran = h.stepFrame(1000 / 60);
  assert.equal(ran, 1);
  assert.equal(
    h.stats().renderCalls - beforeResumeDraws,
    1,
    "恢复后每帧只画 1 次",
  );

  // 4. 切后台 30 秒再回前台：隐藏期 RAF=0，恢复首帧重置 previous 防弹簧子步跳变
  h.setVisibility("hidden");
  assert.equal(h.rafQueue.size, 0);
  h.advanceClock(30_000);
  h.vrmUpdateDeltas.length = 0;
  h.setVisibility("visible");
  assert.equal(h.rafQueue.size, 1);
  h.stepFrame(16);
  const sumDelta = h.vrmUpdateDeltas.reduce((a, b) => a + b, 0);
  assert.ok(
    sumDelta <= 0.025,
    `切后台 30 秒恢复首帧累计 delta 必须重置，实测 ${sumDelta}`,
  );

  // 5. 离开视口暂停，重入视口恢复，且 50ms 掉帧保留多步弹簧子步（>=3 步）
  h.setIntersecting(false);
  assert.equal(h.rafQueue.size, 0);
  h.advanceClock(10_000);
  h.vrmUpdateDeltas.length = 0;
  h.setIntersecting(true);
  h.stepFrame(50);
  assert.ok(
    h.vrmUpdateDeltas.length >= 3,
    `50ms 帧应保留弹簧子步 (>=3)，实测 ${h.vrmUpdateDeltas.length}`,
  );

  // 6. 播放中直接 dispose：RAF 队列立刻归零，且移除所有监听与资源
  assert.equal(h.rafQueue.size, 1);
  stage.dispose();
  assert.equal(h.rafQueue.size, 0, "播放中 dispose 后 RAF 队列必须严格为 0");
  assert.equal(h.stats().activeRenderers, 0);
  assert.equal(h.stats().activeControlListeners, 0);
  assert.equal(h.stats().docVisibilityListeners, 0);
  assert.equal(h.stats().activeResizeObservers, 0);
  assert.equal(h.stats().activeIntersectionObservers, 0);
});

test("Q11 P1-8：真实 createVrmStage 20 次挂载/卸载零泄漏（且可证伪：不调 dispose 必有残留）", async () => {
  const h = createTestHarness();

  // 先证伪：创建一个不 dispose 的 stage，确认活跃 RAF / renderer / 监听器确实大于 0
  const leakedHost = h.makeHost();
  const leakedStage = createVrmStage(
    leakedHost,
    "fake://leak-probe.vrm",
    () => {},
    () => {},
    h.deps,
  );
  assert.equal(h.stats().rafCount, 1);
  assert.equal(h.stats().activeRenderers, 1);
  assert.ok(h.stats().docVisibilityListeners > 0);
  leakedStage.dispose();
  assert.equal(h.stats().rafCount, 0);
  assert.equal(h.stats().activeRenderers, 0);

  // 连续 20 次挂载 -> 切动作/暂停/拖动/seek -> 卸载
  for (let i = 0; i < 20; i++) {
    const host = h.makeHost();
    const stage = createVrmStage(
      host,
      `fake://model-${i}.vrm`,
      () => {},
      () => {},
      h.deps,
    );
    await Promise.resolve();
    await Promise.resolve();
    h.stepFrame(16);
    stage.setSettings({
      motion: "idle_breath_90f.vrma",
      physics: true,
      bones: true,
      wireframe: false,
    });
    stage.setPlaying(false);
    stage.seek(0.5);
    h.stepFrame(16);
    h.emitControl("start");
    h.stepFrame(16);
    h.emitControl("end");
    h.triggerResize();
    h.stepFrame(16);
    stage.dispose();
  }

  const s = h.stats();
  assert.equal(s.rafCount, 0, "20 次挂卸后 RAF 队列必须归零");
  assert.equal(s.activeRenderers, 0, "20 次挂卸后活动 renderer 必须归零");
  assert.equal(
    s.activeControlListeners,
    0,
    "20 次挂卸后 controls 监听必须归零",
  );
  assert.equal(
    s.docVisibilityListeners,
    0,
    "20 次挂卸后 visibilitychange 监听必须归零",
  );
  assert.equal(
    s.activeResizeObservers,
    0,
    "20 次挂卸后 ResizeObserver 必须归零",
  );
  assert.equal(
    s.activeIntersectionObservers,
    0,
    "20 次挂卸后 IntersectionObserver 必须归零",
  );
  assert.equal(s.rendererDisposeCalls, 21);
  assert.equal(s.contextLossCalls, 21);
});
