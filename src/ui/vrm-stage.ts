import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import {
  VRMLoaderPlugin,
  VRMUtils,
  type VRM,
  type VRMHumanBoneName,
} from "@pixiv/three-vrm";
import {
  createVRMAnimationClip,
  VRMAnimationLoaderPlugin,
  type VRMAnimation,
} from "@pixiv/three-vrm-animation";
import { sampleTestPose, TEST_DURATION } from "./vrm-test-motion";
import { createVrmRenderController } from "./vrm-render-controller";
import { translate, type Locale } from "./i18n";

export type StageSettings = {
  motion: string;
  physics: boolean;
  bones: boolean;
  wireframe: boolean;
};
export type StageStatus = {
  phase: "loading" | "ready" | "error";
  message: string;
  springJoints: number;
  duration: number;
};

export interface VrmStageRuntimeDeps {
  createRenderer?: () => {
    domElement: HTMLElement;
    outputColorSpace: string;
    setPixelRatio(r: number): void;
    setSize(w: number, h: number, updateStyle?: boolean): void;
    render(scene: THREE.Scene, camera: THREE.Camera): void;
    dispose(): void;
    forceContextLoss(): void;
  };
  createControls?: (
    camera: THREE.PerspectiveCamera,
    domElement: HTMLElement,
  ) => {
    enableDamping: boolean;
    maxPolarAngle: number;
    minDistance: number;
    maxDistance: number;
    target: THREE.Vector3;
    update(): boolean | void;
    dispose(): void;
    addEventListener(type: string, listener: () => void): void;
    removeEventListener(type: string, listener: () => void): void;
  };
  loadVrm?: (src: string) => Promise<{ scene: THREE.Object3D; userData: { vrm?: VRM } }>;
  scheduleFrame?: (cb: (now: number) => void) => number;
  cancelFrame?: (id: number) => void;
  now?: () => number;
  documentRef?: Pick<
    Document,
    "visibilityState" | "addEventListener" | "removeEventListener"
  >;
  ResizeObserverCtor?: typeof ResizeObserver;
  IntersectionObserverCtor?: typeof IntersectionObserver;
  devicePixelRatio?: number;
}

const CAMERA_EPSILON_SQ = 1e-8;

export function createVrmStage(
  host: HTMLDivElement,
  src: string,
  onStatus: (s: StageStatus) => void,
  onTime: (t: number) => void,
  deps?: VrmStageRuntimeDeps,
) {
  const scene = new THREE.Scene();
  const renderer = deps?.createRenderer
    ? deps.createRenderer()
    : new THREE.WebGLRenderer({ antialias: true, alpha: true });
  const dpr =
    deps?.devicePixelRatio ??
    (typeof window !== "undefined" ? window.devicePixelRatio : 1);
  renderer.setPixelRatio(Math.min(dpr, 2));
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  host.append(renderer.domElement);
  renderer.domElement.setAttribute("aria-label", translate("vrm.canvasAria"));
  const camera = new THREE.PerspectiveCamera(32, 1, 0.01, 1000);
  const controls = deps?.createControls
    ? deps.createControls(camera, renderer.domElement)
    : new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.maxPolarAngle = Math.PI * 0.92;
  scene.add(new THREE.HemisphereLight(0xffffff, 0x8792a5, 2.4));
  const light = new THREE.DirectionalLight(0xffffff, 2.8);
  light.position.set(2, 4, 3);
  scene.add(light);
  const grid = new THREE.GridHelper(10, 40, 0x657080, 0x394250);
  scene.add(grid);

  let disposed = false;
  let contextLost = false;
  let vrm: VRM | undefined;
  let skeleton: THREE.SkeletonHelper | undefined;
  let mixer: THREE.AnimationMixer | undefined;
  let action: THREE.AnimationAction | undefined;
  let customClip: THREE.AnimationClip | undefined;
  let duration = TEST_DURATION;
  let time = 0;
  let settings: StageSettings = {
    motion: "walk_cycle_90f.vrma",
    physics: true,
    bones: false,
    wireframe: false,
  };
  let height = 1.7;
  let center = new THREE.Vector3(0, 0.85, 0);
  let rootY = 0;
  let rootRotation = 0;
  let loadId = 0;
  let lastReport = -Infinity;
  let hasLastCamera = false;
  const lastCameraPos = new THREE.Vector3();
  const lastCameraQuat = new THREE.Quaternion();
  const lastTarget = new THREE.Vector3();
  const wireMaterials: (THREE.Material & { wireframe: boolean })[] = [];

  const applyPose = () => {
    if (!vrm) return;
    if (mixer && action) mixer.setTime(time);
    else {
      vrm.humanoid.resetNormalizedPose();
      const pose = sampleTestPose(settings.motion, time);
      for (const [bone, rotation] of Object.entries(pose.rotations)) {
        vrm.humanoid
          .getNormalizedBoneNode(bone as VRMHumanBoneName)
          ?.rotation.set(...rotation);
      }
      vrm.scene.position.y = rootY + pose.lift * height;
      vrm.scene.rotation.y = rootRotation + pose.turn;
    }
  };

  // Self-managed single requestAnimationFrame loop: tail-schedules next frame ONLY if still active,
  // avoiding Three.js 0.183.2 WebGLAnimation post-callback RAF leaks.
  const controller = createVrmRenderController({
    scheduleFrame: deps?.scheduleFrame,
    cancelFrame: deps?.cancelFrame,
    now: deps?.now,
    onLoopStateChange(active) {
      host.dataset.renderLoop = active ? "active" : "idle";
    },
    onRenderFrame({ now, delta, playing, forcePoseUpdate }) {
      if (vrm) {
        if (playing) {
          time = (time + delta) % duration;
          applyPose();
          // Keep playback in wall-clock time while giving the spring solver bounded steps.
          const steps = Math.max(1, Math.ceil(delta * 60));
          for (let step = 0; step < steps; step++) vrm.update(delta / steps);
        } else if (forcePoseUpdate) {
          applyPose();
          vrm.update(0);
        }
        if (forcePoseUpdate || (playing && now - lastReport >= 100)) {
          onTime(time);
          host.dataset.time = time.toFixed(3);
          lastReport = now;
        }
      }
      controls.update();
      const cameraMoving =
        !hasLastCamera ||
        camera.position.distanceToSquared(lastCameraPos) > CAMERA_EPSILON_SQ ||
        controls.target.distanceToSquared(lastTarget) > CAMERA_EPSILON_SQ ||
        1 - Math.abs(camera.quaternion.dot(lastCameraQuat)) > CAMERA_EPSILON_SQ;
      lastCameraPos.copy(camera.position);
      lastCameraQuat.copy(camera.quaternion);
      lastTarget.copy(controls.target);
      hasLastCamera = true;
      if (contextLost) {
        return { cameraMoving: false };
      }
      renderer.render(scene, camera);
      host.dataset.renderedFrames = String(controller.renderedFrames + 1);
      return { cameraMoving };
    },
  });

  const onControlStart = () => controller.setCameraInteracting(true);
  const onControlEnd = () => controller.setCameraInteracting(false);
  const onControlChange = () => controller.requestRender({ settleFrames: 2 });
  controls.addEventListener("start", onControlStart);
  controls.addEventListener("end", onControlEnd);
  controls.addEventListener("change", onControlChange);

  const docRef =
    deps?.documentRef ?? (typeof document !== "undefined" ? document : undefined);
  const onVisibilityChange = () => {
    if (docRef) controller.setPageVisible(docRef.visibilityState !== "hidden");
  };
  if (docRef) {
    controller.setPageVisible(docRef.visibilityState !== "hidden");
    docRef.addEventListener("visibilitychange", onVisibilityChange);
  }

  const IntersectionObs =
    deps?.IntersectionObserverCtor ??
    (typeof IntersectionObserver !== "undefined"
      ? IntersectionObserver
      : undefined);
  let intersectionObserver: IntersectionObserver | undefined;
  if (IntersectionObs) {
    intersectionObserver = new IntersectionObs((entries) => {
      const entry = entries[entries.length - 1];
      if (entry) controller.setInViewport(entry.isIntersecting);
    });
    intersectionObserver.observe(host);
  }

  const resetView = () => {
    controls.target.copy(center);
    camera.position.set(
      center.x,
      center.y + height * 0.05,
      center.z + height * 2.1,
    );
    controls.minDistance = height * 0.35;
    controls.maxDistance = height * 8;
    camera.near = height / 100;
    camera.far = height * 100;
    camera.updateProjectionMatrix();
    controls.update();
    hasLastCamera = false;
    controller.requestRender({ settleFrames: 2 });
  };
  const status = (phase: StageStatus["phase"], message = "") => {
    if (disposed) return;
    host.dataset.phase = phase;
    onStatus({
      phase,
      message,
      springJoints: vrm?.springBoneManager?.joints.size || 0,
      duration,
    });
  };
  const onContextLost = (event: Event) => {
    event.preventDefault?.();
    if (disposed) return;
    contextLost = true;
    status("error", translate("vrm.webglLost"));
  };
  const onContextRestored = () => {
    if (disposed) return;
    contextLost = false;
    if (vrm) {
      status("ready");
      controller.requestRender({ poseDirty: true, settleFrames: 2 });
    } else {
      status("loading");
    }
  };
  renderer.domElement.addEventListener?.("webglcontextlost", onContextLost);
  renderer.domElement.addEventListener?.(
    "webglcontextrestored",
    onContextRestored,
  );
  const ResizeObs =
    deps?.ResizeObserverCtor ??
    (typeof ResizeObserver !== "undefined" ? ResizeObserver : undefined);
  let resize: ResizeObserver | undefined;
  if (ResizeObs) {
    resize = new ResizeObs(() => {
      const { width, height } = host.getBoundingClientRect();
      if (!width || !height) return;
      renderer.setSize(width, height, false);
      camera.aspect = width / height;
      camera.updateProjectionMatrix();
      controller.requestRender({ settleFrames: 1 });
    });
    resize.observe(host);
  }
  status("loading");
  controller.start();

  const loadPromise = deps?.loadVrm
    ? deps.loadVrm(src)
    : (() => {
        const loader = new GLTFLoader();
        loader.register((parser) => new VRMLoaderPlugin(parser));
        return loader.loadAsync(src);
      })();

  loadPromise
    .then((gltf) => {
      if (disposed) {
        VRMUtils.deepDispose(gltf.scene);
        return;
      }
      vrm = gltf.userData.vrm as VRM | undefined;
      if (!vrm) {
        VRMUtils.deepDispose(gltf.scene);
        throw new Error(translate("vrm.noHumanoid"));
      }
      VRMUtils.rotateVRM0(vrm);
      scene.add(vrm.scene);
      vrm.scene.updateMatrixWorld(true);
      const bounds = new THREE.Box3().setFromObject(vrm.scene);
      height = Math.max(0.1, bounds.max.y - bounds.min.y);
      center = bounds.getCenter(new THREE.Vector3());
      grid.position.y = bounds.min.y;
      grid.scale.setScalar(height / 1.7);
      rootY = vrm.scene.position.y;
      rootRotation = vrm.scene.rotation.y;
      skeleton = new THREE.SkeletonHelper(vrm.scene);
      skeleton.visible = settings.bones;
      (skeleton.material as THREE.LineBasicMaterial).depthTest = false;
      skeleton.renderOrder = 10;
      scene.add(skeleton);
      vrm.scene.traverse((object) => {
        if (!(object instanceof THREE.Mesh)) return;
        const materials = Array.isArray(object.material)
          ? object.material
          : [object.material];
        for (const material of materials) {
          if ("wireframe" in material)
            wireMaterials.push(
              material as THREE.Material & { wireframe: boolean },
            );
        }
      });
      for (const material of wireMaterials)
        material.wireframe = settings.wireframe;
      // Gate the instance's SpringBone solver while preserving all other VRM updates.
      const spring = vrm.springBoneManager;
      if (spring) {
        const update = spring.update.bind(spring);
        spring.update = (delta) => {
          if (settings.physics) update(delta);
        };
      }
      resetView();
      status("ready");
      controller.requestRender({ poseDirty: true, settleFrames: 2 });
    })
    .catch((error) =>
      status(
        "error",
        error instanceof Error ? error.message : translate("vrm.loadFailed"),
      ),
    );

  return {
    setSettings(next: StageSettings) {
      const physicsChanged = settings.physics !== next.physics;
      const bonesChanged = settings.bones !== next.bones;
      const wireframeChanged = settings.wireframe !== next.wireframe;
      const motionChanged =
        next.motion !== "__custom" &&
        (settings.motion !== next.motion || Boolean(customClip));

      if (physicsChanged) vrm?.springBoneManager?.reset();
      if (motionChanged) {
        ++loadId;
        mixer?.stopAllAction();
        if (vrm && customClip) mixer?.uncacheClip(customClip);
        mixer = undefined;
        action = undefined;
        customClip = undefined;
        time = 0;
        duration = TEST_DURATION;
        if (vrm) {
          vrm.scene.position.y = rootY;
          vrm.scene.rotation.y = rootRotation;
          vrm.humanoid.resetNormalizedPose();
          vrm.springBoneManager?.reset();
          status("ready");
        }
      }
      settings = next;
      if (skeleton) skeleton.visible = next.bones;
      for (const material of wireMaterials) material.wireframe = next.wireframe;
      if (physicsChanged || bonesChanged || wireframeChanged || motionChanged) {
        controller.requestRender({
          poseDirty: physicsChanged || motionChanged,
          settleFrames: 1,
        });
      }
    },
    setPlaying(value: boolean) {
      controller.setPlaying(value);
    },
    seek(value: number) {
      time = Math.max(0, Math.min(duration - 0.001, value));
      onTime(time);
      host.dataset.time = time.toFixed(3);
      vrm?.springBoneManager?.reset();
      controller.requestRender({ poseDirty: true, settleFrames: 1 });
    },
    resetView,
    setLocale(locale?: Locale) {
      renderer.domElement.setAttribute(
        "aria-label",
        translate("vrm.canvasAria", undefined, locale),
      );
    },
    async loadVrma(file: File) {
      if (!vrm) throw new Error(translate("vrm.waitModelLoad"));
      const id = ++loadId;
      const animationLoader = new GLTFLoader();
      animationLoader.register(
        (parser) => new VRMAnimationLoaderPlugin(parser),
      );
      const gltf = await animationLoader.parseAsync(
        await file.arrayBuffer(),
        "",
      );
      if (disposed || id !== loadId) return false;
      const animation = (
        gltf.userData.vrmAnimations as VRMAnimation[] | undefined
      )?.[0];
      if (!animation || animation.duration <= 0)
        throw new Error(translate("vrm.invalidVrma"));
      mixer?.stopAllAction();
      if (customClip) mixer?.uncacheClip(customClip);
      customClip = createVRMAnimationClip(animation, vrm);
      vrm.humanoid.resetNormalizedPose();
      vrm.scene.position.y = rootY;
      vrm.scene.rotation.y = rootRotation;
      mixer = new THREE.AnimationMixer(vrm.scene);
      action = mixer.clipAction(customClip);
      action.play();
      duration = customClip.duration;
      time = 0;
      vrm.springBoneManager?.reset();
      status("ready");
      controller.requestRender({ poseDirty: true, settleFrames: 1 });
      return true;
    },
    dispose() {
      disposed = true;
      ++loadId;
      controller.dispose();
      docRef?.removeEventListener("visibilitychange", onVisibilityChange);
      intersectionObserver?.disconnect();
      controls.removeEventListener("start", onControlStart);
      controls.removeEventListener("end", onControlEnd);
      controls.removeEventListener("change", onControlChange);
      resize?.disconnect();
      controls.dispose();
      mixer?.stopAllAction();
      if (vrm) {
        mixer?.uncacheRoot(vrm.scene);
        VRMUtils.deepDispose(vrm.scene);
      }
      skeleton?.dispose();
      grid.geometry.dispose();
      for (const material of Array.isArray(grid.material)
        ? grid.material
        : [grid.material])
        material.dispose();
      renderer.domElement.removeEventListener?.(
        "webglcontextlost",
        onContextLost,
      );
      renderer.domElement.removeEventListener?.(
        "webglcontextrestored",
        onContextRestored,
      );
      renderer.dispose();
      renderer.forceContextLoss();
      renderer.domElement.remove();
    },
  };
}
export type VrmStage = ReturnType<typeof createVrmStage>;
