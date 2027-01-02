import assert from "node:assert/strict";
import { test } from "node:test";
import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import * as THREE from "three";
import {
  fetchPreviewText,
  formatAssetRetryUrl,
  installAppTransport,
  request,
} from "../src/ui/api.js";
import { AssetFileCache } from "../src/ui/asset-file-cache.js";
import { PreviewState } from "../src/ui/PreviewState.js";
import {
  createProjectLiveSyncController,
  type EventSourceLike,
  type LiveSyncStatus,
} from "../src/ui/ProjectLiveSync.js";
import {
  createVrmStage,
  type StageStatus,
  type VrmStageRuntimeDeps,
} from "../src/ui/vrm-stage.js";

test("request() returns readable HTTP error instead of SyntaxError on non-JSON 5xx responses", async () => {
  installAppTransport(undefined);
  const originalFetch = globalThis.fetch;
  try {
    // 1. HTML 502 proxy error page
    globalThis.fetch = (async () =>
      new Response(
        "<html><head><title>502 Bad Gateway</title></head><body><h1>502 Bad Gateway</h1><p>nginx</p></body></html>",
        {
          status: 502,
          statusText: "Bad Gateway",
          headers: { "Content-Type": "text/html" },
        },
      )) as typeof fetch;

    await assert.rejects(request("/api/projects"), (error: unknown) => {
      assert.ok(error instanceof Error);
      assert.notEqual(error.name, "SyntaxError");
      assert.match(error.message, /502/);
      assert.match(error.message, /Bad Gateway/);
      return true;
    });

    // 2. Plain text 500 error
    globalThis.fetch = (async () =>
      new Response("upstream service timeout", {
        status: 500,
        statusText: "Internal Server Error",
      })) as typeof fetch;

    await assert.rejects(request("/api/projects"), (error: unknown) => {
      assert.ok(error instanceof Error);
      assert.notEqual(error.name, "SyntaxError");
      assert.match(error.message, /500/);
      assert.match(error.message, /upstream service timeout/);
      return true;
    });

    // 3. JSON error payload preserves server error message
    globalThis.fetch = (async () =>
      new Response(JSON.stringify({ error: "项目名称不能为空" }), {
        status: 400,
        headers: { "Content-Type": "application/json" },
      })) as typeof fetch;

    await assert.rejects(request("/api/projects"), {
      message: "项目名称不能为空",
    });

    // 4. Empty 204 response resolves cleanly
    globalThis.fetch = (async () =>
      new Response(null, { status: 204 })) as typeof fetch;
    assert.equal(await request("/api/projects"), undefined);

    // 5. 200 OK with non-JSON body throws readable error instead of SyntaxError
    globalThis.fetch = (async () =>
      new Response("<html>unexpected login page</html>", {
        status: 200,
        headers: { "Content-Type": "text/html" },
      })) as typeof fetch;

    await assert.rejects(request("/api/projects"), (error: unknown) => {
      assert.ok(error instanceof Error);
      assert.notEqual(error.name, "SyntaxError");
      assert.match(error.message, /响应格式无效|Invalid response format/);
      return true;
    });
  } finally {
    globalThis.fetch = originalFetch;
  }
});

test("formatAssetRetryUrl and AssetFileCache support browser cache-busting and embedded retry", async () => {
  assert.equal(formatAssetRetryUrl("", 0), "");
  assert.equal(
    formatAssetRetryUrl("/api/projects/p1/files/r1/0", 0),
    "/api/projects/p1/files/r1/0",
  );
  assert.equal(
    formatAssetRetryUrl("/api/projects/p1/files/r1/0", 1),
    "/api/projects/p1/files/r1/0?retry=1",
  );
  assert.equal(
    formatAssetRetryUrl("/api/projects/p1/files/r1/0?v=2", 3),
    "/api/projects/p1/files/r1/0?v=2&retry=3",
  );

  let attempts = 0;
  const cache = new AssetFileCache(async () => {
    attempts++;
    if (attempts === 1) throw new Error("bridge timeout");
    return { blob: new Blob(["ok"], { type: "text/plain" }), name: "note.txt" };
  });

  const first = cache.acquire("/api/projects/p1/files/r1/0");
  await assert.rejects(first.promise, /bridge timeout/);
  first.release();

  const second = cache.acquire("/api/projects/p1/files/r1/0");
  const loaded = await second.promise;
  assert.equal(attempts, 2);
  assert.equal(await (await fetch(loaded.url)).text(), "ok");
  second.release();
});

test("PreviewState renders accessible loading, empty, and retryable error states", () => {
  const loadingHtml = renderToStaticMarkup(
    React.createElement(PreviewState, {
      kind: "loading",
      message: "正在加载模型…",
    }),
  );
  assert.match(loadingHtml, /role="status"/);
  assert.match(loadingHtml, /正在加载模型…/);
  assert.doesNotMatch(loadingHtml, /<button/);

  const emptyHtml = renderToStaticMarkup(
    React.createElement(PreviewState, {
      kind: "empty",
      message: "空文档",
    }),
  );
  assert.match(emptyHtml, /role="status"/);
  assert.match(emptyHtml, /空文档/);
  assert.doesNotMatch(emptyHtml, /<button/);

  const errorHtml = renderToStaticMarkup(
    React.createElement(PreviewState, {
      kind: "error",
      message: "无法加载 3D 模型",
      detail: "请求失败 502",
      onRetry: () => {},
    }),
  );
  assert.match(errorHtml, /role="alert"/);
  assert.match(errorHtml, /无法加载 3D 模型/);
  assert.match(errorHtml, /请求失败 502/);
  assert.match(
    errorHtml,
    /<button[^>]*type="button"[^>]*>.*(重试|Retry).*<\/button>/,
  );
});

test("fetchPreviewText handles empty (0-byte), ready, and non-2xx document responses", async () => {
  const emptyRes = await fetchPreviewText("/api/doc/empty", {
    fetchImpl: (async () => new Response("", { status: 200 })) as typeof fetch,
  });
  assert.deepEqual(emptyRes, { status: "empty" });

  const readyRes = await fetchPreviewText("/api/doc/ok", {
    maxLength: 5,
    fetchImpl: (async () =>
      new Response("hello world", { status: 200 })) as typeof fetch,
  });
  assert.deepEqual(readyRes, { status: "ready", text: "hello" });

  await assert.rejects(
    fetchPreviewText("/api/doc/missing", {
      fetchImpl: (async () =>
        new Response("Not Found", {
          status: 404,
          statusText: "Not Found",
        })) as typeof fetch,
    }),
    (error: unknown) => {
      assert.ok(error instanceof Error);
      assert.match(error.message, /404/);
      return true;
    },
  );
});

test("createVrmStage handles webglcontextlost and webglcontextrestored and cleans up listeners on dispose", async () => {
  const canvasListeners = new Map<string, Set<(event: Event) => void>>();
  let renderCalls = 0;
  let forceContextLossCalls = 0;
  const statuses: StageStatus[] = [];
  const rafQueue = new Map<number, (now: number) => void>();
  let nextRafId = 1;
  let clock = 1000;

  const host = {
    dataset: {} as Record<string, string>,
    append() {},
    getBoundingClientRect() {
      return { width: 320, height: 240 };
    },
  } as unknown as HTMLDivElement;

  const domElement = {
    setAttribute() {},
    remove() {},
    addEventListener(type: string, fn: (event: Event) => void) {
      let set = canvasListeners.get(type);
      if (!set) {
        set = new Set();
        canvasListeners.set(type, set);
      }
      set.add(fn);
    },
    removeEventListener(type: string, fn: (event: Event) => void) {
      canvasListeners.get(type)?.delete(fn);
    },
  } as unknown as HTMLElement;

  const deps: VrmStageRuntimeDeps = {
    scheduleFrame(cb) {
      const id = nextRafId++;
      rafQueue.set(id, cb);
      return id;
    },
    cancelFrame(id) {
      rafQueue.delete(id);
    },
    now: () => clock,
    devicePixelRatio: 1,
    createRenderer: () => ({
      domElement,
      outputColorSpace: "",
      setPixelRatio() {},
      setSize() {},
      render() {
        renderCalls++;
      },
      dispose() {},
      forceContextLoss() {
        forceContextLossCalls++;
      },
    }),
    createControls: () => ({
      enableDamping: true,
      maxPolarAngle: Math.PI,
      minDistance: 0.5,
      maxDistance: 10,
      target: new THREE.Vector3(),
      update() {},
      dispose() {},
      addEventListener() {},
      removeEventListener() {},
    }),
    loadVrm: async () => {
      const root = new THREE.Group();
      root.add(
        new THREE.Mesh(
          new THREE.BoxGeometry(0.6, 1.7, 0.4),
          new THREE.MeshBasicMaterial(),
        ),
      );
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
          joints: new Set(),
          reset() {},
          update() {},
        },
        update() {},
      };
      return { scene: root, userData: { vrm: fakeVrm as unknown as never } };
    },
  };

  const stepFrame = () => {
    clock += 16;
    const batch = [...rafQueue.entries()];
    rafQueue.clear();
    for (const [, cb] of batch) cb(clock);
  };

  const stage = createVrmStage(
    host,
    "fake://avatar.vrm",
    (s) => statuses.push(s),
    () => {},
    deps,
  );

  // Wait for async VRM load
  await Promise.resolve();
  await Promise.resolve();
  assert.equal(statuses[statuses.length - 1]?.phase, "ready");
  assert.equal(canvasListeners.get("webglcontextlost")?.size, 1);
  assert.equal(canvasListeners.get("webglcontextrestored")?.size, 1);

  // Simulate webglcontextlost
  let prevented = false;
  const lostEvent = {
    preventDefault() {
      prevented = true;
    },
  } as unknown as Event;
  for (const fn of canvasListeners.get("webglcontextlost") || []) {
    fn(lostEvent);
  }
  assert.equal(prevented, true);
  assert.equal(statuses[statuses.length - 1]?.phase, "error");
  assert.match(statuses[statuses.length - 1]?.message || "", /WebGL/);

  const rendersWhileLostBefore = renderCalls;
  stepFrame();
  assert.equal(
    renderCalls,
    rendersWhileLostBefore,
    "should skip WebGL render while context is lost",
  );

  // Simulate webglcontextrestored
  for (const fn of canvasListeners.get("webglcontextrestored") || []) {
    fn({} as Event);
  }
  assert.equal(statuses[statuses.length - 1]?.phase, "ready");
  stepFrame();
  assert.ok(
    renderCalls > rendersWhileLostBefore,
    "should resume rendering after context restore",
  );

  // Dispose removes both listeners before forceContextLoss
  stage.dispose();
  assert.equal(canvasListeners.get("webglcontextlost")?.size, 0);
  assert.equal(canvasListeners.get("webglcontextrestored")?.size, 0);
  assert.equal(forceContextLossCalls, 1);
});

test("createProjectLiveSyncController enables bounded fallback polling on SSE error and recreates EventSource on reconnect", async () => {
  let clock = 10_000;
  let appliedVersion = "v1";
  let serverVersion = "v1";
  let visibilityState: DocumentVisibilityState = "visible";
  const docListeners = new Map<string, Set<() => void>>();
  const statuses: LiveSyncStatus[] = [];
  const versionRequests: string[] = [];
  const refreshCalls: Array<{ verifyExternal?: boolean } | undefined> = [];
  const createdSources: Array<{
    url: string;
    readyState: number;
    closed: boolean;
    onopen: ((event: Event) => void) | null;
    onmessage: ((event: MessageEvent<string>) => void) | null;
    onerror: ((event: Event) => void) | null;
    close(): void;
  }> = [];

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
  } as unknown as Pick<
    Document,
    "visibilityState" | "addEventListener" | "removeEventListener"
  >;

  let clearedInterval = false;
  const controller = createProjectLiveSyncController({
    projectId: "proj-1",
    embedded: false,
    getAppliedVersion: () => appliedVersion,
    isPaused: () => false,
    refresh: async (opts) => {
      refreshCalls.push(opts);
      appliedVersion = serverVersion;
    },
    onStatusChange: (status) => statuses.push(status),
    requestVersion: async (url) => {
      versionRequests.push(url);
      return { version: serverVersion };
    },
    createEventSource: (url): EventSourceLike => {
      const src = {
        url,
        readyState: 0,
        closed: false,
        onopen: null as ((event: Event) => void) | null,
        onmessage: null as ((event: MessageEvent<string>) => void) | null,
        onerror: null as ((event: Event) => void) | null,
        close() {
          this.closed = true;
          this.readyState = 2;
        },
      };
      createdSources.push(src);
      return src;
    },
    documentRef,
    now: () => clock,
    setIntervalFn: () => 123,
    clearIntervalFn: () => {
      clearedInterval = true;
    },
  });

  assert.equal(createdSources.length, 1);

  // Healthy SSE: no fallback polling
  createdSources[0].readyState = 1;
  createdSources[0].onopen?.({} as Event);
  assert.equal(statuses[statuses.length - 1], "live");
  clock += 10_000;
  await controller.tick();
  assert.equal(
    versionRequests.length,
    0,
    "healthy SSE should not poll change-version",
  );

  // SSE drops -> reconnecting, fallback polling runs with 5s visible cap
  serverVersion = "v2";
  createdSources[0].onerror?.({} as Event);
  assert.equal(statuses[statuses.length - 1], "reconnecting");

  // First fallback tick polls immediately since lastPollAt was 0
  await controller.tick();
  assert.deepEqual(versionRequests, ["/api/projects/proj-1/change-version"]);
  assert.equal(refreshCalls.length, 1);
  assert.equal(appliedVersion, "v2");
  assert.equal(
    statuses[statuses.length - 1],
    "reconnecting",
    "status remains reconnecting until SSE stream recovers",
  );

  // 3 seconds later while visible: should NOT poll yet (5s cap)
  clock += 3000;
  await controller.tick();
  assert.equal(versionRequests.length, 1);

  // 2 more seconds later (total 5s): polls again
  clock += 2000;
  await controller.tick();
  assert.equal(versionRequests.length, 2);

  // Hidden tab: capped at 15s
  visibilityState = "hidden";
  clock += 10_000;
  await controller.tick();
  assert.equal(
    versionRequests.length,
    2,
    "hidden tab should not poll before 15s",
  );
  clock += 5000;
  await controller.tick();
  assert.equal(versionRequests.length, 3, "hidden tab should poll at 15s");

  // Visible + EventSource CLOSED: next fallback tick recreates EventSource
  visibilityState = "visible";
  createdSources[0].readyState = 2;
  clock += 5000;
  await controller.tick();
  assert.equal(
    createdSources.length,
    2,
    "closed EventSource should be recreated on retry",
  );
  assert.equal(createdSources[0].closed, true);

  // Manual reconnect recreates EventSource and triggers checkVersion(true) + flush
  serverVersion = "v3";
  await controller.reconnectNow();
  assert.equal(createdSources.length, 3);
  assert.equal(
    versionRequests[versionRequests.length - 1],
    "/api/projects/proj-1/change-version?verifyExternal=1",
  );
  assert.equal(appliedVersion, "v3");
  assert.deepEqual(refreshCalls[refreshCalls.length - 1], {
    verifyExternal: true,
  });

  // When recreated EventSource opens, status transitions back to live
  createdSources[2].readyState = 1;
  createdSources[2].onopen?.({} as Event);
  assert.equal(statuses[statuses.length - 1], "live");

  // Dispose cleans up everything
  controller.dispose();
  assert.equal(createdSources[2].closed, true);
  assert.equal(clearedInterval, true);
  assert.equal(docListeners.get("visibilitychange")?.size, 0);
});
