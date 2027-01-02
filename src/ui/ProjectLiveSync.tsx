import { useEffect, useRef, useState } from "react";
import { isEmbeddedApp, request } from "./api";
import { useLocale } from "./i18n";

export type LiveSyncStatus = "connecting" | "live" | "reconnecting";

export interface EventSourceLike {
  readonly readyState: number;
  onopen: ((event: Event) => void) | null;
  onmessage: ((event: MessageEvent<string>) => void) | null;
  onerror: ((event: Event) => void) | null;
  close(): void;
}

export interface ProjectLiveSyncControllerOptions {
  projectId: string;
  getAppliedVersion: () => string | undefined;
  isPaused: () => boolean;
  refresh: (options?: { verifyExternal?: boolean }) => Promise<void>;
  onStatusChange: (status: LiveSyncStatus) => void;
  embedded?: boolean;
  requestVersion?: (
    url: string,
    init?: RequestInit,
  ) => Promise<{ version: string }>;
  createEventSource?: (url: string) => EventSourceLike;
  documentRef?: Pick<
    Document,
    "visibilityState" | "addEventListener" | "removeEventListener"
  >;
  now?: () => number;
  setIntervalFn?: (cb: () => void, ms: number) => unknown;
  clearIntervalFn?: (id: unknown) => void;
  browserFallbackVisibleMs?: number;
  browserFallbackHiddenMs?: number;
}

const EVENT_SOURCE_CLOSED = 2;

export function createProjectLiveSyncController(
  options: ProjectLiveSyncControllerOptions,
) {
  const embedded = options.embedded ?? isEmbeddedApp();
  const requestVersion =
    options.requestVersion ??
    ((url: string, init?: RequestInit) =>
      request<{ version: string }>(url, init));
  const createEventSource =
    options.createEventSource ??
    ((url: string) => new EventSource(url) as unknown as EventSourceLike);
  const docRef =
    options.documentRef ??
    (typeof document !== "undefined" ? document : undefined);
  const now = options.now ?? (() => Date.now());
  const setIntervalFn =
    options.setIntervalFn ??
    ((cb: () => void, ms: number) => setInterval(cb, ms));
  const clearIntervalFn =
    options.clearIntervalFn ??
    ((id: unknown) => clearInterval(id as ReturnType<typeof setInterval>));
  const browserFallbackVisibleMs = options.browserFallbackVisibleMs ?? 5000;
  const browserFallbackHiddenMs = options.browserFallbackHiddenMs ?? 15000;

  let closed = false;
  let loading = false;
  let checking = false;
  let pending = false;
  let pendingVerifyExternal = false;
  let targetVersion: string | undefined = options.getAppliedVersion();
  let lastPollAt = 0;
  let sseHealthy = false;
  let events: EventSourceLike | undefined;
  const abort = new AbortController();

  const isHidden = () => docRef?.visibilityState === "hidden";

  const needsSync = () =>
    pending ||
    Boolean(targetVersion && targetVersion !== options.getAppliedVersion());

  const isSseClosed = () =>
    !events || events.readyState === EVENT_SOURCE_CLOSED;

  async function flush() {
    if (closed || loading || !needsSync() || options.isPaused()) return;
    loading = true;
    pending = false;
    const verifyExternal = pendingVerifyExternal;
    pendingVerifyExternal = false;
    try {
      await options.refresh({ verifyExternal });
      if (!closed) {
        // If a newer request superseded or failed before applying targetVersion,
        // keep pending so the next tick retries cleanly.
        if (targetVersion && targetVersion !== options.getAppliedVersion()) {
          pending = true;
        }
        if (embedded || sseHealthy) {
          options.onStatusChange("live");
        }
      }
    } catch {
      if (!closed) {
        pending = true;
        pendingVerifyExternal = pendingVerifyExternal || verifyExternal;
        options.onStatusChange("reconnecting");
      }
    } finally {
      loading = false;
    }
  }

  function connectEvents() {
    if (closed || embedded) return;
    events?.close();
    sseHealthy = false;
    const source = createEventSource(
      `/api/projects/${options.projectId}/changes`,
    );
    events = source;
    source.onopen = () => {
      if (closed || events !== source) return;
      sseHealthy = true;
      options.onStatusChange("live");
    };
    source.onmessage = (event) => {
      if (closed || events !== source) return;
      sseHealthy = true;
      let nextVersion: string | undefined;
      try {
        const parsed = JSON.parse(event.data) as { version?: string };
        nextVersion = parsed.version;
      } catch {}
      if (nextVersion) {
        targetVersion = nextVersion;
        if (options.getAppliedVersion() === nextVersion) {
          pending = false;
          options.onStatusChange("live");
          return;
        }
      }
      pending = true;
      if (!isHidden()) {
        void flush();
      }
    };
    source.onerror = () => {
      if (closed || events !== source) return;
      sseHealthy = false;
      options.onStatusChange("reconnecting");
    };
  }

  async function checkVersion(forceVerifyExternal = false) {
    if (checking || closed) return;
    checking = true;
    lastPollAt = now();
    try {
      const suffix = forceVerifyExternal ? "?verifyExternal=1" : "";
      const next = await requestVersion(
        `/api/projects/${options.projectId}/change-version${suffix}`,
        { signal: abort.signal },
      );
      if (closed) return;
      targetVersion = next.version;
      if (options.getAppliedVersion() !== next.version) {
        pending = true;
        if (forceVerifyExternal) pendingVerifyExternal = true;
      } else {
        pending = false;
      }
      if (embedded || sseHealthy) {
        options.onStatusChange("live");
      } else {
        options.onStatusChange("reconnecting");
      }
    } catch {
      if (!closed) options.onStatusChange("reconnecting");
    } finally {
      checking = false;
    }
  }

  async function tick() {
    if (closed) return;
    const hidden = isHidden();
    if (embedded) {
      const minInterval = hidden ? 5000 : 1000;
      if (now() - lastPollAt >= minInterval - 50) {
        await checkVersion(false);
      }
    } else if (!sseHealthy || isSseClosed()) {
      const minInterval = hidden
        ? browserFallbackHiddenMs
        : browserFallbackVisibleMs;
      if (now() - lastPollAt >= minInterval - 50) {
        if (isSseClosed() && !hidden) {
          connectEvents();
        }
        await checkVersion(false);
      }
    }
    if (!hidden) {
      await flush();
    }
  }

  async function reconnectNow() {
    if (closed) return;
    options.onStatusChange("reconnecting");
    if (!embedded) {
      connectEvents();
    }
    await checkVersion(true);
    await flush();
  }

  function onVisibilityChange() {
    if (closed || isHidden()) return;
    if (!embedded && isSseClosed()) {
      connectEvents();
    }
    void checkVersion(true).then(() => flush());
  }

  if (!embedded) {
    connectEvents();
  }
  docRef?.addEventListener("visibilitychange", onVisibilityChange);

  // Avoid redundant initial poll in HTTP SSE mode; in MCP embedded mode run first check.
  if (embedded) {
    void tick();
  }
  const timer = setIntervalFn(() => {
    void tick();
  }, 1000);

  return {
    tick,
    checkVersion,
    flush,
    reconnectNow,
    dispose() {
      closed = true;
      abort.abort();
      clearIntervalFn(timer);
      docRef?.removeEventListener("visibilitychange", onVisibilityChange);
      events?.close();
    },
  };
}

export function ProjectLiveSync({
  projectId,
  initialVersion,
  refresh,
  paused,
}: {
  projectId: string;
  initialVersion?: string;
  refresh: (options?: { verifyExternal?: boolean }) => Promise<void>;
  paused: boolean;
}) {
  const { t } = useLocale();
  const refreshRef = useRef(refresh);
  const pausedRef = useRef(paused);
  // Tracks the ACTUAL applied snapshot version in App.tsx (never advanced optimistically on SSE receipt).
  const appliedVersionRef = useRef(initialVersion);
  const controllerRef = useRef<ReturnType<
    typeof createProjectLiveSyncController
  > | null>(null);
  refreshRef.current = refresh;
  pausedRef.current = paused;
  appliedVersionRef.current = initialVersion;
  const [status, setStatus] = useState<LiveSyncStatus>("connecting");

  useEffect(() => {
    setStatus("connecting");
    const controller = createProjectLiveSyncController({
      projectId,
      getAppliedVersion: () => appliedVersionRef.current,
      isPaused: () => pausedRef.current,
      refresh: (opts) => refreshRef.current(opts),
      onStatusChange: setStatus,
    });
    controllerRef.current = controller;
    return () => {
      controllerRef.current = null;
      controller.dispose();
    };
  }, [projectId]);

  if (status === "reconnecting") {
    return (
      <button
        type="button"
        className="project-live-sync reconnecting is-interactive"
        aria-label={t("sync.reconnectingAria")}
        title={t("sync.reconnectingTitle")}
        onClick={() => {
          void controllerRef.current?.reconnectNow();
        }}
      >
        <i aria-hidden="true" />
        {t("sync.reconnectingAction")}
      </button>
    );
  }

  return (
    <span
      className={`project-live-sync ${status}`}
      role="status"
      aria-label={t("sync.statusAria")}
    >
      <i aria-hidden="true" />
      {status === "live" ? t("sync.live") : t("sync.connecting")}
    </span>
  );
}
