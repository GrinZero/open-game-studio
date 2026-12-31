import { useEffect, useRef, useState } from "react";
import { isEmbeddedApp, request } from "./api";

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
  const refreshRef = useRef(refresh);
  const pausedRef = useRef(paused);
  const initialVersionRef = useRef(initialVersion);
  refreshRef.current = refresh;
  pausedRef.current = paused;
  initialVersionRef.current = initialVersion;
  const [status, setStatus] = useState<"connecting" | "live" | "reconnecting">(
    "connecting",
  );
  useEffect(() => {
    let closed = false;
    let loading = false;
    let checking = false;
    let pending = false;
    let pendingVerifyExternal = false;
    let version: string | undefined = initialVersionRef.current;
    let lastPollAt = 0;
    const abort = new AbortController();

    const isHidden = () =>
      typeof document !== "undefined" && document.visibilityState === "hidden";

    async function flush() {
      if (closed || loading || !pending || pausedRef.current) return;
      loading = true;
      pending = false;
      const verifyExternal = pendingVerifyExternal;
      pendingVerifyExternal = false;
      try {
        await refreshRef.current({ verifyExternal });
        if (!closed) setStatus("live");
      } catch {
        if (!closed) {
          pending = true;
          pendingVerifyExternal = pendingVerifyExternal || verifyExternal;
          setStatus("reconnecting");
        }
      } finally {
        loading = false;
      }
    }

    let events: EventSource | undefined;
    if (!isEmbeddedApp()) {
      events = new EventSource(`/api/projects/${projectId}/changes`);
      events.onmessage = (event) => {
        if (closed) return;
        let nextVersion: string | undefined;
        try {
          const parsed = JSON.parse(event.data) as { version?: string };
          nextVersion = parsed.version;
        } catch {}
        if (
          nextVersion &&
          (version === nextVersion || initialVersionRef.current === nextVersion)
        ) {
          version = nextVersion;
          setStatus("live");
          return;
        }
        if (nextVersion) version = nextVersion;
        pending = true;
        if (!isHidden()) {
          void flush();
        }
      };
      events.onerror = () => {
        if (!closed) setStatus("reconnecting");
      };
    }

    async function checkVersion(forceVerifyExternal = false) {
      if (checking || closed) return;
      checking = true;
      lastPollAt = Date.now();
      try {
        const suffix = forceVerifyExternal ? "?verifyExternal=1" : "";
        const next = await request<{ version: string }>(
          `/api/projects/${projectId}/change-version${suffix}`,
          { signal: abort.signal },
        );
        if (closed) return;
        if (version !== next.version) {
          version = next.version;
          if (initialVersionRef.current !== next.version) {
            pending = true;
            if (forceVerifyExternal) pendingVerifyExternal = true;
          }
        }
        setStatus("live");
      } catch {
        if (!closed) setStatus("reconnecting");
      } finally {
        checking = false;
      }
    }

    async function tick() {
      const hidden = isHidden();
      if (isEmbeddedApp()) {
        const minInterval = hidden ? 5000 : 1000;
        if (Date.now() - lastPollAt >= minInterval - 50) {
          await checkVersion(false);
        }
      }
      if (!hidden) {
        await flush();
      }
    }

    function onVisibilityChange() {
      if (closed || isHidden()) return;
      if (isEmbeddedApp()) {
        void checkVersion(true).then(() => flush());
      } else {
        // Re-verify external state on foreground resume in HTTP mode as well.
        void checkVersion(true).then(() => flush());
      }
    }

    if (typeof document !== "undefined") {
      document.addEventListener("visibilitychange", onVisibilityChange);
    }

    // Avoid redundant initial poll in HTTP SSE mode; in MCP embedded mode run first check.
    if (isEmbeddedApp()) {
      void tick();
    }
    const timer = setInterval(() => {
      void tick();
    }, 1000);
    return () => {
      closed = true;
      abort.abort();
      clearInterval(timer);
      if (typeof document !== "undefined") {
        document.removeEventListener("visibilitychange", onVisibilityChange);
      }
      events?.close();
    };
  }, [projectId]);
  return (
    <span
      className={`project-live-sync ${status}`}
      role="status"
      aria-label="协作同步状态"
    >
      <i aria-hidden="true" />
      {status === "live"
        ? "对话协作 · 自动同步"
        : status === "reconnecting"
          ? "协作同步重连中…"
          : "正在连接协作同步…"}
    </span>
  );
}
