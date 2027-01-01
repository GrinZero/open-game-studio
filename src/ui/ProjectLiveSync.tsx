import { useEffect, useRef, useState } from "react";
import { isEmbeddedApp, request } from "./api";
import { useLocale } from "./i18n";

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
  refreshRef.current = refresh;
  pausedRef.current = paused;
  appliedVersionRef.current = initialVersion;
  const [status, setStatus] = useState<"connecting" | "live" | "reconnecting">(
    "connecting",
  );
  useEffect(() => {
    let closed = false;
    let loading = false;
    let checking = false;
    let pending = false;
    let pendingVerifyExternal = false;
    let targetVersion: string | undefined = appliedVersionRef.current;
    let lastPollAt = 0;
    const abort = new AbortController();

    const isHidden = () =>
      typeof document !== "undefined" && document.visibilityState === "hidden";

    const needsSync = () =>
      pending ||
      Boolean(targetVersion && targetVersion !== appliedVersionRef.current);

    async function flush() {
      if (closed || loading || !needsSync() || pausedRef.current) return;
      loading = true;
      pending = false;
      const verifyExternal = pendingVerifyExternal;
      pendingVerifyExternal = false;
      try {
        await refreshRef.current({ verifyExternal });
        if (!closed) {
          // If a newer request superseded or failed before applying targetVersion,
          // keep pending so the next tick retries cleanly.
          if (targetVersion && targetVersion !== appliedVersionRef.current) {
            pending = true;
          }
          setStatus("live");
        }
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
        if (nextVersion) {
          targetVersion = nextVersion;
          if (appliedVersionRef.current === nextVersion) {
            pending = false;
            setStatus("live");
            return;
          }
        }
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
        targetVersion = next.version;
        if (appliedVersionRef.current !== next.version) {
          pending = true;
          if (forceVerifyExternal) pendingVerifyExternal = true;
        } else {
          pending = false;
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
      void checkVersion(true).then(() => flush());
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
      aria-label={t("sync.statusAria")}
    >
      <i aria-hidden="true" />
      {status === "live"
        ? t("sync.live")
        : status === "reconnecting"
          ? t("sync.reconnecting")
          : t("sync.connecting")}
    </span>
  );
}
