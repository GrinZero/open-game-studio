import { launchRequest } from "./workbench-launch";
import { useCallback, useEffect, useState } from "react";
import type { App } from "@modelcontextprotocol/ext-apps";
import { AssetFileCache, type AssetFile } from "./asset-file-cache";
import { CodexReferenceStore } from "./codex-references";
import { validateWorkbenchHtml } from "../shared/workbench-html";
import { getServerErrorMessage, translate } from "./i18n";

let appTransport: App | undefined;
export function installAppTransport(app?: App) {
  appTransport = app;
}
export function isEmbeddedApp() {
  return !!appTransport;
}
export function supportsCodexReferences() {
  const capability = appTransport?.getHostCapabilities()?.updateModelContext;
  return !!capability?.text;
}
export function supportsCodexMessages() {
  return !!appTransport?.getHostCapabilities()?.message?.text;
}
export async function sendCodexMessage(text: string) {
  if (!supportsCodexMessages())
    throw new Error(translate("api.codexMessageUnsupported"));
  const result = await appTransport!.sendMessage(
    { role: "user", content: [{ type: "text", text }] },
    { timeout: 15000 },
  );
  if (result.isError) throw new Error(translate("api.codexMessageRejected"));
}
export async function updateCodexReferences(text: string) {
  if (!supportsCodexReferences())
    throw new Error(translate("api.codexReferencesUnsupported"));
  await appTransport!.updateModelContext(
    { content: [{ type: "text", text }] },
    { timeout: 15000 },
  );
}
export const codexReferences = new CodexReferenceStore(updateCodexReferences);
export async function reloadWorkbench() {
  if (!appTransport) {
    // A fresh navigation bypasses cached HTML; assets have content-hashed URLs.
    const url = new URL(window.location.href);
    url.searchParams.set("studioReload", crypto.randomUUID());
    window.location.replace(url.href);
    return;
  }
  // Reloading srcdoc repeats the host's cached HTML. Read the current bundle
  // from the live MCP server, then navigate this iframe to a new document.
  const resource = await appTransport.readServerResource(
    { uri: "ui://game-studio/workbench" },
    { timeout: 15000 },
  );
  const shell = resource.contents.find(
    (item) => item.uri === "ui://game-studio/workbench" && "text" in item,
  );
  if (!shell || !("text" in shell) || validateWorkbenchHtml(shell.text) !== null)
    throw new Error(translate("api.incompleteWorkbenchHtml"));
  if (typeof DOMParser !== "undefined") {
    const parsed = new DOMParser().parseFromString(shell.text, "text/html");
    const rootEl = parsed.body?.querySelector("#root");
    const scriptEl = parsed.body?.querySelector("script");
    if (!rootEl || !scriptEl)
      throw new Error(translate("api.incompleteWorkbenchHtml"));
  }
  const url = URL.createObjectURL(
    new Blob(
      [
        shell.text.replace(
          "</head>",
          `<script type="application/json" id="studio-launch">${JSON.stringify(launchRequest()).replaceAll("<", "\\u003c")}</script></head>`,
        ),
      ],
      { type: "text/html" },
    ),
  );
  // Do not tear down the current bridge before navigation succeeds. A failed
  // resource read leaves the existing workbench fully usable.
  window.location.replace(url);
}
async function appRequest<T>(
  args: Record<string, unknown>,
  signal?: AbortSignal,
): Promise<T> {
  const result = await appTransport!.callServerTool(
    { name: "studio_ui_request", arguments: args },
    {
      signal,
      ...(args.path === "/api/directories/pick" ? { timeout: 135000 } : {}),
    },
  );
  if (result.isError)
    throw new Error(
      result.content
        .filter((c) => c.type === "text")
        .map((c) => c.text)
        .join("\n"),
    );
  return (result.structuredContent as { result: T }).result;
}
function base64(bytes: Uint8Array) {
  let binary = "";
  for (let offset = 0; offset < bytes.length; offset += 32768)
    binary += String.fromCharCode(...bytes.subarray(offset, offset + 32768));
  return btoa(binary);
}
const maxImportFiles = 12;
const maxFileBytes = 200 * 1024 * 1024;
const singleShotUploadThreshold = 512 * 1024;

function validateFormDataCollection(form: FormData): File[] {
  const files = form.getAll("files") as File[];
  if (!files.length || files.length > maxImportFiles)
    throw new Error(translate("api.importFileCount"));
  let total = 0;
  for (const f of files) {
    if (f.size === 0) throw new Error(translate("api.importEmptyFile"));
    total += f.size;
    if (total > maxFileBytes) throw new Error(translate("api.importTooLarge"));
  }
  return files;
}

async function uploadFormDataChunked<T>(
  url: string,
  form: FormData,
  files: File[],
  signal?: AbortSignal,
): Promise<T> {
  const name = (form.get("name") as string | null) || undefined;
  const assetId = (form.get("assetId") as string | null) || undefined;
  const session = await appRequest<{
    sessionId: string;
    chunkSize: number;
  }>(
    {
      path: `${url}/session`,
      method: "POST",
      body: {
        files: files.map((f) => ({ name: f.name, sizeBytes: f.size })),
        name,
        assetId,
      },
    },
    signal,
  );
  const chunkSize = Math.min(Math.max(session.chunkSize || 512 * 1024, 64 * 1024), 512 * 1024);
  try {
    for (let fileIndex = 0; fileIndex < files.length; fileIndex++) {
      const file = files[fileIndex];
      let offset = 0;
      while (offset < file.size) {
        signal?.throwIfAborted();
        const slice = file.slice(offset, Math.min(offset + chunkSize, file.size));
        const bytes = new Uint8Array(await slice.arrayBuffer());
        await appRequest(
          {
            path: `${url}/chunk`,
            method: "POST",
            body: {
              sessionId: session.sessionId,
              fileIndex,
              offset,
              base64: base64(bytes),
            },
          },
          signal,
        );
        offset += bytes.length;
      }
    }
    signal?.throwIfAborted();
    return await appRequest<T>(
      {
        path: `${url}/commit`,
        method: "POST",
        body: { sessionId: session.sessionId },
      },
      signal,
    );
  } catch (error) {
    void appRequest({
      path: `${url}/abort`,
      method: "POST",
      body: { sessionId: session.sessionId },
    }).catch(() => {});
    throw error;
  }
}

function sanitizeErrorExcerpt(raw: string, maxLength = 160): string {
  const withoutTags = raw.replace(/<[^>]+>/g, " ").replace(/\s+/g, " ").trim();
  const text = withoutTags || raw.replace(/\s+/g, " ").trim();
  if (!text) return "";
  return text.length > maxLength ? `${text.slice(0, maxLength)}…` : text;
}

export async function request<T>(url: string, init?: RequestInit): Promise<T> {
  if (init?.body instanceof FormData) {
    const files = validateFormDataCollection(init.body);
    if (appTransport) {
      const total = files.reduce((sum, f) => sum + f.size, 0);
      if (total > singleShotUploadThreshold && /\/import$/.test(url)) {
        return uploadFormDataChunked<T>(
          url,
          init.body,
          files,
          init.signal || undefined,
        );
      }
      const body = {
        files: await Promise.all(
          files.map(async (f) => ({
            name: f.name,
            base64: base64(new Uint8Array(await f.arrayBuffer())),
          })),
        ),
        name: init.body.get("name") || undefined,
        assetId: init.body.get("assetId") || undefined,
      };
      return appRequest<T>(
        { path: url, method: init?.method || "GET", body },
        init?.signal || undefined,
      );
    }
  }
  if (appTransport) {
    let body: unknown;
    if (typeof init?.body === "string") body = JSON.parse(init.body);
    return appRequest<T>(
      { path: url, method: init?.method || "GET", body },
      init?.signal || undefined,
    );
  }
  const r = await fetch(url, init);
  const raw = await r.text();
  const trimmed = raw.trim();
  let data: unknown;
  let parsedJson = false;
  if (trimmed) {
    try {
      data = JSON.parse(trimmed);
      parsedJson = true;
    } catch {
      parsedJson = false;
    }
  }
  if (!r.ok) {
    if (parsedJson && data && typeof data === "object") {
      const code =
        "code" in data && typeof (data as { code?: unknown }).code === "string"
          ? (data as { code: string }).code
          : undefined;
      const rawError =
        "error" in data &&
        typeof (data as { error?: unknown }).error === "string"
          ? (data as { error: string }).error.trim()
          : "";
      const localized = getServerErrorMessage(code, rawError || undefined);
      if (localized) {
        throw new Error(localized);
      }
    }
    const statusLabel = r.statusText
      ? translate("api.requestFailedWithText", {
          status: r.status,
          statusText: r.statusText,
        })
      : translate("api.requestFailed", { status: r.status });
    const excerpt = sanitizeErrorExcerpt(raw);
    throw new Error(excerpt ? `${statusLabel}: ${excerpt}` : statusLabel);
  }
  if (!trimmed) return undefined as T;
  if (!parsedJson) {
    const excerpt = sanitizeErrorExcerpt(raw);
    const label = translate("api.invalidResponse", { status: r.status });
    throw new Error(excerpt ? `${label}: ${excerpt}` : label);
  }
  return data as T;
}

export type PreviewDocumentResult =
  | { status: "empty" }
  | { status: "ready"; text: string };

export async function fetchPreviewText(
  url: string,
  options?: { signal?: AbortSignal; maxLength?: number; fetchImpl?: typeof fetch },
): Promise<PreviewDocumentResult> {
  const fetchFn = options?.fetchImpl ?? fetch;
  const response = await fetchFn(url, { signal: options?.signal });
  if (!response.ok) {
    const statusLabel = response.statusText
      ? translate("api.docRequestFailedWithText", {
          status: response.status,
          statusText: response.statusText,
        })
      : translate("api.docRequestFailed", { status: response.status });
    throw new Error(statusLabel);
  }
  const content = await response.text();
  if (content.length === 0) {
    return { status: "empty" };
  }
  const maxLength = options?.maxLength ?? 15000;
  return { status: "ready", text: content.slice(0, maxLength) };
}
export function call<T = any>(name: string, args: unknown) {
  return request<T>(`/api/tools/${name}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(args),
  });
}
export const fileUrl = (projectId: string, revisionId: string, index = 0) =>
  `/api/projects/${projectId}/files/${revisionId}/${index}`;

async function sha256Hex(blob: Blob): Promise<string | undefined> {
  if (typeof crypto === "undefined" || !crypto.subtle?.digest) return undefined;
  const buf = await blob.arrayBuffer();
  const digest = await crypto.subtle.digest("SHA-256", buf);
  return Array.from(new Uint8Array(digest))
    .map((b) => b.toString(16).padStart(2, "0"))
    .join("");
}

function releaseTransferBestEffort(route: string, transferId?: string) {
  if (!transferId || !appTransport) return;
  void appRequest({
    path: route,
    method: "GET",
    transferId,
    cancelTransfer: true,
  }).catch(() => {});
}

async function readFile(
  route: string,
  signal: AbortSignal,
): Promise<AssetFile> {
  let pendingTransfer:
    | { transferId?: string; sha256?: string; total?: number }
    | undefined;
  try {
    const file = await appRequest<{
      url: string;
      mime: string;
      name: string;
      total: number;
      sha256?: string;
      transferId?: string;
    }>({ path: `${route}/http`, method: "GET" }, signal);
    pendingTransfer = {
      transferId: file.transferId,
      sha256: file.sha256,
      total: file.total,
    };
    signal.throwIfAborted();
    if (file.total > maxFileBytes) {
      releaseTransferBestEffort(route, file.transferId);
      throw new Error(translate("api.fileTooLarge"));
    }
    const response = await fetch(file.url, {
      credentials: "omit",
      referrerPolicy: "no-referrer",
      signal: AbortSignal.any([signal, AbortSignal.timeout(30000)]),
    });
    if (!response.ok)
      throw new Error(
        translate("api.fileRequestFailed", { status: response.status }),
      );
    const blob = await response.blob();
    if (blob.size !== file.total || blob.type.split(";")[0] !== file.mime)
      throw new Error(translate("api.fileTransferInvalid"));
    if (file.sha256) {
      const actualHash = await sha256Hex(blob);
      if (actualHash && actualHash !== file.sha256) {
        throw new Error(translate("api.fileIntegrityFailed"));
      }
    }
    releaseTransferBestEffort(route, file.transferId);
    return { blob, name: file.name };
  } catch (error) {
    if (signal.aborted) {
      releaseTransferBestEffort(route, pendingTransfer?.transferId);
      signal.throwIfAborted();
    }
    // Older hosts may block loopback HTTP or still have the previous CSP.
    // Reuse the already-verified transfer handle so fallback never re-hashes.
    return readBridgeFile(route, signal, pendingTransfer);
  }
}
async function readBridgeFile(
  route: string,
  signal: AbortSignal,
  initialTransfer?: { transferId?: string; sha256?: string; total?: number },
): Promise<AssetFile> {
  const maxAttempts = 2;
  let activeTransferId = initialTransfer?.transferId;
  for (let attempt = 0; attempt < maxAttempts; attempt++) {
    const chunks: BlobPart[] = [];
    let offset = 0;
    let mime = "application/octet-stream";
    let name = "asset";
    let expectedTotal = attempt === 0 ? initialTransfer?.total : undefined;
    let expectedSha256 = attempt === 0 ? initialTransfer?.sha256 : undefined;
    let completed = false;
    const onAbort = () => releaseTransferBestEffort(route, activeTransferId);
    signal.addEventListener("abort", onAbort, { once: true });
    try {
      while (true) {
        signal.throwIfAborted();
        const chunk = await appRequest<{
          base64: string;
          mime: string;
          name: string;
          total: number;
          next: number;
          eof: boolean;
          transferId?: string;
          sha256?: string;
        }>(
          {
            path: route,
            method: "GET",
            offset,
            ...(activeTransferId ? { transferId: activeTransferId } : {}),
          },
          signal,
        );
        if (chunk.transferId) activeTransferId = chunk.transferId;
        if (chunk.sha256 && !expectedSha256) expectedSha256 = chunk.sha256;
        if (expectedTotal === undefined) expectedTotal = chunk.total;
        if (
          chunk.total > maxFileBytes ||
          chunk.total !== expectedTotal ||
          (!chunk.eof && chunk.next <= offset)
        ) {
          throw new Error(translate("api.fileTransferInvalid"));
        }
        chunks.push(
          Uint8Array.from(atob(chunk.base64), (c) => c.charCodeAt(0)),
        );
        mime = chunk.mime;
        name = chunk.name;
        offset = chunk.next;
        if (chunk.eof) {
          completed = true;
          activeTransferId = undefined;
          break;
        }
      }
      const blob = new Blob(chunks, { type: mime });
      if (expectedTotal !== undefined && blob.size !== expectedTotal) {
        throw new Error(translate("api.fileLengthMismatch"));
      }
      if (expectedSha256) {
        const actualHash = await sha256Hex(blob);
        if (actualHash && actualHash !== expectedSha256) {
          throw new Error(translate("api.fileChangedDuringTransfer"));
        }
      }
      return { blob, name };
    } catch (error) {
      if (!completed) {
        releaseTransferBestEffort(route, activeTransferId);
        activeTransferId = undefined;
      }
      signal.throwIfAborted();
      const message = error instanceof Error ? error.message : String(error);
      const retryable =
        attempt + 1 < maxAttempts &&
        /发生变化|已过期|句柄无效|长度不一致|changed during transfer|length mismatch/i.test(
          message,
        );
      if (!retryable) throw error;
    } finally {
      signal.removeEventListener("abort", onAbort);
    }
  }
  throw new Error(translate("api.fileTransferFailed"));
}
const fileCache = new AssetFileCache(readFile);
export function formatAssetRetryUrl(route: string, attempt: number): string {
  if (!route) return "";
  if (attempt <= 0) return route;
  const separator = route.includes("?") ? "&" : "?";
  return `${route}${separator}retry=${attempt}`;
}
export function useAssetFileUrl(
  projectId: string,
  revisionId?: string,
  index = 0,
) {
  const route = revisionId ? fileUrl(projectId, revisionId, index) : "";
  const [attempt, setAttempt] = useState(0);
  const [loaded, setLoaded] = useState<{
    route: string;
    attempt: number;
    url?: string;
    error?: string;
  }>();
  const retry = useCallback(() => {
    setAttempt((value) => value + 1);
  }, []);
  useEffect(() => {
    setLoaded(undefined);
    if (!appTransport || !route) return;
    let active = true;
    const lease = fileCache.acquire(route);
    lease.promise
      .then(({ url }) => {
        if (active) setLoaded({ route, attempt, url });
      })
      .catch((error) => {
        if (active)
          setLoaded({
            route,
            attempt,
            error: error instanceof Error ? error.message : String(error),
          });
      });
    return () => {
      active = false;
      lease.release();
    };
  }, [route, attempt]);

  if (!route) {
    return {
      route,
      url: undefined,
      error: undefined,
      loading: false,
      retry,
    };
  }
  if (!appTransport) {
    return {
      route,
      url: formatAssetRetryUrl(route, attempt),
      error: undefined,
      loading: false,
      retry,
    };
  }
  const isCurrent = loaded?.route === route && loaded?.attempt === attempt;
  return {
    route,
    url: isCurrent ? loaded.url : undefined,
    error: isCurrent ? loaded.error : undefined,
    loading: !isCurrent,
    retry,
  };
}
export async function downloadAssetFile(route: string) {
  const lease = fileCache.acquire(route);
  try {
    const file = await lease.promise;
    await appTransport!.downloadFile({
      contents: [
        {
          type: "resource",
          resource: {
            uri: `file:///${encodeURIComponent(file.name)}`,
            mimeType: file.blob.type,
            blob: base64(new Uint8Array(await file.blob.arrayBuffer())),
          },
        },
      ],
    });
  } finally {
    lease.release();
  }
}
