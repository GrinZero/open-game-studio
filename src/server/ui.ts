import { openSync, readSync, closeSync, statSync } from "node:fs";
import { z } from "zod";
import { StudioCore, StudioError } from "./core.js";
import { dispatch } from "./operations.js";
import {
  discoverLocalCharakuruProjects,
  dispatchCharacterWorkflowRoute,
  listClaimableDagNodes,
} from "./character-workflow.js";
import { pickDirectory, pickFiles } from "./directories.js";
import { assetHttpUrl } from "./asset-http.js";
import {
  openCharacterSession,
  projectChangeVersion,
} from "./codex-collaboration.js";
import {
  applyStarterTemplateToCanvas,
  createProjectFromStarterTemplate,
  listStarterTemplates,
} from "./starter-templates.js";

function failUi(message: string, status = 400, code?: string): never {
  throw new StudioError(status, message, code);
}

export const uiRequestSchema = {
  path: z.string().max(400),
  method: z.enum(["GET", "POST"]),
  body: z.unknown().optional(),
  offset: z.number().int().nonnegative().optional(),
  transferId: z.string().max(120).optional(),
  cancelTransfer: z.boolean().optional(),
};
export async function uiRequest(
  core: StudioCore,
  args: {
    path: string;
    method: "GET" | "POST";
    body?: unknown;
    offset?: number;
    transferId?: string;
    cancelTransfer?: boolean;
  },
) {
  const { path: rawRoute, method, body } = args;
  const [route, queryString = ""] = rawRoute.split("?", 2);
  const queryParams = new URLSearchParams(queryString);
  if (method === "POST" && route === "/api/directories/pick")
    return pickDirectory(body);
  if (method === "POST" && route === "/api/files/pick") return pickFiles(body);
  if (method === "GET" && route === "/api/projects") return core.listProjects();
  if (method === "GET" && route === "/api/templates")
    return { templates: listStarterTemplates({ inlinePreview: true }) };
  if (method === "POST" && route === "/api/projects/from-template")
    return createProjectFromStarterTemplate(core, body);
  const applyTemplateRoute = route.match(
    /^\/api\/projects\/([\w-]+)\/canvases\/([\w-]+)\/apply-template$/,
  );
  if (method === "POST" && applyTemplateRoute)
    return applyStarterTemplateToCanvas(core, {
      ...(body && typeof body === "object" ? body : {}),
      projectId: applyTemplateRoute[1],
      canvasId: applyTemplateRoute[2],
    });
  const version = route.match(/^\/api\/projects\/([\w-]+)\/change-version$/);
  if (method === "GET" && version)
    return projectChangeVersion(core, version[1], {
      verifyExternalState: queryParams.get("verifyExternal") === "1",
    });
  const deltaRoute = route.match(/^\/api\/projects\/([\w-]+)\/delta$/);
  if (method === "GET" && deltaRoute) {
    const parseOptInt = (key: string) => {
      if (!queryParams.has(key)) return undefined;
      const v = queryParams.get(key);
      if (v === null || v === "") return undefined;
      if (!/^\d+$/.test(v)) return -1;
      const n = Number(v);
      return Number.isSafeInteger(n) && n >= 0 ? n : -1;
    };
    return core.snapshotDelta(deltaRoute[1], {
      changeSeq: parseOptInt("changeSeq"),
      liveSeq: parseOptInt("liveSeq"),
      projectMetaSeq: parseOptInt("projectMetaSeq"),
      syncEpoch: queryParams.get("syncEpoch") || undefined,
    });
  }
  const session = route.match(
    /^\/api\/projects\/([\w-]+)\/character-workflow\/open-codex-session$/,
  );
  if (method === "POST" && session)
    return openCharacterSession(core, session[1], body);
  if (method === "GET" && route === "/api/charakuru/local-projects")
    return { projects: discoverLocalCharakuruProjects() };
  const charClaimable = route.match(
    /^\/api\/projects\/([\w-]+)\/character-workflow\/claimable$/,
  );
  if (method === "GET" && charClaimable)
    return listClaimableDagNodes(core, { projectId: charClaimable[1] });
  const charAction = route.match(
    /^\/api\/projects\/([\w-]+)\/character-workflow\/([\w-]+)$/,
  );
  if (method === "POST" && charAction)
    return await dispatchCharacterWorkflowRoute(
      core,
      charAction[1],
      charAction[2],
      body,
    );
  const project = route.match(/^\/api\/projects\/([\w-]+)$/);
  if (method === "GET" && project) return core.snapshot(project[1]);
  const workspaceFiles = route.match(
    /^\/api\/projects\/([\w-]+)\/workspace-files$/,
  );
  if (method === "GET" && workspaceFiles)
    return { files: core.listWorkspaceFiles(workspaceFiles[1]) };
  const importPathsRoute = route.match(
    /^\/api\/projects\/([\w-]+)\/import-paths$/,
  );
  if (method === "POST" && importPathsRoute) {
    const data = z
      .object({
        fileRefs: z.array(z.string().min(1).max(4000)).min(1).max(12),
        name: z.string().optional(),
        assetId: z.string().optional(),
        sourceRef: z.string().optional(),
      })
      .parse(body);
    return core.importPaths(importPathsRoute[1], data.fileRefs, {
      name: data.name,
      assetId: data.assetId,
      sourceRef: data.sourceRef,
      allowExternalCopy: true,
    });
  }
  const operation = route.match(/^\/api\/tools\/([\w_]+)$/);
  if (method === "POST" && operation) return dispatch(core, operation[1], body);
  const uploadSessionInit = route.match(
    /^\/api\/projects\/([\w-]+)\/import\/session$/,
  );
  if (method === "POST" && uploadSessionInit) {
    const data = z
      .object({
        files: z
          .array(
            z.object({
              name: z.string().min(1).max(260),
              sizeBytes: z.number().int().positive(),
            }),
          )
          .min(1)
          .max(12),
        name: z.string().optional(),
        assetId: z.string().optional(),
        sourceRef: z.string().optional(),
      })
      .parse(body);
    const workDir = core.getProjectWorkDir(uploadSessionInit[1]);
    return core.uploadSessions.create({
      projectId: uploadSessionInit[1],
      projectWorkDir: workDir,
      files: data.files,
      name: data.name,
      assetId: data.assetId,
      sourceRef: data.sourceRef,
      failFn: failUi,
    });
  }
  const uploadSessionChunk = route.match(
    /^\/api\/projects\/([\w-]+)\/import\/chunk$/,
  );
  if (method === "POST" && uploadSessionChunk) {
    const data = z
      .object({
        sessionId: z.string().min(1).max(120),
        fileIndex: z.number().int().nonnegative().max(11),
        offset: z.number().int().nonnegative(),
        base64: z.string().min(1),
      })
      .parse(body);
    return core.uploadSessions.appendChunk({
      projectId: uploadSessionChunk[1],
      sessionId: data.sessionId,
      fileIndex: data.fileIndex,
      offset: data.offset,
      base64: data.base64,
      failFn: failUi,
    });
  }
  const uploadSessionCommit = route.match(
    /^\/api\/projects\/([\w-]+)\/import\/commit$/,
  );
  if (method === "POST" && uploadSessionCommit) {
    const data = z
      .object({
        sessionId: z.string().min(1).max(120),
      })
      .parse(body);
    const taken = core.uploadSessions.takeForCommit({
      projectId: uploadSessionCommit[1],
      sessionId: data.sessionId,
      failFn: failUi,
    });
    try {
      return core.importStagedFiles(
        uploadSessionCommit[1],
        taken.stagedFiles,
        taken.options,
      );
    } finally {
      taken.cleanup();
    }
  }
  const uploadSessionAbort = route.match(
    /^\/api\/projects\/([\w-]+)\/import\/abort$/,
  );
  if (method === "POST" && uploadSessionAbort) {
    const data = z
      .object({
        sessionId: z.string().min(1).max(120),
      })
      .parse(body);
    return {
      aborted: core.uploadSessions.abort(uploadSessionAbort[1], data.sessionId),
    };
  }
  const upload = route.match(/^\/api\/projects\/([\w-]+)\/import$/);
  if (method === "POST" && upload) {
    const data = z
      .object({
        files: z
          .array(z.object({ name: z.string(), base64: z.string() }))
          .min(1)
          .max(12),
        name: z.string().optional(),
        assetId: z.string().optional(),
      })
      .parse(body);
    const maxBytes = 200 * 1024 * 1024;
    if (
      data.files.reduce((sum, f) => sum + f.base64.length, 0) >
      Math.ceil(maxBytes / 3) * 4 + 48
    )
      throw new StudioError(400, "文件集超过 200 MB");
    if (
      data.files.some(
        (f) =>
          !/^(?:[A-Za-z0-9+/]{4})*(?:[A-Za-z0-9+/]{2}==|[A-Za-z0-9+/]{3}=)?$/.test(
            f.base64,
          ),
      )
    )
      throw new StudioError(400, "文件编码无效");
    return core.importFiles(
      upload[1],
      data.files.map((f) => ({
        name: f.name,
        bytes: Buffer.from(f.base64, "base64"),
      })),
      {
        name: data.name,
        assetId: data.assetId,
      },
    );
  }
  const media = route.match(
    /^\/api\/projects\/([\w-]+)\/files\/([\w-]+)\/(\d+)(\/http)?$/,
  );
  if (method === "GET" && media) {
    const projectId = media[1];
    const revisionId = media[2];
    const fileIndex = Number(media[3]);
    if (args.cancelTransfer && args.transferId) {
      return { released: core.transfers.release(args.transferId) };
    }
    if (media[4]) {
      const verified = core.assetFileVerified(projectId, revisionId, fileIndex);
      const handle = core.transfers.open({
        projectId,
        revisionId,
        index: fileIndex,
        projectRoot: verified.projectRoot,
        filePath: verified.file,
        identity: verified.identity,
        metadata: verified.metadata,
        failFn: failUi,
      });
      return {
        url: assetHttpUrl(core.configDir, route.slice(0, -5)),
        mime: handle.mime,
        name: handle.name,
        total: handle.total,
        sha256: handle.sha256,
        transferId: handle.handleId,
      };
    }
    const offset = args.offset || 0;
    if (args.transferId) {
      return core.transfers.readChunk({
        handleId: args.transferId,
        projectId,
        revisionId,
        index: fileIndex,
        offset,
        failFn: failUi,
        onChunkBytesRead: core.stateHooks?.onChunkBytesRead,
      });
    }
    if (offset === 0) {
      const verified = core.assetFileVerified(projectId, revisionId, fileIndex);
      const handle = core.transfers.open({
        projectId,
        revisionId,
        index: fileIndex,
        projectRoot: verified.projectRoot,
        filePath: verified.file,
        identity: verified.identity,
        metadata: verified.metadata,
        failFn: failUi,
      });
      return core.transfers.readChunk({
        handleId: handle.handleId,
        projectId,
        revisionId,
        index: fileIndex,
        offset: 0,
        failFn: failUi,
        onChunkBytesRead: core.stateHooks?.onChunkBytesRead,
      });
    }
    // Legacy compatibility: callers passing offset > 0 without transferId.
    const { file, metadata } = core.assetFile(projectId, revisionId, fileIndex);
    const total = statSync(file).size;
    if (offset > total) throw new StudioError(400, "文件偏移无效");
    const bytes = Buffer.alloc(Math.min(512 * 1024, total - offset));
    const fd = openSync(file, "r");
    let count;
    try {
      count = readSync(fd, bytes, 0, bytes.length, offset);
    } finally {
      closeSync(fd);
    }
    core.stateHooks?.onChunkBytesRead?.(count, file);
    return {
      base64: bytes.subarray(0, count).toString("base64"),
      mime: metadata.mime,
      name: metadata.name,
      total,
      next: offset + count,
      eof: offset + count === total,
      sha256: metadata.sha256,
    };
  }
  throw new StudioError(400, "不允许调用此工作台接口");
}
