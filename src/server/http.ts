import { studioBuild } from "../shared/build.js";
import { reconcileGenerations } from "./generation.js";
import express from "express";
import multer from "multer";
import { createHash, randomUUID } from "node:crypto";
import { createWriteStream, existsSync, mkdirSync, rmSync } from "node:fs";
import path from "node:path";
import { z } from "zod";
import { StudioCore, StudioError } from "./core.js";
import { dispatch } from "./operations.js";
import {
  discoverLocalCharakuruProjects,
  dispatchCharacterWorkflowRoute,
  listClaimableDagNodes,
} from "./character-workflow.js";
import { pickDirectory, pickFiles } from "./directories.js";
import { fileURLToPath } from "node:url";
import { verifyAssetHttpUrl } from "./asset-http.js";
import {
  openCharacterSession,
  projectChangeVersion,
  ProjectChangeHub,
} from "./codex-collaboration.js";
import {
  MAX_IMPORT_COLLECTION_BYTES,
  MAX_IMPORT_FILES,
  type StagedImportFile,
} from "./upload-sessions.js";
import {
  applyStarterTemplateToCanvas,
  createProjectFromStarterTemplate,
  getStarterTemplatePreview,
  listStarterTemplates,
} from "./starter-templates.js";
const app = express();
const core = new StudioCore();
const changeHub = new ProjectChangeHub(core);
reconcileGenerations(core, { fullSweep: true });
let generationRecoveryTick = 0;
const generationRecovery = setInterval(() => {
  try {
    generationRecoveryTick++;
    reconcileGenerations(core, {
      fullSweep: generationRecoveryTick % 6 === 0,
    });
  } catch (e) {
    console.error("generation recovery", e);
  }
}, 10000);
generationRecovery.unref();
const port = Number(process.env.PORT || 4310);
const repo = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "../..",
);
app.disable("x-powered-by");
app.use((req, res, next) => {
  const allowed = ["127.0.0.1", "localhost", "[::1]"];
  const host = req.headers.host?.replace(/:\d+$/, "");
  if (!host || !allowed.includes(host))
    return res.status(403).json({ error: "只接受本地工作台请求" });
  // Only a short-lived, file-specific capability permits cross-origin reads.
  // Project APIs and writes retain their existing same-origin restriction.
  if (req.query.signature !== undefined || req.query.expires !== undefined) {
    if (
      !["GET", "HEAD", "OPTIONS"].includes(req.method) ||
      !verifyAssetHttpUrl(
        core.configDir,
        req.path,
        req.query.expires,
        req.query.signature,
      )
    )
      return res.status(403).json({ error: "文件链接无效或已过期" });
    res.setHeader("Access-Control-Allow-Origin", "*");
    res.setHeader("Cache-Control", "private, no-store");
    if (req.method === "OPTIONS") {
      res.setHeader("Access-Control-Allow-Methods", "GET, HEAD");
      res.setHeader("Access-Control-Allow-Private-Network", "true");
      return res.sendStatus(204);
    }
  } else if (req.headers.origin) {
    try {
      const u = new URL(req.headers.origin);
      if (!allowed.includes(u.hostname) || u.port !== String(port))
        return res.status(403).json({ error: "跨来源请求被拒绝" });
    } catch {
      return res.status(403).json({ error: "来源无效" });
    }
  }
  res.setHeader("X-Content-Type-Options", "nosniff");
  res.setHeader("Referrer-Policy", "no-referrer");
  next();
});
app.use("/api", express.json({ limit: "2mb" }));
app.get("/api/health", (_req, res) =>
  res.json({
    status: "ok",
    schemaVersion: 1,
    build: studioBuild,
    node: process.version,
    capabilities: {
      provider: false,
      embeddedApp: "registered",
      canvasInputs: true,
      assetHttp: "signed-binary",
      engine: "not_verified",
    },
  }),
);
app.get("/api/projects", (_req, res) => res.json(core.listProjects()));
app.get("/api/templates", (_req, res) =>
  res.json({ templates: listStarterTemplates({ runtimeRoot: repo }) }),
);
app.get("/api/templates/:id/preview", (req, res) => {
  const { filePath, mime } = getStarterTemplatePreview(req.params.id, repo);
  res.setHeader("Content-Type", mime);
  res.setHeader("Cache-Control", "public, max-age=3600");
  res.setHeader("Content-Security-Policy", "default-src 'none'; sandbox");
  res.sendFile(filePath);
});
app.post("/api/projects/from-template", (req, res) =>
  res.json(
    createProjectFromStarterTemplate(core, req.body, { runtimeRoot: repo }),
  ),
);
app.post("/api/projects/:id/canvases/:canvasId/apply-template", (req, res) =>
  res.json(
    applyStarterTemplateToCanvas(
      core,
      {
        ...(req.body && typeof req.body === "object" ? req.body : {}),
        projectId: req.params.id,
        canvasId: req.params.canvasId,
      },
      { runtimeRoot: repo },
    ),
  ),
);
app.get("/api/projects/:id/change-version", (req, res) =>
  res.json(
    projectChangeVersion(core, req.params.id, {
      verifyExternalState: req.query.verifyExternal === "1",
    }),
  ),
);
app.get("/api/projects/:id/delta", (req, res) => {
  const parseOptInt = (v: unknown) => {
    if (v === undefined || v === "") return undefined;
    if (typeof v !== "string" || !/^\d+$/.test(v)) return -1;
    const n = Number(v);
    return Number.isSafeInteger(n) && n >= 0 ? n : -1;
  };
  res.json(
    core.snapshotDelta(req.params.id, {
      changeSeq: parseOptInt(req.query.changeSeq),
      liveSeq: parseOptInt(req.query.liveSeq),
      projectMetaSeq: parseOptInt(req.query.projectMetaSeq),
      syncEpoch:
        typeof req.query.syncEpoch === "string"
          ? req.query.syncEpoch
          : undefined,
    }),
  );
});
app.get("/api/projects/:id/changes", (req, res) => {
  res.setHeader("Content-Type", "text/event-stream");
  res.setHeader("Cache-Control", "no-cache, no-transform");
  res.setHeader("Connection", "keep-alive");
  res.flushHeaders();
  let closed = false;
  const unsubscribe = changeHub.subscribe(req.params.id, {
    onChange: (state) => {
      if (!closed) res.write(`data: ${JSON.stringify(state)}\n\n`);
    },
    onKeepalive: () => {
      if (!closed) res.write(": keepalive\n\n");
    },
    onError: () => {
      if (!closed) {
        closed = true;
        res.end();
      }
    },
  });
  res.on("close", () => {
    closed = true;
    unsubscribe();
  });
});
app.post(
  "/api/projects/:id/character-workflow/open-codex-session",
  async (req, res) =>
    res.json(await openCharacterSession(core, req.params.id, req.body)),
);
app.get("/api/charakuru/local-projects", (_req, res) =>
  res.json({ projects: discoverLocalCharakuruProjects() }),
);
app.get("/api/projects/:id/character-workflow/claimable", (req, res) =>
  res.json(
    listClaimableDagNodes(core, {
      projectId: req.params.id,
      runId: typeof req.query.runId === "string" ? req.query.runId : undefined,
    }),
  ),
);
app.post("/api/projects/:id/character-workflow/:action", async (req, res) =>
  res.json(
    await dispatchCharacterWorkflowRoute(
      core,
      req.params.id,
      req.params.action,
      req.body,
    ),
  ),
);
app.post("/api/directories/pick", async (req, res) =>
  res.json(await pickDirectory(req.body)),
);
app.post("/api/files/pick", async (req, res) =>
  res.json(await pickFiles(req.body)),
);
app.get("/api/projects/:id", (req, res) =>
  res.json(core.snapshot(req.params.id)),
);
app.get("/api/projects/:id/workspace-files", (req, res) =>
  res.json({ files: core.listWorkspaceFiles(req.params.id) }),
);
app.post("/api/projects/:id/import-paths", (req, res) => {
  const body = z
    .object({
      fileRefs: z.array(z.string().min(1).max(4000)).min(1).max(12),
      name: z.string().optional(),
      assetId: z.string().optional(),
      sourceRef: z.string().optional(),
    })
    .parse(req.body);
  res.json(
    core.importPaths(req.params.id, body.fileRefs, {
      name: body.name,
      assetId: body.assetId,
      sourceRef: body.sourceRef,
      allowExternalCopy: true,
    }),
  );
});
app.post("/api/tools/:tool", async (req, res) =>
  res.json(await dispatch(core, req.params.tool, req.body)),
);
interface StreamingUploadContext {
  stageDir: string;
  totalBytes: number;
  fileCount: number;
  aborted: boolean;
  cleaned: boolean;
  cleanup: () => void;
}
type RequestWithUploadCtx = express.Request & {
  __uploadCtx?: StreamingUploadContext;
};
interface StagedMulterFile extends Express.Multer.File {
  stagedPath?: string;
  stagedSha256?: string;
  stagedSize?: number;
}
function ensureUploadCtx(req: RequestWithUploadCtx): StreamingUploadContext {
  if (req.__uploadCtx) return req.__uploadCtx;
  const projectId = String(req.params.id || "");
  const workDir = core.getProjectWorkDir(projectId);
  const stageDir = path.join(workDir, `.http-upload-${randomUUID()}`);
  mkdirSync(stageDir, { recursive: true });
  const ctx: StreamingUploadContext = {
    stageDir,
    totalBytes: 0,
    fileCount: 0,
    aborted: false,
    cleaned: false,
    cleanup() {
      if (ctx.cleaned) return;
      ctx.cleaned = true;
      try {
        rmSync(stageDir, { recursive: true, force: true });
      } catch {}
    },
  };
  req.on("aborted", () => {
    ctx.aborted = true;
    ctx.cleanup();
  });
  req.__uploadCtx = ctx;
  return ctx;
}
const streamingUploadStorage: multer.StorageEngine = {
  _handleFile(req, file, cb) {
    let ctx: StreamingUploadContext;
    try {
      ctx = ensureUploadCtx(req as RequestWithUploadCtx);
    } catch (error) {
      return cb(error as Error);
    }
    if (ctx.aborted) {
      return cb(new StudioError(499, "上传已取消"));
    }
    const index = ctx.fileCount++;
    if (ctx.fileCount > MAX_IMPORT_FILES) {
      ctx.cleanup();
      return cb(new StudioError(400, "每次提交 1 至 12 个文件"));
    }
    const tempPath = path.join(ctx.stageDir, `${index}.part`);
    const out = createWriteStream(tempPath, { flags: "wx", mode: 0o644 });
    const hash = createHash("sha256");
    let fileSize = 0;
    let settled = false;
    const failStream = (err: Error) => {
      if (settled) return;
      settled = true;
      file.stream.unpipe(out);
      file.stream.resume();
      out.destroy();
      ctx.cleanup();
      cb(err);
    };
    file.stream.on("data", (chunk: Buffer) => {
      if (settled) return;
      if (ctx.aborted) {
        failStream(new StudioError(499, "上传已取消"));
        return;
      }
      fileSize += chunk.length;
      ctx.totalBytes += chunk.length;
      if (ctx.totalBytes > MAX_IMPORT_COLLECTION_BYTES) {
        failStream(new StudioError(400, "文件集超过 200 MB"));
        return;
      }
      hash.update(chunk);
    });
    file.stream.on("error", (err) => failStream(err));
    out.on("error", (err) => failStream(err));
    out.on("finish", () => {
      if (settled) return;
      if (ctx.aborted) {
        failStream(new StudioError(499, "上传已取消"));
        return;
      }
      settled = true;
      cb(null, {
        path: tempPath,
        size: fileSize,
        stagedPath: tempPath,
        stagedSha256: hash.digest("hex"),
        stagedSize: fileSize,
      } as Partial<StagedMulterFile>);
    });
    file.stream.pipe(out);
  },
  _removeFile(req, _file, cb) {
    (req as RequestWithUploadCtx).__uploadCtx?.cleanup();
    cb(null);
  },
};
const upload = multer({
  storage: streamingUploadStorage,
  limits: {
    fileSize: MAX_IMPORT_COLLECTION_BYTES,
    files: MAX_IMPORT_FILES,
    fields: 8,
    fieldSize: 12000,
  },
});
app.post("/api/projects/:id/import", upload.array("files", 12), (req, res) => {
  const ctx = (req as RequestWithUploadCtx).__uploadCtx;
  try {
    const files = (req.files as StagedMulterFile[]) || [];
    const opts = z
      .object({
        name: z.string().optional(),
        assetId: z.string().optional(),
        sourceRef: z.string().optional(),
      })
      .parse(req.body);
    const staged: StagedImportFile[] = files.map((f) => ({
      name: f.originalname,
      tempPath: f.stagedPath || f.path,
      sizeBytes: f.stagedSize ?? f.size,
      sha256: f.stagedSha256 || "",
    }));
    res.json(core.importStagedFiles(req.params.id as string, staged, opts));
  } finally {
    ctx?.cleanup();
  }
});
app.get("/api/projects/:id/files/:revisionId/:index", (req, res) => {
  const index = z.coerce.number().int().nonnegative().parse(req.params.index);
  const { file, metadata } = core.assetFile(
    req.params.id as string,
    req.params.revisionId as string,
    index,
  );
  res.setHeader("Content-Type", metadata.mime);
  res.setHeader("Content-Security-Policy", "default-src 'none'; sandbox");
  if (
    req.query.download ||
    metadata.mime === "text/plain" ||
    metadata.mime === "application/octet-stream"
  )
    res.attachment(metadata.name);
  res.setHeader("Content-Type", metadata.mime);
  res.sendFile(file, { dotfiles: "allow" });
});
if (
  process.env.NODE_ENV === "production" ||
  process.argv.includes("--production")
) {
  app.use(express.static(path.join(repo, "dist/ui")));
  app.get("/{*rest}", (_req, res) =>
    res.sendFile(path.join(repo, "dist/ui/index.html")),
  );
} else {
  const { createServer } = await import("vite");
  const vite = await createServer({
    root: repo,
    server: { middlewareMode: true },
    appType: "spa",
  });
  app.use(vite.middlewares);
}
app.use(
  (
    error: any,
    _req: express.Request,
    res: express.Response,
    _next: express.NextFunction,
  ) => {
    const status =
      error instanceof StudioError
        ? error.status
        : error instanceof z.ZodError || error instanceof multer.MulterError
          ? 400
          : 500;
    if (status === 500) console.error(error);
    res
      .type("application/json")
      .status(status)
      .json({
        error:
          status === 500 && !(error instanceof StudioError && error.code)
            ? "本地服务操作失败；详情见服务日志"
            : error.message,
        ...(error instanceof StudioError && error.code
          ? { code: error.code }
          : {}),
      });
  },
);
const server = app.listen(port, "127.0.0.1", () =>
  console.log(`Open Game Studio → http://127.0.0.1:${port}`),
);
const stop = () => {
  clearInterval(generationRecovery);
  changeHub.close();
  server.close(() => {
    void core.close().finally(() => {
      process.exit(0);
    });
  });
};
process.on("SIGINT", stop);
process.on("SIGTERM", stop);
