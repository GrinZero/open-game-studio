import { DatabaseSync } from "node:sqlite";
import { createHash, randomUUID } from "node:crypto";
import {
  closeSync,
  constants as fsConstants,
  existsSync,
  fsyncSync,
  linkSync,
  lstatSync,
  mkdirSync,
  openSync,
  promises as fsPromises,
  readdirSync,
  realpathSync,
  readFileSync,
  writeFileSync,
  writeSync,
  renameSync,
  rmSync,
  statSync,
  unlinkSync,
} from "node:fs";
import path from "node:path";
import os from "node:os";
import { z } from "zod";
import type {
  GenerationTask,
  Asset,
  AssetFile,
  AssetKind,
  AssetRevision,
  Canvas,
  CanvasInputSnapshot,
  ExportBundle,
  Project,
  ProjectSnapshot,
  ReviewDecision,
  StudioNode,
  WorkflowInstance,
  WorkflowRun,
  WorkflowStep,
} from "../shared/types.js";
import {
  canvasConnectionError,
  canvasInputPrompt,
  resolveCanvasInputs,
} from "../shared/canvas-inputs.js";
import {
  createInitialMonsterState,
  createInitialWorkflowDag,
  createInitialWorkflowState,
  getWorkflowTemplate,
  resolveWorkflowTemplateId,
  syncDagToMacroSteps,
  syncMacroStepsToDag,
  validateMonsterGate10Summary,
  type CharacterTemplateId,
} from "../shared/character-dag.js";
import {
  inspectGlbDeformableFile,
  selectSingleGlbFileFromRevision,
} from "./glb-contract.js";
import {
  captureFileIdentityFromStat,
  copyFileStreamingVerified,
  identifyFilePath,
  ProjectFileDedupIndex,
  sameFileIdentity,
  serializeFileIdentity,
  statFileIdentity,
  streamHashAndOptionalText,
  streamHashFile,
  type DedupMatch,
  type FileIdentity,
  type StreamingIoTelemetry,
} from "./file-streaming.js";
import { AssetTransferManager } from "./transfer-handles.js";
import {
  BoundedUploadSessionManager,
  MAX_IMPORT_COLLECTION_BYTES,
  MAX_IMPORT_FILES,
  type StagedImportFile,
} from "./upload-sessions.js";
import type {
  ProjectSyncCursor,
  SnapshotDeltaResponse,
} from "../shared/snapshot-sync.js";

export class StudioError extends Error {
  constructor(
    public status: number,
    message: string,
    public code?: string,
  ) {
    super(message);
  }
}
export interface StudioStateHooks {
  onStateExportWrite?: (ctx: {
    projectId: string;
    seq: number;
    stateFile: string;
    tmpFile: string;
    serialized: string;
  }) => void;
  onBeforeStateSwap?: (ctx: {
    projectId: string;
    seq: number;
    stateFile: string;
    tmpFile: string;
  }) => void;
  onBeforeAtomicSwap?: (ctx: {
    projectId: string;
    seq: number;
    stateFile: string;
    tmpFile: string;
    backupFile: string;
  }) => void;
  onBeforeRestoreBackup?: (ctx: {
    projectId: string;
    stateFile: string;
    backupFile: string;
  }) => void;
  onStateExportAfterRenameBeforeConfirm?: (ctx: {
    projectId: string;
    seq: number;
    stateFile: string;
  }) => void;
  onBeforeHydrateTransaction?: (ctx: {
    projectId?: string;
    fileSha: string;
  }) => void;
  onDbSql?: (sql: string) => void;
  onVerifyBytesRead?: (bytes: number, filePath: string) => void;
  onChunkBytesRead?: (bytes: number, filePath: string) => void;
  onDedupDirWalk?: (root: string, fileCount: number) => void;
  onDedupHashRead?: (filePath: string, cacheHit: boolean) => void;
  onStateReconcileRead?: (ctx: {
    projectId?: string;
    stateFile: string;
    cacheHit: boolean;
  }) => void;
  exportCoalesceMs?: number;
}
export interface ProjectExportError {
  message: string;
  code?: string;
  status: number;
  seq: number;
  at: string;
}
export interface ProjectExportStatus {
  projectId: string;
  changeSeq: number;
  pendingExportSeq: number;
  exportedSeq: number;
  pending: boolean;
  scheduled: boolean;
  inFlight: boolean;
  lastError?: ProjectExportError;
}
interface ProjectExportSchedulerState {
  project: Project;
  targetSeq: number;
  forceIfMissing: boolean;
  pendingSchedule: boolean;
  timer: ReturnType<typeof setTimeout> | null;
  inFlight: Promise<void> | null;
  inFlightExportSha?: string;
  needsTrailingRun: boolean;
  lastError?: ProjectExportError;
  lastErrorObject?: Error;
}
const DEFAULT_EXPORT_COALESCE_MS = 20;
function fail(message: string, status = 400, code?: string): never {
  throw new StudioError(status, message, code);
}
const uid = (prefix: string) => `${prefix}_${randomUUID()}`;
const now = () => new Date().toISOString();
const json = (v: unknown) => JSON.stringify(v);
const nameSchema = z.string().trim().min(1).max(120);
const idSchema = z.string().min(1).max(100);
const position = z.object({
  x: z.number().finite().min(-100000).max(100000),
  y: z.number().finite().min(-100000).max(100000),
});
const nodeWidth = z.number().finite().min(160).max(4000);
const nodeHeight = z.number().finite().min(120).max(4000);
const nodeSchema = z
  .object({
    width: nodeWidth.optional(),
    height: nodeHeight.optional(),
    id: idSchema,
    type: z.enum(["asset", "note", "workflow", "generation"]),
    position,
    data: z.object({
      title: nameSchema,
      assetId: idSchema.optional(),
      revisionId: idSchema.optional(),
      text: z.string().max(30000).optional(),
      instanceId: idSchema.optional(),
      taskId: idSchema.optional(),
    }),
  })
  .refine(
    (node) => (node.width === undefined) === (node.height === undefined),
    {
      message: "节点宽高必须同时设置或省略",
    },
  );
const edgeSchema = z.object({
  id: idSchema,
  source: idSchema,
  target: idSchema,
  kind: z.literal("reference"),
});
const defaultTemplate = getWorkflowTemplate("character_whole");
const templateIdSchema = z.enum(["character_whole", "monster_vnext"]);
function initialStepStatus(mode: WorkflowStep["mode"]): WorkflowStep["status"] {
  return mode === "review"
    ? "awaiting_review"
    : mode === "agent"
      ? "awaiting_agent"
      : "awaiting_manual";
}
function ensureRunDag(r: WorkflowRun, fromLegacyMacro = false): WorkflowRun {
  const templateId = resolveWorkflowTemplateId(r);
  const template = getWorkflowTemplate(templateId);
  const hadDag = Boolean(r.dag && r.dag.length);
  if (!r.templateVersion) {
    r.templateVersion = template.version;
  }
  if (!r.dag || !r.dag.length) {
    r.dag = createInitialWorkflowDag(templateId, r.inputRevisionIds || []);
  }
  if (!r.dagState) {
    const firstImgItem = r.inputSnapshot?.items.find((i) => i.kind === "image");
    const firstModelItem = r.inputSnapshot?.items.find(
      (i) => i.kind === "model",
    );
    r.dagState = createInitialWorkflowState(templateId, {
      characterName:
        firstModelItem?.title ||
        firstImgItem?.title ||
        (templateId === "monster_vnext" ? "怪物制作" : "角色制作"),
      stylePrompt: r.inputSnapshot?.prompt || "",
      initialImageRevisionId: firstImgItem?.revisionId,
      initialImagePath: firstImgItem?.files?.[0]?.relativePath,
      sourceModelRevisionId: firstModelItem?.revisionId,
      sourceModelRelativePath: firstModelItem?.files?.[0]?.relativePath,
    });
  } else if (templateId === "monster_vnext" && !r.dagState.monster) {
    const firstModelItem = r.inputSnapshot?.items.find(
      (i) => i.kind === "model",
    );
    r.dagState.monster = createInitialMonsterState({
      sourceModelRevisionId: firstModelItem?.revisionId,
      sourceModelRelativePath: firstModelItem?.files?.[0]?.relativePath,
    });
  }
  if (r.dagState?.importedCharakit) {
    for (const n of r.dag) {
      n.status = "succeeded";
      n.stale = false;
      delete n.completedInputStamp;
    }
  }
  if (!hadDag || fromLegacyMacro) {
    syncMacroStepsToDag(r);
  } else {
    syncDagToMacroSteps(r);
  }
  return r;
}
function openDb(file: string, onDbSql?: (sql: string) => void) {
  const d = new DatabaseSync(file);
  d.exec(
    "PRAGMA busy_timeout=5000; PRAGMA journal_mode=WAL; PRAGMA foreign_keys=ON;",
  );
  if (onDbSql) {
    const origExec = d.exec.bind(d);
    d.exec = ((sql: string) => {
      onDbSql(sql);
      return origExec(sql);
    }) as typeof d.exec;
    const origPrepare = d.prepare.bind(d);
    d.prepare = ((sql: string) => {
      onDbSql(sql);
      return origPrepare(sql);
    }) as typeof d.prepare;
  }
  return d;
}
function transaction<T>(db: DatabaseSync, fn: () => T): T {
  db.exec("BEGIN IMMEDIATE");
  try {
    const v = fn();
    db.exec("COMMIT");
    return v;
  } catch (e) {
    db.exec("ROLLBACK");
    throw e;
  }
}
function rows<T>(db: DatabaseSync, table: string): T[] {
  return (
    db.prepare(`SELECT data FROM ${table}`).all() as { data: string }[]
  ).map((r) => JSON.parse(r.data));
}
export function attachRevisionsByAssetId(
  assets: Asset[],
  revisions: AssetRevision[],
): Asset[] {
  const byAsset = new Map<string, AssetRevision[]>();
  for (const rev of revisions) {
    let bucket = byAsset.get(rev.assetId);
    if (!bucket) {
      bucket = [];
      byAsset.set(rev.assetId, bucket);
    }
    bucket.push(rev);
  }
  return assets.map((asset) => ({
    ...asset,
    revisions: byAsset.get(asset.id) || [],
  }));
}
function inputAssets(db: DatabaseSync): Asset[] {
  return attachRevisionsByAssetId(
    rows<Asset>(db, "assets"),
    rows<AssetRevision>(db, "revisions"),
  );
}
function get<T>(db: DatabaseSync, table: string, id: string): T {
  const r = db.prepare(`SELECT data FROM ${table} WHERE id=?`).get(id) as
    | { data: string }
    | undefined;
  if (!r) fail("对象不存在", 404);
  return JSON.parse(r!.data);
}
function put<T extends { id: string }>(
  db: DatabaseSync,
  table: string,
  obj: T,
) {
  db.prepare(
    `INSERT INTO ${table}(id,data) VALUES (?,?) ON CONFLICT(id) DO UPDATE SET data=excluded.data`,
  ).run(obj.id, json(obj));
}
function getMeta(db: DatabaseSync, key: string): string | undefined {
  const row = db
    .prepare("SELECT value FROM meta WHERE key=?")
    .get(key) as { value: string } | undefined;
  return row?.value;
}
function getMetaInt(db: DatabaseSync, key: string): number {
  const raw = getMeta(db, key);
  if (raw === undefined) return 0;
  const parsed = Number.parseInt(raw, 10);
  return Number.isFinite(parsed) && parsed >= 0 ? parsed : 0;
}
function setMeta(db: DatabaseSync, key: string, value: string) {
  db.prepare(
    "INSERT INTO meta(key,value) VALUES (?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
  ).run(key, value);
}
function getTotalChanges(db: DatabaseSync): number {
  const row = db.prepare("SELECT total_changes() AS n").get() as
    | { n: number }
    | undefined;
  return Number(row?.n ?? 0);
}
function buildProjectMeta(p: Project) {
  return {
    id: p.id,
    name: p.name,
    engine: p.engine,
    collection: p.collection,
    archived: p.archived,
    createdAt: p.createdAt,
    updatedAt: p.updatedAt,
    ...(p.cover ? { cover: p.cover } : {}),
  };
}
function sleepAsync(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}
async function pathExistsAsync(filePath: string): Promise<boolean> {
  try {
    await fsPromises.access(filePath);
    return true;
  } catch {
    return false;
  }
}
function isProcessAlive(pid: number): boolean {
  if (!Number.isInteger(pid) || pid <= 0) return false;
  try {
    process.kill(pid, 0);
    return true;
  } catch (error: any) {
    return error?.code === "EPERM";
  }
}
async function writeAndFsyncTempFileAsync(tmpFile: string, content: string) {
  const buffer = Buffer.from(content, "utf8");
  const fh = await fsPromises.open(tmpFile, "w", 0o644);
  try {
    let offset = 0;
    while (offset < buffer.length) {
      const { bytesWritten } = await fh.write(
        buffer,
        offset,
        buffer.length - offset,
      );
      offset += bytesWritten;
    }
    await fh.sync();
  } finally {
    await fh.close();
  }
}
async function fsyncDirectoryBestEffortAsync(dir: string) {
  try {
    const dirFh = await fsPromises.open(dir, fsConstants.O_RDONLY);
    try {
      await dirFh.sync();
    } finally {
      await dirFh.close();
    }
  } catch {
    /* Directory fsync may not be supported on all filesystems. */
  }
}
async function ensureStudioGitignoreAsync(dir: string) {
  const ignoreFile = path.join(dir, ".gitignore");
  if (!(await pathExistsAsync(ignoreFile))) {
    await fsPromises.writeFile(
      ignoreFile,
      "studio.db-wal\nstudio.db-shm\nwork/\n",
    );
  }
}
const PORTABLE_TABLES = [
  "assets",
  "revisions",
  "canvases",
  "tasks",
  "runs",
  "reviews",
  "exports",
] as const;
interface ParsedPortableState {
  schemaVersion: number;
  changeSeq?: number;
  project: Record<string, any> & { id: string };
  assets?: Array<{ id: string }>;
  revisions?: Array<{ id: string }>;
  canvases?: Array<{ id: string }>;
  tasks?: Array<{ id: string }>;
  runs?: Array<{ id: string }>;
  reviews?: Array<{ id: string }>;
  exports?: Array<{ id: string }>;
}
function parseAndValidatePortableState(raw: string): ParsedPortableState {
  let parsed: unknown;
  try {
    parsed = JSON.parse(raw);
  } catch (error) {
    fail(
      `项目快照 .game-studio/state.json 解析失败，已保留原件并中止操作（${error instanceof Error ? error.message : String(error)}）`,
      409,
      "STATE_FILE_CORRUPT",
    );
  }
  if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
    fail(
      "项目快照 .game-studio/state.json 顶层结构无效，已保留原件并中止操作",
      409,
      "STATE_FILE_CORRUPT",
    );
  }
  const obj = parsed as Record<string, unknown>;
  if (
    obj.schemaVersion !== undefined &&
    obj.schemaVersion !== 1
  ) {
    fail(
      `项目快照 .game-studio/state.json schemaVersion 不受支持：${String(obj.schemaVersion)}`,
      409,
      "STATE_FILE_CORRUPT",
    );
  }
  if (
    obj.changeSeq !== undefined &&
    (typeof obj.changeSeq !== "number" ||
      !Number.isSafeInteger(obj.changeSeq) ||
      obj.changeSeq < 1)
  ) {
    fail(
      `项目快照 .game-studio/state.json changeSeq 字段无效：${String(obj.changeSeq)}`,
      409,
      "STATE_FILE_CORRUPT",
    );
  }
  const proj = obj.project;
  if (
    !proj ||
    typeof proj !== "object" ||
    Array.isArray(proj) ||
    typeof (proj as Record<string, unknown>).id !== "string" ||
    !(proj as Record<string, unknown>).id
  ) {
    fail(
      "项目快照 .game-studio/state.json 缺少合法的 project.id，已保留原件并中止操作",
      409,
      "STATE_FILE_CORRUPT",
    );
  }
  for (const table of PORTABLE_TABLES) {
    const val = obj[table];
    if (val === undefined) continue;
    if (!Array.isArray(val)) {
      fail(
        `项目快照 .game-studio/state.json 表 ${table} 不是数组，已保留原件并中止操作`,
        409,
        "STATE_FILE_CORRUPT",
      );
    }
    const seenIds = new Set<string>();
    for (let i = 0; i < val.length; i++) {
      const item = val[i];
      if (
        !item ||
        typeof item !== "object" ||
        Array.isArray(item) ||
        typeof (item as Record<string, unknown>).id !== "string" ||
        !(item as Record<string, unknown>).id
      ) {
        fail(
          `项目快照 .game-studio/state.json 表 ${table}[${i}] 缺少合法 id，已保留原件并中止操作`,
          409,
          "STATE_FILE_CORRUPT",
        );
      }
      const rowId = (item as Record<string, unknown>).id as string;
      if (seenIds.has(rowId)) {
        fail(
          `项目快照 .game-studio/state.json 表 ${table} 存在重复主键 id=${rowId}，已保留原件并中止操作`,
          409,
          "STATE_FILE_CORRUPT",
        );
      }
      seenIds.add(rowId);
    }
  }
  return obj as unknown as ParsedPortableState;
}
async function withProjectExportLock<T>(
  root: string,
  fn: () => Promise<T> | T,
): Promise<T> {
  const dir = path.join(root, ".game-studio");
  if (!(await pathExistsAsync(dir))) {
    throw new Error(".game-studio 目录不存在");
  }
  const lockPath = path.join(dir, ".state.export.lock");
  const deadline = Date.now() + 10_000;
  let acquired = false;
  while (!acquired) {
    try {
      const fh = await fsPromises.open(
        lockPath,
        fsConstants.O_CREAT | fsConstants.O_EXCL | fsConstants.O_RDWR,
        0o644,
      );
      try {
        await fh.writeFile(
          JSON.stringify({ pid: process.pid, createdAt: Date.now() }),
        );
      } finally {
        await fh.close();
      }
      acquired = true;
    } catch (error: any) {
      if (error?.code !== "EEXIST") throw error;
      let stale = false;
      try {
        const raw = await fsPromises.readFile(lockPath, "utf8");
        const parsed = JSON.parse(raw) as { pid?: number; createdAt?: number };
        const ageMs =
          typeof parsed.createdAt === "number"
            ? Date.now() - parsed.createdAt
            : Number.POSITIVE_INFINITY;
        if (
          ageMs > 30_000 ||
          (typeof parsed.pid === "number" && !isProcessAlive(parsed.pid))
        ) {
          stale = true;
        }
      } catch {
        try {
          const st = await fsPromises.stat(lockPath);
          if (Date.now() - st.mtimeMs > 30_000) stale = true;
        } catch {
          stale = true;
        }
      }
      if (stale) {
        try {
          await fsPromises.unlink(lockPath);
        } catch {}
        continue;
      }
      if (Date.now() >= deadline) {
        fail("项目状态文件导出锁等待超时，请稍后重试", 503, "STATE_LOCK_TIMEOUT");
      }
      await sleepAsync(10);
    }
  }
  try {
    return await fn();
  } finally {
    try {
      await fsPromises.unlink(lockPath);
    } catch {}
  }
}
const ENTITY_CHANGE_TRIGGERS_SQL = `
CREATE TABLE IF NOT EXISTS entity_changes(seq INTEGER PRIMARY KEY AUTOINCREMENT,entity_type TEXT NOT NULL,entity_id TEXT NOT NULL,op TEXT NOT NULL,change_seq INTEGER NOT NULL);
CREATE INDEX IF NOT EXISTS idx_entity_changes_change_seq ON entity_changes(change_seq);
CREATE TABLE IF NOT EXISTS change_commits(change_seq INTEGER PRIMARY KEY,expected_rows INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS live_change_runs(live_seq INTEGER NOT NULL,run_id TEXT NOT NULL,PRIMARY KEY(live_seq,run_id));
CREATE TABLE IF NOT EXISTS live_commits(live_seq INTEGER PRIMARY KEY,expected_rows INTEGER NOT NULL);
CREATE INDEX IF NOT EXISTS idx_revisions_asset_id ON revisions(json_extract(data, '$.assetId'));
CREATE TRIGGER IF NOT EXISTS trg_ec_assets_ins AFTER INSERT ON assets BEGIN INSERT INTO entity_changes(entity_type,entity_id,op,change_seq) VALUES ('assets',NEW.id,'upsert',0); END;
CREATE TRIGGER IF NOT EXISTS trg_ec_assets_upd AFTER UPDATE ON assets BEGIN INSERT INTO entity_changes(entity_type,entity_id,op,change_seq) VALUES ('assets',NEW.id,'upsert',0); END;
CREATE TRIGGER IF NOT EXISTS trg_ec_assets_del AFTER DELETE ON assets BEGIN INSERT INTO entity_changes(entity_type,entity_id,op,change_seq) VALUES ('assets',OLD.id,'delete',0); END;
CREATE TRIGGER IF NOT EXISTS trg_ec_revisions_ins AFTER INSERT ON revisions BEGIN INSERT INTO entity_changes(entity_type,entity_id,op,change_seq) VALUES ('revisions',COALESCE(json_extract(NEW.data,'$.assetId'),NEW.id),'upsert',0); END;
CREATE TRIGGER IF NOT EXISTS trg_ec_revisions_upd AFTER UPDATE ON revisions BEGIN INSERT INTO entity_changes(entity_type,entity_id,op,change_seq) VALUES ('revisions',COALESCE(json_extract(NEW.data,'$.assetId'),NEW.id),'upsert',0); END;
CREATE TRIGGER IF NOT EXISTS trg_ec_revisions_del AFTER DELETE ON revisions BEGIN INSERT INTO entity_changes(entity_type,entity_id,op,change_seq) VALUES ('revisions',COALESCE(json_extract(OLD.data,'$.assetId'),OLD.id),'delete',0); END;
CREATE TRIGGER IF NOT EXISTS trg_ec_canvases_ins AFTER INSERT ON canvases BEGIN INSERT INTO entity_changes(entity_type,entity_id,op,change_seq) VALUES ('canvases',NEW.id,'upsert',0); END;
CREATE TRIGGER IF NOT EXISTS trg_ec_canvases_upd AFTER UPDATE ON canvases BEGIN INSERT INTO entity_changes(entity_type,entity_id,op,change_seq) VALUES ('canvases',NEW.id,'upsert',0); END;
CREATE TRIGGER IF NOT EXISTS trg_ec_canvases_del AFTER DELETE ON canvases BEGIN INSERT INTO entity_changes(entity_type,entity_id,op,change_seq) VALUES ('canvases',OLD.id,'delete',0); END;
CREATE TRIGGER IF NOT EXISTS trg_ec_tasks_ins AFTER INSERT ON tasks BEGIN INSERT INTO entity_changes(entity_type,entity_id,op,change_seq) VALUES ('tasks',NEW.id,'upsert',0); END;
CREATE TRIGGER IF NOT EXISTS trg_ec_tasks_upd AFTER UPDATE ON tasks BEGIN INSERT INTO entity_changes(entity_type,entity_id,op,change_seq) VALUES ('tasks',NEW.id,'upsert',0); END;
CREATE TRIGGER IF NOT EXISTS trg_ec_tasks_del AFTER DELETE ON tasks BEGIN INSERT INTO entity_changes(entity_type,entity_id,op,change_seq) VALUES ('tasks',OLD.id,'delete',0); END;
CREATE TRIGGER IF NOT EXISTS trg_ec_runs_ins AFTER INSERT ON runs BEGIN INSERT INTO entity_changes(entity_type,entity_id,op,change_seq) VALUES ('runs',NEW.id,'upsert',0); END;
CREATE TRIGGER IF NOT EXISTS trg_ec_runs_upd AFTER UPDATE ON runs BEGIN INSERT INTO entity_changes(entity_type,entity_id,op,change_seq) VALUES ('runs',NEW.id,'upsert',0); END;
CREATE TRIGGER IF NOT EXISTS trg_ec_runs_del AFTER DELETE ON runs BEGIN INSERT INTO entity_changes(entity_type,entity_id,op,change_seq) VALUES ('runs',OLD.id,'delete',0); END;
CREATE TRIGGER IF NOT EXISTS trg_ec_reviews_ins AFTER INSERT ON reviews BEGIN INSERT INTO entity_changes(entity_type,entity_id,op,change_seq) VALUES ('reviews',NEW.id,'upsert',0); END;
CREATE TRIGGER IF NOT EXISTS trg_ec_reviews_upd AFTER UPDATE ON reviews BEGIN INSERT INTO entity_changes(entity_type,entity_id,op,change_seq) VALUES ('reviews',NEW.id,'upsert',0); END;
CREATE TRIGGER IF NOT EXISTS trg_ec_reviews_del AFTER DELETE ON reviews BEGIN INSERT INTO entity_changes(entity_type,entity_id,op,change_seq) VALUES ('reviews',OLD.id,'delete',0); END;
CREATE TRIGGER IF NOT EXISTS trg_ec_exports_ins AFTER INSERT ON exports BEGIN INSERT INTO entity_changes(entity_type,entity_id,op,change_seq) VALUES ('exports',NEW.id,'upsert',0); END;
CREATE TRIGGER IF NOT EXISTS trg_ec_exports_upd AFTER UPDATE ON exports BEGIN INSERT INTO entity_changes(entity_type,entity_id,op,change_seq) VALUES ('exports',NEW.id,'upsert',0); END;
CREATE TRIGGER IF NOT EXISTS trg_ec_exports_del AFTER DELETE ON exports BEGIN INSERT INTO entity_changes(entity_type,entity_id,op,change_seq) VALUES ('exports',OLD.id,'delete',0); END;
CREATE TRIGGER IF NOT EXISTS trg_ec_hb_ins AFTER INSERT ON dag_node_heartbeats BEGIN INSERT INTO entity_changes(entity_type,entity_id,op,change_seq) VALUES ('heartbeat',NEW.run_id,'upsert',0); END;
CREATE TRIGGER IF NOT EXISTS trg_ec_hb_upd AFTER UPDATE ON dag_node_heartbeats BEGIN INSERT INTO entity_changes(entity_type,entity_id,op,change_seq) VALUES ('heartbeat',NEW.run_id,'upsert',0); END;
CREATE TRIGGER IF NOT EXISTS trg_ec_hb_del AFTER DELETE ON dag_node_heartbeats BEGIN INSERT INTO entity_changes(entity_type,entity_id,op,change_seq) VALUES ('heartbeat',OLD.run_id,'delete',0); END;
`;

const DELTA_HISTORY_WINDOW = 500;

function createProjectTables(db: DatabaseSync) {
  db.exec(
    `CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY,value TEXT NOT NULL); ${["assets", "revisions", "canvases", "runs", "reviews", "exports", "plans", "operations", "tasks"].map((t) => `CREATE TABLE IF NOT EXISTS ${t}(id TEXT PRIMARY KEY,data TEXT NOT NULL);`).join(" ")} CREATE TABLE IF NOT EXISTS dag_node_heartbeats(id TEXT PRIMARY KEY,run_id TEXT NOT NULL,node_key TEXT NOT NULL,data TEXT NOT NULL); CREATE TABLE IF NOT EXISTS events(seq INTEGER PRIMARY KEY AUTOINCREMENT,kind TEXT NOT NULL,data TEXT NOT NULL,created_at TEXT NOT NULL); CREATE INDEX IF NOT EXISTS idx_tasks_status ON tasks(json_extract(data, '$.status')); ${ENTITY_CHANGE_TRIGGERS_SQL}`,
  );
}
function ensureProjectSchema(
  db: DatabaseSync,
  options: { allowWrite?: boolean } = { allowWrite: true },
) {
  // P1 #3: Pure read entries MUST NOT execute DDL (CREATE TABLE/INDEX/TRIGGER) on legacy DBs.
  if (!options.allowWrite) {
    return;
  }
  const existing = new Set(
    (
      db
        .prepare(
          "SELECT name FROM sqlite_master WHERE name IN ('tasks', 'dag_node_heartbeats', 'idx_tasks_status', 'entity_changes', 'change_commits', 'live_change_runs', 'live_commits', 'idx_revisions_asset_id', 'trg_ec_assets_ins', 'trg_ec_hb_ins')",
        )
        .all() as { name: string }[]
    ).map((r) => r.name),
  );
  if (!existing.has("tasks")) {
    db.exec(
      "CREATE TABLE IF NOT EXISTS tasks(id TEXT PRIMARY KEY,data TEXT NOT NULL)",
    );
  }
  if (!existing.has("dag_node_heartbeats")) {
    db.exec(
      "CREATE TABLE IF NOT EXISTS dag_node_heartbeats(id TEXT PRIMARY KEY,run_id TEXT NOT NULL,node_key TEXT NOT NULL,data TEXT NOT NULL)",
    );
  }
  if (!existing.has("idx_tasks_status")) {
    db.exec(
      "CREATE INDEX IF NOT EXISTS idx_tasks_status ON tasks(json_extract(data, '$.status'))",
    );
  }
  const needsSyncMigration =
    !existing.has("entity_changes") ||
    !existing.has("change_commits") ||
    !existing.has("live_change_runs") ||
    !existing.has("live_commits") ||
    !existing.has("idx_revisions_asset_id") ||
    !existing.has("trg_ec_assets_ins") ||
    !existing.has("trg_ec_hb_ins");
  if (needsSyncMigration) {
    db.exec(ENTITY_CHANGE_TRIGGERS_SQL);
    // Rotate syncEpoch on schema migration so any client with pre-migration cursor cleanly resyncs full snapshot.
    setMeta(db, "syncEpoch", uid("ep"));
    const curSeq = getMetaInt(db, "changeSeq");
    const curLive = getMetaInt(db, "liveSeq");
    setMeta(db, "minDeltaSeq", String(curSeq));
    setMeta(db, "minLiveSeq", String(curLive));
  }
}
export interface DagNodeHeartbeatRecord {
  agentId: string;
  agentName: string;
  attemptId?: string;
  leaseGeneration?: number;
  claimedAt: string;
  expiresAt: string;
  progress: number;
  message: string;
  updatedAt: string;
}
export function overlayRunHeartbeats(
  db: DatabaseSync,
  runs: WorkflowRun[],
): WorkflowRun[] {
  if (!runs.length) return runs;
  const hasTable = db
    .prepare(
      "SELECT 1 FROM sqlite_master WHERE type='table' AND name='dag_node_heartbeats'",
    )
    .get();
  if (!hasTable) return runs;
  const rowsList = db
    .prepare("SELECT run_id, node_key, data FROM dag_node_heartbeats")
    .all() as Array<{ run_id: string; node_key: string; data: string }>;
  if (!rowsList.length) return runs;
  const byRunNode = new Map<string, DagNodeHeartbeatRecord>();
  for (const row of rowsList) {
    try {
      byRunNode.set(
        `${row.run_id}:${row.node_key}`,
        JSON.parse(row.data) as DagNodeHeartbeatRecord,
      );
    } catch {}
  }
  for (const run of runs) {
    if (!run.dag?.length) continue;
    for (const node of run.dag) {
      if (node.status !== "running" || !node.lease) continue;
      const hb = byRunNode.get(`${run.id}:${node.key}`);
      if (!hb) continue;
      if (
        node.lease.attemptId &&
        hb.attemptId &&
        hb.attemptId !== node.lease.attemptId
      ) {
        continue;
      }
      if (
        node.lease.leaseGeneration !== undefined &&
        hb.leaseGeneration !== undefined &&
        hb.leaseGeneration !== node.lease.leaseGeneration
      ) {
        continue;
      }
      node.lease = {
        ...node.lease,
        agentId: hb.agentId || node.lease.agentId,
        agentName: hb.agentName || node.lease.agentName,
        expiresAt: hb.expiresAt || node.lease.expiresAt,
        progress: hb.progress,
        message: hb.message || node.lease.message,
      };
      if (hb.updatedAt) node.updatedAt = hb.updatedAt;
    }
  }
  return runs;
}
function event(db: DatabaseSync, kind: string, data: unknown) {
  db.prepare("INSERT INTO events(kind,data,created_at) VALUES (?,?,?)").run(
    kind,
    json(data),
    now(),
  );
}
function cas(actual: number, expected: number) {
  if (actual !== expected)
    fail(
      `版本冲突：当前版本 ${actual}，请求版本 ${expected}。请刷新后重试。`,
      409,
    );
}
function within(root: string, file: string) {
  const resolved = realpathSync(file);
  const rel = path.relative(realpathSync(root), resolved);
  if (rel === ".." || rel.startsWith(`..${path.sep}`) || path.isAbsolute(rel))
    fail("文件位于登记的项目目录之外", 403);
  return resolved;
}
function toRelativePath(root: string, file: string) {
  return path
    .relative(realpathSync(root), realpathSync(file))
    .replaceAll("\\", "/");
}
function isWithinRoot(root: string, file: string): string | undefined {
  try {
    const resolved = realpathSync(file);
    const rel = path.relative(realpathSync(root), resolved);
    if (rel === ".." || rel.startsWith(`..${path.sep}`) || path.isAbsolute(rel))
      return undefined;
    return resolved;
  } catch {
    return undefined;
  }
}
function safeDir(root: string, dir: string) {
  mkdirSync(dir, { recursive: true });
  return within(root, dir);
}
const supportedExtensions = new Set([
  ".glb",
  ".vrm",
  ".vrma",
  ".fbx",
  ".blend",
  ".npz",
  ".charakit",
  ".png",
  ".jpg",
  ".jpeg",
  ".webp",
  ".gif",
  ".md",
  ".txt",
  ".json",
  ".mp4",
  ".wav",
  ".mp3",
  ".webm",
  ".ogg",
  ".m4a",
  ".ts",
  ".tsx",
  ".js",
  ".jsx",
  ".css",
  ".html",
  ".gd",
  ".py",
  ".shader",
  ".glsl",
  ".cs",
  ".toml",
  ".yaml",
  ".yml",
]);
function extKind(ext: string): AssetKind {
  if ([".glb", ".vrm", ".vrma", ".fbx"].includes(ext)) return "model";
  if ([".png", ".jpg", ".jpeg", ".webp", ".gif"].includes(ext)) return "image";
  if ([".md", ".txt", ".json"].includes(ext)) return "document";
  if ([".mp4", ".webm"].includes(ext)) return "video";
  if ([".wav", ".mp3", ".ogg", ".m4a"].includes(ext)) return "audio";
  return "source";
}
function findExistingProjectFile(
  root: string,
  name: string,
  sizeBytes: number,
  sha256: string,
): string | undefined {
  let projectMatch: string | undefined;
  let studioMatch: string | undefined;
  let scanned = 0;
  const targetName = name.toLowerCase();
  const targetExt = path.extname(name).toLowerCase();
  const walk = (dir: string, insideStudio: boolean): string | undefined => {
    if (scanned >= 2000) return undefined;
    let entries;
    try {
      entries = readdirSync(dir, { withFileTypes: true });
    } catch {
      return undefined;
    }
    for (const entry of entries) {
      if (scanned >= 2000) break;
      if (entry.name === ".git" || entry.name === "node_modules") continue;
      if (
        !insideStudio &&
        entry.name.startsWith(".") &&
        entry.name !== ".game-studio"
      )
        continue;
      if (insideStudio && (entry.name === "work" || entry.name === "exports"))
        continue;
      const full = path.join(dir, entry.name);
      const resolved = isWithinRoot(root, full);
      if (!resolved) continue;
      let st;
      try {
        st = statSync(resolved);
      } catch {
        continue;
      }
      if (st.isDirectory()) {
        const exact = walk(
          resolved,
          insideStudio || entry.name === ".game-studio",
        );
        if (exact) return exact;
      } else if (st.isFile() && st.size === sizeBytes) {
        scanned++;
        try {
          const hash = createHash("sha256")
            .update(readFileSync(resolved))
            .digest("hex");
          if (hash !== sha256) continue;
          const rel = toRelativePath(root, resolved);
          const sameName = entry.name.toLowerCase() === targetName;
          if (!insideStudio) {
            if (sameName) return rel;
            if (
              !projectMatch &&
              path.extname(entry.name).toLowerCase() === targetExt
            )
              projectMatch = rel;
          } else if (sameName && !studioMatch) {
            studioMatch = rel;
          }
        } catch {
          continue;
        }
      }
    }
    return undefined;
  };
  const exact = walk(root, false);
  return exact || projectMatch || studioMatch;
}
function hasProjectStore(root: string) {
  return (
    existsSync(path.join(root, ".game-studio", "studio.db")) ||
    existsSync(path.join(root, ".game-studio", "state.json"))
  );
}
function ensureStudioGitignore(dir: string) {
  const ignoreFile = path.join(dir, ".gitignore");
  if (!existsSync(ignoreFile)) {
    writeFileSync(ignoreFile, "studio.db-wal\nstudio.db-shm\nwork/\n");
  }
}
function identify(
  name: string,
  bytes: Buffer,
): { kind: AssetKind; mime: string; role: AssetFile["role"] } {
  const ext = path.extname(name).toLowerCase();
  if (ext === ".glb") {
    if (
      bytes.length < 20 ||
      bytes.toString("ascii", 0, 4) !== "glTF" ||
      bytes.readUInt32LE(4) !== 2 ||
      bytes.readUInt32LE(8) !== bytes.length
    )
      fail("GLB 文件头、版本或长度无效");
    let offset = 12;
    let first = true;
    while (offset < bytes.length) {
      if (offset + 8 > bytes.length) fail("GLB 数据块不完整");
      const len = bytes.readUInt32LE(offset);
      const type = bytes.readUInt32LE(offset + 4);
      if (len % 4 !== 0 || offset + 8 + len > bytes.length)
        fail("GLB 数据块长度无效");
      if (first) {
        if (type !== 0x4e4f534a) fail("GLB 缺少 JSON 数据块");
        if (len > 32 * 1024 * 1024) fail("GLB JSON 数据块超过 32 MB 解析上限");
        try {
          const doc = JSON.parse(
            bytes
              .toString("utf8", offset + 8, offset + 8 + len)
              .replace(/\0+$/, ""),
          );
          if (doc.asset?.version !== "2.0") fail("GLB 资产版本无效");
          for (const item of [...(doc.buffers ?? []), ...(doc.images ?? [])])
            if (item.uri && !item.uri.startsWith("data:"))
              fail("首版仅支持自包含 GLB，不接受外部文件引用");
        } catch (e) {
          if (e instanceof StudioError) throw e;
          fail("GLB JSON 无效");
        }
        first = false;
      }
      offset += 8 + len;
    }
    return { kind: "model", mime: "model/gltf-binary", role: "runtime" };
  }
  if (ext === ".vrm" || ext === ".vrma") {
    if (bytes.length < 20 || bytes.toString("ascii", 0, 4) !== "glTF")
      fail("VRM/VRMA 文件头无效");
    return { kind: "model", mime: "model/gltf-binary", role: "runtime" };
  }
  if (ext === ".fbx") {
    if (bytes.length < 16) fail("FBX 文件长度无效");
    return { kind: "model", mime: "application/octet-stream", role: "runtime" };
  }
  if (ext === ".charakit") {
    if (
      bytes.length < 4 ||
      !bytes.subarray(0, 4).equals(Buffer.from([0x50, 0x4b, 0x03, 0x04]))
    )
      fail("Charakit 归档文件头无效");
    return { kind: "source", mime: "application/zip", role: "source" };
  }
  if (ext === ".blend") {
    if (bytes.length < 12 || bytes.toString("ascii", 0, 7) !== "BLENDER")
      fail("Blend 文件头无效；压缩 Blend 暂不支持");
    return { kind: "source", mime: "application/octet-stream", role: "source" };
  }
  if (ext === ".npz") {
    if (
      bytes.length < 22 ||
      !bytes.subarray(0, 4).equals(Buffer.from([0x50, 0x4b, 0x03, 0x04]))
    )
      fail("NPZ 归档文件头无效（需为标准 ZIP/NumPy 归档）");
    return { kind: "source", mime: "application/x-npz", role: "source" };
  }
  const imageMatch =
    (ext === ".png" &&
      bytes
        .subarray(0, 8)
        .equals(Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]))) ||
    ([".jpg", ".jpeg"].includes(ext) &&
      bytes[0] === 255 &&
      bytes[1] === 216 &&
      bytes[2] === 255) ||
    (ext === ".webp" &&
      bytes.toString("ascii", 0, 4) === "RIFF" &&
      bytes.toString("ascii", 8, 12) === "WEBP") ||
    (ext === ".gif" &&
      ["GIF87a", "GIF89a"].includes(bytes.toString("ascii", 0, 6)));
  if (imageMatch)
    return {
      kind: "image",
      mime:
        ext === ".jpg" || ext === ".jpeg"
          ? "image/jpeg"
          : `image/${ext.slice(1)}`,
      role: "preview",
    };
  if ([".md", ".txt", ".json"].includes(ext)) {
    if (bytes.includes(0)) fail("文档包含二进制内容");
    new TextDecoder("utf-8", { fatal: true }).decode(bytes);
    if (ext === ".json") {
      if (bytes.length > 32 * 1024 * 1024) fail("JSON 文档超过 32 MB 解析上限");
      try {
        JSON.parse(bytes.toString());
      } catch {
        fail("JSON 文档无法解析");
      }
    }
    return { kind: "document", mime: "text/plain", role: "source" };
  }
  if (ext === ".mp4" && bytes.toString("ascii", 4, 8) === "ftyp")
    return { kind: "video", mime: "video/mp4", role: "source" };
  if (
    ext === ".wav" &&
    bytes.toString("ascii", 0, 4) === "RIFF" &&
    bytes.toString("ascii", 8, 12) === "WAVE"
  )
    return { kind: "audio", mime: "audio/wav", role: "source" };
  if (
    ext === ".mp3" &&
    (bytes.toString("ascii", 0, 3) === "ID3" ||
      (bytes[0] === 255 && (bytes[1] & 224) === 224))
  )
    return { kind: "audio", mime: "audio/mpeg", role: "source" };
  if (
    ext === ".webm" &&
    bytes.subarray(0, 4).equals(Buffer.from([0x1a, 0x45, 0xdf, 0xa3]))
  )
    return { kind: "video", mime: "video/webm", role: "source" };
  if (ext === ".ogg" && bytes.toString("ascii", 0, 4) === "OggS")
    return { kind: "audio", mime: "audio/ogg", role: "source" };
  if (ext === ".m4a" && bytes.toString("ascii", 4, 8) === "ftyp")
    return { kind: "audio", mime: "audio/mp4", role: "source" };
  if (
    [
      ".ts",
      ".tsx",
      ".js",
      ".jsx",
      ".css",
      ".html",
      ".gd",
      ".py",
      ".shader",
      ".glsl",
      ".cs",
      ".toml",
      ".yaml",
      ".yml",
    ].includes(ext)
  ) {
    if (bytes.includes(0)) fail("源文件包含二进制内容");
    new TextDecoder("utf-8", { fatal: true }).decode(bytes);
    return { kind: "source", mime: "text/plain", role: "source" };
  }
  fail(
    "文件格式无效或尚未支持。可导入 PNG、JPG、WebP、GIF、GLB、未压缩 Blend、MD、TXT、JSON、MP4、WebM、WAV、MP3、OGG、M4A 和常见代码源文件。",
  );
}
export interface ImportFile {
  name: string;
  bytes: Buffer;
}
export interface BatchImportEntry {
  files?: ImportFile[];
  filePaths?: string[];
  fileNames?: string[];
  allowExternalCopy?: boolean;
  name?: string;
  assetId?: string;
  parentRevisionIds?: string[];
  runId?: string;
  sourceRef?: string;
}
export interface PreparedBatchImportItem {
  assetId: string;
  revId: string;
  oldAsset?: Asset;
  classified: Array<{
    name: string;
    kind: AssetKind;
    mime: string;
    role: AssetFile["role"];
    sizeBytes: number;
    sha256: string;
  }>;
  recordFiles: AssetFile[];
  fileCommitSpecs: Array<{
    name: string;
    sizeBytes: number;
    sha256: string;
    mime: string;
    role: AssetFile["role"];
    dedupMatch?: DedupMatch;
    insideRel?: string;
    sourcePath?: string;
    bytes?: Buffer;
    stagedInBatch: boolean;
  }>;
  needsWrite: boolean;
  stagedDir: string;
  targetDir: string;
  options: {
    name?: string;
    assetId?: string;
    parentRevisionIds?: string[];
    runId?: string;
    sourceRef?: string;
  };
}
export interface PreparedBatchImport {
  batchId: string;
  projectId: string;
  projectRoot: string;
  ownerToken: string;
  batchDir: string;
  manifestPath: string;
  items: PreparedBatchImportItem[];
  movedTargets: string[];
  cleanup: () => void;
}
export interface ProjectProjectionOptions {
  sections?: Array<
    | "header"
    | "canvas"
    | "assets"
    | "tasks"
    | "runs"
    | "reviews"
    | "exports"
    | "history"
  >;
  canvasId?: string;
  includeRevisions?: boolean;
  taskSummaryOnly?: boolean;
}
const MAX_EXTERNAL_STATE_IDENTITY_CACHE = 512;
const COARSE_MTIME_SAFETY_WINDOW_MS = 1500;

interface ExternalStateCacheEntry {
  root: string;
  identityKey: string;
  sha256: string;
  verifiedAt: number;
}

function statRegularStateIdentity(filePath: string):
  | {
      identity: FileIdentity;
      key: string;
      coarseSecondFs: boolean;
      mtimeMs: number;
    }
  | undefined {
  try {
    const st = lstatSync(filePath, { bigint: true });
    // Never trust symlinks, non-regular files, or filesystems with zero/unreliable inodes on the cache fast path.
    if (!st.isFile() || st.ino === 0n) return undefined;
    const identity = captureFileIdentityFromStat(st);
    const coarseSecondFs =
      st.mtimeNs % 1_000_000_000n === 0n && st.ctimeNs % 1_000_000_000n === 0n;
    const latestNs = st.mtimeNs > st.ctimeNs ? st.mtimeNs : st.ctimeNs;
    return {
      identity,
      key: serializeFileIdentity(identity),
      coarseSecondFs,
      mtimeMs: Number(latestNs / 1_000_000n),
    };
  } catch {
    return undefined;
  }
}

export class StudioCore {
  registry: DatabaseSync;
  readonly transfers = new AssetTransferManager();
  readonly uploadSessions = new BoundedUploadSessionManager();
  readonly dedupIndex = new ProjectFileDedupIndex();
  private externalStateIdentityCache = new Map<string, ExternalStateCacheEntry>();
  private projectExporters = new Map<string, ProjectExportSchedulerState>();
  private closing = false;
  private closePromise: Promise<void> | null = null;
  constructor(
    public configDir = process.env.STUDIO_HOME ||
      path.join(os.homedir(), ".game-studio"),
    public stateHooks?: StudioStateHooks,
  ) {
    mkdirSync(configDir, { recursive: true });
    this.registry = openDb(path.join(configDir, "registry.db"));
    this.registry.exec(
      "CREATE TABLE IF NOT EXISTS projects(id TEXT PRIMARY KEY,data TEXT NOT NULL);",
    );
  }
  private ioTelemetry(): StreamingIoTelemetry | undefined {
    if (
      !this.stateHooks?.onVerifyBytesRead &&
      !this.stateHooks?.onChunkBytesRead &&
      !this.stateHooks?.onDedupDirWalk &&
      !this.stateHooks?.onDedupHashRead
    ) {
      return undefined;
    }
    return {
      onVerifyBytesRead: this.stateHooks.onVerifyBytesRead,
      onChunkBytesRead: this.stateHooks.onChunkBytesRead,
      onDedupDirWalk: this.stateHooks.onDedupDirWalk,
      onDedupHashRead: this.stateHooks.onDedupHashRead,
    };
  }
  close(): Promise<void> {
    if (this.closePromise) return this.closePromise;
    this.closing = true;
    this.closePromise = (async () => {
      try {
        await this.flushProjectExports(undefined, { bestEffort: true });
      } finally {
        for (const state of this.projectExporters.values()) {
          if (state.timer) {
            clearTimeout(state.timer);
            state.timer = null;
          }
        }
        this.projectExporters.clear();
        this.transfers.clear();
        this.uploadSessions.clear();
        this.dedupIndex.clear();
        this.externalStateIdentityCache.clear();
        try {
          this.registry.close();
        } catch {}
      }
    })();
    return this.closePromise;
  }
  listProjects(): Project[] {
    return rows<Project>(this.registry, "projects")
      .map((p) => ({
        ...p,
        available: hasProjectStore(p.root),
      }))
      .sort((a, b) => b.updatedAt.localeCompare(a.updatedAt));
  }
  private buildPortableState(
    db: DatabaseSync,
    root: string,
    project: Project | undefined,
    changeSeq: number,
  ): { serialized: string; sha256: string } {
    let projectMeta: Record<string, unknown> | undefined;
    const rawStoredMeta = getMeta(db, "projectMeta");
    if (rawStoredMeta) {
      try {
        projectMeta = JSON.parse(rawStoredMeta);
      } catch {}
    }
    if (!projectMeta && project) {
      projectMeta = buildProjectMeta(project);
    }
    const state = {
      schemaVersion: 1,
      changeSeq,
      project: projectMeta,
      assets: rows<Asset>(db, "assets"),
      revisions: rows<AssetRevision>(db, "revisions"),
      canvases: rows<Canvas>(db, "canvases"),
      tasks: rows<GenerationTask>(db, "tasks"),
      runs: rows<WorkflowRun>(db, "runs"),
      reviews: rows<ReviewDecision>(db, "reviews"),
      exports: rows<ExportBundle>(db, "exports").map((b) => ({
        ...b,
        path: path.isAbsolute(b.path)
          ? path.relative(root, b.path).replaceAll("\\", "/")
          : b.path,
      })),
    };
    const serialized = `${JSON.stringify(state, null, 2)}\n`;
    const sha256 = createHash("sha256").update(serialized).digest("hex");
    return { serialized, sha256 };
  }
  private ensureSyncEpoch(db: DatabaseSync): string {
    let epoch = getMeta(db, "syncEpoch");
    if (!epoch) {
      epoch = uid("ep");
      setMeta(db, "syncEpoch", epoch);
    }
    return epoch;
  }
  private tableExists(db: DatabaseSync, name: string): boolean {
    return Boolean(
      db
        .prepare("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?")
        .get(name),
    );
  }
  private recordProjectCommit(
    db: DatabaseSync,
    p: Project,
    prevProjectMeta?: string,
  ): number {
    this.ensureSyncEpoch(db);
    const nextSeq =
      Math.max(
        getMetaInt(db, "changeSeq"),
        getMetaInt(db, "pendingExportSeq"),
        getMetaInt(db, "exportedSeq"),
      ) + 1;
    const prevMeta =
      prevProjectMeta !== undefined ? prevProjectMeta : getMeta(db, "projectMeta");
    const nextMeta = json(buildProjectMeta(p));
    setMeta(db, "projectId", p.id);
    setMeta(db, "projectMeta", nextMeta);
    if (prevMeta !== nextMeta || !getMeta(db, "projectMetaSeq")) {
      setMeta(db, "projectMetaSeq", String(nextSeq));
    }
    setMeta(db, "changeSeq", String(nextSeq));
    setMeta(db, "pendingExportSeq", String(nextSeq));
    if (this.tableExists(db, "entity_changes")) {
      // P1 #2: Never drop unarchived heartbeat rows left by rolling-upgrade / legacy writers.
      // Promote them to 'runs' so incremental delta includes those runs cleanly!
      db.prepare(
        "UPDATE entity_changes SET entity_type='runs', change_seq=? WHERE entity_type='heartbeat' AND change_seq=0",
      ).run(nextSeq);
      db.prepare(
        "UPDATE entity_changes SET change_seq=? WHERE change_seq=0",
      ).run(nextSeq);
      if (this.tableExists(db, "change_commits")) {
        const expectedRows = Number(
          (
            db
              .prepare(
                "SELECT COUNT(*) AS n FROM entity_changes WHERE change_seq=?",
              )
              .get(nextSeq) as { n: number }
          ).n,
        );
        db.prepare(
          "INSERT OR REPLACE INTO change_commits(change_seq, expected_rows) VALUES (?, ?)",
        ).run(nextSeq, expectedRows);
      }
      const minKept = Math.max(0, nextSeq - DELTA_HISTORY_WINDOW);
      if (minKept > getMetaInt(db, "minDeltaSeq")) {
        db.prepare(
          "DELETE FROM entity_changes WHERE change_seq > 0 AND change_seq < ?",
        ).run(minKept);
        if (this.tableExists(db, "change_commits")) {
          db.prepare("DELETE FROM change_commits WHERE change_seq < ?").run(
            minKept,
          );
        }
        setMeta(db, "minDeltaSeq", String(minKept));
      }
    }
    return nextSeq;
  }
  private syncRegistryFromPortableMeta(
    project: Project,
    portable: Record<string, any>,
  ): Project {
    const next: Project = {
      ...project,
      name:
        typeof portable.name === "string" && portable.name.trim()
          ? portable.name
          : project.name,
      engine:
        portable.engine === "godot" ||
        portable.engine === "unity" ||
        portable.engine === "unreal" ||
        portable.engine === "other"
          ? portable.engine
          : project.engine,
      collection:
        typeof portable.collection === "string"
          ? portable.collection
          : project.collection,
      archived:
        typeof portable.archived === "boolean"
          ? portable.archived
          : project.archived,
      createdAt:
        typeof portable.createdAt === "string" && portable.createdAt
          ? portable.createdAt
          : project.createdAt,
      updatedAt:
        typeof portable.updatedAt === "string" && portable.updatedAt
          ? portable.updatedAt
          : project.updatedAt,
      // Always preserve local identity and local root path.
      id: project.id,
      root: project.root,
    };
    if (portable.cover === null || portable.cover === undefined) {
      delete next.cover;
    } else if (
      typeof portable.cover === "object" &&
      typeof portable.cover.revisionId === "string" &&
      typeof portable.cover.fileIndex === "number"
    ) {
      next.cover = {
        revisionId: portable.cover.revisionId,
        fileIndex: portable.cover.fileIndex,
      };
    }
    if (json(next) !== json(project)) {
      put(this.registry, "projects", next);
    }
    return next;
  }
  private getSupersededShas(db: DatabaseSync): string[] {
    const raw = getMeta(db, "supersededStateShas");
    if (!raw) return [];
    try {
      const parsed = JSON.parse(raw);
      return Array.isArray(parsed)
        ? parsed.filter((x): x is string => typeof x === "string")
        : [];
    } catch {
      return [];
    }
  }
  private recordSupersededSha(db: DatabaseSync, sha: string | undefined) {
    if (!sha) return;
    const list = this.getSupersededShas(db).filter((x) => x !== sha);
    list.push(sha);
    const bounded = list.length > 64 ? list.slice(list.length - 64) : list;
    setMeta(db, "supersededStateShas", JSON.stringify(bounded));
  }
  private findOrphanedStateBackups(root: string): string[] {
    const dir = path.join(root, ".game-studio");
    if (!existsSync(dir)) return [];
    try {
      return readdirSync(dir)
        .filter((name) => name.startsWith(".state.json.prev."))
        .map((name) => path.join(dir, name));
    } catch {
      return [];
    }
  }
  private hydrateFromExternalState(
    db: DatabaseSync,
    root: string,
    project: Project | undefined,
    parsed: ParsedPortableState,
    sha256: string,
    expectedBaseline?: {
      storedId?: string;
      recordedSha?: string;
      changeSeq: number;
      exportedSeq: number;
    },
  ): Project | undefined {
    this.stateHooks?.onBeforeHydrateTransaction?.({
      projectId: project?.id ?? expectedBaseline?.storedId,
      fileSha: sha256,
    });
    const stateFile = path.join(root, ".game-studio", "state.json");
    createProjectTables(db);
    transaction(db, () => {
      // Re-verify disk state.json inside the SQLite write lock to close TOCTOU window.
      if (!existsSync(stateFile)) {
        fail(
          "项目状态冲突：外部导入期间 .game-studio/state.json 已消失，请重试。",
          409,
          "STATE_SYNC_CONFLICT",
        );
      }
      const liveDiskRaw = readFileSync(within(root, stateFile), "utf8");
      const liveDiskSha = createHash("sha256").update(liveDiskRaw).digest("hex");
      if (liveDiskSha !== sha256) {
        fail(
          "项目状态冲突：外部导入期间 .game-studio/state.json 内容已变更，请重试。",
          409,
          "STATE_SYNC_CONFLICT",
        );
      }

      const currentStoredId = getMeta(db, "projectId");
      const currentRecordedSha = getMeta(db, "stateSha256");
      const currentChangeSeq = getMetaInt(db, "changeSeq");
      const currentPendingSeq = getMetaInt(db, "pendingExportSeq");
      const currentExportedSeq = getMetaInt(db, "exportedSeq");

      if (!currentStoredId) {
        // Fresh DB / cloned repository bootstrap
        setMeta(db, "projectId", parsed.project.id);
        setMeta(db, "projectMeta", json(parsed.project));
        for (const table of PORTABLE_TABLES) {
          const items = parsed[table];
          if (Array.isArray(items)) {
            db.exec(`DELETE FROM ${table}`);
            for (const item of items) {
              put(db, table, item);
            }
          }
        }
        const initSeq = parsed.changeSeq ?? 1;
        setMeta(db, "syncEpoch", uid("ep"));
        setMeta(db, "changeSeq", String(initSeq));
        setMeta(db, "projectMetaSeq", String(initSeq));
        setMeta(db, "pendingExportSeq", String(initSeq));
        setMeta(db, "exportedSeq", String(initSeq));
        setMeta(db, "minDeltaSeq", String(initSeq));
        setMeta(db, "minLiveSeq", String(getMetaInt(db, "liveSeq")));
        setMeta(db, "stateSha256", sha256);
        if (this.tableExists(db, "entity_changes")) {
          db.exec("DELETE FROM entity_changes");
        }
        if (this.tableExists(db, "change_commits")) {
          db.exec("DELETE FROM change_commits");
        }
        if (this.tableExists(db, "live_change_runs")) {
          db.exec("DELETE FROM live_change_runs");
        }
        if (this.tableExists(db, "live_commits")) {
          db.exec("DELETE FROM live_commits");
        }
        return;
      }

      // Already-initialized DB: re-check inside write lock!
      const hasPendingNow =
        currentPendingSeq > currentExportedSeq ||
        (currentChangeSeq > 0 && currentChangeSeq > currentExportedSeq);
      if (hasPendingNow) {
        fail(
          "项目状态冲突：本地数据库存在并发待发布提交，拒绝用外部 state.json 覆盖。",
          409,
          "STATE_SYNC_CONFLICT",
        );
      }
      if (
        expectedBaseline &&
        (currentStoredId !== expectedBaseline.storedId ||
          currentRecordedSha !== expectedBaseline.recordedSha ||
          currentChangeSeq !== expectedBaseline.changeSeq ||
          currentExportedSeq !== expectedBaseline.exportedSeq)
      ) {
        fail(
          "项目状态冲突：外部导入期间本地数据库基线已变更，请重试。",
          409,
          "STATE_SYNC_CONFLICT",
        );
      }
      if (parsed.project.id !== currentStoredId) {
        fail(
          `项目状态冲突：外部 state.json 项目身份 (${parsed.project.id}) 与本地库 (${currentStoredId}) 不一致，拒绝覆盖。`,
          409,
          "STATE_SYNC_CONFLICT",
        );
      }

      const publishedHighWater = Math.max(currentExportedSeq, currentChangeSeq);
      if (publishedHighWater > 0) {
        if (parsed.changeSeq === undefined) {
          fail(
            "项目状态冲突：已初始化项目拒绝来源不明的无序号历史 state.json 覆盖。",
            409,
            "STATE_SYNC_CONFLICT",
          );
        }
        if (parsed.changeSeq < publishedHighWater) {
          fail(
            `项目状态冲突：外部 state.json 序号 (${parsed.changeSeq}) 低于本地已发布序号 (${publishedHighWater})，拒绝版本回退。`,
            409,
            "STATE_SYNC_CONFLICT",
          );
        }
      }
      if (this.getSupersededShas(db).includes(sha256)) {
        fail(
          "项目状态冲突：外部 state.json 命中历史已淘汰快照摘要，拒绝版本回退。",
          409,
          "STATE_SYNC_CONFLICT",
        );
      }

      setMeta(db, "projectId", currentStoredId);
      setMeta(db, "projectMeta", json(parsed.project));
      for (const table of PORTABLE_TABLES) {
        const items = parsed[table];
        if (Array.isArray(items)) {
          db.exec(`DELETE FROM ${table}`);
          for (const item of items) {
            put(db, table, item);
          }
        }
      }
      // Keep exportedSeq equal to the ACTUAL confirmed disk sequence (never fabricate a higher
      // unwritten exportedSeq), while recording the superseded hash so rollback to prior digests is rejected.
      const acceptedSeq = Math.max(
        currentExportedSeq,
        currentChangeSeq,
        parsed.changeSeq ?? 1,
      );
      if (currentRecordedSha && currentRecordedSha !== sha256) {
        this.recordSupersededSha(db, currentRecordedSha);
      }
      // Rotate syncEpoch on external hydration so incremental clients cleanly resync full snapshot.
      setMeta(db, "syncEpoch", uid("ep"));
      setMeta(db, "changeSeq", String(acceptedSeq));
      setMeta(db, "projectMetaSeq", String(acceptedSeq));
      setMeta(db, "pendingExportSeq", String(acceptedSeq));
      setMeta(db, "exportedSeq", String(acceptedSeq));
      setMeta(db, "minDeltaSeq", String(acceptedSeq));
      setMeta(db, "minLiveSeq", String(getMetaInt(db, "liveSeq")));
      setMeta(db, "stateSha256", sha256);
      if (this.tableExists(db, "entity_changes")) {
        db.exec("DELETE FROM entity_changes");
      }
      if (this.tableExists(db, "change_commits")) {
        db.exec("DELETE FROM change_commits");
      }
      if (this.tableExists(db, "live_change_runs")) {
        db.exec("DELETE FROM live_change_runs");
      }
      if (this.tableExists(db, "live_commits")) {
        db.exec("DELETE FROM live_commits");
      }
    });

    if (project) {
      return this.syncRegistryFromPortableMeta(project, parsed.project);
    }
    return project;
  }
  private setExternalStateIdentityCache(
    projectId: string,
    entry: ExternalStateCacheEntry,
  ): void {
    this.externalStateIdentityCache.delete(projectId);
    if (
      this.externalStateIdentityCache.size >= MAX_EXTERNAL_STATE_IDENTITY_CACHE
    ) {
      const oldestKey = this.externalStateIdentityCache.keys().next().value;
      if (oldestKey !== undefined) {
        this.externalStateIdentityCache.delete(oldestKey);
      }
    }
    this.externalStateIdentityCache.set(projectId, entry);
  }
  private cacheVerifiedStateFile(
    projectId: string | undefined,
    root: string,
    stateFile: string,
    sha256: string,
    identityBefore?: string,
  ): void {
    if (!projectId) return;
    try {
      const after = statRegularStateIdentity(stateFile);
      if (!after) {
        this.externalStateIdentityCache.delete(projectId);
        return;
      }
      if (identityBefore !== undefined && identityBefore !== after.key) {
        // File changed concurrently while reading/hashing; do not cache a stale digest.
        this.externalStateIdentityCache.delete(projectId);
        return;
      }
      const verifiedAt = Date.now();
      if (
        after.coarseSecondFs &&
        verifiedAt - after.mtimeMs < COARSE_MTIME_SAFETY_WINDOW_MS
      ) {
        // On 1-second-granularity filesystems, avoid caching a racily-clean file modified in the current second.
        this.externalStateIdentityCache.delete(projectId);
        return;
      }
      this.setExternalStateIdentityCache(projectId, {
        root,
        identityKey: after.key,
        sha256,
        verifiedAt,
      });
    } catch {
      this.externalStateIdentityCache.delete(projectId);
    }
  }
  private reconcileStateOnOpen(
    db: DatabaseSync,
    root: string,
    project?: Project,
    options: { allowRepairExport?: boolean; strictRetry?: boolean } = {},
  ): Project | undefined {
    const stateFile = path.join(root, ".game-studio", "state.json");
    const storedId = getMeta(db, "projectId");
    const recordedSha = getMeta(db, "stateSha256");
    const changeSeq = getMetaInt(db, "changeSeq");
    const pendingExportSeq = getMetaInt(db, "pendingExportSeq");
    const exportedSeq = getMetaInt(db, "exportedSeq");
    const hasPendingLocal =
      Boolean(storedId) &&
      (pendingExportSeq > exportedSeq ||
        (changeSeq > 0 && changeSeq > exportedSeq));

    const fileExists = existsSync(stateFile);

    // Case 1: Fresh DB / cloned repository bootstrap from portable state.json.
    if (!storedId) {
      if (!fileExists) {
        if (project) this.externalStateIdentityCache.delete(project.id);
        return project;
      }
      const identityBefore = statRegularStateIdentity(stateFile)?.key;
      this.stateHooks?.onStateReconcileRead?.({
        projectId: project?.id,
        stateFile,
        cacheHit: false,
      });
      const raw = readFileSync(within(root, stateFile), "utf8");
      const sha256 = createHash("sha256").update(raw).digest("hex");
      const parsed = parseAndValidatePortableState(raw);
      const hydrated = this.hydrateFromExternalState(
        db,
        root,
        project,
        parsed,
        sha256,
      );
      this.cacheVerifiedStateFile(
        project ? (hydrated?.id ?? project.id) : undefined,
        root,
        stateFile,
        sha256,
        identityBefore,
      );
      return hydrated;
    }

    // Case 2: Local DB has committed mutations not yet confirmed exported.
    if (hasPendingLocal) {
      const targetSeq = Math.max(changeSeq, pendingExportSeq);
      const inFlightSha = project
        ? this.projectExporters.get(project.id)?.inFlightExportSha
        : undefined;
      if (fileExists) {
        const identityBefore = statRegularStateIdentity(stateFile)?.key;
        this.stateHooks?.onStateReconcileRead?.({
          projectId: project?.id ?? storedId,
          stateFile,
          cacheHit: false,
        });
        const raw = readFileSync(within(root, stateFile), "utf8");
        const fileSha = createHash("sha256").update(raw).digest("hex");
        if (
          (!recordedSha || fileSha !== recordedSha) &&
          (!inFlightSha || fileSha !== inFlightSha)
        ) {
          // Check whether crash happened after atomic publish but before SQLite confirm.
          db.exec("BEGIN");
          let currentPayload: { serialized: string; sha256: string };
          try {
            currentPayload = this.buildPortableState(
              db,
              root,
              project,
              targetSeq,
            );
            db.exec("COMMIT");
          } catch (error) {
            db.exec("ROLLBACK");
            throw error;
          }
          if (fileSha === currentPayload.sha256) {
            // Pure read paths MUST NOT write meta even to confirm rename-before-confirm.
            // Write and repair paths re-verify seq & disk digest inside the write transaction before confirming.
            let confirmedSha = fileSha;
            let confirmedIdentityBefore = identityBefore;
            if (options.allowRepairExport) {
              transaction(db, () => {
                const freshChangeSeq = getMetaInt(db, "changeSeq");
                const freshPendingSeq = getMetaInt(db, "pendingExportSeq");
                const freshExportedSeq = getMetaInt(db, "exportedSeq");
                const freshTargetSeq = Math.max(freshChangeSeq, freshPendingSeq);
                const freshRecordedSha = getMeta(db, "stateSha256");
                if (freshTargetSeq <= freshExportedSeq) return;
                if (!existsSync(stateFile)) {
                  fail(
                    "项目状态冲突：待确认的 .game-studio/state.json 已缺失，请检查后重试。",
                    409,
                    "STATE_SYNC_CONFLICT",
                  );
                }
                confirmedIdentityBefore =
                  statRegularStateIdentity(stateFile)?.key;
                const liveRaw = readFileSync(within(root, stateFile), "utf8");
                const liveSha = createHash("sha256").update(liveRaw).digest("hex");
                const freshPayload = this.buildPortableState(
                  db,
                  root,
                  project,
                  freshTargetSeq,
                );
                if (liveSha !== freshPayload.sha256) {
                  fail(
                    "项目状态冲突：待发布确认期间 .game-studio/state.json 已被外部修改；已保留双方数据，禁止覆盖。",
                    409,
                    "STATE_SYNC_CONFLICT",
                  );
                }
                if (freshRecordedSha && freshRecordedSha !== liveSha) {
                  this.recordSupersededSha(db, freshRecordedSha);
                }
                setMeta(db, "exportedSeq", String(freshTargetSeq));
                setMeta(db, "stateSha256", liveSha);
                confirmedSha = liveSha;
              });
            }
            this.cacheVerifiedStateFile(
              project?.id,
              root,
              stateFile,
              confirmedSha,
              confirmedIdentityBefore,
            );
            return project;
          }
          if (project) this.externalStateIdentityCache.delete(project.id);
          fail(
            "项目状态冲突：本地数据库存在待发布提交，且 .game-studio/state.json 已被外部修改；已保留双方数据，禁止盲目覆盖或回灌。",
            409,
            "STATE_SYNC_CONFLICT",
          );
        }
        this.cacheVerifiedStateFile(
          project?.id,
          root,
          stateFile,
          fileSha,
          identityBefore,
        );
      } else {
        if (project) this.externalStateIdentityCache.delete(project.id);
        // Check if an orphaned displacement backup holds an unknown external edit from a crash mid-swap.
        for (const bak of this.findOrphanedStateBackups(root)) {
          try {
            const bakSha = createHash("sha256")
              .update(readFileSync(bak, "utf8"))
              .digest("hex");
            if (recordedSha && bakSha !== recordedSha) {
              fail(
                `项目状态冲突：检测到中断替换遗留的外部修改备份 (${path.basename(bak)})，已保留原件并中止覆盖。`,
                409,
                "STATE_SYNC_CONFLICT",
              );
            }
          } catch (bakErr) {
            if (bakErr instanceof StudioError) throw bakErr;
          }
        }
      }
      // File is missing or equals the known previously published hash: never downgrade DB.
      // Pure read paths strictly do zero writes; write paths schedule async export after commit,
      // and repairProjectState explicitly flushes/exports asynchronously.
      return project;
    }

    // Case 3: DB has no pending local commits; sync external legitimate edits if file hash changed.
    if (!fileExists) {
      if (project) this.externalStateIdentityCache.delete(project.id);
      return project;
    }
    const currentStat = statRegularStateIdentity(stateFile);
    const currentIdentityKey = currentStat?.key;
    if (project && recordedSha && !options.strictRetry && currentStat) {
      const cached = this.externalStateIdentityCache.get(project.id);
      if (
        cached &&
        cached.root === root &&
        cached.identityKey === currentStat.key &&
        cached.sha256 === recordedSha &&
        (!currentStat.coarseSecondFs ||
          cached.verifiedAt - currentStat.mtimeMs >=
            COARSE_MTIME_SAFETY_WINDOW_MS)
      ) {
        // Refresh LRU recency WITHOUT mutating verifiedAt so periodic backstop verification stays intact.
        this.setExternalStateIdentityCache(project.id, cached);
        this.stateHooks?.onStateReconcileRead?.({
          projectId: project.id,
          stateFile,
          cacheHit: true,
        });
        return project;
      }
    }
    if (project) this.externalStateIdentityCache.delete(project.id);
    this.stateHooks?.onStateReconcileRead?.({
      projectId: project?.id ?? storedId,
      stateFile,
      cacheHit: false,
    });
    const raw = readFileSync(within(root, stateFile), "utf8");
    const sha256 = createHash("sha256").update(raw).digest("hex");
    if (recordedSha === sha256) {
      this.cacheVerifiedStateFile(
        project?.id,
        root,
        stateFile,
        sha256,
        currentIdentityKey,
      );
      return project;
    }
    const parsed = parseAndValidatePortableState(raw);
    const hydrated = this.hydrateFromExternalState(
      db,
      root,
      project,
      parsed,
      sha256,
      {
        storedId,
        recordedSha,
        changeSeq,
        exportedSeq,
      },
    );
    this.cacheVerifiedStateFile(
      project ? (hydrated?.id ?? project.id) : undefined,
      root,
      stateFile,
      sha256,
      currentIdentityKey,
    );
    return hydrated;
  }
  private async exportProjectState(
    db: DatabaseSync,
    p: Project,
    targetSeq?: number,
    options: { forceIfMissing?: boolean } = {},
  ): Promise<void> {
    const dir = path.join(p.root, ".game-studio");
    if (!(await pathExistsAsync(dir))) {
      fail(
        "数据库已提交，文件待修复：项目 .game-studio 目录不存在",
        500,
        "STATE_EXPORT_PENDING",
      );
    }
    await withProjectExportLock(p.root, async () => {
      const stateFile = path.join(dir, "state.json");
      db.exec("BEGIN");
      let effectiveSeq: number;
      let exportedSeq: number;
      let pendingExportSeq: number;
      let recordedSha: string | undefined;
      let payload: { serialized: string; sha256: string };
      try {
        const hasTasks = db
          .prepare(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='tasks'",
          )
          .get();
        if (!hasTasks) {
          db.exec("COMMIT");
          return;
        }
        const changeSeq = getMetaInt(db, "changeSeq");
        pendingExportSeq = getMetaInt(db, "pendingExportSeq");
        exportedSeq = getMetaInt(db, "exportedSeq");
        recordedSha = getMeta(db, "stateSha256");
        effectiveSeq = Math.max(changeSeq, pendingExportSeq, 1);
        payload = this.buildPortableState(db, p.root, p, effectiveSeq);
        db.exec("COMMIT");
      } catch (error) {
        db.exec("ROLLBACK");
        throw error;
      }

      const preFileExists = await pathExistsAsync(stateFile);
      let expectedDiskSha: string | undefined;

      if (preFileExists) {
        const preIdentityKey = statRegularStateIdentity(stateFile)?.key;
        let diskRaw: string;
        try {
          diskRaw = await fsPromises.readFile(within(p.root, stateFile), "utf8");
        } catch (error) {
          fail(
            `数据库已提交，文件待修复：读取现有 state.json 失败（${error instanceof Error ? error.message : String(error)}）`,
            500,
            "STATE_EXPORT_PENDING",
          );
        }
        const diskSha = createHash("sha256").update(diskRaw).digest("hex");
        expectedDiskSha = diskSha;
        if (diskSha === payload.sha256) {
          transaction(db, () => {
            const curExported = getMetaInt(db, "exportedSeq");
            const curSha = getMeta(db, "stateSha256");
            if (
              curExported <= effectiveSeq &&
              (!recordedSha || curSha === recordedSha || curSha === payload.sha256)
            ) {
              if (curSha && curSha !== payload.sha256) {
                this.recordSupersededSha(db, curSha);
              }
              setMeta(db, "exportedSeq", String(effectiveSeq));
              setMeta(db, "stateSha256", payload.sha256);
            }
          });
          this.cacheVerifiedStateFile(
            p.id,
            p.root,
            stateFile,
            payload.sha256,
            preIdentityKey,
          );
          return;
        }
        // Always verify digest BEFORE any sequence check: higher external diskSeq is a conflict, NOT success!
        if (recordedSha && diskSha !== recordedSha) {
          fail(
            "项目状态冲突：本地数据库存在待发布提交，且 .game-studio/state.json 已被外部修改；已保留双方数据，禁止覆盖。",
            409,
            "STATE_SYNC_CONFLICT",
          );
        }
        let diskSeq: number | undefined;
        try {
          const parsed = JSON.parse(diskRaw);
          if (parsed && typeof parsed.changeSeq === "number") {
            diskSeq = parsed.changeSeq;
          }
        } catch {}
        if (diskSeq !== undefined && diskSeq > effectiveSeq) {
          fail(
            `项目状态冲突：磁盘 state.json 序号 (${diskSeq}) 高于本地待发布序号 (${effectiveSeq})，拒绝虚报发布成功。`,
            409,
            "STATE_SYNC_CONFLICT",
          );
        }
        // Only skip early when file actually exists AND matches last published digest.
        if (
          targetSeq !== undefined &&
          exportedSeq >= targetSeq &&
          (!options.forceIfMissing || (recordedSha && diskSha === recordedSha))
        ) {
          this.cacheVerifiedStateFile(
            p.id,
            p.root,
            stateFile,
            diskSha,
            preIdentityKey,
          );
          return;
        }
        if (
          targetSeq === undefined &&
          pendingExportSeq <= exportedSeq &&
          recordedSha &&
          diskSha === recordedSha
        ) {
          this.cacheVerifiedStateFile(
            p.id,
            p.root,
            stateFile,
            diskSha,
            preIdentityKey,
          );
          return;
        }
      }

      const tmpFile = path.join(
        dir,
        `.state.json.tmp.${process.pid}.${randomUUID()}`,
      );
      const backupFile = path.join(
        dir,
        `.state.json.prev.${process.pid}.${randomUUID()}`,
      );
      let backupPreserved = false;
      let backupMatchesExpected = false;
      let publishedTmpIdentity: FileIdentity | undefined;
      const exporterState = this.projectExporters.get(p.id);
      if (exporterState) {
        exporterState.inFlightExportSha = payload.sha256;
      }
      try {
        try {
          await ensureStudioGitignoreAsync(dir);
          this.stateHooks?.onStateExportWrite?.({
            projectId: p.id,
            seq: effectiveSeq,
            stateFile,
            tmpFile,
            serialized: payload.serialized,
          });
          // Write and fsync tmpFile completely BEFORE re-checking target stateFile.
          await writeAndFsyncTempFileAsync(tmpFile, payload.serialized);
          publishedTmpIdentity = statRegularStateIdentity(tmpFile)?.identity;

          this.stateHooks?.onBeforeStateSwap?.({
            projectId: p.id,
            seq: effectiveSeq,
            stateFile,
            tmpFile,
          });

          // Re-verify target right before displacement swap to catch external edits during write window.
          const nowExists = await pathExistsAsync(stateFile);
          if (nowExists) {
            const currentRaw = await fsPromises.readFile(
              within(p.root, stateFile),
              "utf8",
            );
            const currentSha = createHash("sha256").update(currentRaw).digest("hex");
            if (
              expectedDiskSha === undefined ||
              currentSha !== expectedDiskSha
            ) {
              fail(
                "项目状态冲突：导出写盘窗口期间 .game-studio/state.json 已被外部修改；已保留外部修改并中止覆盖。",
                409,
                "STATE_SYNC_CONFLICT",
              );
            }
          } else if (expectedDiskSha !== undefined) {
            fail(
              "项目状态冲突：导出写盘窗口期间 .game-studio/state.json 被外部删除；请核对后修复。",
              409,
              "STATE_SYNC_CONFLICT",
            );
          }

          // Hook right after pre-check and immediately before the filesystem displacement swap.
          this.stateHooks?.onBeforeAtomicSwap?.({
            projectId: p.id,
            seq: effectiveSeq,
            stateFile,
            tmpFile,
            backupFile,
          });

          if (nowExists) {
            // Step 1: Atomically displace the ACTUAL current target (whether original, in-place edited,
            // or externally atomically swapped) into a unique backup path so it can NEVER be silently unlinked.
            try {
              await fsPromises.rename(stateFile, backupFile);
              backupPreserved = true;
            } catch (dispErr: any) {
              if (dispErr?.code === "ENOENT") {
                fail(
                  "项目状态冲突：导出替换瞬间 .game-studio/state.json 被外部移除；已中止发布。",
                  409,
                  "STATE_SYNC_CONFLICT",
                );
              }
              throw dispErr;
            }

            // Step 2: Publish tmpFile via NON-OVERWRITING link so a concurrent external save into
            // stateFile between Step 1 and Step 2 fails with EEXIST instead of being overwritten!
            try {
              await fsPromises.link(tmpFile, stateFile);
            } catch (pubErr: any) {
              if (pubErr?.code === "EEXIST") {
                // External writer placed a brand-new state.json right after displacement.
                // Keep that external state.json untouched, and only remove backupFile if it was our known base.
                try {
                  const bakSha = createHash("sha256")
                    .update(await fsPromises.readFile(backupFile, "utf8"))
                    .digest("hex");
                  if (bakSha === expectedDiskSha) {
                    await fsPromises.unlink(backupFile);
                    backupPreserved = false;
                  }
                } catch {}
                fail(
                  "项目状态冲突：导出替换瞬间检测到外部原子创建 .game-studio/state.json；已保留外部文件。",
                  409,
                  "STATE_SYNC_CONFLICT",
                );
              }
              // Publish failed for another reason; restore displaced backup back to stateFile if possible.
              try {
                if (!(await pathExistsAsync(stateFile))) {
                  await fsPromises.rename(backupFile, stateFile);
                  await fsyncDirectoryBestEffortAsync(dir);
                  backupPreserved = false;
                }
              } catch {}
              throw pubErr;
            }
            try {
              await fsPromises.unlink(tmpFile);
            } catch {}
            await fsyncDirectoryBestEffortAsync(dir);

            // Step 3: Verify the displaced backup STILL matches expectedDiskSha before deleting it.
            const replacedRaw = await fsPromises.readFile(backupFile, "utf8");
            const replacedSha = createHash("sha256")
              .update(replacedRaw)
              .digest("hex");
            if (replacedSha !== expectedDiskSha) {
              // An external editor EITHER atomically swapped a new file OR modified in-place right before Step 1!
              // Restore the displaced external file safely; NEVER unlink backupFile if restore fails!
              let currentStateMatchesOurs = false;
              try {
                const curLiveSha = createHash("sha256")
                  .update(await fsPromises.readFile(stateFile, "utf8"))
                  .digest("hex");
                currentStateMatchesOurs = curLiveSha === payload.sha256;
              } catch {}
              if (currentStateMatchesOurs) {
                try {
                  this.stateHooks?.onBeforeRestoreBackup?.({
                    projectId: p.id,
                    stateFile,
                    backupFile,
                  });
                  await fsPromises.rename(backupFile, stateFile);
                  await fsyncDirectoryBestEffortAsync(dir);
                  backupPreserved = false;
                } catch {
                  // Restore failed: KEEP unique backupFile intact on disk!
                  backupPreserved = true;
                }
              }
              fail(
                backupPreserved
                  ? `项目状态冲突：替换瞬间检测到外部修改 .game-studio/state.json，恢复原路径失败，外部内容已完整保留在 ${path.basename(backupFile)}。`
                  : "项目状态冲突：替换瞬间检测到外部修改 .game-studio/state.json；已完整恢复外部文件并中止确认。",
                409,
                "STATE_SYNC_CONFLICT",
              );
            }
            backupMatchesExpected = true;
            try {
              await fsPromises.unlink(backupFile);
              backupPreserved = false;
            } catch {}
          } else {
            // No pre-existing state.json: publish via NON-OVERWRITING link so a concurrent external creation is never overwritten.
            try {
              await fsPromises.link(tmpFile, stateFile);
            } catch (pubErr: any) {
              if (pubErr?.code === "EEXIST") {
                fail(
                  "项目状态冲突：首次导出瞬间检测到外部已创建 .game-studio/state.json；已保留外部文件。",
                  409,
                  "STATE_SYNC_CONFLICT",
                );
              }
              throw pubErr;
            }
            try {
              await fsPromises.unlink(tmpFile);
            } catch {}
            await fsyncDirectoryBestEffortAsync(dir);
          }

          this.stateHooks?.onStateExportAfterRenameBeforeConfirm?.({
            projectId: p.id,
            seq: effectiveSeq,
            stateFile,
          });
        } catch (error) {
          try {
            await fsPromises.rm(tmpFile, { force: true });
          } catch {}
          // NEVER delete a unique backup unless proven equal to expectedDiskSha AND stateFile exists!
          if (
            backupPreserved &&
            backupMatchesExpected &&
            (await pathExistsAsync(stateFile))
          ) {
            try {
              await fsPromises.unlink(backupFile);
            } catch {}
          }
          if (error instanceof StudioError) throw error;
          fail(
            `数据库已提交，文件待修复：state.json 写入失败（${error instanceof Error ? error.message : String(error)}）`,
            500,
            "STATE_EXPORT_PENDING",
          );
        }

        let confirmed = false;
        transaction(db, () => {
          const curExported = getMetaInt(db, "exportedSeq");
          const curSha = getMeta(db, "stateSha256");
          if (
            curExported <= effectiveSeq &&
            (!recordedSha || curSha === recordedSha || curSha === payload.sha256)
          ) {
            if (curSha && curSha !== payload.sha256) {
              this.recordSupersededSha(db, curSha);
            }
            setMeta(db, "exportedSeq", String(effectiveSeq));
            setMeta(db, "stateSha256", payload.sha256);
            confirmed = true;
          }
        });
        try {
          const liveStat =
            confirmed && publishedTmpIdentity
              ? statRegularStateIdentity(stateFile)
              : undefined;
          const verifiedAt = Date.now();
          // Verify stateFile is still the exact inode/size/mtime we wrote & linked (link+unlink only changes ctime),
          // so concurrent external edits between publish and confirm can NEVER poison the cache.
          if (
            liveStat &&
            publishedTmpIdentity &&
            liveStat.identity.dev === publishedTmpIdentity.dev &&
            liveStat.identity.ino === publishedTmpIdentity.ino &&
            liveStat.identity.size === publishedTmpIdentity.size &&
            liveStat.identity.mtimeNs === publishedTmpIdentity.mtimeNs &&
            (!liveStat.coarseSecondFs ||
              verifiedAt - liveStat.mtimeMs >= COARSE_MTIME_SAFETY_WINDOW_MS)
          ) {
            this.setExternalStateIdentityCache(p.id, {
              root: p.root,
              identityKey: liveStat.key,
              sha256: payload.sha256,
              verifiedAt,
            });
          } else {
            this.externalStateIdentityCache.delete(p.id);
          }
        } catch {
          this.externalStateIdentityCache.delete(p.id);
        }
      } finally {
        if (exporterState && exporterState.inFlightExportSha === payload.sha256) {
          exporterState.inFlightExportSha = undefined;
        }
      }
    });
  }
  private toProjectExportError(error: unknown, seq: number): {
    structured: ProjectExportError;
    errorObject: Error;
  } {
    if (error instanceof StudioError) {
      return {
        structured: {
          message: error.message,
          code: error.code,
          status: error.status,
          seq,
          at: now(),
        },
        errorObject: error,
      };
    }
    const errObj =
      error instanceof Error ? error : new Error(String(error));
    return {
      structured: {
        message: errObj.message,
        code: (errObj as NodeJS.ErrnoException).code || "STATE_EXPORT_PENDING",
        status: 500,
        seq,
        at: now(),
      },
      errorObject: errObj,
    };
  }
  private getOrCreateProjectExporter(
    project: Project,
  ): ProjectExportSchedulerState {
    let state = this.projectExporters.get(project.id);
    if (!state) {
      state = {
        project,
        targetSeq: 0,
        forceIfMissing: false,
        pendingSchedule: false,
        timer: null,
        inFlight: null,
        needsTrailingRun: false,
      };
      this.projectExporters.set(project.id, state);
    } else {
      state.project = project;
    }
    return state;
  }
  private scheduleProjectExport(
    project: Project,
    targetSeq: number,
    options: { forceIfMissing?: boolean } = {},
  ): void {
    if (this.closing) return;
    const state = this.getOrCreateProjectExporter(project);
    state.targetSeq = Math.max(state.targetSeq, targetSeq);
    if (options.forceIfMissing) state.forceIfMissing = true;
    state.pendingSchedule = true;
    if (state.inFlight) {
      state.needsTrailingRun = true;
      return;
    }
    if (state.timer) return;
    const coalesceMs = Math.max(
      0,
      this.stateHooks?.exportCoalesceMs ?? DEFAULT_EXPORT_COALESCE_MS,
    );
    state.timer = setTimeout(() => {
      state.timer = null;
      this.pumpProjectExport(project.id);
    }, coalesceMs);
  }
  private pumpProjectExport(projectId: string): Promise<void> | null {
    const state = this.projectExporters.get(projectId);
    if (!state) return null;
    if (state.timer) {
      clearTimeout(state.timer);
      state.timer = null;
    }
    if (state.inFlight) return state.inFlight;
    let runPromise!: Promise<void>;
    runPromise = (async () => {
      try {
        while (true) {
          const runProject = state.project;
          const runTargetSeq = state.targetSeq;
          const runForceIfMissing = state.forceIfMissing;
          state.forceIfMissing = false;
          state.pendingSchedule = false;
          state.needsTrailingRun = false;

          try {
            const dir = path.join(runProject.root, ".game-studio");
            const dbFile = path.join(dir, "studio.db");
            if (
              !(await pathExistsAsync(dir)) ||
              !(await pathExistsAsync(dbFile))
            ) {
              fail(
                "数据库已提交，文件待修复：项目 .game-studio 目录不存在",
                500,
                "STATE_EXPORT_PENDING",
              );
            }
            const db = openDb(dbFile, this.stateHooks?.onDbSql);
            try {
              await this.exportProjectState(db, runProject, runTargetSeq, {
                forceIfMissing: runForceIfMissing,
              });
            } finally {
              db.close();
            }
            state.lastError = undefined;
            state.lastErrorObject = undefined;

            if (state.needsTrailingRun || state.pendingSchedule) {
              continue;
            }
            break;
          } catch (error) {
            const { structured, errorObject } = this.toProjectExportError(
              error,
              runTargetSeq,
            );
            state.lastError = structured;
            state.lastErrorObject = errorObject;
            state.needsTrailingRun = false;
            state.pendingSchedule = false;
            break;
          }
        }
      } finally {
        if (state.inFlight === runPromise) {
          state.inFlight = null;
        }
      }
    })();
    state.inFlight = runPromise;
    return runPromise;
  }
  async flushProjectExports(
    projectId?: string,
    options: { bestEffort?: boolean } = {},
  ): Promise<void> {
    const ids =
      projectId !== undefined
        ? [projectId]
        : Array.from(this.projectExporters.keys());
    const flushOne = async (id: string) => {
      const state = this.projectExporters.get(id);
      if (!state) return;
      while (state.timer || state.pendingSchedule || state.inFlight) {
        if (state.timer) {
          clearTimeout(state.timer);
          state.timer = null;
        }
        const p = state.inFlight ?? this.pumpProjectExport(id);
        if (p) await p;
      }
      if (state.lastErrorObject && !options.bestEffort) {
        throw state.lastErrorObject;
      }
    };
    const results = await Promise.allSettled(ids.map((id) => flushOne(id)));
    if (!options.bestEffort) {
      for (const r of results) {
        if (r.status === "rejected") {
          throw r.reason;
        }
      }
    }
  }
  getProjectExportStatus(projectId: string): ProjectExportStatus {
    const p = get<Project>(this.registry, "projects", projectId);
    const dbFile = path.join(p.root, ".game-studio", "studio.db");
    let changeSeq = 0;
    let pendingExportSeq = 0;
    let exportedSeq = 0;
    if (existsSync(dbFile)) {
      const db = new DatabaseSync(within(p.root, dbFile), { readOnly: true });
      try {
        changeSeq = getMetaInt(db, "changeSeq");
        pendingExportSeq = getMetaInt(db, "pendingExportSeq");
        exportedSeq = getMetaInt(db, "exportedSeq");
      } finally {
        db.close();
      }
    }
    const state = this.projectExporters.get(projectId);
    return {
      projectId,
      changeSeq,
      pendingExportSeq,
      exportedSeq,
      pending:
        pendingExportSeq > exportedSeq ||
        (changeSeq > 0 && changeSeq > exportedSeq),
      scheduled: Boolean(state?.timer || state?.pendingSchedule || state?.needsTrailingRun),
      inFlight: Boolean(state?.inFlight),
      ...(state?.lastError ? { lastError: state.lastError } : {}),
    };
  }
  async repairProjectState(projectId: string) {
    await this.flushProjectExports(projectId, { bestEffort: true });
    const { db, project } = this.openProjectDb(projectId, {
      allowRepairExport: false,
      strictRetry: true,
    });
    const exporter = this.projectExporters.get(projectId);
    try {
      this.reconcileStateOnOpen(db, project.root, project, {
        allowRepairExport: true,
        strictRetry: true,
      });
      const pending = getMetaInt(db, "pendingExportSeq");
      const exported = getMetaInt(db, "exportedSeq");
      const changeSeq = getMetaInt(db, "changeSeq");
      const recordedSha = getMeta(db, "stateSha256");
      const stateFile = path.join(project.root, ".game-studio", "state.json");
      let needsRebuild = pending > exported || !(await pathExistsAsync(stateFile));
      if (!needsRebuild && recordedSha) {
        const diskSha = createHash("sha256")
          .update(await fsPromises.readFile(within(project.root, stateFile), "utf8"))
          .digest("hex");
        if (diskSha !== recordedSha) needsRebuild = true;
      }
      if (needsRebuild) {
        await this.exportProjectState(
          db,
          project,
          Math.max(changeSeq, pending, 1),
          { forceIfMissing: true },
        );
      }
      if (!(await pathExistsAsync(stateFile))) {
        fail(
          "数据库已提交，文件待修复：修复后 .game-studio/state.json 仍缺失",
          500,
          "STATE_EXPORT_PENDING",
        );
      }
      const verifiedSha = createHash("sha256")
        .update(await fsPromises.readFile(within(project.root, stateFile), "utf8"))
        .digest("hex");
      const finalSha = getMeta(db, "stateSha256");
      if (!finalSha || verifiedSha !== finalSha) {
        fail(
          "数据库已提交，文件待修复：修复后磁盘 state.json 摘要与已确认摘要不一致",
          500,
          "STATE_EXPORT_PENDING",
        );
      }
      if (exporter) {
        exporter.lastError = undefined;
        exporter.lastErrorObject = undefined;
      }
      return {
        projectId: project.id,
        changeSeq: getMetaInt(db, "changeSeq"),
        exportedSeq: getMetaInt(db, "exportedSeq"),
        pendingExportSeq: getMetaInt(db, "pendingExportSeq"),
      };
    } catch (error) {
      if (exporter) {
        const { structured, errorObject } = this.toProjectExportError(
          error,
          Math.max(exporter.targetSeq, getMetaInt(db, "pendingExportSeq")),
        );
        exporter.lastError = structured;
        exporter.lastErrorObject = errorObject;
      }
      throw error;
    } finally {
      db.close();
    }
  }
  private readStoredProjectMeta(
    db: DatabaseSync,
    root: string,
  ): Partial<Project> | undefined {
    try {
      const row = db
        .prepare("SELECT value FROM meta WHERE key='projectMeta'")
        .get() as { value: string } | undefined;
      if (row?.value) return JSON.parse(row.value);
    } catch {}
    const stateFile = path.join(root, ".game-studio", "state.json");
    if (existsSync(stateFile)) {
      try {
        const parsed = JSON.parse(
          readFileSync(within(root, stateFile), "utf8"),
        );
        if (parsed?.project) return parsed.project;
      } catch {}
    }
    return undefined;
  }
  discoverWorkspaces(roots: string[]) {
    for (const raw of roots) {
      let current: string;
      try {
        const candidate = raw.startsWith("file:") ? new URL(raw).pathname : raw;
        if (!path.isAbsolute(candidate) || !existsSync(candidate)) continue;
        current = realpathSync(candidate);
      } catch {
        continue;
      }
      while (true) {
        if (hasProjectStore(current)) {
          const all = rows<Project>(this.registry, "projects");
          if (all.some((p) => p.root === current)) break;
          try {
            const dir = safeDir(current, path.join(current, ".game-studio"));
            const file = path.join(dir, "studio.db");
            const d = openDb(file);
            createProjectTables(d);
            try {
              this.reconcileStateOnOpen(d, current);
              const storedId = (
                d
                  .prepare("SELECT value FROM meta WHERE key='projectId'")
                  .get() as { value: string } | undefined
              )?.value;
              const meta = this.readStoredProjectMeta(d, current);
              const id = storedId || meta?.id;
              if (id) {
                const existingById = all.find((p) => p.id === id);
                if (existingById && !hasProjectStore(existingById.root)) {
                  existingById.root = current;
                  existingById.available = true;
                  existingById.updatedAt = now();
                  put(this.registry, "projects", existingById);
                  this.externalStateIdentityCache.delete(existingById.id);
                } else if (!existingById) {
                  const project: Project = {
                    id,
                    name: meta?.name || path.basename(current) || "未命名项目",
                    root: current,
                    engine: meta?.engine || "godot",
                    collection: meta?.collection || "",
                    archived: false,
                    createdAt: meta?.createdAt || now(),
                    updatedAt: meta?.updatedAt || now(),
                    available: true,
                    ...(meta?.cover ? { cover: meta.cover } : {}),
                  };
                  put(this.registry, "projects", project);
                }
              }
            } finally {
              d.close();
            }
          } catch {}
          break;
        }
        const parent = path.dirname(current);
        if (parent === current) break;
        current = parent;
      }
    }
  }
  private openProjectDb(
    projectId: string,
    options: { allowRepairExport?: boolean; strictRetry?: boolean } = {
      allowRepairExport: false,
      strictRetry: false,
    },
  ): { db: DatabaseSync; project: Project } {
    let p = get<Project>(this.registry, "projects", projectId);
    if (!existsSync(p.root)) fail("项目目录丢失，请重新定位目录", 409);
    if (!hasProjectStore(p.root)) fail("项目数据库丢失，请重新定位原项目", 409);
    const dir = safeDir(p.root, path.join(p.root, ".game-studio"));
    const file = path.join(dir, "studio.db");
    const hadDb = existsSync(file);
    if (hadDb) within(p.root, file);
    const d = openDb(file, this.stateHooks?.onDbSql);
    try {
      if (!hadDb) createProjectTables(d);
      else
        ensureProjectSchema(d, {
          allowWrite: Boolean(options.allowRepairExport),
        });
      const synced = this.reconcileStateOnOpen(d, p.root, p, options);
      if (synced) p = synced;
      return { db: d, project: p };
    } catch (error) {
      d.close();
      throw error;
    }
  }
  db(projectId: string): { db: DatabaseSync; project: Project } {
    return this.openProjectDb(projectId, {
      allowRepairExport: false,
      strictRetry: false,
    });
  }
  inProjectRead<T>(id: string, fn: (db: DatabaseSync, p: Project) => T): T {
    // Pure read strictly performs zero state.json exports and zero meta writes for pending exports.
    const { db, project } = this.openProjectDb(id, {
      allowRepairExport: false,
      strictRetry: false,
    });
    try {
      return fn(db, project);
    } finally {
      db.close();
    }
  }
  inProjectTransaction<T>(
    id: string,
    fn: (db: DatabaseSync, p: Project) => T,
    options: { forceCommit?: boolean; onCommitted?: () => void } = {},
  ): T {
    // Write entries first confirm any matching renamed snapshot (or repair pending export)
    // BEFORE mutating business tables so a prior confirm-crash never locks out future writes.
    const { db, project } = this.openProjectDb(id, {
      allowRepairExport: true,
      strictRetry: true,
    });
    try {
      let committedSeq: number | undefined;
      const result = transaction(db, () => {
        const beforeChanges = getTotalChanges(db);
        const beforeProjectMeta = getMeta(db, "projectMeta");
        const value = fn(db, project);
        const mutated =
          options.forceCommit || getTotalChanges(db) > beforeChanges;
        if (mutated) {
          committedSeq = this.recordProjectCommit(
            db,
            project,
            beforeProjectMeta,
          );
        }
        return value;
      });
      // Explicitly notify caller that SQLite COMMIT has succeeded BEFORE portable state export!
      options.onCommitted?.();
      if (committedSeq !== undefined) {
        this.scheduleProjectExport(project, committedSeq);
      } else {
        const pending = getMetaInt(db, "pendingExportSeq");
        const exported = getMetaInt(db, "exportedSeq");
        if (pending > exported) {
          this.scheduleProjectExport(project, pending, {
            forceIfMissing: true,
          });
        }
      }
      return result;
    } finally {
      db.close();
    }
  }
  inProjectHeartbeat<T>(
    id: string,
    fn: (db: DatabaseSync, p: Project) => T,
  ): T {
    const { db, project } = this.openProjectDb(id, {
      allowRepairExport: false,
      strictRetry: false,
    });
    try {
      ensureProjectSchema(db, { allowWrite: true });
      return transaction(db, () => {
        const value = fn(db, project);
        // Local-only live sequence notifies SSE/MCP live-sync without touching run.revision or state.json.
        const nextLiveSeq = getMetaInt(db, "liveSeq") + 1;
        setMeta(db, "liveSeq", String(nextLiveSeq));
        if (
          this.tableExists(db, "entity_changes") &&
          this.tableExists(db, "live_change_runs")
        ) {
          const touched = db
            .prepare(
              "SELECT DISTINCT entity_id FROM entity_changes WHERE entity_type='heartbeat' AND change_seq=0",
            )
            .all() as Array<{ entity_id: string }>;
          const ins = db.prepare(
            "INSERT OR IGNORE INTO live_change_runs(live_seq, run_id) VALUES (?, ?)",
          );
          for (const row of touched) {
            ins.run(nextLiveSeq, row.entity_id);
          }
          if (this.tableExists(db, "live_commits")) {
            db.prepare(
              "INSERT OR REPLACE INTO live_commits(live_seq, expected_rows) VALUES (?, ?)",
            ).run(nextLiveSeq, touched.length);
          }
          db.prepare(
            "DELETE FROM entity_changes WHERE entity_type='heartbeat' AND change_seq=0",
          ).run();
          const minKeptLive = Math.max(0, nextLiveSeq - DELTA_HISTORY_WINDOW);
          if (minKeptLive > getMetaInt(db, "minLiveSeq")) {
            db.prepare("DELETE FROM live_change_runs WHERE live_seq < ?").run(
              minKeptLive,
            );
            if (this.tableExists(db, "live_commits")) {
              db.prepare("DELETE FROM live_commits WHERE live_seq < ?").run(
                minKeptLive,
              );
            }
            setMeta(db, "minLiveSeq", String(minKeptLive));
          }
        }
        return value;
      });
    } finally {
      db.close();
    }
  }
  inProject<T>(
    id: string,
    fn: (db: DatabaseSync, p: Project) => T,
    options: { onCommitted?: () => void } = {},
  ): T {
    // Write entries first confirm any matching renamed snapshot (or repair pending export)
    // BEFORE mutating business tables so a prior confirm-crash never locks out future writes.
    const { db, project } = this.openProjectDb(id, {
      allowRepairExport: true,
      strictRetry: true,
    });
    try {
      const beforeChanges = getTotalChanges(db);
      const beforeSeq = getMetaInt(db, "changeSeq");
      const beforeProjectMeta = getMeta(db, "projectMeta");
      const result = fn(db, project);
      const afterSeq = getMetaInt(db, "changeSeq");
      const afterChanges = getTotalChanges(db);
      if (afterSeq > beforeSeq) {
        options.onCommitted?.();
        this.scheduleProjectExport(project, afterSeq);
      } else if (afterChanges > beforeChanges) {
        const seq = transaction(db, () =>
          this.recordProjectCommit(db, project, beforeProjectMeta),
        );
        options.onCommitted?.();
        this.scheduleProjectExport(project, seq);
      }
      return result;
    } finally {
      db.close();
    }
  }
  projectManage(input: unknown) {
    const a = z
      .object({
        action: z.enum(["create", "link", "update", "relocate"]),
        projectId: idSchema.optional(),
        name: nameSchema.optional(),
        root: z.string().min(1).max(4096).optional(),
        engine: z.enum(["godot", "unity", "unreal", "other"]).optional(),
        collection: z.string().max(120).optional(),
        archived: z.boolean().optional(),
        cover: z
          .object({
            revisionId: idSchema,
            fileIndex: z.number().int().nonnegative(),
          })
          .nullable()
          .optional(),
      })
      .parse(input);
    if (a.action === "create" || a.action === "link") {
      const name = nameSchema.parse(a.name);
      if (!a.root || !path.isAbsolute(a.root)) fail("请提供项目的绝对目录");
      if (existsSync(a.root) && !statSync(a.root).isDirectory())
        fail("项目路径已被文件占用，请选择文件夹", 409);
      if (a.action === "create" && !existsSync(a.root)) {
        mkdirSync(a.root, { recursive: true });
      }
      if (!existsSync(a.root) || !statSync(a.root).isDirectory())
        fail("项目目录不存在");
      const root = realpathSync(a.root);
      const registered = this.listProjects().find((p) => p.root === root);
      if (registered) return registered;
      const dir = path.join(root, ".game-studio");
      safeDir(root, dir);
      ensureStudioGitignore(dir);
      const file = path.join(dir, "studio.db");
      const stateFile = path.join(dir, "state.json");
      if (existsSync(stateFile) && !existsSync(file)) {
        // Validate existing portable snapshot BEFORE creating studio.db or modifying anything.
        parseAndValidatePortableState(
          readFileSync(within(root, stateFile), "utf8"),
        );
      }
      if (existsSync(file)) within(root, file);
      const db = openDb(file, this.stateHooks?.onDbSql);
      createProjectTables(db);
      try {
        this.reconcileStateOnOpen(db, root);
        const stored = db
          .prepare("SELECT value FROM meta WHERE key='projectId'")
          .get() as { value: string } | undefined;
        const meta = this.readStoredProjectMeta(db, root);
        const project: Project = {
          id: stored?.value || meta?.id || uid("p"),
          name: name || meta?.name || path.basename(root),
          root,
          engine: a.engine || meta?.engine || "godot",
          collection:
            a.collection !== undefined ? a.collection : meta?.collection || "",
          archived: false,
          createdAt: meta?.createdAt || now(),
          updatedAt: now(),
          available: true,
          ...(meta?.cover ? { cover: meta.cover } : {}),
        };
        const seq = transaction(db, () => {
          db.prepare(
            "INSERT OR IGNORE INTO meta(key,value) VALUES ('projectId',?)",
          ).run(project.id);
          if (rows<Canvas>(db, "canvases").length === 0)
            this.createCanvas(db, "角色探索");
          return this.recordProjectCommit(db, project);
        });
        put(this.registry, "projects", project);
        this.scheduleProjectExport(project, seq);
        return project;
      } finally {
        db.close();
      }
    }
    const p = get<Project>(
      this.registry,
      "projects",
      idSchema.parse(a.projectId),
    );
    if (a.action === "relocate") {
      if (!a.root || !path.isAbsolute(a.root)) fail("请提供绝对目录");
      const root = realpathSync(a.root);
      if (!hasProjectStore(root)) fail("项目数据库丢失，请重新定位原项目", 409);
      const dir = safeDir(root, path.join(root, ".game-studio"));
      const file = path.join(dir, "studio.db");
      const d = openDb(file);
      createProjectTables(d);
      try {
        this.reconcileStateOnOpen(d, root);
        const stored = d
          .prepare("SELECT value FROM meta WHERE key='projectId'")
          .get() as { value: string } | undefined;
        if (stored?.value !== p.id) fail("该目录不是此项目，项目身份不一致");
      } finally {
        d.close();
      }
      p.root = root;
      this.externalStateIdentityCache.delete(p.id);
    } else {
      if (a.cover !== undefined) {
        if (a.cover === null) delete p.cover;
        else {
          const { metadata } = this.assetFile(
            p.id,
            a.cover.revisionId,
            a.cover.fileIndex,
          );
          if (!metadata.mime.startsWith("image/"))
            fail("项目封面必须是图片资源");
          p.cover = a.cover;
        }
      }
      if (a.name) p.name = a.name;
      if (a.engine) p.engine = a.engine;
      if (a.collection !== undefined) p.collection = a.collection;
      if (a.archived !== undefined) p.archived = a.archived;
    }
    p.updatedAt = now();
    put(this.registry, "projects", p);
    if (hasProjectStore(p.root)) {
      this.inProjectTransaction(
        p.id,
        (db, project) => {
          setMeta(db, "projectMeta", json(buildProjectMeta(project)));
          // P1 #1: Relocating project.root changes root-derived fields (e.g. exports[].path).
          // Rotate syncEpoch so incremental clients cleanly fall back to a fresh full snapshot.
          if (a.action === "relocate") {
            setMeta(db, "syncEpoch", uid("ep"));
            if (this.tableExists(db, "entity_changes")) {
              db.exec("DELETE FROM entity_changes");
            }
            if (this.tableExists(db, "change_commits")) {
              db.exec("DELETE FROM change_commits");
            }
          }
        },
        { forceCommit: true },
      );
    }
    return p;
  }
  private createCanvas(db: DatabaseSync, name: string): Canvas {
    const c: Canvas = {
      id: uid("c"),
      name,
      archived: false,
      graphRevision: 0,
      layoutRevision: 0,
      nodes: [],
      edges: [],
      instances: [],
      viewport: { x: 0, y: 0, zoom: 1 },
      updatedAt: now(),
    };
    put(db, "canvases", c);
    return c;
  }
  private inspectFileMetadata(
    p: Project,
    r: AssetRevision,
    index: number,
  ): {
    file: string;
    metadata: AssetFile;
    identity: FileIdentity;
    changed: boolean;
  } {
    const f = r.files[index];
    if (!f) fail("文件不存在", 404);
    const file = path.join(p.root, f.relativePath);
    if (!existsSync(file)) fail("资源文件丢失，请重新导入", 404);
    const resolved = within(p.root, file);
    if (!statSync(resolved).isFile()) fail("资源文件无效", 404);
    const hashed = streamHashFile(resolved, {
      failFn: fail,
      onBytesRead: this.stateHooks?.onVerifyBytesRead,
    });
    const changed =
      hashed.sha256 !== f.sha256 || hashed.sizeBytes !== f.sizeBytes;
    if (changed) {
      if (hashed.sizeBytes === 0) fail("不能导入空文件");
      const identified = identifyFilePath(
        f.name,
        resolved,
        hashed.sizeBytes,
        fail,
      );
      f.sha256 = hashed.sha256;
      f.sizeBytes = hashed.sizeBytes;
      f.mime = identified.mime;
      f.role = identified.role;
    }
    return {
      file: resolved,
      metadata: f,
      identity: hashed.identity,
      changed,
    };
  }
  private refreshFileMetadata(
    db: DatabaseSync,
    p: Project,
    r: AssetRevision,
    index: number,
  ) {
    const res = this.inspectFileMetadata(p, r, index);
    if (res.changed) {
      put(db, "revisions", r);
    }
    return res;
  }
  private buildSyncCursor(
    db: DatabaseSync,
    project: Project,
  ): { cursor: ProjectSyncCursor; uncommittedSeq: number; minDeltaSeq: number; minLiveSeq: number } {
    const metaRows = db
      .prepare(
        "SELECT key, value FROM meta WHERE key IN ('changeSeq','liveSeq','syncEpoch','projectMetaSeq','minDeltaSeq','minLiveSeq','projectId')",
      )
      .all() as Array<{ key: string; value: string }>;
    const map = new Map(metaRows.map((r) => [r.key, r.value]));
    const parseIntSafe = (k: string) => {
      const raw = map.get(k);
      if (!raw) return 0;
      const n = Number.parseInt(raw, 10);
      return Number.isFinite(n) && n >= 0 ? n : 0;
    };
    const changeSeq = parseIntSafe("changeSeq");
    const liveSeq = parseIntSafe("liveSeq");
    const projectMetaSeq = parseIntSafe("projectMetaSeq") || changeSeq;
    const minDeltaSeq = parseIntSafe("minDeltaSeq");
    const minLiveSeq = parseIntSafe("minLiveSeq");
    const syncEpoch = map.get("syncEpoch") || map.get("projectId") || project.id;
    let uncommittedSeq = 0;
    if (this.tableExists(db, "entity_changes")) {
      const row = db
        .prepare("SELECT MAX(seq) AS seq FROM entity_changes WHERE change_seq=0")
        .get() as { seq: number | null } | undefined;
      uncommittedSeq = row?.seq ? Number(row.seq) : 0;
    }
    const version = `${syncEpoch}:${changeSeq}:${liveSeq}:${projectMetaSeq}${uncommittedSeq > 0 ? `:u${uncommittedSeq}` : ""}`;
    return {
      cursor: {
        changeSeq,
        liveSeq,
        syncEpoch,
        projectMetaSeq,
        version,
      },
      uncommittedSeq,
      minDeltaSeq,
      minLiveSeq,
    };
  }
  readSyncCursor(
    projectId: string,
    options: {
      verifyExternalState?: boolean;
      externalCheckIntervalMs?: number;
    } = {},
  ): ProjectSyncCursor & { externalStateVerified: boolean } {
    const project = get<Project>(this.registry, "projects", projectId);
    if (!existsSync(project.root)) fail("项目目录丢失，请重新定位目录", 409);
    if (!hasProjectStore(project.root))
      fail("项目数据库丢失，请重新定位原项目", 409);
    const dir = path.join(project.root, ".game-studio");
    const dbFile = path.join(dir, "studio.db");
    const stateFile = path.join(dir, "state.json");
    const nowMs = Date.now();
    const intervalMs = options.externalCheckIntervalMs ?? 10_000;
    let needsExternalVerify = Boolean(options.verifyExternalState) || !existsSync(dbFile);
    let forceStrictVerify = Boolean(options.verifyExternalState);
    if (existsSync(stateFile)) {
      const currentStat = statRegularStateIdentity(stateFile);
      const cached = this.externalStateIdentityCache.get(projectId);
      if (
        !currentStat ||
        !cached ||
        cached.root !== project.root ||
        cached.identityKey !== currentStat.key ||
        (currentStat.coarseSecondFs &&
          cached.verifiedAt - currentStat.mtimeMs <
            COARSE_MTIME_SAFETY_WINDOW_MS)
      ) {
        needsExternalVerify = true;
      } else if (nowMs - cached.verifiedAt >= intervalMs) {
        needsExternalVerify = true;
        forceStrictVerify = true;
      }
    } else if (this.externalStateIdentityCache.has(projectId)) {
      needsExternalVerify = true;
    }

    if (needsExternalVerify) {
      const { db, project: synced } = this.openProjectDb(projectId, {
        allowRepairExport: false,
        strictRetry: forceStrictVerify,
      });
      try {
        const { cursor } = this.buildSyncCursor(db, synced);
        return { ...cursor, externalStateVerified: true };
      } finally {
        db.close();
      }
    }

    within(project.root, dbFile);
    const db = openDb(dbFile, this.stateHooks?.onDbSql);
    try {
      const { cursor } = this.buildSyncCursor(db, project);
      return { ...cursor, externalStateVerified: false };
    } finally {
      db.close();
    }
  }
  private resolveProjectInTransaction(
    db: DatabaseSync,
    fallback: Project,
  ): Project {
    const raw = getMeta(db, "projectMeta");
    let portable: Record<string, any> | undefined;
    if (raw) {
      try {
        const parsed = JSON.parse(raw);
        if (parsed && typeof parsed === "object") portable = parsed;
      } catch {}
    }
    if (!portable) {
      return { ...fallback, available: true };
    }
    const merged: Project = {
      ...fallback,
      name:
        typeof portable.name === "string" && portable.name.trim()
          ? portable.name
          : fallback.name,
      engine:
        portable.engine === "godot" ||
        portable.engine === "unity" ||
        portable.engine === "unreal" ||
        portable.engine === "other"
          ? portable.engine
          : fallback.engine,
      collection:
        typeof portable.collection === "string"
          ? portable.collection
          : fallback.collection,
      archived:
        typeof portable.archived === "boolean"
          ? portable.archived
          : fallback.archived,
      createdAt:
        typeof portable.createdAt === "string" && portable.createdAt
          ? portable.createdAt
          : fallback.createdAt,
      updatedAt:
        typeof portable.updatedAt === "string" && portable.updatedAt
          ? portable.updatedAt
          : fallback.updatedAt,
      id: fallback.id,
      root: fallback.root,
      available: true,
    };
    if (portable.cover === null || portable.cover === undefined) {
      delete merged.cover;
    } else if (
      typeof portable.cover === "object" &&
      typeof portable.cover.revisionId === "string" &&
      typeof portable.cover.fileIndex === "number"
    ) {
      merged.cover = {
        revisionId: portable.cover.revisionId,
        fileIndex: portable.cover.fileIndex,
      };
    }
    return merged;
  }
  private buildFullSnapshotFromDb(
    db: DatabaseSync,
    project: Project,
  ): { snapshot: ProjectSnapshot; cursor: ProjectSyncCursor } {
    const txProject = this.resolveProjectInTransaction(db, project);
    const revisions = rows<AssetRevision>(db, "revisions");
    const byAsset = new Map<string, AssetRevision[]>();
    for (const r of revisions) {
      const bucket = byAsset.get(r.assetId) || [];
      bucket.push(r);
      byAsset.set(r.assetId, bucket);
    }
    const { cursor } = this.buildSyncCursor(db, txProject);
    const tasks = this.tableExists(db, "tasks")
      ? rows<GenerationTask>(db, "tasks")
      : [];
    const snapshot: ProjectSnapshot = {
      project: txProject,
      assets: rows<Asset>(db, "assets").map((a) => ({
        ...a,
        revisions: (byAsset.get(a.id) || []).sort(
          (a, b) => b.number - a.number,
        ),
      })),
      canvases: rows<Canvas>(db, "canvases"),
      tasks,
      runs: overlayRunHeartbeats(
        db,
        rows<WorkflowRun>(db, "runs").map((r) => ensureRunDag(r)),
      ),
      reviews: rows<ReviewDecision>(db, "reviews"),
      exports: rows<ExportBundle>(db, "exports").map((b) => ({
        ...b,
        path: path.isAbsolute(b.path)
          ? b.path
          : path.join(txProject.root, b.path),
      })),
      sync: cursor,
    };
    return { snapshot, cursor };
  }
  snapshot(projectId: string): ProjectSnapshot {
    return this.inProjectRead(projectId, (db, project) => {
      db.exec("BEGIN");
      try {
        const { snapshot } = this.buildFullSnapshotFromDb(db, project);
        db.exec("COMMIT");
        return snapshot;
      } catch (e) {
        db.exec("ROLLBACK");
        throw e;
      }
    });
  }
  snapshotDelta(
    projectId: string,
    since: {
      changeSeq?: number;
      liveSeq?: number;
      syncEpoch?: string;
      projectMetaSeq?: number;
    } = {},
  ): SnapshotDeltaResponse {
    return this.inProjectRead(projectId, (db, project) => {
      db.exec("BEGIN");
      try {
        const txProject = this.resolveProjectInTransaction(db, project);
        const { cursor, uncommittedSeq, minDeltaSeq, minLiveSeq } =
          this.buildSyncCursor(db, txProject);
        const fullFallback = (reason: string): SnapshotDeltaResponse => {
          const { snapshot } = this.buildFullSnapshotFromDb(db, txProject);
          return {
            mode: "full",
            reason,
            cursor,
            projectMetaChanged: true,
            snapshot,
          };
        };

        // P1 #2: Require explicit valid changeSeq, liveSeq, and syncEpoch.
        if (
          !since.syncEpoch ||
          since.syncEpoch !== cursor.syncEpoch ||
          typeof since.changeSeq !== "number" ||
          !Number.isSafeInteger(since.changeSeq) ||
          since.changeSeq < 0 ||
          typeof since.liveSeq !== "number" ||
          !Number.isSafeInteger(since.liveSeq) ||
          since.liveSeq < 0 ||
          (since.projectMetaSeq !== undefined &&
            (typeof since.projectMetaSeq !== "number" ||
              !Number.isSafeInteger(since.projectMetaSeq) ||
              since.projectMetaSeq < 0))
        ) {
          const res = fullFallback("epoch_or_cursor_mismatch");
          db.exec("COMMIT");
          return res;
        }
        if (uncommittedSeq > 0) {
          const res = fullFallback("uncommitted_external_write");
          db.exec("COMMIT");
          return res;
        }
        if (
          !this.tableExists(db, "entity_changes") ||
          !this.tableExists(db, "change_commits") ||
          !this.tableExists(db, "live_commits")
        ) {
          const res = fullFallback("schema_upgrade_required");
          db.exec("COMMIT");
          return res;
        }
        const sinceLive = since.liveSeq;
        if (
          since.changeSeq > cursor.changeSeq ||
          since.changeSeq < minDeltaSeq ||
          sinceLive > cursor.liveSeq ||
          sinceLive < minLiveSeq
        ) {
          const res = fullFallback("cursor_out_of_range");
          db.exec("COMMIT");
          return res;
        }

        const projectMetaChanged =
          cursor.projectMetaSeq >
          (since.projectMetaSeq !== undefined
            ? since.projectMetaSeq
            : since.changeSeq);

        if (
          since.changeSeq === cursor.changeSeq &&
          sinceLive === cursor.liveSeq &&
          !projectMetaChanged
        ) {
          db.exec("COMMIT");
          return {
            mode: "noop",
            cursor,
            projectMetaChanged: false,
          };
        }

        const touched = {
          assets: new Set<string>(),
          canvases: new Set<string>(),
          tasks: new Set<string>(),
          runs: new Set<string>(),
          reviews: new Set<string>(),
          exports: new Set<string>(),
        };

        if (since.changeSeq < cursor.changeSeq) {
          // P1 #2: Verify EVERY intermediate change_seq in (since.changeSeq, cursor.changeSeq]
          // has a commit record AND its expected row count matches actual entity_changes rows!
          const commitSummary = db
            .prepare(
              "SELECT COUNT(*) AS commitCount, COALESCE(SUM(expected_rows), 0) AS totalExpected FROM change_commits WHERE change_seq > ? AND change_seq <= ?",
            )
            .get(since.changeSeq, cursor.changeSeq) as {
            commitCount: number;
            totalExpected: number;
          };
          const changeRows = db
            .prepare(
              "SELECT entity_type, entity_id FROM entity_changes WHERE change_seq > ? AND change_seq <= ?",
            )
            .all(since.changeSeq, cursor.changeSeq) as Array<{
            entity_type: string;
            entity_id: string;
          }>;
          const expectedCommitCount = cursor.changeSeq - since.changeSeq;
          if (
            Number(commitSummary.commitCount) !== expectedCommitCount ||
            Number(commitSummary.totalExpected) !== changeRows.length
          ) {
            const res = fullFallback("delta_log_incomplete");
            db.exec("COMMIT");
            return res;
          }
          for (const row of changeRows) {
            if (row.entity_type === "assets" || row.entity_type === "revisions") {
              touched.assets.add(row.entity_id);
            } else if (row.entity_type === "canvases") {
              touched.canvases.add(row.entity_id);
            } else if (row.entity_type === "tasks") {
              touched.tasks.add(row.entity_id);
            } else if (
              row.entity_type === "runs" ||
              row.entity_type === "heartbeat"
            ) {
              touched.runs.add(row.entity_id);
            } else if (row.entity_type === "reviews") {
              touched.reviews.add(row.entity_id);
            } else if (row.entity_type === "exports") {
              touched.exports.add(row.entity_id);
            }
          }
        }

        if (sinceLive < cursor.liveSeq) {
          if (!this.tableExists(db, "live_change_runs")) {
            const res = fullFallback("live_log_incomplete");
            db.exec("COMMIT");
            return res;
          }
          const liveSummary = db
            .prepare(
              "SELECT COUNT(*) AS commitCount, COALESCE(SUM(expected_rows), 0) AS totalExpected FROM live_commits WHERE live_seq > ? AND live_seq <= ?",
            )
            .get(sinceLive, cursor.liveSeq) as {
            commitCount: number;
            totalExpected: number;
          };
          const liveRows = db
            .prepare(
              "SELECT run_id FROM live_change_runs WHERE live_seq > ? AND live_seq <= ?",
            )
            .all(sinceLive, cursor.liveSeq) as Array<{ run_id: string }>;
          const expectedLiveCommits = cursor.liveSeq - sinceLive;
          if (
            Number(liveSummary.commitCount) !== expectedLiveCommits ||
            Number(liveSummary.totalExpected) !== liveRows.length
          ) {
            const res = fullFallback("live_log_incomplete");
            db.exec("COMMIT");
            return res;
          }
          for (const row of liveRows) {
            touched.runs.add(row.run_id);
          }
        }

        const loadEntities = <T extends { id: string }>(
          table: string,
          ids: Set<string>,
        ): { found: T[]; deleted: string[] } => {
          if (!ids.size) return { found: [], deleted: [] };
          if (!this.tableExists(db, table)) {
            return { found: [], deleted: [...ids] };
          }
          const idList = [...ids];
          const placeholders = idList.map(() => "?").join(",");
          const rowsList = db
            .prepare(
              `SELECT id, data FROM ${table} WHERE id IN (${placeholders}) ORDER BY rowid`,
            )
            .all(...idList) as Array<{ id: string; data: string }>;
          const foundMap = new Map(
            rowsList.map((r) => [r.id, JSON.parse(r.data) as T]),
          );
          const found: T[] = [];
          const deleted: string[] = [];
          for (const r of rowsList) {
            found.push(foundMap.get(r.id)!);
          }
          for (const id of idList) {
            if (!foundMap.has(id)) deleted.push(id);
          }
          return { found, deleted };
        };

        const assetDelta = loadEntities<Asset>("assets", touched.assets);
        let upsertedAssets = assetDelta.found;
        if (upsertedAssets.length) {
          const assetIds = upsertedAssets.map((a) => a.id);
          const placeholders = assetIds.map(() => "?").join(",");
          const revRows = db
            .prepare(
              `SELECT data FROM revisions WHERE json_extract(data, '$.assetId') IN (${placeholders})`,
            )
            .all(...assetIds) as Array<{ data: string }>;
          const byAsset = new Map<string, AssetRevision[]>();
          for (const row of revRows) {
            const rev = JSON.parse(row.data) as AssetRevision;
            const list = byAsset.get(rev.assetId) || [];
            list.push(rev);
            byAsset.set(rev.assetId, list);
          }
          upsertedAssets = upsertedAssets.map((a) => ({
            ...a,
            revisions: (byAsset.get(a.id) || []).sort(
              (x, y) => y.number - x.number,
            ),
          }));
        }

        const canvasDelta = loadEntities<Canvas>("canvases", touched.canvases);
        const taskDelta = loadEntities<GenerationTask>("tasks", touched.tasks);
        const runDelta = loadEntities<WorkflowRun>("runs", touched.runs);
        const upsertedRuns = overlayRunHeartbeats(
          db,
          runDelta.found.map((r) => ensureRunDag(r)),
        );
        const reviewDelta = loadEntities<ReviewDecision>(
          "reviews",
          touched.reviews,
        );
        const exportDelta = loadEntities<ExportBundle>(
          "exports",
          touched.exports,
        );
        const upsertedExports = exportDelta.found.map((b) => ({
          ...b,
          path: path.isAbsolute(b.path)
            ? b.path
            : path.join(txProject.root, b.path),
        }));

        db.exec("COMMIT");
        return {
          mode: "delta",
          cursor,
          projectMetaChanged,
          ...(projectMetaChanged ? { project: txProject } : {}),
          upserts: {
            assets: upsertedAssets,
            canvases: canvasDelta.found,
            tasks: taskDelta.found,
            runs: upsertedRuns,
            reviews: reviewDelta.found,
            exports: upsertedExports,
          },
          deletes: {
            assets: assetDelta.deleted,
            canvases: canvasDelta.deleted,
            tasks: taskDelta.deleted,
            runs: runDelta.deleted,
            reviews: reviewDelta.deleted,
            exports: exportDelta.deleted,
          },
        };
      } catch (e) {
        db.exec("ROLLBACK");
        throw e;
      }
    });
  }
  getProjectWorkDir(projectId: string): string {
    const project = get<Project>(this.registry, "projects", projectId);
    if (!existsSync(project.root)) fail("项目目录丢失，请重新定位目录", 409);
    if (!hasProjectStore(project.root))
      fail("项目数据库丢失，请重新定位原项目", 409);
    return safeDir(
      project.root,
      path.join(project.root, ".game-studio", "work"),
    );
  }
  private commitRevision(
    db: DatabaseSync,
    p: Project,
    assetId: string,
    revId: string,
    old: Asset | undefined,
    classified: Array<{
      name: string;
      kind: AssetKind;
    }>,
    recordFiles: AssetFile[],
    options: {
      name?: string;
      assetId?: string;
      parentRevisionIds?: string[];
      runId?: string;
      sourceRef?: string;
      generationBinding?: {
        taskId: string;
        expectedRevision: number;
        summary: string;
      };
      expectedLatestRevisionId?: string;
      canvasBinding?: {
        canvasId: string;
        nodeId: string;
        expectedRevision: number;
        position: { x: number; y: number };
      };
    },
  ): AssetRevision {
    const projectId = p.id;
    return transaction(db, () => {
      if (
        options.expectedLatestRevisionId &&
        old?.latestRevisionId !== options.expectedLatestRevisionId
      )
        fail("文档已有新版本，请重新打开后保存", 409);
      for (const parent of options.parentRevisionIds || [])
        get<AssetRevision>(db, "revisions", parent);
      if (old) {
        cas(get<Asset>(db, "assets", old.id).revision, old.revision);
      }
      const r: AssetRevision = {
        id: revId,
        assetId,
        projectId,
        number:
          (old
            ? get<AssetRevision>(db, "revisions", old.latestRevisionId).number
            : 0) + 1,
        files: recordFiles,
        parentRevisionIds: options.parentRevisionIds || [],
        createdByRunId: options.runId,
        provenance: { sourceRef: options.sourceRef || "用户导入" },
        createdAt: now(),
      };
      const a: Asset = {
        id: assetId,
        name: nameSchema.parse(
          options.name || old?.name || path.parse(classified[0].name).name,
        ),
        kind: classified.some((f) => f.kind === "model")
          ? "model"
          : classified[0].kind,
        tags: old?.tags || [],
        archived: false,
        revision: (old?.revision || 0) + 1,
        latestRevisionId: revId,
        createdAt: old?.createdAt || now(),
        revisions: [],
      };
      if (options.canvasBinding) {
        const b = options.canvasBinding;
        const c = get<Canvas>(db, "canvases", b.canvasId);
        cas(c.graphRevision, b.expectedRevision);
        const n = c.nodes.find((n) => n.id === b.nodeId);
        if (
          n &&
          (n.type !== "asset" ||
            n.data.assetId !== assetId ||
            n.data.revisionId !== options.expectedLatestRevisionId)
        )
          fail("文档节点已变化，请重新打开", 409);
        if (!n && old) fail("文档节点已移除", 409);
        if (n) n.data = { title: a.name, assetId, revisionId: revId };
        else
          c.nodes.push({
            id: b.nodeId,
            type: "asset",
            position: b.position,
            data: { title: a.name, assetId, revisionId: revId },
          });
        c.graphRevision++;
        c.updatedAt = now();
        put(db, "canvases", c);
      }
      if (options.generationBinding) {
        const b = options.generationBinding;
        this.bindGeneration(db, b.taskId, b.expectedRevision, r, b.summary);
      }
      put(db, "revisions", r);
      put(db, "assets", a);
      event(db, "asset.imported", { assetId, revisionId: revId });
      this.recordProjectCommit(db, p);
      return r;
    });
  }
  private getCommittedStudioPaths(db: DatabaseSync): Set<string> {
    const committed = new Set<string>();
    const revRows = db
      .prepare("SELECT data FROM revisions")
      .all() as Array<{ data: string }>;
    for (const row of revRows) {
      try {
        const rev = JSON.parse(row.data) as AssetRevision;
        for (const f of rev.files || []) {
          if (f.relativePath && f.relativePath.startsWith(".game-studio/")) {
            committed.add(f.relativePath);
          }
        }
      } catch {}
    }
    return committed;
  }
  private verifyDedupMatchLive(
    projectRoot: string,
    match: DedupMatch,
    expectedSha256: string,
    expectedSizeBytes: number,
    committedStudioPaths: ReadonlySet<string>,
  ): boolean {
    if (match.insideStudio && !committedStudioPaths.has(match.relativePath)) {
      return false;
    }
    const candidate = path.join(projectRoot, match.relativePath);
    const resolved = isWithinRoot(projectRoot, candidate);
    if (!resolved || resolved !== match.resolvedPath) return false;
    try {
      const liveId = statFileIdentity(resolved);
      if (Number(liveId.size) !== expectedSizeBytes) return false;
      if (sameFileIdentity(liveId, match.identity)) return true;
      // Identity changed (e.g. rewritten) — re-verify actual bytes before trusting
      const rehashed = streamHashFile(resolved, { failFn: fail });
      return (
        rehashed.sizeBytes === expectedSizeBytes &&
        rehashed.sha256 === expectedSha256
      );
    } catch {
      return false;
    }
  }
  importFiles(
    projectId: string,
    files: ImportFile[],
    options: {
      name?: string;
      assetId?: string;
      parentRevisionIds?: string[];
      runId?: string;
      sourceRef?: string;
      generationBinding?: {
        taskId: string;
        expectedRevision: number;
        summary: string;
      };
      expectedLatestRevisionId?: string;
      canvasBinding?: {
        canvasId: string;
        nodeId: string;
        expectedRevision: number;
        position: { x: number; y: number };
      };
    } = {},
  ): AssetRevision {
    if (!files.length || files.length > 12) fail("每次提交 1 至 12 个文件");
    if (files.reduce((n, f) => n + f.bytes.length, 0) > 200 * 1024 * 1024)
      fail("文件集超过 200 MB");
    const classified = files.map((f) => {
      if (f.bytes.length === 0) fail("不能导入空文件");
      const name = path.basename(f.name.replaceAll("\\", "/")).normalize("NFC");
      if (
        !name ||
        name.length > 220 ||
        name.startsWith(".") ||
        /[\x00-\x1f]/.test(name)
      )
        fail("文件名无效");
      return {
        ...f,
        name,
        sha256: createHash("sha256").update(f.bytes).digest("hex"),
        ...identify(name, f.bytes),
      };
    });
    if (
      new Set(classified.map((f) => f.name.toLowerCase())).size !== files.length
    )
      fail("文件集中有重复文件名");
    let stage = "";
    let target = "";
    let movedTarget = false;
    let dbCommitted = false;
    try {
      return this.inProject(
        projectId,
        (db, p) => {
          const old = options.assetId
            ? get<Asset>(db, "assets", options.assetId)
            : undefined;
          const assetId = old?.id || uid("a");
          const revId = uid("rev");
          const canReuseExisting = options.sourceRef !== "画布文档编辑";
          const committedStudioPaths = canReuseExisting
            ? this.getCommittedStudioPaths(db)
            : new Set<string>();
          const matchedEntries = canReuseExisting
            ? this.dedupIndex.matchBatch(
                p.root,
                classified.map((f) => ({
                  name: f.name,
                  sizeBytes: f.bytes.length,
                  sha256: f.sha256,
                })),
                {
                  isWithinRoot,
                  toRelativePath,
                  failFn: fail,
                  committedStudioPaths,
                  telemetry: this.ioTelemetry(),
                },
              )
            : classified.map(() => undefined);
          const verifiedRelPaths = matchedEntries.map((m, idx) =>
            m &&
            this.verifyDedupMatchLive(
              p.root,
              m,
              classified[idx].sha256,
              classified[idx].bytes.length,
              committedStudioPaths,
            )
              ? m.relativePath
              : undefined,
          );
          const needsWrite = verifiedRelPaths.some((m) => !m);
          const store = needsWrite
            ? safeDir(
                p.root,
                path.join(p.root, ".game-studio", "assets", assetId),
              )
            : "";
          stage = needsWrite
            ? safeDir(p.root, path.join(p.root, ".game-studio", "work", revId))
            : "";
          target = needsWrite ? path.join(store, revId) : "";
          const recordFiles: AssetFile[] = classified.map((f, index) => {
            const existingRel = verifiedRelPaths[index];
            if (existingRel) {
              return {
                name: f.name,
                relativePath: existingRel,
                sizeBytes: f.bytes.length,
                sha256: f.sha256,
                mime: f.mime,
                role: f.role,
              };
            }
            writeFileSync(path.join(stage, f.name), f.bytes, { flag: "wx" });
            return {
              name: f.name,
              relativePath: path
                .relative(p.root, path.join(target, f.name))
                .replaceAll("\\", "/"),
              sizeBytes: f.bytes.length,
              sha256: f.sha256,
              mime: f.mime,
              role: f.role,
            };
          });
          if (needsWrite) {
            renameSync(stage, target);
            movedTarget = true;
          }
          const rev = this.commitRevision(
            db,
            p,
            assetId,
            revId,
            old,
            classified,
            recordFiles,
            options,
          );
          dbCommitted = true;
          return rev;
        },
        {
          onCommitted: () => {
            dbCommitted = true;
          },
        },
      );
    } catch (e) {
      if (stage) {
        try {
          rmSync(stage, { recursive: true, force: true });
        } catch {}
      }
      if (!dbCommitted && movedTarget && target) {
        try {
          rmSync(target, { recursive: true, force: true });
        } catch {}
      }
      throw e;
    }
  }
  importStagedFiles(
    projectId: string,
    stagedFiles: StagedImportFile[],
    options: Parameters<StudioCore["importFiles"]>[2] = {},
  ): AssetRevision {
    if (!stagedFiles.length || stagedFiles.length > MAX_IMPORT_FILES)
      fail("每次提交 1 至 12 个文件");
    let totalBytes = 0;
    const classified = stagedFiles.map((f) => {
      if (!existsSync(f.tempPath)) fail("上传暂存文件丢失，请重试", 400);
      // P1 #6: Always stream-verify staged .part file SHA-256 & identity before committing (both same-volume & cross-volume).
      const verified = streamHashFile(f.tempPath, { failFn: fail });
      if (verified.sizeBytes === 0) fail("不能导入空文件");
      if (verified.sizeBytes !== f.sizeBytes)
        fail("上传暂存文件长度不一致，请重试", 409, "UPLOAD_STAGED_TAMPERED");
      if (f.sha256 && verified.sha256 !== f.sha256)
        fail("上传暂存文件摘要校验失败，请重新上传", 409, "UPLOAD_STAGED_TAMPERED");
      totalBytes += verified.sizeBytes;
      if (totalBytes > MAX_IMPORT_COLLECTION_BYTES)
        fail("文件集超过 200 MB");
      const name = path.basename(f.name.replaceAll("\\", "/")).normalize("NFC");
      if (
        !name ||
        name.length > 220 ||
        name.startsWith(".") ||
        /[\x00-\x1f]/.test(name)
      )
        fail("文件名无效");
      const identified = identifyFilePath(
        name,
        f.tempPath,
        verified.sizeBytes,
        fail,
      );
      return {
        ...f,
        name,
        sizeBytes: verified.sizeBytes,
        sha256: verified.sha256,
        identity: verified.identity,
        ...identified,
      };
    });
    if (
      new Set(classified.map((f) => f.name.toLowerCase())).size !==
      classified.length
    )
      fail("文件集中有重复文件名");
    let stage = "";
    let target = "";
    let movedTarget = false;
    let dbCommitted = false;
    try {
      return this.inProject(
        projectId,
        (db, p) => {
          const old = options.assetId
            ? get<Asset>(db, "assets", options.assetId)
            : undefined;
          const assetId = old?.id || uid("a");
          const revId = uid("rev");
          const canReuseExisting = options.sourceRef !== "画布文档编辑";
          const committedStudioPaths = canReuseExisting
            ? this.getCommittedStudioPaths(db)
            : new Set<string>();
          const matchedEntries = canReuseExisting
            ? this.dedupIndex.matchBatch(
                p.root,
                classified.map((f) => ({
                  name: f.name,
                  sizeBytes: f.sizeBytes,
                  sha256: f.sha256,
                })),
                {
                  isWithinRoot,
                  toRelativePath,
                  failFn: fail,
                  committedStudioPaths,
                  telemetry: this.ioTelemetry(),
                },
              )
            : classified.map(() => undefined);
          const verifiedRelPaths = matchedEntries.map((m, idx) =>
            m &&
            this.verifyDedupMatchLive(
              p.root,
              m,
              classified[idx].sha256,
              classified[idx].sizeBytes,
              committedStudioPaths,
            )
              ? m.relativePath
              : undefined,
          );
          const needsWrite = verifiedRelPaths.some((m) => !m);
          const store = needsWrite
            ? safeDir(
                p.root,
                path.join(p.root, ".game-studio", "assets", assetId),
              )
            : "";
          stage = needsWrite
            ? safeDir(p.root, path.join(p.root, ".game-studio", "work", revId))
            : "";
          target = needsWrite ? path.join(store, revId) : "";
          const recordFiles: AssetFile[] = classified.map((f, index) => {
            const existingRel = verifiedRelPaths[index];
            if (existingRel) {
              return {
                name: f.name,
                relativePath: existingRel,
                sizeBytes: f.sizeBytes,
                sha256: f.sha256,
                mime: f.mime,
                role: f.role,
              };
            }
            const destFile = path.join(stage, f.name);
            // Re-verify .part identity immediately before moving so no last-moment tamper slips through.
            if (!sameFileIdentity(statFileIdentity(f.tempPath), f.identity)) {
              fail(
                "上传暂存文件在提交前发生变化，请重新上传",
                409,
                "UPLOAD_STAGED_TAMPERED",
              );
            }
            try {
              renameSync(f.tempPath, destFile);
            } catch (err) {
              if ((err as NodeJS.ErrnoException)?.code === "EXDEV") {
                copyFileStreamingVerified(
                  f.tempPath,
                  destFile,
                  f.sha256,
                  f.sizeBytes,
                  fail,
                );
                try {
                  unlinkSync(f.tempPath);
                } catch {}
              } else {
                throw err;
              }
            }
            return {
              name: f.name,
              relativePath: path
                .relative(p.root, path.join(target, f.name))
                .replaceAll("\\", "/"),
              sizeBytes: f.sizeBytes,
              sha256: f.sha256,
              mime: f.mime,
              role: f.role,
            };
          });
          if (needsWrite) {
            renameSync(stage, target);
            movedTarget = true;
          }
          const rev = this.commitRevision(
            db,
            p,
            assetId,
            revId,
            old,
            classified,
            recordFiles,
            options,
          );
          dbCommitted = true;
          return rev;
        },
        {
          onCommitted: () => {
            dbCommitted = true;
          },
        },
      );
    } catch (e) {
      if (stage) {
        try {
          rmSync(stage, { recursive: true, force: true });
        } catch {}
      }
      if (!dbCommitted && movedTarget && target) {
        try {
          rmSync(target, { recursive: true, force: true });
        } catch {}
      }
      throw e;
    }
  }
  importPaths(
    projectId: string,
    fileRefs: string[],
    options: Parameters<StudioCore["importFiles"]>[2] & {
      allowExternalCopy?: boolean;
    } = {},
  ) {
    if (!fileRefs.length || fileRefs.length > MAX_IMPORT_FILES)
      fail("每次提交 1 至 12 个文件");
    let stage = "";
    let target = "";
    let movedTarget = false;
    let dbCommitted = false;
    try {
      return this.inProject(
        projectId,
        (db, p) => {
          // Phase 1: Resolve paths & enforce collection size limit BEFORE reading bytes.
          let totalSize = 0;
          const prechecked = fileRefs.map((file) => {
            const candidate = path.resolve(p.root, file);
            let source: string;
            let isExternal = false;
            if (options.allowExternalCopy && path.isAbsolute(file)) {
              if (!existsSync(candidate)) fail("文件不存在", 404);
              const inside = isWithinRoot(p.root, candidate);
              if (inside) {
                source = inside;
              } else {
                source = realpathSync(candidate);
                isExternal = true;
              }
            } else {
              source = within(p.root, candidate);
            }
            const st = statSync(source);
            if (!st.isFile() || st.size > MAX_IMPORT_COLLECTION_BYTES)
              fail("文件太大或不是普通文件");
            if (st.size === 0) fail("不能导入空文件");
            totalSize += st.size;
            if (totalSize > MAX_IMPORT_COLLECTION_BYTES)
              fail("文件集超过 200 MB");
            const name = path.basename(source).normalize("NFC");
            if (
              !name ||
              name.length > 220 ||
              name.startsWith(".") ||
              /[\x00-\x1f]/.test(name)
            )
              fail("文件名无效");
            return { source, isExternal, name, sizeBytes: st.size };
          });
          if (
            new Set(prechecked.map((f) => f.name.toLowerCase())).size !==
            prechecked.length
          )
            fail("文件集中有重复文件名");

          // Phase 2: Stream-hash and identify format without loading full files into RAM.
          const resolvedItems = prechecked.map((item) => {
            const hashed = streamHashFile(item.source, { failFn: fail });
            if (hashed.sizeBytes === 0) fail("不能导入空文件");
            const identified = identifyFilePath(
              item.name,
              item.source,
              hashed.sizeBytes,
              fail,
            );
            return {
              ...item,
              sizeBytes: hashed.sizeBytes,
              sha256: hashed.sha256,
              ...identified,
            };
          });

          const old = options.assetId
            ? get<Asset>(db, "assets", options.assetId)
            : undefined;
          const assetId = old?.id || uid("a");
          const revId = uid("rev");

          // Phase 3: Batch-once directory walk for all external files, strictly filtering uncommitted studio paths.
          const externalIndices: number[] = [];
          const externalBatch: Array<{
            name: string;
            sizeBytes: number;
            sha256: string;
          }> = [];
          resolvedItems.forEach((f, idx) => {
            if (f.isExternal) {
              externalIndices.push(idx);
              externalBatch.push({
                name: f.name,
                sizeBytes: f.sizeBytes,
                sha256: f.sha256,
              });
            }
          });
          const committedStudioPaths = externalBatch.length
            ? this.getCommittedStudioPaths(db)
            : new Set<string>();
          const externalMatches = externalBatch.length
            ? this.dedupIndex.matchBatch(p.root, externalBatch, {
                isWithinRoot,
                toRelativePath,
                failFn: fail,
                committedStudioPaths,
                telemetry: this.ioTelemetry(),
              })
            : [];
          const externalMatchByIdx = new Map<number, DedupMatch | undefined>();
          externalIndices.forEach((origIdx, k) => {
            externalMatchByIdx.set(origIdx, externalMatches[k]);
          });

          const externalStore = resolvedItems.map((f, idx) => {
            if (!f.isExternal) return toRelativePath(p.root, f.source);
            const m = externalMatchByIdx.get(idx);
            if (
              m &&
              this.verifyDedupMatchLive(
                p.root,
                m,
                f.sha256,
                f.sizeBytes,
                committedStudioPaths,
              )
            ) {
              return m.relativePath;
            }
            return undefined;
          });
          const needsWrite = externalStore.some((rel) => !rel);
          const store = needsWrite
            ? safeDir(
                p.root,
                path.join(p.root, ".game-studio", "assets", assetId),
              )
            : "";
          stage = needsWrite
            ? safeDir(p.root, path.join(p.root, ".game-studio", "work", revId))
            : "";
          target = needsWrite ? path.join(store, revId) : "";
          const recordFiles: AssetFile[] = resolvedItems.map((f, index) => {
            const existingRel = externalStore[index];
            if (existingRel) {
              return {
                name: f.name,
                relativePath: existingRel,
                sizeBytes: f.sizeBytes,
                sha256: f.sha256,
                mime: f.mime,
                role: f.role,
              };
            }
            copyFileStreamingVerified(
              f.source,
              path.join(stage, f.name),
              f.sha256,
              f.sizeBytes,
              fail,
            );
            return {
              name: f.name,
              relativePath: path
                .relative(p.root, path.join(target, f.name))
                .replaceAll("\\", "/"),
              sizeBytes: f.sizeBytes,
              sha256: f.sha256,
              mime: f.mime,
              role: f.role,
            };
          });
          if (needsWrite) {
            renameSync(stage, target);
            movedTarget = true;
          }
          const rev = this.commitRevision(
            db,
            p,
            assetId,
            revId,
            old,
            resolvedItems,
            recordFiles,
            {
              ...options,
              sourceRef:
                options.sourceRef ||
                recordFiles.map((f) => f.relativePath).join(", "),
            },
          );
          dbCommitted = true;
          return rev;
        },
        {
          onCommitted: () => {
            dbCommitted = true;
          },
        },
      );
    } catch (e) {
      if (stage) {
        try {
          rmSync(stage, { recursive: true, force: true });
        } catch {}
      }
      if (!dbCommitted && movedTarget && target) {
        try {
          rmSync(target, { recursive: true, force: true });
        } catch {}
      }
      throw e;
    }
  }
  /**
   * A1 Batch Commit Phase 1 (runs OUTSIDE SQLite write lock):
   * Stream-validates, deduplicates (single walk across entire batch, ONLY matching committed
   * studio files), and stages multiple asset revisions under a recoverable staging manifest.
   */
  prepareBatchImport(
    projectId: string,
    entries: BatchImportEntry[],
    ownerToken = uid("batch"),
  ): PreparedBatchImport {
    if (!entries.length) {
      fail("批量导入条目不能为空", 400);
    }
    const { project, oldAssets, committedStudioPaths } = this.inProjectRead(
      projectId,
      (db, p) => {
        const map = new Map<string, Asset>();
        for (const entry of entries) {
          if (entry.assetId && !map.has(entry.assetId)) {
            map.set(entry.assetId, get<Asset>(db, "assets", entry.assetId));
          }
        }
        const committed = this.getCommittedStudioPaths(db);
        return { project: p, oldAssets: map, committedStudioPaths: committed };
      },
    );

    const batchId = uid("batch");
    const workDir = safeDir(
      project.root,
      path.join(project.root, ".game-studio", "work"),
    );
    const batchDir = safeDir(project.root, path.join(workDir, batchId));
    const manifestPath = path.join(batchDir, "manifest.json");
    const movedTargets: string[] = [];
    const cleanup = () => {
      for (const moved of movedTargets) {
        try {
          rmSync(moved, { recursive: true, force: true });
        } catch {}
      }
      movedTargets.length = 0;
      try {
        rmSync(batchDir, { recursive: true, force: true });
      } catch {}
    };

    try {
      type ResolvedFileSpec = {
        name: string;
        sizeBytes: number;
        sha256: string;
        kind: AssetKind;
        mime: string;
        role: AssetFile["role"];
        sourcePath?: string;
        bytes?: Buffer;
        isExternal: boolean;
        insideRel?: string;
      };

      const entrySpecs: Array<{
        entry: BatchImportEntry;
        oldAsset?: Asset;
        assetId: string;
        revId: string;
        files: ResolvedFileSpec[];
      }> = [];

      const dedupRequests: Array<{
        entryIndex: number;
        fileIndex: number;
        name: string;
        sizeBytes: number;
        sha256: string;
      }> = [];

      for (let eIdx = 0; eIdx < entries.length; eIdx++) {
        const entry = entries[eIdx];
        const hasPaths = Boolean(entry.filePaths?.length);
        const hasBuffers = Boolean(entry.files?.length);
        if (hasPaths === hasBuffers) {
          fail("每个批量导入条目必须且只能提供 files 或 filePaths 之一", 400);
        }
        const resolvedFiles: ResolvedFileSpec[] = [];
        let entryTotal = 0;

        if (hasPaths) {
          const refs = entry.filePaths!;
          if (refs.length > MAX_IMPORT_FILES) fail("每次提交 1 至 12 个文件");
          for (let fIdx = 0; fIdx < refs.length; fIdx++) {
            const file = refs[fIdx];
            const candidate = path.resolve(project.root, file);
            let source: string;
            let isExternal = false;
            if (entry.allowExternalCopy && path.isAbsolute(file)) {
              if (!existsSync(candidate)) fail("文件不存在", 404);
              const inside = isWithinRoot(project.root, candidate);
              if (inside) {
                source = inside;
              } else {
                source = realpathSync(candidate);
                isExternal = true;
              }
            } else {
              source = within(project.root, candidate);
            }
            const st = statSync(source);
            if (!st.isFile() || st.size > MAX_IMPORT_COLLECTION_BYTES)
              fail("文件太大或不是普通文件");
            if (st.size === 0) fail("不能导入空文件");
            entryTotal += st.size;
            if (entryTotal > MAX_IMPORT_COLLECTION_BYTES)
              fail("文件集超过 200 MB");
            const rawName = entry.fileNames?.[fIdx] || path.basename(source);
            const name = path
              .basename(rawName.replaceAll("\\", "/"))
              .normalize("NFC");
            if (
              !name ||
              name.length > 220 ||
              name.startsWith(".") ||
              /[\x00-\x1f]/.test(name)
            )
              fail("文件名无效");
            const hashed = streamHashFile(source, { failFn: fail });
            const identified = identifyFilePath(
              name,
              source,
              hashed.sizeBytes,
              fail,
            );
            resolvedFiles.push({
              name,
              sizeBytes: hashed.sizeBytes,
              sha256: hashed.sha256,
              ...identified,
              sourcePath: source,
              isExternal,
              insideRel: isExternal
                ? undefined
                : toRelativePath(project.root, source),
            });
            if (isExternal) {
              dedupRequests.push({
                entryIndex: eIdx,
                fileIndex: fIdx,
                name,
                sizeBytes: hashed.sizeBytes,
                sha256: hashed.sha256,
              });
            }
          }
        } else {
          const files = entry.files!;
          if (files.length > MAX_IMPORT_FILES) fail("每次提交 1 至 12 个文件");
          for (let fIdx = 0; fIdx < files.length; fIdx++) {
            const f = files[fIdx];
            if (f.bytes.length === 0) fail("不能导入空文件");
            entryTotal += f.bytes.length;
            if (entryTotal > MAX_IMPORT_COLLECTION_BYTES)
              fail("文件集超过 200 MB");
            const name = path
              .basename(f.name.replaceAll("\\", "/"))
              .normalize("NFC");
            if (
              !name ||
              name.length > 220 ||
              name.startsWith(".") ||
              /[\x00-\x1f]/.test(name)
            )
              fail("文件名无效");
            const sha256 = createHash("sha256").update(f.bytes).digest("hex");
            const identified = identify(name, f.bytes);
            resolvedFiles.push({
              name,
              sizeBytes: f.bytes.length,
              sha256,
              ...identified,
              bytes: f.bytes,
              isExternal: true,
            });
            if (entry.sourceRef !== "画布文档编辑") {
              dedupRequests.push({
                entryIndex: eIdx,
                fileIndex: fIdx,
                name,
                sizeBytes: f.bytes.length,
                sha256,
              });
            }
          }
        }

        if (
          new Set(resolvedFiles.map((f) => f.name.toLowerCase())).size !==
          resolvedFiles.length
        )
          fail("文件集中有重复文件名");

        const oldAsset = entry.assetId
          ? oldAssets.get(entry.assetId)
          : undefined;
        const assetId = oldAsset?.id || uid("a");
        const revId = uid("rev");
        entrySpecs.push({
          entry,
          oldAsset,
          assetId,
          revId,
          files: resolvedFiles,
        });
      }

      // Single directory walk across ALL entries in this batch — strictly excluding uncommitted studio dirs!
      const dedupMatches = dedupRequests.length
        ? this.dedupIndex.matchBatch(
            project.root,
            dedupRequests.map((r) => ({
              name: r.name,
              sizeBytes: r.sizeBytes,
              sha256: r.sha256,
            })),
            {
              isWithinRoot,
              toRelativePath,
              failFn: fail,
              committedStudioPaths,
              telemetry: this.ioTelemetry(),
            },
          )
        : [];
      const dedupMap = new Map<string, DedupMatch | undefined>();
      dedupRequests.forEach((req, idx) => {
        dedupMap.set(`${req.entryIndex}:${req.fileIndex}`, dedupMatches[idx]);
      });

      const items: PreparedBatchImportItem[] = [];
      for (let eIdx = 0; eIdx < entrySpecs.length; eIdx++) {
        const spec = entrySpecs[eIdx];
        const matchedItems = spec.files.map((f, fIdx) => ({
          insideRel: f.insideRel,
          dedupMatch: f.insideRel
            ? undefined
            : dedupMap.get(`${eIdx}:${fIdx}`),
        }));
        const needsWrite = matchedItems.some(
          (m) => !m.insideRel && !m.dedupMatch,
        );
        const stagedDir = needsWrite
          ? safeDir(project.root, path.join(batchDir, spec.revId))
          : "";
        const targetDir = path.join(
          project.root,
          ".game-studio",
          "assets",
          spec.assetId,
          spec.revId,
        );

        const fileCommitSpecs: PreparedBatchImportItem["fileCommitSpecs"] = [];
        const recordFiles: AssetFile[] = spec.files.map((f, fIdx) => {
          const m = matchedItems[fIdx];
          const existingRel = m.insideRel ?? m.dedupMatch?.relativePath;
          if (existingRel) {
            fileCommitSpecs.push({
              name: f.name,
              sizeBytes: f.sizeBytes,
              sha256: f.sha256,
              mime: f.mime,
              role: f.role,
              dedupMatch: m.dedupMatch,
              insideRel: m.insideRel,
              sourcePath: f.sourcePath,
              bytes: f.bytes,
              stagedInBatch: false,
            });
            return {
              name: f.name,
              relativePath: existingRel,
              sizeBytes: f.sizeBytes,
              sha256: f.sha256,
              mime: f.mime,
              role: f.role,
            };
          }
          const destFile = path.join(stagedDir, f.name);
          if (f.sourcePath) {
            copyFileStreamingVerified(
              f.sourcePath,
              destFile,
              f.sha256,
              f.sizeBytes,
              fail,
            );
          } else {
            writeFileSync(destFile, f.bytes!, { flag: "wx" });
          }
          fileCommitSpecs.push({
            name: f.name,
            sizeBytes: f.sizeBytes,
            sha256: f.sha256,
            mime: f.mime,
            role: f.role,
            sourcePath: f.sourcePath,
            bytes: f.bytes,
            stagedInBatch: true,
          });
          return {
            name: f.name,
            relativePath: path
              .relative(project.root, path.join(targetDir, f.name))
              .replaceAll("\\", "/"),
            sizeBytes: f.sizeBytes,
            sha256: f.sha256,
            mime: f.mime,
            role: f.role,
          };
        });

        items.push({
          assetId: spec.assetId,
          revId: spec.revId,
          oldAsset: spec.oldAsset,
          classified: spec.files.map((f) => ({
            name: f.name,
            kind: f.kind,
            mime: f.mime,
            role: f.role,
            sizeBytes: f.sizeBytes,
            sha256: f.sha256,
          })),
          recordFiles,
          fileCommitSpecs,
          needsWrite,
          stagedDir,
          targetDir,
          options: {
            name: spec.entry.name,
            assetId: spec.entry.assetId,
            parentRevisionIds: spec.entry.parentRevisionIds,
            runId: spec.entry.runId,
            sourceRef:
              spec.entry.sourceRef ||
              recordFiles.map((f) => f.relativePath).join(", "),
          },
        });
      }

      // Write recoverable staging manifest linking staged files to this ownerToken/batchId
      writeFileSync(
        manifestPath,
        json({
          schemaVersion: 1,
          batchId,
          projectId,
          ownerToken,
          pid: process.pid,
          createdAt: now(),
          entries: items.map((item) => ({
            assetId: item.assetId,
            revId: item.revId,
            needsWrite: item.needsWrite,
            stagedDir: item.stagedDir,
            targetDir: item.targetDir,
            files: item.recordFiles.map((f) => ({
              name: f.name,
              relativePath: f.relativePath,
              sha256: f.sha256,
              sizeBytes: f.sizeBytes,
            })),
          })),
        }),
        { flag: "wx" },
      );

      return {
        batchId,
        projectId,
        projectRoot: project.root,
        ownerToken,
        batchDir,
        manifestPath,
        items,
        movedTargets,
        cleanup,
      };
    } catch (error) {
      cleanup();
      throw error;
    }
  }
  /**
   * A1 Batch Commit Phase 2 (runs INSIDE caller's single short SQLite write transaction):
   * Re-verifies every dedup match's ownership & file identity under write lock (falling back
   * to staging own copy if a matched file vanished or changed), atomically moves staged
   * directories into place, and registers all assets, revisions, and import events.
   */
  commitBatchImportInTransaction(
    db: DatabaseSync,
    p: Project,
    prepared: PreparedBatchImport,
  ): AssetRevision[] {
    if (prepared.projectId !== p.id) {
      fail("批量导入暂存清单项目不匹配", 409);
    }
    const committedStudioPaths = this.getCommittedStudioPaths(db);
    const revisions: AssetRevision[] = [];
    for (const item of prepared.items) {
      for (const parent of item.options.parentRevisionIds || []) {
        get<AssetRevision>(db, "revisions", parent);
      }
      const old = item.options.assetId
        ? get<Asset>(db, "assets", item.options.assetId)
        : undefined;
      if (old && item.oldAsset) {
        cas(old.revision, item.oldAsset.revision);
      }

      // P0 #2: Re-verify all dedup-matched files under the write lock before registering!
      let stagedDir = item.stagedDir;
      let needsWrite = item.needsWrite;
      const finalRecordFiles: AssetFile[] = [];
      for (let idx = 0; idx < item.fileCommitSpecs.length; idx++) {
        const spec = item.fileCommitSpecs[idx];
        const origRecord = item.recordFiles[idx];
        if (spec.stagedInBatch) {
          finalRecordFiles.push(origRecord);
          continue;
        }
        if (spec.insideRel) {
          const full = path.join(p.root, spec.insideRel);
          const resolved = isWithinRoot(p.root, full);
          if (!resolved || !existsSync(resolved)) {
            fail(`批量提交期间项目内源文件已消失：${spec.insideRel}`, 409);
          }
          finalRecordFiles.push(origRecord);
          continue;
        }
        if (
          spec.dedupMatch &&
          this.verifyDedupMatchLive(
            p.root,
            spec.dedupMatch,
            spec.sha256,
            spec.sizeBytes,
            committedStudioPaths,
          )
        ) {
          finalRecordFiles.push(origRecord);
          continue;
        }
        // Dedup target disappeared or changed between prepare & commit -> materialize own copy!
        if (!stagedDir) {
          stagedDir = safeDir(
            p.root,
            path.join(prepared.batchDir, item.revId),
          );
        }
        needsWrite = true;
        const destFile = path.join(stagedDir, spec.name);
        if (spec.bytes) {
          writeFileSync(destFile, spec.bytes, { flag: "wx" });
        } else if (spec.sourcePath && existsSync(spec.sourcePath)) {
          copyFileStreamingVerified(
            spec.sourcePath,
            destFile,
            spec.sha256,
            spec.sizeBytes,
            fail,
          );
        } else {
          fail(
            `查重复用目标在提交前已变化且无法回退拷贝：${spec.name}`,
            409,
            "DEDUP_TARGET_CHANGED",
          );
        }
        finalRecordFiles.push({
          name: spec.name,
          relativePath: path
            .relative(p.root, path.join(item.targetDir, spec.name))
            .replaceAll("\\", "/"),
          sizeBytes: spec.sizeBytes,
          sha256: spec.sha256,
          mime: spec.mime,
          role: spec.role,
        });
      }

      if (needsWrite) {
        const store = safeDir(
          p.root,
          path.join(p.root, ".game-studio", "assets", item.assetId),
        );
        const target = path.join(store, item.revId);
        renameSync(stagedDir, target);
        prepared.movedTargets.push(target);
      }
      const r: AssetRevision = {
        id: item.revId,
        assetId: item.assetId,
        projectId: p.id,
        number:
          (old
            ? get<AssetRevision>(db, "revisions", old.latestRevisionId).number
            : 0) + 1,
        files: finalRecordFiles,
        parentRevisionIds: item.options.parentRevisionIds || [],
        createdByRunId: item.options.runId,
        provenance: { sourceRef: item.options.sourceRef || "用户导入" },
        createdAt: now(),
      };
      const a: Asset = {
        id: item.assetId,
        name: nameSchema.parse(
          item.options.name ||
            old?.name ||
            path.parse(item.classified[0].name).name,
        ),
        kind: item.classified.some((f) => f.kind === "model")
          ? "model"
          : item.classified[0].kind,
        tags: old?.tags || [],
        archived: false,
        revision: (old?.revision || 0) + 1,
        latestRevisionId: item.revId,
        createdAt: old?.createdAt || now(),
        revisions: [],
      };
      put(db, "revisions", r);
      put(db, "assets", a);
      event(db, "asset.imported", { assetId: item.assetId, revisionId: item.revId });
      for (const f of finalRecordFiles) {
        if (f.relativePath.startsWith(".game-studio/")) {
          committedStudioPaths.add(f.relativePath);
        }
      }
      revisions.push(r);
    }
    return revisions;
  }
  /** Maintenance only: relocate stored bytes without creating or replacing versions. */
  relocateAssetFiles(projectId: string, input: unknown) {
    const entries = z
      .array(
        z.object({
          revisionId: idSchema,
          fileIndex: z.number().int().nonnegative(),
          from: z.string().startsWith(".game-studio/assets/"),
          to: z.string().startsWith("local-archive/"),
          sha256: z.string().regex(/^[a-f0-9]{64}$/),
          sizeBytes: z.number().int().positive(),
        }),
      )
      .min(1)
      .parse(input);
    let projectRoot = "";
    const result = this.inProjectTransaction(projectId, (db, project) => {
      projectRoot = project.root;
      const paths = new Map<string, (typeof entries)[number]>();
      const revisions = new Map<string, AssetRevision>();
      let changedFiles = 0;
      for (const entry of entries) {
        for (const relative of [entry.from, entry.to]) {
          if (
            path.posix.normalize(relative) !== relative ||
            relative.includes("\\")
          )
            fail("迁移路径必须是规范的项目相对路径");
        }
        const prior = paths.get(entry.from);
        if (prior && (prior.to !== entry.to || prior.sha256 !== entry.sha256))
          fail("同一源文件有冲突的迁移目标");
        paths.set(entry.from, entry);
        const revision =
          revisions.get(entry.revisionId) ||
          get<AssetRevision>(db, "revisions", entry.revisionId);
        revisions.set(revision.id, revision);
        const file = revision.files[entry.fileIndex];
        if (
          !file ||
          (file.relativePath !== entry.from &&
            file.relativePath !== entry.to) ||
          file.sha256 !== entry.sha256 ||
          file.sizeBytes !== entry.sizeBytes
        )
          fail("资源记录已变化，请重新生成迁移计划", 409);
        // Validate actual bytes, not refreshFileMetadata, which would accept edited history.
        const targets =
          file.relativePath === entry.to
            ? [entry.to]
            : [entry.from, entry.to];
        for (const relative of targets) {
          const resolved = within(project.root, path.join(project.root, relative));
          const hashed = streamHashFile(resolved, { failFn: fail });
          if (
            hashed.sizeBytes !== entry.sizeBytes ||
            hashed.sha256 !== entry.sha256
          )
            fail(`历史文件内容与迁移计划不符：${relative}`, 409);
        }
        if (file.relativePath !== entry.to) {
          file.relativePath = entry.to;
          changedFiles++;
        }
      }
      // Frozen workflow inputs also contain AssetFile descriptors. Plain strings,
      // sourceRef, notes and event history retain their original meaning.
      const changedRecords: Record<string, number> = {};
      for (const table of ["revisions", "runs", "tasks", "plans"]) {
        let count = 0;
        for (const record of rows<{ id: string }>(db, table)) {
          let changed = false;
          const visit = (value: any) => {
            if (!value || typeof value !== "object") return;
            const entry = paths.get(value.relativePath);
            if (
              entry &&
              typeof value.name === "string" &&
              typeof value.sha256 === "string" &&
              typeof value.sizeBytes === "number"
            ) {
              if (
                value.sha256 !== entry.sha256 ||
                value.sizeBytes !== entry.sizeBytes
              )
                fail("冻结输入与待迁移历史内容不一致", 409);
              value.relativePath = entry.to;
              changed = true;
            }
            for (const nested of Object.values(value)) visit(nested);
          };
          visit(record);
          if (changed) {
            put(db, table, record);
            count++;
          }
        }
        changedRecords[table] = count;
      }
      if (changedFiles)
        event(db, "asset.storage_relocated", {
          entries,
          changedFiles,
          changedRecords,
        });
      return { changedFiles, changedRecords };
    });
    this.inProjectRead(projectId, (db) => {
      for (const entry of entries) {
        const revision = get<AssetRevision>(db, "revisions", entry.revisionId);
        if (revision?.files[entry.fileIndex]?.relativePath !== entry.to)
          fail("迁移状态文件未同步", 500);
      }
    });
    return result;
  }
  listWorkspaceFiles(projectId: string) {
    return this.inProjectRead(projectId, (_db, p) => {
      const results: {
        relativePath: string;
        name: string;
        sizeBytes: number;
        kind: AssetKind;
      }[] = [];
      const walk = (dir: string) => {
        if (results.length >= 400) return;
        let entries;
        try {
          entries = readdirSync(dir, { withFileTypes: true });
        } catch {
          return;
        }
        for (const entry of entries) {
          if (results.length >= 400) break;
          if (entry.name.startsWith(".") || entry.name === "node_modules")
            continue;
          const full = path.join(dir, entry.name);
          const resolved = isWithinRoot(p.root, full);
          if (!resolved) continue;
          let st;
          try {
            st = statSync(resolved);
          } catch {
            continue;
          }
          if (st.isDirectory()) {
            walk(resolved);
          } else if (
            st.isFile() &&
            st.size > 0 &&
            st.size <= 200 * 1024 * 1024
          ) {
            const ext = path.extname(entry.name).toLowerCase();
            if (!supportedExtensions.has(ext)) continue;
            results.push({
              relativePath: toRelativePath(p.root, resolved),
              name: entry.name,
              sizeBytes: st.size,
              kind: extKind(ext),
            });
          }
        }
      };
      walk(p.root);
      return results.sort((a, b) =>
        a.relativePath.localeCompare(b.relativePath),
      );
    });
  }
  documentSave(input: unknown) {
    const a = z
      .object({
        projectId: idSchema,
        canvasId: idSchema,
        nodeId: idSchema.optional(),
        expectedRevision: z.number().int(),
        assetId: idSchema.optional(),
        expectedLatestRevisionId: idSchema.optional(),
        name: nameSchema,
        text: z.string().max(300000),
        position: position.default({ x: 100, y: 100 }),
      })
      .parse(input);
    if (a.assetId) {
      const asset = this.snapshot(a.projectId).assets.find(
        (x) => x.id === a.assetId,
      );
      if (!asset || asset.kind !== "document") fail("只能编辑文档资源");
      if (!a.expectedLatestRevisionId || !a.nodeId)
        fail("编辑文档需要指定原版本和节点");
    }
    return this.importFiles(
      a.projectId,
      [{ name: "document.md", bytes: Buffer.from(a.text || "\n") }],
      {
        name: a.name,
        assetId: a.assetId,
        expectedLatestRevisionId: a.expectedLatestRevisionId,
        parentRevisionIds: a.expectedLatestRevisionId
          ? [a.expectedLatestRevisionId]
          : [],
        sourceRef: "画布文档编辑",
        canvasBinding: {
          canvasId: a.canvasId,
          nodeId: a.nodeId || uid("n"),
          expectedRevision: a.expectedRevision,
          position: a.position,
        },
      },
    );
  }
  generationCreate(input: unknown): GenerationTask {
    const a = z
      .object({
        projectId: idSchema,
        canvasId: idSchema,
        expectedRevision: z.number().int(),
        kind: z.enum(["image", "video", "model", "animation", "audio"]),
        name: nameSchema,
        prompt: z.string().trim().min(1).max(30000),
        inputNodeIds: z.array(idSchema).max(20).default([]),
        position,
        idempotencyKey: idSchema,
        settings: z
          .object({
            aspectRatio: z.enum(["1:1", "16:9", "9:16", "4:3"]).optional(),
            duration: z.number().int().min(1).max(60).optional(),
            animation: z.string().max(100).optional(),
            transparent: z.boolean().optional(),
          })
          .default({}),
      })
      .parse(input);
    return this.inProjectTransaction(a.projectId, (db, p) => {
      const existing = rows<GenerationTask>(db, "tasks").find(
        (t) => t.idempotencyKey === a.idempotencyKey,
      );
      if (existing) {
        if (
          existing.canvasId !== a.canvasId ||
          existing.kind !== a.kind ||
          existing.prompt !== a.prompt ||
          existing.name !== a.name ||
          json(existing.settings) !== json(a.settings) ||
          json(existing.inputSnapshot.targetNodeIds) !== json(a.inputNodeIds)
        )
          fail("幂等键已用于另一组参数", 409);
        return existing;
      }
      const c = get<Canvas>(db, "canvases", a.canvasId);
      cas(c.graphRevision, a.expectedRevision);
      if (c.archived) fail("画布已归档");
      const inputSnapshot = this.freezeInputs(
        this.resolveInputs(c, a.inputNodeIds, inputAssets(db)),
        p,
        db,
      );
      if (
        a.kind === "animation" &&
        !inputSnapshot.items.some((i) => i.kind === "model")
      )
        fail("绑定动画需要一个 3D 模型参考");
      const t: GenerationTask = {
        id: uid("gen"),
        projectId: a.projectId,
        canvasId: a.canvasId,
        nodeId: uid("n"),
        kind: a.kind,
        name: a.name,
        prompt: a.prompt,
        settings: a.settings,
        inputSnapshot,
        status: "draft",
        revision: 0,
        idempotencyKey: a.idempotencyKey,
        createdAt: now(),
        updatedAt: now(),
      };
      c.nodes.push({
        id: t.nodeId,
        type: "generation",
        position: a.position,
        data: { title: t.name, taskId: t.id },
      });
      for (const source of a.inputNodeIds)
        c.edges.push({
          id: uid("e"),
          source,
          target: t.nodeId,
          kind: "reference",
        });
      c.graphRevision++;
      c.updatedAt = now();
      put(db, "canvases", c);
      put(db, "tasks", t);
      event(db, "generation.created", { taskId: t.id });
      return t;
    });
  }
  generationGet(projectId: string, taskId: string) {
    return this.inProjectRead(projectId, (db, p) => {
      const task = get<GenerationTask>(db, "tasks", taskId);
      const referenceFiles = task.inputSnapshot.items.flatMap((i) =>
        (i.files || []).map((f) => ({
          ...f,
          fileRef: path.join(p.root, f.relativePath),
        })),
      );
      return { task, projectRoot: p.root, referenceFiles };
    });
  }
  listRunningTasks(projectId: string): {
    project: Project;
    tasks: GenerationTask[];
  } {
    return this.inProjectRead(projectId, (db, project) => {
      if (!this.tableExists(db, "tasks")) {
        return { project, tasks: [] };
      }
      const tasks = (
        db
          .prepare(
            "SELECT data FROM tasks WHERE json_extract(data, '$.status') = 'running'",
          )
          .all() as Array<{ data: string }>
      ).map((row) => JSON.parse(row.data) as GenerationTask);
      return { project, tasks };
    });
  }
  generationUpdate(
    projectId: string,
    taskId: string,
    expectedRevision: number,
    changes: Partial<GenerationTask>,
    allowed: GenerationTask["status"][],
  ) {
    return this.inProjectTransaction(projectId, (db) => {
      const t = get<GenerationTask>(db, "tasks", taskId);
      cas(t.revision, expectedRevision);
      if (!allowed.includes(t.status))
        fail(`当前任务状态不允许此操作：${t.status}`, 409);
      Object.assign(t, changes);
      t.revision++;
      t.updatedAt = now();
      put(db, "tasks", t);
      event(db, "generation.updated", { taskId, status: t.status });
      return t;
    });
  }
  generationComplete(
    projectId: string,
    taskId: string,
    expectedRevision: number,
    fileRefs: string[],
    summary: string,
  ) {
    const { task } = this.generationGet(projectId, taskId);
    cas(task.revision, expectedRevision);
    if (task.status !== "running") fail("任务未在执行", 409);
    const files = this.inProjectRead(projectId, (_db, p) =>
      fileRefs.map((ref) => {
        const file = within(p.root, path.resolve(p.root, ref));
        if (!statSync(file).isFile() || statSync(file).size > 200 * 1024 * 1024)
          fail("产物文件无效");
        const bytes = readFileSync(file),
          name = path.basename(file);
        return { name, bytes, kind: identify(name, bytes).kind };
      }),
    );
    const target = task.kind === "animation" ? "model" : task.kind;
    if (!files.some((f) => f.kind === target)) fail("产物类型与生成任务不匹配");
    if (task.kind === "animation") {
      const f = files.find((f) => f.name.endsWith(".glb"));
      if (!f) fail("动画产物需要 GLB");
      const data = JSON.parse(
        f.bytes.toString("utf8", 20, 20 + f.bytes.readUInt32LE(12)).trim(),
      );
      if (!data.animations?.length || !data.skins?.length)
        fail("动画产物必须包含骨架和动画片段");
    }
    this.importPaths(projectId, fileRefs, {
      name: task.name,
      parentRevisionIds: task.inputSnapshot.revisionIds,
      sourceRef: `Codex 生成任务 ${task.id}`,
      generationBinding: { taskId, expectedRevision, summary },
    });
    return this.generationGet(projectId, taskId).task;
  }
  private bindGeneration(
    db: DatabaseSync,
    taskId: string,
    expectedRevision: number,
    revision: AssetRevision,
    summary: string,
  ) {
    const t = get<GenerationTask>(db, "tasks", taskId);
    cas(t.revision, expectedRevision);
    if (!["running", "failed", "interrupted", "draft"].includes(t.status))
      fail("任务已结束", 409);
    const c = get<Canvas>(db, "canvases", t.canvasId),
      n = c.nodes.find((n) => n.id === t.nodeId);
    if (n?.type === "generation" && n.data.taskId === taskId) {
      n.type = "asset";
      n.data = {
        title: t.name,
        assetId: revision.assetId,
        revisionId: revision.id,
        taskId,
      };
      c.graphRevision++;
      c.updatedAt = now();
      put(db, "canvases", c);
    }
    t.status = "succeeded";
    t.outputRevisionId = revision.id;
    t.summary = summary;
    t.error = undefined;
    t.revision++;
    t.updatedAt = now();
    put(db, "tasks", t);
    event(db, "generation.completed", { taskId, revisionId: revision.id });
    return t;
  }
  generationAdopt(input: {
    projectId: string;
    taskId: string;
    expectedRevision: number;
    revisionId: string;
  }) {
    const { task } = this.generationGet(input.projectId, input.taskId);
    const asset = this.snapshot(input.projectId).assets.find((a) =>
      a.revisions.some((r) => r.id === input.revisionId),
    );
    if (
      !asset ||
      asset.kind !== (task.kind === "animation" ? "model" : task.kind)
    )
      fail("产物类型与任务不匹配");
    let revision = asset.revisions.find((r) => r.id === input.revisionId)!;
    for (let i = 0; i < revision.files.length; i++) {
      this.assetFile(input.projectId, revision.id, i);
    }
    revision = this.snapshot(input.projectId)
      .assets.find((a) => a.id === asset.id)!
      .revisions.find((r) => r.id === input.revisionId)!;
    if (task.kind === "animation") {
      const i = revision.files.findIndex((f) => f.mime === "model/gltf-binary");
      if (i < 0) fail("动画产物需要 GLB");
      const bytes = readFileSync(
        this.assetFile(input.projectId, revision.id, i).file,
      );
      const data = JSON.parse(
        bytes.toString("utf8", 20, 20 + bytes.readUInt32LE(12)).trim(),
      );
      if (!data.animations?.length || !data.skins?.length)
        fail("动画产物必须包含骨架和动画片段");
    }
    return this.inProjectTransaction(input.projectId, (db) =>
      this.bindGeneration(
        db,
        input.taskId,
        input.expectedRevision,
        revision,
        "采用已导入的真实产物",
      ),
    );
  }
  assetManage(input: unknown) {
    const a = z
      .object({
        projectId: idSchema,
        assetId: idSchema,
        expectedRevision: z.number().int(),
        name: nameSchema.optional(),
        tags: z.array(z.string().max(40)).max(30).optional(),
        archived: z.boolean().optional(),
      })
      .parse(input);
    return this.inProjectTransaction(a.projectId, (db) => {
      const asset = get<Asset>(db, "assets", a.assetId);
      cas(asset.revision, a.expectedRevision);
      if (a.name) asset.name = a.name;
      if (a.tags) asset.tags = a.tags;
      if (a.archived !== undefined) asset.archived = a.archived;
      asset.revision++;
      put(db, "assets", asset);
      return asset;
    });
  }
  canvasManage(input: unknown) {
    const a = z
      .object({
        projectId: idSchema,
        action: z.enum(["create", "update", "duplicate"]),
        canvasId: idSchema.optional(),
        name: nameSchema.optional(),
        archived: z.boolean().optional(),
        expectedRevision: z.number().int().optional(),
      })
      .parse(input);
    return this.inProjectTransaction(a.projectId, (db) => {
      if (a.action === "create")
        return this.createCanvas(db, nameSchema.parse(a.name));
      const c = get<Canvas>(db, "canvases", idSchema.parse(a.canvasId));
        if (a.action === "duplicate") {
          const copy = {
            ...c,
            id: uid("c"),
            name: a.name || `${c.name} 副本`,
            instances: [],
            nodes: c.nodes
              .filter((n) => n.type !== "workflow" && n.type !== "generation")
              .map((n) => ({ ...n, id: uid("n") })),
            edges: [],
            graphRevision: 0,
            layoutRevision: 0,
            updatedAt: now(),
          };
          put(db, "canvases", copy);
          return copy;
        }
        cas(c.graphRevision, z.number().int().parse(a.expectedRevision));
        if (a.name) c.name = a.name;
        if (a.archived !== undefined) c.archived = a.archived;
        c.graphRevision++;
        c.updatedAt = now();
      put(db, "canvases", c);
      return c;
    });
  }
  canvasPatch(input: unknown) {
    const a = z
      .object({
        projectId: idSchema,
        canvasId: idSchema,
        target: z.enum(["graph", "layout"]),
        expectedRevision: z.number().int().nonnegative(),
        ops: z.array(z.unknown()).max(1000),
      })
      .parse(input);
    return this.inProjectTransaction(a.projectId, (db) => {
      const c = get<Canvas>(db, "canvases", a.canvasId);
      cas(
        a.target === "graph" ? c.graphRevision : c.layoutRevision,
          a.expectedRevision,
        );
        for (const raw of a.ops) {
          const op = z.object({ op: z.string() }).passthrough().parse(raw);
          if (a.target === "layout") {
            if (op.op === "move") {
              const v = z.object({ id: idSchema, position }).parse(raw);
              const n = c.nodes.find((n) => n.id === v.id);
              if (!n) fail("节点不存在", 409);
              n!.position = v.position;
            } else if (op.op === "resize") {
              const v = z
                .object({
                  id: idSchema,
                  width: nodeWidth.nullable(),
                  height: nodeHeight.nullable(),
                })
                .refine((v) => (v.width === null) === (v.height === null), {
                  message: "宽高必须同时设置或恢复默认",
                })
                .parse(raw);
              const n = c.nodes.find((n) => n.id === v.id);
              if (!n) fail("节点不存在", 409);
              if (v.width === null || v.height === null) {
                delete n!.width;
                delete n!.height;
              } else {
                n!.width = v.width;
                n!.height = v.height;
              }
            } else if (op.op === "viewport")
              c.viewport = z
                .object({
                  x: z.number().finite(),
                  y: z.number().finite(),
                  zoom: z.number().min(0.1).max(4),
                })
                .parse(op.viewport);
            else fail("布局操作仅支持 move、resize 和 viewport");
          } else {
            if (op.op === "add") {
              const n = nodeSchema.parse(op.node) as StudioNode;
              if (c.nodes.some((x) => x.id === n.id)) fail("节点身份重复");
              if (n.type === "generation")
                fail("请使用 generation_create 创建生成任务");
              if (n.type === "workflow")
                fail("请使用 instantiate 操作创建制作分组");
              if (n.type === "asset") {
                const r = get<AssetRevision>(
                  db,
                  "revisions",
                  idSchema.parse(n.data.revisionId),
                );
                if (r.assetId !== n.data.assetId) fail("资源与版本不匹配");
              }
              c.nodes.push(n);
            } else if (op.op === "remove") {
              const id = idSchema.parse(op.id);
              if (c.nodes.find((n) => n.id === id)?.type === "workflow")
                fail("制作分组请保留以追溯运行历史");
              c.nodes = c.nodes.filter((n) => n.id !== id);
              c.edges = c.edges.filter(
                (e) => e.source !== id && e.target !== id,
              );
            } else if (op.op === "note") {
              const v = z
                .object({
                  id: idSchema,
                  title: nameSchema.optional(),
                  text: z.string().max(30000).optional(),
                })
                .refine((v) => v.title !== undefined || v.text !== undefined, {
                  message: "请提供便签名称或内容",
                })
                .parse(op);
              const n = c.nodes.find((n) => n.id === v.id && n.type === "note");
              if (!n) fail("便签不存在");
              if (v.title !== undefined) n!.data.title = v.title;
              if (v.text !== undefined) n!.data.text = v.text;
            } else if (op.op === "connect") {
              const e = edgeSchema.parse(op.edge);
              const error = canvasConnectionError(c, e.source, e.target);
              if (error) fail(error);
              if (c.edges.some((x) => x.id === e.id)) fail("连线重复");
              c.edges.push(e);
            } else if (op.op === "disconnect")
              c.edges = c.edges.filter((e) => e.id !== idSchema.parse(op.id));
            else if (op.op === "instantiate") {
              const inputNodeIds = z
                .array(idSchema)
                .max(20)
                .parse(op.inputNodeIds || []);
              const inputRevisionIds = z
                .array(idSchema)
                .max(20)
                .parse(op.inputRevisionIds || []);
              if (!inputNodeIds.length && !inputRevisionIds.length)
                fail("请指定制作输入节点或资产版本");
              for (const id of inputRevisionIds)
                get<AssetRevision>(db, "revisions", id);
              for (const id of inputNodeIds)
                if (!c.nodes.some((n) => n.id === id && n.type !== "workflow"))
                  fail("制作输入节点不存在或类型无效");
              const sources = [
                ...new Set([
                  ...inputNodeIds,
                  ...inputRevisionIds.flatMap((id) => {
                    const n = c.nodes.find(
                      (n) => n.type === "asset" && n.data.revisionId === id,
                    );
                    return n ? [n.id] : [];
                  }),
                ]),
              ];
              const requestedTemplateId =
                op.templateId !== undefined
                  ? templateIdSchema.parse(op.templateId)
                  : undefined;
              const resolvedTemplate = getWorkflowTemplate(
                requestedTemplateId || defaultTemplate.id,
              );
              const workflowTitle =
                resolvedTemplate.id === "monster_vnext"
                  ? "怪物绑定与动作"
                  : "角色制作";
              const inst: WorkflowInstance = {
                id: uid("wf"),
                name: workflowTitle,
                ...(requestedTemplateId
                  ? { templateId: requestedTemplateId }
                  : {}),
                templateVersion: resolvedTemplate.version,
                inputRevisionIds: inputRevisionIds.filter(
                  (id) =>
                    !sources.some(
                      (source) =>
                        c.nodes.find((n) => n.id === source)?.data
                          .revisionId === id,
                    ),
                ),
              };
              c.instances.push(inst);
              const nodeId = uid("n");
              c.nodes.push({
                id: nodeId,
                type: "workflow",
                position: position.parse(op.position),
                data: { title: workflowTitle, instanceId: inst.id },
              });
              for (const source of sources)
                c.edges.push({
                  id: uid("e"),
                  source,
                  target: nodeId,
                  kind: "reference",
                });
            } else fail("未知画布操作");
          }
        }
        if (a.target === "graph") c.graphRevision++;
        else c.layoutRevision++;
        c.updatedAt = now();
        put(db, "canvases", c);
      event(db, "canvas.patched", { canvasId: c.id, target: a.target });
      return c;
    });
  }
  private resolveInputs(c: Canvas, ids: string[], assets: Asset[]) {
    try {
      return resolveCanvasInputs(c, ids, assets);
    } catch (error) {
      fail(error instanceof Error ? error.message : String(error));
    }
  }
  private freezeInputs(
    snapshot: CanvasInputSnapshot,
    p: Project,
    db?: DatabaseSync,
  ) {
    const frozen = structuredClone(snapshot);
    for (const item of frozen.items) {
      const texts: string[] = [];
      const revRow =
        db && item.revisionId
          ? (db
              .prepare("SELECT data FROM revisions WHERE id=?")
              .get(item.revisionId) as { data: string } | undefined)
          : undefined;
      const revObj = revRow
        ? (JSON.parse(revRow.data) as AssetRevision)
        : undefined;
      let revChanged = false;
      for (const f of item.files || []) {
        const filename = path.join(p.root, f.relativePath);
        if (!existsSync(filename)) fail(`输入文件丢失：${f.name}`, 404);
        const resolved = within(p.root, filename);
        // P1 #4: Read SHA-256 and optional prompt text from the SAME open fd with identity verification.
        const captureText = item.role === "prompt" && f.mime === "text/plain";
        const hashed = streamHashAndOptionalText(resolved, {
          captureText,
          maxTextChars: 30000,
          failFn: fail,
          onBytesRead: this.stateHooks?.onVerifyBytesRead,
        });
        let effectiveMime = f.mime;
        let promptText = hashed.text;
        let promptTruncated = hashed.textTruncated;
        if (hashed.sha256 !== f.sha256 || hashed.sizeBytes !== f.sizeBytes) {
          if (hashed.sizeBytes === 0) fail("不能导入空文件");
          const identified = identifyFilePath(
            f.name,
            resolved,
            hashed.sizeBytes,
            fail,
          );
          if (!sameFileIdentity(statFileIdentity(resolved), hashed.identity)) {
            fail("输入文件在冻结校验期间发生变化，请重试", 409, "INPUT_CHANGED_DURING_FREEZE");
          }
          f.sha256 = hashed.sha256;
          f.sizeBytes = hashed.sizeBytes;
          f.mime = identified.mime;
          f.role = identified.role;
          effectiveMime = identified.mime;
          if (item.role === "prompt" && effectiveMime === "text/plain" && !captureText) {
            const reRead = streamHashAndOptionalText(resolved, {
              captureText: true,
              maxTextChars: 30000,
              failFn: fail,
            });
            if (!sameFileIdentity(reRead.identity, hashed.identity)) {
              fail("输入文件在冻结校验期间发生变化，请重试", 409, "INPUT_CHANGED_DURING_FREEZE");
            }
            promptText = reRead.text;
            promptTruncated = reRead.textTruncated;
          }
          if (revObj) {
            const target = revObj.files.find(
              (rf) => rf.relativePath === f.relativePath || rf.name === f.name,
            );
            if (target) {
              target.sha256 = hashed.sha256;
              target.sizeBytes = hashed.sizeBytes;
              target.mime = identified.mime;
              target.role = identified.role;
              revChanged = true;
            }
          }
        }
        if (item.role === "prompt" && effectiveMime === "text/plain") {
          texts.push(`### ${f.name}\n${promptText ?? ""}`);
          if (promptTruncated) item.textTruncated = true;
        }
      }
      if (db && revObj && revChanged) {
        put(db, "revisions", revObj);
      }
      if (item.type === "asset" && texts.length) item.text = texts.join("\n\n");
    }
    frozen.prompt = canvasInputPrompt(frozen.items);
    return frozen;
  }
  prepare(input: unknown) {
    const a = z
      .object({ projectId: idSchema, canvasId: idSchema, instanceId: idSchema })
      .parse(input);
    return this.inProjectTransaction(a.projectId, (db, p) => {
      const c = get<Canvas>(db, "canvases", a.canvasId);
      const i = c.instances.find((i) => i.id === a.instanceId);
      if (!i) fail("制作分组不存在");
        const node = c.nodes.find(
          (n) => n.type === "workflow" && n.data.instanceId === i!.id,
        );
        if (!node) fail("制作分组节点不存在");
        const inputSnapshot = this.freezeInputs(
          this.resolveInputs(c, [node.id], inputAssets(db)),
          p,
          db,
        );
        if (!inputSnapshot.items.length)
          fail("制作分组没有输入，请先连接素材或便签");
        const resolvedTemplateId = resolveWorkflowTemplateId(i);
        const resolvedTemplate = getWorkflowTemplate(resolvedTemplateId);
        const plan = {
          id: uid("plan"),
          ...a,
          graphRevision: c.graphRevision,
          inputRevisionIds: inputSnapshot.revisionIds,
          inputSnapshot,
          ...(i.templateId ? { templateId: resolvedTemplateId } : {}),
          templateVersion: resolvedTemplate.version,
          createdAt: now(),
          executionMode: "manual_import",
          providerAvailable: false,
          cost: {
            status: "not_applicable",
            estimate: null,
            reason: "当前路线使用 Codex 与人工导入，不提交模型服务请求。",
          },
        };
      put(db, "plans", plan);
      return plan;
    });
  }
  start(input: unknown) {
    const a = z
      .object({
        projectId: idSchema,
        planId: idSchema,
        expectedRevision: z.number().int(),
        idempotencyKey: z.string().min(8).max(160),
      })
      .parse(input);
    return this.inProjectTransaction(a.projectId, (db, p) => {
      const operationId = `start:${a.idempotencyKey}`;
      const prior = db
        .prepare("SELECT data FROM operations WHERE id=?")
          .get(operationId) as { data: string } | undefined;
        if (prior) {
          const op = JSON.parse(prior.data);
          if (op.planId !== a.planId) fail("幂等键已用于不同计划", 409);
          return get<WorkflowRun>(db, "runs", op.runId);
        }
        const plan = get<{
          id: string;
          canvasId: string;
          instanceId: string;
          templateId?: CharacterTemplateId;
          templateVersion?: string;
          graphRevision: number;
          inputRevisionIds: string[];
          inputSnapshot?: CanvasInputSnapshot;
        }>(db, "plans", a.planId);
        const c = get<Canvas>(db, "canvases", plan.canvasId);
        cas(c.graphRevision, a.expectedRevision);
        cas(c.graphRevision, plan.graphRevision);
        const inst = c.instances.find((item) => item.id === plan.instanceId);
        const node = c.nodes.find((n) => n.data.instanceId === plan.instanceId);
        if (!node) fail("制作分组节点不存在");
        const inputSnapshot = this.freezeInputs(
          plan.inputSnapshot ||
            this.resolveInputs(c, [node.id], inputAssets(db)),
          p,
          db,
        );
        if (
          rows<WorkflowRun>(db, "runs").some(
            (r) => r.instanceId === plan.instanceId && r.status === "active",
          )
        )
          fail("该制作分组已有活动运行，请继续已有运行", 409);
        const resolvedTemplateId = resolveWorkflowTemplateId({
          templateId: plan.templateId || inst?.templateId,
          templateVersion: plan.templateVersion || inst?.templateVersion,
        });
        const resolvedTemplate = getWorkflowTemplate(resolvedTemplateId);
        const firstImgItem = inputSnapshot.items.find(
          (i) => i.kind === "image",
        );
        const firstModelItem = inputSnapshot.items.find(
          (i) => i.kind === "model",
        );
        const run: WorkflowRun = ensureRunDag({
          id: uid("run"),
          projectId: a.projectId,
          canvasId: c.id,
          instanceId: plan.instanceId,
          templateId: resolvedTemplate.id,
          templateVersion: resolvedTemplate.version,
          graphRevision: c.graphRevision,
          inputRevisionIds: [...inputSnapshot.revisionIds],
          inputSnapshot,
          steps: resolvedTemplate.macroSteps.map((s, index) => ({
            ...s,
            status: index === 0 ? initialStepStatus(s.mode) : "pending",
            inputRevisionIds: index === 0 ? [...inputSnapshot.revisionIds] : [],
            outputRevisionIds: [],
            stale: false,
          })),
          dag: createInitialWorkflowDag(
            resolvedTemplate.id,
            inputSnapshot.revisionIds,
          ),
          dagState: createInitialWorkflowState(resolvedTemplate.id, {
            characterName:
              node.data.title ||
              firstModelItem?.title ||
              firstImgItem?.title ||
              (resolvedTemplate.id === "monster_vnext"
                ? "怪物制作"
                : "角色制作"),
            stylePrompt: inputSnapshot.prompt || "",
            initialImageRevisionId: firstImgItem?.revisionId,
            initialImagePath: firstImgItem?.files?.[0]?.relativePath,
            sourceModelRevisionId: firstModelItem?.revisionId,
            sourceModelRelativePath: firstModelItem?.files?.[0]?.relativePath,
          }),
          status: "active",
          revision: 0,
          createdAt: now(),
          updatedAt: now(),
          cost: {
            status: "not_applicable",
            estimate: null,
            reason: "人工导入路线；没有向模型服务发送请求",
          },
        });
        put(db, "runs", run);
        put(db, "operations", {
          id: operationId,
          runId: run.id,
          planId: a.planId,
        });
        event(db, "workflow.started", { runId: run.id });
        return run;
      });
  }
  private advance(run: WorkflowRun, index: number) {
    const next = run.steps[index + 1];
    if (next) {
      next.inputRevisionIds = [...run.steps[index].outputRevisionIds];
      next.status =
        next.mode === "review"
          ? "awaiting_review"
          : next.mode === "agent"
            ? "awaiting_agent"
            : "awaiting_manual";
    } else run.status = "succeeded";
    run.revision++;
    run.updatedAt = now();
  }
  submit(input: unknown) {
    const a = z
      .object({
        projectId: idSchema,
        runId: idSchema,
        stepKey: idSchema,
        revisionIds: z.array(idSchema).min(1).max(10),
        expectedRevision: z.number().int(),
      })
      .parse(input);
    return this.inProjectTransaction(a.projectId, (db) => {
      const r = get<WorkflowRun>(db, "runs", a.runId);
      cas(r.revision, a.expectedRevision);
      if (r.status !== "active") fail("此运行已结束");
        const index = r.steps.findIndex((s) => s.key === a.stepKey);
        const step = r.steps[index];
        if (
          !step ||
          !["awaiting_manual", "awaiting_agent"].includes(step.status) ||
          step.mode === "local"
        )
          fail("此阶段不能提交人工成果");
        const revs = a.revisionIds.map((id) =>
          get<AssetRevision>(db, "revisions", id),
        );
        const files = revs.flatMap((r) => r.files);
        if (step.key === "brief" && !files.some((f) => f.mime === "text/plain"))
          fail("角色目标阶段需要 Brief 文档");
        if (
          step.key === "reference" &&
          !files.some((f) => f.mime.startsWith("image/"))
        )
          fail("参考阶段需要图片");
        if (
          ["candidate", "assembly", "rig"].includes(step.key) &&
          !revs.every((r) => r.files.some((f) => f.role === "runtime"))
        )
          fail("每个模型候选都需要 GLB");
        if (
          ["assembly", "rig"].includes(step.key) &&
          !revs.every(
            (r) =>
              r.files.some((f) => f.name.endsWith(".blend")) &&
              r.files.some((f) => f.name.endsWith(".glb")),
          )
        )
          fail("请将同次制作的 Blend 与 GLB 作为同一个资源版本文件集导入");
        step.outputRevisionIds = a.revisionIds;
        step.status = "succeeded";
        step.stale = false;
        this.advance(r, index);
        ensureRunDag(r, true);
        put(db, "runs", r);
        event(db, "workflow.artifact_submitted", {
          runId: r.id,
          stepKey: step.key,
          revisionIds: a.revisionIds,
        });
        return r;
      });
  }
  decide(input: unknown) {
    const a = z
      .object({
        projectId: idSchema,
        runId: idSchema,
        stepKey: z.enum(["appearance", "deformation"]),
        revisionId: idSchema,
        expectedRevision: z.number().int(),
        decision: z.enum(["accept", "request_changes"]),
        comment: z.string().max(5000).default(""),
        actor: z.enum(["user", "delegated_agent"]).default("user"),
      })
      .parse(input);
    return this.inProjectTransaction(a.projectId, (db) => {
      const run = get<WorkflowRun>(db, "runs", a.runId);
      cas(run.revision, a.expectedRevision);
      if (run.status !== "active") fail("此运行已结束");
        const index = run.steps.findIndex((s) => s.key === a.stepKey);
        const s = run.steps[index];
        if (
          s.status !== "awaiting_review" ||
          !s.inputRevisionIds.includes(a.revisionId)
        )
          fail("审核输入已变化，请刷新候选", 409);
        if (a.decision === "request_changes" && !a.comment.trim())
          fail("返修需要具体描述");
        const d: ReviewDecision = {
          id: uid("review"),
          runId: run.id,
          stepKey: a.stepKey,
          inputRevisionIds: [...s.inputRevisionIds],
          outputRevisionIds: [a.revisionId],
          scope: a.stepKey === "appearance" ? "appearance" : "deformation",
          decision: a.decision,
          actor: a.actor,
          comment: a.comment,
          createdAt: now(),
        };
        put(db, "reviews", d);
        if (a.decision === "accept") {
          s.outputRevisionIds = [a.revisionId];
          s.status = "succeeded";
          s.stale = false;
          this.advance(run, index);
        } else {
          const prev = run.steps[index - 1];
          prev.status = "awaiting_manual";
          prev.stale = true;
          s.status = "pending";
          s.stale = true;
          run.revision++;
          run.updatedAt = now();
        }
        ensureRunDag(run, true);
        put(db, "runs", run);
        event(db, "workflow.reviewed", { reviewId: d.id, runId: run.id });
        return run;
      });
  }
  rerun(input: unknown) {
    const a = z
      .object({
        projectId: idSchema,
        runId: idSchema,
        fromStep: idSchema,
        expectedRevision: z.number().int(),
        inputRevisionIds: z.array(idSchema).min(1).optional(),
        idempotencyKey: z.string().min(8).max(160),
      })
      .parse(input);
    return this.inProjectTransaction(a.projectId, (db, p) => {
      const key = `rerun:${a.idempotencyKey}`;
      const prior = db
        .prepare("SELECT data FROM operations WHERE id=?")
          .get(key) as { data: string } | undefined;
        if (prior) {
          const op = JSON.parse(prior.data);
          if (
            op.parentRunId !== a.runId ||
            op.fromStep !== a.fromStep ||
            json(op.inputRevisionIds) !== json(a.inputRevisionIds)
          )
            fail("幂等键已用于不同返修请求", 409);
          return get<WorkflowRun>(db, "runs", op.runId);
        }
        const old = get<WorkflowRun>(db, "runs", a.runId);
        cas(old.revision, a.expectedRevision);
        const index = old.steps.findIndex((s) => s.key === a.fromStep);
        if (index < 0 || ["review", "local"].includes(old.steps[index].mode))
          fail("请选择产出阶段重新运行");
        if (
          old.steps
            .slice(0, index)
            .some((s) => s.status !== "succeeded" || s.stale)
        )
          fail("前置阶段尚未完成");
        if (a.inputRevisionIds)
          for (const id of a.inputRevisionIds)
            get<AssetRevision>(db, "revisions", id);
        const r: WorkflowRun = structuredClone(old);
        r.id = uid("run");
        r.parentRunId = old.id;
        r.revision = 0;
        r.status = "active";
        r.createdAt = r.updatedAt = now();
        for (let i = index; i < r.steps.length; i++) {
          r.steps[i].stale = true;
          r.steps[i].status =
            i === index
              ? r.steps[i].mode === "agent"
                ? "awaiting_agent"
                : "awaiting_manual"
              : "pending";
          r.steps[i].outputRevisionIds = [];
          if (i > index) r.steps[i].inputRevisionIds = [];
        }
        if (a.inputRevisionIds) {
          r.steps[index].inputRevisionIds = a.inputRevisionIds;
          if (index === 0) {
            r.inputRevisionIds = [...new Set(a.inputRevisionIds)];
            const c = get<Canvas>(db, "canvases", old.canvasId);
            // Preserve frozen notes; explicit rerun inputs replace the asset set.
            const replaced = this.resolveInputs(
              {
                ...c,
                nodes: [
                  {
                    id: "rerun-inputs",
                    type: "workflow",
                    position: { x: 0, y: 0 },
                    data: { title: "返修输入", instanceId: "rerun-inputs" },
                  },
                ],
                edges: [],
                instances: [
                  {
                    id: "rerun-inputs",
                    name: "返修输入",
                    ...(old.templateId ? { templateId: old.templateId } : {}),
                    templateVersion: old.templateVersion,
                    inputRevisionIds: r.inputRevisionIds,
                  },
                ],
              },
              ["rerun-inputs"],
              inputAssets(db),
            );
            replaced.graphRevision =
              old.inputSnapshot?.graphRevision ?? old.graphRevision;
            replaced.targetNodeIds = old.inputSnapshot?.targetNodeIds || [];
            replaced.items.unshift(
              ...(old.inputSnapshot?.items.filter((i) => i.type === "note") ||
                []),
            );
            r.inputSnapshot = this.freezeInputs(replaced, p, db);
          }
        }
        if (old.status === "active") {
          old.status = "cancelled";
          old.revision++;
          old.updatedAt = now();
          put(db, "runs", old);
        }
        ensureRunDag(r, true);
        put(db, "runs", r);
        put(db, "operations", {
          id: key,
          runId: r.id,
          parentRunId: a.runId,
          fromStep: a.fromStep,
          inputRevisionIds: a.inputRevisionIds,
        });
        event(db, "workflow.rerun", {
          parentRunId: old.id,
          runId: r.id,
          fromStep: a.fromStep,
        });
        return r;
      });
  }
  cancel(projectId: string, runId: string, expectedRevision: number) {
    return this.inProjectTransaction(projectId, (db) => {
      const r = get<WorkflowRun>(db, "runs", runId);
      cas(r.revision, expectedRevision);
      if (r.status === "active") {
        r.status = "cancelled";
        for (const s of r.steps)
          if (s.status !== "succeeded") s.status = "cancelled";
        if (r.dag) {
          for (const node of r.dag) {
            delete node.lease;
            if (node.status === "running") {
              node.status = "cancelled";
              node.updatedAt = now();
            }
          }
        }
        const hasHeartbeats = db
          .prepare(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='dag_node_heartbeats'",
          )
          .get();
        if (hasHeartbeats) {
          db.prepare("DELETE FROM dag_node_heartbeats WHERE run_id=?").run(
            runId,
          );
        }
        r.revision++;
        r.updatedAt = now();
        put(db, "runs", r);
      }
      return r;
    });
  }
  assetFileVerified(projectId: string, revisionId: string, index: number): {
    file: string;
    metadata: AssetFile;
    identity: FileIdentity;
    projectRoot: string;
  } {
    const inspected = this.inProjectRead(projectId, (db, p) => {
      const r = get<AssetRevision>(db, "revisions", revisionId);
      const { file, metadata, identity, changed } = this.inspectFileMetadata(
        p,
        r,
        index,
      );
      return {
        file,
        metadata: { ...metadata },
        identity,
        changed,
        projectRoot: p.root,
      };
    });
    if (!inspected.changed) {
      return {
        file: inspected.file,
        metadata: inspected.metadata,
        identity: inspected.identity,
        projectRoot: inspected.projectRoot,
      };
    }
    // P1 #5: Reuse the already-verified Phase 1 streaming hash if the file identity & revision
    // path did not change before acquiring the write lock, avoiding a second 200 MiB full read!
    return this.inProjectTransaction(projectId, (db, p) => {
      const r = get<AssetRevision>(db, "revisions", revisionId);
      const f = r.files[index];
      if (!f) fail("文件不存在", 404);
      const candidate = path.join(p.root, f.relativePath);
      const resolved = existsSync(candidate) ? within(p.root, candidate) : "";
      if (
        resolved &&
        resolved === inspected.file &&
        f.relativePath === inspected.metadata.relativePath &&
        f.name === inspected.metadata.name
      ) {
        try {
          const liveIdentity = statFileIdentity(resolved);
          if (sameFileIdentity(liveIdentity, inspected.identity)) {
            if (
              f.sha256 !== inspected.metadata.sha256 ||
              f.sizeBytes !== inspected.metadata.sizeBytes ||
              f.mime !== inspected.metadata.mime ||
              f.role !== inspected.metadata.role
            ) {
              f.sha256 = inspected.metadata.sha256;
              f.sizeBytes = inspected.metadata.sizeBytes;
              f.mime = inspected.metadata.mime;
              f.role = inspected.metadata.role;
              put(db, "revisions", r);
            }
            return {
              file: resolved,
              metadata: { ...f },
              identity: liveIdentity,
              projectRoot: p.root,
            };
          }
        } catch {}
      }
      const { file, metadata, identity } = this.refreshFileMetadata(
        db,
        p,
        r,
        index,
      );
      return { file, metadata, identity, projectRoot: p.root };
    });
  }
  assetFile(projectId: string, revisionId: string, index: number) {
    const { file, metadata } = this.assetFileVerified(
      projectId,
      revisionId,
      index,
    );
    return { file, metadata };
  }
  exportBundle(input: unknown) {
    const a = z
      .object({
        projectId: idSchema,
        revisionIds: z.array(idSchema).min(1).max(100),
        runId: idSchema.optional(),
        expectedRevision: z.number().int().optional(),
        idempotencyKey: z.string().min(8).max(160),
      })
      .parse(input);
    const key = `export:${a.idempotencyKey}`;

    const validateRunForExport = (
      db: DatabaseSync,
      run: WorkflowRun | undefined,
    ) => {
      const isMonsterRun = Boolean(
        run && resolveWorkflowTemplateId(run) === "monster_vnext",
      );
      const deliveryIndex = run
        ? (() => {
            const idx = run.steps.findIndex((s) => s.key === "delivery");
            return idx >= 0 ? idx : run.steps.length - 1;
          })()
        : -1;
      const runReviews = run
        ? rows<ReviewDecision>(db, "reviews").filter((d) => d.runId === run.id)
        : [];
      if (run) {
        cas(run.revision, z.number().int().parse(a.expectedRevision));
        const deliveryStep = run.steps[deliveryIndex];
        if (isMonsterRun) {
          const gateNode = run.dag?.find(
            (n) => n.key === "monster_delivery_gate",
          );
          const sortedReq = [...new Set(a.revisionIds)].sort();
          const expectedIds = [
            ...new Set(
              gateNode?.inputRevisionIds?.length
                ? gateNode.inputRevisionIds
                : deliveryStep?.inputRevisionIds || [],
            ),
          ].sort();
          if (
            !deliveryStep ||
            !gateNode ||
            (run.status !== "succeeded" && run.status !== "active")
          ) {
            fail("Monster vNext 交付运行状态无效，禁止导出", 409);
          }
          if (json(sortedReq) !== json(expectedIds) || sortedReq.length === 0) {
            fail(
              `导出版本必须与当前 Gate 2 交付版本完全一致（requested=${sortedReq.join(",") || "none"}, expected=${expectedIds.join(",") || "none"}）`,
              409,
            );
          }
          const matchingAccept = runReviews
            .slice()
            .reverse()
            .find(
              (r) =>
                r.stepKey === "delivery" &&
                r.scope === "final" &&
                r.decision === "accept" &&
                json([...new Set(r.inputRevisionIds)].sort()) === json(sortedReq),
            );
          if (
            gateNode.status !== "succeeded" ||
            gateNode.stale ||
            !matchingAccept
          ) {
            fail(
              "Monster vNext 正式导出前必须先通过 Gate 2 人工验收（禁止在 awaiting_review 未审批或版本变更后导出）",
              409,
            );
          }
        } else {
          const readyStatuses =
            deliveryStep?.mode === "review"
              ? ["awaiting_review", "awaiting_manual"]
              : ["awaiting_manual"];
          if (
            !deliveryStep ||
            run.status !== "active" ||
            !readyStatuses.includes(deliveryStep.status) ||
            json(a.revisionIds) !== json(deliveryStep.inputRevisionIds)
          )
            fail("导出版本必须与已审核的交接输入一致", 409);
        }
      }
      return { isMonsterRun, deliveryIndex, runReviews };
    };

    // Phase 1 (Read-only pre-check + outside write lock preparation):
    // Stream-verify all files, enforce Gate 2, and stage immutable manifest outside SQLite write lock.
    const prep = this.inProjectRead(a.projectId, (db, p) => {
      const prev = db
        .prepare("SELECT data FROM operations WHERE id=?")
        .get(key) as { data: string } | undefined;
      if (prev) {
        const op = JSON.parse(prev.data);
        if (
          json(op.revisionIds) !== json(a.revisionIds) ||
          op.runId !== a.runId
        )
          fail("幂等键已用于不同导出", 409);
        const existing = get<ExportBundle>(db, "exports", op.bundleId);
        return {
          existing: {
            ...existing,
            path: path.isAbsolute(existing.path)
              ? existing.path
              : path.join(p.root, existing.path),
          },
        };
      }
      const run = a.runId ? get<WorkflowRun>(db, "runs", a.runId) : undefined;
      const { isMonsterRun, runReviews } = validateRunForExport(db, run);
      const revisions = a.revisionIds.map((id) =>
        get<AssetRevision>(db, "revisions", id),
      );
      return {
        existing: undefined as ExportBundle | undefined,
        project: p,
        run,
        isMonsterRun,
        runReviews,
        revisions,
      };
    });
    if (prep.existing) return prep.existing;

    const p = prep.project!;
    const run = prep.run;
    const isMonsterRun = prep.isMonsterRun!;
    const runReviews = prep.runReviews!;
    const revisions = prep.revisions!;
    const id = uid("export");
    const base = safeDir(
      p.root,
      path.join(p.root, ".game-studio", "exports"),
    );
    const stage = safeDir(
      p.root,
      path.join(p.root, ".game-studio", "work", id),
    );
    const dest = path.join(base, id);
    let movedDest = false;
    let dbCommitted = false;
    try {
      const verifiedFiles: Array<{
        revisionId: string;
        index: number;
        file: string;
        identity: FileIdentity;
        metadata: AssetFile;
        changed: boolean;
      }> = [];
      const records = revisions.map((r) => ({
        ...r,
        files: r.files.map((_f, index) => {
          const res = this.inspectFileMetadata(p, r, index);
          verifiedFiles.push({
            revisionId: r.id,
            index,
            file: res.file,
            identity: res.identity,
            metadata: { ...res.metadata },
            changed: res.changed,
          });
          return { ...res.metadata, bundlePath: res.metadata.relativePath };
        }),
      }));

      if (isMonsterRun && run) {
        const monster = run.dagState?.monster;
        const bakedRevId = monster?.bakedGlbRevisionId;
        if (!bakedRevId || !a.revisionIds.includes(bakedRevId)) {
          fail(
            `Monster vNext 导出列表必须包含当前最新烘焙 GLB（expected=${bakedRevId || "missing"}）`,
            409,
          );
        }
        let checkedGlbCount = 0;
        for (const rev of revisions) {
          const hasAnyGlb = rev.files.some((f) =>
            f.name.toLowerCase().endsWith(".glb"),
          );
          if (!hasAnyGlb) continue;
          const picked = selectSingleGlbFileFromRevision(
            rev.files,
            `Monster 导出版本 ${rev.id}`,
          );
          if (picked.error || picked.index < 0) {
            fail(
              `Monster vNext Gate 2 硬阻断：${picked.error || "GLB 文件选择失败"}`,
              400,
            );
          }
          checkedGlbCount++;
          const verified = verifiedFiles.find(
            (v) => v.revisionId === rev.id && v.index === picked.index,
          );
          const glbPath =
            verified?.file ??
            this.inspectFileMetadata(p, rev, picked.index).file;
          const glbInfo = inspectGlbDeformableFile(glbPath);
          const gateErrors = validateMonsterGate10Summary(
            monster?.gate10Summary,
            {
              archetype: monster?.archetype,
              actualGlbSha256: glbInfo.sha256,
              hasDeformableGlbMesh: glbInfo.hasDeformableSkin,
              hasAnimationData: glbInfo.hasAnimationData,
              hasBakedGlbRevision: true,
            },
          );
          if (gateErrors.length > 0) {
            fail(
              `Monster vNext Gate 2 硬阻断（revision=${rev.id}）：${gateErrors.join("；")}`,
              400,
            );
          }
        }
        if (checkedGlbCount !== 1) {
          fail(
            `Monster vNext 正式导出要求恰好 1 份 GLB 文件（实际=${checkedGlbCount}）`,
            400,
          );
        }
      }

      const visual = run ? ("passed" as const) : ("not_verified" as const);
      const portableBundle: ExportBundle = {
        id,
        runId: run?.id,
        revisionIds: a.revisionIds,
        path: path.relative(p.root, dest).replaceAll("\\", "/"),
        createdAt: now(),
        validation: { technical: "passed", engine: "not_verified", visual },
      };
      const bundle: ExportBundle = {
        ...portableBundle,
        path: dest,
      };
      const manifestPath = path.join(stage, "manifest.json");
      writeFileSync(
        manifestPath,
        json({
          schemaVersion: 1,
          exportScope: run
            ? "accepted_workflow_delivery"
            : "raw_download_not_verified",
          bundle: portableBundle,
          projectId: p.id,
          engine: p.engine,
          technicalScope:
            "文件完整性与导入格式结构；未检查网格预算、骨架或 Blend 可编辑性",
          engineEvidence: [],
          visualScope: run
            ? "用户已记录变形审核；不是自动视觉或引擎测试"
            : "未记录视觉审核",
          assets: records,
          reviews: runReviews,
        }),
      );

      // Phase 2 (Short write transaction): re-verify idempotency, run CAS/Gate 2, and file identities.
      // Preserves baseline manifest-reference semantics (bundlePath -> relativePath) while ensuring
      // zero orphan exports/ directories on pre-COMMIT rollback via explicit onCommitted signal.
      return this.inProjectTransaction(
        a.projectId,
        (db, liveProject) => {
          const prev = db
            .prepare("SELECT data FROM operations WHERE id=?")
            .get(key) as { data: string } | undefined;
          if (prev) {
            const op = JSON.parse(prev.data);
            if (
              json(op.revisionIds) !== json(a.revisionIds) ||
              op.runId !== a.runId
            )
              fail("幂等键已用于不同导出", 409);
            const existing = get<ExportBundle>(db, "exports", op.bundleId);
            rmSync(stage, { recursive: true, force: true });
            return {
              ...existing,
              path: path.isAbsolute(existing.path)
                ? existing.path
                : path.join(liveProject.root, existing.path),
            };
          }
          const liveRun = a.runId
            ? get<WorkflowRun>(db, "runs", a.runId)
            : undefined;
          const { isMonsterRun: liveMonster, deliveryIndex } =
            validateRunForExport(db, liveRun);
          if (liveMonster && liveRun) {
            const bakedRevId = liveRun.dagState?.monster?.bakedGlbRevisionId;
            if (!bakedRevId || !a.revisionIds.includes(bakedRevId)) {
              fail(
                `Monster vNext 导出列表必须包含当前最新烘焙 GLB（expected=${bakedRevId || "missing"}）`,
                409,
              );
            }
          }
          // Re-verify all verified files' identities and apply any refreshed metadata.
          const revCache = new Map<string, AssetRevision>();
          const dirtyRevs = new Set<string>();
          for (const vf of verifiedFiles) {
            let currentId: FileIdentity;
            try {
              currentId = statFileIdentity(vf.file);
            } catch {
              fail("导出期间源文件丢失，请重试", 409);
            }
            if (!sameFileIdentity(currentId, vf.identity)) {
              fail("导出期间源文件发生变化，请重试", 409);
            }
            let rev = revCache.get(vf.revisionId);
            if (!rev) {
              rev = get<AssetRevision>(db, "revisions", vf.revisionId);
              revCache.set(vf.revisionId, rev);
            }
            const rf = rev.files[vf.index];
            if (!rf || rf.relativePath !== vf.metadata.relativePath) {
              fail("导出期间资源版本记录发生变化，请重试", 409);
            }
            if (
              vf.changed ||
              rf.sha256 !== vf.metadata.sha256 ||
              rf.sizeBytes !== vf.metadata.sizeBytes
            ) {
              rf.sha256 = vf.metadata.sha256;
              rf.sizeBytes = vf.metadata.sizeBytes;
              rf.mime = vf.metadata.mime;
              rf.role = vf.metadata.role;
              dirtyRevs.add(vf.revisionId);
            }
          }
          for (const revId of dirtyRevs) {
            put(db, "revisions", revCache.get(revId)!);
          }
          renameSync(stage, dest);
          movedDest = true;
          put(db, "exports", portableBundle);
          put(db, "operations", {
            id: key,
            bundleId: id,
            revisionIds: a.revisionIds,
            runId: a.runId,
          });
          if (
            liveRun &&
            !liveMonster &&
            deliveryIndex >= 0 &&
            liveRun.steps[deliveryIndex]
          ) {
            liveRun.steps[deliveryIndex].status = "succeeded";
            liveRun.steps[deliveryIndex].outputRevisionIds = a.revisionIds;
            liveRun.steps[deliveryIndex].stale = false;
            this.advance(liveRun, deliveryIndex);
            ensureRunDag(liveRun, true);
            put(db, "runs", liveRun);
          }
          event(db, "bundle.exported", { bundleId: id });
          return bundle;
        },
        {
          onCommitted: () => {
            dbCommitted = true;
          },
        },
      );
    } catch (error) {
      // P1 #7: Only preserve `dest` once SQLite COMMIT has explicitly succeeded!
      try {
        rmSync(stage, { recursive: true, force: true });
      } catch {}
      if (!dbCommitted && movedDest) {
        try {
          rmSync(dest, { recursive: true, force: true });
        } catch {}
      }
      throw error;
    }
  }
  projectProjection(
    projectId: string,
    options: ProjectProjectionOptions = {},
  ) {
    if (!options.sections?.length && !options.canvasId && options.includeRevisions === undefined && !options.taskSummaryOnly) {
      return this.snapshot(projectId);
    }
    const requested = new Set(
      options.sections?.length ? options.sections : ["header", "canvas"],
    );
    if (requested.has("history")) {
      requested.add("runs");
      requested.add("reviews");
      requested.add("exports");
    }
    return this.inProjectRead(projectId, (db, project) => {
      db.exec("BEGIN");
      try {
        const txProject = this.resolveProjectInTransaction(db, project);
        const { cursor } = this.buildSyncCursor(db, txProject);
        const result: Record<string, unknown> = {
          project: txProject,
          sync: cursor,
          projection: {
            sections: [...requested],
            ...(options.canvasId ? { canvasId: options.canvasId } : {}),
            ...(options.includeRevisions !== undefined
              ? { includeRevisions: options.includeRevisions }
              : {}),
            ...(options.taskSummaryOnly ? { taskSummaryOnly: true } : {}),
          },
        };

        if (requested.has("header")) {
          const canvasMeta = db
            .prepare(
              "SELECT id, json_extract(data,'$.name') AS name, json_extract(data,'$.archived') AS archived, json_extract(data,'$.graphRevision') AS graphRevision, json_extract(data,'$.layoutRevision') AS layoutRevision, json_array_length(data,'$.nodes') AS nodeCount, json_extract(data,'$.updatedAt') AS updatedAt FROM canvases ORDER BY rowid",
            )
            .all() as Array<{
            id: string;
            name: string;
            archived: number;
            graphRevision: number;
            layoutRevision: number;
            nodeCount: number;
            updatedAt: string;
          }>;
          const countOf = (table: string) =>
            this.tableExists(db, table)
              ? Number(
                  (
                    db.prepare(`SELECT COUNT(*) AS n FROM ${table}`).get() as {
                      n: number;
                    }
                  ).n,
                )
              : 0;
          result.canvasHeaders = canvasMeta.map((c) => ({
            id: c.id,
            name: c.name,
            archived: Boolean(c.archived),
            graphRevision: Number(c.graphRevision ?? 0),
            layoutRevision: Number(c.layoutRevision ?? 0),
            nodeCount: Number(c.nodeCount ?? 0),
            updatedAt: c.updatedAt,
          }));
          result.counts = {
            assets: countOf("assets"),
            canvases: canvasMeta.length,
            tasks: countOf("tasks"),
            runs: countOf("runs"),
            reviews: countOf("reviews"),
            exports: countOf("exports"),
          };
        }

        if (requested.has("canvas")) {
          if (options.canvasId) {
            const canvas = get<Canvas>(db, "canvases", options.canvasId);
            result.canvases = [canvas];
          } else {
            result.canvases = rows<Canvas>(db, "canvases");
          }
        }

        if (requested.has("assets")) {
          const assetRows = rows<Asset>(db, "assets");
          if (options.includeRevisions === false) {
            const counts = new Map<string, number>();
            const countRows = db
              .prepare(
                "SELECT json_extract(data, '$.assetId') AS assetId, COUNT(*) AS cnt FROM revisions GROUP BY assetId",
              )
              .all() as Array<{ assetId: string; cnt: number }>;
            for (const row of countRows) {
              if (row.assetId) counts.set(row.assetId, Number(row.cnt));
            }
            result.assets = assetRows.map(({ revisions: _ignored, ...a }) => ({
              ...a,
              versionCount: counts.get(a.id) ?? 0,
            }));
          } else {
            const revisions = rows<AssetRevision>(db, "revisions");
            const byAsset = new Map<string, AssetRevision[]>();
            for (const r of revisions) {
              const bucket = byAsset.get(r.assetId) || [];
              bucket.push(r);
              byAsset.set(r.assetId, bucket);
            }
            result.assets = assetRows.map((a) => ({
              ...a,
              revisions: (byAsset.get(a.id) || []).sort(
                (x, y) => y.number - x.number,
              ),
            }));
          }
        }

        if (requested.has("tasks")) {
          const allTasks = this.tableExists(db, "tasks")
            ? rows<GenerationTask>(db, "tasks")
            : [];
          result.tasks = options.taskSummaryOnly
            ? allTasks.map(
                ({
                  id,
                  projectId: pid,
                  canvasId,
                  nodeId,
                  kind,
                  name,
                  status,
                  revision,
                  outputRevisionId,
                  error,
                  summary,
                  createdAt,
                  updatedAt,
                }) => ({
                  id,
                  projectId: pid,
                  canvasId,
                  nodeId,
                  kind,
                  name,
                  status,
                  revision,
                  ...(outputRevisionId ? { outputRevisionId } : {}),
                  ...(error ? { error } : {}),
                  ...(summary ? { summary } : {}),
                  createdAt,
                  updatedAt,
                }),
              )
            : allTasks;
        }

        if (requested.has("runs")) {
          result.runs = overlayRunHeartbeats(
            db,
            rows<WorkflowRun>(db, "runs").map((r) => ensureRunDag(r)),
          );
        }

        if (requested.has("reviews")) {
          result.reviews = rows<ReviewDecision>(db, "reviews");
        }

        if (requested.has("exports")) {
          result.exports = rows<ExportBundle>(db, "exports").map((b) => ({
            ...b,
            path: path.isAbsolute(b.path)
              ? b.path
              : path.join(project.root, b.path),
          }));
        }

        db.exec("COMMIT");
        return result;
      } catch (e) {
        db.exec("ROLLBACK");
        throw e;
      }
    });
  }
  searchAssets(
    projectId: string,
    params: {
      query: string;
      kind?: string;
      cursor: number;
      limit: number;
    },
  ) {
    return this.inProjectRead(projectId, (db) => {
      db.exec("BEGIN");
      try {
        const needle = params.query.toLowerCase();
        const allAssets = rows<Asset>(db, "assets");
        const matched = allAssets.filter(
          (x) =>
            !x.archived &&
            (!params.kind || x.kind === params.kind) &&
            `${x.name} ${x.tags.join(" ")}`.toLowerCase().includes(needle),
        );
        const page = matched.slice(params.cursor, params.cursor + params.limit);
        const counts = new Map<string, number>();
        if (page.length > 0) {
          const ids = page.map((a) => a.id);
          const placeholders = ids.map(() => "?").join(",");
          const countRows = db
            .prepare(
              `SELECT json_extract(data, '$.assetId') AS assetId, COUNT(*) AS cnt FROM revisions WHERE json_extract(data, '$.assetId') IN (${placeholders}) GROUP BY assetId`,
            )
            .all(...ids) as Array<{ assetId: string; cnt: number }>;
          for (const row of countRows) {
            if (row.assetId) counts.set(row.assetId, Number(row.cnt));
          }
        }
        db.exec("COMMIT");
        return {
          assets: page.map(({ revisions: _ignored, ...x }) => ({
            ...x,
            versionCount: counts.get(x.id) ?? 0,
          })),
          cursor:
            params.cursor + params.limit < matched.length
              ? params.cursor + params.limit
              : null,
          total: matched.length,
        };
      } catch (e) {
        db.exec("ROLLBACK");
        throw e;
      }
    });
  }
  inspectAsset(projectId: string, assetId: string) {
    return this.inProjectRead(projectId, (db) => {
      db.exec("BEGIN");
      try {
        const rawAsset = db
          .prepare("SELECT data FROM assets WHERE id=?")
          .get(assetId) as { data: string } | undefined;
        if (!rawAsset) fail("资源不存在", 404);
        const baseAsset = JSON.parse(rawAsset.data) as Asset;
        const revRows = db
          .prepare(
            "SELECT data FROM revisions WHERE json_extract(data, '$.assetId')=?",
          )
          .all(assetId) as Array<{ data: string }>;
        const revisions = revRows
          .map((r) => JSON.parse(r.data) as AssetRevision)
          .sort((a, b) => b.number - a.number);
        const asset: Asset = { ...baseAsset, revisions };
        const canvases = rows<Canvas>(db, "canvases");
        const references = canvases.flatMap((c) =>
          c.nodes
            .filter((n) => n.data.assetId === assetId)
            .map((n) => ({
              canvasId: c.id,
              canvasName: c.name,
              nodeId: n.id,
              revisionId: n.data.revisionId,
            })),
        );
        db.exec("COMMIT");
        return { asset, references };
      } catch (e) {
        db.exec("ROLLBACK");
        throw e;
      }
    });
  }
  openCanvas(projectId: string, canvasId: string): Canvas {
    return this.inProjectRead(projectId, (db) => {
      const row = db
        .prepare("SELECT data FROM canvases WHERE id=?")
        .get(canvasId) as { data: string } | undefined;
      if (!row) fail("画布不存在", 404);
      return JSON.parse(row.data) as Canvas;
    });
  }
  getWorkflowRunWithReviews(projectId: string, runId: string) {
    return this.inProjectRead(projectId, (db) => {
      db.exec("BEGIN");
      try {
        const row = db
          .prepare("SELECT data FROM runs WHERE id=?")
          .get(runId) as { data: string } | undefined;
        if (!row) fail("运行不存在", 404);
        const [run] = overlayRunHeartbeats(db, [
          ensureRunDag(JSON.parse(row.data) as WorkflowRun),
        ]);
        const reviews = (
          db
            .prepare(
              "SELECT data FROM reviews WHERE json_extract(data, '$.runId')=? ORDER BY rowid",
            )
            .all(runId) as Array<{ data: string }>
        ).map((r) => JSON.parse(r.data) as ReviewDecision);
        db.exec("COMMIT");
        return { run, reviews };
      } catch (e) {
        db.exec("ROLLBACK");
        throw e;
      }
    });
  }
  private loadTargetedAssetsForCanvasNodes(
    db: DatabaseSync,
    c: Canvas,
    nodeIds: string[],
  ): Asset[] {
    const nodeMap = new Map(c.nodes.map((n) => [n.id, n]));
    const incoming = new Map<string, string[]>();
    for (const edge of c.edges) {
      const list = incoming.get(edge.target) || [];
      list.push(edge.source);
      incoming.set(edge.target, list);
    }
    const visited = new Set<string>();
    const revIds = new Set<string>();
    const assetIds = new Set<string>();
    const walk = (id: string) => {
      if (visited.has(id)) return;
      visited.add(id);
      const node = nodeMap.get(id);
      if (!node) return;
      for (const src of incoming.get(id) || []) walk(src);
      if (node.type === "asset") {
        if (node.data.revisionId) revIds.add(node.data.revisionId);
        if (node.data.assetId) assetIds.add(node.data.assetId);
      } else if (node.type === "workflow") {
        const inst = c.instances.find((i) => i.id === node.data.instanceId);
        if (inst) {
          for (const rid of inst.inputRevisionIds) revIds.add(rid);
        }
      }
    };
    for (const id of nodeIds) walk(id);
    if (!revIds.size && !assetIds.size) return [];

    const revs: AssetRevision[] = [];
    if (revIds.size) {
      const list = [...revIds];
      const placeholders = list.map(() => "?").join(",");
      const revRows = db
        .prepare(`SELECT data FROM revisions WHERE id IN (${placeholders})`)
        .all(...list) as Array<{ data: string }>;
      for (const r of revRows) {
        const rev = JSON.parse(r.data) as AssetRevision;
        revs.push(rev);
        assetIds.add(rev.assetId);
      }
    }
    if (!assetIds.size) return [];
    const assetIdList = [...assetIds];
    const assetPlaceholders = assetIdList.map(() => "?").join(",");
    const assets = (
      db
        .prepare(
          `SELECT data FROM assets WHERE id IN (${assetPlaceholders}) ORDER BY rowid`,
        )
        .all(...assetIdList) as Array<{ data: string }>
    ).map((r) => JSON.parse(r.data) as Asset);

    const byAsset = new Map<string, AssetRevision[]>();
    for (const rev of revs) {
      const bucket = byAsset.get(rev.assetId) || [];
      bucket.push(rev);
      byAsset.set(rev.assetId, bucket);
    }
    return assets.map((a) => ({
      ...a,
      revisions: (byAsset.get(a.id) || []).sort((x, y) => y.number - x.number),
    }));
  }
  context(projectId: string, canvasId: string, nodeIds: string[]) {
    const initial = this.inProjectRead(projectId, (db, p) => {
      db.exec("BEGIN");
      try {
        const canvasRow = db
          .prepare("SELECT data FROM canvases WHERE id=?")
          .get(canvasId) as { data: string } | undefined;
        if (!canvasRow) fail("画布不存在", 404);
        const c = JSON.parse(canvasRow.data) as Canvas;
        const nodes = c.nodes.filter((n) => nodeIds.includes(n.id));
        if (nodes.length !== new Set(nodeIds).size)
          fail("选择集中有不存在的节点");
        const targetedAssets = this.loadTargetedAssetsForCanvasNodes(
          db,
          c,
          nodeIds,
        );
        const resolved = this.resolveInputs(c, nodeIds, targetedAssets);
        const frozen = this.freezeInputs(resolved, p, undefined);
        let mutated = false;
        for (const item of frozen.items) {
          if (!item.revisionId || !item.files?.length) continue;
          const row = db
            .prepare("SELECT data FROM revisions WHERE id=?")
            .get(item.revisionId) as { data: string } | undefined;
          if (!row) continue;
          const rev = JSON.parse(row.data) as AssetRevision;
          if (
            item.files.some((f) => {
              const rf = rev.files.find(
                (x) => x.relativePath === f.relativePath || x.name === f.name,
              );
              return (
                rf && (rf.sha256 !== f.sha256 || rf.sizeBytes !== f.sizeBytes)
              );
            })
          ) {
            mutated = true;
            break;
          }
        }
        const instanceIds = [
          ...new Set(
            nodes
              .map((n) => n.data.instanceId)
              .filter((x): x is string => Boolean(x)),
          ),
        ];
        let matchedRuns: WorkflowRun[] = [];
        if (instanceIds.length > 0) {
          const placeholders = instanceIds.map(() => "?").join(",");
          const runRows = db
            .prepare(
              `SELECT data FROM runs WHERE json_extract(data, '$.instanceId') IN (${placeholders}) ORDER BY rowid`,
            )
            .all(...instanceIds) as Array<{ data: string }>;
          matchedRuns = overlayRunHeartbeats(
            db,
            runRows.map((r) => ensureRunDag(JSON.parse(r.data) as WorkflowRun)),
          );
        }
        db.exec("COMMIT");
        return {
          project: p,
          canvas: c,
          nodes,
          targetedAssets,
          resolved,
          inputSnapshot: frozen,
          mutated,
          runs: matchedRuns,
        };
      } catch (e) {
        db.exec("ROLLBACK");
        throw e;
      }
    });

    let revisionsList: AssetRevision[];
    let finalInputSnapshot = initial.inputSnapshot;
    let projectMeta = initial.project;
    if (initial.mutated) {
      // P1 #4: Return the FINAL freezeInputs snapshot together with the exact revisions written
      // in the same transaction so prompt, inputSnapshot SHA, and revisions SHA never diverge!
      const updated = this.inProjectTransaction(projectId, (db, p) => {
        const liveCanvasRow = db
          .prepare("SELECT data FROM canvases WHERE id=?")
          .get(canvasId) as { data: string } | undefined;
        if (!liveCanvasRow) fail("画布不存在", 404);
        const liveCanvas = JSON.parse(liveCanvasRow.data) as Canvas;
        if (liveCanvas.graphRevision !== initial.canvas.graphRevision) {
          fail("画布在获取交接上下文期间已更新，请重试", 409);
        }
        const liveTargetedAssets = this.loadTargetedAssetsForCanvasNodes(
          db,
          liveCanvas,
          nodeIds,
        );
        const liveResolved = this.resolveInputs(
          liveCanvas,
          nodeIds,
          liveTargetedAssets,
        );
        const frozen = this.freezeInputs(liveResolved, p, db);
        const revIds = frozen.revisionIds;
        if (!revIds.length) {
          return {
            project: this.resolveProjectInTransaction(db, p),
            inputSnapshot: frozen,
            revisions: [] as AssetRevision[],
          };
        }
        const placeholders = revIds.map(() => "?").join(",");
        const revRows = db
          .prepare(`SELECT data FROM revisions WHERE id IN (${placeholders})`)
          .all(...revIds) as Array<{ data: string }>;
        const revById = new Map(
          revRows.map((r) => {
            const parsed = JSON.parse(r.data) as AssetRevision;
            return [parsed.id, parsed] as const;
          }),
        );
        const ordered = liveTargetedAssets
          .flatMap((a) => a.revisions)
          .filter((r) => frozen.revisionIds.includes(r.id))
          .map((r) => revById.get(r.id) ?? r);
        return {
          project: this.resolveProjectInTransaction(db, p),
          inputSnapshot: frozen,
          revisions: ordered,
        };
      });
      projectMeta = updated.project;
      finalInputSnapshot = updated.inputSnapshot;
      revisionsList = updated.revisions;
    } else {
      revisionsList = initial.targetedAssets
        .flatMap((a) => a.revisions)
        .filter((r) => initial.inputSnapshot.revisionIds.includes(r.id));
    }

    return {
      schemaVersion: 1,
      project: {
        id: projectMeta.id,
        name: projectMeta.name,
        engine: projectMeta.engine,
        root: projectMeta.root,
      },
      canvas: {
        id: initial.canvas.id,
        name: initial.canvas.name,
        graphRevision: initial.canvas.graphRevision,
      },
      selection: initial.nodes.map((n) => ({ nodeId: n.id, ...n.data })),
      inputSnapshot: finalInputSnapshot,
      revisions: revisionsList.map((r) => ({
        id: r.id,
        assetId: r.assetId,
        files: r.files.map((f) => ({
          name: f.name,
          relativePath: f.relativePath,
          fileRef: path.join(projectMeta.root, f.relativePath),
          sha256: f.sha256,
          mime: f.mime,
          sizeBytes: f.sizeBytes,
        })),
      })),
      runs: initial.runs,
    };
  }
  runInputs(projectId: string, run: WorkflowRun) {
    const next = run.steps.find((step) => step.status.startsWith("awaiting_"));
    const neededRevIds = [
      ...new Set([
        ...(run.inputRevisionIds || []),
        ...(next?.inputRevisionIds || []),
      ]),
    ];
    return this.inProjectRead(projectId, (db, p) => {
      db.exec("BEGIN");
      try {
        let orderedAssets: Asset[] = [];
        if (neededRevIds.length > 0) {
          const placeholders = neededRevIds.map(() => "?").join(",");
          const revRows = db
            .prepare(`SELECT data FROM revisions WHERE id IN (${placeholders})`)
            .all(...neededRevIds) as Array<{ data: string }>;
          const revs = revRows.map((r) => JSON.parse(r.data) as AssetRevision);
          const assetIds = [...new Set(revs.map((r) => r.assetId))];
          if (assetIds.length > 0) {
            const aPlaceholders = assetIds.map(() => "?").join(",");
            const assets = (
              db
                .prepare(
                  `SELECT data FROM assets WHERE id IN (${aPlaceholders}) ORDER BY rowid`,
                )
                .all(...assetIds) as Array<{ data: string }>
            ).map((r) => JSON.parse(r.data) as Asset);
            const byAsset = new Map<string, AssetRevision[]>();
            for (const rev of revs) {
              const bucket = byAsset.get(rev.assetId) || [];
              bucket.push(rev);
              byAsset.set(rev.assetId, bucket);
            }
            orderedAssets = assets.map((a) => ({
              ...a,
              revisions: (byAsset.get(a.id) || []).sort(
                (x, y) => y.number - x.number,
              ),
            }));
          }
        }
        db.exec("COMMIT");
        const filesFor = (ids: string[]) =>
          orderedAssets.flatMap((asset) =>
            asset.revisions
              .filter((r) => ids.includes(r.id))
              .flatMap((r) =>
                r.files.map((f, fileIndex) => ({
                  ...f,
                  assetId: asset.id,
                  assetName: asset.name,
                  revisionId: r.id,
                  version: r.number,
                  fileIndex,
                  fileRef: path.join(p.root, f.relativePath),
                })),
              ),
          );
        return {
          projectRoot: p.root,
          prompt: run.inputSnapshot?.prompt || "",
          notes:
            run.inputSnapshot?.items.filter((i) => i.type === "note") || [],
          referenceFiles: filesFor(run.inputRevisionIds),
          stepInputFiles: filesFor(next?.inputRevisionIds || []),
        };
      } catch (e) {
        db.exec("ROLLBACK");
        throw e;
      }
    });
  }
}
