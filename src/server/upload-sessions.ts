import { createHash, randomUUID, type Hash } from "node:crypto";
import {
  closeSync,
  constants as fsConstants,
  mkdirSync,
  openSync,
  rmSync,
  writeSync,
} from "node:fs";
import path from "node:path";

export const MAX_IMPORT_COLLECTION_BYTES = 200 * 1024 * 1024;
export const MAX_IMPORT_FILES = 12;
export const MAX_UPLOAD_CHUNK_BYTES = 1024 * 1024; // 1 MiB hard cap per chunk

export interface StagedImportFile {
  name: string;
  tempPath: string;
  sizeBytes: number;
  sha256: string;
}

interface SessionFileState {
  name: string;
  expectedSize: number;
  receivedBytes: number;
  tempPath: string;
  hash: Hash;
}

interface UploadSession {
  sessionId: string;
  projectId: string;
  stageRoot: string;
  files: SessionFileState[];
  totalExpectedBytes: number;
  totalReceivedBytes: number;
  options: {
    name?: string;
    assetId?: string;
    sourceRef?: string;
  };
  createdAt: number;
  lastAccessedAt: number;
  expiresAt: number;
}

export class BoundedUploadSessionManager {
  private sessions = new Map<string, UploadSession>();
  private maxSessions: number;
  private idleTimeoutMs: number;
  private ttlMs: number;
  private clock: () => number;

  constructor(
    options: {
      maxSessions?: number;
      idleTimeoutMs?: number;
      ttlMs?: number;
      now?: () => number;
    } = {},
  ) {
    this.maxSessions = options.maxSessions ?? 8;
    this.idleTimeoutMs = options.idleTimeoutMs ?? 60_000;
    this.ttlMs = options.ttlMs ?? 5 * 60_000;
    this.clock = options.now ?? (() => Date.now());
  }

  activeCount(): number {
    this.pruneExpired();
    return this.sessions.size;
  }

  pruneExpired(): number {
    const now = this.clock();
    let pruned = 0;
    for (const [id, session] of this.sessions) {
      if (
        now >= session.expiresAt ||
        now - session.lastAccessedAt >= this.idleTimeoutMs
      ) {
        this.destroySession(id, session);
        pruned++;
      }
    }
    return pruned;
  }

  private destroySession(id: string, session: UploadSession) {
    this.sessions.delete(id);
    try {
      rmSync(session.stageRoot, { recursive: true, force: true });
    } catch {}
  }

  create(params: {
    projectId: string;
    projectWorkDir: string;
    files: Array<{ name: string; sizeBytes: number }>;
    name?: string;
    assetId?: string;
    sourceRef?: string;
    failFn: (message: string, status?: number, code?: string) => never;
  }): { sessionId: string; chunkSize: number; expiresAt: number } {
    this.pruneExpired();
    if (this.sessions.size >= this.maxSessions) {
      params.failFn("活跃分块上传会话已达上限，请稍后重试", 429, "UPLOAD_SESSION_LIMIT");
    }
    if (!params.files.length || params.files.length > MAX_IMPORT_FILES) {
      params.failFn("每次提交 1 至 12 个文件", 400);
    }
    let totalExpectedBytes = 0;
    const seenNames = new Set<string>();
    const normalized: Array<{ name: string; sizeBytes: number }> = [];
    for (const f of params.files) {
      if (!Number.isSafeInteger(f.sizeBytes) || f.sizeBytes <= 0) {
        params.failFn("不能导入空文件", 400);
      }
      totalExpectedBytes += f.sizeBytes;
      if (totalExpectedBytes > MAX_IMPORT_COLLECTION_BYTES) {
        params.failFn("文件集超过 200 MB", 400);
      }
      const name = path.basename(f.name.replaceAll("\\", "/")).normalize("NFC");
      if (
        !name ||
        name.length > 220 ||
        name.startsWith(".") ||
        /[\x00-\x1f]/.test(name)
      ) {
        params.failFn("文件名无效", 400);
      }
      const lower = name.toLowerCase();
      if (seenNames.has(lower)) {
        params.failFn("文件集中有重复文件名", 400);
      }
      seenNames.add(lower);
      normalized.push({ name, sizeBytes: f.sizeBytes });
    }

    const sessionId = `up_${randomUUID()}`;
    const stageRoot = path.join(params.projectWorkDir, `.upload-${sessionId}`);
    mkdirSync(stageRoot, { recursive: true });
    const now = this.clock();
    const session: UploadSession = {
      sessionId,
      projectId: params.projectId,
      stageRoot,
      files: normalized.map((f, index) => ({
        name: f.name,
        expectedSize: f.sizeBytes,
        receivedBytes: 0,
        tempPath: path.join(stageRoot, `${index}.part`),
        hash: createHash("sha256"),
      })),
      totalExpectedBytes,
      totalReceivedBytes: 0,
      options: {
        name: params.name,
        assetId: params.assetId,
        sourceRef: params.sourceRef,
      },
      createdAt: now,
      lastAccessedAt: now,
      expiresAt: now + this.ttlMs,
    };
    this.sessions.set(sessionId, session);
    return {
      sessionId,
      chunkSize: 512 * 1024,
      expiresAt: session.expiresAt,
    };
  }

  appendChunk(params: {
    projectId: string;
    sessionId: string;
    fileIndex: number;
    offset: number;
    base64: string;
    failFn: (message: string, status?: number, code?: string) => never;
  }): { receivedBytes: number; totalReceivedBytes: number } {
    this.pruneExpired();
    const session = this.sessions.get(params.sessionId);
    if (!session || session.projectId !== params.projectId) {
      params.failFn("上传会话无效或已过期", 410, "UPLOAD_SESSION_EXPIRED");
    }
    const target = session.files[params.fileIndex];
    if (!target) {
      this.destroySession(session.sessionId, session);
      params.failFn("上传文件索引无效", 400);
    }
    if (
      !/^(?:[A-Za-z0-9+/]{4})*(?:[A-Za-z0-9+/]{2}==|[A-Za-z0-9+/]{3}=)?$/.test(
        params.base64,
      )
    ) {
      this.destroySession(session.sessionId, session);
      params.failFn("文件编码无效", 400);
    }
    const bytes = Buffer.from(params.base64, "base64");
    if (bytes.length === 0 || bytes.length > MAX_UPLOAD_CHUNK_BYTES) {
      this.destroySession(session.sessionId, session);
      params.failFn("上传分片大小无效", 400);
    }
    if (params.offset !== target.receivedBytes) {
      this.destroySession(session.sessionId, session);
      params.failFn("上传分片偏移不连续", 400);
    }
    if (
      target.receivedBytes + bytes.length > target.expectedSize ||
      session.totalReceivedBytes + bytes.length > MAX_IMPORT_COLLECTION_BYTES
    ) {
      this.destroySession(session.sessionId, session);
      params.failFn("文件集超过 200 MB", 400);
    }

    let fd: number | undefined;
    try {
      fd = openSync(
        target.tempPath,
        fsConstants.O_WRONLY | fsConstants.O_CREAT | fsConstants.O_APPEND,
        0o644,
      );
      let written = 0;
      while (written < bytes.length) {
        written += writeSync(fd, bytes, written, bytes.length - written);
      }
    } catch (error) {
      this.destroySession(session.sessionId, session);
      throw error;
    } finally {
      if (fd !== undefined) {
        try {
          closeSync(fd);
        } catch {}
      }
    }

    target.hash.update(bytes);
    target.receivedBytes += bytes.length;
    session.totalReceivedBytes += bytes.length;
    session.lastAccessedAt = this.clock();

    return {
      receivedBytes: target.receivedBytes,
      totalReceivedBytes: session.totalReceivedBytes,
    };
  }

  takeForCommit(params: {
    projectId: string;
    sessionId: string;
    failFn: (message: string, status?: number, code?: string) => never;
  }): {
    stagedFiles: StagedImportFile[];
    options: UploadSession["options"];
    cleanup: () => void;
  } {
    this.pruneExpired();
    const session = this.sessions.get(params.sessionId);
    if (!session || session.projectId !== params.projectId) {
      params.failFn("上传会话无效或已过期", 410, "UPLOAD_SESSION_EXPIRED");
    }
    for (const f of session.files) {
      if (f.receivedBytes !== f.expectedSize) {
        this.destroySession(session.sessionId, session);
        params.failFn("上传文件尚未完整接收", 400);
      }
    }
    this.sessions.delete(session.sessionId);
    const stagedFiles: StagedImportFile[] = session.files.map((f) => ({
      name: f.name,
      tempPath: f.tempPath,
      sizeBytes: f.receivedBytes,
      sha256: f.hash.digest("hex"),
    }));
    const stageRoot = session.stageRoot;
    return {
      stagedFiles,
      options: session.options,
      cleanup: () => {
        try {
          rmSync(stageRoot, { recursive: true, force: true });
        } catch {}
      },
    };
  }

  abort(projectId: string, sessionId: string): boolean {
    const session = this.sessions.get(sessionId);
    if (!session || session.projectId !== projectId) return false;
    this.destroySession(sessionId, session);
    return true;
  }

  clear() {
    for (const [id, session] of [...this.sessions.entries()]) {
      this.destroySession(id, session);
    }
  }
}
