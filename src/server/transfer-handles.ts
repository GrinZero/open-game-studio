import { randomUUID } from "node:crypto";
import {
  closeSync,
  fstatSync,
  openSync,
  readSync,
  realpathSync,
} from "node:fs";
import path from "node:path";
import type { AssetFile } from "../shared/types.js";
import {
  captureFileIdentityFromStat,
  openFlagsReadNoFollow,
  sameFileIdentity,
  type FileIdentity,
} from "./file-streaming.js";

export interface AssetTransferHandle {
  handleId: string;
  projectId: string;
  revisionId: string;
  index: number;
  projectRoot: string;
  filePath: string;
  identity: FileIdentity;
  sha256: string;
  mime: string;
  name: string;
  total: number;
  createdAt: number;
  lastAccessedAt: number;
  expiresAt: number;
}

export interface TransferChunkResult {
  transferId: string;
  base64: string;
  mime: string;
  name: string;
  total: number;
  next: number;
  eof: boolean;
  sha256: string;
}

export interface TransferManagerOptions {
  ttlMs?: number;
  idleTimeoutMs?: number;
  maxHandles?: number;
  maxConcurrentReads?: number;
  now?: () => number;
}

export interface TransferManagerStats {
  activeHandles: number;
  inFlightReads: number;
  handlesOpened: number;
  handlesReleased: number;
  handlesExpired: number;
  chunkReads: number;
  chunkBytesRead: number;
  identityMismatches: number;
}

export class AssetTransferManager {
  private handles = new Map<string, AssetTransferHandle>();
  private inFlightReads = 0;
  private ttlMs: number;
  private idleTimeoutMs: number;
  private maxHandles: number;
  private maxConcurrentReads: number;
  private clock: () => number;
  private stats: TransferManagerStats = {
    activeHandles: 0,
    inFlightReads: 0,
    handlesOpened: 0,
    handlesReleased: 0,
    handlesExpired: 0,
    chunkReads: 0,
    chunkBytesRead: 0,
    identityMismatches: 0,
  };

  constructor(options: TransferManagerOptions = {}) {
    // Bounded 5-minute absolute cap lets active slow 200 MiB bridges (~64s at 160ms/chunk)
    // complete in one pass while idle abandoned handles still expire in 30s.
    this.ttlMs = options.ttlMs ?? 5 * 60_000;
    this.idleTimeoutMs = options.idleTimeoutMs ?? 30_000;
    this.maxHandles = options.maxHandles ?? 32;
    this.maxConcurrentReads = options.maxConcurrentReads ?? 16;
    this.clock = options.now ?? (() => Date.now());
  }

  getStats(): TransferManagerStats {
    this.pruneExpired();
    return {
      ...this.stats,
      activeHandles: this.handles.size,
      inFlightReads: this.inFlightReads,
    };
  }

  pruneExpired(): number {
    const now = this.clock();
    let pruned = 0;
    for (const [id, handle] of this.handles) {
      if (
        now >= handle.expiresAt ||
        now - handle.lastAccessedAt >= this.idleTimeoutMs
      ) {
        this.handles.delete(id);
        this.stats.handlesExpired++;
        pruned++;
      }
    }
    return pruned;
  }

  open(params: {
    projectId: string;
    revisionId: string;
    index: number;
    projectRoot: string;
    filePath: string;
    identity: FileIdentity;
    metadata: AssetFile;
    failFn: (message: string, status?: number, code?: string) => never;
  }): AssetTransferHandle {
    this.pruneExpired();
    if (this.handles.size >= this.maxHandles) {
      params.failFn(
        "活跃文件传输句柄数量已达上限，请稍后重试",
        429,
        "TRANSFER_HANDLE_LIMIT",
      );
    }
    const now = this.clock();
    const handle: AssetTransferHandle = {
      handleId: `xf_${randomUUID()}`,
      projectId: params.projectId,
      revisionId: params.revisionId,
      index: params.index,
      projectRoot: realpathSync(params.projectRoot),
      filePath: realpathSync(params.filePath),
      identity: params.identity,
      sha256: params.metadata.sha256,
      mime: params.metadata.mime,
      name: params.metadata.name,
      total: Number(params.identity.size),
      createdAt: now,
      lastAccessedAt: now,
      expiresAt: now + this.ttlMs,
    };
    this.handles.set(handle.handleId, handle);
    this.stats.handlesOpened++;
    return handle;
  }

  release(handleId: string | undefined): boolean {
    if (!handleId) return false;
    const existed = this.handles.delete(handleId);
    if (existed) this.stats.handlesReleased++;
    return existed;
  }

  clear() {
    this.handles.clear();
  }

  readChunk(params: {
    handleId: string;
    projectId: string;
    revisionId: string;
    index: number;
    offset: number;
    chunkSize?: number;
    failFn: (message: string, status?: number, code?: string) => never;
    onChunkBytesRead?: (bytes: number, filePath: string) => void;
  }): TransferChunkResult {
    this.pruneExpired();
    const handle = this.handles.get(params.handleId);
    if (
      !handle ||
      handle.projectId !== params.projectId ||
      handle.revisionId !== params.revisionId ||
      handle.index !== params.index
    ) {
      params.failFn(
        "文件传输句柄无效或已过期，请重新获取",
        410,
        "TRANSFER_HANDLE_EXPIRED",
      );
    }
    if (params.offset < 0 || params.offset > handle.total) {
      this.release(handle.handleId);
      params.failFn("文件偏移无效", 400);
    }
    if (this.inFlightReads >= this.maxConcurrentReads) {
      params.failFn(
        "并发文件分片读取已达上限，请稍后重试",
        429,
        "TRANSFER_CONCURRENCY_LIMIT",
      );
    }

    this.inFlightReads++;
    let fd: number | undefined;
    let shouldReleaseOnError = true;
    try {
      // Re-verify canonical realpath stays within projectRoot and wasn't replaced by symlink
      let resolvedPath: string;
      try {
        resolvedPath = realpathSync(handle.filePath);
      } catch {
        this.stats.identityMismatches++;
        params.failFn(
          "源文件在传输期间被移除或替换，请重新获取",
          409,
          "TRANSFER_SOURCE_CHANGED",
        );
      }
      const rel = path.relative(handle.projectRoot, resolvedPath);
      if (
        resolvedPath !== handle.filePath ||
        rel === ".." ||
        rel.startsWith(`..${path.sep}`) ||
        path.isAbsolute(rel)
      ) {
        this.stats.identityMismatches++;
        params.failFn(
          "源文件在传输期间发生路径或符号链接变化，请重新获取",
          409,
          "TRANSFER_SOURCE_CHANGED",
        );
      }

      try {
        fd = openSync(handle.filePath, openFlagsReadNoFollow());
      } catch {
        this.stats.identityMismatches++;
        params.failFn(
          "源文件在传输期间发生替换或无法读取，请重新获取",
          409,
          "TRANSFER_SOURCE_CHANGED",
        );
      }

      const before = fstatSync(fd, { bigint: true });
      if (
        !before.isFile() ||
        !sameFileIdentity(captureFileIdentityFromStat(before), handle.identity)
      ) {
        this.stats.identityMismatches++;
        params.failFn(
          "源文件在传输期间发生变化，请重新获取",
          409,
          "TRANSFER_SOURCE_CHANGED",
        );
      }

      const chunkSize = params.chunkSize ?? 512 * 1024;
      const toRead = Math.min(chunkSize, handle.total - params.offset);
      const bytes = Buffer.allocUnsafe(toRead);
      let count = 0;
      while (count < toRead) {
        const n = readSync(
          fd,
          bytes,
          count,
          toRead - count,
          params.offset + count,
        );
        if (n <= 0) break;
        count += n;
      }

      const after = fstatSync(fd, { bigint: true });
      if (
        count !== toRead ||
        !sameFileIdentity(captureFileIdentityFromStat(after), handle.identity)
      ) {
        this.stats.identityMismatches++;
        params.failFn(
          "源文件在分片读取期间发生变化，请重新获取",
          409,
          "TRANSFER_SOURCE_CHANGED",
        );
      }

      handle.lastAccessedAt = this.clock();
      this.stats.chunkReads++;
      this.stats.chunkBytesRead += count;
      params.onChunkBytesRead?.(count, handle.filePath);

      const next = params.offset + count;
      const eof = next === handle.total;
      shouldReleaseOnError = false;
      if (eof) {
        this.release(handle.handleId);
      }
      return {
        transferId: handle.handleId,
        base64: bytes.subarray(0, count).toString("base64"),
        mime: handle.mime,
        name: handle.name,
        total: handle.total,
        next,
        eof,
        sha256: handle.sha256,
      };
    } catch (error) {
      if (shouldReleaseOnError) {
        this.release(handle.handleId);
      }
      throw error;
    } finally {
      if (fd !== undefined) {
        try {
          closeSync(fd);
        } catch {}
      }
      this.inFlightReads--;
    }
  }
}
