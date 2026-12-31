import { createHash } from "node:crypto";
import { closeSync, fstatSync, openSync, readFileSync, statSync } from "node:fs";
import { fileURLToPath } from "node:url";

export interface McpResourceIdentity {
  dev: bigint;
  ino: bigint;
  size: bigint;
  mtimeNs: bigint;
  ctimeNs: bigint;
}

export interface McpCachedResource {
  text: string;
  sha256: string;
  bytes: number;
  identity: McpResourceIdentity;
  cacheHit: boolean;
}

export interface McpResourceCacheStats {
  hits: number;
  misses: number;
  reloads: number;
  currentSha256: string | null;
}

export interface McpResourceFsOps {
  statPath: (filePath: string) => McpResourceIdentity;
  openRead: (filePath: string) => number;
  statFd: (fd: number) => McpResourceIdentity;
  readFd: (fd: number) => Buffer;
  closeFd: (fd: number) => void;
}

export interface McpResourceCacheOptions {
  /** Maximum attempts when concurrent file replacements occur mid-read. */
  maxReadAttempts?: number;
  /** Enforce structural workbench HTML integrity before committing cache. */
  validateHtml?: boolean;
  /** Optional trusted SHA-256 digest provider (e.g. from release-manifest.json). */
  expectedSha256?: () => string | undefined;
  /** Injectable filesystem primitives for deterministic concurrency testing. */
  fsOps?: McpResourceFsOps;
}

function toIdentity(st: {
  dev: bigint;
  ino: bigint;
  size: bigint;
  mtimeNs: bigint;
  ctimeNs: bigint;
}): McpResourceIdentity {
  return {
    dev: st.dev,
    ino: st.ino,
    size: st.size,
    mtimeNs: st.mtimeNs,
    ctimeNs: st.ctimeNs,
  };
}

const defaultFsOps: McpResourceFsOps = {
  statPath: (filePath) => toIdentity(statSync(filePath, { bigint: true })),
  openRead: (filePath) => openSync(filePath, "r"),
  statFd: (fd) => toIdentity(fstatSync(fd, { bigint: true })),
  readFd: (fd) => readFileSync(fd),
  closeFd: (fd) => closeSync(fd),
};

function sameIdentity(
  a: McpResourceIdentity,
  b: McpResourceIdentity,
): boolean {
  return (
    a.dev === b.dev &&
    a.ino === b.ino &&
    a.size === b.size &&
    a.mtimeNs === b.mtimeNs &&
    a.ctimeNs === b.ctimeNs
  );
}

/**
 * Validates that a workbench single-file HTML bundle is structurally complete
 * (non-empty, doctype + html, #root container, script open/close, body/html
 * closing tags) so truncated or 0-byte writes can never poison the cache.
 */
export function validateWorkbenchHtml(text: string): string | null {
  if (!text || text.trim().length === 0) {
    return "MCP 工作台 HTML 为空（0 字节），拒绝缓存并返回";
  }
  if (!/^\s*<!doctype\s+html>/i.test(text) || !/<html[\s>]/i.test(text)) {
    return "MCP 工作台 HTML 缺少文档头或 <html> 标签";
  }
  if (!/<div\s+id=["']root["']\s*><\/div>/i.test(text)) {
    return "MCP 工作台 HTML 缺少 #root 挂载容器";
  }
  if (!/<script[\s>]/i.test(text) || !/<\/script>/i.test(text)) {
    return "MCP 工作台 HTML 脚本块不完整或被截断";
  }
  if (!/<\/body>\s*<\/html>\s*$/i.test(text)) {
    return "MCP 工作台 HTML 缺少闭合 </body></html>，文件可能被截断";
  }
  return null;
}

/**
 * In-memory cache for the MCP single-file HTML bundle keyed by both file
 * identity (dev/ino/size/mtimeNs/ctimeNs) and SHA-256 content hash.
 *
 * Every cold/reload read opens a single file descriptor, fstats it before and
 * after reading, verifies exact byte length, AND confirms the filesystem path
 * still points to that exact inode/identity. Concurrent replacements (e.g.
 * A -> B -> C) trigger clean retries and can never bind stale bytes to a newer
 * identity; truncated/0-byte/invalid HTML is rejected without poisoning cache.
 */
export class McpResourceCache {
  private readonly filePath: string;
  private readonly maxReadAttempts: number;
  private readonly validateHtml: boolean;
  private readonly expectedSha256?: () => string | undefined;
  private readonly fsOps: McpResourceFsOps;
  private current:
    | {
        identity: McpResourceIdentity;
        sha256: string;
        text: string;
        bytes: number;
      }
    | undefined;
  private hits = 0;
  private misses = 0;
  private reloads = 0;

  constructor(target: string | URL, options: McpResourceCacheOptions = {}) {
    this.filePath =
      target instanceof URL ? fileURLToPath(target) : String(target);
    this.maxReadAttempts = Math.max(1, options.maxReadAttempts ?? 5);
    this.validateHtml = options.validateHtml ?? true;
    this.expectedSha256 = options.expectedSha256;
    this.fsOps = options.fsOps ?? defaultFsOps;
  }

  read(): McpCachedResource {
    for (let attempt = 0; attempt < this.maxReadAttempts; attempt += 1) {
      let beforePath: McpResourceIdentity;
      try {
        beforePath = this.fsOps.statPath(this.filePath);
      } catch (error) {
        this.current = undefined;
        throw error;
      }

      if (this.current && sameIdentity(this.current.identity, beforePath)) {
        this.hits += 1;
        return {
          text: this.current.text,
          sha256: this.current.sha256,
          bytes: this.current.bytes,
          identity: this.current.identity,
          cacheHit: true,
        };
      }

      let fd: number | undefined;
      let fdBefore: McpResourceIdentity;
      let fdAfter: McpResourceIdentity;
      let afterPath: McpResourceIdentity;
      let buf: Buffer;
      try {
        fd = this.fsOps.openRead(this.filePath);
        fdBefore = this.fsOps.statFd(fd);
        if (!sameIdentity(beforePath, fdBefore)) {
          continue;
        }
        buf = this.fsOps.readFd(fd);
        fdAfter = this.fsOps.statFd(fd);
        afterPath = this.fsOps.statPath(this.filePath);
      } catch (error) {
        this.current = undefined;
        throw error;
      } finally {
        if (fd !== undefined) {
          try {
            this.fsOps.closeFd(fd);
          } catch {
            // ignore close error
          }
        }
      }

      // Every single attempt must prove that:
      // 1) the opened descriptor did not change in-place during read
      // 2) the path still resolves to the exact same file identity
      // 3) actual bytes read match the descriptor size exactly
      if (
        !sameIdentity(fdBefore, fdAfter) ||
        !sameIdentity(fdBefore, afterPath) ||
        BigInt(buf.byteLength) !== fdBefore.size
      ) {
        continue;
      }

      const text = buf.toString("utf8");
      if (this.validateHtml) {
        const htmlError = validateWorkbenchHtml(text);
        if (htmlError) {
          this.current = undefined;
          throw new Error(htmlError);
        }
      }

      const sha256 = createHash("sha256").update(buf).digest("hex");
      if (this.expectedSha256) {
        const expected = this.expectedSha256();
        if (expected && sha256 !== expected) {
          this.current = undefined;
          throw new Error(
            `MCP 工作台 HTML 摘要不匹配：预期 ${expected}，实际 ${sha256}`,
          );
        }
      }

      const hadPrevious = Boolean(this.current);
      const cachedText =
        this.current && this.current.sha256 === sha256
          ? this.current.text
          : text;

      this.misses += 1;
      if (hadPrevious) this.reloads += 1;
      this.current = {
        identity: fdBefore,
        sha256,
        text: cachedText,
        bytes: buf.byteLength,
      };

      return {
        text: this.current.text,
        sha256: this.current.sha256,
        bytes: this.current.bytes,
        identity: this.current.identity,
        cacheHit: false,
      };
    }

    this.current = undefined;
    throw new Error(
      `MCP 工作台资源正在并发替换，连续 ${this.maxReadAttempts} 次读取身份校验未收敛，已拒绝缓存并中止读取。`,
    );
  }

  invalidate() {
    this.current = undefined;
  }

  stats(): McpResourceCacheStats {
    return {
      hits: this.hits,
      misses: this.misses,
      reloads: this.reloads,
      currentSha256: this.current?.sha256 ?? null,
    };
  }
}
