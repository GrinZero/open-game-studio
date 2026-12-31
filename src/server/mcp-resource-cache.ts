import { createHash } from "node:crypto";
import { readFileSync, statSync } from "node:fs";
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

function readIdentity(filePath: string): McpResourceIdentity {
  const st = statSync(filePath, { bigint: true });
  return {
    dev: st.dev,
    ino: st.ino,
    size: st.size,
    mtimeNs: st.mtimeNs,
    ctimeNs: st.ctimeNs,
  };
}

/**
 * In-memory cache for the MCP single-file HTML bundle keyed by both file
 * identity (dev/ino/size/mtimeNs/ctimeNs) and SHA-256 content hash.
 * Any hot-update replacement (atomic rename or in-place write) immediately
 * invalidates the cached entry with zero stale reads.
 */
export class McpResourceCache {
  private readonly filePath: string;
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

  constructor(target: string | URL) {
    this.filePath =
      target instanceof URL ? fileURLToPath(target) : String(target);
  }

  read(): McpCachedResource {
    let before: McpResourceIdentity;
    try {
      before = readIdentity(this.filePath);
    } catch (error) {
      this.current = undefined;
      throw error;
    }

    if (this.current && sameIdentity(this.current.identity, before)) {
      this.hits += 1;
      return {
        text: this.current.text,
        sha256: this.current.sha256,
        bytes: this.current.bytes,
        identity: this.current.identity,
        cacheHit: true,
      };
    }

    // Re-read once if the file mutated mid-read (e.g. concurrent hot-update).
    let identity = before;
    let buf = readFileSync(this.filePath);
    const after = readIdentity(this.filePath);
    if (!sameIdentity(before, after)) {
      identity = after;
      buf = readFileSync(this.filePath);
      identity = readIdentity(this.filePath);
    }

    const sha256 = createHash("sha256").update(buf).digest("hex");
    const hadPrevious = Boolean(this.current);
    const text =
      this.current && this.current.sha256 === sha256
        ? this.current.text
        : buf.toString("utf8");

    this.misses += 1;
    if (hadPrevious) this.reloads += 1;
    this.current = {
      identity,
      sha256,
      text,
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
