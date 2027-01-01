import { createHash } from "node:crypto";
import {
  closeSync,
  constants as fsConstants,
  fstatSync,
  openSync,
  readdirSync,
  readSync,
  realpathSync,
  statSync,
  unlinkSync,
  writeSync,
} from "node:fs";
import path from "node:path";
import type { AssetFile, AssetKind } from "../shared/types.js";

export interface FileIdentity {
  dev: bigint;
  ino: bigint;
  size: bigint;
  mtimeNs: bigint;
  ctimeNs: bigint;
}

export interface IdentifiedFile {
  kind: AssetKind;
  mime: string;
  role: AssetFile["role"];
}

export interface StreamHashResult {
  sha256: string;
  sizeBytes: number;
  identity: FileIdentity;
  bytesRead: number;
}

export interface StreamHashTextResult extends StreamHashResult {
  text?: string;
  textTruncated?: boolean;
}

export interface DedupMatch {
  relativePath: string;
  resolvedPath: string;
  identity: FileIdentity;
  insideStudio: boolean;
}

export interface StreamingIoTelemetry {
  onVerifyBytesRead?: (bytes: number, filePath: string) => void;
  onChunkBytesRead?: (bytes: number, filePath: string) => void;
  onDedupDirWalk?: (root: string, fileCount: number) => void;
  onDedupHashRead?: (filePath: string, cacheHit: boolean) => void;
}

const STREAM_CHUNK_SIZE = 256 * 1024;
const MAX_JSON_PARSE_BYTES = 32 * 1024 * 1024;
const MAX_GLB_JSON_CHUNK_BYTES = 32 * 1024 * 1024;
const MAX_FULL_PARSE_CONCURRENCY = 4;

let activeFullParseCount = 0;

export function captureFileIdentityFromStat(st: {
  dev: bigint;
  ino: bigint;
  size: bigint;
  mtimeNs: bigint;
  ctimeNs: bigint;
}): FileIdentity {
  return {
    dev: st.dev,
    ino: st.ino,
    size: st.size,
    mtimeNs: st.mtimeNs,
    ctimeNs: st.ctimeNs,
  };
}

export function sameFileIdentity(
  a: FileIdentity | undefined,
  b: FileIdentity | undefined,
): boolean {
  if (!a || !b) return false;
  return (
    a.dev === b.dev &&
    a.ino === b.ino &&
    a.size === b.size &&
    a.mtimeNs === b.mtimeNs &&
    a.ctimeNs === b.ctimeNs
  );
}

export function serializeFileIdentity(id: FileIdentity): string {
  return `${id.dev}:${id.ino}:${id.size}:${id.mtimeNs}:${id.ctimeNs}`;
}

export function statFileIdentity(filePath: string): FileIdentity {
  const st = statSync(filePath, { bigint: true });
  return captureFileIdentityFromStat(st);
}

export function openFlagsReadNoFollow(): number {
  return (
    fsConstants.O_RDONLY |
    (typeof fsConstants.O_NOFOLLOW === "number" ? fsConstants.O_NOFOLLOW : 0)
  );
}

export function streamHashFile(
  filePath: string,
  options: {
    onBytesRead?: (bytes: number, filePath: string) => void;
    failFn: (message: string, status?: number, code?: string) => never;
    noFollow?: boolean;
  },
): StreamHashResult {
  const flags = options.noFollow
    ? openFlagsReadNoFollow()
    : fsConstants.O_RDONLY;
  let fd: number;
  try {
    fd = openSync(filePath, flags);
  } catch (err) {
    const code = (err as NodeJS.ErrnoException)?.code;
    if (code === "ELOOP") {
      options.failFn(
        "资源文件路径发生符号链接替换",
        409,
        "TRANSFER_SOURCE_CHANGED",
      );
    }
    throw err;
  }
  try {
    const before = fstatSync(fd, { bigint: true });
    if (!before.isFile()) {
      options.failFn("资源文件无效", 404);
    }
    const beforeId = captureFileIdentityFromStat(before);
    const sizeBytes = Number(before.size);
    const hash = createHash("sha256");
    const buf = Buffer.allocUnsafe(
      Math.min(STREAM_CHUNK_SIZE, Math.max(1, sizeBytes)),
    );
    let totalRead = 0;
    while (true) {
      const n = readSync(fd, buf, 0, buf.length, null);
      if (n <= 0) break;
      hash.update(n === buf.length ? buf : buf.subarray(0, n));
      totalRead += n;
      options.onBytesRead?.(n, filePath);
    }
    const after = fstatSync(fd, { bigint: true });
    const afterId = captureFileIdentityFromStat(after);
    if (!sameFileIdentity(beforeId, afterId) || totalRead !== sizeBytes) {
      options.failFn(
        "文件在校验读取期间发生变化，请重试",
        409,
        "TRANSFER_SOURCE_CHANGED",
      );
    }
    return {
      sha256: hash.digest("hex"),
      sizeBytes,
      identity: beforeId,
      bytesRead: totalRead,
    };
  } finally {
    closeSync(fd);
  }
}

export function streamHashAndOptionalText(
  filePath: string,
  options: {
    captureText: boolean;
    maxTextChars?: number;
    onBytesRead?: (bytes: number, filePath: string) => void;
    failFn: (message: string, status?: number, code?: string) => never;
    noFollow?: boolean;
  },
): StreamHashTextResult {
  const flags = options.noFollow
    ? openFlagsReadNoFollow()
    : fsConstants.O_RDONLY;
  const fd = openSync(filePath, flags);
  try {
    const before = fstatSync(fd, { bigint: true });
    if (!before.isFile()) {
      options.failFn("资源文件无效", 404);
    }
    const beforeId = captureFileIdentityFromStat(before);
    const sizeBytes = Number(before.size);
    const hash = createHash("sha256");
    const buf = Buffer.allocUnsafe(
      Math.min(STREAM_CHUNK_SIZE, Math.max(1, sizeBytes)),
    );
    const maxChars = options.maxTextChars ?? 30000;
    const decoder = options.captureText ? new TextDecoder("utf-8") : undefined;
    let text = "";
    let textTruncated = false;
    let totalRead = 0;
    while (true) {
      const n = readSync(fd, buf, 0, buf.length, null);
      if (n <= 0) break;
      const chunk = n === buf.length ? buf : buf.subarray(0, n);
      hash.update(chunk);
      totalRead += n;
      options.onBytesRead?.(n, filePath);
      if (decoder && !textTruncated) {
        const piece = decoder.decode(chunk, { stream: true });
        if (text.length + piece.length > maxChars) {
          text += piece.slice(0, maxChars - text.length);
          textTruncated = true;
        } else {
          text += piece;
        }
      }
    }
    if (decoder && !textTruncated) {
      const tail = decoder.decode();
      if (text.length + tail.length > maxChars) {
        text += tail.slice(0, maxChars - text.length);
        textTruncated = true;
      } else {
        text += tail;
      }
    }
    const after = fstatSync(fd, { bigint: true });
    const afterId = captureFileIdentityFromStat(after);
    if (!sameFileIdentity(beforeId, afterId) || totalRead !== sizeBytes) {
      options.failFn(
        "文件在校验读取期间发生变化，请重试",
        409,
        "TRANSFER_SOURCE_CHANGED",
      );
    }
    return {
      sha256: hash.digest("hex"),
      sizeBytes,
      identity: beforeId,
      bytesRead: totalRead,
      ...(options.captureText ? { text, textTruncated } : {}),
    };
  } finally {
    closeSync(fd);
  }
}

const SOURCE_TEXT_EXTS = new Set([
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

function readExactFromFd(fd: number, length: number, position: number): Buffer {
  const buf = Buffer.allocUnsafe(length);
  let filled = 0;
  while (filled < length) {
    const n = readSync(fd, buf, filled, length - filled, position + filled);
    if (n <= 0) break;
    filled += n;
  }
  return filled === length ? buf : buf.subarray(0, filled);
}

function withFullParseGuard<T>(
  failFn: (message: string, status?: number, code?: string) => never,
  fn: () => T,
): T {
  if (activeFullParseCount >= MAX_FULL_PARSE_CONCURRENCY) {
    failFn(
      "当前完整解析并发已达上限，请稍后重试",
      429,
      "PARSE_CONCURRENCY_LIMIT",
    );
  }
  activeFullParseCount++;
  try {
    return fn();
  } finally {
    activeFullParseCount--;
  }
}

function identifyHeaderByExt(
  ext: string,
  header: Buffer,
  totalLength: number,
  failFn: (message: string, status?: number, code?: string) => never,
): IdentifiedFile | undefined {
  if (ext === ".vrm" || ext === ".vrma") {
    if (totalLength < 20 || header.toString("ascii", 0, 4) !== "glTF")
      failFn("VRM/VRMA 文件头无效");
    return { kind: "model", mime: "model/gltf-binary", role: "runtime" };
  }
  if (ext === ".fbx") {
    if (totalLength < 16) failFn("FBX 文件长度无效");
    return { kind: "model", mime: "application/octet-stream", role: "runtime" };
  }
  if (ext === ".charakit") {
    if (
      totalLength < 4 ||
      !header.subarray(0, 4).equals(Buffer.from([0x50, 0x4b, 0x03, 0x04]))
    )
      failFn("Charakit 归档文件头无效");
    return { kind: "source", mime: "application/zip", role: "source" };
  }
  if (ext === ".blend") {
    if (totalLength < 12 || header.toString("ascii", 0, 7) !== "BLENDER")
      failFn("Blend 文件头无效；压缩 Blend 暂不支持");
    return { kind: "source", mime: "application/octet-stream", role: "source" };
  }
  if (ext === ".npz") {
    if (
      totalLength < 22 ||
      !header.subarray(0, 4).equals(Buffer.from([0x50, 0x4b, 0x03, 0x04]))
    )
      failFn("NPZ 归档文件头无效（需为标准 ZIP/NumPy 归档）");
    return { kind: "source", mime: "application/x-npz", role: "source" };
  }
  const imageMatch =
    (ext === ".png" &&
      header.length >= 8 &&
      header
        .subarray(0, 8)
        .equals(Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]))) ||
    ([".jpg", ".jpeg"].includes(ext) &&
      header.length >= 3 &&
      header[0] === 255 &&
      header[1] === 216 &&
      header[2] === 255) ||
    (ext === ".webp" &&
      header.length >= 12 &&
      header.toString("ascii", 0, 4) === "RIFF" &&
      header.toString("ascii", 8, 12) === "WEBP") ||
    (ext === ".gif" &&
      header.length >= 6 &&
      ["GIF87a", "GIF89a"].includes(header.toString("ascii", 0, 6)));
  if (imageMatch) {
    return {
      kind: "image",
      mime:
        ext === ".jpg" || ext === ".jpeg"
          ? "image/jpeg"
          : `image/${ext.slice(1)}`,
      role: "preview",
    };
  }
  if (
    ext === ".mp4" &&
    header.length >= 8 &&
    header.toString("ascii", 4, 8) === "ftyp"
  )
    return { kind: "video", mime: "video/mp4", role: "source" };
  if (
    ext === ".wav" &&
    header.length >= 12 &&
    header.toString("ascii", 0, 4) === "RIFF" &&
    header.toString("ascii", 8, 12) === "WAVE"
  )
    return { kind: "audio", mime: "audio/wav", role: "source" };
  if (
    ext === ".mp3" &&
    header.length >= 3 &&
    (header.toString("ascii", 0, 3) === "ID3" ||
      (header[0] === 255 && (header[1] & 224) === 224))
  )
    return { kind: "audio", mime: "audio/mpeg", role: "source" };
  if (
    ext === ".webm" &&
    header.length >= 4 &&
    header.subarray(0, 4).equals(Buffer.from([0x1a, 0x45, 0xdf, 0xa3]))
  )
    return { kind: "video", mime: "video/webm", role: "source" };
  if (
    ext === ".ogg" &&
    header.length >= 4 &&
    header.toString("ascii", 0, 4) === "OggS"
  )
    return { kind: "audio", mime: "audio/ogg", role: "source" };
  if (
    ext === ".m4a" &&
    header.length >= 8 &&
    header.toString("ascii", 4, 8) === "ftyp"
  )
    return { kind: "audio", mime: "audio/mp4", role: "source" };
  return undefined;
}

export function identifyFilePath(
  name: string,
  filePath: string,
  sizeBytes: number,
  failFn: (message: string, status?: number, code?: string) => never,
): IdentifiedFile {
  const ext = path.extname(name).toLowerCase();
  const fd = openSync(filePath, fsConstants.O_RDONLY);
  try {
    if (ext === ".glb") {
      if (sizeBytes < 20) failFn("GLB 文件头、版本或长度无效");
      const header = readExactFromFd(fd, 12, 0);
      if (
        header.length < 12 ||
        header.toString("ascii", 0, 4) !== "glTF" ||
        header.readUInt32LE(4) !== 2 ||
        header.readUInt32LE(8) !== sizeBytes
      ) {
        failFn("GLB 文件头、版本或长度无效");
      }
      let offset = 12;
      let first = true;
      while (offset < sizeBytes) {
        if (offset + 8 > sizeBytes) failFn("GLB 数据块不完整");
        const chunkHead = readExactFromFd(fd, 8, offset);
        if (chunkHead.length < 8) failFn("GLB 数据块不完整");
        const len = chunkHead.readUInt32LE(0);
        const type = chunkHead.readUInt32LE(4);
        if (len % 4 !== 0 || offset + 8 + len > sizeBytes) {
          failFn("GLB 数据块长度无效");
        }
        if (first) {
          if (type !== 0x4e4f534a) failFn("GLB 缺少 JSON 数据块");
          if (len > MAX_GLB_JSON_CHUNK_BYTES) {
            failFn("GLB JSON 数据块超过 32 MB 解析上限");
          }
          withFullParseGuard(failFn, () => {
            const jsonBytes = readExactFromFd(fd, len, offset + 8);
            try {
              const doc = JSON.parse(
                jsonBytes.toString("utf8").replace(/\0+$/, ""),
              );
              if (doc.asset?.version !== "2.0") failFn("GLB 资产版本无效");
              for (const item of [
                ...(doc.buffers ?? []),
                ...(doc.images ?? []),
              ]) {
                if (item.uri && !item.uri.startsWith("data:")) {
                  failFn("首版仅支持自包含 GLB，不接受外部文件引用");
                }
              }
            } catch (e) {
              if (e instanceof Error && "status" in e) throw e;
              failFn("GLB JSON 无效");
            }
          });
          first = false;
        }
        offset += 8 + len;
      }
      return { kind: "model", mime: "model/gltf-binary", role: "runtime" };
    }

    const head = readExactFromFd(fd, Math.min(64, sizeBytes), 0);
    const headerIdentified = identifyHeaderByExt(ext, head, sizeBytes, failFn);
    if (headerIdentified) return headerIdentified;

    if ([".md", ".txt", ".json"].includes(ext) || SOURCE_TEXT_EXTS.has(ext)) {
      const isDoc = [".md", ".txt", ".json"].includes(ext);
      const decoder = new TextDecoder("utf-8", { fatal: true });
      const buf = Buffer.allocUnsafe(
        Math.min(64 * 1024, Math.max(1, sizeBytes)),
      );
      let pos = 0;
      while (pos < sizeBytes) {
        const toRead = Math.min(buf.length, sizeBytes - pos);
        const n = readSync(fd, buf, 0, toRead, pos);
        if (n <= 0) break;
        const slice = n === buf.length ? buf : buf.subarray(0, n);
        if (slice.includes(0)) {
          failFn(isDoc ? "文档包含二进制内容" : "源文件包含二进制内容");
        }
        decoder.decode(slice, { stream: true });
        pos += n;
      }
      decoder.decode();

      if (ext === ".json") {
        if (sizeBytes > MAX_JSON_PARSE_BYTES) {
          failFn("JSON 文档超过 32 MB 解析上限");
        }
        withFullParseGuard(failFn, () => {
          const all = readExactFromFd(fd, sizeBytes, 0);
          try {
            JSON.parse(all.toString("utf8"));
          } catch {
            failFn("JSON 文档无法解析");
          }
        });
      }
      return isDoc
        ? { kind: "document", mime: "text/plain", role: "source" }
        : { kind: "source", mime: "text/plain", role: "source" };
    }

    failFn(
      "文件格式无效或尚未支持。可导入 PNG、JPG、WebP、GIF、GLB、未压缩 Blend、MD、TXT、JSON、MP4、WebM、WAV、MP3、OGG、M4A 和常见代码源文件。",
    );
  } finally {
    closeSync(fd);
  }
}

export function copyFileStreamingVerified(
  sourcePath: string,
  destPath: string,
  expectedSha256: string,
  expectedSizeBytes: number,
  failFn: (message: string, status?: number, code?: string) => never,
): void {
  const srcFd = openSync(sourcePath, fsConstants.O_RDONLY);
  let dstFd: number | undefined;
  let success = false;
  try {
    const before = fstatSync(srcFd, { bigint: true });
    if (!before.isFile() || Number(before.size) !== expectedSizeBytes) {
      failFn("源文件在导入期间发生变化，请重试", 409, "IMPORT_SOURCE_CHANGED");
    }
    const beforeId = captureFileIdentityFromStat(before);
    dstFd = openSync(
      destPath,
      fsConstants.O_WRONLY | fsConstants.O_CREAT | fsConstants.O_EXCL,
      0o644,
    );
    const buf = Buffer.allocUnsafe(
      Math.min(STREAM_CHUNK_SIZE, Math.max(1, expectedSizeBytes)),
    );
    const hash = createHash("sha256");
    let copied = 0;
    while (true) {
      const n = readSync(srcFd, buf, 0, buf.length, null);
      if (n <= 0) break;
      const chunk = n === buf.length ? buf : buf.subarray(0, n);
      hash.update(chunk);
      let written = 0;
      while (written < n) {
        written += writeSync(dstFd, chunk, written, n - written);
      }
      copied += n;
    }
    const after = fstatSync(srcFd, { bigint: true });
    if (
      !sameFileIdentity(beforeId, captureFileIdentityFromStat(after)) ||
      copied !== expectedSizeBytes ||
      hash.digest("hex") !== expectedSha256
    ) {
      failFn("源文件在导入期间发生变化，请重试", 409, "IMPORT_SOURCE_CHANGED");
    }
    success = true;
  } finally {
    if (dstFd !== undefined) {
      try {
        closeSync(dstFd);
      } catch {}
    }
    try {
      closeSync(srcFd);
    } catch {}
    if (!success) {
      try {
        unlinkSync(destPath);
      } catch {}
    }
  }
}

interface ScannedCandidate {
  resolved: string;
  rel: string;
  nameLower: string;
  extLower: string;
  insideStudio: boolean;
  identity: FileIdentity;
}

interface WarmHashEntry {
  identity: FileIdentity;
  sha256: string;
}

const MAX_WARM_CACHE_ENTRIES = 10_000;
const MAX_CANDIDATES_PER_LOOKUP = 2_000;

export class ProjectFileDedupIndex {
  private warmHashes = new Map<string, WarmHashEntry>();

  private getOrComputeSha(
    candidate: ScannedCandidate,
    failFn: (message: string, status?: number, code?: string) => never,
    telemetry?: StreamingIoTelemetry,
  ):
    | { sha256: string; fromWarmCache: boolean; identity: FileIdentity }
    | undefined {
    const cached = this.warmHashes.get(candidate.resolved);
    if (cached && sameFileIdentity(cached.identity, candidate.identity)) {
      telemetry?.onDedupHashRead?.(candidate.resolved, true);
      return {
        sha256: cached.sha256,
        fromWarmCache: true,
        identity: cached.identity,
      };
    }
    try {
      const hashed = streamHashFile(candidate.resolved, {
        failFn,
      });
      if (!sameFileIdentity(hashed.identity, candidate.identity)) {
        return undefined;
      }
      if (this.warmHashes.size >= MAX_WARM_CACHE_ENTRIES) {
        const firstKey = this.warmHashes.keys().next().value;
        if (firstKey !== undefined) this.warmHashes.delete(firstKey);
      }
      this.warmHashes.set(candidate.resolved, {
        identity: hashed.identity,
        sha256: hashed.sha256,
      });
      telemetry?.onDedupHashRead?.(candidate.resolved, false);
      return {
        sha256: hashed.sha256,
        fromWarmCache: false,
        identity: hashed.identity,
      };
    } catch {
      return undefined;
    }
  }

  private verifyWarmMatchFresh(
    candidate: ScannedCandidate,
    expectedSha256: string,
    failFn: (message: string, status?: number, code?: string) => never,
  ): FileIdentity | undefined {
    try {
      const fresh = streamHashFile(candidate.resolved, { failFn });
      this.warmHashes.set(candidate.resolved, {
        identity: fresh.identity,
        sha256: fresh.sha256,
      });
      if (
        fresh.sha256 !== expectedSha256 ||
        fresh.sizeBytes !== Number(candidate.identity.size)
      ) {
        return undefined;
      }
      return fresh.identity;
    } catch {
      this.warmHashes.delete(candidate.resolved);
      return undefined;
    }
  }

  /**
   * Walk the project directory tree ONCE for an entire batch of files,
   * preserving the exact precedence semantics of findExistingProjectFile:
   * 1. Exact lowercase filename match outside .game-studio
   * 2. First same-extension match outside .game-studio
   * 3. First exact lowercase filename match inside .game-studio (ONLY if committed in revisions!)
   */
  matchBatch(
    root: string,
    items: Array<{ name: string; sizeBytes: number; sha256: string }>,
    options: {
      isWithinRoot: (root: string, file: string) => string | undefined;
      toRelativePath: (root: string, file: string) => string;
      failFn: (message: string, status?: number, code?: string) => never;
      committedStudioPaths?: ReadonlySet<string>;
      telemetry?: StreamingIoTelemetry;
    },
  ): Array<DedupMatch | undefined> {
    if (!items.length) return [];
    const neededSizes = new Set<number>(items.map((item) => item.sizeBytes));
    const candidatesBySize = new Map<number, ScannedCandidate[]>();
    const realRoot = realpathSync(root);

    options.telemetry?.onDedupDirWalk?.(realRoot, items.length);

    const walk = (dir: string, insideStudio: boolean): void => {
      let entries;
      try {
        entries = readdirSync(dir, { withFileTypes: true });
      } catch {
        return;
      }
      for (const entry of entries) {
        if (entry.name === ".git" || entry.name === "node_modules") continue;
        if (
          !insideStudio &&
          entry.name.startsWith(".") &&
          entry.name !== ".game-studio"
        ) {
          continue;
        }
        if (
          insideStudio &&
          (entry.name === "work" || entry.name === "exports")
        ) {
          continue;
        }
        const full = path.join(dir, entry.name);
        const resolved = options.isWithinRoot(realRoot, full);
        if (!resolved) continue;
        let st;
        try {
          st = statSync(resolved, { bigint: true });
        } catch {
          continue;
        }
        if (st.isDirectory()) {
          walk(resolved, insideStudio || entry.name === ".game-studio");
        } else if (st.isFile()) {
          const sizeNum = Number(st.size);
          if (!neededSizes.has(sizeNum)) continue;
          const rel = options.toRelativePath(realRoot, resolved);
          // P0 #2: Never reuse an uncommitted file inside .game-studio/ from another in-flight transaction.
          if (
            insideStudio &&
            (!options.committedStudioPaths ||
              !options.committedStudioPaths.has(rel))
          ) {
            continue;
          }
          let list = candidatesBySize.get(sizeNum);
          if (!list) {
            list = [];
            candidatesBySize.set(sizeNum, list);
          }
          if (list.length >= MAX_CANDIDATES_PER_LOOKUP) continue;
          list.push({
            resolved,
            rel,
            nameLower: entry.name.toLowerCase(),
            extLower: path.extname(entry.name).toLowerCase(),
            insideStudio,
            identity: captureFileIdentityFromStat(st),
          });
        }
      }
    };

    walk(realRoot, false);

    return items.map((item) => {
      const candidates = candidatesBySize.get(item.sizeBytes);
      if (!candidates?.length) return undefined;
      const targetName = item.name.toLowerCase();
      const targetExt = path.extname(item.name).toLowerCase();
      let projectMatch: DedupMatch | undefined;
      let studioMatch: DedupMatch | undefined;

      for (const cand of candidates) {
        const res = this.getOrComputeSha(
          cand,
          options.failFn,
          options.telemetry,
        );
        if (!res || res.sha256 !== item.sha256) continue;
        const sameName = cand.nameLower === targetName;
        const eligibleExact = !cand.insideStudio && sameName;
        const eligibleProject =
          !cand.insideStudio && !projectMatch && cand.extLower === targetExt;
        const eligibleStudio = cand.insideStudio && sameName && !studioMatch;
        if (!eligibleExact && !eligibleProject && !eligibleStudio) continue;

        let confirmedIdentity: FileIdentity | undefined = res.identity;
        if (res.fromWarmCache) {
          // Verify winning warm-cache match against disk bytes so same-size / same-tick overwrites never drift.
          confirmedIdentity = this.verifyWarmMatchFresh(
            cand,
            item.sha256,
            options.failFn,
          );
          if (!confirmedIdentity) continue;
        }

        const match: DedupMatch = {
          relativePath: cand.rel,
          resolvedPath: cand.resolved,
          identity: confirmedIdentity,
          insideStudio: cand.insideStudio,
        };
        if (eligibleExact) return match;
        if (eligibleProject) projectMatch = match;
        else if (eligibleStudio) studioMatch = match;
      }
      return projectMatch || studioMatch;
    });
  }

  clear() {
    this.warmHashes.clear();
  }
}
