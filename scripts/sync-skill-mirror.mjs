import { createHash } from "node:crypto";
import {
  cpSync,
  existsSync,
  lstatSync,
  mkdirSync,
  readFileSync,
  readdirSync,
  realpathSync,
  rmSync,
  rmdirSync,
  writeFileSync,
} from "node:fs";
import path from "node:path";

export const SKILL_MARKER_FILE = ".package-skill.json";

function sha256File(filePath) {
  return createHash("sha256").update(readFileSync(filePath)).digest("hex");
}

function isWithinBase(baseReal, targetReal) {
  const rel = path.relative(baseReal, targetReal);
  return rel === "" || (!rel.startsWith("..") && !path.isAbsolute(rel));
}

function assertNonRootPath(rawPath, label) {
  if (typeof rawPath !== "string" || !rawPath.trim()) {
    throw new Error(`${label} 不能为空路径`);
  }
  const resolved = path.resolve(rawPath);
  if (resolved === path.parse(resolved).root) {
    throw new Error(`${label} 禁止指向文件系统根目录: ${resolved}`);
  }
  return resolved;
}

function assertNoSymlinkSegments(targetPath, stopAtBase) {
  const absTarget = path.resolve(targetPath);
  const absBase = stopAtBase ? path.resolve(stopAtBase) : path.parse(absTarget).root;
  let current = absTarget;
  while (true) {
    if (existsSync(current)) {
      const st = lstatSync(current);
      if (st.isSymbolicLink()) {
        throw new Error(`拒绝操作包含符号链接的路径分量: ${current}`);
      }
    }
    if (current === absBase) break;
    const parent = path.dirname(current);
    if (parent === current) break;
    current = parent;
  }
}

function collectFilesRecursive(rootDir, prefix = "", out = {}) {
  for (const entry of readdirSync(rootDir, { withFileTypes: true })) {
    if (entry.name === SKILL_MARKER_FILE || entry.name === "__pycache__" || entry.name.endsWith(".pyc")) {
      continue;
    }
    const full = path.join(rootDir, entry.name);
    const st = lstatSync(full);
    if (st.isSymbolicLink()) {
      throw new Error(`拒绝操作包含符号链接的文件或目录: ${full}`);
    }
    const rel = prefix ? `${prefix}/${entry.name}` : entry.name;
    if (st.isDirectory()) {
      collectFilesRecursive(full, rel, out);
    } else if (st.isFile()) {
      out[rel] = sha256File(full);
    }
  }
  return out;
}

function readMarker(dstDir) {
  const markerPath = path.join(dstDir, SKILL_MARKER_FILE);
  if (!existsSync(markerPath)) return null;
  const st = lstatSync(markerPath);
  if (st.isSymbolicLink() || !st.isFile()) {
    throw new Error(`技能安装标记无效（非普通文件）: ${markerPath}`);
  }
  try {
    const data = JSON.parse(readFileSync(markerPath, "utf8"));
    return data && typeof data === "object" && !Array.isArray(data) ? data : null;
  } catch {
    throw new Error(`技能安装标记 JSON 损坏: ${markerPath}`);
  }
}

function removeEmptyParentDirs(dirPath, stopAtDir) {
  let cur = path.resolve(dirPath);
  const stop = path.resolve(stopAtDir);
  while (cur !== stop && isWithinBase(stop, cur)) {
    if (!existsSync(cur)) break;
    const st = lstatSync(cur);
    if (st.isSymbolicLink() || !st.isDirectory()) break;
    if (readdirSync(cur).length > 0) break;
    rmdirSync(cur);
    cur = path.dirname(cur);
  }
}

/**
 * Safely mirror a single package skill directory into `dstDir`.
 *
 * Security invariants:
 * - Rejects empty/root paths, missing `SKILL.md` in source, any symlink segment on source/dest/entries,
 *   and realpath escapes outside `allowedRoot`.
 * - Requires matching `.package-skill.json` ownership (`source`) before modifying an existing target.
 * - Only removes files explicitly listed in the previous `managedFiles` manifest whose on-disk SHA-256
 *   still matches (never deletes user-owned or user-modified files).
 */
export function mirrorSkillDir(srcDir, dstDir, options = {}) {
  const srcAbs = assertNonRootPath(srcDir, "源技能目录");
  const dstAbs = assertNonRootPath(dstDir, "目标技能目录");
  const allowedBase = options.allowedRoot
    ? assertNonRootPath(options.allowedRoot, "允许根目录")
    : path.dirname(dstAbs);

  // Pre-flight source validation
  if (!existsSync(srcAbs)) throw new Error(`源技能目录不存在: ${srcAbs}`);
  assertNoSymlinkSegments(srcAbs, path.dirname(srcAbs));
  const srcStat = lstatSync(srcAbs);
  if (!srcStat.isDirectory()) throw new Error(`源技能路径不是目录: ${srcAbs}`);
  const skillMdPath = path.join(srcAbs, "SKILL.md");
  if (!existsSync(skillMdPath) || lstatSync(skillMdPath).isSymbolicLink() || !lstatSync(skillMdPath).isFile()) {
    throw new Error(`源技能目录缺少有效的 SKILL.md: ${srcAbs}`);
  }

  // Pre-flight destination validation (reject symlinked destination or parent chain inside allowedBase)
  assertNoSymlinkSegments(dstAbs, allowedBase);
  if (existsSync(allowedBase)) {
    const allowedReal = realpathSync(allowedBase);
    if (existsSync(dstAbs)) {
      const dstReal = realpathSync(dstAbs);
      if (!isWithinBase(allowedReal, dstReal) || dstReal === allowedReal) {
        throw new Error(`目标技能目录越界或等于允许根目录: ${dstReal} not strictly inside ${allowedReal}`);
      }
      if (!lstatSync(dstAbs).isDirectory()) {
        throw new Error(`目标技能路径不是普通目录: ${dstAbs}`);
      }
    }
  }

  const expectedSource =
    options.sourceId ||
    readMarker(srcAbs)?.source ||
    path.basename(srcAbs);

  const srcFiles = collectFilesRecursive(srcAbs);
  const removedFiles = [];
  const skippedUserFiles = [];
  const writtenFiles = [];

  if (existsSync(dstAbs)) {
    const marker = readMarker(dstAbs);
    if (!marker || marker.source !== expectedSource) {
      throw new Error(
        `拒绝覆盖非本工具管理或来源不匹配的技能目录: ${dstAbs} (expected=${expectedSource}, actual=${marker?.source || "none"})`,
      );
    }
    const dstReal = realpathSync(dstAbs);
    const prevManaged =
      marker.managedFiles && typeof marker.managedFiles === "object" && !Array.isArray(marker.managedFiles)
        ? marker.managedFiles
        : {};

    // Verify no symlink exists inside dst before mutating anything
    const dstFilesCurrent = collectFilesRecursive(dstAbs);

    // Pre-flight overwrite conflict check BEFORE any write or delete!
    const conflicts = [];
    for (const rel of Object.keys(srcFiles).sort()) {
      if (!(rel in dstFilesCurrent)) continue;
      const curHash = dstFilesCurrent[rel];
      const nextHash = srcFiles[rel];
      if (curHash === nextHash) continue; // Identical content: safe no-op
      const prevHash = prevManaged[rel];
      if (typeof prevHash !== "string") {
        conflicts.push(`${rel} (unmanaged user file collides with incoming file)`);
      } else if (curHash !== prevHash) {
        conflicts.push(`${rel} (user modified managed file)`);
      }
    }
    if (conflicts.length > 0 && !options.force) {
      throw new Error(
        `检测到目标目录文件冲突，已中止同步且未做任何修改或删除: ${conflicts.join("; ")}`,
      );
    }

    for (const [rel, prevHash] of Object.entries(prevManaged)) {
      if (rel in srcFiles) continue;
      if (rel.includes("..") || path.isAbsolute(rel)) {
        throw new Error(`安装清单包含非法路径: ${rel}`);
      }
      const fullDst = path.join(dstAbs, rel);
      if (!existsSync(fullDst)) continue;
      assertNoSymlinkSegments(fullDst, dstAbs);
      const fullReal = realpathSync(fullDst);
      if (!isWithinBase(dstReal, fullReal)) {
        throw new Error(`拒绝删除越界文件: ${fullReal}`);
      }
      const curHash = dstFilesCurrent[rel];
      if (typeof prevHash === "string" && curHash === prevHash) {
        rmSync(fullDst);
        removeEmptyParentDirs(path.dirname(fullDst), dstAbs);
        removedFiles.push(rel);
      } else {
        skippedUserFiles.push(rel);
      }
    }
  } else {
    mkdirSync(dstAbs, { recursive: true });
  }

  for (const rel of Object.keys(srcFiles).sort()) {
    const s = path.join(srcAbs, rel);
    const d = path.join(dstAbs, rel);
    assertNoSymlinkSegments(d, dstAbs);
    mkdirSync(path.dirname(d), { recursive: true });
    cpSync(s, d);
    writtenFiles.push(rel);
  }

  const nextMarker = {
    source: expectedSource,
    managedFiles: srcFiles,
  };
  writeFileSync(
    path.join(dstAbs, SKILL_MARKER_FILE),
    JSON.stringify(nextMarker, null, 2) + "\n",
  );

  return {
    source: expectedSource,
    writtenFiles,
    removedFiles,
    skippedUserFiles,
  };
}

/**
 * Mirror every managed skill directory from `srcSkillsRoot` into `dstSkillsRoot`.
 * Only touches skills that exist in `srcSkillsRoot` with a valid `SKILL.md` and matching ownership.
 */
export function syncSkillsRoot(srcSkillsRoot, dstSkillsRoot, options = {}) {
  const srcRoot = assertNonRootPath(srcSkillsRoot, "源 skills 根目录");
  const dstRoot = assertNonRootPath(dstSkillsRoot, "目标 skills 根目录");
  assertNoSymlinkSegments(dstRoot, options.allowedRoot || path.dirname(dstRoot));
  if (!existsSync(srcRoot)) return [];
  const results = [];
  for (const entry of readdirSync(srcRoot, { withFileTypes: true })) {
    if (!entry.isDirectory()) continue;
    const s = path.join(srcRoot, entry.name);
    if (!existsSync(path.join(s, "SKILL.md"))) continue;
    const d = path.join(dstRoot, entry.name);
    if (options.onlyExisting && !existsSync(d)) continue;
    // Skip non-package skills cleanly if not managed by this tool when syncing a shared root
    if (options.skipUnmanaged && existsSync(d)) {
      const m = readMarker(d);
      const srcMarker = readMarker(s);
      if (!m || !srcMarker || m.source !== srcMarker.source) continue;
    }
    results.push({
      skill: entry.name,
      ...mirrorSkillDir(s, d, {
        allowedRoot: dstRoot,
        sourceId: readMarker(s)?.source || entry.name,
      }),
    });
  }
  return results;
}
