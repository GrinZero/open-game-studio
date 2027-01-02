import { existsSync, lstatSync, realpathSync } from "node:fs";
import path from "node:path";

export const ALWAYS_EXCLUDED_SEGMENTS = new Set([
  ".venv",
  ".blender-venv",
  "__pycache__",
  "var",
  ".game-studio",
  "endpoint_registry.json",
  "runtime-update.json",
  "scratch",
]);

export function isExcludedRuntimeSegment(part, entry = "") {
  if (!part) return false;
  if (ALWAYS_EXCLUDED_SEGMENTS.has(part)) return true;
  if (part === ".DS_Store") return true;
  if (part === "node_modules" && entry !== "node_modules") return true;
  if (part === ".env") return true;
  if (part.startsWith(".env.") && !part.endsWith(".example")) return true;
  if (part.endsWith(".pyc") || part.endsWith(".pyo")) return true;
  return false;
}

/**
 * Unified skill-entry ignore predicate shared across export, hashing, mirroring,
 * drift checks, backup, and rollback so protected user files never leak into skills.
 */
export function isIgnoredSkillEntry(name) {
  return (
    name === ".package-skill.json" || isExcludedRuntimeSegment(name, "skills")
  );
}

// Python environments, caches, registries, project data and cloud credentials belong to
// the local runtime, never to synced plugin copies or managed backups.
export function runtimeCopyFilter(entry, source, baseDir = process.cwd()) {
  if (entry === "node_modules") return true;
  const entryRoot = path.join(baseDir, entry);
  const relative = path.relative(entryRoot, source);
  if (!relative || relative === ".") return true;
  if (relative.startsWith("..") || path.isAbsolute(relative)) return true;
  const parts = relative.split(path.sep).filter(Boolean);
  return !parts.some((part) => isExcludedRuntimeSegment(part, entry));
}

export function isProtectedRuntimeRelativePath(relPath) {
  const normalized = String(relPath || "")
    .replaceAll("\\", "/")
    .replace(/^\/+/, "");
  if (!normalized) return false;
  const parts = normalized.split("/").filter(Boolean);
  const entry = parts[0];
  if (entry === "node_modules") return false;
  return parts.some((part, index) => {
    if (index === 0 && ALWAYS_EXCLUDED_SEGMENTS.has(part)) return true;
    return isExcludedRuntimeSegment(part, entry);
  });
}

export function isWithinBase(baseReal, targetReal) {
  const rel = path.relative(baseReal, targetReal);
  return rel === "" || (!rel.startsWith("..") && !path.isAbsolute(rel));
}

export function assertNonRootPath(rawPath, label = "路径") {
  if (typeof rawPath !== "string" || !rawPath.trim()) {
    throw new Error(`${label} 不能为空路径`);
  }
  const resolved = path.resolve(rawPath);
  if (resolved === path.parse(resolved).root) {
    throw new Error(`${label} 禁止指向文件系统根目录: ${resolved}`);
  }
  return resolved;
}

/**
 * Validate target path, its parent chain up to `allowedBase` (and root), and nearest
 * existing ancestor realpath. Rejects any symlink segment or path escape outside `allowedBase`.
 */
export function assertSafePathWithin(
  targetPath,
  allowedBase,
  label = "目标路径",
) {
  const absTarget = assertNonRootPath(targetPath, label);
  const absBase = allowedBase
    ? assertNonRootPath(allowedBase, `${label}允许根目录`)
    : path.dirname(absTarget);

  const relCheck = path.relative(absBase, absTarget);
  if (relCheck.startsWith("..") || path.isAbsolute(relCheck)) {
    throw new Error(
      `${label} 越界，不在允许根目录内: ${absTarget} outside ${absBase}`,
    );
  }

  // Check every existing segment along target -> base for symlinks
  let cur = absTarget;
  while (true) {
    if (existsSync(cur)) {
      const st = lstatSync(cur);
      if (st.isSymbolicLink()) {
        throw new Error(`拒绝操作包含符号链接的路径分量: ${cur}`);
      }
    }
    if (cur === absBase) break;
    const parent = path.dirname(cur);
    if (parent === cur) break;
    cur = parent;
  }

  // Check realpath containment on base and nearest existing ancestor of target
  if (existsSync(absBase)) {
    const baseSt = lstatSync(absBase);
    if (baseSt.isSymbolicLink()) {
      throw new Error(`拒绝操作包含符号链接的路径分量: ${absBase}`);
    }
    const baseReal = realpathSync(absBase);
    let existing = absTarget;
    while (!existsSync(existing)) {
      const parent = path.dirname(existing);
      if (parent === existing) break;
      existing = parent;
    }
    if (existsSync(existing)) {
      const existingReal = realpathSync(existing);
      if (!isWithinBase(baseReal, existingReal)) {
        throw new Error(
          `${label} 解析后的真实路径越界: ${existingReal} not within ${baseReal}`,
        );
      }
    }
  }
  return absTarget;
}
