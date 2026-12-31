import path from "node:path";

const ALWAYS_EXCLUDED_SEGMENTS = new Set([
  ".venv",
  ".blender-venv",
  "__pycache__",
  "var",
  ".game-studio",
  "endpoint_registry.json",
  "runtime-update.json",
  "scratch",
]);

function isExcludedSegment(part, entry) {
  if (ALWAYS_EXCLUDED_SEGMENTS.has(part)) return true;
  if (part === "node_modules" && entry !== "node_modules") return true;
  if (part === ".env") return true;
  if (part.startsWith(".env.") && !part.endsWith(".example")) return true;
  if (part.endsWith(".pyc") || part.endsWith(".pyo")) return true;
  return false;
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
  return !parts.some((part) => isExcludedSegment(part, entry));
}

export function isProtectedRuntimeRelativePath(relPath) {
  const normalized = String(relPath || "").replaceAll("\\", "/").replace(/^\/+/, "");
  if (!normalized) return false;
  const parts = normalized.split("/").filter(Boolean);
  const entry = parts[0];
  if (entry === "node_modules") return false;
  return parts.some((part, index) => {
    if (index === 0 && ALWAYS_EXCLUDED_SEGMENTS.has(part)) return true;
    return isExcludedSegment(part, entry);
  });
}
