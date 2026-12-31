import { createHash } from "node:crypto";
import {
  cpSync,
  existsSync,
  lstatSync,
  mkdirSync,
  readFileSync,
  readdirSync,
  renameSync,
  rmSync,
  rmdirSync,
  writeFileSync,
} from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { isIgnoredSkillEntry } from "./runtime-copy.mjs";

export const SKILLS_MANIFEST_RELATIVE_PATH = "dist/skills-manifest.json";
export const SKILL_MARKER_FILE = ".package-skill.json";

export const EXPECTED_ROOT_SKILLS = Object.freeze([
  "asset-curation",
  "canvas-authoring",
  "character-reference",
  "character-refinement",
  "character-workflow",
  "frame-overlay-review",
  "game-asset-delivery",
  "game-studio",
  "glb-compress",
  "resource-creation",
  "setup",
  "studio-project",
]);

export const EXPECTED_PACKAGE_SKILLS = Object.freeze({
  "monster-workflow": "packages/monster/skills/monster-workflow",
});

const BUILTIN_BASELINES_PATH = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "legacy-skill-baselines.json",
);

function codepointSort(a, b) {
  return a < b ? -1 : a > b ? 1 : 0;
}

function sha256Buffer(buf) {
  return createHash("sha256").update(buf).digest("hex");
}

export function loadBuiltInLegacySkillBaselines() {
  if (!existsSync(BUILTIN_BASELINES_PATH)) return {};
  try {
    const parsed = JSON.parse(readFileSync(BUILTIN_BASELINES_PATH, "utf8"));
    return parsed && typeof parsed.skills === "object" && !Array.isArray(parsed.skills)
      ? parsed.skills
      : {};
  } catch {
    return {};
  }
}

export function collectSkillFiles(skillDir, prefix = "", out = {}) {
  const entries = readdirSync(skillDir, { withFileTypes: true }).sort((a, b) =>
    codepointSort(a.name, b.name),
  );
  for (const entry of entries) {
    if (isIgnoredSkillEntry(entry.name)) continue;
    const full = path.join(skillDir, entry.name);
    const st = lstatSync(full);
    if (st.isSymbolicLink()) {
      throw new Error(`Refusing symlink inside skill directory: ${full}`);
    }
    const rel = prefix ? `${prefix}/${entry.name}` : entry.name;
    if (st.isDirectory()) {
      collectSkillFiles(full, rel, out);
    } else if (st.isFile()) {
      out[rel] = sha256Buffer(readFileSync(full));
    }
  }
  return out;
}

export function computeFilesDigest(filesMap) {
  const hash = createHash("sha256");
  for (const rel of Object.keys(filesMap).sort(codepointSort)) {
    hash.update(`${rel}\0${filesMap[rel]}\n`);
  }
  return hash.digest("hex");
}

function readPackageSkillMarker(dir) {
  const markerPath = path.join(dir, SKILL_MARKER_FILE);
  if (!existsSync(markerPath)) return null;
  const parsed = JSON.parse(readFileSync(markerPath, "utf8"));
  return parsed && typeof parsed === "object" && !Array.isArray(parsed)
    ? parsed
    : null;
}

function mapsEqual(a, b) {
  const keysA = Object.keys(a).sort(codepointSort);
  const keysB = Object.keys(b).sort(codepointSort);
  if (keysA.length !== keysB.length) return false;
  for (let i = 0; i < keysA.length; i += 1) {
    if (keysA[i] !== keysB[i]) return false;
    if (a[keysA[i]] !== b[keysB[i]]) return false;
  }
  return true;
}

function removeEmptyParentDirs(dirPath, stopAtDir) {
  let cur = path.resolve(dirPath);
  const stop = path.resolve(stopAtDir);
  while (cur !== stop) {
    const rel = path.relative(stop, cur);
    if (!rel || rel.startsWith("..") || path.isAbsolute(rel)) break;
    if (!existsSync(cur)) break;
    const st = lstatSync(cur);
    if (st.isSymbolicLink() || !st.isDirectory()) break;
    if (readdirSync(cur).length > 0) break;
    rmdirSync(cur);
    cur = path.dirname(cur);
  }
}

function atomicCopyFile(srcPath, dstPath) {
  mkdirSync(path.dirname(dstPath), { recursive: true });
  const tmpPath = path.join(
    path.dirname(dstPath),
    `.${path.basename(dstPath)}.tmp-${process.pid}-${Date.now()}-${Math.random().toString(16).slice(2, 8)}`,
  );
  try {
    cpSync(srcPath, tmpPath);
    renameSync(tmpPath, dstPath);
  } catch (error) {
    rmSync(tmpPath, { force: true });
    throw error;
  }
}

function atomicWriteText(dstPath, text) {
  mkdirSync(path.dirname(dstPath), { recursive: true });
  const tmpPath = path.join(
    path.dirname(dstPath),
    `.${path.basename(dstPath)}.tmp-${process.pid}-${Date.now()}-${Math.random().toString(16).slice(2, 8)}`,
  );
  try {
    writeFileSync(tmpPath, text);
    renameSync(tmpPath, dstPath);
  } catch (error) {
    rmSync(tmpPath, { force: true });
    throw error;
  }
}

// Packages own their skills; the plugin's root skills directory is the install surface.
// Performs diff-only updates so repeated invocations rewrite 0 files when unchanged.
export function exportPackageSkills(repo = process.cwd(), options = {}) {
  const packages = path.join(repo, "packages");
  const exported = [];
  if (existsSync(packages)) {
    for (const pkg of readdirSync(packages, { withFileTypes: true }).sort((a, b) =>
      codepointSort(a.name, b.name),
    )) {
      if (!pkg.isDirectory()) continue;
      const sourceRoot = path.join(packages, pkg.name, "skills");
      if (!existsSync(sourceRoot)) continue;
      for (const skill of readdirSync(sourceRoot, { withFileTypes: true }).sort((a, b) =>
        codepointSort(a.name, b.name),
      )) {
        if (!skill.isDirectory()) continue;
        const source = path.join(sourceRoot, skill.name);
        if (!existsSync(path.join(source, "SKILL.md"))) continue;
        if (!/^[a-z0-9]+(?:-[a-z0-9]+)*$/.test(skill.name))
          throw new Error(`Invalid package skill name: ${skill.name}`);
        const target = path.join(repo, "skills", skill.name);
        const relative = path.relative(repo, source).split(path.sep).join("/");
        const marker = path.join(target, SKILL_MARKER_FILE);

        const sourceFiles = collectSkillFiles(source);
        const contentDigest = computeFilesDigest(sourceFiles);
        const nextMarkerJson =
          JSON.stringify(
            {
              schemaVersion: 1,
              managedBy: "codex-game-studio",
              kind: "package",
              source: relative,
              contentDigest,
              managedFiles: sourceFiles,
            },
            null,
            2,
          ) + "\n";

        if (existsSync(target)) {
          if (
            !existsSync(marker) ||
            JSON.parse(readFileSync(marker, "utf8")).source !== relative
          ) {
            throw new Error(
              `Package skill conflicts with an existing skill: ${skill.name}`,
            );
          }
          const targetFiles = collectSkillFiles(target);
          const existingMarkerRaw = readFileSync(marker, "utf8");
          if (
            mapsEqual(sourceFiles, targetFiles) &&
            existingMarkerRaw === nextMarkerJson
          ) {
            // Exact match: 0 rewrites, preserve all inodes & mtimes
            exported.push({
              name: skill.name,
              source: relative,
              contentDigest,
              unchanged: true,
            });
            continue;
          }

          // Diff-based update: remove stale files, copy only changed/added files
          for (const rel of Object.keys(targetFiles).sort(codepointSort)) {
            if (!(rel in sourceFiles)) {
              const stalePath = path.join(target, rel);
              rmSync(stalePath, { force: true });
              removeEmptyParentDirs(path.dirname(stalePath), target);
            }
          }
          for (const rel of Object.keys(sourceFiles).sort(codepointSort)) {
            if (targetFiles[rel] === sourceFiles[rel]) continue;
            atomicCopyFile(path.join(source, rel), path.join(target, rel));
          }
          if (existingMarkerRaw !== nextMarkerJson) {
            atomicWriteText(marker, nextMarkerJson);
          }
        } else {
          mkdirSync(target, { recursive: true });
          for (const rel of Object.keys(sourceFiles).sort(codepointSort)) {
            atomicCopyFile(path.join(source, rel), path.join(target, rel));
          }
          atomicWriteText(marker, nextMarkerJson);
        }

        exported.push({
          name: skill.name,
          source: relative,
          contentDigest,
          unchanged: false,
        });
      }
    }
  }
  if (options.writeManifest !== false) {
    writeControlledSkillsManifest(repo);
  }
  return exported;
}

/**
 * Build the controlled manifest covering all plugin skills: root skills (12) +
 * package-exported skills (1, monster-workflow). Root skills keep clean git trees
 * while still carrying deterministic source IDs and per-file SHA-256 digests.
 */
export function buildControlledSkillsManifest(repo = process.cwd()) {
  const skillsRoot = path.join(repo, "skills");
  const skills = {};
  let rootSkillCount = 0;
  let packageSkillCount = 0;

  if (existsSync(skillsRoot)) {
    const entries = readdirSync(skillsRoot, { withFileTypes: true }).sort((a, b) =>
      codepointSort(a.name, b.name),
    );
    for (const entry of entries) {
      if (!entry.isDirectory()) continue;
      const skillDir = path.join(skillsRoot, entry.name);
      const skillMd = path.join(skillDir, "SKILL.md");
      if (!existsSync(skillMd)) continue;
      if (!/^[a-z0-9]+(?:-[a-z0-9]+)*$/.test(entry.name)) {
        throw new Error(`Invalid skill directory name: ${entry.name}`);
      }
      const marker = readPackageSkillMarker(skillDir);
      const isPackage = Boolean(
        marker &&
          typeof marker.source === "string" &&
          marker.source.startsWith("packages/"),
      );
      const kind = isPackage ? "package" : "root";
      const source = isPackage ? marker.source : `skills/${entry.name}`;
      const files = collectSkillFiles(skillDir);
      const contentDigest = computeFilesDigest(files);
      if (isPackage) packageSkillCount += 1;
      else rootSkillCount += 1;

      skills[entry.name] = {
        name: entry.name,
        kind,
        source,
        relativePath: `skills/${entry.name}`,
        fileCount: Object.keys(files).length,
        contentDigest,
        files,
      };
    }
  }

  const names = Object.keys(skills).sort(codepointSort);
  const aggHash = createHash("sha256");
  for (const name of names) {
    const item = skills[name];
    aggHash.update(`${name}\0${item.kind}\0${item.source}\0${item.contentDigest}\n`);
  }

  return {
    schemaVersion: 1,
    managedBy: "codex-game-studio",
    skillCount: names.length,
    rootSkillCount,
    packageSkillCount,
    digest: aggHash.digest("hex"),
    skills,
  };
}

export function writeControlledSkillsManifest(
  repo = process.cwd(),
  outputPath = path.join(repo, SKILLS_MANIFEST_RELATIVE_PATH),
) {
  const manifest = buildControlledSkillsManifest(repo);
  mkdirSync(path.dirname(outputPath), { recursive: true });
  const serialized = JSON.stringify(manifest, null, 2) + "\n";
  if (!existsSync(outputPath) || readFileSync(outputPath, "utf8") !== serialized) {
    atomicWriteText(outputPath, serialized);
  }
  return manifest;
}

if (
  process.argv[1] &&
  import.meta.url === pathToFileURL(path.resolve(process.argv[1])).href
) {
  const packageSkills = exportPackageSkills();
  const manifest = buildControlledSkillsManifest();
  console.log(
    JSON.stringify({
      packageSkills,
      controlledSkills: {
        skillCount: manifest.skillCount,
        rootSkillCount: manifest.rootSkillCount,
        packageSkillCount: manifest.packageSkillCount,
        digest: manifest.digest,
      },
    }),
  );
}
