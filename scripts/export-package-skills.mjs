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
import { assertSafePathWithin, isIgnoredSkillEntry } from "./runtime-copy.mjs";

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
    return parsed &&
      typeof parsed.skills === "object" &&
      !Array.isArray(parsed.skills)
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
  const st = lstatSync(markerPath);
  if (st.isSymbolicLink() || !st.isFile()) {
    throw new Error(`Invalid skill marker (not a regular file): ${markerPath}`);
  }
  const parsed = JSON.parse(readFileSync(markerPath, "utf8"));
  return parsed && typeof parsed === "object" && !Array.isArray(parsed)
    ? parsed
    : null;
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
// Validates every path segment against symlinks from repo root, verifies previous managed
// hashes before modifying or removing any file, and skips all rewrites when unchanged.
export function exportPackageSkills(repo = process.cwd(), options = {}) {
  const repoAbs = path.resolve(repo);
  const packages = path.join(repoAbs, "packages");
  const skillsRoot = path.join(repoAbs, "skills");
  const exported = [];
  if (existsSync(packages)) {
    assertSafePathWithin(packages, repoAbs, "packages 根目录");
    // Validate `skills/` directory against symlinks before reading markers or writing anything
    if (existsSync(skillsRoot)) {
      assertSafePathWithin(skillsRoot, repoAbs, "skills 根目录");
    }
    for (const pkg of readdirSync(packages, { withFileTypes: true }).sort(
      (a, b) => codepointSort(a.name, b.name),
    )) {
      if (!pkg.isDirectory()) continue;
      const sourceRoot = path.join(packages, pkg.name, "skills");
      if (!existsSync(sourceRoot)) continue;
      assertSafePathWithin(sourceRoot, packages, `包技能目录 ${pkg.name}`);
      for (const skill of readdirSync(sourceRoot, { withFileTypes: true }).sort(
        (a, b) => codepointSort(a.name, b.name),
      )) {
        if (!skill.isDirectory()) continue;
        const source = path.join(sourceRoot, skill.name);
        assertSafePathWithin(source, sourceRoot, `源包技能 ${skill.name}`);
        if (!existsSync(path.join(source, "SKILL.md"))) continue;
        if (!/^[a-z0-9]+(?:-[a-z0-9]+)*$/.test(skill.name))
          throw new Error(`Invalid package skill name: ${skill.name}`);

        const target = path.join(skillsRoot, skill.name);
        // Reject symlinked `skills/`, symlinked `skills/<name>`, or any realpath escape outside repo BEFORE reading marker!
        assertSafePathWithin(skillsRoot, repoAbs, "skills 根目录");
        assertSafePathWithin(target, skillsRoot, `导出技能目录 ${skill.name}`);

        const relative = path
          .relative(repoAbs, source)
          .split(path.sep)
          .join("/");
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
          const targetStat = lstatSync(target);
          if (targetStat.isSymbolicLink() || !targetStat.isDirectory()) {
            throw new Error(
              `Export target is not a regular directory: ${target}`,
            );
          }
          const existingMarker = readPackageSkillMarker(target);
          if (!existingMarker || existingMarker.source !== relative) {
            throw new Error(
              `Package skill conflicts with an existing skill: ${skill.name}`,
            );
          }

          const targetFiles = collectSkillFiles(target);
          const prevManaged =
            existingMarker.managedFiles &&
            typeof existingMarker.managedFiles === "object" &&
            !Array.isArray(existingMarker.managedFiles)
              ? existingMarker.managedFiles
              : {};

          // Pre-flight check: never overwrite user-modified or unmanaged colliding files!
          const conflicts = [];
          for (const rel of Object.keys(sourceFiles).sort(codepointSort)) {
            if (!(rel in targetFiles)) continue;
            const curHash = targetFiles[rel];
            const nextHash = sourceFiles[rel];
            if (curHash === nextHash) continue;
            const prevHash = prevManaged[rel];
            if (typeof prevHash !== "string") {
              conflicts.push(
                `${rel} (unmanaged file collides with package skill file)`,
              );
            } else if (curHash !== prevHash) {
              conflicts.push(
                `${rel} (user modified exported package skill file)`,
              );
            }
          }
          if (conflicts.length > 0) {
            throw new Error(
              `Refusing to overwrite unmanaged or modified files in exported skill ${skill.name}: ${conflicts.join("; ")}`,
            );
          }

          // Only remove stale files whose previous managed hash is provably unmodified!
          const staleManagedToRemove = [];
          for (const [rel, prevHash] of Object.entries(prevManaged).sort(
            (a, b) => codepointSort(a[0], b[0]),
          )) {
            if (rel in sourceFiles) continue;
            if (rel.includes("..") || path.isAbsolute(rel)) {
              throw new Error(`Invalid path in skill marker: ${rel}`);
            }
            if (!(rel in targetFiles)) continue;
            if (typeof prevHash === "string" && targetFiles[rel] === prevHash) {
              staleManagedToRemove.push(rel);
            }
          }

          const filesToWrite = Object.keys(sourceFiles)
            .sort(codepointSort)
            .filter((rel) => targetFiles[rel] !== sourceFiles[rel]);

          const existingMarkerRaw = readFileSync(marker, "utf8");
          if (
            filesToWrite.length === 0 &&
            staleManagedToRemove.length === 0 &&
            existingMarkerRaw === nextMarkerJson
          ) {
            exported.push({
              name: skill.name,
              source: relative,
              contentDigest,
              unchanged: true,
            });
            continue;
          }

          for (const rel of staleManagedToRemove) {
            const stalePath = path.join(target, rel);
            assertSafePathWithin(stalePath, target, `待删除导出文件 ${rel}`);
            rmSync(stalePath, { force: true });
            removeEmptyParentDirs(path.dirname(stalePath), target);
          }
          for (const rel of filesToWrite) {
            const dstFile = path.join(target, rel);
            assertSafePathWithin(dstFile, target, `待写入导出文件 ${rel}`);
            atomicCopyFile(path.join(source, rel), dstFile);
          }
          if (existingMarkerRaw !== nextMarkerJson) {
            assertSafePathWithin(marker, target, "导出技能标记文件");
            atomicWriteText(marker, nextMarkerJson);
          }
        } else {
          mkdirSync(target, { recursive: true });
          for (const rel of Object.keys(sourceFiles).sort(codepointSort)) {
            const dstFile = path.join(target, rel);
            assertSafePathWithin(dstFile, target, `待写入导出文件 ${rel}`);
            atomicCopyFile(path.join(source, rel), dstFile);
          }
          assertSafePathWithin(marker, target, "导出技能标记文件");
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
    writeControlledSkillsManifest(repoAbs);
  }
  return exported;
}

/**
 * Build the controlled manifest covering all plugin skills: root skills (12) +
 * package-exported skills (1, monster-workflow). Root skills keep clean git trees
 * while still carrying deterministic source IDs and per-file SHA-256 digests.
 */
export function buildControlledSkillsManifest(repo = process.cwd()) {
  const repoAbs = path.resolve(repo);
  const skillsRoot = path.join(repoAbs, "skills");
  const skills = {};
  let rootSkillCount = 0;
  let packageSkillCount = 0;

  if (existsSync(skillsRoot)) {
    assertSafePathWithin(skillsRoot, repoAbs, "skills 根目录");
    const entries = readdirSync(skillsRoot, { withFileTypes: true }).sort(
      (a, b) => codepointSort(a.name, b.name),
    );
    for (const entry of entries) {
      if (!entry.isDirectory()) continue;
      const skillDir = path.join(skillsRoot, entry.name);
      assertSafePathWithin(skillDir, skillsRoot, `技能目录 ${entry.name}`);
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
    aggHash.update(
      `${name}\0${item.kind}\0${item.source}\0${item.contentDigest}\n`,
    );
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
  if (
    !existsSync(outputPath) ||
    readFileSync(outputPath, "utf8") !== serialized
  ) {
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
