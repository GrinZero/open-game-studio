import { createHash } from "node:crypto";
import {
  cpSync,
  existsSync,
  lstatSync,
  mkdirSync,
  readFileSync,
  readdirSync,
  rmSync,
  writeFileSync,
} from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";

export const SKILLS_MANIFEST_RELATIVE_PATH = "dist/skills-manifest.json";
export const SKILL_MARKER_FILE = ".package-skill.json";

function sha256Buffer(buf) {
  return createHash("sha256").update(buf).digest("hex");
}

function isIgnoredSkillEntry(name) {
  return (
    name === SKILL_MARKER_FILE ||
    name === "__pycache__" ||
    name === ".venv" ||
    name === ".blender-venv" ||
    name === "node_modules" ||
    name === ".DS_Store" ||
    name.endsWith(".pyc") ||
    name.endsWith(".pyo")
  );
}

export function collectSkillFiles(skillDir, prefix = "", out = {}) {
  const entries = readdirSync(skillDir, { withFileTypes: true }).sort((a, b) =>
    a.name.localeCompare(b.name),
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
  for (const rel of Object.keys(filesMap).sort()) {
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

// Packages own their skills; the plugin's root skills directory is the install surface.
export function exportPackageSkills(repo = process.cwd(), options = {}) {
  const packages = path.join(repo, "packages");
  const exported = [];
  if (existsSync(packages)) {
    for (const pkg of readdirSync(packages, { withFileTypes: true }).sort((a, b) =>
      a.name.localeCompare(b.name),
    )) {
      if (!pkg.isDirectory()) continue;
      const sourceRoot = path.join(packages, pkg.name, "skills");
      if (!existsSync(sourceRoot)) continue;
      for (const skill of readdirSync(sourceRoot, { withFileTypes: true }).sort((a, b) =>
        a.name.localeCompare(b.name),
      )) {
        if (!skill.isDirectory()) continue;
        const source = path.join(sourceRoot, skill.name);
        if (!existsSync(path.join(source, "SKILL.md"))) continue;
        if (!/^[a-z0-9]+(?:-[a-z0-9]+)*$/.test(skill.name))
          throw new Error(`Invalid package skill name: ${skill.name}`);
        const target = path.join(repo, "skills", skill.name);
        const relative = path.relative(repo, source).split(path.sep).join("/");
        const marker = path.join(target, SKILL_MARKER_FILE);
        if (existsSync(target)) {
          if (
            !existsSync(marker) ||
            JSON.parse(readFileSync(marker, "utf8")).source !== relative
          )
            throw new Error(
              `Package skill conflicts with an existing skill: ${skill.name}`,
            );
          rmSync(target, { recursive: true });
        }
        mkdirSync(path.dirname(target), { recursive: true });
        cpSync(source, target, {
          recursive: true,
          filter: (srcPath) => {
            const base = path.basename(srcPath);
            return !isIgnoredSkillEntry(base);
          },
        });
        const managedFiles = collectSkillFiles(target);
        const contentDigest = computeFilesDigest(managedFiles);
        writeFileSync(
          marker,
          JSON.stringify(
            {
              schemaVersion: 1,
              managedBy: "codex-game-studio",
              kind: "package",
              source: relative,
              contentDigest,
              managedFiles,
            },
            null,
            2,
          ) + "\n",
        );
        exported.push({ name: skill.name, source: relative, contentDigest });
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
      a.name.localeCompare(b.name),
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

  const names = Object.keys(skills).sort();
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
    writeFileSync(outputPath, serialized);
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
