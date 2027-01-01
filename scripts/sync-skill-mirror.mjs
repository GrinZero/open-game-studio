import { createHash } from "node:crypto";
import {
  cpSync,
  existsSync,
  lstatSync,
  mkdirSync,
  readFileSync,
  readdirSync,
  realpathSync,
  renameSync,
  rmSync,
  rmdirSync,
  writeFileSync,
} from "node:fs";
import path from "node:path";
import {
  assertNonRootPath,
  assertSafePathWithin,
  isIgnoredSkillEntry,
  isWithinBase,
} from "./runtime-copy.mjs";

export const SKILL_MARKER_FILE = ".package-skill.json";

function codepointSort(a, b) {
  return a < b ? -1 : a > b ? 1 : 0;
}

function sha256Buffer(buf) {
  return createHash("sha256").update(buf).digest("hex");
}

function sha256File(filePath) {
  return sha256Buffer(readFileSync(filePath));
}

export function computeSkillDigest(filesMap) {
  const hash = createHash("sha256");
  for (const rel of Object.keys(filesMap).sort(codepointSort)) {
    hash.update(`${rel}\0${filesMap[rel]}\n`);
  }
  return hash.digest("hex");
}

export function collectFilesRecursive(rootDir, prefix = "", out = {}) {
  const entries = readdirSync(rootDir, { withFileTypes: true }).sort((a, b) =>
    codepointSort(a.name, b.name),
  );
  for (const entry of entries) {
    if (isIgnoredSkillEntry(entry.name)) {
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

export function readMarker(dstDir) {
  const markerPath = path.join(dstDir, SKILL_MARKER_FILE);
  if (!existsSync(markerPath)) return null;
  const st = lstatSync(markerPath);
  if (st.isSymbolicLink() || !st.isFile()) {
    throw new Error(`技能安装标记无效（非普通文件）: ${markerPath}`);
  }
  try {
    const data = JSON.parse(readFileSync(markerPath, "utf8"));
    return data && typeof data === "object" && !Array.isArray(data)
      ? data
      : null;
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

function atomicCopyFile(srcPath, dstPath) {
  const dir = path.dirname(dstPath);
  mkdirSync(dir, { recursive: true });
  const tmpPath = path.join(
    dir,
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

function atomicWriteText(dstPath, content) {
  const dir = path.dirname(dstPath);
  mkdirSync(dir, { recursive: true });
  const tmpPath = path.join(
    dir,
    `.${path.basename(dstPath)}.tmp-${process.pid}-${Date.now()}-${Math.random().toString(16).slice(2, 8)}`,
  );
  try {
    writeFileSync(tmpPath, content);
    renameSync(tmpPath, dstPath);
  } catch (error) {
    rmSync(tmpPath, { force: true });
    throw error;
  }
}

function ensureDirTracked(dirPath, stopAtDir, tracker) {
  const target = path.resolve(dirPath);
  const stop = path.resolve(stopAtDir);
  const missing = [];
  let cur = target;
  while (!existsSync(cur)) {
    missing.push(cur);
    if (cur === stop) break;
    const parent = path.dirname(cur);
    if (parent === cur) break;
    cur = parent;
  }
  for (let i = missing.length - 1; i >= 0; i -= 1) {
    mkdirSync(missing[i]);
    if (tracker?.onMkdir) {
      tracker.onMkdir(missing[i], stop);
    }
  }
}

function markerMatchesSource(marker, expectedSource, skillName) {
  if (!marker || typeof marker.source !== "string") return false;
  if (marker.source === expectedSource) return true;
  if (expectedSource === `skills/${skillName}` && marker.source === skillName) {
    return true;
  }
  return false;
}

/**
 * Determine whether an existing unmarked destination directory can be provably attributed
 * to this plugin (either exact match to incoming source, or exact unmodified match to a
 * known verified historical release baseline). Never adopts modified or unknown directories.
 */
function matchUnmarkedLegacyOwnership(
  dstFilesCurrent,
  srcFiles,
  knownBaselines = [],
) {
  if (!("SKILL.md" in dstFilesCurrent)) {
    return { matched: false, reason: "missing_skill_md" };
  }

  // 1. Exact unmodified match against incoming source (e.g. legacy cpSync of same release)
  const srcKeys = Object.keys(srcFiles);
  const allSrcPresentAndIdentical =
    srcKeys.length > 0 &&
    srcKeys.every((rel) => dstFilesCurrent[rel] === srcFiles[rel]);
  if (allSrcPresentAndIdentical) {
    return {
      matched: true,
      prevManaged: { ...srcFiles },
      reason: "exact_source_match",
    };
  }

  // 2. Exact unmodified match against verified known historical baselines
  for (const baseline of knownBaselines) {
    if (!baseline || typeof baseline !== "object" || Array.isArray(baseline))
      continue;
    const baseFiles =
      baseline.files && typeof baseline.files === "object"
        ? baseline.files
        : baseline;
    const baseKeys = Object.keys(baseFiles);
    if (baseKeys.length === 0 || !("SKILL.md" in baseFiles)) continue;
    if (
      dstFilesCurrent["SKILL.md"] !== baseFiles["SKILL.md"] &&
      dstFilesCurrent["SKILL.md"] !== srcFiles["SKILL.md"]
    ) {
      continue;
    }
    const allBaselineFilesUnmodified = baseKeys.every((rel) => {
      if (!(rel in dstFilesCurrent)) return false;
      return (
        dstFilesCurrent[rel] === baseFiles[rel] ||
        dstFilesCurrent[rel] === srcFiles[rel]
      );
    });
    if (!allBaselineFilesUnmodified) continue;
    return {
      matched: true,
      prevManaged: { ...baseFiles },
      reason: "known_legacy_baseline_match",
    };
  }

  return { matched: false, reason: "unverified_legacy_directory" };
}

/**
 * Pure read-only pre-flight planner for mirroring a single skill directory.
 * Validates all paths, symlinks, markers, ownership, and conflicts BEFORE any disk write.
 */
export function planSkillDirSync(srcDir, dstDir, options = {}) {
  const srcAbs = assertNonRootPath(srcDir, "源技能目录");
  const dstAbs = assertNonRootPath(dstDir, "目标技能目录");
  const allowedBase = options.allowedRoot
    ? assertNonRootPath(options.allowedRoot, "允许根目录")
    : path.dirname(dstAbs);

  // Pre-flight source validation
  if (!existsSync(srcAbs)) throw new Error(`源技能目录不存在: ${srcAbs}`);
  assertSafePathWithin(srcAbs, path.dirname(srcAbs), "源技能目录");
  const srcStat = lstatSync(srcAbs);
  if (!srcStat.isDirectory()) throw new Error(`源技能路径不是目录: ${srcAbs}`);
  const skillMdPath = path.join(srcAbs, "SKILL.md");
  if (
    !existsSync(skillMdPath) ||
    lstatSync(skillMdPath).isSymbolicLink() ||
    !lstatSync(skillMdPath).isFile()
  ) {
    throw new Error(`源技能目录缺少有效的 SKILL.md: ${srcAbs}`);
  }

  // Pre-flight destination validation (reject symlinked destination or parent chain inside allowedBase)
  assertSafePathWithin(dstAbs, allowedBase, "目标技能目录");
  if (existsSync(allowedBase) && existsSync(dstAbs)) {
    const allowedReal = realpathSync(allowedBase);
    const dstReal = realpathSync(dstAbs);
    if (!isWithinBase(allowedReal, dstReal) || dstReal === allowedReal) {
      throw new Error(
        `目标技能目录越界或等于允许根目录: ${dstReal} not strictly inside ${allowedReal}`,
      );
    }
    if (!lstatSync(dstAbs).isDirectory()) {
      throw new Error(`目标技能路径不是普通目录: ${dstAbs}`);
    }
  }

  const skillName = options.skillName || path.basename(srcAbs);
  const srcMarker = readMarker(srcAbs);
  const expectedSource = options.sourceId || srcMarker?.source || skillName;

  const srcFiles = collectFilesRecursive(srcAbs);
  const contentDigest = computeSkillDigest(srcFiles);
  const existedBefore = existsSync(dstAbs);
  let dstFilesCurrent = {};
  let prevManaged = {};
  let existingMarker = null;
  let adoptedLegacy = false;
  const filesToRemove = [];
  const skippedUserFiles = [];

  if (existedBefore) {
    // Always validate marker JSON and check for symlinks inside existing target
    existingMarker = readMarker(dstAbs);
    dstFilesCurrent = collectFilesRecursive(dstAbs);

    if (existingMarker) {
      if (!markerMatchesSource(existingMarker, expectedSource, skillName)) {
        const message = `拒绝覆盖非本工具管理或来源不匹配的技能目录: ${dstAbs} (expected=${expectedSource}, actual=${existingMarker.source || "none"})`;
        if (options.onConflict === "preserve") {
          return {
            skill: skillName,
            srcAbs,
            dstAbs,
            allowedBase,
            source: expectedSource,
            status: "conflict_preserved",
            existedBefore,
            adoptedLegacy: false,
            contentDigest,
            conflicts: [message],
            filesToWrite: [],
            unchangedFiles: [],
            filesToRemove: [],
            skippedUserFiles: [],
            markerWrite: null,
            driftDetected: true,
          };
        }
        throw new Error(message);
      }
      prevManaged =
        existingMarker.managedFiles &&
        typeof existingMarker.managedFiles === "object" &&
        !Array.isArray(existingMarker.managedFiles)
          ? existingMarker.managedFiles
          : {};
    } else {
      const canAdopt =
        Boolean(options.allowLegacyAdoption) && !options.requireExplicitMarker;
      const legacyMatch = canAdopt
        ? matchUnmarkedLegacyOwnership(
            dstFilesCurrent,
            srcFiles,
            options.knownBaselines || [],
          )
        : { matched: false, reason: "unmarked_directory" };

      if (!legacyMatch.matched) {
        const message = `拒绝覆盖非本工具管理或来源不匹配的技能目录: ${dstAbs} (expected=${expectedSource}, actual=none, reason=${legacyMatch.reason})`;
        if (options.onConflict === "preserve") {
          return {
            skill: skillName,
            srcAbs,
            dstAbs,
            allowedBase,
            source: expectedSource,
            status: "conflict_preserved",
            existedBefore,
            adoptedLegacy: false,
            contentDigest,
            conflicts: [message],
            filesToWrite: [],
            unchangedFiles: [],
            filesToRemove: [],
            skippedUserFiles: [],
            markerWrite: null,
            driftDetected: true,
          };
        }
        throw new Error(message);
      }
      prevManaged = legacyMatch.prevManaged;
      adoptedLegacy = true;
    }

    const dstReal = realpathSync(dstAbs);

    // Pre-flight overwrite conflict check BEFORE any write or delete!
    const conflicts = [];
    for (const rel of Object.keys(srcFiles).sort(codepointSort)) {
      if (!(rel in dstFilesCurrent)) continue;
      const curHash = dstFilesCurrent[rel];
      const nextHash = srcFiles[rel];
      if (curHash === nextHash) continue;
      const prevHash = prevManaged[rel];
      if (typeof prevHash !== "string") {
        conflicts.push(
          `${rel} (unmanaged user file collides with incoming file)`,
        );
      } else if (curHash !== prevHash) {
        conflicts.push(`${rel} (user modified managed file)`);
      }
    }
    if (conflicts.length > 0 && !options.force) {
      if (options.onConflict === "preserve") {
        return {
          skill: skillName,
          srcAbs,
          dstAbs,
          allowedBase,
          source: expectedSource,
          status: "conflict_preserved",
          existedBefore,
          adoptedLegacy: false,
          contentDigest,
          conflicts,
          filesToWrite: [],
          unchangedFiles: [],
          filesToRemove: [],
          skippedUserFiles: [],
          markerWrite: null,
          driftDetected: true,
        };
      }
      throw new Error(
        `检测到目标目录文件冲突，已中止同步且未做任何修改或删除: ${conflicts.join("; ")}`,
      );
    }

    for (const [rel, prevHash] of Object.entries(prevManaged).sort((a, b) =>
      codepointSort(a[0], b[0]),
    )) {
      if (rel in srcFiles) continue;
      if (rel.includes("..") || path.isAbsolute(rel)) {
        throw new Error(`安装清单包含非法路径: ${rel}`);
      }
      const fullDst = path.join(dstAbs, rel);
      if (!existsSync(fullDst)) continue;
      assertSafePathWithin(fullDst, dstAbs, `待删除技能文件 ${rel}`);
      const fullReal = realpathSync(fullDst);
      if (!isWithinBase(dstReal, fullReal)) {
        throw new Error(`拒绝删除越界文件: ${fullReal}`);
      }
      const curHash = dstFilesCurrent[rel];
      if (typeof prevHash === "string" && curHash === prevHash) {
        filesToRemove.push({ rel, dstPath: fullDst });
      } else {
        skippedUserFiles.push(rel);
      }
    }
  }

  const filesToWrite = [];
  const unchangedFiles = [];
  for (const rel of Object.keys(srcFiles).sort(codepointSort)) {
    const s = path.join(srcAbs, rel);
    const d = path.join(dstAbs, rel);
    if (existedBefore) {
      assertSafePathWithin(d, dstAbs, `目标技能文件 ${rel}`);
    }
    if (
      existedBefore &&
      dstFilesCurrent[rel] === srcFiles[rel] &&
      existsSync(d)
    ) {
      unchangedFiles.push(rel);
      continue;
    }
    filesToWrite.push({
      rel,
      srcPath: s,
      dstPath: d,
      existedBefore: existedBefore && existsSync(d),
      sha256: srcFiles[rel],
    });
  }

  const nextMarker = {
    schemaVersion: 1,
    managedBy: "codex-game-studio",
    source: expectedSource,
    contentDigest,
    managedFiles: srcFiles,
  };
  const nextMarkerJson = JSON.stringify(nextMarker, null, 2) + "\n";
  const markerPath = path.join(dstAbs, SKILL_MARKER_FILE);
  const markerExistedBefore = existedBefore && existsSync(markerPath);
  const existingMarkerRaw = markerExistedBefore
    ? readFileSync(markerPath, "utf8")
    : null;
  const markerWrite =
    existingMarkerRaw !== nextMarkerJson
      ? {
          dstPath: markerPath,
          existedBefore: markerExistedBefore,
          content: nextMarkerJson,
        }
      : null;

  const status = !existedBefore
    ? "added"
    : filesToWrite.length > 0 || filesToRemove.length > 0
      ? "updated"
      : "unchanged";

  return {
    skill: skillName,
    srcAbs,
    dstAbs,
    allowedBase,
    source: expectedSource,
    status,
    existedBefore,
    adoptedLegacy,
    contentDigest,
    conflicts: [],
    filesToWrite,
    unchangedFiles,
    filesToRemove,
    skippedUserFiles,
    markerWrite,
    driftDetected: status !== "unchanged" || adoptedLegacy,
  };
}

/**
 * Execute a pre-flighted single-skill plan, reporting every single-file mutation and
 * created directory to an optional transactional tracker for exact reverse-undo rollback.
 * Never touches `conflict_preserved`, `unchanged`, or `skipped_missing` targets.
 */
export function applySkillDirPlan(plan, tracker = null) {
  if (
    plan.status === "conflict_preserved" ||
    plan.status === "skipped_missing" ||
    (plan.filesToWrite.length === 0 &&
      plan.filesToRemove.length === 0 &&
      !plan.markerWrite)
  ) {
    return {
      source: plan.source,
      status: plan.status,
      writtenFiles: [],
      unchangedFiles: [...plan.unchangedFiles],
      removedFiles: [],
      skippedUserFiles: [...plan.skippedUserFiles],
      conflicts: [...plan.conflicts],
      contentDigest: plan.contentDigest,
      adoptedLegacy: plan.adoptedLegacy,
      markerWritten: false,
      driftDetected: plan.driftDetected,
    };
  }

  if (!existsSync(plan.dstAbs)) {
    ensureDirTracked(plan.dstAbs, plan.allowedBase, tracker);
  }

  const removedFiles = [];
  for (const item of plan.filesToRemove) {
    assertSafePathWithin(
      item.dstPath,
      plan.dstAbs,
      `待删除技能文件 ${item.rel}`,
    );
    if (tracker?.beforeMutateFile) {
      tracker.beforeMutateFile(item.dstPath, plan.dstAbs);
    }
    rmSync(item.dstPath);
    removeEmptyParentDirs(path.dirname(item.dstPath), plan.dstAbs);
    removedFiles.push(item.rel);
  }

  const writtenFiles = [];
  for (const item of plan.filesToWrite) {
    assertSafePathWithin(
      item.dstPath,
      plan.dstAbs,
      `待写入技能文件 ${item.rel}`,
    );
    ensureDirTracked(path.dirname(item.dstPath), plan.dstAbs, tracker);
    if (tracker?.beforeMutateFile) {
      tracker.beforeMutateFile(item.dstPath, plan.dstAbs);
    }
    atomicCopyFile(item.srcPath, item.dstPath);
    writtenFiles.push(item.rel);
  }

  let markerWritten = false;
  if (plan.markerWrite) {
    assertSafePathWithin(plan.markerWrite.dstPath, plan.dstAbs, "技能标记文件");
    if (tracker?.beforeMutateFile) {
      tracker.beforeMutateFile(plan.markerWrite.dstPath, plan.dstAbs);
    }
    atomicWriteText(plan.markerWrite.dstPath, plan.markerWrite.content);
    markerWritten = true;
  }

  return {
    source: plan.source,
    status: plan.status,
    writtenFiles,
    unchangedFiles: [...plan.unchangedFiles],
    removedFiles,
    skippedUserFiles: [...plan.skippedUserFiles],
    conflicts: [],
    contentDigest: plan.contentDigest,
    adoptedLegacy: plan.adoptedLegacy,
    markerWritten,
    driftDetected: plan.driftDetected,
  };
}

/**
 * Safely mirror a single managed skill directory into `dstDir`.
 */
export function mirrorSkillDir(srcDir, dstDir, options = {}) {
  const plan = planSkillDirSync(srcDir, dstDir, options);
  return applySkillDirPlan(plan);
}

/**
 * Inspect target skills directory against a controlled skills manifest without modifying disk.
 * Detects missing skills, content drift (even when version string is unchanged), and stale files.
 */
export function detectSkillsDrift(manifest, dstSkillsRoot, options = {}) {
  const dstRoot = assertNonRootPath(dstSkillsRoot, "目标 skills 根目录");
  const requireMarkers = options.requireMarkers !== false;
  const skills = manifest?.skills || {};
  const entries = [];
  let driftedCount = 0;

  for (const name of Object.keys(skills).sort(codepointSort)) {
    const expected = skills[name];
    const dstDir = path.join(dstRoot, name);
    if (!existsSync(dstDir)) {
      driftedCount += 1;
      entries.push({
        skill: name,
        source: expected.source,
        status: "missing",
        expectedDigest: expected.contentDigest,
        actualDigest: null,
        driftedFiles: Object.keys(expected.files || {}).sort(codepointSort),
      });
      continue;
    }
    const marker = readMarker(dstDir);
    const actualFiles = collectFilesRecursive(dstDir);
    const expectedFiles = expected.files || {};
    const driftedFiles = [];
    for (const rel of Object.keys(expectedFiles).sort(codepointSort)) {
      if (actualFiles[rel] !== expectedFiles[rel]) {
        driftedFiles.push(rel);
      }
    }
    const prevManaged = marker?.managedFiles || {};
    for (const rel of Object.keys(prevManaged).sort(codepointSort)) {
      if (!(rel in expectedFiles) && rel in actualFiles) {
        driftedFiles.push(rel);
      }
    }
    const actualDigest = computeSkillDigest(actualFiles);
    const sourceMismatch = requireMarkers
      ? !marker || !markerMatchesSource(marker, expected.source, name)
      : false;
    const markerDigestMismatch = requireMarkers
      ? marker?.contentDigest !== expected.contentDigest
      : false;
    const hasDrift =
      driftedFiles.length > 0 || sourceMismatch || markerDigestMismatch;
    if (hasDrift) driftedCount += 1;
    entries.push({
      skill: name,
      source: expected.source,
      status: hasDrift ? "drifted" : "in_sync",
      markerPresent: Boolean(marker),
      sourceMismatch,
      expectedDigest: expected.contentDigest,
      actualDigest,
      driftedFiles,
    });
  }

  return {
    skillCount: entries.length,
    driftedCount,
    inSync: driftedCount === 0,
    skills: entries,
  };
}

/**
 * Pure read-only pre-flight planner for an entire skills root directory.
 * Validates EVERY target skill (symlinks, markers, ownership, conflicts) before any write.
 */
export function planSkillsRootSync(srcSkillsRoot, dstSkillsRoot, options = {}) {
  const srcRoot = assertNonRootPath(srcSkillsRoot, "源 skills 根目录");
  const dstRoot = assertNonRootPath(dstSkillsRoot, "目标 skills 根目录");
  const allowedRoot = options.allowedRoot || path.dirname(dstRoot);
  assertSafePathWithin(dstRoot, allowedRoot, "目标 skills 根目录");
  if (!existsSync(srcRoot)) return [];

  const manifestSkills = options.manifest?.skills || null;
  const knownLegacyBaselines = options.knownLegacyBaselines || {};
  const plans = [];

  const skillNames = manifestSkills
    ? Object.keys(manifestSkills).sort(codepointSort)
    : readdirSync(srcRoot, { withFileTypes: true })
        .filter((entry) => entry.isDirectory())
        .map((entry) => entry.name)
        .sort(codepointSort);

  for (const name of skillNames) {
    const s = path.join(srcRoot, name);
    if (!existsSync(path.join(s, "SKILL.md"))) continue;
    const d = path.join(dstRoot, name);
    const manifestEntry = manifestSkills?.[name] || null;
    const srcMarker = readMarker(s);
    const expectedSource =
      manifestEntry?.source ||
      srcMarker?.source ||
      (manifestSkills ? `skills/${name}` : name);

    if (options.onlyExisting && !existsSync(d)) {
      if (options.reportAll) {
        plans.push({
          skill: name,
          srcAbs: path.resolve(s),
          dstAbs: path.resolve(d),
          allowedBase: dstRoot,
          source: expectedSource,
          status: "skipped_missing",
          existedBefore: false,
          adoptedLegacy: false,
          contentDigest: manifestEntry?.contentDigest || null,
          conflicts: [],
          filesToWrite: [],
          unchangedFiles: [],
          filesToRemove: [],
          skippedUserFiles: [],
          markerWrite: null,
          driftDetected: false,
        });
      }
      continue;
    }

    // Global shared directories (e.g. ~/.agents/skills) ONLY sync explicitly managed skills.
    if (options.requireExplicitMarker && existsSync(d)) {
      assertSafePathWithin(d, dstRoot, `全局目标技能目录 ${name}`);
      // Always validate marker JSON integrity in pre-flight even for global targets
      const m = readMarker(d);
      if (!markerMatchesSource(m, expectedSource, name)) {
        if (options.reportAll) {
          plans.push({
            skill: name,
            srcAbs: path.resolve(s),
            dstAbs: path.resolve(d),
            allowedBase: dstRoot,
            source: expectedSource,
            status: "conflict_preserved",
            existedBefore: true,
            adoptedLegacy: false,
            contentDigest: manifestEntry?.contentDigest || null,
            conflicts: [
              `全局目录中技能未受本工具托管或来源不匹配，已保留原样: ${d} (expected=${expectedSource}, actual=${m?.source || "none"})`,
            ],
            filesToWrite: [],
            unchangedFiles: [],
            filesToRemove: [],
            skippedUserFiles: [],
            markerWrite: null,
            driftDetected: false,
          });
        }
        continue;
      }
    }

    // Legacy `skipUnmanaged` behavior (when no controlled manifest is supplied)
    if (options.skipUnmanaged && !manifestSkills && existsSync(d)) {
      assertSafePathWithin(d, dstRoot, `目标技能目录 ${name}`);
      const m = readMarker(d);
      if (!m || !srcMarker || m.source !== srcMarker.source) continue;
    }

    const baselinesForSkill = Array.isArray(knownLegacyBaselines[name])
      ? knownLegacyBaselines[name]
      : knownLegacyBaselines[name]
        ? [knownLegacyBaselines[name]]
        : [];

    plans.push(
      planSkillDirSync(s, d, {
        allowedRoot: dstRoot,
        skillName: name,
        sourceId: expectedSource,
        force: options.force,
        allowLegacyAdoption:
          options.allowLegacyAdoption ??
          Boolean(manifestSkills && !options.requireExplicitMarker),
        requireExplicitMarker: Boolean(options.requireExplicitMarker),
        knownBaselines: baselinesForSkill,
        onConflict:
          options.onConflict || (manifestSkills ? "preserve" : "throw"),
      }),
    );
  }
  return plans;
}

/**
 * Mirror every managed skill directory from `srcSkillsRoot` into `dstSkillsRoot`.
 * Pre-flights every skill first before applying any write.
 */
export function syncSkillsRoot(srcSkillsRoot, dstSkillsRoot, options = {}) {
  const plans = planSkillsRootSync(srcSkillsRoot, dstSkillsRoot, options);
  return plans.map((plan) => ({
    skill: plan.skill,
    ...applySkillDirPlan(plan),
  }));
}
