// Manifest-driven, pre-flighted, single-file-backup, atomic & rollback-capable hot sync.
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
import { spawnSync } from "node:child_process";
import os from "node:os";
import path from "node:path";
import { pathToFileURL } from "node:url";
import {
  assertSafePathWithin,
  isProtectedRuntimeRelativePath,
  runtimeCopyFilter,
} from "./runtime-copy.mjs";
import {
  SKILLS_MANIFEST_RELATIVE_PATH,
  buildControlledSkillsManifest,
  loadBuiltInLegacySkillBaselines,
} from "./export-package-skills.mjs";
import {
  applySkillDirPlan,
  detectSkillsDrift,
  planSkillsRootSync,
} from "./sync-skill-mirror.mjs";
import {
  RELEASE_MANIFEST_RELATIVE_PATH,
  computeRootSourceDigest,
  parseVersionTs,
} from "./release-manifest.mjs";
import { verifyDistribution } from "./check-distribution.mjs";

export const RUNTIME_MANIFEST_FILE = "runtime-manifest.json";
export const RUNTIME_DEPS_STATE_FILE = ".runtime-deps-state.json";
export const RUNTIME_UPDATE_FILE = "runtime-update.json";

function codepointSort(a, b) {
  return a < b ? -1 : a > b ? 1 : 0;
}

function sha256Buffer(buf) {
  return createHash("sha256").update(buf).digest("hex");
}

function sha256File(filePath) {
  return sha256Buffer(readFileSync(filePath));
}

function atomicWriteText(targetPath, text) {
  mkdirSync(path.dirname(targetPath), { recursive: true });
  const tmpPath = path.join(
    path.dirname(targetPath),
    `.${path.basename(targetPath)}.tmp-${process.pid}-${Date.now()}-${Math.random().toString(16).slice(2, 8)}`,
  );
  try {
    writeFileSync(tmpPath, text);
    renameSync(tmpPath, targetPath);
  } catch (error) {
    rmSync(tmpPath, { force: true });
    throw error;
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
    tracker.onMkdir(missing[i], stop);
  }
}

/**
 * Managed non-skill runtime entries synced into `runtime/`.
 * `skills/` is synced separately through the unified ownership-checked skill mirror so
 * user edits in `runtime/skills` enjoy the exact same conflict protection as plugin targets.
 */
export function getManagedRuntimeEntries(repo) {
  const readmeFiles = existsSync(repo)
    ? readdirSync(repo)
        .filter((file) => /^README(?:\.[\w-]+)?\.md$/.test(file))
        .sort(codepointSort)
    : [];
  return [
    "src",
    "packages",
    "assets",
    "samples",
    "dist",
    "package.json",
    "package-lock.json",
    "plugin.json",
    "mcp.json",
    ...readmeFiles,
    "CONTRIBUTING.md",
    "LICENSE",
    "docs",
    "licenses",
    "scripts",
    "AGENTS.md",
  ].filter((entry) => existsSync(path.join(repo, entry)));
}

function walkManagedEntry(entry, currentPath, baseDir, out) {
  if (!runtimeCopyFilter(entry, currentPath, baseDir)) return;
  const st = lstatSync(currentPath);
  if (st.isSymbolicLink()) return;
  if (st.isDirectory()) {
    const children = readdirSync(currentPath, { withFileTypes: true }).sort(
      (a, b) => codepointSort(a.name, b.name),
    );
    for (const child of children) {
      walkManagedEntry(entry, path.join(currentPath, child.name), baseDir, out);
    }
    return;
  }
  if (st.isFile()) {
    const rel = path.relative(baseDir, currentPath).split(path.sep).join("/");
    if (isProtectedRuntimeRelativePath(rel)) return;
    out[rel] = sha256File(currentPath);
  }
}

export function collectManagedRuntimeManifest(repo) {
  const entries = getManagedRuntimeEntries(repo);
  const files = {};
  for (const entry of entries) {
    walkManagedEntry(entry, path.join(repo, entry), repo, files);
  }
  const hash = createHash("sha256");
  const sortedKeys = Object.keys(files).sort(codepointSort);
  for (const rel of sortedKeys) {
    hash.update(`${rel}\0${files[rel]}\n`);
  }
  return {
    schemaVersion: 1,
    entries,
    fileCount: sortedKeys.length,
    digest: hash.digest("hex"),
    files,
  };
}

export function computeDependencyFingerprint(repo) {
  const lockPath = path.join(repo, "package-lock.json");
  const installedLockPath = path.join(repo, "node_modules/.package-lock.json");
  return {
    schemaVersion: 1,
    lockfileSha256: existsSync(lockPath) ? sha256File(lockPath) : null,
    installedManifestSha256: existsSync(installedLockPath)
      ? sha256File(installedLockPath)
      : null,
    platform: process.platform,
    arch: process.arch,
    nodeVersion: process.version,
  };
}

export function canSkipDependencySync(repo, runtime) {
  const expected = computeDependencyFingerprint(repo);
  const statePath = path.join(runtime, RUNTIME_DEPS_STATE_FILE);
  const runtimeNodeModules = path.join(runtime, "node_modules");
  if (!existsSync(runtimeNodeModules) || !existsSync(statePath)) {
    return { skip: false, reason: "missing_runtime_deps_state", expected };
  }
  let saved;
  try {
    saved = JSON.parse(readFileSync(statePath, "utf8"));
  } catch {
    return { skip: false, reason: "corrupt_deps_state", expected };
  }
  const sameLock =
    expected.lockfileSha256 !== null &&
    saved.lockfileSha256 === expected.lockfileSha256;
  const samePlatform =
    saved.platform === expected.platform && saved.arch === expected.arch;
  const sameNode = saved.nodeVersion === expected.nodeVersion;
  const sameInstalled =
    saved.installedManifestSha256 === expected.installedManifestSha256;

  if (!sameLock || !samePlatform || !sameNode || !sameInstalled) {
    return {
      skip: false,
      reason: "fingerprint_changed",
      expected,
      saved,
    };
  }

  if (expected.installedManifestSha256 !== null) {
    const runtimeInstalledLock = path.join(
      runtimeNodeModules,
      ".package-lock.json",
    );
    if (!existsSync(runtimeInstalledLock)) {
      return {
        skip: false,
        reason: "missing_runtime_installed_manifest",
        expected,
      };
    }
    const actualRuntimeInstalled = sha256File(runtimeInstalledLock);
    if (actualRuntimeInstalled !== expected.installedManifestSha256) {
      return {
        skip: false,
        reason: "runtime_installed_manifest_drifted",
        expected,
      };
    }
  }

  return {
    skip: true,
    reason: "lock_platform_node_manifest_unchanged",
    expected,
  };
}

function readJsonSafe(filePath) {
  if (!existsSync(filePath)) return null;
  try {
    return JSON.parse(readFileSync(filePath, "utf8"));
  } catch {
    return null;
  }
}

export function detectRuntimeDrift(repo, runtime, skillsManifest = null) {
  const expectedRuntime = collectManagedRuntimeManifest(repo);
  const prevRuntimeManifest = readJsonSafe(
    path.join(runtime, RUNTIME_MANIFEST_FILE),
  );
  const prevFiles =
    prevRuntimeManifest?.files && typeof prevRuntimeManifest.files === "object"
      ? prevRuntimeManifest.files
      : {};

  const driftedRuntimeFiles = [];
  const missingRuntimeFiles = [];
  const staleRemovedRuntimeFiles = [];

  // Take UNION of previous managed manifest paths and incoming managed paths so pure deletions never slip past!
  const allPaths = new Set([
    ...Object.keys(prevFiles),
    ...Object.keys(expectedRuntime.files),
  ]);

  for (const rel of [...allPaths].sort(codepointSort)) {
    if (rel.startsWith("skills/")) continue;
    if (isProtectedRuntimeRelativePath(rel)) continue;
    const targetPath = path.join(runtime, rel);
    const inNext = rel in expectedRuntime.files;
    const inPrev = rel in prevFiles;

    if (inNext) {
      if (!existsSync(targetPath)) {
        missingRuntimeFiles.push(rel);
      } else if (
        !lstatSync(targetPath).isSymbolicLink() &&
        sha256File(targetPath) !== expectedRuntime.files[rel]
      ) {
        driftedRuntimeFiles.push(rel);
      }
    } else if (inPrev && existsSync(targetPath)) {
      staleRemovedRuntimeFiles.push(rel);
    }
  }

  const prevUpdate = readJsonSafe(path.join(runtime, RUNTIME_UPDATE_FILE));
  const versionSourcePath = path.join(repo, "src/shared/version.ts");
  const expectedBuild = existsSync(versionSourcePath)
    ? readFileSync(versionSourcePath, "utf8").match(
        /studioVersionMarker = "([^"]+)"/,
      )?.[1] || null
    : null;
  const sameVersionMarker =
    Boolean(expectedBuild) && prevUpdate?.build === expectedBuild;

  const effectiveSkillsManifest =
    skillsManifest || buildControlledSkillsManifest(repo);
  const runtimeSkillsDrift = detectSkillsDrift(
    effectiveSkillsManifest,
    path.join(runtime, "skills"),
    { requireMarkers: false },
  );

  // Distinguish unbuilt source changes in repo from target drift in runtime
  const releaseManifest = readJsonSafe(
    path.join(repo, RELEASE_MANIFEST_RELATIVE_PATH),
  );
  let unbuiltSourceDrift = false;
  if (releaseManifest?.source?.contentDigest) {
    try {
      const liveSource = computeRootSourceDigest(repo);
      unbuiltSourceDrift =
        liveSource.contentDigest !== releaseManifest.source.contentDigest;
    } catch {
      unbuiltSourceDrift = true;
    }
  }

  const targetDrift =
    driftedRuntimeFiles.length > 0 ||
    missingRuntimeFiles.length > 0 ||
    staleRemovedRuntimeFiles.length > 0 ||
    !runtimeSkillsDrift.inSync;

  return {
    expectedBuild,
    installedBuild: prevUpdate?.build || null,
    sameVersionMarker,
    targetDrift,
    unbuiltSourceDrift,
    sameVersionContentDrift: sameVersionMarker && targetDrift,
    hasContentDrift: targetDrift,
    driftedRuntimeFiles,
    missingRuntimeFiles,
    staleRemovedRuntimeFiles,
    runtimeSkillsDrift,
  };
}

export function mergeLegacyBaselines(
  userBaselines,
  runtimeSkillsManifest,
  builtInBaselines = loadBuiltInLegacySkillBaselines(),
) {
  const merged = {};
  const addBaseline = (skillName, filesMap) => {
    if (!filesMap || typeof filesMap !== "object") return;
    if (!merged[skillName]) merged[skillName] = [];
    merged[skillName].push(filesMap);
  };
  if (builtInBaselines && typeof builtInBaselines === "object") {
    for (const [name, list] of Object.entries(builtInBaselines)) {
      if (Array.isArray(list)) {
        for (const item of list) addBaseline(name, item?.files || item);
      } else {
        addBaseline(name, list?.files || list);
      }
    }
  }
  if (runtimeSkillsManifest?.skills) {
    for (const [name, entry] of Object.entries(runtimeSkillsManifest.skills)) {
      addBaseline(name, entry?.files);
    }
  }
  if (userBaselines && typeof userBaselines === "object") {
    for (const [name, list] of Object.entries(userBaselines)) {
      if (Array.isArray(list)) {
        for (const item of list) addBaseline(name, item?.files || item);
      } else {
        addBaseline(name, list?.files || list);
      }
    }
  }
  return merged;
}

export function syncRuntime(options = {}) {
  const repo = path.resolve(options.repo || process.cwd());
  const base = path.resolve(
    options.base ||
      path.join(
        os.homedir(),
        ".local/share/codex-integrations/game-studio-local",
      ),
  );
  const runtime = path.resolve(options.runtime || path.join(base, "runtime"));
  const primaryPlugin = path.resolve(
    options.primaryPlugin || path.join(base, "plugins/game-studio"),
  );

  // =========================================================================
  // Phase 1: Complete Read-Only Pre-flight BEFORE ANY disk write or backup
  // =========================================================================
  assertSafePathWithin(runtime, base, "runtime 根目录");
  assertSafePathWithin(
    primaryPlugin,
    path.dirname(primaryPlugin),
    "主插件目录",
  );

  const configPath = path.join(primaryPlugin, ".mcp.json");
  if (!existsSync(configPath)) {
    throw new Error(`Missing plugin MCP config: ${configPath}`);
  }
  const config = JSON.parse(readFileSync(configPath, "utf8")).mcpServers?.[
    "game-studio"
  ];
  if (
    !config ||
    path.resolve(config.cwd) !== runtime ||
    !Array.isArray(config.args) ||
    !config.args.includes(path.join(runtime, "src/server/mcp.ts"))
  ) {
    throw new Error("Runtime configuration differs; inspect before updating.");
  }

  // Validate required repo inputs up front (catches missing src/shared/version.ts or unbuilt artifacts before any write!)
  const versionInfo = parseVersionTs(repo);
  const buildMarker = versionInfo.studioVersionMarker;
  const pkgVersion = JSON.parse(
    readFileSync(path.join(repo, "package.json"), "utf8"),
  ).version;

  if (!existsSync(path.join(repo, "dist/mcp/index.html"))) {
    throw new Error("Build first (missing dist/mcp/index.html).");
  }
  if (!existsSync(path.join(repo, "dist/ui/index.html"))) {
    throw new Error("Build first (missing dist/ui/index.html).");
  }
  if (!existsSync(path.join(repo, RELEASE_MANIFEST_RELATIVE_PATH))) {
    throw new Error(
      `Build first (missing ${RELEASE_MANIFEST_RELATIVE_PATH}); run npm run build.`,
    );
  }
  if (!existsSync(path.join(repo, SKILLS_MANIFEST_RELATIVE_PATH))) {
    throw new Error(
      `Build first (missing ${SKILLS_MANIFEST_RELATIVE_PATH}); run npm run build.`,
    );
  }

  // Enforce distribution gate BEFORE touching any target (refuses unbuilt/drifted source or mismatched artifacts!)
  let verifiedReleaseManifest;
  if (options.skipDistributionCheck === true) {
    verifiedReleaseManifest = JSON.parse(
      readFileSync(path.join(repo, RELEASE_MANIFEST_RELATIVE_PATH), "utf8"),
    );
  } else {
    const distCheck = verifyDistribution({
      repo,
      expectedSkillCount: options.expectedSkillCount,
      expectedRootSkillCount: options.expectedRootSkillCount,
      expectedPackageSkillCount: options.expectedPackageSkillCount,
      expectedRootSkillNames: options.expectedRootSkillNames,
      expectedPackageSkills: options.expectedPackageSkills,
      checkMonsterArchives: options.checkMonsterArchives,
    });
    verifiedReleaseManifest = distCheck.manifest;
  }

  const skillsManifest = JSON.parse(
    readFileSync(path.join(repo, SKILLS_MANIFEST_RELATIVE_PATH), "utf8"),
  );

  const defaultCache = path.join(
    os.homedir(),
    ".codex/plugins/cache/game-studio-local/game-studio",
    pkgVersion,
  );
  const pluginDirs = (
    options.pluginDirs !== undefined
      ? options.pluginDirs
      : [primaryPlugin, defaultCache]
  ).map((dir) => path.resolve(dir));

  for (const plugin of pluginDirs) {
    if (!existsSync(plugin)) continue;
    assertSafePathWithin(plugin, path.dirname(plugin), `插件目录 ${plugin}`);
    const mcpFile = path.join(plugin, ".mcp.json");
    if (!existsSync(mcpFile)) {
      throw new Error(`Plugin MCP config missing: ${mcpFile}`);
    }
    const installed = JSON.parse(readFileSync(mcpFile, "utf8")).mcpServers?.[
      "game-studio"
    ];
    if (!installed || path.resolve(installed.cwd) !== runtime) {
      throw new Error(`Plugin runtime differs: ${plugin}`);
    }
  }

  const globalAgentSkills =
    options.globalAgentSkills === undefined
      ? path.join(os.homedir(), ".agents/skills")
      : options.globalAgentSkills
        ? path.resolve(options.globalAgentSkills)
        : null;
  if (globalAgentSkills && existsSync(globalAgentSkills)) {
    assertSafePathWithin(
      globalAgentSkills,
      path.dirname(globalAgentSkills),
      "全局技能目录",
    );
  }

  const prevRuntimeManifest = readJsonSafe(
    path.join(runtime, RUNTIME_MANIFEST_FILE),
  );
  const prevRuntimeSkillsManifest = readJsonSafe(
    path.join(runtime, SKILLS_MANIFEST_RELATIVE_PATH),
  );
  const mergedLegacyBaselines = mergeLegacyBaselines(
    options.knownLegacyBaselines,
    prevRuntimeSkillsManifest,
  );

  const preSyncDrift = detectRuntimeDrift(repo, runtime, skillsManifest);
  const nextRuntimeManifest = collectManagedRuntimeManifest(repo);

  // Plan exact non-skill runtime file diff + validate every path/parent chain against symlinks
  const toWrite = [];
  const unchangedRuntimeFiles = [];
  const toRemove = [];

  for (const rel of Object.keys(nextRuntimeManifest.files).sort(
    codepointSort,
  )) {
    const targetFile = path.join(runtime, rel);
    assertSafePathWithin(targetFile, runtime, `runtime 目标文件 ${rel}`);
    const nextHash = nextRuntimeManifest.files[rel];
    if (existsSync(targetFile) && sha256File(targetFile) === nextHash) {
      unchangedRuntimeFiles.push(rel);
      continue;
    }
    toWrite.push(rel);
  }

  if (
    prevRuntimeManifest?.files &&
    typeof prevRuntimeManifest.files === "object"
  ) {
    for (const [rel, prevHash] of Object.entries(
      prevRuntimeManifest.files,
    ).sort((a, b) => codepointSort(a[0], b[0]))) {
      if (rel.startsWith("skills/")) continue;
      if (rel in nextRuntimeManifest.files) continue;
      if (isProtectedRuntimeRelativePath(rel)) continue;
      if (rel.includes("..") || path.isAbsolute(rel)) continue;
      const targetFile = path.join(runtime, rel);
      if (!existsSync(targetFile)) continue;
      assertSafePathWithin(targetFile, runtime, `runtime 待删除文件 ${rel}`);
      const st = lstatSync(targetFile);
      if (st.isSymbolicLink() || !st.isFile()) continue;
      if (typeof prevHash === "string" && sha256File(targetFile) === prevHash) {
        toRemove.push(rel);
      }
    }
  }

  // Pre-flight ALL skill targets (runtime/skills, plugins, cache, global) BEFORE any write!
  // Any corrupt marker JSON, symlink, or path escape throws here with 0 mutations performed.
  const runtimeSkillsRoot = path.join(runtime, "skills");
  const runtimeSkillPlans = planSkillsRootSync(
    path.join(repo, "skills"),
    runtimeSkillsRoot,
    {
      allowedRoot: runtime,
      manifest: skillsManifest,
      knownLegacyBaselines: mergedLegacyBaselines,
      allowLegacyAdoption: true,
      onConflict: "preserve",
      reportAll: true,
    },
  );

  const pluginSkillPlans = [];
  for (const plugin of pluginDirs) {
    if (!existsSync(plugin)) continue;
    const plans = planSkillsRootSync(
      path.join(repo, "skills"),
      path.join(plugin, "skills"),
      {
        allowedRoot: plugin,
        manifest: skillsManifest,
        knownLegacyBaselines: mergedLegacyBaselines,
        allowLegacyAdoption: true,
        onConflict: "preserve",
        reportAll: true,
      },
    );
    pluginSkillPlans.push({ plugin, plans });
  }

  const globalSkillPlans =
    globalAgentSkills && existsSync(globalAgentSkills)
      ? planSkillsRootSync(path.join(repo, "skills"), globalAgentSkills, {
          allowedRoot: globalAgentSkills,
          manifest: skillsManifest,
          onlyExisting: true,
          requireExplicitMarker: true,
          allowLegacyAdoption: false,
          onConflict: "preserve",
          reportAll: true,
        })
      : null;

  const depsCheck = options.skipDependencySync
    ? {
        skip: true,
        reason: "explicitly_skipped",
        expected: computeDependencyFingerprint(repo),
      }
    : canSkipDependencySync(repo, runtime);

  // =========================================================================
  // Phase 2: Single-File Filtered Backup + Staging + Verification + Tx Log
  // =========================================================================
  const stampId = `${Date.now()}-${Math.random().toString(16).slice(2, 8)}`;
  const txId = `tx-${stampId}`;
  const backup = path.join(base, "backups", `resources-${stampId}`);
  const txDir = path.join(base, "transactions");
  const txLogPath = path.join(txDir, `${txId}.json`);
  const stageDir = path.join(txDir, `${txId}-stage`);
  const stagedNodeModulesDir = path.join(
    path.dirname(runtime),
    `.node_modules-stage-${txId}`,
  );
  const prevNodeModulesBackupDir = path.join(
    path.dirname(runtime),
    `.node_modules-prev-${txId}`,
  );

  mkdirSync(backup, { recursive: true });
  mkdirSync(stageDir, { recursive: true });

  const txLog = {
    schemaVersion: 2,
    transactionId: txId,
    status: "preparing",
    startedAt: new Date().toISOString(),
    repo,
    runtime,
    backup,
    planned: {
      toWriteCount: toWrite.length,
      unchangedCount: unchangedRuntimeFiles.length,
      toRemoveCount: toRemove.length,
      depsSyncNeeded: !depsCheck.skip,
    },
    appliedOps: [],
  };
  atomicWriteText(txLogPath, JSON.stringify(txLog, null, 2) + "\n");

  // Stage changed runtime files and verify SHA-256 of every staged artifact
  const stageRuntimeRoot = path.join(stageDir, "runtime");
  for (const rel of toWrite) {
    const srcFile = path.join(repo, rel);
    const stagedFile = path.join(stageRuntimeRoot, rel);
    mkdirSync(path.dirname(stagedFile), { recursive: true });
    cpSync(srcFile, stagedFile);
    const stagedHash = sha256File(stagedFile);
    if (stagedHash !== nextRuntimeManifest.files[rel]) {
      throw new Error(
        `Staged verification failed for ${rel}: expected ${nextRuntimeManifest.files[rel]}, got ${stagedHash}`,
      );
    }
  }

  // Stage new node_modules on same filesystem before mutating active runtime/node_modules
  let nodeModulesStaged = false;
  if (!depsCheck.skip && existsSync(path.join(repo, "node_modules"))) {
    mkdirSync(stagedNodeModulesDir, { recursive: true });
    const sync = spawnSync(
      "/usr/bin/rsync",
      ["-a", path.join(repo, "node_modules/"), `${stagedNodeModulesDir}/`],
      { stdio: options.quiet ? "pipe" : "inherit" },
    );
    if (sync.status !== 0) {
      rmSync(stagedNodeModulesDir, { recursive: true, force: true });
      throw new Error("Dependency staging failed.");
    }
    nodeModulesStaged = true;
  }

  // Single-file transactional backup & op tracker:
  // ONLY backs up an exact managed file immediately before modifying/deleting it.
  // Never touches unmanaged dirs, conflict_preserved dirs, or protected user paths.
  const backedUpFileMap = new Map();
  let backupSeq = 0;
  const backupFilesRoot = path.join(backup, "files");

  const persistTx = () => {
    atomicWriteText(txLogPath, JSON.stringify(txLog, null, 2) + "\n");
  };

  const tracker = {
    beforeMutateFile(targetPath, allowedBase) {
      const absTarget = assertSafePathWithin(
        targetPath,
        allowedBase,
        "事务目标文件",
      );
      const relFromRuntime = path
        .relative(runtime, absTarget)
        .split(path.sep)
        .join("/");
      if (
        !relFromRuntime.startsWith("..") &&
        relFromRuntime !== RUNTIME_UPDATE_FILE &&
        isProtectedRuntimeRelativePath(relFromRuntime)
      ) {
        throw new Error(`拒绝修改受保护运行时路径: ${absTarget}`);
      }
      if (backedUpFileMap.has(absTarget)) {
        return; // Original pre-transaction image already captured!
      }
      const existedBefore = existsSync(absTarget);
      let backupFile = null;
      let backupSha256 = null;
      if (existedBefore) {
        const st = lstatSync(absTarget);
        if (st.isSymbolicLink() || !st.isFile()) {
          throw new Error(`事务拒绝覆盖非普通文件: ${absTarget}`);
        }
        backupSeq += 1;
        backupFile = path.join(
          backupFilesRoot,
          `${String(backupSeq).padStart(4, "0")}-${path.basename(absTarget)}`,
        );
        mkdirSync(path.dirname(backupFile), { recursive: true });
        cpSync(absTarget, backupFile);
        backupSha256 = sha256File(backupFile);
      }
      const op = {
        kind: "file",
        targetPath: absTarget,
        allowedBase: path.resolve(allowedBase),
        existedBefore,
        backupFile,
        backupSha256,
      };
      backedUpFileMap.set(absTarget, op);
      txLog.appliedOps.push(op);
      persistTx();
    },
    onMkdir(dirPath, allowedBase) {
      txLog.appliedOps.push({
        kind: "mkdir",
        dirPath: path.resolve(dirPath),
        allowedBase: path.resolve(allowedBase),
      });
      persistTx();
    },
  };

  txLog.status = "staged";
  persistTx();

  // =========================================================================
  // Phase 3: Transactional Apply with Exact Reverse-Undo Rollback
  // =========================================================================
  const skillTargetsReport = {};
  let depsSynced = false;

  try {
    txLog.status = "applying";
    persistTx();

    // 1. Apply non-skill runtime writes
    let writtenSoFar = 0;
    for (const rel of toWrite) {
      const stagedFile = path.join(stageRuntimeRoot, rel);
      const targetFile = path.join(runtime, rel);
      ensureDirTracked(path.dirname(targetFile), runtime, tracker);
      tracker.beforeMutateFile(targetFile, runtime);
      atomicCopyFile(stagedFile, targetFile);
      writtenSoFar += 1;
      if (
        options._testFailAt === "after_runtime_partial_write" &&
        writtenSoFar >= Math.max(1, Math.floor(toWrite.length / 2))
      ) {
        throw new Error("Injected failure: after_runtime_partial_write");
      }
    }

    // 2. Apply verified unmodified non-skill runtime removals
    for (const rel of toRemove) {
      if (isProtectedRuntimeRelativePath(rel)) continue;
      const targetFile = path.join(runtime, rel);
      if (!existsSync(targetFile)) continue;
      tracker.beforeMutateFile(targetFile, runtime);
      rmSync(targetFile);
      removeEmptyParentDirs(path.dirname(targetFile), runtime);
    }

    // 3. Atomic swap of staged node_modules + tracked .runtime-deps-state.json
    if (nodeModulesStaged) {
      const runtimeNodeModules = path.join(runtime, "node_modules");
      assertSafePathWithin(runtimeNodeModules, runtime, "runtime node_modules");
      const existedBefore = existsSync(runtimeNodeModules);
      if (existedBefore) {
        renameSync(runtimeNodeModules, prevNodeModulesBackupDir);
      }
      renameSync(stagedNodeModulesDir, runtimeNodeModules);
      nodeModulesStaged = false;
      txLog.appliedOps.push({
        kind: "node_modules_swap",
        runtimeNodeModules,
        prevBackupDir: prevNodeModulesBackupDir,
        existedBefore,
      });
      persistTx();

      const depsStatePath = path.join(runtime, RUNTIME_DEPS_STATE_FILE);
      tracker.beforeMutateFile(depsStatePath, runtime);
      atomicWriteText(
        depsStatePath,
        JSON.stringify(depsCheck.expected, null, 2) + "\n",
      );
      depsSynced = true;
    }

    // 4. Apply pre-flighted runtime/skills plans (user-edited skills protected!)
    skillTargetsReport[runtimeSkillsRoot] = runtimeSkillPlans.map((plan) => ({
      skill: plan.skill,
      ...applySkillDirPlan(plan, tracker),
    }));

    // 5. Apply pre-flighted plugin & cache skill plans
    for (const { plugin, plans } of pluginSkillPlans) {
      skillTargetsReport[plugin] = plans.map((plan) => ({
        skill: plan.skill,
        ...applySkillDirPlan(plan, tracker),
      }));
    }

    if (options._testFailAt === "after_plugin_skills") {
      throw new Error("Injected failure: after_plugin_skills");
    }

    // 6. Apply pre-flighted global ~/.agents/skills plans (strictly managed-only)
    if (globalSkillPlans && globalAgentSkills) {
      skillTargetsReport[globalAgentSkills] = globalSkillPlans.map((plan) => ({
        skill: plan.skill,
        ...applySkillDirPlan(plan, tracker),
      }));
    }

    if (options._testFailAt === "before_commit") {
      throw new Error("Injected failure: before_commit");
    }

    // 7. Commit metadata (tracked inside transaction so even commit-phase errors roll back!)
    const runtimeManifestPath = path.join(runtime, RUNTIME_MANIFEST_FILE);
    const runtimeManifestJson =
      JSON.stringify(nextRuntimeManifest, null, 2) + "\n";
    if (
      !existsSync(runtimeManifestPath) ||
      readFileSync(runtimeManifestPath, "utf8") !== runtimeManifestJson
    ) {
      tracker.beforeMutateFile(runtimeManifestPath, runtime);
      atomicWriteText(runtimeManifestPath, runtimeManifestJson);
    }

    const unresolvedConflicts = [];
    for (const [target, items] of Object.entries(skillTargetsReport)) {
      for (const item of items) {
        if (item.status === "conflict_preserved") {
          unresolvedConflicts.push({
            target,
            skill: item.skill,
            status: item.status,
            conflicts: item.conflicts,
          });
        }
      }
    }

    const stamp = {
      schemaVersion: 3,
      build: buildMarker,
      releaseIdentity: verifiedReleaseManifest?.source?.releaseIdentity || null,
      sourceDigest: verifiedReleaseManifest?.source?.contentDigest || null,
      runtimeManifestDigest: nextRuntimeManifest.digest,
      skillsManifestDigest: skillsManifest.digest,
      runtime,
      backup,
      transactionId: txId,
      transactionLog: txLogPath,
      depsSynced,
      depsSkipReason: depsCheck.skip ? depsCheck.reason : null,
      runtimeFiles: {
        written: toWrite.length,
        unchanged: unchangedRuntimeFiles.length,
        removed: toRemove.length,
      },
      preSyncDrift: {
        sameVersionContentDrift: preSyncDrift.sameVersionContentDrift,
        hasContentDrift: preSyncDrift.hasContentDrift,
        targetDrift: preSyncDrift.targetDrift,
        unbuiltSourceDrift: preSyncDrift.unbuiltSourceDrift,
        driftedRuntimeFiles: preSyncDrift.driftedRuntimeFiles,
        missingRuntimeFiles: preSyncDrift.missingRuntimeFiles,
        staleRemovedRuntimeFiles: preSyncDrift.staleRemovedRuntimeFiles,
        driftedSkillCount: preSyncDrift.runtimeSkillsDrift.driftedCount,
      },
      unresolvedConflicts,
      skills: skillTargetsReport,
      syncedAt: new Date().toISOString(),
    };

    const updatePath = path.join(runtime, RUNTIME_UPDATE_FILE);
    tracker.beforeMutateFile(updatePath, runtime);
    atomicWriteText(updatePath, JSON.stringify(stamp, null, 2) + "\n");

    txLog.status = "committed";
    txLog.completedAt = new Date().toISOString();
    persistTx();

    rmSync(stageDir, { recursive: true, force: true });
    if (existsSync(prevNodeModulesBackupDir)) {
      rmSync(prevNodeModulesBackupDir, { recursive: true, force: true });
    }

    return stamp;
  } catch (error) {
    txLog.status = "rolling_back";
    txLog.error = error instanceof Error ? error.message : String(error);
    persistTx();

    const rollbackSummary = {
      attempted: true,
      succeeded: true,
      restoredFiles: [],
      removedAddedFiles: [],
      removedCreatedDirs: [],
      restoredNodeModules: false,
      verified: true,
      rollbackErrors: [],
    };

    // Reverse-undo EVERY recorded operation strictly in reverse order and verify disk state
    for (let i = txLog.appliedOps.length - 1; i >= 0; i -= 1) {
      const op = txLog.appliedOps[i];
      try {
        if (op.kind === "file") {
          assertSafePathWithin(op.targetPath, op.allowedBase, "回滚目标文件");
          if (op.existedBefore) {
            if (!op.backupFile || !existsSync(op.backupFile)) {
              throw new Error(`Missing backup for ${op.targetPath}`);
            }
            atomicCopyFile(op.backupFile, op.targetPath);
            const liveHash = sha256File(op.targetPath);
            if (liveHash !== op.backupSha256) {
              throw new Error(`Rollback hash mismatch for ${op.targetPath}`);
            }
            rollbackSummary.restoredFiles.push(op.targetPath);
          } else {
            if (existsSync(op.targetPath)) {
              rmSync(op.targetPath, { force: true });
            }
            if (existsSync(op.targetPath)) {
              throw new Error(`Failed to remove added file ${op.targetPath}`);
            }
            rollbackSummary.removedAddedFiles.push(op.targetPath);
          }
        } else if (op.kind === "node_modules_swap") {
          assertSafePathWithin(
            op.runtimeNodeModules,
            runtime,
            "回滚 runtime node_modules",
          );
          if (existsSync(op.runtimeNodeModules)) {
            rmSync(op.runtimeNodeModules, { recursive: true, force: true });
          }
          if (op.existedBefore) {
            if (!existsSync(op.prevBackupDir)) {
              throw new Error(
                `Missing previous node_modules backup: ${op.prevBackupDir}`,
              );
            }
            renameSync(op.prevBackupDir, op.runtimeNodeModules);
            if (!existsSync(op.runtimeNodeModules)) {
              throw new Error("Failed to restore previous node_modules");
            }
            rollbackSummary.restoredNodeModules = true;
          } else if (existsSync(op.runtimeNodeModules)) {
            throw new Error("Failed to remove newly installed node_modules");
          }
        } else if (op.kind === "mkdir") {
          // Only remove directories explicitly created by this transaction AND now empty!
          if (existsSync(op.dirPath)) {
            const st = lstatSync(op.dirPath);
            if (
              !st.isSymbolicLink() &&
              st.isDirectory() &&
              readdirSync(op.dirPath).length === 0
            ) {
              rmdirSync(op.dirPath);
              rollbackSummary.removedCreatedDirs.push(op.dirPath);
            }
          }
        }
      } catch (rollbackError) {
        rollbackSummary.succeeded = false;
        rollbackSummary.verified = false;
        rollbackSummary.rollbackErrors.push(
          rollbackError instanceof Error
            ? rollbackError.message
            : String(rollbackError),
        );
      }
    }

    rmSync(stageDir, { recursive: true, force: true });
    if (nodeModulesStaged && existsSync(stagedNodeModulesDir)) {
      rmSync(stagedNodeModulesDir, { recursive: true, force: true });
    }

    txLog.status = rollbackSummary.succeeded
      ? "rolled_back"
      : "rollback_failed";
    txLog.rollback = rollbackSummary;
    txLog.completedAt = new Date().toISOString();
    persistTx();

    const wrapped = error instanceof Error ? error : new Error(String(error));
    wrapped.rollback = rollbackSummary;
    wrapped.transactionLog = txLogPath;
    throw wrapped;
  }
}

if (
  process.argv[1] &&
  import.meta.url === pathToFileURL(path.resolve(process.argv[1])).href
) {
  const result = syncRuntime();
  console.log(JSON.stringify(result, null, 2));
}
