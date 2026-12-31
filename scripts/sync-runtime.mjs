// Manifest-driven, filtered-backup, atomic & rollback-capable hot sync for the owned runtime.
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
  isProtectedRuntimeRelativePath,
  runtimeCopyFilter,
} from "./runtime-copy.mjs";
import {
  SKILLS_MANIFEST_RELATIVE_PATH,
  buildControlledSkillsManifest,
  exportPackageSkills,
} from "./export-package-skills.mjs";
import {
  detectSkillsDrift,
  syncSkillsRoot,
} from "./sync-skill-mirror.mjs";

export const RUNTIME_MANIFEST_FILE = "runtime-manifest.json";
export const RUNTIME_DEPS_STATE_FILE = ".runtime-deps-state.json";
export const RUNTIME_UPDATE_FILE = "runtime-update.json";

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

export function getManagedRuntimeEntries(repo) {
  const readmeFiles = existsSync(repo)
    ? readdirSync(repo)
        .filter((file) => /^README(?:\.[\w-]+)?\.md$/.test(file))
        .sort()
    : [];
  return [
    "src",
    "packages",
    "dist",
    "package.json",
    "package-lock.json",
    ...readmeFiles,
    "CONTRIBUTING.md",
    "LICENSE",
    "docs",
    "licenses",
    "scripts",
    "skills",
    "AGENTS.md",
  ].filter((entry) => existsSync(path.join(repo, entry)));
}

function walkManagedEntry(entry, currentPath, baseDir, out) {
  if (!runtimeCopyFilter(entry, currentPath, baseDir)) return;
  const st = lstatSync(currentPath);
  if (st.isSymbolicLink()) return;
  if (st.isDirectory()) {
    const children = readdirSync(currentPath, { withFileTypes: true }).sort((a, b) =>
      a.name.localeCompare(b.name),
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
  const sortedKeys = Object.keys(files).sort();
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
      return { skip: false, reason: "missing_runtime_installed_manifest", expected };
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
  const driftedRuntimeFiles = [];
  const missingRuntimeFiles = [];

  for (const [rel, expectedHash] of Object.entries(expectedRuntime.files)) {
    const targetPath = path.join(runtime, rel);
    if (!existsSync(targetPath)) {
      missingRuntimeFiles.push(rel);
      continue;
    }
    if (sha256File(targetPath) !== expectedHash) {
      driftedRuntimeFiles.push(rel);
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

  const hasContentDrift =
    driftedRuntimeFiles.length > 0 ||
    missingRuntimeFiles.length > 0 ||
    !runtimeSkillsDrift.inSync;

  return {
    expectedBuild,
    installedBuild: prevUpdate?.build || null,
    sameVersionMarker,
    sameVersionContentDrift: sameVersionMarker && hasContentDrift,
    hasContentDrift,
    driftedRuntimeFiles,
    missingRuntimeFiles,
    runtimeSkillsDrift,
  };
}

function mergeLegacyBaselines(userBaselines, runtimeSkillsManifest) {
  const merged = {};
  const addBaseline = (skillName, filesMap) => {
    if (!filesMap || typeof filesMap !== "object") return;
    if (!merged[skillName]) merged[skillName] = [];
    merged[skillName].push(filesMap);
  };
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

function backupManagedSkillTarget(targetSkillsRoot, backupDir, skillNames) {
  const snapshot = {
    targetSkillsRoot,
    backupDir,
    existedSkills: [],
    missingSkills: [],
  };
  for (const name of skillNames) {
    const srcSkillDir = path.join(targetSkillsRoot, name);
    if (!existsSync(srcSkillDir)) {
      snapshot.missingSkills.push(name);
      continue;
    }
    const st = lstatSync(srcSkillDir);
    if (st.isSymbolicLink() || !st.isDirectory()) continue;
    snapshot.existedSkills.push(name);
    const dstBackupSkillDir = path.join(backupDir, name);
    mkdirSync(path.dirname(dstBackupSkillDir), { recursive: true });
    cpSync(srcSkillDir, dstBackupSkillDir, {
      recursive: true,
      filter: (source) => runtimeCopyFilter("skills", source, path.dirname(targetSkillsRoot)),
    });
  }
  return snapshot;
}

function restoreManagedSkillTarget(snapshot) {
  for (const name of snapshot.existedSkills) {
    const backupSkillDir = path.join(snapshot.backupDir, name);
    const targetSkillDir = path.join(snapshot.targetSkillsRoot, name);
    if (!existsSync(backupSkillDir)) continue;
    if (existsSync(targetSkillDir)) {
      rmSync(targetSkillDir, { recursive: true, force: true });
    }
    mkdirSync(path.dirname(targetSkillDir), { recursive: true });
    cpSync(backupSkillDir, targetSkillDir, { recursive: true });
  }
  for (const name of snapshot.missingSkills) {
    const targetSkillDir = path.join(snapshot.targetSkillsRoot, name);
    if (existsSync(targetSkillDir)) {
      rmSync(targetSkillDir, { recursive: true, force: true });
    }
  }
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

  // Phase 1: Pre-flight validation before mutating anything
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

  if (!existsSync(path.join(repo, "dist/mcp/index.html"))) {
    throw new Error("Build first (missing dist/mcp/index.html).");
  }
  if (!existsSync(path.join(repo, "dist/ui/index.html"))) {
    throw new Error("Build first (missing dist/ui/index.html).");
  }

  const pkgVersion = JSON.parse(
    readFileSync(path.join(repo, "package.json"), "utf8"),
  ).version;

  exportPackageSkills(repo);
  const skillsManifest = buildControlledSkillsManifest(repo);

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

  // Plan exact runtime file diff (skip identical SHA-256 -> 0 unnecessary writes)
  const toWrite = [];
  const unchangedRuntimeFiles = [];
  const toRemove = [];

  for (const rel of Object.keys(nextRuntimeManifest.files).sort()) {
    const targetFile = path.join(runtime, rel);
    const nextHash = nextRuntimeManifest.files[rel];
    if (existsSync(targetFile) && !lstatSync(targetFile).isSymbolicLink()) {
      if (sha256File(targetFile) === nextHash) {
        unchangedRuntimeFiles.push(rel);
        continue;
      }
    }
    toWrite.push(rel);
  }

  if (prevRuntimeManifest?.files && typeof prevRuntimeManifest.files === "object") {
    for (const [rel, prevHash] of Object.entries(prevRuntimeManifest.files)) {
      if (rel in nextRuntimeManifest.files) continue;
      if (isProtectedRuntimeRelativePath(rel)) continue;
      if (rel.includes("..") || path.isAbsolute(rel)) continue;
      const targetFile = path.join(runtime, rel);
      if (!existsSync(targetFile)) continue;
      const st = lstatSync(targetFile);
      if (st.isSymbolicLink() || !st.isFile()) continue;
      if (typeof prevHash === "string" && sha256File(targetFile) === prevHash) {
        toRemove.push(rel);
      }
    }
  }
  toRemove.sort();

  const depsCheck = options.skipDependencySync
    ? { skip: true, reason: "explicitly_skipped", expected: computeDependencyFingerprint(repo) }
    : canSkipDependencySync(repo, runtime);

  // Phase 2: Filtered backup + staging + verification + transaction log
  const stampId = `${Date.now()}-${Math.random().toString(16).slice(2, 8)}`;
  const txId = `tx-${stampId}`;
  const backup = path.join(base, "backups", `resources-${stampId}`);
  const txDir = path.join(base, "transactions");
  const txLogPath = path.join(txDir, `${txId}.json`);
  const stageDir = path.join(txDir, `${txId}-stage`);

  mkdirSync(backup, { recursive: true });
  mkdirSync(stageDir, { recursive: true });

  const txLog = {
    schemaVersion: 1,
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
    applied: {
      modifiedRuntimeFiles: [],
      addedRuntimeFiles: [],
      removedRuntimeFiles: [],
      skillTargetSnapshots: [],
    },
  };
  atomicWriteText(txLogPath, JSON.stringify(txLog, null, 2) + "\n");

  // Filtered backup of existing managed runtime files that will be modified or removed
  // (plus full filtered backup of managed metadata files). Protected paths are NEVER backed up.
  const runtimeBackupRoot = path.join(backup, "runtime");
  const filesToBackup = new Set([...toWrite, ...toRemove]);
  for (const metaRel of [RUNTIME_MANIFEST_FILE, RUNTIME_UPDATE_FILE]) {
    if (existsSync(path.join(runtime, metaRel))) {
      filesToBackup.add(metaRel);
    }
  }
  let backedUpRuntimeCount = 0;
  for (const rel of [...filesToBackup].sort()) {
    if (isProtectedRuntimeRelativePath(rel)) continue;
    const existingPath = path.join(runtime, rel);
    if (!existsSync(existingPath)) continue;
    const st = lstatSync(existingPath);
    if (st.isSymbolicLink() || !st.isFile()) continue;
    const entry = rel.split("/")[0];
    if (entry !== RUNTIME_MANIFEST_FILE && entry !== RUNTIME_UPDATE_FILE) {
      if (!runtimeCopyFilter(entry, existingPath, runtime)) continue;
    }
    const backupFile = path.join(runtimeBackupRoot, rel);
    mkdirSync(path.dirname(backupFile), { recursive: true });
    cpSync(existingPath, backupFile);
    backedUpRuntimeCount += 1;
  }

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

  txLog.status = "staged";
  txLog.backedUpRuntimeCount = backedUpRuntimeCount;
  atomicWriteText(txLogPath, JSON.stringify(txLog, null, 2) + "\n");

  // Phase 3: Transactional apply with automatic rollback on any failure
  const skillNames = Object.keys(skillsManifest.skills).sort();
  const skillSnapshots = [];
  const skillTargetsReport = {};
  let depsSynced = false;

  try {
    txLog.status = "applying";
    atomicWriteText(txLogPath, JSON.stringify(txLog, null, 2) + "\n");

    let writtenSoFar = 0;
    for (const rel of toWrite) {
      const stagedFile = path.join(stageRuntimeRoot, rel);
      const targetFile = path.join(runtime, rel);
      const existed = existsSync(targetFile);
      atomicCopyFile(stagedFile, targetFile);
      if (existed) txLog.applied.modifiedRuntimeFiles.push(rel);
      else txLog.applied.addedRuntimeFiles.push(rel);
      writtenSoFar += 1;
      if (
        options._testFailAt === "after_runtime_partial_write" &&
        writtenSoFar >= Math.max(1, Math.floor(toWrite.length / 2))
      ) {
        throw new Error("Injected failure: after_runtime_partial_write");
      }
    }

    for (const rel of toRemove) {
      if (isProtectedRuntimeRelativePath(rel)) continue;
      const targetFile = path.join(runtime, rel);
      if (!existsSync(targetFile)) continue;
      rmSync(targetFile);
      removeEmptyParentDirs(path.dirname(targetFile), runtime);
      txLog.applied.removedRuntimeFiles.push(rel);
    }

    if (!depsCheck.skip && existsSync(path.join(repo, "node_modules"))) {
      const sync = spawnSync(
        "/usr/bin/rsync",
        [
          "-a",
          path.join(repo, "node_modules/"),
          path.join(runtime, "node_modules/"),
        ],
        { stdio: options.quiet ? "pipe" : "inherit" },
      );
      if (sync.status !== 0) throw new Error("Dependency sync failed.");
      atomicWriteText(
        path.join(runtime, RUNTIME_DEPS_STATE_FILE),
        JSON.stringify(depsCheck.expected, null, 2) + "\n",
      );
      depsSynced = true;
    }

    // Sync plugin & cache skill mirrors with full 12+1 controlled manifest
    let targetIndex = 0;
    for (const plugin of pluginDirs) {
      if (!existsSync(plugin)) continue;
      const targetSkillsDir = path.join(plugin, "skills");
      const snap = backupManagedSkillTarget(
        targetSkillsDir,
        path.join(backup, "skills-targets", `plugin-${targetIndex}`),
        skillNames,
      );
      skillSnapshots.push(snap);
      txLog.applied.skillTargetSnapshots.push({
        target: targetSkillsDir,
        backupDir: snap.backupDir,
      });
      targetIndex += 1;

      const results = syncSkillsRoot(
        path.join(repo, "skills"),
        targetSkillsDir,
        {
          allowedRoot: plugin,
          manifest: skillsManifest,
          knownLegacyBaselines: mergedLegacyBaselines,
          allowLegacyAdoption: true,
          onConflict: "preserve",
          reportAll: true,
        },
      );
      skillTargetsReport[plugin] = results;
    }

    if (options._testFailAt === "after_plugin_skills") {
      throw new Error("Injected failure: after_plugin_skills");
    }

    // Global ~/.agents/skills ONLY syncs explicitly managed skills (never adopts unmarked user skills)
    if (globalAgentSkills && existsSync(globalAgentSkills)) {
      const snap = backupManagedSkillTarget(
        globalAgentSkills,
        path.join(backup, "skills-targets", "global-agents-skills"),
        skillNames,
      );
      skillSnapshots.push(snap);
      txLog.applied.skillTargetSnapshots.push({
        target: globalAgentSkills,
        backupDir: snap.backupDir,
      });

      const results = syncSkillsRoot(
        path.join(repo, "skills"),
        globalAgentSkills,
        {
          allowedRoot: globalAgentSkills,
          manifest: skillsManifest,
          onlyExisting: true,
          requireExplicitMarker: true,
          allowLegacyAdoption: false,
          onConflict: "preserve",
          reportAll: true,
        },
      );
      skillTargetsReport[globalAgentSkills] = results;
    }

    if (options._testFailAt === "before_commit") {
      throw new Error("Injected failure: before_commit");
    }

    // Persist runtime manifest only if changed (keeps repeated deploys at 0 unnecessary writes)
    const runtimeManifestPath = path.join(runtime, RUNTIME_MANIFEST_FILE);
    const runtimeManifestJson =
      JSON.stringify(nextRuntimeManifest, null, 2) + "\n";
    if (
      !existsSync(runtimeManifestPath) ||
      readFileSync(runtimeManifestPath, "utf8") !== runtimeManifestJson
    ) {
      atomicWriteText(runtimeManifestPath, runtimeManifestJson);
    }

    const versionSource = readFileSync(
      path.join(repo, "src/shared/version.ts"),
      "utf8",
    );
    const buildMarker =
      versionSource.match(/studioVersionMarker = "([^"]+)"/)?.[1] || "unknown";
    const releaseManifest = readJsonSafe(
      path.join(repo, "dist/release-manifest.json"),
    );

    const stamp = {
      schemaVersion: 2,
      build: buildMarker,
      releaseIdentity: releaseManifest?.source?.releaseIdentity || null,
      sourceDigest: releaseManifest?.source?.contentDigest || null,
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
        driftedRuntimeFiles: preSyncDrift.driftedRuntimeFiles,
        missingRuntimeFiles: preSyncDrift.missingRuntimeFiles,
        driftedSkillCount: preSyncDrift.runtimeSkillsDrift.driftedCount,
      },
      skills: skillTargetsReport,
      syncedAt: new Date().toISOString(),
    };

    atomicWriteText(
      path.join(runtime, RUNTIME_UPDATE_FILE),
      JSON.stringify(stamp, null, 2) + "\n",
    );

    txLog.status = "committed";
    txLog.completedAt = new Date().toISOString();
    atomicWriteText(txLogPath, JSON.stringify(txLog, null, 2) + "\n");
    rmSync(stageDir, { recursive: true, force: true });

    return stamp;
  } catch (error) {
    txLog.status = "rolling_back";
    txLog.error = error instanceof Error ? error.message : String(error);
    atomicWriteText(txLogPath, JSON.stringify(txLog, null, 2) + "\n");

    const rollbackSummary = {
      attempted: true,
      succeeded: true,
      restoredFiles: [],
      removedAddedFiles: [],
      restoredSkillTargets: [],
      rollbackErrors: [],
    };

    try {
      for (const rel of [
        ...txLog.applied.modifiedRuntimeFiles,
        ...txLog.applied.removedRuntimeFiles,
      ]) {
        if (isProtectedRuntimeRelativePath(rel)) continue;
        const backupFile = path.join(runtimeBackupRoot, rel);
        if (existsSync(backupFile)) {
          atomicCopyFile(backupFile, path.join(runtime, rel));
          rollbackSummary.restoredFiles.push(rel);
        }
      }

      for (const rel of txLog.applied.addedRuntimeFiles) {
        if (isProtectedRuntimeRelativePath(rel)) continue;
        const addedFile = path.join(runtime, rel);
        if (existsSync(addedFile)) {
          rmSync(addedFile, { force: true });
          removeEmptyParentDirs(path.dirname(addedFile), runtime);
          rollbackSummary.removedAddedFiles.push(rel);
        }
      }

      for (const snap of skillSnapshots) {
        restoreManagedSkillTarget(snap);
        rollbackSummary.restoredSkillTargets.push(snap.targetSkillsRoot);
      }
    } catch (rollbackError) {
      rollbackSummary.succeeded = false;
      rollbackSummary.rollbackErrors.push(
        rollbackError instanceof Error
          ? rollbackError.message
          : String(rollbackError),
      );
    }

    txLog.status = rollbackSummary.succeeded ? "rolled_back" : "rollback_failed";
    txLog.rollback = rollbackSummary;
    txLog.completedAt = new Date().toISOString();
    atomicWriteText(txLogPath, JSON.stringify(txLog, null, 2) + "\n");
    rmSync(stageDir, { recursive: true, force: true });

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
