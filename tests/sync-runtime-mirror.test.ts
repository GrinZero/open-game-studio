import { test } from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import {
  existsSync,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  statSync,
  symlinkSync,
  writeFileSync,
} from "node:fs";
import path from "node:path";
import os from "node:os";
import {
  SKILL_MARKER_FILE,
  detectSkillsDrift,
  mirrorSkillDir,
  syncSkillsRoot,
} from "../scripts/sync-skill-mirror.mjs";
import {
  buildControlledSkillsManifest,
  exportPackageSkills,
} from "../scripts/export-package-skills.mjs";
import {
  RUNTIME_DEPS_STATE_FILE,
  computeDependencyFingerprint,
  detectRuntimeDrift,
  syncRuntime,
} from "../scripts/sync-runtime.mjs";

function sha256(text: string): string {
  return createHash("sha256").update(text).digest("hex");
}

function writeManagedSkill(dir: string, source: string, files: Record<string, string>) {
  mkdirSync(dir, { recursive: true });
  const managedFiles: Record<string, string> = {};
  for (const [rel, content] of Object.entries(files)) {
    const full = path.join(dir, rel);
    mkdirSync(path.dirname(full), { recursive: true });
    writeFileSync(full, content);
    managedFiles[rel] = sha256(content);
  }
  writeFileSync(
    path.join(dir, SKILL_MARKER_FILE),
    JSON.stringify({ source, managedFiles }, null, 2),
  );
}

const ROOT_12_SKILLS = [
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
];

function createIsolatedRuntimeFixture(tmpRoot: string, versionTag = "v0.1.14-20261231200000") {
  const repo = path.join(tmpRoot, "repo");
  const base = path.join(tmpRoot, "game-studio-local");
  const runtime = path.join(base, "runtime");
  const primaryPlugin = path.join(base, "plugins/game-studio");
  const cachePlugin = path.join(tmpRoot, "codex-cache/game-studio/0.1.14");
  const globalAgentSkills = path.join(tmpRoot, "agents-skills");

  mkdirSync(path.join(repo, "src/shared"), { recursive: true });
  mkdirSync(path.join(repo, "src/server"), { recursive: true });
  mkdirSync(path.join(repo, "dist/ui/assets"), { recursive: true });
  mkdirSync(path.join(repo, "dist/mcp"), { recursive: true });
  mkdirSync(path.join(repo, "scripts"), { recursive: true });
  mkdirSync(path.join(repo, "docs"), { recursive: true });
  mkdirSync(path.join(repo, "licenses"), { recursive: true });
  mkdirSync(path.join(repo, "node_modules"), { recursive: true });

  writeFileSync(
    path.join(repo, "package.json"),
    JSON.stringify({ name: "codex-game-studio", version: "0.1.14" }, null, 2) + "\n",
  );
  writeFileSync(path.join(repo, "package-lock.json"), '{"lockfileVersion":3}\n');
  writeFileSync(
    path.join(repo, "node_modules/.package-lock.json"),
    '{"lockfileVersion":3,"packages":{}}\n',
  );
  writeFileSync(
    path.join(repo, "src/shared/version.ts"),
    `export const studioVersion = "0.1.14";\nexport const studioVersionMarker = "${versionTag}";\n`,
  );
  writeFileSync(path.join(repo, "src/server/mcp.ts"), "// mcp server v1\n");
  writeFileSync(path.join(repo, "src/server/http.ts"), "// http server v1\n");
  writeFileSync(
    path.join(repo, "dist/ui/index.html"),
    '<!doctype html><html><body><div id="root"></div><script type="module" src="/assets/index.js"></script></body></html>',
  );
  writeFileSync(
    path.join(repo, "dist/ui/assets/index.js"),
    `console.log("${versionTag}");`,
  );
  writeFileSync(
    path.join(repo, "dist/mcp/index.html"),
    `<!doctype html><html><body>${versionTag}</body></html>`,
  );
  writeFileSync(path.join(repo, "README.md"), "# Studio\n");
  writeFileSync(path.join(repo, "CONTRIBUTING.md"), "# Contributing\n");
  writeFileSync(path.join(repo, "LICENSE"), "MIT\n");
  writeFileSync(path.join(repo, "AGENTS.md"), "# Agents\n");
  writeFileSync(path.join(repo, "docs/guide.md"), "# Guide\n");
  writeFileSync(path.join(repo, "licenses/THIRD_PARTY.md"), "# Third Party\n");
  writeFileSync(path.join(repo, "scripts/helper.mjs"), "export const ok = true;\n");

  // Create all 12 root skills + 1 package skill (monster-workflow)
  for (const name of ROOT_12_SKILLS) {
    const dir = path.join(repo, "skills", name);
    mkdirSync(dir, { recursive: true });
    writeFileSync(path.join(dir, "SKILL.md"), `# ${name} v1\n`);
  }
  const monsterSkillSrc = path.join(repo, "packages/monster/skills/monster-workflow");
  mkdirSync(path.join(monsterSkillSrc, "references"), { recursive: true });
  writeFileSync(path.join(monsterSkillSrc, "SKILL.md"), "# monster-workflow v1\n");
  writeFileSync(
    path.join(monsterSkillSrc, "references/vnext.md"),
    "vnext reference v1\n",
  );
  mkdirSync(path.join(repo, "packages/monster/worker"), { recursive: true });
  writeFileSync(
    path.join(repo, "packages/monster/worker/server.py"),
    "# monster worker v1\n",
  );

  exportPackageSkills(repo);

  // Set up runtime, primaryPlugin, cachePlugin, globalAgentSkills
  mkdirSync(path.join(runtime, "node_modules"), { recursive: true });
  writeFileSync(
    path.join(runtime, "node_modules/.package-lock.json"),
    '{"lockfileVersion":3,"packages":{}}\n',
  );
  writeFileSync(
    path.join(runtime, RUNTIME_DEPS_STATE_FILE),
    JSON.stringify(computeDependencyFingerprint(repo), null, 2) + "\n",
  );

  for (const plugin of [primaryPlugin, cachePlugin]) {
    mkdirSync(path.join(plugin, "skills"), { recursive: true });
    writeFileSync(
      path.join(plugin, ".mcp.json"),
      JSON.stringify(
        {
          mcpServers: {
            "game-studio": {
              command: process.execPath,
              args: [
                path.join(runtime, "node_modules/tsx/dist/cli.mjs"),
                path.join(runtime, "src/server/mcp.ts"),
              ],
              cwd: runtime,
            },
          },
        },
        null,
        2,
      ),
    );
  }
  mkdirSync(globalAgentSkills, { recursive: true });

  return { repo, base, runtime, primaryPlugin, cachePlugin, globalAgentSkills };
}

test("mirrorSkillDir deletes only unmodified stale managed files and preserves user files", () => {
  const tmp = mkdtempSync(path.join(os.tmpdir(), "sync-mirror-prod-"));
  try {
    const root = path.join(tmp, "skills-dst");
    const src = path.join(tmp, "src", "monster-workflow");
    const dst = path.join(root, "monster-workflow");

    writeManagedSkill(src, "monster-workflow", {
      "SKILL.md": "new skill v2",
      "references/legacy-v3-colab.md": "legacy doc",
    });
    writeManagedSkill(dst, "monster-workflow", {
      "SKILL.md": "old skill v1",
      "references/orientation-contract.md": "stale unmodified",
      "references/user-edited.md": "original content",
    });
    // User modifies one previously managed file and adds one unmanaged file
    writeFileSync(path.join(dst, "references", "user-edited.md"), "user modified content");
    writeFileSync(path.join(dst, "references", "my-notes.md"), "keep me");

    const res = mirrorSkillDir(src, dst, { allowedRoot: root, sourceId: "monster-workflow" });
    assert.deepEqual(res.removedFiles, ["references/orientation-contract.md"]);
    assert.deepEqual(res.skippedUserFiles, ["references/user-edited.md"]);
    assert.equal(existsSync(path.join(dst, "references", "orientation-contract.md")), false);
    assert.equal(readFileSync(path.join(dst, "references", "user-edited.md"), "utf8"), "user modified content");
    assert.equal(readFileSync(path.join(dst, "references", "my-notes.md"), "utf8"), "keep me");
    assert.equal(readFileSync(path.join(dst, "references", "legacy-v3-colab.md"), "utf8"), "legacy doc");
    assert.equal(readFileSync(path.join(dst, "SKILL.md"), "utf8"), "new skill v2");
  } finally {
    rmSync(tmp, { recursive: true, force: true });
  }
});

test("mirrorSkillDir rejects symlink target, symlink subdir, unmanaged dir, missing SKILL.md, and root paths", () => {
  const tmp = mkdtempSync(path.join(os.tmpdir(), "sync-mirror-sec-"));
  try {
    const srcRoot = path.join(tmp, "src-root");
    const dstRoot = path.join(tmp, "dst-root");
    const outside = path.join(tmp, "outside-victim");
    mkdirSync(dstRoot, { recursive: true });
    mkdirSync(outside, { recursive: true });
    writeFileSync(path.join(outside, "my-file.txt"), "precious");

    const src = path.join(srcRoot, "monster-workflow");
    writeManagedSkill(src, "monster-workflow", { "SKILL.md": "skill" });

    // 1. Symlink target pointing outside MUST be rejected without deleting outside file
    const symDst = path.join(dstRoot, "monster-workflow");
    symlinkSync(outside, symDst);
    assert.throws(
      () => mirrorSkillDir(src, symDst, { allowedRoot: dstRoot, sourceId: "monster-workflow" }),
      /符号链接/,
    );
    assert.equal(existsSync(path.join(outside, "my-file.txt")), true);
    rmSync(symDst, { force: true });

    // 2. Symlink subdirectory inside managed dst MUST be rejected
    writeManagedSkill(symDst, "monster-workflow", { "SKILL.md": "old" });
    symlinkSync(outside, path.join(symDst, "sublink"));
    assert.throws(
      () => mirrorSkillDir(src, symDst, { allowedRoot: dstRoot, sourceId: "monster-workflow" }),
      /符号链接/,
    );
    assert.equal(existsSync(path.join(outside, "my-file.txt")), true);
    rmSync(symDst, { recursive: true, force: true });

    // 3. Unmanaged user directory without .package-skill.json MUST be rejected
    mkdirSync(symDst, { recursive: true });
    writeFileSync(path.join(symDst, "my-own-file.txt"), "user owns this");
    assert.throws(
      () => mirrorSkillDir(src, symDst, { allowedRoot: dstRoot, sourceId: "monster-workflow" }),
      /非本工具管理|来源不匹配/,
    );
    assert.equal(existsSync(path.join(symDst, "my-own-file.txt")), true);

    // syncSkillsRoot with skipUnmanaged leaves user directory untouched
    const syncRes = syncSkillsRoot(srcRoot, dstRoot, { skipUnmanaged: true });
    assert.equal(syncRes.length, 0);
    assert.equal(existsSync(path.join(symDst, "my-own-file.txt")), true);

    // 4. Missing SKILL.md rejected
    const badSrc = path.join(srcRoot, "broken-skill");
    mkdirSync(badSrc, { recursive: true });
    writeFileSync(path.join(badSrc, "README.md"), "no skill md");
    assert.throws(
      () => mirrorSkillDir(badSrc, path.join(dstRoot, "broken-skill"), { allowedRoot: dstRoot }),
      /SKILL\.md/,
    );

    // 5. Empty and root paths rejected
    assert.throws(() => mirrorSkillDir("", symDst), /不能为空/);
    assert.throws(() => mirrorSkillDir(src, "/"), /根目录/);
  } finally {
    rmSync(tmp, { recursive: true, force: true });
  }
});

test("mirrorSkillDir rejects in-use user-modified and colliding unmanaged files, and removes empty subdirs via rmdirSync", () => {
  const tmp = mkdtempSync(path.join(os.tmpdir(), "sync-mirror-r2-"));
  try {
    const root = path.join(tmp, "dst-root");
    const src = path.join(tmp, "src", "monster-workflow");
    const dst = path.join(root, "monster-workflow");

    // 1. User modified an in-use managed file while upstream also updates it -> abort with conflict, preserve file
    writeManagedSkill(src, "monster-workflow", {
      "SKILL.md": "upstream v2",
      "references/guide.md": "upstream guide v2",
    });
    writeManagedSkill(dst, "monster-workflow", {
      "SKILL.md": "upstream v1",
      "references/guide.md": "upstream guide v1",
    });
    writeFileSync(path.join(dst, "references", "guide.md"), "user customized guide");
    assert.throws(
      () => mirrorSkillDir(src, dst, { allowedRoot: root, sourceId: "monster-workflow" }),
      /冲突.*guide\.md/,
    );
    assert.equal(readFileSync(path.join(dst, "references", "guide.md"), "utf8"), "user customized guide");
    assert.equal(readFileSync(path.join(dst, "SKILL.md"), "utf8"), "upstream v1");

    // 2. User created an unmanaged file whose path collides with a brand-new upstream file -> abort cleanly
    writeManagedSkill(dst, "monster-workflow", { "SKILL.md": "upstream v1" });
    writeFileSync(path.join(dst, "references", "guide.md"), "user own guide");
    assert.throws(
      () => mirrorSkillDir(src, dst, { allowedRoot: root, sourceId: "monster-workflow" }),
      /冲突.*guide\.md/,
    );
    assert.equal(readFileSync(path.join(dst, "references", "guide.md"), "utf8"), "user own guide");

    // 3. Removing the last file inside a managed subdirectory deletes both file AND empty subdir (no ERR_FS_EISDIR)
    rmSync(dst, { recursive: true, force: true });
    writeManagedSkill(dst, "monster-workflow", {
      "SKILL.md": "upstream v1",
      "old_sub/nested/leaf.txt": "obsolete",
    });
    writeManagedSkill(src, "monster-workflow", {
      "SKILL.md": "upstream v2",
    });
    const res = mirrorSkillDir(src, dst, { allowedRoot: root, sourceId: "monster-workflow" });
    assert.deepEqual(res.removedFiles, ["old_sub/nested/leaf.txt"]);
    assert.equal(existsSync(path.join(dst, "old_sub", "nested", "leaf.txt")), false);
    assert.equal(existsSync(path.join(dst, "old_sub", "nested")), false);
    assert.equal(existsSync(path.join(dst, "old_sub")), false);
    assert.equal(readFileSync(path.join(dst, "SKILL.md"), "utf8"), "upstream v2");
  } finally {
    rmSync(tmp, { recursive: true, force: true });
  }
});

test("D2: root 12 skills + package skill update cleanly, legacy unmarked skills adopt via provable baseline, and repeated deploy has 0 source rewrites", () => {
  const tmp = mkdtempSync(path.join(os.tmpdir(), "sync-d2-root12-"));
  try {
    const { repo, base, runtime, primaryPlugin, cachePlugin, globalAgentSkills } =
      createIsolatedRuntimeFixture(tmp);

    // Capture v1 controlled skills manifest as known legacy baseline
    const manifestV1 = buildControlledSkillsManifest(repo);
    assert.equal(manifestV1.skillCount, 13);
    assert.equal(manifestV1.rootSkillCount, 12);
    assert.equal(manifestV1.packageSkillCount, 1);

    // Simulate legacy pre-D2 plugin install: all 12 root skills copied WITHOUT .package-skill.json
    for (const name of ROOT_12_SKILLS) {
      const legacyDir = path.join(primaryPlugin, "skills", name);
      mkdirSync(legacyDir, { recursive: true });
      writeFileSync(path.join(legacyDir, "SKILL.md"), `# ${name} v1\n`);
    }
    // User customized ONE root skill in cachePlugin (unmarked & modified -> MUST be preserved!)
    const userModifiedCacheSkill = path.join(cachePlugin, "skills", "setup");
    mkdirSync(userModifiedCacheSkill, { recursive: true });
    writeFileSync(path.join(userModifiedCacheSkill, "SKILL.md"), "# user custom setup\n");

    // In globalAgentSkills (~/.agents/skills):
    // 1. Explicitly managed monster-workflow -> MUST update
    writeManagedSkill(
      path.join(globalAgentSkills, "monster-workflow"),
      "packages/monster/skills/monster-workflow",
      { "SKILL.md": "# monster-workflow v1\n", "references/vnext.md": "vnext reference v1\n" },
    );
    // 2. Unmarked user skill with same name as a root skill -> MUST NEVER be overwritten or adopted!
    mkdirSync(path.join(globalAgentSkills, "game-studio"), { recursive: true });
    writeFileSync(
      path.join(globalAgentSkills, "game-studio", "SKILL.md"),
      "# game-studio v1\n",
    );

    // Upgrade ALL 12 root skills + 1 package skill to v2 in source repo
    for (const name of ROOT_12_SKILLS) {
      writeFileSync(path.join(repo, "skills", name, "SKILL.md"), `# ${name} v2\n`);
    }
    writeFileSync(
      path.join(repo, "packages/monster/skills/monster-workflow/SKILL.md"),
      "# monster-workflow v2\n",
    );

    const legacyBaselines: Record<string, Array<Record<string, string>>> = {};
    for (const [name, entry] of Object.entries(manifestV1.skills)) {
      legacyBaselines[name] = [entry.files];
    }

    const first = syncRuntime({
      repo,
      base,
      runtime,
      primaryPlugin,
      pluginDirs: [primaryPlugin, cachePlugin],
      globalAgentSkills,
      knownLegacyBaselines: legacyBaselines,
      quiet: true,
    });

    // 1. Primary plugin: all 12 root skills adopted & updated + 1 package skill added = 13/13 itemized
    const primarySkills = first.skills[primaryPlugin];
    assert.equal(primarySkills.length, 13);
    for (const name of ROOT_12_SKILLS) {
      const item = primarySkills.find((s) => s.skill === name);
      assert.ok(item, `missing itemized result for ${name}`);
      assert.equal(item.status, "updated", `${name} should update from legacy v1`);
      assert.equal(item.adoptedLegacy, true);
      assert.equal(
        readFileSync(path.join(primaryPlugin, "skills", name, "SKILL.md"), "utf8"),
        `# ${name} v2\n`,
      );
      assert.equal(
        existsSync(path.join(primaryPlugin, "skills", name, SKILL_MARKER_FILE)),
        true,
      );
    }
    const mwPrimary = primarySkills.find((s) => s.skill === "monster-workflow");
    assert.equal(mwPrimary?.status, "added");

    // 2. Cache plugin: custom user-edited "setup" preserved as conflict_preserved; other 12 added cleanly
    const cacheSkills = first.skills[cachePlugin];
    assert.equal(cacheSkills.length, 13);
    const cacheSetup = cacheSkills.find((s) => s.skill === "setup");
    assert.equal(cacheSetup?.status, "conflict_preserved");
    assert.equal(
      readFileSync(path.join(userModifiedCacheSkill, "SKILL.md"), "utf8"),
      "# user custom setup\n",
    );

    // 3. Global ~/.agents/skills: ONLY managed monster-workflow updated; unmarked game-studio untouched; missing not added
    const globalSkills = first.skills[globalAgentSkills];
    assert.equal(globalSkills.length, 13);
    assert.equal(
      globalSkills.find((s) => s.skill === "monster-workflow")?.status,
      "updated",
    );
    assert.equal(
      readFileSync(path.join(globalAgentSkills, "monster-workflow", "SKILL.md"), "utf8"),
      "# monster-workflow v2\n",
    );
    assert.equal(
      globalSkills.find((s) => s.skill === "game-studio")?.status,
      "conflict_preserved",
    );
    assert.equal(
      readFileSync(path.join(globalAgentSkills, "game-studio", "SKILL.md"), "utf8"),
      "# game-studio v1\n",
    );
    assert.equal(
      existsSync(path.join(globalAgentSkills, "game-studio", SKILL_MARKER_FILE)),
      false,
    );
    assert.equal(
      existsSync(path.join(globalAgentSkills, "canvas-authoring")),
      false,
    );

    // 4. Dependency sync skipped because lockfile/platform/node/installed manifest matched
    assert.equal(first.depsSynced, false);
    assert.equal(first.depsSkipReason, "lock_platform_node_manifest_unchanged");

    // 5. Repeated deploy with ZERO changes -> 0 runtime source rewrites and 0 skill file rewrites!
    const sampleRuntimeFile = path.join(runtime, "src/server/http.ts");
    const sampleSkillFile = path.join(primaryPlugin, "skills/game-studio/SKILL.md");
    const mtimeRuntimeBefore = statSync(sampleRuntimeFile).mtimeMs;
    const mtimeSkillBefore = statSync(sampleSkillFile).mtimeMs;

    const second = syncRuntime({
      repo,
      base,
      runtime,
      primaryPlugin,
      pluginDirs: [primaryPlugin],
      globalAgentSkills,
      quiet: true,
    });

    assert.equal(second.runtimeFiles.written, 0);
    assert.equal(second.runtimeFiles.removed, 0);
    assert.ok(second.runtimeFiles.unchanged > 0);
    assert.equal(second.depsSynced, false);
    assert.equal(statSync(sampleRuntimeFile).mtimeMs, mtimeRuntimeBefore);
    assert.equal(statSync(sampleSkillFile).mtimeMs, mtimeSkillBefore);
    for (const item of second.skills[primaryPlugin]) {
      assert.equal(item.status, "unchanged", `${item.skill} should be unchanged`);
      assert.equal(item.writtenFiles.length, 0);
      assert.equal(item.markerWritten, false);
    }
  } finally {
    rmSync(tmp, { recursive: true, force: true });
  }
});

test("D2: detects same-version content drift and heals it cleanly", () => {
  const tmp = mkdtempSync(path.join(os.tmpdir(), "sync-d2-drift-"));
  try {
    const { repo, base, runtime, primaryPlugin } = createIsolatedRuntimeFixture(tmp);

    syncRuntime({
      repo,
      base,
      runtime,
      primaryPlugin,
      pluginDirs: [primaryPlugin],
      globalAgentSkills: null,
      quiet: true,
    });

    // No drift right after clean sync
    const manifest = buildControlledSkillsManifest(repo);
    assert.equal(detectRuntimeDrift(repo, runtime, manifest).hasContentDrift, false);
    assert.equal(
      detectSkillsDrift(manifest, path.join(primaryPlugin, "skills")).inSync,
      true,
    );

    // Mutate source content WITHOUT changing studioVersionMarker -> same-version drift!
    writeFileSync(
      path.join(repo, "src/server/http.ts"),
      "// http server drifted under same version\n",
    );
    writeFileSync(
      path.join(repo, "skills/game-studio/SKILL.md"),
      "# game-studio drifted under same version\n",
    );

    const drift = detectRuntimeDrift(repo, runtime);
    assert.equal(drift.sameVersionMarker, true);
    assert.equal(drift.sameVersionContentDrift, true);
    assert.ok(drift.driftedRuntimeFiles.includes("src/server/http.ts"));
    assert.ok(drift.driftedRuntimeFiles.includes("skills/game-studio/SKILL.md"));

    const healed = syncRuntime({
      repo,
      base,
      runtime,
      primaryPlugin,
      pluginDirs: [primaryPlugin],
      globalAgentSkills: null,
      quiet: true,
    });
    assert.equal(healed.preSyncDrift.sameVersionContentDrift, true);
    assert.equal(
      readFileSync(path.join(runtime, "src/server/http.ts"), "utf8"),
      "// http server drifted under same version\n",
    );
    assert.equal(
      readFileSync(path.join(primaryPlugin, "skills/game-studio/SKILL.md"), "utf8"),
      "# game-studio drifted under same version\n",
    );
    assert.equal(detectRuntimeDrift(repo, runtime).hasContentDrift, false);
  } finally {
    rmSync(tmp, { recursive: true, force: true });
  }
});

test("D2: filtered backup excludes .venv/.blender-venv/credentials/project data and transactional rollback restores prior state on mid-switch failure", () => {
  const tmp = mkdtempSync(path.join(os.tmpdir(), "sync-d2-rollback-"));
  try {
    const { repo, base, runtime, primaryPlugin } = createIsolatedRuntimeFixture(tmp);

    // Initial clean sync (v1)
    syncRuntime({
      repo,
      base,
      runtime,
      primaryPlugin,
      pluginDirs: [primaryPlugin],
      globalAgentSkills: null,
      quiet: true,
    });

    // Plant protected runtime-owned user environments, credentials & project data inside runtime
    const protectedFixtures: Record<string, string> = {
      "packages/monster/.venv/bin/python": "venv-binary",
      "packages/monster/.blender-venv/bin/python": "blender-venv-binary",
      "packages/monster/endpoint_registry.json": '{"token":"secret"}',
      "packages/monster/.env": "API_KEY=secret\n",
      "packages/monster/.env.local": "LOCAL_SECRET=1\n",
      "packages/monster/var/user-model.glb": "glb-bytes",
      ".game-studio/registry.sqlite": "sqlite-bytes",
      "scratch/user-project/state.json": '{"project":"mine"}',
    };
    for (const [rel, content] of Object.entries(protectedFixtures)) {
      const full = path.join(runtime, rel);
      mkdirSync(path.dirname(full), { recursive: true });
      writeFileSync(full, content);
    }

    // Prepare v2 changes (modify existing files + add brand-new file + modify root skill)
    writeFileSync(path.join(repo, "src/server/http.ts"), "// http server v2\n");
    writeFileSync(path.join(repo, "src/server/mcp.ts"), "// mcp server v2\n");
    writeFileSync(path.join(repo, "src/server/new-feature.ts"), "// brand new v2\n");
    writeFileSync(path.join(repo, "skills/game-studio/SKILL.md"), "# game-studio v2\n");

    // 1. Inject failure mid-runtime write -> MUST roll back completely
    for (const failPoint of [
      "after_runtime_partial_write",
      "after_plugin_skills",
      "before_commit",
    ] as const) {
      let caught: (Error & { rollback?: Record<string, unknown>; transactionLog?: string }) | null = null;
      try {
        syncRuntime({
          repo,
          base,
          runtime,
          primaryPlugin,
          pluginDirs: [primaryPlugin],
          globalAgentSkills: null,
          quiet: true,
          _testFailAt: failPoint,
        });
      } catch (err) {
        caught = err as Error & { rollback?: Record<string, unknown>; transactionLog?: string };
      }

      assert.ok(caught, `expected failure at ${failPoint}`);
      assert.equal(caught.rollback?.attempted, true);
      assert.equal(caught.rollback?.succeeded, true);
      assert.ok(caught.transactionLog && existsSync(caught.transactionLog));
      const tx = JSON.parse(readFileSync(caught.transactionLog, "utf8"));
      assert.equal(tx.status, "rolled_back");

      // Every managed runtime file & plugin skill must be restored to v1; new v2 file removed
      assert.equal(readFileSync(path.join(runtime, "src/server/http.ts"), "utf8"), "// http server v1\n");
      assert.equal(readFileSync(path.join(runtime, "src/server/mcp.ts"), "utf8"), "// mcp server v1\n");
      assert.equal(existsSync(path.join(runtime, "src/server/new-feature.ts")), false);
      assert.equal(
        readFileSync(path.join(primaryPlugin, "skills/game-studio/SKILL.md"), "utf8"),
        "# game-studio v1\n",
      );

      // Every protected runtime file must remain untouched AND NEVER copied into backup!
      for (const [rel, content] of Object.entries(protectedFixtures)) {
        assert.equal(readFileSync(path.join(runtime, rel), "utf8"), content, `runtime protected ${rel}`);
        assert.equal(
          existsSync(path.join(tx.backup, "runtime", rel)),
          false,
          `backup must exclude protected path ${rel}`,
        );
      }
    }

    // 2. Subsequent normal sync succeeds cleanly while still excluding protected paths from backup
    const okResult = syncRuntime({
      repo,
      base,
      runtime,
      primaryPlugin,
      pluginDirs: [primaryPlugin],
      globalAgentSkills: null,
      quiet: true,
    });
    assert.equal(readFileSync(path.join(runtime, "src/server/http.ts"), "utf8"), "// http server v2\n");
    assert.equal(readFileSync(path.join(runtime, "src/server/new-feature.ts"), "utf8"), "// brand new v2\n");
    assert.equal(
      readFileSync(path.join(primaryPlugin, "skills/game-studio/SKILL.md"), "utf8"),
      "# game-studio v2\n",
    );
    for (const [rel, content] of Object.entries(protectedFixtures)) {
      assert.equal(readFileSync(path.join(runtime, rel), "utf8"), content);
      assert.equal(existsSync(path.join(okResult.backup, "runtime", rel)), false);
    }
  } finally {
    rmSync(tmp, { recursive: true, force: true });
  }
});
