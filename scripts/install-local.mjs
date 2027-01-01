import {
  cpSync,
  existsSync,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  readdirSync,
  renameSync,
  rmSync,
  writeFileSync,
} from "node:fs";
import { spawnSync } from "node:child_process";
import os from "node:os";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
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
  planSkillsRootSync,
  syncSkillsRoot,
} from "./sync-skill-mirror.mjs";
import {
  RUNTIME_DEPS_STATE_FILE,
  RUNTIME_MANIFEST_FILE,
  collectManagedRuntimeManifest,
  computeDependencyFingerprint,
  mergeLegacyBaselines,
} from "./sync-runtime.mjs";

function writeJson(file, value) {
  mkdirSync(path.dirname(file), { recursive: true });
  writeFileSync(file, JSON.stringify(value, null, 2) + "\n");
}

function readJsonSafe(file) {
  if (!existsSync(file)) return null;
  try {
    return JSON.parse(readFileSync(file, "utf8"));
  } catch {
    return null;
  }
}

function preserveProtectedRuntimePaths(
  fromRuntime,
  toRuntime,
  currentRel = "",
) {
  const dir = currentRel ? path.join(fromRuntime, currentRel) : fromRuntime;
  if (!existsSync(dir)) return;
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const rel = currentRel ? `${currentRel}/${entry.name}` : entry.name;
    // `node_modules` is freshly copied; `skills` (including user files & protected files
    // inside skills) was already carried into stagedRuntime/skills prior to swap.
    if (rel === "node_modules" || rel === "skills") continue;
    if (isProtectedRuntimeRelativePath(rel)) {
      const target = path.join(toRuntime, rel);
      if (!existsSync(target)) {
        mkdirSync(path.dirname(target), { recursive: true });
        renameSync(path.join(fromRuntime, rel), target);
      }
      continue;
    }
    if (entry.isDirectory()) {
      preserveProtectedRuntimePaths(fromRuntime, toRuntime, rel);
    }
  }
}

/**
 * Stage the new runtime, carry existing `runtime/skills` losslessly into the staging tree,
 * run controlled skill sync & conflict checks on the staged tree BEFORE swapping `runtime`,
 * then atomically switch `runtime`, migrate non-skill protected paths, sync `plugin/skills`,
 * write `install-skills-report.json`, and only clean up `previousRuntime` at the very end.
 */
export function stageAndInstallRuntime(options = {}) {
  const repo = path.resolve(
    options.repo ||
      path.resolve(path.dirname(fileURLToPath(import.meta.url)), ".."),
  );
  const base = path.resolve(
    options.base ||
      path.join(
        os.homedir(),
        ".local/share/codex-integrations/game-studio-local",
      ),
  );
  const runtime = path.resolve(options.runtime || path.join(base, "runtime"));
  const plugin = path.resolve(
    options.plugin || path.join(base, "plugins/game-studio"),
  );

  mkdirSync(base, { recursive: true });
  assertSafePathWithin(runtime, base, "runtime 根目录");
  assertSafePathWithin(plugin, path.dirname(plugin), "插件根目录");

  const controlledSkillsManifest = buildControlledSkillsManifest(repo);
  const prevRuntimeSkillsManifest = readJsonSafe(
    path.join(runtime, SKILLS_MANIFEST_RELATIVE_PATH),
  );
  const builtInBaselines = mergeLegacyBaselines(
    options.knownLegacyBaselines,
    prevRuntimeSkillsManifest,
    loadBuiltInLegacySkillBaselines(),
  );

  // Phase 1: Pre-flight conflict & symlink validation on existing runtime/skills and plugin/skills
  const existingRuntimeSkills = path.join(runtime, "skills");
  if (existsSync(existingRuntimeSkills)) {
    planSkillsRootSync(path.join(repo, "skills"), existingRuntimeSkills, {
      allowedRoot: runtime,
      manifest: controlledSkillsManifest,
      knownLegacyBaselines: builtInBaselines,
      allowLegacyAdoption: true,
      onConflict: "preserve",
      reportAll: true,
    });
  }
  const pluginSkillsDir = path.join(plugin, "skills");
  if (existsSync(pluginSkillsDir)) {
    planSkillsRootSync(path.join(repo, "skills"), pluginSkillsDir, {
      allowedRoot: plugin,
      manifest: controlledSkillsManifest,
      knownLegacyBaselines: builtInBaselines,
      allowLegacyAdoption: true,
      onConflict: "preserve",
      reportAll: true,
    });
  }

  // Phase 2: Build stagedRuntime including a lossless copy of existing runtime/skills
  const stagedRuntime = mkdtempSync(path.join(base, "runtime-next-"));
  let swapped = false;
  try {
    const entries = [
      "src",
      "packages",
      "assets",
      "dist",
      ...(options.skipNodeModules ? [] : ["node_modules"]),
      "package.json",
      "package-lock.json",
      "plugin.json",
      "mcp.json",
      ...readdirSync(repo).filter((file) =>
        /^README(?:\.[\w-]+)?\.md$/.test(file),
      ),
      "CONTRIBUTING.md",
      "LICENSE",
      "docs",
      "licenses",
      "AGENTS.md",
      "samples",
      "scripts",
    ].filter((entry) => existsSync(path.join(repo, entry)));

    for (const entry of entries) {
      const destination = path.join(stagedRuntime, entry);
      mkdirSync(path.dirname(destination), { recursive: true });
      cpSync(path.join(repo, entry), destination, {
        recursive: true,
        verbatimSymlinks: true,
        filter: (source) => runtimeCopyFilter(entry, source, repo),
      });
    }
    writeJson(
      path.join(stagedRuntime, RUNTIME_MANIFEST_FILE),
      collectManagedRuntimeManifest(repo),
    );
    writeJson(
      path.join(stagedRuntime, RUNTIME_DEPS_STATE_FILE),
      computeDependencyFingerprint(repo),
    );

    // Losslessly carry existing runtime/skills (user-modified files, user-notes.md,
    // and protected files like .env.local) into stagedRuntime/skills BEFORE syncing!
    const stagedSkillsDir = path.join(stagedRuntime, "skills");
    if (existsSync(existingRuntimeSkills)) {
      cpSync(existingRuntimeSkills, stagedSkillsDir, { recursive: true });
    } else {
      mkdirSync(stagedSkillsDir, { recursive: true });
    }

    // Run controlled skill mirror on stagedRuntime/skills and verify BEFORE swapping!
    const stagedSkillPlans = planSkillsRootSync(
      path.join(repo, "skills"),
      stagedSkillsDir,
      {
        allowedRoot: stagedRuntime,
        manifest: controlledSkillsManifest,
        knownLegacyBaselines: builtInBaselines,
        allowLegacyAdoption: true,
        onConflict: "preserve",
        reportAll: true,
      },
    );
    const runtimeSkillsReport = stagedSkillPlans.map((plan) => ({
      skill: plan.skill,
      ...applySkillDirPlan(plan),
    }));

    // Phase 3: Stop service (optional hook) and atomically swap stagedRuntime -> runtime
    if (typeof options.beforeSwap === "function") {
      options.beforeSwap();
    }
    const previousRuntime = path.join(base, "runtime-previous");
    rmSync(previousRuntime, { recursive: true, force: true });
    if (existsSync(runtime)) renameSync(runtime, previousRuntime);
    renameSync(stagedRuntime, runtime);
    swapped = true;

    if (existsSync(previousRuntime)) {
      preserveProtectedRuntimePaths(previousRuntime, runtime);
    }

    // Phase 4: Sync plugin/skills and write itemized install report BEFORE removing previousRuntime
    mkdirSync(pluginSkillsDir, { recursive: true });
    const pluginSkillsReport = syncSkillsRoot(
      path.join(repo, "skills"),
      pluginSkillsDir,
      {
        allowedRoot: plugin,
        manifest: controlledSkillsManifest,
        knownLegacyBaselines: builtInBaselines,
        allowLegacyAdoption: true,
        onConflict: "preserve",
        reportAll: true,
      },
    );

    const installSkillsReport = {
      installedAt: new Date().toISOString(),
      skillsManifestDigest: controlledSkillsManifest.digest,
      targets: {
        [pluginSkillsDir]: pluginSkillsReport,
        [path.join(runtime, "skills")]: runtimeSkillsReport,
      },
      unresolvedConflicts: [
        ...pluginSkillsReport
          .filter((item) => item.status === "conflict_preserved")
          .map((item) => ({
            target: pluginSkillsDir,
            skill: item.skill,
            conflicts: item.conflicts,
          })),
        ...runtimeSkillsReport
          .filter((item) => item.status === "conflict_preserved")
          .map((item) => ({
            target: path.join(runtime, "skills"),
            skill: item.skill,
            conflicts: item.conflicts,
          })),
      ],
    };
    writeJson(
      path.join(runtime, "install-skills-report.json"),
      installSkillsReport,
    );

    // Only clean up previousRuntime after all verification & reporting succeeded
    if (existsSync(previousRuntime)) {
      rmSync(previousRuntime, { recursive: true, force: true });
    }

    return {
      controlledSkillsManifest,
      pluginSkillsReport,
      runtimeSkillsReport,
      installSkillsReport,
    };
  } finally {
    if (!swapped && existsSync(stagedRuntime)) {
      rmSync(stagedRuntime, { recursive: true, force: true });
    }
  }
}

async function runCliInstaller() {
  // The plugin cache contains only skills and configuration. Its runtime lives
  // outside the cache so Codex can replace the cache without losing dependencies.
  const repo = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
  const base = path.join(
    os.homedir(),
    ".local/share/codex-integrations/game-studio-local",
  );
  const runtime = path.join(base, "runtime");
  const plugin = path.join(base, "plugins/game-studio");
  const studioHome = path.resolve(
    process.env.STUDIO_HOME || path.join(os.homedir(), ".game-studio"),
  );
  const port = Number(process.env.PORT || 4310);
  const label = "local.codex.game-studio";
  if (process.platform !== "darwin")
    throw new Error("This local installer currently supports macOS.");
  if (Number(process.versions.node.split(".")[0]) < 24)
    throw new Error("Node 24+ is required.");
  if (!Number.isInteger(port) || port < 1024 || port > 65535)
    throw new Error("Invalid PORT.");
  function run(command, args, cwd = repo) {
    const result = spawnSync(command, args, { cwd, stdio: "inherit" });
    if (result.error) throw result.error;
    if (result.status !== 0)
      throw new Error(`${command} failed (${result.status}).`);
  }
  const xml = (value) =>
    String(value)
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;");

  if (!existsSync(path.join(repo, "node_modules/tsx/dist/cli.mjs")))
    run("npm", ["ci"]);
  run("npm", ["run", "build"]);

  const domain = `gui/${process.getuid()}`;
  const { controlledSkillsManifest, pluginSkillsReport, installSkillsReport } =
    stageAndInstallRuntime({
      repo,
      base,
      runtime,
      plugin,
      beforeSwap: () => {
        spawnSync("launchctl", ["bootout", `${domain}/${label}`], {
          stdio: "ignore",
        });
      },
    });

  console.log(
    `Skills synced (${controlledSkillsManifest.skillCount}): ${pluginSkillsReport
      .map((item) => `${item.skill}=${item.status}`)
      .join(", ")}`,
  );
  if (installSkillsReport.unresolvedConflicts.length > 0) {
    console.warn(
      `Preserved conflicting skills: ${JSON.stringify(installSkillsReport.unresolvedConflicts)}`,
    );
  }

  mkdirSync(path.join(plugin, "assets"), { recursive: true });
  cpSync(
    path.join(repo, "assets/icon.svg"),
    path.join(plugin, "assets/icon.svg"),
  );
  const portable = JSON.parse(
    readFileSync(path.join(repo, "plugin.json"), "utf8"),
  );
  writeJson(path.join(plugin, ".codex-plugin/plugin.json"), {
    name: portable.name,
    version: portable.version,
    description: portable.description,
    skills: "./skills/",
    mcpServers: "./.mcp.json",
    interface: {
      ...portable.extensions["com.openai"].interface,
      composerIcon: "./assets/icon.svg",
      logo: "./assets/icon.svg",
      longDescription:
        "本地 Alpha：Codex 侧边栏与聊天内嵌工作台，共用项目、资源版本、自由画布与人工角色制作流程。自动模型生成与 Blender/Godot worker 尚未接入。",
      category: "Design",
      capabilities: ["Interactive", "Read", "Write"],
      defaultPrompt: [
        "打开 Open Game Studio 工作台，让我体验示例项目。",
        "列出 Open Game Studio 项目和画布。",
      ],
    },
  });
  const args = [
    path.join(runtime, "node_modules/tsx/dist/cli.mjs"),
    path.join(runtime, "src/server/mcp.ts"),
  ];
  writeJson(path.join(plugin, ".mcp.json"), {
    mcpServers: {
      "game-studio": {
        command: process.execPath,
        args,
        cwd: runtime,
        env: { STUDIO_HOME: studioHome, PORT: String(port) },
        startup_timeout_sec: 30,
      },
    },
  });
  writeJson(path.join(base, ".agents/plugins/marketplace.json"), {
    name: "game-studio-local",
    interface: { displayName: "Open Game Studio 本地体验" },
    plugins: [
      {
        name: "game-studio",
        source: { source: "local", path: "./plugins/game-studio" },
        policy: { installation: "AVAILABLE", authentication: "ON_USE" },
        category: "Design",
      },
    ],
  });
  run("codex", ["plugin", "marketplace", "add", base, "--json"]);
  run("codex", ["plugin", "add", "game-studio@game-studio-local", "--json"]);
  mkdirSync(studioHome, { recursive: true });
  const agent = path.join(
    os.homedir(),
    "Library/LaunchAgents",
    `${label}.plist`,
  );
  mkdirSync(path.dirname(agent), { recursive: true });
  writeFileSync(
    agent,
    `<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>Label</key><string>${label}</string>
<key>ProgramArguments</key><array><string>${xml(process.execPath)}</string><string>${xml(args[0])}</string><string>${xml(path.join(runtime, "src/server/http.ts"))}</string><string>--production</string></array>
<key>WorkingDirectory</key><string>${xml(runtime)}</string>
<key>EnvironmentVariables</key><dict><key>STUDIO_HOME</key><string>${xml(studioHome)}</string><key>PORT</key><string>${port}</string></dict>
<key>RunAtLoad</key><true/><key>KeepAlive</key><true/><key>ThrottleInterval</key><integer>10</integer>
<key>StandardOutPath</key><string>${xml(path.join(studioHome, "http.log"))}</string>
<key>StandardErrorPath</key><string>${xml(path.join(studioHome, "http.error.log"))}</string>
</dict></plist>
`,
  );
  run("launchctl", ["bootstrap", domain, agent]);
  for (let attempt = 0; attempt < 30; attempt++) {
    try {
      const response = await fetch(`http://127.0.0.1:${port}/api/health`);
      if (response.ok && (await response.json()).schemaVersion === 1) {
        console.log(
          `Open Game Studio installed and running: http://127.0.0.1:${port}`,
        );
        console.log(
          `Runtime: ${runtime}\nService: ${agent}\nRegistry: ${studioHome}`,
        );
        process.exit(0);
      }
    } catch {}
    await new Promise((resolve) => setTimeout(resolve, 500));
  }
  throw new Error(
    `Workbench did not become ready; inspect ${studioHome}/http.error.log.`,
  );
}

if (
  process.argv[1] &&
  import.meta.url === pathToFileURL(path.resolve(process.argv[1])).href
) {
  await runCliInstaller();
}
