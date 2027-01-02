import { spawnSync } from "node:child_process";
import {
  accessSync,
  constants as fsConstants,
  existsSync,
  readFileSync,
  statSync,
} from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const PACKAGE_NAME = "@open-game-studio/monster";
const root = fileURLToPath(new URL("..", import.meta.url));
const relVenvBin =
  process.platform === "win32"
    ? ".venv/Scripts/python.exe"
    : ".venv/bin/python";

function expandHomePath(raw, homeDir = os.homedir()) {
  if (!raw) return raw;
  if (raw === "~") return homeDir;
  if (raw.startsWith("~/") || raw.startsWith("~\\")) {
    return path.join(homeDir, raw.slice(2));
  }
  return raw;
}

function isExecutableFile(targetPath) {
  if (!targetPath) return false;
  try {
    const st = statSync(targetPath);
    if (!st.isFile()) return false;
    if (process.platform !== "win32") {
      accessSync(targetPath, fsConstants.X_OK);
    }
    return true;
  } catch {
    return false;
  }
}

function findOnPath(cmd, env = process.env) {
  if (!cmd) return null;
  if (cmd.includes("/") || cmd.includes("\\") || path.isAbsolute(cmd)) {
    const absPath = path.resolve(cmd);
    return isExecutableFile(absPath) ? absPath : null;
  }
  const pathDirs = (env.PATH || "").split(path.delimiter).filter(Boolean);
  for (const dir of pathDirs) {
    const cand = path.join(dir, cmd);
    if (isExecutableFile(cand)) return cand;
  }
  return null;
}

function isVerifiedMonsterPackage(dir) {
  const pkgFile = path.join(dir, "package.json");
  if (!existsSync(pkgFile)) return false;
  try {
    const parsed = JSON.parse(readFileSync(pkgFile, "utf8"));
    return parsed && parsed.name === PACKAGE_NAME;
  } catch {
    return false;
  }
}

export function resolvePythonSelection(
  env = process.env,
  packageRoot = root,
  homeDir = os.homedir(),
) {
  // 1. Explicit MONSTER_PYTHON (with ~ expansion; invalid path is flagged explicitly, never silently hidden)
  const explicitPyRaw = (env.MONSTER_PYTHON || "").trim();
  if (explicitPyRaw) {
    const expanded = expandHomePath(explicitPyRaw, homeDir);
    const resolved = findOnPath(expanded, env);
    if (resolved) {
      return {
        executable: resolved,
        requested: explicitPyRaw,
        source: "explicit_env",
        valid: true,
        packageRoot,
      };
    }
    return {
      executable: path.resolve(expanded),
      requested: explicitPyRaw,
      source: "explicit_env_invalid",
      valid: false,
      packageRoot,
    };
  }

  // 1b. Explicit MONSTER_PACKAGE_ROOT/.venv (must be verified package)
  const explicitPkgRoot = (env.MONSTER_PACKAGE_ROOT || "").trim();
  if (explicitPkgRoot) {
    const resolvedExplicitRoot = path.resolve(
      expandHomePath(explicitPkgRoot, homeDir),
    );
    const explicitVenvPy = path.join(resolvedExplicitRoot, relVenvBin);
    if (
      isVerifiedMonsterPackage(resolvedExplicitRoot) &&
      isExecutableFile(explicitVenvPy)
    ) {
      return {
        executable: explicitVenvPy,
        requested: null,
        source: "explicit_package_venv",
        valid: true,
        packageRoot: resolvedExplicitRoot,
      };
    }
  }

  // 2. Current package environment (<packageRoot>/.venv)
  const localVenvPy = path.join(packageRoot, relVenvBin);
  if (isExecutableFile(localVenvPy)) {
    return {
      executable: localVenvPy,
      requested: null,
      source: "package_venv",
      valid: true,
      packageRoot,
    };
  }

  // 3. Verified registered runtime environment (NO personal absolute checkout fallback!)
  const regRoot = (env.MONSTER_REGISTERED_RUNTIME_ROOT || "").trim()
    ? path.resolve(
        expandHomePath(env.MONSTER_REGISTERED_RUNTIME_ROOT.trim(), homeDir),
      )
    : path.join(
        homeDir,
        ".local",
        "share",
        "codex-integrations",
        "game-studio-local",
        "runtime",
        "packages",
        "monster",
      );
  const regVenvPy = path.join(regRoot, relVenvBin);
  if (isVerifiedMonsterPackage(regRoot) && isExecutableFile(regVenvPy)) {
    return {
      executable: regVenvPy,
      requested: null,
      source: "registered_runtime_venv",
      valid: true,
      packageRoot,
    };
  }

  // 4. System python3 (strictly read-only: NEVER silently create venv or run pip!)
  const sysPy = findOnPath("python3", env) || "python3";
  return {
    executable: sysPy,
    requested: null,
    source: "system_python",
    valid: true,
    packageRoot,
  };
}

export function resolveBootstrapPython(
  env = process.env,
  packageRoot = root,
  homeDir = os.homedir(),
) {
  // Safe bootstrap interpreter for running read-only doctor even when MONSTER_PYTHON is invalid!
  const sel = resolvePythonSelection(env, packageRoot, homeDir);
  if (sel.valid) return sel.executable;
  const fallbackEnv = { ...env };
  delete fallbackEnv.MONSTER_PYTHON;
  return resolvePythonSelection(fallbackEnv, packageRoot, homeDir).executable;
}

function prepareClientVenv(packageRoot = root) {
  const venvDir = path.join(packageRoot, ".venv");
  const venvPy = path.join(packageRoot, relVenvBin);
  const explicit = resolvePythonSelection(process.env, packageRoot);
  if (explicit.source === "explicit_env_invalid") {
    throw new Error(
      `显式配置的 MONSTER_PYTHON=${explicit.requested} 不存在，无法创建虚拟环境。`,
    );
  }
  const basePy =
    explicit.source === "explicit_env" ? explicit.executable : "python3";
  console.error(`[Monster] 正在显式准备客户端环境: ${venvDir} ...`);
  if (!existsSync(venvPy)) {
    const create = spawnSync(basePy, ["-m", "venv", venvDir], {
      cwd: packageRoot,
      stdio: "inherit",
    });
    if (create.status !== 0) {
      throw new Error(
        `创建 Monster 虚拟环境失败 (${venvDir})，请检查 Python 环境。`,
      );
    }
  }
  const install = spawnSync(
    venvPy,
    ["-m", "pip", "install", "-q", "-r", "integration/requirements.txt"],
    { cwd: packageRoot, stdio: "inherit" },
  );
  if (install.status !== 0) {
    throw new Error(
      "安装 Monster 云端客户端依赖失败，请检查网络连接或 Python 环境。",
    );
  }
  console.log(
    JSON.stringify(
      { status: "PREPARED", venv: venvDir, python: venvPy },
      null,
      2,
    ),
  );
}

const isMain =
  process.argv[1] &&
  path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);
if (isMain) {
  const args = process.argv.slice(2);
  if (args[0] === "--prepare-client-env") {
    prepareClientVenv(root);
    process.exit(0);
  }

  const isDoctorFlag = args[0] === "--doctor";
  const isSopDoctor =
    args.length >= 2 &&
    String(args[0]).includes("monster_sop.py") &&
    args[1] === "doctor";

  if (isDoctorFlag || isSopDoctor) {
    const bootstrapPy = resolveBootstrapPython(process.env, root);
    const doctorArgs = isDoctorFlag
      ? [
          path.join(root, "scripts", "monster_env.py"),
          "--json",
          ...args.slice(1),
        ]
      : [
          path.join(root, "scripts", "monster_env.py"),
          "--json",
          ...args.slice(2),
        ];
    const docRes = spawnSync(bootstrapPy, doctorArgs, {
      cwd: root,
      stdio: "inherit",
    });
    if (docRes.error) throw docRes.error;
    process.exit(docRes.status ?? 1);
  }

  const selection = resolvePythonSelection(process.env, root);
  if (!selection.valid) {
    console.error(
      `[Monster] 显式配置的 MONSTER_PYTHON=${selection.requested}（展开路径 ${selection.executable}）不存在或不可执行。\n` +
        `请修正或取消设置 MONSTER_PYTHON，或运行只读诊断：node packages/monster/scripts/run-python.mjs --doctor`,
    );
    process.exit(1);
  }

  const isClientCall = args[0] && String(args[0]).includes("monster_client.py");
  const isHelpOnly = args.includes("-h") || args.includes("--help");
  const isDryRunShutdown =
    args.includes("shutdown") && args.includes("--dry-run");
  if (isClientCall && !isHelpOnly && !isDryRunShutdown) {
    const probe = spawnSync(
      selection.executable,
      ["-c", "import gradio_client"],
      {
        cwd: root,
        stdio: "ignore",
      },
    );
    if (probe.status !== 0) {
      console.error(
        `[Monster] 缺少云端客户端依赖 gradio_client（当前解析 Python: ${selection.executable}，来源: ${selection.source}）。\n` +
          `为防止静默创建环境或跨目录混用，已禁止隐式安装；请按需显式执行：\n` +
          `  1. 仅诊断环境：node packages/monster/scripts/run-python.mjs --doctor\n` +
          `  2. 首次显式准备云端客户端环境：node packages/monster/scripts/run-python.mjs --prepare-client-env\n` +
          `  3. 或通过 MONSTER_PYTHON 指定已配置好的 Python 解释器。`,
      );
      process.exit(1);
    }
  }

  const result = spawnSync(selection.executable, args, {
    cwd: root,
    stdio: "inherit",
  });
  if (result.error) throw result.error;
  process.exit(result.status ?? 1);
}
