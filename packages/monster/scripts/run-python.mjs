import { spawnSync } from "node:child_process";
import { existsSync, readFileSync } from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const PACKAGE_NAME = "@open-game-studio/monster";
const root = fileURLToPath(new URL("..", import.meta.url));
const relVenvBin = process.platform === "win32" ? ".venv/Scripts/python.exe" : ".venv/bin/python";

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

export function resolvePythonSelection(env = process.env, packageRoot = root) {
  // 1. Explicit MONSTER_PYTHON
  const explicitPy = (env.MONSTER_PYTHON || "").trim();
  if (explicitPy) {
    return { executable: explicitPy, source: "explicit_env", packageRoot };
  }

  // 1b. Explicit MONSTER_PACKAGE_ROOT/.venv (must be verified package)
  const explicitPkgRoot = (env.MONSTER_PACKAGE_ROOT || "").trim();
  if (explicitPkgRoot) {
    const resolvedExplicitRoot = path.resolve(explicitPkgRoot);
    const explicitVenvPy = path.join(resolvedExplicitRoot, relVenvBin);
    if (isVerifiedMonsterPackage(resolvedExplicitRoot) && existsSync(explicitVenvPy)) {
      return { executable: explicitVenvPy, source: "explicit_package_venv", packageRoot: resolvedExplicitRoot };
    }
  }

  // 2. Current package environment (<packageRoot>/.venv)
  const localVenvPy = path.join(packageRoot, relVenvBin);
  if (existsSync(localVenvPy)) {
    return { executable: localVenvPy, source: "package_venv", packageRoot };
  }

  // 3. Verified registered runtime environment (NO personal absolute checkout fallback!)
  const regRoot = (env.MONSTER_REGISTERED_RUNTIME_ROOT || "").trim()
    ? path.resolve(env.MONSTER_REGISTERED_RUNTIME_ROOT.trim())
    : path.join(os.homedir(), ".local", "share", "codex-integrations", "game-studio-local", "runtime", "packages", "monster");
  const regVenvPy = path.join(regRoot, relVenvBin);
  if (isVerifiedMonsterPackage(regRoot) && existsSync(regVenvPy)) {
    return { executable: regVenvPy, source: "registered_runtime_venv", packageRoot };
  }

  // 4. System python3 (strictly read-only: NEVER silently create venv or run pip!)
  return { executable: "python3", source: "system_python", packageRoot };
}

function prepareClientVenv(packageRoot = root) {
  const venvDir = path.join(packageRoot, ".venv");
  const venvPy = path.join(packageRoot, relVenvBin);
  const basePy = (process.env.MONSTER_PYTHON || "").trim() || "python3";
  console.error(`[Monster] 正在显式准备客户端环境: ${venvDir} ...`);
  if (!existsSync(venvPy)) {
    const create = spawnSync(basePy, ["-m", "venv", venvDir], {
      cwd: packageRoot,
      stdio: "inherit",
    });
    if (create.status !== 0) {
      throw new Error(`创建 Monster 虚拟环境失败 (${venvDir})，请检查 Python 环境。`);
    }
  }
  const install = spawnSync(
    venvPy,
    ["-m", "pip", "install", "-q", "-r", "integration/requirements.txt"],
    { cwd: packageRoot, stdio: "inherit" },
  );
  if (install.status !== 0) {
    throw new Error("安装 Monster 云端客户端依赖失败，请检查网络连接或 Python 环境。");
  }
  console.log(JSON.stringify({ status: "PREPARED", venv: venvDir, python: venvPy }, null, 2));
}

const isMain = process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);
if (isMain) {
  const args = process.argv.slice(2);
  if (args[0] === "--prepare-client-env") {
    prepareClientVenv(root);
    process.exit(0);
  }

  const selection = resolvePythonSelection(process.env, root);

  if (args[0] === "--doctor") {
    const docRes = spawnSync(selection.executable, [path.join(root, "scripts", "monster_env.py"), "--json", ...args.slice(1)], {
      cwd: root,
      stdio: "inherit",
    });
    if (docRes.error) throw docRes.error;
    process.exit(docRes.status ?? 1);
  }

  const isClientCall = args[0] && String(args[0]).includes("monster_client.py");
  const isHelpOnly = args.includes("-h") || args.includes("--help");
  if (isClientCall && !isHelpOnly) {
    const probe = spawnSync(selection.executable, ["-c", "import gradio_client"], {
      cwd: root,
      stdio: "ignore",
    });
    if (probe.status !== 0) {
      console.error(
        `[Monster] 缺少云端客户端依赖 gradio_client（当前解析 Python: ${selection.executable}，来源: ${selection.source}）。\n` +
        `为防止静默创建环境或跨目录混用，已禁止隐式安装；请按需显式执行：\n` +
        `  1. 仅诊断环境：node packages/monster/scripts/run-python.mjs --doctor\n` +
        `  2. 首次显式准备云端客户端环境：node packages/monster/scripts/run-python.mjs --prepare-client-env\n` +
        `  3. 或通过 MONSTER_PYTHON 指定已配置好的 Python 解释器。`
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
