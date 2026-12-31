#!/usr/bin/env python3
"""Unified Monster environment resolver and read-only machine-readable doctor (D1 / P1 #4).

Resolution order (identical across `run-python.mjs` and `monster_sop.py`):
  1. Explicit config (`MONSTER_PYTHON`, with `~` expansion — invalid path fails closed
     for execution and reports structured `explicit_env_invalid` in doctor!)
  2. Explicit `MONSTER_PACKAGE_ROOT/.venv` (verified `@open-game-studio/monster` package)
  3. Current package environment (`<package_root>/.venv`)
  4. Verified registered runtime environment (`MONSTER_REGISTERED_RUNTIME_ROOT` or
     `~/.local/share/codex-integrations/game-studio-local/runtime/packages/monster`,
     verified via `package.json` name `@open-game-studio/monster` + existing `.venv`)
  5. System Python (`python3` / `sys.executable`)

Strictly read-only during queries and doctor: ZERO implicit venv creation,
ZERO implicit `pip install`, ZERO silent cross-checkout fallbacks.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping

PACKAGE_NAME = "@open-game-studio/monster"
DEFAULT_PACKAGE_ROOT = Path(__file__).resolve().parents[1]

COMMAND_DEPENDENCY_MATRIX: dict[str, dict[str, Any]] = {
    "vnext_skin": {"python_modules": ["numpy", "scipy"], "requires_blender": True, "route": "local_vnext"},
    "vnext_solve": {"python_modules": ["torch", "numpy", "scipy"], "requires_blender": False, "route": "local_vnext"},
    "vnext_retarget": {"python_modules": ["torch", "numpy", "scipy"], "requires_blender": False, "route": "local_vnext"},
    "vnext_video_recon": {"python_modules": ["torch", "numpy", "scipy", "PIL"], "requires_blender": False, "route": "local_vnext"},
    "vnext_bake_glb": {"python_modules": ["numpy"], "requires_blender": True, "route": "local_vnext"},
    "vnext_audit_glb": {"python_modules": ["numpy"], "requires_blender": True, "route": "local_vnext"},
    "legacy_colab_client": {"python_modules": ["gradio_client"], "requires_blender": False, "route": "legacy_colab"},
}


def _venv_python_rel() -> str:
    return ".venv/Scripts/python.exe" if os.name == "nt" else ".venv/bin/python"


def _expand_path(raw: str, home: Path | None = None) -> Path:
    if raw.startswith("~") and home is not None:
        tail = raw[1:].lstrip("/\\")
        return (Path(home) / tail).resolve() if tail else Path(home).resolve()
    return Path(raw).expanduser()


def _is_verified_monster_package(root: Path) -> bool:
    pkg_json = root / "package.json"
    if not pkg_json.is_file():
        return False
    try:
        data = json.loads(pkg_json.read_text(encoding="utf-8"))
        return isinstance(data, dict) and data.get("name") == PACKAGE_NAME
    except Exception:
        return False


def _default_registered_runtime_root(home: Path | None = None) -> Path:
    base_home = Path(home).expanduser() if home is not None else Path.home()
    return base_home / ".local" / "share" / "codex-integrations" / "game-studio-local" / "runtime" / "packages" / "monster"


def resolve_python_environment(
    *,
    package_root: Path | str | None = None,
    env: Mapping[str, str] | None = None,
    home: Path | str | None = None,
) -> dict[str, Any]:
    """Deterministically resolves the Monster Python interpreter without any side effects.

    If `MONSTER_PYTHON` is explicitly configured to a non-existent path, returns
    `valid=False`, `source="explicit_env_invalid"` (consistent with `run-python.mjs`)
    rather than silently hiding the misconfiguration behind system Python.
    """
    environ = os.environ if env is None else env
    home_path = Path(home).expanduser() if home is not None else None
    pkg_root = Path(package_root).resolve() if package_root is not None else DEFAULT_PACKAGE_ROOT
    rel_py = _venv_python_rel()
    candidates_checked: list[dict[str, Any]] = []
    warnings: list[str] = []

    # 1. Explicit MONSTER_PYTHON (strict: missing explicit path is surfaced, never silently ignored!)
    explicit_py = str(environ.get("MONSTER_PYTHON") or "").strip()
    if explicit_py:
        exp_path = _expand_path(explicit_py, home_path)
        which_hit = None if (os.sep in explicit_py or explicit_py.startswith("~") or "/" in explicit_py) else shutil.which(explicit_py)
        exists = exp_path.is_file() or which_hit is not None
        resolved_exe = str(exp_path.resolve()) if exp_path.is_file() else (str(which_hit) if which_hit else str(exp_path))
        candidates_checked.append({
            "source": "explicit_env",
            "requested": explicit_py,
            "path": resolved_exe,
            "exists": exists,
            "selected": True,
        })
        if exists:
            return {
                "executable": resolved_exe,
                "requested": explicit_py,
                "source": "explicit_env",
                "valid": True,
                "package_root": str(pkg_root),
                "venv_root": None,
                "candidates_checked": candidates_checked,
                "warnings": warnings,
            }
        warnings.append(
            f"显式配置的 MONSTER_PYTHON={explicit_py!r}（展开路径 {resolved_exe}）不存在或不可执行；"
            "已拒绝静默回退至其他环境，请修正或取消设置 MONSTER_PYTHON。"
        )
        return {
            "executable": resolved_exe,
            "requested": explicit_py,
            "source": "explicit_env_invalid",
            "valid": False,
            "package_root": str(pkg_root),
            "venv_root": None,
            "candidates_checked": candidates_checked,
            "warnings": warnings,
        }

    # 1b. Explicit MONSTER_PACKAGE_ROOT/.venv
    explicit_pkg_root = str(environ.get("MONSTER_PACKAGE_ROOT") or "").strip()
    if explicit_pkg_root:
        ep_root = _expand_path(explicit_pkg_root, home_path).resolve()
        ep_py = ep_root / rel_py
        pkg_ok = _is_verified_monster_package(ep_root)
        verified = pkg_ok and ep_py.is_file()
        candidates_checked.append({
            "source": "explicit_package_venv",
            "path": str(ep_py),
            "package_verified": pkg_ok,
            "exists": ep_py.is_file(),
            "selected": verified,
        })
        if verified:
            return {
                "executable": str(ep_py.resolve()),
                "requested": None,
                "source": "explicit_package_venv",
                "valid": True,
                "package_root": str(ep_root),
                "venv_root": str((ep_root / ".venv").resolve()),
                "candidates_checked": candidates_checked,
                "warnings": warnings,
            }

    # 2. Current package environment (<package_root>/.venv)
    pkg_venv_py = pkg_root / rel_py
    pkg_exists = pkg_venv_py.is_file()
    candidates_checked.append({
        "source": "package_venv",
        "path": str(pkg_venv_py),
        "exists": pkg_exists,
        "selected": pkg_exists,
    })
    if pkg_exists:
        return {
            "executable": str(pkg_venv_py.resolve()),
            "requested": None,
            "source": "package_venv",
            "valid": True,
            "package_root": str(pkg_root),
            "venv_root": str((pkg_root / ".venv").resolve()),
            "candidates_checked": candidates_checked,
            "warnings": warnings,
        }

    # 3. Verified registered runtime environment (NO silent cross-checkout search!)
    reg_override = str(environ.get("MONSTER_REGISTERED_RUNTIME_ROOT") or "").strip()
    reg_root = (
        _expand_path(reg_override, home_path).resolve()
        if reg_override
        else _default_registered_runtime_root(home_path)
    )
    reg_py = reg_root / rel_py
    reg_pkg_ok = _is_verified_monster_package(reg_root)
    reg_ok = reg_pkg_ok and reg_py.is_file()
    candidates_checked.append({
        "source": "registered_runtime_venv",
        "path": str(reg_py),
        "package_verified": reg_pkg_ok,
        "exists": reg_py.is_file(),
        "selected": reg_ok,
    })
    if reg_ok:
        return {
            "executable": str(reg_py.resolve()),
            "requested": None,
            "source": "registered_runtime_venv",
            "valid": True,
            "package_root": str(pkg_root),
            "venv_root": str((reg_root / ".venv").resolve()),
            "candidates_checked": candidates_checked,
            "warnings": warnings,
        }

    # 4. System python3 fallback (read-only; never creates venv or installs packages!)
    sys_py = shutil.which("python3") or sys.executable or "python3"
    candidates_checked.append({
        "source": "system_python",
        "path": sys_py,
        "exists": True,
        "selected": True,
    })
    return {
        "executable": sys_py,
        "requested": None,
        "source": "system_python",
        "valid": True,
        "package_root": str(pkg_root),
        "venv_root": None,
        "candidates_checked": candidates_checked,
        "warnings": warnings,
    }


def resolve_venv_site_packages(
    *,
    package_root: Path | str | None = None,
    env: Mapping[str, str] | None = None,
    home: Path | str | None = None,
) -> list[Path]:
    """Returns ordered verified site-packages directories (highest priority FIRST)."""
    environ = os.environ if env is None else env
    home_path = Path(home).expanduser() if home is not None else None
    pkg_root = Path(package_root).resolve() if package_root is not None else DEFAULT_PACKAGE_ROOT
    py_ver = f"python{sys.version_info.major}.{sys.version_info.minor}"

    candidate_roots: list[Path] = []
    env_monster_root = str(environ.get("MONSTER_PACKAGE_ROOT") or "").strip()
    if env_monster_root:
        ep_root = _expand_path(env_monster_root, home_path).resolve()
        if _is_verified_monster_package(ep_root):
            candidate_roots.append(ep_root)
    candidate_roots.append(pkg_root)

    reg_override = str(environ.get("MONSTER_REGISTERED_RUNTIME_ROOT") or "").strip()
    reg_root = (
        _expand_path(reg_override, home_path).resolve()
        if reg_override
        else _default_registered_runtime_root(home_path)
    )
    if _is_verified_monster_package(reg_root):
        candidate_roots.append(reg_root)

    found: list[Path] = []
    seen: set[str] = set()
    for root in candidate_roots:
        venv_lib = root / ".venv" / "lib"
        if not venv_lib.is_dir():
            continue
        for sp in sorted(venv_lib.glob(f"{py_ver}/site-packages")):
            if sp.is_dir():
                key = str(sp.resolve())
                if key not in seen:
                    seen.add(key)
                    found.append(sp)
    return found


def ensure_resolved_site_packages(
    *,
    package_root: Path | str | None = None,
    env: Mapping[str, str] | None = None,
    home: Path | str | None = None,
) -> list[str]:
    """Prepends verified site-packages in exact priority order (highest priority stays at sys.path[0])."""
    ordered = resolve_venv_site_packages(package_root=package_root, env=env, home=home)
    if not ordered:
        return []
    # Respect explicit MONSTER_PACKAGE_ROOT precedence even if system numpy exists;
    # otherwise only inject if core deps are missing or current interpreter isn't already inside target venv.
    environ = os.environ if env is None else env
    has_explicit_root = bool(str(environ.get("MONSTER_PACKAGE_ROOT") or "").strip())
    if not has_explicit_root:
        try:
            import numpy  # noqa: F401
            import scipy  # noqa: F401
            return []
        except ImportError:
            pass

    to_prepend: list[str] = []
    for sp in ordered:
        sp_str = str(sp)
        if sp_str in sys.path:
            sys.path.remove(sp_str)
        to_prepend.append(sp_str)
    # Insert in reverse so ordered[0] (highest priority) lands at sys.path[0]!
    for sp_str in reversed(to_prepend):
        sys.path.insert(0, sp_str)
    return to_prepend


def resolve_blender_environment(
    *,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Read-only probe for local Blender and optional bpy Python runtime."""
    environ = os.environ if env is None else env
    candidates: list[tuple[str, str]] = []
    for key in ("MONSTER_BLENDER", "BLENDER_BIN"):
        val = str(environ.get(key) or "").strip()
        if val:
            candidates.append((f"env:{key}", str(Path(val).expanduser())))
    which_blender = shutil.which("blender")
    if which_blender:
        candidates.append(("path:blender", which_blender))
    if platform.system() == "Darwin":
        mac_app = "/Applications/Blender.app/Contents/MacOS/Blender"
        candidates.append(("macos_app", mac_app))

    selected_exe: str | None = None
    selected_source: str | None = None
    checked: list[dict[str, Any]] = []
    for src, cand in candidates:
        exists = Path(cand).is_file() or shutil.which(cand) is not None
        if exists and selected_exe is None:
            selected_exe = str(Path(cand)) if Path(cand).is_file() else str(shutil.which(cand))
            selected_source = src
        checked.append({"source": src, "path": cand, "exists": exists, "selected": selected_exe is not None and selected_source == src})

    version_str: str | None = None
    if selected_exe:
        try:
            out = subprocess.check_output([selected_exe, "--version"], text=True, stderr=subprocess.STDOUT, timeout=5)
            version_str = out.splitlines()[0].strip() if out else None
        except Exception as exc:
            version_str = f"version_probe_failed: {type(exc).__name__}"

    bpy_python = str(environ.get("MONSTER_BPY_PYTHON") or "").strip() or None
    bpy_python_ok = bool(bpy_python and Path(bpy_python).expanduser().is_file())
    return {
        "ok": bool(selected_exe or bpy_python_ok),
        "executable": selected_exe,
        "source": selected_source,
        "version": version_str,
        "bpy_python": bpy_python,
        "bpy_python_ok": bpy_python_ok,
        "candidates_checked": checked,
    }


def _probe_python_modules(python_exe: str, modules: list[str]) -> dict[str, Any]:
    probe_code = (
        "import importlib, importlib.metadata, json, platform, sys\n"
        f"mods = {modules!r}\n"
        "out = {'python_version': platform.python_version(), 'executable': sys.executable, 'modules': {}}\n"
        "for m in mods:\n"
        "    try:\n"
        "        mod = importlib.import_module(m)\n"
        "        ver = getattr(mod, '__version__', None)\n"
        "        if not ver:\n"
        "            try:\n"
        "                ver = importlib.metadata.version(m)\n"
        "            except Exception:\n"
        "                ver = 'installed'\n"
        "        out['modules'][m] = {'installed': True, 'version': str(ver)}\n"
        "    except Exception as exc:\n"
        "        out['modules'][m] = {'installed': False, 'error': f'{type(exc).__name__}: {exc}'}\n"
        "print(json.dumps(out))\n"
    )
    try:
        raw = subprocess.check_output([python_exe, "-c", probe_code], text=True, stderr=subprocess.PIPE, timeout=10)
        return json.loads(raw)
    except Exception as exc:
        return {
            "python_version": None,
            "executable": python_exe,
            "probe_error": f"{type(exc).__name__}: {exc}",
            "modules": {m: {"installed": False, "error": "probe_failed"} for m in modules},
        }


def run_doctor(
    *,
    package_root: Path | str | None = None,
    env: Mapping[str, str] | None = None,
    home: Path | str | None = None,
    command: str | None = None,
) -> dict[str, Any]:
    """Strictly read-only machine-readable environment diagnostics (0 venv creations, 0 pip installs)."""
    py_info = resolve_python_environment(package_root=package_root, env=env, home=home)
    blender_info = resolve_blender_environment(env=env)

    all_probe_mods = ["numpy", "scipy", "PIL", "torch", "gradio_client"]
    if py_info["valid"]:
        probe = _probe_python_modules(py_info["executable"], all_probe_mods)
    else:
        probe = {
            "python_version": None,
            "executable": py_info["executable"],
            "probe_error": f"Explicit MONSTER_PYTHON does not exist: {py_info['executable']}",
            "modules": {m: {"installed": False, "error": "explicit_python_missing"} for m in all_probe_mods},
        }

    mods = probe.get("modules") or {}
    cpu_required = ["numpy", "scipy", "PIL"]
    vnext_solver_required = ["torch", "numpy", "scipy"]
    cloud_client_mods = ["gradio_client"]

    cpu_missing = [m for m in cpu_required if not (mods.get(m) or {}).get("installed")]
    solver_missing = [m for m in vnext_solver_required if not (mods.get(m) or {}).get("installed")]
    cloud_missing = [m for m in cloud_client_mods if not (mods.get(m) or {}).get("installed")]
    cpu_installed = {m: (mods.get(m) or {}).get("version") for m in [*cpu_required, "torch"] if (mods.get(m) or {}).get("installed")}

    by_command: dict[str, dict[str, Any]] = {}
    for cmd_name, spec in COMMAND_DEPENDENCY_MATRIX.items():
        req_mods = list(spec["python_modules"])
        miss_mods = [m for m in req_mods if not (mods.get(m) or {}).get("installed")]
        needs_blender = bool(spec["requires_blender"])
        cmd_ok = (
            py_info["valid"]
            and probe.get("probe_error") is None
            and len(miss_mods) == 0
            and (not needs_blender or blender_info["ok"])
        )
        by_command[cmd_name] = {
            "ok": cmd_ok,
            "route": spec["route"],
            "required_modules": req_mods,
            "missing_modules": miss_mods,
            "requires_blender": needs_blender,
            "blender_ok": blender_info["ok"] if needs_blender else None,
        }

    issues: list[dict[str, Any]] = []
    recommended_actions: list[str] = []

    if not py_info["valid"] or probe.get("probe_error"):
        issues.append({
            "scope": "python",
            "severity": "error",
            "message": f"Python 解释器无效或探测失败: {probe.get('probe_error') or py_info['executable']}",
        })
        if py_info["source"] == "explicit_env_invalid":
            recommended_actions.append(
                "修正环境变量 MONSTER_PYTHON 指向真实存在的 Python 可执行文件，或取消设置 MONSTER_PYTHON 以使用当前包/系统环境"
            )
    if cpu_missing:
        issues.append({
            "scope": "cpu_deps",
            "severity": "error",
            "missing": cpu_missing,
            "message": f"缺少本地 Monster 基础 CPU 依赖: {', '.join(cpu_missing)}",
        })
        recommended_actions.append(
            "使用显式 MONSTER_PYTHON 指向已配置环境，或在 packages/monster/.venv 中安装本地依赖"
        )
    if solver_missing:
        issues.append({
            "scope": "vnext_solver_deps",
            "severity": "error",
            "missing": solver_missing,
            "message": f"默认本地 vNext 动作求解 (vnext solve/retarget/video-recon) 缺少必需依赖: {', '.join(solver_missing)}",
        })
        if "torch" in solver_missing:
            recommended_actions.append(
                "如需运行默认 vNext `solve`/`retarget`/`video-recon`，请在所选 Python 环境中安装 PyTorch (torch)"
            )
    if not blender_info["ok"]:
        issues.append({
            "scope": "blender",
            "severity": "warning",
            "message": "未检测到本地 Blender（运行 vNext skin/bake-glb/audit-glb 需要 Blender 或 MONSTER_BLENDER）",
        })
        recommended_actions.append("安装 Blender 并确保在 PATH 中，或设置环境变量 MONSTER_BLENDER=/path/to/blender")
    if cloud_missing:
        issues.append({
            "scope": "cloud_client_deps",
            "severity": "info",
            "missing": cloud_missing,
            "message": f"按需云端 Colab 客户端依赖未安装 ({', '.join(cloud_missing)})；默认本地 vNext 路线不受影响。",
        })
        recommended_actions.append(
            "仅在需要使用传统 Colab 云端客户端时显式执行：node packages/monster/scripts/run-python.mjs --prepare-client-env"
        )

    selected_command_report = by_command.get(command) if command else None
    return {
        "schema": "monster-env-doctor-v1",
        "read_only": True,
        "default_route": "local_vnext",
        "bootstrap_python": sys.executable,
        "package_root": py_info["package_root"],
        "python": {
            **py_info,
            "version": probe.get("python_version"),
            "probe_error": probe.get("probe_error"),
            "ok": bool(py_info["valid"] and probe.get("probe_error") is None),
        },
        "cpu_deps": {
            "ok": len(cpu_missing) == 0 and py_info["valid"] and probe.get("probe_error") is None,
            "required": cpu_required,
            "installed": cpu_installed,
            "missing": cpu_missing,
        },
        "vnext_solver_deps": {
            "ok": len(solver_missing) == 0 and py_info["valid"] and probe.get("probe_error") is None,
            "required_for": ["vnext solve", "vnext retarget", "vnext video-recon"],
            "required": vnext_solver_required,
            "missing": solver_missing,
        },
        "blender": blender_info,
        "cloud_client_deps": {
            "ok": len(cloud_missing) == 0 and py_info["valid"] and probe.get("probe_error") is None,
            "required_for": "legacy_colab_client",
            "missing": cloud_missing,
            "installed": {m: (mods.get(m) or {}).get("version") for m in cloud_client_mods if (mods.get(m) or {}).get("installed")},
            "prepare_command": "node packages/monster/scripts/run-python.mjs --prepare-client-env",
        },
        "commands": by_command,
        "selected_command": command,
        "selected_command_report": selected_command_report,
        "issues": issues,
        "recommended_actions": recommended_actions,
        "side_effects": {
            "venv_created": False,
            "pip_installed": False,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Monster unified environment resolver & read-only doctor (D1)")
    parser.add_argument("--json", action="store_true", default=True, help="Output machine-readable JSON (default)")
    parser.add_argument("--package-root", default=None, help="Optional package root override")
    parser.add_argument("--command", default=None, choices=sorted(COMMAND_DEPENDENCY_MATRIX.keys()), help="Optional subcommand dependency filter")
    args = parser.parse_args(argv)
    report = run_doctor(package_root=args.package_root, command=args.command)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["python"]["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
