#!/usr/bin/env python3
"""Unified Monster environment resolver and read-only machine-readable doctor (D1).

Resolution order (shared across `run-python.mjs` and `monster_sop.py`):
  1. Explicit config (`MONSTER_PYTHON` / `MONSTER_PACKAGE_ROOT`)
  2. Current package environment (`<package_root>/.venv`)
  3. Verified registered runtime environment (`MONSTER_REGISTERED_RUNTIME_ROOT` or
     `~/.local/share/codex-integrations/game-studio-local/runtime/packages/monster`,
     verified via `package.json` name `@open-game-studio/monster` + existing `.venv`)
  4. System Python (`python3` / `sys.executable`)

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


def _venv_python_rel() -> str:
    return ".venv/Scripts/python.exe" if os.name == "nt" else ".venv/bin/python"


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
    """Deterministically resolves the Monster Python interpreter without any side effects."""
    environ = os.environ if env is None else env
    pkg_root = Path(package_root).resolve() if package_root is not None else DEFAULT_PACKAGE_ROOT
    rel_py = _venv_python_rel()
    candidates_checked: list[dict[str, Any]] = []
    warnings: list[str] = []

    # 1. Explicit MONSTER_PYTHON
    explicit_py = str(environ.get("MONSTER_PYTHON") or "").strip()
    if explicit_py:
        exp_path = Path(explicit_py).expanduser()
        exists = exp_path.is_file() or shutil.which(explicit_py) is not None
        candidates_checked.append({
            "source": "explicit_env",
            "path": explicit_py,
            "exists": exists,
            "selected": exists,
        })
        if exists:
            return {
                "executable": str(exp_path) if exp_path.is_file() else str(shutil.which(explicit_py) or explicit_py),
                "source": "explicit_env",
                "package_root": str(pkg_root),
                "venv_root": None,
                "candidates_checked": candidates_checked,
                "warnings": warnings,
            }
        warnings.append(f"显式配置的 MONSTER_PYTHON={explicit_py!r} 不存在或不可执行，继续按顺序回退检查。")

    # 1b. Explicit MONSTER_PACKAGE_ROOT/.venv
    explicit_pkg_root = str(environ.get("MONSTER_PACKAGE_ROOT") or "").strip()
    if explicit_pkg_root:
        ep_root = Path(explicit_pkg_root).expanduser().resolve()
        ep_py = ep_root / rel_py
        verified = _is_verified_monster_package(ep_root) and ep_py.is_file()
        candidates_checked.append({
            "source": "explicit_package_venv",
            "path": str(ep_py),
            "package_verified": _is_verified_monster_package(ep_root),
            "exists": ep_py.is_file(),
            "selected": verified,
        })
        if verified:
            return {
                "executable": str(ep_py),
                "source": "explicit_package_venv",
                "package_root": str(ep_root),
                "venv_root": str(ep_root / ".venv"),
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
            "executable": str(pkg_venv_py),
            "source": "package_venv",
            "package_root": str(pkg_root),
            "venv_root": str(pkg_root / ".venv"),
            "candidates_checked": candidates_checked,
            "warnings": warnings,
        }

    # 3. Verified registered runtime environment (NO silent cross-checkout search!)
    reg_override = str(environ.get("MONSTER_REGISTERED_RUNTIME_ROOT") or "").strip()
    reg_root = (
        Path(reg_override).expanduser().resolve()
        if reg_override
        else _default_registered_runtime_root(Path(home) if home is not None else None)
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
            "executable": str(reg_py),
            "source": "registered_runtime_venv",
            "package_root": str(pkg_root),
            "venv_root": str(reg_root / ".venv"),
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
        "source": "system_python",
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
    """Returns ordered verified site-packages directories matching the current Python version."""
    environ = os.environ if env is None else env
    pkg_root = Path(package_root).resolve() if package_root is not None else DEFAULT_PACKAGE_ROOT
    py_ver = f"python{sys.version_info.major}.{sys.version_info.minor}"

    candidate_roots: list[Path] = []
    env_monster_root = str(environ.get("MONSTER_PACKAGE_ROOT") or "").strip()
    if env_monster_root:
        candidate_roots.append(Path(env_monster_root).expanduser().resolve())
    candidate_roots.append(pkg_root)

    reg_override = str(environ.get("MONSTER_REGISTERED_RUNTIME_ROOT") or "").strip()
    reg_root = (
        Path(reg_override).expanduser().resolve()
        if reg_override
        else _default_registered_runtime_root(Path(home) if home is not None else None)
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
    """Adds verified package/registered venv site-packages to `sys.path` if core CPU deps are missing."""
    try:
        import numpy  # noqa: F401
        return []
    except ImportError:
        pass
    added: list[str] = []
    for sp in resolve_venv_site_packages(package_root=package_root, env=env, home=home):
        sp_str = str(sp)
        if sp_str not in sys.path:
            sys.path.insert(0, sp_str)
            added.append(sp_str)
    return added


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
            candidates.append((f"env:{key}", val))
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
    bpy_python_ok = bool(bpy_python and Path(bpy_python).is_file())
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
) -> dict[str, Any]:
    """Strictly read-only machine-readable environment diagnostics (0 venv creations, 0 pip installs)."""
    py_info = resolve_python_environment(package_root=package_root, env=env, home=home)
    blender_info = resolve_blender_environment(env=env)

    cpu_required = ["numpy", "scipy", "PIL"]
    cpu_optional = ["torch"]
    cloud_client_mods = ["gradio_client"]
    probe = _probe_python_modules(py_info["executable"], [*cpu_required, *cpu_optional, *cloud_client_mods])
    mods = probe.get("modules") or {}

    cpu_missing = [m for m in cpu_required if not (mods.get(m) or {}).get("installed")]
    cpu_installed = {m: (mods.get(m) or {}).get("version") for m in [*cpu_required, *cpu_optional] if (mods.get(m) or {}).get("installed")}
    cloud_missing = [m for m in cloud_client_mods if not (mods.get(m) or {}).get("installed")]

    issues: list[dict[str, Any]] = []
    recommended_actions: list[str] = []

    if probe.get("probe_error"):
        issues.append({"scope": "python", "severity": "error", "message": f"Python 探测失败: {probe['probe_error']}"})
    if cpu_missing:
        issues.append({
            "scope": "cpu_deps",
            "severity": "error",
            "missing": cpu_missing,
            "message": f"缺少本地 Monster CPU 依赖: {', '.join(cpu_missing)}",
        })
        recommended_actions.append(
            "使用显式 MONSTER_PYTHON 指向已配置环境，或在 packages/monster/.venv 中安装本地 CPU 依赖"
        )
    if not blender_info["ok"]:
        issues.append({
            "scope": "blender",
            "severity": "warning",
            "message": "未检测到本地 Blender（如需运行 vNext 蒙皮/烘焙/回读审计，请安装 Blender 或设置 MONSTER_BLENDER）",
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

    return {
        "schema": "monster-env-doctor-v1",
        "read_only": True,
        "default_route": "local_vnext",
        "package_root": py_info["package_root"],
        "python": {
            **py_info,
            "version": probe.get("python_version"),
            "probe_error": probe.get("probe_error"),
            "ok": probe.get("probe_error") is None,
        },
        "cpu_deps": {
            "ok": len(cpu_missing) == 0 and probe.get("probe_error") is None,
            "required": cpu_required,
            "installed": cpu_installed,
            "missing": cpu_missing,
            "optional_missing": [m for m in cpu_optional if not (mods.get(m) or {}).get("installed")],
        },
        "blender": blender_info,
        "cloud_client_deps": {
            "ok": len(cloud_missing) == 0,
            "required_for": "legacy_colab_client",
            "missing": cloud_missing,
            "installed": {m: (mods.get(m) or {}).get("version") for m in cloud_client_mods if (mods.get(m) or {}).get("installed")},
            "prepare_command": "node packages/monster/scripts/run-python.mjs --prepare-client-env",
        },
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
    args = parser.parse_args(argv)
    report = run_doctor(package_root=args.package_root)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["python"]["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
