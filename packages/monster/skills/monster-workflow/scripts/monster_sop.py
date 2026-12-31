#!/usr/bin/env python3
"""monster_sop.py — Unified Executable SOP Entry Point for the Monster Workflow Skill.

Provides a single deterministic CLI covering all 10 MonsterStudio SOP modules so the Agent never
needs to write ad-hoc Python/Blender/FFmpeg/JSON glue code:

  1. `gate`         -> `sop_gate.py`         (Audit ledger, SHA-256 fingerprints, graded invalidation, hard gates)
  2. `preflight`    -> `sop_preflight.py`    (Stage 1 workspace redline guard, model preflight, bone naming gate, U1 sync)
  3. `g1-pack`      -> `sop_g1_pack.py`      (Stage 2 4-candidate decoration restore, canonical naming, 16 views, 4-archetype videos, G1 HTML)
  4. `joint-limits` -> `sop_joint_limits.py` (Post-G1 geometric & LBS axis probe, Agent-authored `joint_limits.json` customizer)
  5. `g2-pack`      -> `sop_g2_pack.py`      (Stage 3 50 boundary-exploration random poses, 2D overlays, 50-thumb grid, redraw log, G2 HTML)
  6. `g3-exam`      -> `sop_g3_exam.py`      (Stage 4 U2 incremental sync, existing-video exam, 3-boundary report, GLB comparison, G3 HTML)
  7. `deliver`      -> `sop_delivery.py`     (Stage 5 sync hard-stop check, current-batch manifest, local GLB + loop seam check, delivery HTML)
  8. `colab-guard`  -> `sop_colab_guard.py`  (Stage 6 cross-session lease registry & stage-gated safe GPU shutdown)
  9. `formal-gate`  -> `sop_formal_gate.py`  (Formal verification hard gate: P1 SO(3)/limit/FK soundness, P2 Oracle completeness, P3 collapse invariance, P4 surface contact)
"""

from __future__ import annotations

import importlib
import os
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
MONSTER_SCRIPTS_DIR = SCRIPT_DIR.parents[2] / "scripts"
for _p in (str(SCRIPT_DIR), str(MONSTER_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _ensure_venv_site_packages() -> None:
    """Uses shared D1 resolver to attach verified package/registered venv site-packages (no cross-checkout fallback)."""
    from monster_env import ensure_resolved_site_packages

    ensure_resolved_site_packages(package_root=SCRIPT_DIR.parents[2])


_ensure_venv_site_packages()

DISPATCH_MODULES = {
    "doctor": "monster_env",
    "gate": "sop_gate",
    "preflight": "sop_preflight",
    "g1-pack": "sop_g1_pack",
    "joint-limits": "sop_joint_limits",
    "g2-pack": "sop_g2_pack",
    "g3-exam": "sop_g3_exam",
    "deliver": "sop_delivery",
    "colab-guard": "sop_colab_guard",
    "formal-gate": "sop_formal_gate",
    "vnext": "sop_vnext",
}


def print_usage() -> None:
    print(
        "Usage: monster_sop.py <command> [args...]\n\n"
        "Available SOP commands:\n"
        "  doctor        Read-only machine-readable environment diagnostics (Python / CPU deps / Blender / optional cloud client)\n"
        "  gate          Audit ledger, version fingerprints, graded invalidation & G1/G2/G3 hard gates\n"
        "  preflight     Stage 1 workspace redline guard, model/bone preflight & U1 Drive sync\n"
        "  g1-pack       Stage 2 4-candidate decoration restore, canonical bone naming, 16 views, motion videos & G1 HTML\n"
        "  joint-limits  Post-G1 geometric & LBS axis probe and Agent-authored joint_limits.json customizer\n"
        "  g2-pack       Stage 3 50 boundary-exploration random poses, 2D overlays, 50-thumb overview, redraw log & G2 HTML\n"
        "  g3-exam       Stage 4 U2 incremental sync, existing-video exam, 3-boundary report, GLB re-render & G3 HTML\n"
        "  deliver       Stage 5 current-batch verification, local GLB round-trip & loop-seam check\n"
        "  colab-guard   Stage 6 cross-session lease registry & stage-gated safe Colab shutdown\n"
        "  formal-gate   Formal verification hard gate (P1 SO(3)/limit/FK, P2 Oracle completeness, P3 collapse invariance, P4 surface contact)\n"
        "  vnext         Monster vNext local production pipeline (skin / solve / retarget / video-recon / bake-glb / audit-glb)\n"
    )


def _enforce_shared_python_selection(args: list[str]) -> int | None:
    """Enforces the exact same MONSTER_PYTHON resolution rules as run-python.mjs for direct SOP execution (D1 P1 #4)."""
    from monster_env import resolve_python_environment

    sel = resolve_python_environment(package_root=SCRIPT_DIR.parents[2])
    if not sel.get("valid"):
        print(
            f"[Monster] 显式配置的 MONSTER_PYTHON={sel.get('requested')}（展开路径 {sel.get('executable')}）不存在或不可执行。\n"
            "请修正或取消设置 MONSTER_PYTHON，或运行只读诊断：monster_sop.py doctor",
            file=sys.stderr,
        )
        return 1

    # If user explicitly configured a valid MONSTER_PYTHON that differs from current interpreter, re-exec under it.
    if sel.get("source") == "explicit_env" and not os.environ.get("MONSTER_SOP_REEXEC"):
        target_exe = os.path.abspath(str(sel["executable"]))
        current_exe = os.path.abspath(sys.executable)
        if target_exe != current_exe:
            reexec_env = os.environ.copy()
            reexec_env["MONSTER_SOP_REEXEC"] = "1"
            res = subprocess.run([target_exe, str(Path(__file__).resolve()), *args], env=reexec_env)
            return int(res.returncode)
    return None


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help"):
        print_usage()
        return 0
    cmd = args[0]
    rest = args[1:]
    if cmd not in DISPATCH_MODULES:
        print(f"Unknown SOP command: {cmd!r}\n", file=sys.stderr)
        print_usage()
        return 1
    if cmd != "doctor":
        enforced_rc = _enforce_shared_python_selection(args)
        if enforced_rc is not None:
            return enforced_rc
    mod = importlib.import_module(DISPATCH_MODULES[cmd])
    return int(mod.main(rest))


if __name__ == "__main__":
    raise SystemExit(main())
