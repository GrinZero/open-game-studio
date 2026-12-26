"""vnext_gates.py — Monster vNext 10-Gate Production Acceptance Evaluator for `packages/monster/evals`."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

MONSTER_ROOT = Path(__file__).resolve().parents[1]
WORKER_DIR = MONSTER_ROOT / "worker"
if str(WORKER_DIR) not in sys.path:
    sys.path.insert(0, str(WORKER_DIR))

from vnext_glb_delivery import (  # noqa: E402
    AUDIT_SCHEMA_VERSION,
    evaluate_10_production_gates,
    inspect_glb_binary_channels,
)


def audit_glb_binary_hygiene(glb_path: Path | str) -> dict[str, Any]:
    """Zero-Blender fast production hygiene audit directly on a glTF 2.0 GLB binary."""
    info = inspect_glb_binary_channels(glb_path)
    gates = {
        "G1_has_animation_track": info["animations_count"] >= 1,
        "G2_zero_non_root_child_translation": info["non_root_translation_channels"] == 0,
        "G3_zero_scale_channels": info["scale_channels"] == 0,
        "G4_has_rotation_channels": info["rotation_channels"] > 0,
    }
    return {
        "schema": "monster-vnext-glb-hygiene-v1",
        "glb_path": str(Path(glb_path).resolve()),
        "passed": all(gates.values()),
        "passed_count": sum(1 for v in gates.values() if v),
        "total_gates": len(gates),
        "gates": gates,
        "binary_channels": info,
    }


def evaluate_vnext_delivery_report(
    roundtrip_report: dict[str, Any],
    *,
    solver_metrics: dict[str, Any] | None = None,
    is_loop: bool = True,
    root_motion_mode: str = "root_motion",
    archetype: str | None = None,
) -> dict[str, Any]:
    """Run the full 10-gate Monster vNext acceptance checklist on a roundtrip or full audit payload."""
    if isinstance(roundtrip_report.get("roundtrip"), dict):
        rt = dict(roundtrip_report["roundtrip"])
        if "binary_channels" not in rt and isinstance(roundtrip_report.get("binary_channels"), dict):
            rt["binary_channels"] = roundtrip_report["binary_channels"]
        if solver_metrics is None and isinstance(roundtrip_report.get("solver_metrics"), dict):
            solver_metrics = roundtrip_report["solver_metrics"]
    else:
        rt = dict(roundtrip_report)

    res = evaluate_10_production_gates(
        rt,
        solver_rec=solver_metrics,
        is_loop=is_loop,
        root_motion_mode=root_motion_mode,
        archetype=archetype,
    )
    return {
        "schema": AUDIT_SCHEMA_VERSION,
        "binary_channels": rt.get("binary_channels"),
        **res,
    }


def load_and_evaluate_report_json(
    roundtrip_json: Path | str,
    *,
    solver_metrics_json: Path | str | None = None,
    is_loop: bool = True,
    root_motion_mode: str = "root_motion",
    archetype: str | None = None,
) -> dict[str, Any]:
    rt = json.loads(Path(roundtrip_json).read_text(encoding="utf-8"))
    sm = json.loads(Path(solver_metrics_json).read_text(encoding="utf-8")) if solver_metrics_json else None
    return evaluate_vnext_delivery_report(
        rt,
        solver_metrics=sm,
        is_loop=is_loop,
        root_motion_mode=root_motion_mode,
        archetype=archetype,
    )
