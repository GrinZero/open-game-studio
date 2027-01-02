#!/usr/bin/env python3
"""pipeline_runner.py — Production Colab G4 Orchestrator for the 3D Monster Animation Pipeline.

Unifies the three runtime environments on a single Google Colab G4 (96GB VRAM) instance:
  - Runtime 1 (`/content/skintokens-service/venv/bin/python`): VAST-AI SkinTokens (`demo.run_rig` +
    `demo.start_bpy_server()`, internal bpy 4.5.15 / Python 3.11)
  - Renderer (`/content/monster-bpy/venv/bin/python`): Blender 5.2.3 / Python 3.13
  - Runtime 2 (Colab system Python / PyTorch): Partially fine-tuned Meta DINOv2 Probe Trainer & 3D Triangulator
  - Runtime 3 (`/content/h3-lab/ComfyUI` @ `http://127.0.0.1:8193`): MiniMax H3 FL2VA 8-Step Turbo
    15-Node ComfyUI Workflow Engine (`MiniMaxH3ImageToVideo` + `VHS_VideoCombine`)

Key v2.1 Rigging Fixes (from `thorn_hunter_proxy_v5` diagnostic):
  1. Pre-SkinTokens Mesh Sanitization (`--mode sanitize_input`): applies all transforms, centers XY,
     places Z_min at 0, removes loose vertices, and recalculates consistent outward normals.
  2. Beam-Stabilized Stochastic Sampling (`num_beams=10`, `temperatures=[0.75, 0.85, 0.95, 1.05]`,
     `use_postprocess=True` for 196^3 voxel skinning refinement) to prevent Qwen3-0.6B autoregressive
     skeleton tree collapse or mid-air joint hallucination.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import time
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Callable

from blender_runtime import resolve_bpy_python
from pose_features import (
    features_enabled,
    idle_split_filename,
    resolution_2k_enabled,
    studio_resolution,
    studio_view_order,
    three_view_enabled,
)
from surface_contact import assert_surface_contact_quality

DRIVE_ROOT = Path(os.environ.get("MONSTER_DRIVE_ROOT", "/content/drive/MyDrive/MonsterStudio"))
WORK_ROOT = Path(os.environ.get("MONSTER_WORK_ROOT", "/content/monster-studio"))
SKINTOKENS_ROOT = Path(os.environ.get("SKINTOKENS_ROOT", "/content/skintokens-service"))
SKINTOKENS_PY = SKINTOKENS_ROOT / "venv" / "bin" / "python"

H3_BASE = Path(os.environ.get("H3_LAB_DIR", "/content/h3-lab"))
COMFY_DIR = H3_BASE / "ComfyUI"
COMFY_PORT = int(os.environ.get("H3_COMFY_PORT", "8193"))
COMFY_URL = os.environ.get("H3_COMFY_URL", f"http://127.0.0.1:{COMFY_PORT}")

H3_PROFILES: dict[str, dict[str, str]] = {
    "int8": {
        "model": "minimax_h3_fl2va_pruned_int8_convrot.safetensors",
        "text": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
        "video": "minimax_h3_video_vae_int8_convrot.safetensors",
        "audio": "minimax_h3_audio_vae_fp32.safetensors",
        "lora": "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors",
    },
    "full": {
        "model": "minimax_h3_fl2va_pruned_bf16.safetensors",
        "text": "qwen3vl_32b_minimax_h3_bf16.safetensors",
        "video": "minimax_h3_video_vae_fp16.safetensors",
        "audio": "minimax_h3_audio_vae_fp32.safetensors",
        "lora": "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors",
    },
}


def run_cmd(cmd: list[str], env: dict[str, str] | None = None, cwd: Path | None = None) -> None:
    """Executes a subprocess with live logging and raises on non-zero exit."""
    print(f"\n[EXEC] {' '.join(str(c) for c in cmd)}", flush=True)
    merged_env = {**os.environ, **(env or {})}
    subprocess.run([str(c) for c in cmd], env=merged_env, cwd=str(cwd) if cwd else None, check=True)


def validate_rigged_glb_binary(path: Path) -> dict[str, Any]:
    """Verifies that a SkinTokens output `.glb` has valid glTF 2.0 binary headers, non-empty `skins`,
    and `JOINTS_0` + `WEIGHTS_0` attributes on every mesh primitive (ported from `SkinTokens-G4.ipynb`).
    """
    with open(path, "rb") as f:
        magic, version, size = struct.unpack("<4sII", f.read(12))
        if magic != b"glTF" or version != 2 or size != path.stat().st_size:
            raise ValueError(f"Output {path} is not a complete glTF 2.0 binary (.glb)")
        length, kind = struct.unpack("<II", f.read(8))
        if kind != 0x4E4F534A:
            raise ValueError(f"GLB JSON chunk missing in {path}")
        gltf = json.loads(f.read(length))
    skins = gltf.get("skins", [])
    primitives = [p for m in gltf.get("meshes", []) for p in m.get("primitives", [])]
    if not skins or not all(
        "JOINTS_0" in p.get("attributes", {}) and "WEIGHTS_0" in p.get("attributes", {}) for p in primitives
    ):
        raise ValueError(f"Output {path} is missing skeleton skins or JOINTS_0/WEIGHTS_0 attributes")
    return {
        "file": path.name,
        "bytes": size,
        "skins": len(skins),
        "joints": sum(len(s.get("joints", [])) for s in skins),
        "primitives": len(primitives),
    }


def free_comfyui_vram() -> None:
    """Asks the local ComfyUI MiniMax H3 server to unload models from VRAM when switching stages."""
    try:
        req = urllib.request.Request(
            f"{COMFY_URL}/free",
            data=json.dumps({"unload_models": True, "free_memory": True}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        urllib.request.urlopen(req, timeout=5)
        print("[VRAM Guard] Released ComfyUI MiniMax H3 VRAM cache.")
    except Exception:
        pass


# ==============================================================================
# Phase A: One-Time Monster Registration (Stages 1 -> 2 -> 3 -> 4)
# ==============================================================================

SKINTOKENS_BATCH_RUNNER_CODE = r"""
import json, os, shutil, sys, time
from pathlib import Path
import torch

repo_dir = Path(sys.argv[1]).resolve()
input_glb = Path(sys.argv[2]).resolve()
cand_dir = Path(sys.argv[3]).resolve()
num_candidates = int(sys.argv[4])

os.chdir(repo_dir)
sys.path.insert(0, str(repo_dir))
import demo

_orig_get_model = demo.get_model
def _eval_get_model(*args, **kwargs):
    m = _orig_get_model(*args, **kwargs)
    m.eval()
    return m
demo.get_model = _eval_get_model

demo.start_bpy_server()
demo.wait_for_bpy_server(timeout=120)
demo.load_model(demo.MODEL_CKPTS[0], None)
demo.model.eval()

# Safe stochastic beam-search schedule:
# Keep num_beams=10 (official TokenRig default) so Qwen3-0.6B never collapses mid-sequence,
# while varying seed + gentle temperature (0.75..1.05) + voxel postprocessing!
TEMPS = [0.75, 0.85, 0.95, 1.05]
BEAMS = [10, 10, 8, 12]

cand_dir.mkdir(parents=True, exist_ok=True)
with torch.inference_mode():
    for i in range(num_candidates):
        out_glb = cand_dir / f"candidate_{i}.glb"
        if out_glb.exists() and out_glb.stat().st_size > 1024:
            continue
        temp = TEMPS[i % len(TEMPS)]
        beams = BEAMS[i % len(BEAMS)]
        src_copy = cand_dir / f"_input_seed_{i}{input_glb.suffix.lower()}"
        shutil.copy2(input_glb, src_copy)
        torch.manual_seed(100 + i * 37)
        demo.run_rig(
            [src_copy],
            5,           # top_k (official default: 5)
            0.95,        # top_p (official default: 0.95)
            float(temp), # temperature (gentle range around 0.85-1.0)
            2.0,         # repetition_penalty (official default: 2.0)
            int(beams),  # num_beams=10 (CRITICAL: prevents autoregressive tree collapse!)
            False,       # use_skeleton
            True,        # use_transfer (preserve original UVs, textures, and scale)
            True,        # use_postprocess (196^3 voxel_skin refinement to prevent weight bleeding)
            [out_glb],
            demo.MODEL_CKPTS[0],
            None,
        )
        src_copy.unlink(missing_ok=True)
        torch.cuda.synchronize()
print("[SkinTokens Batch Runner] Completed all candidates with Beam Search + Voxel Postprocess.")
"""


def run_stage1_skintokens_candidates(
    input_glb: Path,
    cand_dir: Path,
    num_candidates: int = 4,
    *,
    run_cmd_fn: Callable[..., Any] | None = None,
) -> list[Path]:
    """Prepares sanitized proxy mesh and runs VAST-AI SkinTokens across 4 stochastic seeds.

    Accepts optional `run_cmd_fn` so Worker can route both sanitization and SkinTokens through
    `_run_managed_subprocess` with cooperative cancellation (Q4 / P0 #7).
    """
    exec_cmd = run_cmd_fn or run_cmd
    cand_dir.mkdir(parents=True, exist_ok=True)
    bpy_worker = Path(__file__).resolve().parent / "studio_bpy_worker.py"
    py_bpy = resolve_bpy_python()

    sanitized_glb = cand_dir / "sanitized_input.glb"
    if not sanitized_glb.is_file():
        if not bpy_worker.is_file():
            raise FileNotFoundError("Blender worker is missing")
        exec_cmd(
            [
                py_bpy,
                str(bpy_worker),
                "--mode",
                "sanitize_input",
                "--input_glb",
                str(input_glb.resolve()),
                "--out_glb",
                str(sanitized_glb.resolve()),
            ]
        )

    candidates = [cand_dir / f"candidate_{i}.glb" for i in range(num_candidates)]
    repo_dir = SKINTOKENS_ROOT / "upstream"

    if not all(c.exists() and c.stat().st_size > 1024 for c in candidates):
        if repo_dir.exists() and SKINTOKENS_PY.exists():
            exec_cmd(
                [
                    str(SKINTOKENS_PY),
                    "-c",
                    SKINTOKENS_BATCH_RUNNER_CODE,
                    str(repo_dir),
                    str(sanitized_glb.resolve()),
                    str(cand_dir.resolve()),
                    str(num_candidates),
                ],
                cwd=repo_dir,
            )
        else:
            raise RuntimeError(
                f"SkinTokens environment not found at {SKINTOKENS_ROOT}. "
                "Run Cell 2 of MonsterStudio_Colab_G4.ipynb to bootstrap SkinTokens and the dedicated Blender renderer."
            )

    for c in candidates:
        summary = validate_rigged_glb_binary(c)
        print(f"[Stage 1 GLB Verified] {summary}")

    return candidates


def register_new_monster(
    monster_id: str,
    input_glb: Path,
    num_synth: int = 5000,
    epochs: int = 15,
    skinning_mode: str | None = None,
) -> None:
    """Executes Phase A (Stages 1-4) for a new 3D monster asset and archives outputs to Google Drive."""
    free_comfyui_vram()

    monster_drive = DRIVE_ROOT / "monsters" / monster_id
    monster_drive.mkdir(parents=True, exist_ok=True)
    monster_work = WORK_ROOT / "work" / monster_id
    monster_work.mkdir(parents=True, exist_ok=True)

    archived_input = monster_drive / "input_mesh.glb"
    if input_glb.resolve() != archived_input.resolve():
        shutil.copy2(input_glb, archived_input)

    blend_path = monster_drive / "rigged_pruned.blend"
    meta_path = monster_drive / "studio_rig_meta.json"
    limits_path = monster_drive / "joint_limits.json"
    ckpt_path = monster_drive / "dinov2_head.pt"
    exam_report_path = monster_drive / "exam_report.json"

    bpy_worker = Path(__file__).resolve().parent / "studio_bpy_worker.py"
    dino_worker = Path(__file__).resolve().parent / "dinov2_pose_trainer.py"
    py_bpy = resolve_bpy_python()

    # Stage 1: Sanitize mesh + Generate 4 SkinTokens candidates + Geometric Audit + Chord/Finger Pruning
    cands = run_stage1_skintokens_candidates(archived_input, monster_work / "candidates", num_candidates=4)
    audit_cmd = [
        py_bpy,
        str(bpy_worker),
        "--mode",
        "audit",
        "--candidates",
        *[str(c) for c in cands],
        "--blend_path",
        str(blend_path),
        "--meta_path",
        str(meta_path),
    ]
    resolved_skinning_mode = skinning_mode or os.environ.get("MONSTER_SKINNING_MODE")
    if resolved_skinning_mode:
        audit_cmd.extend(["--skinning_mode", resolved_skinning_mode])
    run_cmd(audit_cmd)
    if not limits_path.exists():
        run_cmd(
            [
                py_bpy,
                str(bpy_worker),
                "--mode",
                "probe_joint_limits",
                "--blend_path",
                str(blend_path),
                "--meta_path",
                str(meta_path),
                "--limits_path",
                str(limits_path),
                "--monster_id",
                str(monster_id),
            ]
        )

    # Stage 2: Render 3,000 Constrained Poses (50% with inter-frame shutter motion blur)
    synth_dir = monster_work / "synth_3000"
    run_cmd(
        [
            py_bpy,
            str(bpy_worker),
            "--mode",
            "render_3000",
            "--blend_path",
            str(blend_path),
            "--meta_path",
            str(meta_path),
            "--limits_path",
            str(limits_path),
            "--out_dir",
            str(synth_dir),
            "--num_samples",
            str(num_synth),
        ]
    )
    idle_name = idle_split_filename()
    shutil.copy2(synth_dir / idle_name, monster_drive / idle_name)

    # Stage 3: Train DINOv2 + Deconv Heatmap Probe using MONSTER_TRAIN_* settings
    run_cmd(
        [
            sys.executable,
            str(dino_worker),
            "--mode",
            "train",
            "--synth_dir",
            str(synth_dir),
            "--meta_path",
            str(meta_path),
            "--ckpt_path",
            str(ckpt_path),
            "--epochs",
            str(epochs),
            "--progress_file",
            str(monster_work / "training_progress.json"),
        ]
    )

    # Stage 4: Synthesize 96-Frame Continuous Random Motion & Run Bone-by-Bone Studio Exam
    exam_dir = monster_work / "studio_exam"
    run_cmd(
        [
            py_bpy,
            str(bpy_worker),
            "--mode",
            "render_exam",
            "--blend_path",
            str(blend_path),
            "--meta_path",
            str(meta_path),
            "--limits_path",
            str(limits_path),
            "--out_dir",
            str(exam_dir),
            "--exam_frames",
            "96",
        ]
    )
    run_cmd(
        [
            sys.executable,
            str(dino_worker),
            "--mode",
            "exam",
            "--ckpt_path",
            str(ckpt_path),
            "--exam_dir",
            str(exam_dir),
            "--out_json",
            str(exam_report_path),
        ]
    )

    shutil.rmtree(synth_dir, ignore_errors=True)
    print(f"\n[PHASE A COMPLETE] Monster '{monster_id}' registered and certified in {monster_drive}")


def _file_sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _snapshot_file_state(path: Path) -> tuple[int, int, int, str | None] | None:
    if not path.is_file():
        return None
    st = path.stat()
    return (st.st_mtime_ns, st.st_ino, st.st_size, _file_sha256(path))


def _resolve_step_artifact(
    attempt_path: Path,
    legacy_path: Path,
    before_legacy_state: tuple[int, int, int, str | None] | None,
    *,
    promote_to_legacy: bool = False,
) -> tuple[bool, Path | None, str | None, str]:
    """Verifies that an artifact was freshly produced by THIS attempt (never accepting stale leftovers).

    By default (`promote_to_legacy=False`, P1 #5), outputs remain isolated inside `attempt_dir`
    until the full re-exam attempt passes verification, preventing partial/failed attempts from
    overwriting fixed Drive entry points with mixed artifacts.
    """
    if attempt_path.is_file() and attempt_path.stat().st_size > 0:
        sha = _file_sha256(attempt_path)
        if promote_to_legacy and attempt_path.resolve() != legacy_path.resolve():
            legacy_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(attempt_path, legacy_path)
        return True, attempt_path, sha, "attempt_dir"

    if legacy_path.is_file() and legacy_path.stat().st_size > 0:
        after_state = _snapshot_file_state(legacy_path)
        if before_legacy_state is None or after_state != before_legacy_state:
            attempt_path.parent.mkdir(parents=True, exist_ok=True)
            if attempt_path.resolve() != legacy_path.resolve():
                shutil.copy2(legacy_path, attempt_path)
            return True, attempt_path, after_state[3] if after_state else None, "legacy_updated_this_attempt"
        return False, None, None, "stale_unmodified_leftover"

    return False, None, None, "missing"


def _atomic_copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp")
    try:
        shutil.copy2(src, tmp)
        with open(tmp, "rb") as fh:
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        tmp.replace(dst)
    except BaseException:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass
        raise


def _atomic_write_json_file(dst: Path, data: dict[str, Any]) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp")
    try:
        payload = json.dumps(data, indent=2, ensure_ascii=False)
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(payload)
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        tmp.replace(dst)
    except BaseException:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass
        raise


def _resolve_exam_frame_relpath(raw_val: str) -> str | None:
    """Normalizes an exam_gt frame image reference to production `exam_frames/<image>` relative path (New P0)."""
    cleaned = raw_val.strip().replace("\\", "/")
    if not cleaned:
        return None
    p = Path(cleaned)
    if p.is_absolute() or ".." in p.parts:
        return None
    if cleaned.startswith("exam_frames/"):
        norm = cleaned
    else:
        norm = f"exam_frames/{cleaned.lstrip('./')}"
    if ".." in Path(norm).parts:
        return None
    return norm


def _collect_exam_frame_hashes(frames_root: Path, exam_gt_path: Path) -> tuple[bool, dict[str, str], list[str]]:
    """Validates exam_gt.json and computes SHA-256 hashes for ALL production `exam_frames/<image>` files (New P0 / P1 #5)."""
    issues: list[str] = []
    if not exam_gt_path.is_file() or exam_gt_path.stat().st_size <= 0:
        return False, {}, ["exam_gt_missing"]
    try:
        gt_obj = json.loads(exam_gt_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, {}, [f"exam_gt_corrupt:{type(exc).__name__}"]
    if not isinstance(gt_obj, dict):
        return False, {}, ["exam_gt_not_object"]

    frames_list = gt_obj.get("frames")
    if not isinstance(frames_list, list) or len(frames_list) == 0:
        return False, {}, ["exam_gt_frames_missing_or_empty"]

    referenced_rels: list[str] = []
    for idx, entry in enumerate(frames_list):
        if not isinstance(entry, dict):
            issues.append(f"invalid_frame_entry:{idx}")
            continue
        raw_img = None
        for key in ("image", "image_path", "frame_image", "filename", "file"):
            val = entry.get(key)
            if isinstance(val, str) and val.strip():
                raw_img = val.strip()
                break
        if not raw_img:
            issues.append(f"missing_frame_image_field:{idx}")
            continue
        rel = _resolve_exam_frame_relpath(raw_img)
        if not rel:
            issues.append(f"invalid_frame_image_path:{raw_img}")
            continue
        referenced_rels.append(rel)

    if not referenced_rels:
        return False, {}, issues or ["exam_gt_no_frame_images"]

    hashes: dict[str, str] = {}
    root_resolved = frames_root.resolve()
    for rel in sorted(set(referenced_rels)):
        fp = (frames_root / rel).resolve()
        try:
            fp.relative_to(root_resolved)
        except ValueError:
            issues.append(f"frame_path_escape:{rel}")
            continue
        if not fp.is_file() or fp.stat().st_size <= 0:
            issues.append(f"missing_exam_frame:{rel}")
            continue
        sha = _file_sha256(fp)
        if not sha:
            issues.append(f"unreadable_exam_frame:{rel}")
            continue
        hashes[rel] = sha

    if len(hashes) == 0:
        issues.append("exam_frames_hashes_empty")
    return (len(issues) == 0 and len(hashes) == len(set(referenced_rels)) and len(hashes) > 0), hashes, issues


def load_latest_verified_reexam_bundle(monster_drive: Path) -> dict[str, Any]:
    """Reads the single atomic verified re-exam version pointer and validates full bundle consistency (P1 #5)."""
    pointer_path = monster_drive / "latest_verified_reexam.json"
    if not pointer_path.is_file():
        return {
            "ok": False,
            "error": "latest_verified_reexam_pointer_missing",
            "pointer_path": str(pointer_path),
            "attempt_id": None,
            "legacy_fixed_mirror_consistent": False,
        }
    try:
        ptr = json.loads(pointer_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {
            "ok": False,
            "error": f"latest_verified_reexam_pointer_corrupt:{type(exc).__name__}",
            "pointer_path": str(pointer_path),
            "attempt_id": None,
            "legacy_fixed_mirror_consistent": False,
        }
    if not isinstance(ptr, dict) or ptr.get("schema") != "monster-verified-reexam-pointer-v1":
        return {
            "ok": False,
            "error": "latest_verified_reexam_pointer_invalid_schema",
            "pointer_path": str(pointer_path),
            "attempt_id": None,
            "legacy_fixed_mirror_consistent": False,
        }
    artifacts = ptr.get("artifacts")
    if not isinstance(artifacts, dict):
        return {
            "ok": False,
            "error": "latest_verified_reexam_pointer_missing_artifacts",
            "pointer_path": str(pointer_path),
            "attempt_id": ptr.get("attempt_id"),
            "legacy_fixed_mirror_consistent": False,
        }

    verified_paths: dict[str, str] = {}
    mismatches: list[str] = []
    for key in ("exam_report", "reexam_glb", "roundtrip_report", "attempt_manifest"):
        meta = artifacts.get(key)
        if not isinstance(meta, dict) or not meta.get("path") or not meta.get("sha256"):
            mismatches.append(f"pointer_missing:{key}")
            continue
        p = Path(str(meta["path"]))
        if not p.is_file() or _file_sha256(p) != str(meta["sha256"]):
            mismatches.append(f"artifact_hash_mismatch:{key}")
            continue
        verified_paths[key] = str(p)

    # Check whether the 3 legacy fixed entry files match the atomic pointer (detect mid-mirror partial writes!).
    fixed_map = {
        "exam_report": monster_drive / "exam_report.json",
        "reexam_glb": monster_drive / "stage4_reexam_fixed.glb",
        "roundtrip_report": monster_drive / "exam_glb_roundtrip_report.json",
    }
    legacy_consistent = True
    for key, fp in fixed_map.items():
        expected_sha = (artifacts.get(key) or {}).get("sha256")
        if not fp.is_file() or not expected_sha or _file_sha256(fp) != str(expected_sha):
            legacy_consistent = False
            break

    return {
        "ok": len(mismatches) == 0,
        "error": None if not mismatches else ";".join(mismatches),
        "pointer_path": str(pointer_path),
        "attempt_id": ptr.get("attempt_id"),
        "attempt_dir": ptr.get("attempt_dir"),
        "published_unix": ptr.get("published_unix"),
        "artifacts": verified_paths,
        "legacy_fixed_mirror_consistent": legacy_consistent,
        "pointer": ptr,
    }


def _validate_roundtrip_report_strict(
    rt_path: Path,
    *,
    expected_glb_names: set[str],
    expected_glb_sha256: str | None,
) -> tuple[bool, bool | None, dict[str, Any] | None, str]:
    """Strictly validates roundtrip report against production `studio_bpy_worker.py` schema (P0 #6).

    Production `verify_exam_glb_roundtrip` emits:
      {"glb_roundtrip_verified": True, "baked_glb": "...", "exam_passed": <bool>, ...}

    Rejects non-dict (`[]`), empty dicts (`{}`), missing boolean verdicts, or mismatched GLB identity.
    Returns `(schema_valid, quality_passed_or_None, parsed_dict, reason)`.
    """
    try:
        parsed = json.loads(rt_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, None, None, f"corrupt_roundtrip_json:{type(exc).__name__}"
    if not isinstance(parsed, dict):
        return False, None, None, "roundtrip_report_not_object"
    if not parsed:
        return False, None, None, "roundtrip_report_empty"

    # Production schema requires strict boolean `glb_roundtrip_verified` == True AND strict boolean `exam_passed`.
    # Legacy compat: accept explicit boolean `passed`/`roundtrip_passed` ONLY alongside `glb_roundtrip_verified is True`.
    if parsed.get("glb_roundtrip_verified") is not True:
        return False, None, parsed, "missing_or_false_glb_roundtrip_verified"

    quality_val: bool | None = None
    if isinstance(parsed.get("exam_passed"), bool):
        quality_val = parsed["exam_passed"]
    elif isinstance(parsed.get("roundtrip_passed"), bool):
        quality_val = parsed["roundtrip_passed"]
    elif isinstance(parsed.get("passed"), bool):
        quality_val = parsed["passed"]
    else:
        return False, None, parsed, "missing_boolean_roundtrip_quality_verdict"

    # Verify baked_glb identity if present in report.
    baked_glb_field = parsed.get("baked_glb")
    if baked_glb_field is not None:
        if not isinstance(baked_glb_field, str) or not baked_glb_field.strip():
            return False, None, parsed, "invalid_baked_glb_field"
        if expected_glb_names and Path(baked_glb_field).name not in expected_glb_names:
            return False, None, parsed, f"roundtrip_baked_glb_mismatch:{Path(baked_glb_field).name}"
    baked_sha_field = parsed.get("baked_glb_sha256") or parsed.get("glb_sha256")
    if baked_sha_field is not None and expected_glb_sha256:
        if str(baked_sha_field).strip() != expected_glb_sha256:
            return False, None, parsed, "roundtrip_glb_sha256_mismatch"

    return True, quality_val, parsed, "verified"


def _compute_calibration_fingerprint(meta_path: Path) -> str:
    payload: dict[str, Any] = {
        "studio_resolution": list(studio_resolution()),
        "studio_views": list(studio_view_order()),
        "three_view_enabled": bool(three_view_enabled()),
        "resolution_2k_enabled": bool(resolution_2k_enabled()),
        "features_enabled": bool(features_enabled()),
    }
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(meta, dict):
                for key in ("calibration", "camera", "cameras", "bbox_min", "bbox_max", "ortho_scale", "layout"):
                    if key in meta:
                        payload[key] = meta[key]
                if isinstance(meta.get("bones"), dict):
                    payload["bone_names"] = sorted(meta["bones"].keys())
        except Exception:
            payload["meta_sha256_fallback"] = _file_sha256(meta_path)
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def _compute_solver_fingerprint(worker_dir: Path) -> str:
    h = hashlib.sha256()
    for fname in ("reprojection_solver.py", "bone_taxonomy.py", "studio_bpy_worker.py", "dinov2_pose_trainer.py"):
        fpath = worker_dir / fname
        h.update(fname.encode("utf-8"))
        if fpath.is_file():
            h.update(_file_sha256(fpath).encode("utf-8"))  # type: ignore[union-attr]
        else:
            h.update(b"missing")
    salt = os.environ.get("MONSTER_SOLVER_FINGERPRINT_SALT", "")
    if salt:
        h.update(f"::salt::{salt}".encode("utf-8"))
    return h.hexdigest()


def _build_reexam_fingerprints(
    *,
    blend_path: Path,
    meta_path: Path,
    limits_path: Path,
    ckpt_path: Path,
    worker_dir: Path,
) -> dict[str, str | None]:
    return {
        "rig_blend_sha256": _file_sha256(blend_path),
        "rig_meta_sha256": _file_sha256(meta_path),
        "joint_limits_sha256": _file_sha256(limits_path) if limits_path.is_file() else None,
        "calibration_sha256": _compute_calibration_fingerprint(meta_path),
        "checkpoint_sha256": _file_sha256(ckpt_path),
        "solver_fingerprint": _compute_solver_fingerprint(worker_dir),
    }


def _exam_input_key_from_fingerprints(fp: dict[str, str | None]) -> dict[str, str | None]:
    return {
        "rig_blend_sha256": fp["rig_blend_sha256"],
        "rig_meta_sha256": fp["rig_meta_sha256"],
        "joint_limits_sha256": fp["joint_limits_sha256"],
        "calibration_sha256": fp["calibration_sha256"],
    }


def reexam_existing_monster(
    monster_id: str,
    rerender_exam: bool = False,
    *,
    progress_callback: Callable[[str, str, str, float, str], None] | None = None,
    run_cmd_fn: Callable[[list[str]], Any] | None = None,
) -> dict[str, Any]:
    """Fast Stage 4 Re-Exam & GLB Round-Trip Verification (0 synthetic renders, 0 DINOv2 retraining!).

    Q6 guarantees:
      - Establishes a per-attempt manifest binding rig, limits, calibration, checkpoint, and solver fingerprints.
      - Tiered reuse: reuses compatible `exam_gt.json` frames ONLY when rig/limits/calibration match the
        recorded `exam_input_manifest.json` (so solver/checkpoint changes achieve 0 re-render, 0 retrain,
        0 synthetic data generation while writing outputs into a fresh attempt directory).
      - Never accepts missing artifacts or unmodified stale leftover reports as verified completion; marks
        `execution_status` (`completed`/`partial`/`failed`), `quality_gate_passed`, and `review_status="pending"`
        independently.
    """
    exec_cmd = run_cmd_fn or run_cmd

    def _emit(stage: str, stage_display: str, detail: str, overall_pct: float, eta_str: str) -> None:
        if progress_callback is not None:
            progress_callback(stage, stage_display, detail, overall_pct, eta_str)

    worker_dir = Path(__file__).resolve().parent
    monster_drive = DRIVE_ROOT / "monsters" / monster_id
    monster_work = WORK_ROOT / "work" / monster_id
    blend_path = monster_drive / "rigged_pruned.blend"
    meta_path = monster_drive / "studio_rig_meta.json"
    limits_path = monster_drive / "joint_limits.json"
    ckpt_path = monster_drive / "dinov2_head.pt"
    exam_dir = monster_work / "studio_exam"
    exam_dir.mkdir(parents=True, exist_ok=True)
    exam_gt_path = exam_dir / "exam_gt.json"
    exam_input_manifest_path = exam_dir / "exam_input_manifest.json"
    pred_traj_legacy_path = exam_dir / "exam_pred_traj.json"
    exam_report_path = monster_drive / "exam_report.json"
    reexam_glb_path = monster_drive / "stage4_reexam_fixed.glb"
    roundtrip_report_path = monster_drive / "exam_glb_roundtrip_report.json"

    attempt_id = f"reexam_{int(time.time())}_{uuid.uuid4().hex[:8]}"
    attempt_dir = exam_dir / "attempts" / attempt_id
    attempt_dir.mkdir(parents=True, exist_ok=True)
    attempt_exam_report = attempt_dir / "exam_report.json"
    attempt_pred_traj = attempt_dir / "exam_pred_traj.json"
    attempt_reexam_glb = attempt_dir / "stage4_reexam_fixed.glb"
    attempt_roundtrip_report = attempt_dir / "exam_glb_roundtrip_report.json"

    fingerprints = _build_reexam_fingerprints(
        blend_path=blend_path,
        meta_path=meta_path,
        limits_path=limits_path,
        ckpt_path=ckpt_path,
        worker_dir=worker_dir,
    )
    expected_input_key = _exam_input_key_from_fingerprints(fingerprints)

    bpy_worker = worker_dir / "studio_bpy_worker.py"
    dino_worker = worker_dir / "dinov2_pose_trainer.py"
    py_bpy = resolve_bpy_python()

    # Tiered reuse check (P1 #5): exam frames depend ONLY on rig, limits, and calibration,
    # AND all recorded frame files + exam_gt.json must still match their saved SHA-256 hashes.
    can_reuse_exam_frames = False
    reuse_reason = "explicit_rerender_requested" if rerender_exam else "exam_gt_missing"
    active_exam_frames_dir = exam_dir
    if not rerender_exam and exam_input_manifest_path.is_file():
        try:
            saved_manifest = json.loads(exam_input_manifest_path.read_text(encoding="utf-8"))
            if isinstance(saved_manifest, dict):
                saved_key = saved_manifest.get("exam_input_key")
                saved_gt_sha = saved_manifest.get("exam_gt_sha256")
                saved_frame_hashes = saved_manifest.get("frame_files_sha256") or {}
                saved_frames_dir = (
                    Path(saved_manifest["exam_frames_dir"]) if saved_manifest.get("exam_frames_dir") else exam_dir
                )
                candidate_gt = saved_frames_dir / "exam_gt.json"
                if (
                    saved_key == expected_input_key
                    and saved_gt_sha
                    and isinstance(saved_frame_hashes, dict)
                    and len(saved_frame_hashes) > 0
                    and candidate_gt.is_file()
                ):
                    cur_gt_sha = _file_sha256(candidate_gt)
                    frames_ok, cur_frame_hashes, _ = _collect_exam_frame_hashes(saved_frames_dir, candidate_gt)
                    if (
                        cur_gt_sha == saved_gt_sha
                        and frames_ok
                        and set(cur_frame_hashes.keys()) == set(saved_frame_hashes.keys())
                        and all(cur_frame_hashes.get(k) == v for k, v in saved_frame_hashes.items())
                    ):
                        can_reuse_exam_frames = True
                        active_exam_frames_dir = saved_frames_dir
                        reuse_reason = "compatible_exam_frames_reused"
                    else:
                        reuse_reason = "exam_frames_or_gt_hash_mismatch"
                else:
                    reuse_reason = "exam_input_fingerprint_mismatch"
        except Exception:
            reuse_reason = "exam_input_manifest_corrupt"
    elif not rerender_exam and exam_gt_path.is_file():
        reuse_reason = "exam_input_manifest_missing"

    exam_gt_verified = can_reuse_exam_frames
    active_exam_gt_path = active_exam_frames_dir / "exam_gt.json"
    if not can_reuse_exam_frames:
        _emit(
            "reexam_rendering",
            "复考视频重新渲染",
            f"正在为 {monster_id} 在隔离目录重新渲染 96 帧考试视频序列...",
            15.0,
            "渲染中",
        )
        # P1 #5: Render into a brand-new staging dir so interrupted renders NEVER corrupt/mix with prior exam_dir!
        staging_frames_dir = exam_dir / "frames_bundles" / attempt_id
        staging_frames_dir.mkdir(parents=True, exist_ok=True)
        staging_gt_path = staging_frames_dir / "exam_gt.json"
        before_legacy_gt = _snapshot_file_state(exam_gt_path)
        render_exam_cmd = [
            py_bpy,
            str(bpy_worker),
            "--mode",
            "render_exam",
            "--blend_path",
            str(blend_path),
            "--meta_path",
            str(meta_path),
            "--out_dir",
            str(staging_frames_dir),
            "--exam_frames",
            "96",
        ]
        if limits_path.exists():
            render_exam_cmd.extend(["--limits_path", str(limits_path)])
        exec_cmd(render_exam_cmd)

        # Prefer staging_frames_dir (real CLI); fallback only if legacy test double wrote directly into exam_dir during this step.
        rendered_dir: Path | None = None
        if staging_gt_path.is_file() and staging_gt_path.stat().st_size > 0:
            rendered_dir = staging_frames_dir
        else:
            after_legacy_gt = _snapshot_file_state(exam_gt_path)
            if (
                exam_gt_path.is_file()
                and exam_gt_path.stat().st_size > 0
                and (before_legacy_gt is None or after_legacy_gt != before_legacy_gt)
            ):
                rendered_dir = exam_dir

        if rendered_dir is not None:
            rendered_gt = rendered_dir / "exam_gt.json"
            frames_ok, frame_hashes, frame_issues = _collect_exam_frame_hashes(rendered_dir, rendered_gt)
            if frames_ok:
                exam_gt_verified = True
                active_exam_frames_dir = rendered_dir
                active_exam_gt_path = rendered_gt
                # Keep exam_dir/exam_gt.json synced atomically ONLY after complete staging validation succeeds!
                if rendered_dir.resolve() != exam_dir.resolve():
                    for rel_name in frame_hashes:
                        src_img = rendered_dir / rel_name
                        if src_img.is_file():
                            _atomic_copy_file(src_img, exam_dir / rel_name)
                    _atomic_copy_file(rendered_gt, exam_gt_path)
                manifest_tmp = exam_input_manifest_path.with_suffix(".json.tmp")
                manifest_tmp.write_text(
                    json.dumps(
                        {
                            "schema": "monster-exam-input-manifest-v2",
                            "monster_id": monster_id,
                            "attempt_id": attempt_id,
                            "exam_frames_dir": str(rendered_dir),
                            "exam_input_key": expected_input_key,
                            "exam_gt_sha256": _file_sha256(rendered_gt),
                            "frame_files_sha256": frame_hashes,
                            "updated_unix": time.time(),
                        },
                        indent=2,
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )
                manifest_tmp.replace(exam_input_manifest_path)
            else:
                exam_gt_verified = False
                reuse_reason = f"staged_exam_frames_incomplete:{','.join(frame_issues[:3])}"
        else:
            exam_gt_verified = False
            reuse_reason = "render_exam_no_output"

    # New P0: Fail fast immediately if exam frames/GT validation failed — NEVER fall back to stale studio_exam!
    if not exam_gt_verified:
        missing_fail = ["exam_gt", "exam_frames", "exam_report", "exam_pred_traj", "reexam_glb", "roundtrip_report"]
        fail_artifacts = {
            "exam_gt": {
                "path": str(active_exam_gt_path),
                "sha256": None,
                "verified_this_attempt": False,
                "reused": False,
                "source": reuse_reason,
            },
            "exam_report": {
                "path": str(exam_report_path),
                "attempt_path": str(attempt_exam_report),
                "sha256": None,
                "verified_this_attempt": False,
                "source": "skipped_exam_frames_unverified",
            },
            "exam_pred_traj": {
                "path": str(pred_traj_legacy_path),
                "attempt_path": str(attempt_pred_traj),
                "sha256": None,
                "verified_this_attempt": False,
                "source": "skipped_exam_frames_unverified",
            },
            "reexam_glb": {
                "path": str(reexam_glb_path),
                "attempt_path": str(attempt_reexam_glb),
                "sha256": None,
                "verified_this_attempt": False,
                "source": "skipped_exam_frames_unverified",
            },
            "roundtrip_report": {
                "path": str(roundtrip_report_path),
                "attempt_path": str(attempt_roundtrip_report),
                "sha256": None,
                "verified_this_attempt": False,
                "roundtrip_passed": None,
                "source": "skipped_exam_frames_unverified",
            },
        }
        fail_manifest = {
            "schema": "monster-reexam-attempt-manifest-v2",
            "attempt_id": attempt_id,
            "monster_id": monster_id,
            "attempt_dir": str(attempt_dir),
            "created_unix": time.time(),
            "reused_exam_frames": False,
            "reuse_reason": reuse_reason,
            "published_to_drive": False,
            "fingerprints": fingerprints,
            "artifacts": fail_artifacts,
            "execution_status": "failed",
            "verification_complete": False,
            "missing_or_unverified": missing_fail,
            "roundtrip_passed": None,
            "quality_gate_passed": False,
            "review_status": "pending",
            "user_decision": "pending",
        }
        manifest_file = attempt_dir / "attempt_manifest.json"
        _atomic_write_json_file(manifest_file, fail_manifest)
        _atomic_write_json_file(exam_dir / "latest_reexam_manifest.json", fail_manifest)
        drive_attempt_manifest = monster_drive / "reexam_attempts" / attempt_id / "attempt_manifest.json"
        try:
            _atomic_write_json_file(drive_attempt_manifest, fail_manifest)
        except OSError:
            pass
        return {
            "exam_passed": False,
            "attempt_id": attempt_id,
            "attempt_dir": str(attempt_dir),
            "attempt_manifest_path": str(manifest_file),
            "drive_attempt_manifest_path": str(drive_attempt_manifest),
            "reused_exam_frames": False,
            "reuse_reason": reuse_reason,
            "published_to_drive": False,
            "fingerprints": fingerprints,
            "artifacts": fail_artifacts,
            "execution_status": "failed",
            "verification_complete": False,
            "missing_or_unverified": missing_fail,
            "roundtrip_passed": None,
            "quality_gate_passed": False,
            "review_status": "pending",
            "user_decision": "pending",
        }

    _emit(
        "reexam_inference",
        "快速复考推理",
        f"正在对 {monster_id} 执行 96 帧双视图姿态推理与骨骼误差评估...",
        45.0,
        "推理中",
    )
    before_exam_report = _snapshot_file_state(exam_report_path)
    before_pred_traj_active = _snapshot_file_state(active_exam_frames_dir / "exam_pred_traj.json")
    before_pred_traj_legacy = _snapshot_file_state(pred_traj_legacy_path)
    exec_cmd(
        [
            sys.executable,
            str(dino_worker),
            "--mode",
            "exam",
            "--ckpt_path",
            str(ckpt_path),
            "--exam_dir",
            str(active_exam_frames_dir),
            "--out_json",
            str(attempt_exam_report),
        ]
    )
    exam_report_ok, exam_report_resolved, exam_report_sha, exam_report_src = _resolve_step_artifact(
        attempt_exam_report, exam_report_path, before_exam_report, promote_to_legacy=False
    )
    # Check trajectory produced inside active_exam_frames_dir first, then legacy exam_dir.
    pred_traj_ok, pred_traj_resolved, pred_traj_sha, pred_traj_src = _resolve_step_artifact(
        attempt_pred_traj,
        active_exam_frames_dir / "exam_pred_traj.json",
        before_pred_traj_active,
        promote_to_legacy=False,
    )
    if not pred_traj_ok and active_exam_frames_dir.resolve() != exam_dir.resolve():
        pred_traj_ok, pred_traj_resolved, pred_traj_sha, pred_traj_src = _resolve_step_artifact(
            attempt_pred_traj, pred_traj_legacy_path, before_pred_traj_legacy, promote_to_legacy=False
        )
    if pred_traj_ok and pred_traj_resolved is not None and pred_traj_resolved.resolve() != attempt_pred_traj.resolve():
        _atomic_copy_file(pred_traj_resolved, attempt_pred_traj)
        pred_traj_resolved = attempt_pred_traj

    # Validate exam_report.json strictly (must be JSON dict with strict boolean exam_passed).
    base_report: dict[str, Any] = {}
    exam_passed_val: bool | None = None
    if exam_report_ok and exam_report_resolved is not None:
        try:
            parsed_exam = json.loads(exam_report_resolved.read_text(encoding="utf-8"))
            if isinstance(parsed_exam, dict) and isinstance(parsed_exam.get("exam_passed"), bool):
                base_report = parsed_exam
                exam_passed_val = parsed_exam["exam_passed"]
            else:
                exam_report_ok = False
                exam_report_src = "invalid_exam_report_schema"
        except Exception:
            exam_report_ok = False
            exam_report_src = "corrupt_exam_report_json"

    reexam_glb_ok = False
    reexam_glb_sha: str | None = None
    reexam_glb_src = "skipped_missing_trajectory_or_blend"
    roundtrip_ok = False
    roundtrip_sha: str | None = None
    roundtrip_src = "skipped_missing_trajectory_or_blend"
    rt_passed_val: bool | None = None

    if pred_traj_ok and blend_path.is_file():
        _emit("reexam_baking", "复考 IK 烘焙", f"正在为 {monster_id} 烘焙复考预测轨迹 GLB...", 75.0, "烘焙中")
        before_glb = _snapshot_file_state(reexam_glb_path)
        bake_cmd = [
            py_bpy,
            str(bpy_worker),
            "--mode",
            "bake_ik",
            "--blend_path",
            str(blend_path),
            "--meta_path",
            str(meta_path),
            "--joints_json",
            str(attempt_pred_traj if attempt_pred_traj.is_file() else pred_traj_legacy_path),
            "--out_glb",
            str(attempt_reexam_glb),
        ]
        if limits_path.exists():
            bake_cmd.extend(["--limits_path", str(limits_path)])
        exec_cmd(bake_cmd)
        reexam_glb_ok, _, reexam_glb_sha, reexam_glb_src = _resolve_step_artifact(
            attempt_reexam_glb, reexam_glb_path, before_glb, promote_to_legacy=False
        )

        if reexam_glb_ok and exam_gt_verified:
            _emit(
                "reexam_verifying",
                "复考 GLB 回读校验",
                f"正在回读验证 {monster_id} 的复考烘焙 GLB 误差...",
                90.0,
                "校验中",
            )
            before_rt = _snapshot_file_state(roundtrip_report_path)
            exec_cmd(
                [
                    py_bpy,
                    str(bpy_worker),
                    "--mode",
                    "verify_exam_glb",
                    "--out_glb",
                    str(attempt_reexam_glb if attempt_reexam_glb.is_file() else reexam_glb_path),
                    "--exam_gt_json",
                    str(active_exam_gt_path),
                    "--out_report",
                    str(attempt_roundtrip_report),
                ]
            )
            rt_file_ok, rt_resolved_path, roundtrip_sha, roundtrip_src = _resolve_step_artifact(
                attempt_roundtrip_report, roundtrip_report_path, before_rt, promote_to_legacy=False
            )
            if rt_file_ok and rt_resolved_path is not None:
                schema_ok, rt_quality, parsed_rt, rt_reason = _validate_roundtrip_report_strict(
                    rt_resolved_path,
                    expected_glb_names={attempt_reexam_glb.name, reexam_glb_path.name},
                    expected_glb_sha256=reexam_glb_sha,
                )
                if schema_ok:
                    roundtrip_ok = True
                    rt_passed_val = rt_quality
                else:
                    roundtrip_ok = False
                    roundtrip_src = rt_reason
        else:
            roundtrip_src = "skipped_missing_glb_or_exam_gt"

    missing_or_unverified: list[str] = []
    if not exam_gt_verified:
        missing_or_unverified.append("exam_gt")
    if not exam_report_ok:
        missing_or_unverified.append("exam_report")
    if not pred_traj_ok:
        missing_or_unverified.append("exam_pred_traj")
    if not blend_path.is_file():
        missing_or_unverified.append("rigged_pruned_blend")
    if not reexam_glb_ok:
        missing_or_unverified.append("reexam_glb")
    if not roundtrip_ok:
        missing_or_unverified.append("roundtrip_report")

    verification_complete = len(missing_or_unverified) == 0
    if verification_complete:
        execution_status = "completed"
    elif exam_report_ok:
        execution_status = "partial"
    else:
        execution_status = "failed"

    # P0 #6: Strict quality gate — requires BOTH inference exam_passed==True AND roundtrip exam_passed==True!
    # Roundtrip completed with exam_passed=False => execution_status="completed", verification_complete=True,
    # quality_gate_passed=False!
    if not verification_complete or exam_passed_val is not True or rt_passed_val is not True:
        quality_gate_passed = False
    else:
        quality_gate_passed = True

    # P1 #5: Stage the complete verified bundle inside Drive per-attempt dir FIRST, then publish atomically
    # via a SINGLE version pointer (`latest_verified_reexam.json`) + rollback-protected legacy compat mirrors!
    published_to_drive = False
    publish_error: str | None = None
    drive_attempt_dir = monster_drive / "reexam_attempts" / attempt_id
    drive_attempt_manifest = drive_attempt_dir / "attempt_manifest.json"
    pointer_path = monster_drive / "latest_verified_reexam.json"

    artifacts_manifest = {
        "exam_gt": {
            "path": str(active_exam_gt_path),
            "sha256": _file_sha256(active_exam_gt_path) if exam_gt_verified else None,
            "verified_this_attempt": exam_gt_verified,
            "reused": can_reuse_exam_frames,
            "source": reuse_reason,
        },
        "exam_report": {
            "path": str(exam_report_path),
            "attempt_path": str(attempt_exam_report),
            "sha256": exam_report_sha,
            "verified_this_attempt": exam_report_ok,
            "source": exam_report_src,
        },
        "exam_pred_traj": {
            "path": str(pred_traj_legacy_path),
            "attempt_path": str(attempt_pred_traj),
            "sha256": pred_traj_sha,
            "verified_this_attempt": pred_traj_ok,
            "source": pred_traj_src,
        },
        "reexam_glb": {
            "path": str(reexam_glb_path),
            "attempt_path": str(attempt_reexam_glb),
            "sha256": reexam_glb_sha,
            "verified_this_attempt": reexam_glb_ok,
            "source": reexam_glb_src,
        },
        "roundtrip_report": {
            "path": str(roundtrip_report_path),
            "attempt_path": str(attempt_roundtrip_report),
            "sha256": roundtrip_sha,
            "verified_this_attempt": roundtrip_ok,
            "roundtrip_passed": rt_passed_val,
            "source": roundtrip_src,
        },
    }

    attempt_manifest = {
        "schema": "monster-reexam-attempt-manifest-v2",
        "attempt_id": attempt_id,
        "monster_id": monster_id,
        "attempt_dir": str(attempt_dir),
        "drive_attempt_dir": str(drive_attempt_dir),
        "created_unix": time.time(),
        "reused_exam_frames": can_reuse_exam_frames,
        "reuse_reason": reuse_reason,
        "published_to_drive": False,
        "fingerprints": fingerprints,
        "artifacts": artifacts_manifest,
        "execution_status": execution_status,
        "verification_complete": verification_complete,
        "missing_or_unverified": missing_or_unverified,
        "roundtrip_passed": rt_passed_val,
        "quality_gate_passed": quality_gate_passed,
        "review_status": "pending",
        "user_decision": "pending",
    }
    manifest_file = attempt_dir / "attempt_manifest.json"
    _atomic_write_json_file(manifest_file, attempt_manifest)
    _atomic_write_json_file(exam_dir / "latest_reexam_manifest.json", attempt_manifest)

    drive_attempt_bundle_verified = False
    drive_attempt_report = drive_attempt_dir / "exam_report.json"
    drive_attempt_glb = drive_attempt_dir / "stage4_reexam_fixed.glb"
    drive_attempt_rt = drive_attempt_dir / "exam_glb_roundtrip_report.json"
    if verification_complete:
        prev_bundle = load_latest_verified_reexam_bundle(monster_drive)
        fixed_dsts = {
            "exam_report": exam_report_path,
            "reexam_glb": reexam_glb_path,
            "roundtrip_report": roundtrip_report_path,
        }
        mirrored_keys: list[str] = []
        legacy_backup_map: dict[str, Path] = {}
        preexisting_fixed_keys: set[str] = set()
        try:
            # Step 1: Populate complete immutable per-attempt bundle on Drive and verify hashes.
            _atomic_copy_file(attempt_exam_report, drive_attempt_report)
            _atomic_copy_file(attempt_reexam_glb, drive_attempt_glb)
            _atomic_copy_file(attempt_roundtrip_report, drive_attempt_rt)
            _atomic_write_json_file(drive_attempt_manifest, {**attempt_manifest, "published_to_drive": True})
            drive_manifest_sha = _file_sha256(drive_attempt_manifest)
            if (
                _file_sha256(drive_attempt_report) != exam_report_sha
                or _file_sha256(drive_attempt_glb) != reexam_glb_sha
                or _file_sha256(drive_attempt_rt) != roundtrip_sha
                or not drive_manifest_sha
            ):
                raise OSError("Drive attempt bundle hash verification mismatch after copy")
            drive_attempt_bundle_verified = True

            # Round 3 P1 #5: On legacy Drive upgrade (no existing `latest_verified_reexam.json`), snapshot any
            # pre-existing legacy fixed files BEFORE replacing any of them so single EIO can roll back ALL files!
            if not prev_bundle.get("ok"):
                legacy_backup_dir = monster_drive / "reexam_attempts" / f"legacy_pre_{attempt_id}"
                for fkey, fpath in fixed_dsts.items():
                    if fpath.is_file():
                        preexisting_fixed_keys.add(fkey)
                        b_dst = legacy_backup_dir / fpath.name
                        _atomic_copy_file(fpath, b_dst)
                        legacy_backup_map[fkey] = b_dst

            # Step 2: Update legacy fixed compat files with transactional rollback from previous verified bundle or legacy snapshot!
            compat_pairs = [
                ("exam_report", drive_attempt_report, exam_report_path),
                ("reexam_glb", drive_attempt_glb, reexam_glb_path),
                ("roundtrip_report", drive_attempt_rt, roundtrip_report_path),
            ]
            for ckey, src_p, dst_p in compat_pairs:
                _atomic_copy_file(src_p, dst_p)
                mirrored_keys.append(ckey)

            # Step 3: Atomically switch the SINGLE Drive version pointer (`latest_verified_reexam.json`).
            pointer_payload = {
                "schema": "monster-verified-reexam-pointer-v1",
                "monster_id": monster_id,
                "attempt_id": attempt_id,
                "attempt_dir": str(drive_attempt_dir),
                "published_unix": time.time(),
                "artifacts": {
                    "exam_report": {"path": str(drive_attempt_report), "sha256": exam_report_sha},
                    "reexam_glb": {"path": str(drive_attempt_glb), "sha256": reexam_glb_sha},
                    "roundtrip_report": {"path": str(drive_attempt_rt), "sha256": roundtrip_sha},
                    "attempt_manifest": {"path": str(drive_attempt_manifest), "sha256": drive_manifest_sha},
                },
            }
            _atomic_write_json_file(pointer_path, pointer_payload)
            published_to_drive = True
        except OSError as exc:
            publish_error = f"{type(exc).__name__}: {exc}"
            published_to_drive = False
            # Roll back EVERY mirrored legacy fixed file from previous verified bundle OR legacy pre-upgrade snapshot!
            prev_artifacts = prev_bundle.get("artifacts") if prev_bundle.get("ok") else {}
            for mkey in mirrored_keys:
                prev_src = prev_artifacts.get(mkey) or legacy_backup_map.get(mkey)
                if prev_src and Path(prev_src).is_file():
                    try:
                        _atomic_copy_file(Path(prev_src), fixed_dsts[mkey])
                    except OSError:
                        pass
                elif not prev_bundle.get("ok") and mkey not in preexisting_fixed_keys:
                    try:
                        fixed_dsts[mkey].unlink(missing_ok=True)
                    except OSError:
                        pass
            try:
                _atomic_write_json_file(
                    drive_attempt_manifest,
                    {**attempt_manifest, "published_to_drive": False, "publish_error": publish_error},
                )
            except OSError:
                pass
    else:
        try:
            _atomic_write_json_file(drive_attempt_manifest, attempt_manifest)
        except OSError:
            pass

    # Round 3 P1 #5: When NOT published to Drive, returned `artifacts.*.path` MUST point consistently to the
    # verified attempt bundle (NEVER to untouched v1 or partially-modified legacy fixed files!).
    if not published_to_drive:
        consistent_targets = (
            {
                "exam_report": (drive_attempt_report, exam_report_path),
                "reexam_glb": (drive_attempt_glb, reexam_glb_path),
                "roundtrip_report": (drive_attempt_rt, roundtrip_report_path),
            }
            if drive_attempt_bundle_verified
            else {
                "exam_report": (attempt_exam_report, exam_report_path),
                "reexam_glb": (attempt_reexam_glb, reexam_glb_path),
                "roundtrip_report": (attempt_roundtrip_report, roundtrip_report_path),
            }
        )
        for akey, (consistent_p, fixed_p) in consistent_targets.items():
            entry = artifacts_manifest.get(akey)
            if isinstance(entry, dict):
                entry["fixed_entry_path"] = str(fixed_p)
                entry["path"] = str(consistent_p)
                if drive_attempt_bundle_verified:
                    entry["drive_attempt_path"] = str(consistent_p)
    else:
        for akey, dpath in (
            ("exam_report", drive_attempt_report),
            ("reexam_glb", drive_attempt_glb),
            ("roundtrip_report", drive_attempt_rt),
        ):
            entry = artifacts_manifest.get(akey)
            if isinstance(entry, dict):
                entry["drive_attempt_path"] = str(dpath)

    attempt_manifest["published_to_drive"] = published_to_drive
    attempt_manifest["artifacts"] = artifacts_manifest
    if publish_error:
        attempt_manifest["publish_error"] = publish_error
    _atomic_write_json_file(manifest_file, attempt_manifest)
    _atomic_write_json_file(exam_dir / "latest_reexam_manifest.json", attempt_manifest)
    if drive_attempt_bundle_verified and not published_to_drive:
        try:
            _atomic_write_json_file(drive_attempt_manifest, attempt_manifest)
        except OSError:
            pass

    return {
        **base_report,
        "attempt_id": attempt_id,
        "attempt_dir": str(attempt_dir),
        "drive_attempt_dir": str(drive_attempt_dir),
        "attempt_manifest_path": str(manifest_file),
        "drive_attempt_manifest_path": str(drive_attempt_manifest),
        "latest_verified_reexam_path": str(pointer_path),
        "reused_exam_frames": can_reuse_exam_frames,
        "reuse_reason": reuse_reason,
        "published_to_drive": published_to_drive,
        "publish_error": publish_error,
        "fingerprints": fingerprints,
        "artifacts": artifacts_manifest,
        "execution_status": execution_status,
        "verification_complete": verification_complete,
        "missing_or_unverified": missing_or_unverified,
        "roundtrip_passed": rt_passed_val,
        "quality_gate_passed": quality_gate_passed,
        "review_status": "pending",
        "user_decision": "pending",
    }


# ==============================================================================
# Phase B: Action Video Generation via MiniMax H3 FL2VA + 3D IK Baking (Stages 5-6)
# ==============================================================================


def _build_split_screen_prompt_base(action_desc: str, enable_3view: bool | None = None) -> str:
    """Constructs the structured split-screen orthographic prompt for MiniMax H3."""
    use_3view = three_view_enabled() if enable_3view is None else bool(enable_3view)
    if use_3view:
        return (
            "Split-screen three-panel technical character reference sheet. "
            "Left panel: left side profile orthographic view. "
            "Center panel: front orthographic view. "
            "Right panel: right side profile orthographic view. "
            f"All three panels show the exact same creature performing a synchronized {action_desc} motion "
            "in place on a dark studio floor. Static locked camera, no camera pan or zoom."
        )
    return (
        "Split-screen two-panel technical character reference sheet. "
        "Left panel: front orthographic view. Right panel: side profile orthographic view. "
        f"Both panels show the exact same creature performing a synchronized {action_desc} motion "
        "in place on a dark studio floor. Static locked camera, no camera pan or zoom."
    )


def build_split_screen_prompt(action_desc: str, enable_3view: bool | None = None) -> str:
    from reading_pipeline import NO_EFFECTS
    from video_timing import VideoTiming

    scale = VideoTiming.from_environment().slow_motion_scale
    if os.environ.get("MONSTER_STUDIO_LAYOUT") == "stacked":
        use_3view = three_view_enabled() if enable_3view is None else bool(enable_3view)
        if use_3view:
            raise ValueError("stacked layout requires two views")
        prompt = (
            "Vertically stacked two-panel technical character reference sheet. "
            "Upper panel: side profile view. Lower panel: top view. "
            f"Both panels show the exact same creature performing a synchronized {action_desc} motion. "
            "Keep shared horizontal pixel columns, locked calibrated cameras and a static studio floor."
        )
    else:
        prompt = _build_split_screen_prompt_base(action_desc, enable_3view)
    prompt += " " + NO_EFFECTS
    if scale < 1:
        prompt += f" Perform in slow motion at {scale:g} times normal speed."
    return prompt


def build_minimax_h3_comfy_graph(
    prompt_text: str,
    first_frame_name: str,
    last_frame_name: str | None = None,
    width: int | None = None,
    height: int | None = None,
    frames: int = 124,
    steps: int = 8,
    seed: int = 424242,
    profile: str | None = None,
    use_turbo_lora: bool = True,
    filename_prefix: str = "monster_h3",
) -> dict[str, Any]:
    """Constructs the ComfyUI MiniMax H3 workflow graph.
    - When `width <= 1344 and height <= 768` (default 768P mode): runs the single-stage 15-node
      `MiniMaxH3ImageToVideo` workflow at `1344x768`.
    - When `width > 1344 or height > 768` (2K mode, `2560x1440`): runs the official two-stage
      768P -> 2K workflow:
        Pass 1: Generate global motion & dual-panel anatomy at native `1344x768` (`steps=8, denoise=1.0`).
        Pass 2: Separate AV latent (`LTXVSeparateAVLatent`), upscale 24-ch video latent to `2560x1440`
                with the trained 3D neural latent upscaler (`MinimaxH3LatentUpscaler3D`), re-attach audio
                (`LTXVConcatAVLatent`), encode native `2560x1440` keyframe conditioning, and run tiled
                Hires-Fix refinement (`MMH3SplitUpscale`, `steps=4, denoise=0.30`).
    """
    from video_timing import VideoTiming

    timing = VideoTiming.from_environment()
    if width is None or height is None:
        panel_w, panel_h, def_w, def_h = studio_resolution()
        if os.environ.get("MONSTER_STUDIO_LAYOUT") == "stacked":
            if three_view_enabled():
                raise ValueError("stacked layout requires two views")
            def_w, def_h = panel_w, panel_h * 2
        width = def_w if width is None else int(width)
        height = def_h if height is None else int(height)
    if int(width) % 32 != 0 or int(height) % 32 != 0:
        raise ValueError(f"MiniMax H3 resolution {width}x{height} must be divisible by 32.")
    active_profile = profile or os.environ.get("H3_PROFILE", "full")
    files = H3_PROFILES.get(active_profile, H3_PROFILES["full"])
    two_stage_2k = int(width) > 1344 or int(height) > 768
    portrait = int(height) > int(width)
    base_w = (768 if portrait else 1344) if two_stage_2k else int(width)
    base_h = (1344 if portrait else 768) if two_stage_2k else int(height)

    graph: dict[str, Any] = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": files["model"], "weight_dtype": "default"}},
        "3": {
            "class_type": "CLIPLoader",
            "inputs": {"clip_name": files["text"], "type": "minimax", "device": "default"},
        },
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": files["video"]}},
        "5": {"class_type": "VAELoader", "inputs": {"vae_name": files["audio"]}},
        "7": {
            "class_type": "MiniMaxH3ImageToVideo",
            "inputs": {
                "clip": ["3", 0],
                "vae": ["4", 0],
                "prompt": prompt_text,
                "width": base_w,
                "height": base_h,
                "length": int(frames),
            },
        },
        "8": {"class_type": "BasicGuider", "inputs": {"model": ["1", 0], "conditioning": ["7", 0]}},
        "9": {"class_type": "RandomNoise", "inputs": {"noise_seed": int(seed)}},
        "10": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "res_multistep"}},
        "11": {
            "class_type": "BasicScheduler",
            "inputs": {"model": ["1", 0], "scheduler": "simple", "steps": int(steps), "denoise": 1.0},
        },
        "12": {
            "class_type": "SamplerCustomAdvanced",
            "inputs": {
                "noise": ["9", 0],
                "guider": ["8", 0],
                "sampler": ["10", 0],
                "sigmas": ["11", 0],
                "latent_image": ["7", 1],
            },
        },
        "13": {"class_type": "VAEDecode", "inputs": {"samples": ["12", 0], "vae": ["4", 0]}},
        "14": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["12", 0], "vae": ["5", 0]}},
        "15": {
            "class_type": "VHS_VideoCombine",
            "inputs": {
                "images": ["13", 0],
                "audio": ["14", 0],
                "frame_rate": timing.fps,
                "loop_count": 0,
                "filename_prefix": filename_prefix,
                "format": "video/h264-mp4",
                "pix_fmt": "yuv420p",
                "crf": 18,
                "save_metadata": True,
                "trim_to_audio": False,
                "pingpong": False,
                "save_output": True,
            },
        },
    }
    active_model_ref = ["1", 0]
    if use_turbo_lora:
        graph["2"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"model": ["1", 0], "lora_name": files["lora"], "strength_model": 1.0},
        }
        active_model_ref = ["2", 0]
        graph["8"]["inputs"]["model"] = active_model_ref
        graph["11"]["inputs"]["model"] = active_model_ref

    if first_frame_name:
        graph["20"] = {"class_type": "LoadImage", "inputs": {"image": first_frame_name}}
        graph["7"]["inputs"]["first_frame"] = ["20", 0]
    if last_frame_name:
        graph["21"] = {"class_type": "LoadImage", "inputs": {"image": last_frame_name}}
        graph["7"]["inputs"]["last_frame"] = ["21", 0]

    if two_stage_2k:
        graph["30"] = {
            "class_type": "LTXVSeparateAVLatent",
            "inputs": {"av_latent": ["12", 0]},
        }
        graph["31"] = {
            "class_type": "MinimaxH3LatentUpscaler3D",
            "inputs": {
                "latent": ["30", 0],
                "model_name": "minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors",
                "mode": {"mode": "target dimensions", "width": int(width), "height": int(height)},
                "align": 32,
                "enable_temporal_chunking": True,
                "force_unload": True,
                "device": "cuda",
                "precision": "bf16" if active_profile == "full" else "fp16",
            },
        }
        graph["32"] = {
            "class_type": "LTXVConcatAVLatent",
            "inputs": {"video_latent": ["31", 0], "audio_latent": ["30", 1]},
        }
        cond_2k_inputs: dict[str, Any] = {
            "clip": ["3", 0],
            "vae": ["4", 0],
            "prompt": prompt_text,
            "width": int(width),
            "height": int(height),
            "length": int(frames),
        }
        if first_frame_name:
            cond_2k_inputs["first_frame"] = ["20", 0]
        if last_frame_name:
            cond_2k_inputs["last_frame"] = ["21", 0]
        graph["33"] = {
            "class_type": "MiniMaxH3ImageToVideo",
            "inputs": cond_2k_inputs,
        }
        graph["34"] = {
            "class_type": "BasicScheduler",
            "inputs": {"model": active_model_ref, "scheduler": "simple", "steps": 4, "denoise": 0.30},
        }
        graph["35"] = {
            "class_type": "RandomNoise",
            "inputs": {"noise_seed": int(seed) + 1},
        }
        graph["36"] = {
            "class_type": "MMH3TemporalSplitParamsV10",
            "inputs": {
                "chunk_frames": 73,
                "temporal_overlap_frames": 22,
                "anchor_strength": 0.999,
                "motion_anchor_frames": "22",
                "identity_anchor_frames": 24,
            },
        }
        graph["37"] = {
            "class_type": "MMH3SpatialSplitParamsV10",
            "inputs": {
                "tile_width": 1344,
                "tile_height": 768,
                "overlap_ratio": 0.25,
                "fade_ratio": 0.50,
                "min_tile_size": 384,
                "seam_denoise": 0.70,
            },
        }
        graph["38"] = {
            "class_type": "MMH3SplitUpscale",
            "inputs": {
                "model": active_model_ref,
                "conditioning": ["33", 0],
                "latent": ["32", 0],
                "noise": ["35", 0],
                "sampler": ["10", 0],
                "sigmas": ["34", 0],
                "cfg": 1.0,
                "temporal_split_param": ["36", 0],
                "spatial_split_param": ["37", 0],
                "seam_polish": "auto",
                "color_match": True,
            },
        }
        graph["13"]["inputs"]["samples"] = ["38", 0]
        graph["14"]["inputs"]["samples"] = ["38", 0]
    return graph


def ensure_comfyui_server_running(require_2k_nodes: bool = False) -> None:
    """Checks if the local ComfyUI MiniMax H3 server is listening on 127.0.0.1:8193; if not,
    launches `/content/h3-lab/ComfyUI/main.py` on loopback and waits for `MiniMaxH3ImageToVideo`.
    """
    import requests

    required_nodes = ["MiniMaxH3ImageToVideo", "VHS_VideoCombine", "VAEDecodeAudio"]
    if require_2k_nodes:
        required_nodes.extend(["MinimaxH3LatentUpscaler3D", "MMH3SplitUpscale"])

    try:
        r = requests.get(f"{COMFY_URL}/system_stats", timeout=2)
        if r.ok:
            if require_2k_nodes:
                nodes = requests.get(f"{COMFY_URL}/object_info", timeout=10).json()
                for req_node in required_nodes:
                    if req_node not in nodes:
                        raise RuntimeError(f"Required ComfyUI 2K node '{req_node}' missing. Re-run setup-comfy.py.")
            return
    except RuntimeError:
        raise
    except Exception:
        pass

    if not (COMFY_DIR / "main.py").exists():
        raise RuntimeError(f"ComfyUI not found at {COMFY_DIR}. Run Cell 3 of MonsterStudio_Colab_G4.ipynb first.")
    H3_BASE.mkdir(parents=True, exist_ok=True)
    log_file = (H3_BASE / "comfy.log").open("a")
    proc = subprocess.Popen(
        [
            sys.executable,
            str(COMFY_DIR / "main.py"),
            "--listen",
            "127.0.0.1",
            "--port",
            str(COMFY_PORT),
            "--disable-auto-launch",
        ],
        cwd=str(COMFY_DIR),
        stdout=log_file,
        stderr=subprocess.STDOUT,
    )
    for _ in range(150):
        if proc.poll() is not None:
            tail = (H3_BASE / "comfy.log").read_text(errors="replace")[-4000:]
            raise RuntimeError(f"ComfyUI server exited prematurely:\n{tail}")
        try:
            if requests.get(f"{COMFY_URL}/system_stats", timeout=2).ok:
                nodes = requests.get(f"{COMFY_URL}/object_info", timeout=10).json()
                for req_node in required_nodes:
                    if req_node not in nodes:
                        raise RuntimeError(f"Required ComfyUI node '{req_node}' missing.")
                return
        except Exception:
            time.sleep(2)
    raise TimeoutError("ComfyUI MiniMax H3 server did not become ready within 300 seconds.")


def submit_minimax_h3_comfy_job(
    idle_split_png: Path,
    prompt_text: str,
    loop_lock: bool,
    seed: int,
    out_mp4: Path,
    profile: str | None = None,
    width: int | None = None,
    height: int | None = None,
    timeout_sec: int = 2400,
) -> Path:
    """Stages the reference split-screen PNG (`1344x768` or `2560x1440`) into `/content/h3-lab/ComfyUI/input/`,
    builds the single-stage (768P) or two-stage (768P -> 2K) `MiniMaxH3ImageToVideo` workflow graph,
    submits `POST /prompt`, and polls `GET /history/{prompt_id}`.
    """
    import requests

    if width is None or height is None:
        panel_w, panel_h, def_w, def_h = studio_resolution()
        if os.environ.get("MONSTER_STUDIO_LAYOUT") == "stacked":
            if three_view_enabled():
                raise ValueError("stacked layout requires two views")
            def_w, def_h = panel_w, panel_h * 2
        width = def_w if width is None else int(width)
        height = def_h if height is None else int(height)
    active_profile = profile or os.environ.get("H3_PROFILE", "full")

    ensure_comfyui_server_running(require_2k_nodes=(int(width) > 1344 or int(height) > 768))

    ref_name = f"h3ref_{uuid.uuid4().hex[:12]}.png"
    comfy_input_dir = COMFY_DIR / "input"
    if comfy_input_dir.exists():
        shutil.copy2(idle_split_png, comfy_input_dir / ref_name)
    else:
        with open(idle_split_png, "rb") as f:
            up_resp = requests.post(
                f"{COMFY_URL}/upload/image",
                files={"image": (ref_name, f, "image/png")},
                data={"overwrite": "true"},
                timeout=30,
            )
            up_resp.raise_for_status()
            ref_name = up_resp.json()["name"]

    job_tag = uuid.uuid4().hex[:10]
    graph = build_minimax_h3_comfy_graph(
        prompt_text=prompt_text,
        first_frame_name=ref_name,
        last_frame_name=ref_name if loop_lock else None,
        width=width,
        height=height,
        frames=124,
        steps=8,
        seed=seed,
        profile=active_profile,
        use_turbo_lora=True,
        filename_prefix=f"monster_h3/{job_tag}",
    )

    def _mutate_comfy_registry(updater) -> None:
        comfy_reg_path = os.environ.get("MONSTER_COMFY_PROMPT_REGISTRY")
        if not comfy_reg_path:
            return
        reg_p = Path(comfy_reg_path)
        reg_p.parent.mkdir(parents=True, exist_ok=True)
        existing_reg = json.loads(reg_p.read_text(encoding="utf-8")) if reg_p.is_file() else {"prompts": []}
        if not isinstance(existing_reg, dict):
            existing_reg = {"prompts": []}
        prompts_list = list(existing_reg.get("prompts") or [])
        updater(prompts_list)
        _atomic_write_json_file(
            reg_p,
            {
                "job_id": os.environ.get("MONSTER_ACTIVE_JOB_ID", ""),
                "prompts": prompts_list,
                "updated_unix": time.time(),
            },
        )

    client_id = f"monster-h3-{job_tag}"
    # P0 #7: Reliably register client_id + status="submitting" BEFORE POST /prompt (NEVER swallow write failures!).
    try:
        _mutate_comfy_registry(
            lambda plist: plist.append(
                {
                    "prompt_id": None,
                    "client_id": client_id,
                    "comfy_url": COMFY_URL,
                    "job_id": os.environ.get("MONSTER_ACTIVE_JOB_ID", ""),
                    "monster_id": os.environ.get("MONSTER_ACTIVE_MONSTER_ID", ""),
                    "status": "submitting",
                    "submitted_unix": time.time(),
                }
            )
        )
    except Exception as exc:
        raise RuntimeError(f"Failed to register ComfyUI prompt ownership before POST /prompt: {exc}") from exc

    try:
        resp = requests.post(
            f"{COMFY_URL}/prompt",
            json={"prompt": graph, "client_id": client_id},
            timeout=30,
        )
    except Exception:
        try:

            def _mark_uncertain(plist):
                for item in reversed(plist):
                    if isinstance(item, dict) and item.get("client_id") == client_id:
                        item["status"] = "submit_uncertain"
                        break

            _mutate_comfy_registry(_mark_uncertain)
        except Exception:
            pass
        raise

    if not resp.ok:
        try:

            def _mark_http_err(plist):
                for item in reversed(plist):
                    if isinstance(item, dict) and item.get("client_id") == client_id:
                        item["status"] = "failed"
                        break

            _mutate_comfy_registry(_mark_http_err)
        except Exception:
            pass
        raise RuntimeError(f"ComfyUI /prompt HTTP {resp.status_code}: {resp.text[:2000]}")
    resp_json = resp.json()
    if resp_json.get("node_errors") or "prompt_id" not in resp_json:
        try:

            def _mark_graph_err(plist):
                for item in reversed(plist):
                    if isinstance(item, dict) and item.get("client_id") == client_id:
                        item["status"] = "failed"
                        break

            _mutate_comfy_registry(_mark_graph_err)
        except Exception:
            pass
        raise RuntimeError(f"ComfyUI graph error: {json.dumps(resp_json, ensure_ascii=False)}")

    prompt_id = resp_json["prompt_id"]

    # Atomically bind prompt_id to the pre-registered client_id entry (never swallow write failures!).
    def _bind_prompt_id(plist):
        for item in reversed(plist):
            if isinstance(item, dict) and item.get("client_id") == client_id:
                item["prompt_id"] = prompt_id
                item["status"] = "running"
                item["prompt_bound_unix"] = time.time()
                return
        plist.append(
            {
                "prompt_id": prompt_id,
                "client_id": client_id,
                "comfy_url": COMFY_URL,
                "job_id": os.environ.get("MONSTER_ACTIVE_JOB_ID", ""),
                "monster_id": os.environ.get("MONSTER_ACTIVE_MONSTER_ID", ""),
                "status": "running",
                "submitted_unix": time.time(),
            }
        )

    _mutate_comfy_registry(_bind_prompt_id)
    print(
        f"[Stage 5 MiniMax H3] Submitted prompt_id={prompt_id} "
        f"({width}x{height}, 124 frames, 8-step Turbo, profile={active_profile}, loop_lock={loop_lock}, seed={seed})"
    )

    started = time.monotonic()
    video_info: dict[str, Any] | None = None
    try:
        while time.monotonic() - started < timeout_sec:
            hist_resp = requests.get(f"{COMFY_URL}/history/{prompt_id}", timeout=30)
            if hist_resp.ok:
                hist = hist_resp.json()
                res = hist.get(prompt_id)
                if res:
                    status_str = res.get("status", {}).get("status_str")
                    if status_str == "error":
                        msgs = res.get("status", {}).get("messages", [])
                        raise RuntimeError(
                            f"MiniMax H3 execution error: {json.dumps(msgs, ensure_ascii=False)[-2500:]}"
                        )
                    gifs = res.get("outputs", {}).get("15", {}).get("gifs", [])
                    video_info = next((x for x in gifs if str(x.get("filename", "")).endswith(".mp4")), None)
                    if video_info:
                        break
                    if res.get("status", {}).get("completed"):
                        raise RuntimeError("ComfyUI workflow completed without returning an MP4 output in node 15.")
            time.sleep(2.0)
        else:
            requests.post(f"{COMFY_URL}/interrupt", timeout=10)
            raise TimeoutError(f"MiniMax H3 generation timed out after {timeout_sec}s.")
    finally:
        comfy_reg_path = os.environ.get("MONSTER_COMFY_PROMPT_REGISTRY")
        if comfy_reg_path:
            try:
                reg_p = Path(comfy_reg_path)
                if reg_p.is_file():
                    existing_reg = json.loads(reg_p.read_text(encoding="utf-8"))
                    for item in existing_reg.get("prompts") or []:
                        if item.get("prompt_id") == prompt_id and item.get("status") == "running":
                            item["status"] = "completed" if video_info else "ended"
                            item["ended_unix"] = time.time()
                    reg_p.write_text(json.dumps(existing_reg, indent=2, ensure_ascii=False), encoding="utf-8")
            except Exception:
                pass

    src_mp4 = (COMFY_DIR / "output" / video_info.get("subfolder", "") / video_info["filename"]).resolve()
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_mp4, out_mp4)
    print(
        f"[Stage 5 MiniMax H3 Complete] Saved {out_mp4} "
        f"({out_mp4.stat().st_size / 1024:.1f} KB in {time.monotonic() - started:.1f}s)"
    )
    return out_mp4


def animate_monster_actions(
    monster_id: str,
    action_specs: list[str],
    max_retries: int = 3,
    base_seed: int = 424242,
    bake_glb_on_cloud: bool = True,
) -> list[str]:
    """Executes Phase B (Stages 5-6) for one or more actions (`<action_name>:<loop|once>`)."""
    monster_drive = DRIVE_ROOT / "monsters" / monster_id
    blend_path = monster_drive / "rigged_pruned.blend"
    ckpt_path = monster_drive / "dinov2_head.pt"
    meta_path = monster_drive / "studio_rig_meta.json"
    _, _, target_comp_w, target_comp_h = studio_resolution()
    target_3view = three_view_enabled()
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        calib = meta.get("calibration", {})
        comp_w = int(calib.get("composite_width", target_comp_w))
        comp_h = int(calib.get("composite_height", target_comp_h))
        calib_3view = int(calib.get("num_views", 3 if target_3view else 2)) == 3
        if (comp_w, comp_h) != (target_comp_w, target_comp_h) or calib_3view != target_3view:
            raise RuntimeError(
                f"Monster '{monster_id}' was trained at {comp_w}x{comp_h} (3view={calib_3view}), "
                f"but current worker resolution is {target_comp_w}x{target_comp_h} "
                f"(MONSTER_ENABLE_2K={'1' if resolution_2k_enabled() else '0'}, "
                f"MONSTER_ENABLE_3VIEW={'1' if target_3view else '0'}). "
                "Re-run train_monster_probe at the matching studio configuration before generating video."
            )
    else:
        comp_w, comp_h, calib_3view = target_comp_w, target_comp_h, target_3view
    idle_png = monster_drive / idle_split_filename(comp_w, comp_h, enable_3view=calib_3view)
    anim_out_dir = monster_drive / "animations"
    anim_out_dir.mkdir(parents=True, exist_ok=True)

    bpy_worker = Path(__file__).resolve().parent / "studio_bpy_worker.py"
    dino_worker = Path(__file__).resolve().parent / "dinov2_pose_trainer.py"
    py_bpy = resolve_bpy_python()
    completed_glbs: list[str] = []

    for spec in action_specs:
        parts = spec.split(":")
        action_name = parts[0].strip()
        loop_lock = (len(parts) < 2) or (parts[1].strip().lower() == "loop")
        prompt_text = build_split_screen_prompt(action_name.replace("_", " "), enable_3view=calib_3view)

        action_work = WORK_ROOT / "work" / monster_id / "actions" / action_name
        frames_dir = action_work / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        traj_json = action_work / "joints_3d_traj.json"

        gate_passed = False
        last_res: dict[str, Any] = {}
        for attempt in range(max_retries):
            seed = base_seed + attempt * 101
            mp4_path = action_work / f"raw_seed_{seed}.mp4"
            if not any(frames_dir.glob("*.jpg")):
                submit_minimax_h3_comfy_job(
                    idle_png, prompt_text, loop_lock, seed, mp4_path, width=comp_w, height=comp_h
                )
                if mp4_path.exists():
                    run_cmd(
                        [
                            "ffmpeg",
                            "-y",
                            "-i",
                            str(mp4_path),
                            "-q:v",
                            "2",
                            str(frames_dir / "frame_%04d.jpg"),
                        ]
                    )

            run_cmd(
                [
                    sys.executable,
                    str(dino_worker),
                    "--mode",
                    "triangulate_video",
                    "--ckpt_path",
                    str(ckpt_path),
                    "--video_frames_dir",
                    str(frames_dir),
                    "--out_json",
                    str(traj_json),
                ]
                + (
                    ["--contact_events", str(action_work / "contact_events.json")]
                    if (action_work / "contact_events.json").is_file()
                    else []
                )
            )
            with open(traj_json, "r", encoding="utf-8") as f:
                last_res = json.load(f)
            if last_res.get("gate_passed", False):
                assert_surface_contact_quality(last_res, action_name)
                gate_passed = True
                print(f"[Stage 5 Gate PASSED] Action '{action_name}' passed on seed {seed}!")
                break
            print(
                f"[Stage 5 Gate REJECTED] Split-screen desync detected "
                f"(v_diff={last_res.get('mean_epipolar_diff_px')}px, corr={last_res.get('vertical_trajectory_corr')}). "
                f"Retrying with next seed..."
            )
            for old_f in frames_dir.glob("*.jpg"):
                old_f.unlink()

        if not gate_passed:
            raise RuntimeError(
                f"[Stage 5 Gate FAILED] Action '{action_name}' failed vertical epipolar sync check after "
                f"{max_retries} attempts (last v_diff={last_res.get('mean_epipolar_diff_px')}px, "
                f"corr={last_res.get('vertical_trajectory_corr')}). Hard-stopping before IK bake per SOP §6.2."
            )

        free_comfyui_vram()
        if bake_glb_on_cloud:
            out_glb = anim_out_dir / f"{action_name}_animated.glb"
            bake_cmd = [
                py_bpy,
                str(bpy_worker),
                "--mode",
                "bake_ik",
                "--blend_path",
                str(blend_path),
                "--meta_path",
                str(monster_drive / "studio_rig_meta.json"),
                "--joints_json",
                str(traj_json),
                "--out_glb",
                str(out_glb),
            ]
            limits_path = monster_drive / "joint_limits.json"
            if limits_path.exists():
                bake_cmd.extend(["--limits_path", str(limits_path)])
            run_cmd(bake_cmd)
            completed_glbs.append(out_glb.name)
            print(f"[PHASE B COMPLETE] Exported animated 3D asset: {out_glb}")
    return completed_glbs


def main() -> None:
    parser = argparse.ArgumentParser(description="Colab G4 All-in-One Monster Studio Orchestrator")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_reg = sub.add_parser("register", help="Phase A: Register a new 3D monster (Stages 1-4)")
    p_reg.add_argument("--monster_id", required=True)
    p_reg.add_argument("--input_glb", required=True, type=Path)
    p_reg.add_argument("--num_synth", type=int, default=5000)
    p_reg.add_argument("--epochs", type=int, default=15)
    p_reg.add_argument("--skinning_mode", choices=["bone_heat", "skintokens"], default=None)

    p_re = sub.add_parser("reexam", help="Fast Stage 4 Re-Exam & Swing+Twist GLB Round-Trip (0 retraining)")
    p_re.add_argument("--monster_id", required=True)
    p_re.add_argument("--rerender_exam", action="store_true")

    p_anim = sub.add_parser("animate", help="Phase B: Generate & retarget new animations (Stages 5-6)")
    p_anim.add_argument("--monster_id", required=True)
    p_anim.add_argument("--actions", nargs="+", required=True, help="e.g. idle:loop walk:loop slash:once")
    p_anim.add_argument("--max_retries", type=int, default=3)
    p_anim.add_argument(
        "--bake_glb_on_cloud", type=int, default=1, help="1 to bake GLB on cloud, 0 for trajectory only"
    )

    args = parser.parse_args()
    if args.cmd == "register":
        register_new_monster(
            args.monster_id, args.input_glb, args.num_synth, args.epochs, skinning_mode=args.skinning_mode
        )
    elif args.cmd == "reexam":
        reexam_existing_monster(args.monster_id, args.rerender_exam)
    elif args.cmd == "animate":
        animate_monster_actions(
            args.monster_id,
            args.actions,
            args.max_retries,
            bake_glb_on_cloud=bool(args.bake_glb_on_cloud),
        )


if __name__ == "__main__":
    main()
