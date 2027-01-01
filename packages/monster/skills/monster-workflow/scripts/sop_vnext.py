#!/usr/bin/env python3
"""sop_vnext.py — Unified Monster vNext Local Production CLI with strict NPZ loading,
contact preservation, provenance binding, and clean `--out-json` on all subcommands.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
MONSTER_ROOT = SCRIPT_DIR.parents[2]
WORKER_DIR = MONSTER_ROOT / "worker"
for _p in (str(SCRIPT_DIR), str(MONSTER_ROOT), str(WORKER_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _resolve_bpy_python() -> str:
    from blender_runtime import resolve_bpy_python

    return resolve_bpy_python()


def _reexec_in_bpy(subcmd: str, sub_argv: list[str]) -> int:
    py_bpy = _resolve_bpy_python()
    clean_args = [a for a in sub_argv if a != "--in-process"]
    if clean_args and clean_args[0] == subcmd:
        clean_args = clean_args[1:]
    cmd = [py_bpy, str(Path(__file__).resolve()), subcmd, "--in-process", *clean_args]
    proc = subprocess.run(cmd, check=False)
    return int(proc.returncode)


def _write_json(out_json: str | None, payload: dict[str, Any]) -> None:
    if out_json:
        p = Path(out_json).resolve()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _quat_wxyz_to_axis_angle(quats: Any) -> Any:
    import numpy as np

    q = np.asarray(quats, dtype=np.float64)
    q = np.where(q[..., :1] < 0.0, -q, q)
    q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
    w = np.clip(q[..., 0], -1.0, 1.0)
    xyz = q[..., 1:]
    sin_half = np.linalg.norm(xyz, axis=-1)
    angle = 2.0 * np.arctan2(sin_half, np.maximum(w, 1e-12))
    scale = np.where(sin_half > 1e-6, angle / np.maximum(sin_half, 1e-12), 2.0)
    return (xyz * scale[..., None]).astype(np.float32)


def _cmd_skin(args: argparse.Namespace, sub_argv: list[str]) -> int:
    try:
        import bpy  # noqa: F401

        in_bpy = True
    except ImportError:
        in_bpy = False

    if not in_bpy and not args.in_process:
        return _reexec_in_bpy("skin", sub_argv)

    import bpy
    from vnext_skinning import (
        audit_rig_deformation_gate,
        bind_geodesic_vnext_in_blender,
        extract_per_bone_convex_hull_rig_data,
        is_prop_mesh_object,
        purify_skeleton_by_topology_spec,
    )

    in_path = Path(args.input_glb).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_blend = out_dir / "rig_vnext_geodesic.blend"
    out_npz = out_dir / "vnext_rig_data.npz"
    out_pads = out_dir / "contact_pads.json"
    out_report = Path(args.out_json).resolve() if args.out_json else (out_dir / "gate1_rig_report.json")

    bpy.ops.wm.read_factory_settings(use_empty=True)
    if in_path.suffix.lower() == ".blend":
        bpy.ops.wm.open_mainfile(filepath=str(in_path))
    else:
        bpy.ops.import_scene.gltf(filepath=str(in_path))

    all_meshes = [
        o
        for o in bpy.context.scene.objects
        if o.type == "MESH"
        and not o.name.startswith("glTF_")
        and not any(c.name == "glTF_not_exported" for c in o.users_collection)
        and len(o.data.vertices) > 0
    ]
    body_meshes = [o for o in all_meshes if not is_prop_mesh_object(o)]
    prop_meshes = [o for o in all_meshes if is_prop_mesh_object(o)]
    if not body_meshes:
        body_meshes = all_meshes
        prop_meshes = []

    arms = [o for o in bpy.context.scene.objects if o.type == "ARMATURE"]
    if not body_meshes or not arms:
        raise RuntimeError(f"Input asset missing character mesh or armature: {in_path}")
    arm = arms[0]
    primary_mesh = max(body_meshes, key=lambda o: len(o.data.vertices))

    purify_summary = purify_skeleton_by_topology_spec(
        arm,
        all_meshes,
        archetype=args.archetype,
        forward_axis=args.forward_axis,
        symmetrize_pairs=not args.no_symmetrize,
    )
    skin_summary = bind_geodesic_vnext_in_blender(
        all_meshes,
        arm,
        alpha=args.alpha,
        polish_alpha=args.polish_alpha,
        max_influences=args.top_k,
    )
    bpy.ops.wm.save_as_mainfile(filepath=str(out_blend), compress=False)
    out_preview_glb = None
    if getattr(args, "export_preview_glb", False):
        out_preview_glb = out_dir / "rig_preview.glb"
        bpy.ops.export_scene.gltf(
            filepath=str(out_preview_glb),
            export_format="GLB",
            export_animations=False,
            export_skins=True,
            export_all_influences=False,
            use_selection=False,
        )

    rig_dict, contact_pads = extract_per_bone_convex_hull_rig_data(
        primary_mesh,
        arm,
        semantics=purify_summary.get("semantics"),
        archetype=args.archetype,
        forward_axis=args.forward_axis,
        extra_body_meshes=body_meshes,
        out_npz=out_npz,
        out_pads_json=out_pads,
    )
    pad_quads = {k: str(v.get("quadrant", "")) for k, v in contact_pads.items()}
    gate1 = audit_rig_deformation_gate(
        primary_mesh,
        arm,
        archetype=args.archetype,
        extra_body_meshes=body_meshes,
        prop_meshes=prop_meshes,
        contact_pad_quadrants=pad_quads,
        reconstruction_errors=purify_summary.get("reconstruction_errors"),
    )

    payload = {
        "schema": "monster-vnext-gate1-report-v2",
        "stage": "vnext_stage1_skin_and_rig",
        "archetype": args.archetype,
        "forward_axis": args.forward_axis,
        "out_blend": str(out_blend),
        "out_rig_npz": str(out_npz),
        "out_contact_pads": str(out_pads),
        "out_preview_glb": str(out_preview_glb) if out_preview_glb else None,
        "purify": {
            "kept_bones": len(purify_summary["kept_bones"]),
            "forward_y_sign": purify_summary.get("forward_y_sign"),
            "protected_prop_bones": purify_summary.get("protected_prop_bones", []),
            "removed_parasitic_bones": purify_summary["removed_parasitic_bones"],
            "removed_duplicate_bones": purify_summary.get("removed_duplicate_bones", []),
            "removed_zero_length_bones": purify_summary.get("removed_zero_length_bones", []),
            "reconstructed_front_limbs": purify_summary.get("reconstructed_front_limbs", []),
            "reconstruction_errors": purify_summary.get("reconstruction_errors", []),
            "snapped_underground_joints": len(purify_summary["snapped_underground_joints"]),
            "symmetrized_limb_pairs": purify_summary["symmetrized_limb_pairs"],
        },
        "skinning": skin_summary,
        "convex_hull_guard": {
            "floor_guard_verts": int(len(rig_dict["floor_guard_verts"])),
            "collision_pairs": int(len(rig_dict["col_pairs"])),
            "contact_pads": list(contact_pads.keys()),
            "contact_pad_quadrants": pad_quads,
            "contact_pad_min_z_rel_h": {k: v.get("rest_min_z_rel_h") for k, v in contact_pads.items()},
        },
        "gate1_deformation_audit": gate1,
        "passed": bool(gate1.get("passed", False)),
    }
    out_report.parent.mkdir(parents=True, exist_ok=True)
    out_report.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if payload["passed"] else 2


def _cmd_solve(args: argparse.Namespace) -> int:
    import numpy as np
    import torch
    from vnext_glb_delivery import compute_bone_names_sha256, compute_file_sha256
    from vnext_motion_solver import (
        DifferentiableRig,
        compute_motion_metrics,
        export_hemisphere_continuous_motion_npz,
        load_npz_strict,
        solve_spatiotemporal_trajectory,
    )
    from vnext_retargeting import (
        build_procedural_biped_run,
        build_procedural_biped_walk,
        build_procedural_pounce_slash,
        build_procedural_quadruped_trot,
    )

    rig_sha = compute_file_sha256(args.rig_npz)
    pads_sha = (
        compute_file_sha256(args.contact_pads) if args.contact_pads and Path(args.contact_pads).is_file() else None
    )
    rig = DifferentiableRig(args.rig_npz, args.contact_pads, device=args.device)
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    is_loop = bool(args.loop)
    fps = float(args.fps) if args.fps is not None else 24.0
    stride_vec = None
    if args.prior == "trot":
        obs_root, obs_omega, contacts, stride_vec = build_procedural_quadruped_trot(rig, T=args.frames)
        is_loop = True
    elif args.prior == "pounce":
        obs_root, obs_omega, contacts = build_procedural_pounce_slash(rig, T=args.frames)
        is_loop = False
    elif args.prior == "biped_walk":
        obs_root, obs_omega, contacts, stride_vec = build_procedural_biped_walk(rig, T=args.frames)
        is_loop = True
    elif args.prior == "biped_run":
        obs_root, obs_omega, contacts, stride_vec = build_procedural_biped_run(rig, T=args.frames)
        is_loop = True
    elif args.input_npz:
        raw = load_npz_strict(args.input_npz, required_keys=("root_pos",))
        if "bone_names" in raw:
            in_bones = [str(b) for b in raw["bone_names"]]
            if in_bones != rig.bone_names:
                raise ValueError(
                    f"Input NPZ bone_names do not match rig bone order ({len(in_bones)} vs {len(rig.bone_names)})"
                )
        if args.fps is None and "fps" in raw:
            fps = float(np.asarray(raw["fps"]).ravel()[0])
        obs_root = torch.tensor(raw["root_pos"], dtype=torch.float32)
        if "joint_omega" in raw:
            obs_omega = torch.tensor(raw["joint_omega"], dtype=torch.float32)
        elif "local_quats" in raw:
            obs_omega = torch.tensor(_quat_wxyz_to_axis_angle(raw["local_quats"]), dtype=torch.float32)
        else:
            raise KeyError(f"Input NPZ missing both 'joint_omega' and 'local_quats': {args.input_npz}")
        if obs_omega.shape[0] != obs_root.shape[0] or obs_omega.shape[1] != rig.n_bones:
            raise ValueError(
                f"Shape mismatch: root_pos={tuple(obs_root.shape)}, joint_omega={tuple(obs_omega.shape)}, n_bones={rig.n_bones}"
            )

        contacts = None
        if "contacts" in raw:
            c_raw = np.asarray(raw["contacts"], dtype=np.float32)
            if "pad_names" in raw and len(rig.contact_names) > 0:
                in_pads = {str(n): idx for idx, n in enumerate(raw["pad_names"])}
                aligned = np.zeros((c_raw.shape[0], len(rig.contact_names)), dtype=np.float32)
                for ci, cname in enumerate(rig.contact_names):
                    if cname in in_pads and in_pads[cname] < c_raw.shape[1]:
                        aligned[:, ci] = c_raw[:, in_pads[cname]]
                contacts = torch.tensor(aligned, dtype=torch.float32)
            elif c_raw.shape[1] == len(rig.contact_names):
                contacts = torch.tensor(c_raw, dtype=torch.float32)

        if "stride_vec" in raw:
            stride_vec = torch.tensor(raw["stride_vec"], dtype=torch.float32)
        if "is_loop" in raw and not args.loop:
            is_loop = bool(int(np.asarray(raw["is_loop"]).ravel()[0]))
        if is_loop and obs_omega.shape[0] >= 3:
            if float(torch.norm(obs_omega[-1] - obs_omega[0]).item()) < 1e-4:
                obs_omega = obs_omega[:-1]
                if stride_vec is None:
                    stride_vec = obs_root[-1] - obs_root[0]
                obs_root = obs_root[:-1]
                if contacts is not None and contacts.shape[0] == obs_omega.shape[0] + 1:
                    contacts = contacts[:-1]
    else:
        raise ValueError("Provide --prior {trot,pounce,biped_walk,biped_run} or --input-npz")

    r_opt, w_opt, elapsed, final_loss = solve_spatiotemporal_trajectory(
        rig,
        obs_root,
        obs_omega,
        contacts,
        is_loop=is_loop,
        root_motion_stride=stride_vec,
        n_harmonics=args.harmonics,
        n_adam_steps=args.adam_steps,
        n_lbfgs_steps=args.lbfgs_steps,
    )
    metrics = compute_motion_metrics(
        rig, r_opt, w_opt, contacts, fps=fps, is_loop=is_loop, root_motion_stride=stride_vec
    )
    metrics["solve_sec"] = elapsed
    metrics["final_loss"] = round(final_loss, 4)

    meta = {
        "archetype": rig.archetype,
        "action_name": args.action_name,
        "rig_npz_sha256": rig_sha,
        "contact_pads_sha256": pads_sha,
        "bone_names_sha256": compute_bone_names_sha256(rig.bone_names),
        "fps": fps,
        "is_loop": is_loop,
        "frames": int(r_opt.shape[0] + (1 if is_loop else 0)),
    }
    out_npz = out_dir / f"{args.action_name}.npz"
    export_hemisphere_continuous_motion_npz(
        out_npz,
        rig.bone_names,
        r_opt,
        w_opt,
        fps=fps,
        is_loop=is_loop,
        root_motion_stride=stride_vec,
        contacts=contacts,
        pad_names=rig.contact_names if contacts is not None else None,
        metadata=meta,
    )
    motion_sha = compute_file_sha256(out_npz)
    provenance = {
        **meta,
        "motion_npz_sha256": motion_sha,
    }
    report: dict[str, Any] = {
        "stage": "vnext_stage2_solve",
        "archetype": rig.archetype,
        "action_name": args.action_name,
        "fps": fps,
        "is_loop": is_loop,
        "out_motion_npz": str(out_npz),
        "provenance": provenance,
        "metrics": metrics,
    }
    if args.also_in_place and stride_vec is not None:
        T = r_opt.shape[0]
        t_frac = torch.linspace(0.0, 1.0, T + 1, device=r_opt.device)[:-1].unsqueeze(-1)
        r_inplace = r_opt - t_frac * stride_vec.to(r_opt.device).unsqueeze(0)
        in_place_npz = out_dir / f"{args.action_name}_in_place.npz"
        export_hemisphere_continuous_motion_npz(
            in_place_npz,
            rig.bone_names,
            r_inplace,
            w_opt,
            fps=fps,
            is_loop=is_loop,
            root_motion_stride=None,
            contacts=contacts,
            pad_names=rig.contact_names if contacts is not None else None,
            metadata={**meta, "root_motion_mode": "in_place"},
        )
        report["out_in_place_npz"] = str(in_place_npz)

    _write_json(args.out_json, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def _cmd_retarget(args: argparse.Namespace) -> int:
    from vnext_glb_delivery import compute_bone_names_sha256, compute_file_sha256
    from vnext_motion_solver import DifferentiableRig, export_hemisphere_continuous_motion_npz
    from vnext_retargeting import create_generic_canine_gallop_clip, retarget_normalized_clip_to_rig

    rig_sha = compute_file_sha256(args.rig_npz)
    pads_sha = (
        compute_file_sha256(args.contact_pads) if args.contact_pads and Path(args.contact_pads).is_file() else None
    )
    rig = DifferentiableRig(args.rig_npz, args.contact_pads, device=args.device)
    if args.clip_json:
        ext_clip = json.loads(Path(args.clip_json).read_text(encoding="utf-8"))
    else:
        ext_clip = create_generic_canine_gallop_clip(T=args.frames, fps=args.fps)

    fps = float(ext_clip.get("fps", args.fps))
    is_loop = bool(ext_clip.get("is_loop", True))
    rp, jo, stride_vec, contacts, metrics = retarget_normalized_clip_to_rig(
        rig,
        ext_clip,
        n_harmonics=args.harmonics,
        n_adam_steps=args.adam_steps,
        n_lbfgs_steps=args.lbfgs_steps,
    )
    meta = {
        "archetype": rig.archetype,
        "action_name": args.action_name,
        "rig_npz_sha256": rig_sha,
        "contact_pads_sha256": pads_sha,
        "bone_names_sha256": compute_bone_names_sha256(rig.bone_names),
        "fps": fps,
        "is_loop": is_loop,
        "frames": int(rp.shape[0] + (1 if is_loop else 0)),
    }
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_npz = out_dir / f"{args.action_name}.npz"
    export_hemisphere_continuous_motion_npz(
        out_npz,
        rig.bone_names,
        rp,
        jo,
        fps=fps,
        is_loop=is_loop,
        root_motion_stride=stride_vec,
        contacts=contacts if contacts.shape[1] > 0 else None,
        pad_names=rig.contact_names if contacts.shape[1] > 0 else None,
        metadata=meta,
    )
    report = {
        "stage": "vnext_track_a_retarget",
        "archetype": rig.archetype,
        "action_name": args.action_name,
        "out_motion_npz": str(out_npz),
        "provenance": {**meta, "motion_npz_sha256": compute_file_sha256(out_npz)},
        "metrics": metrics,
    }
    _write_json(args.out_json, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def _cmd_video_recon(args: argparse.Namespace) -> int:
    from vnext_motion_solver import DifferentiableRig
    from vnext_zero_train_video import solve_zero_train_video_to_motion

    if len(args.camera_json) != len(args.video_path):
        raise ValueError("--camera-json and --video-path must be provided the same number of times")

    rig = DifferentiableRig(args.rig_npz, args.contact_pads, device=args.device)
    view_specs = [{"camera": cam, "video_path": vid} for cam, vid in zip(args.camera_json, args.video_path)]
    out_npz = Path(args.out_npz).resolve()
    _, _, report = solve_zero_train_video_to_motion(
        rig,
        args.proxy_npz,
        view_specs,
        stage1_adam_steps=args.stage1_steps,
        stage2_adam_steps=args.stage2_steps,
        lbfgs_steps=args.lbfgs_steps,
        out_motion_npz=out_npz,
    )
    report["out_motion_npz"] = str(out_npz)
    _write_json(args.out_json, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def _cmd_bake_glb(args: argparse.Namespace, sub_argv: list[str]) -> int:
    try:
        import bpy  # noqa: F401

        in_bpy = True
    except ImportError:
        in_bpy = False

    if not in_bpy and not args.in_process:
        return _reexec_in_bpy("bake-glb", sub_argv)

    from vnext_glb_delivery import bake_clean_vnext_glb

    result = bake_clean_vnext_glb(
        args.rig_blend,
        args.motion_npz,
        args.out_glb,
        action_name=args.action_name,
    )
    _write_json(args.out_json, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def _cmd_audit_glb(args: argparse.Namespace, sub_argv: list[str]) -> int:
    from vnext_glb_delivery import (
        evaluate_10_production_gates,
        inspect_glb_binary_channels,
        verify_reimported_glb,
    )

    binary = inspect_glb_binary_channels(args.glb_path)
    if not args.full_roundtrip:
        passed = (
            binary["animations_count"] >= 1
            and binary["non_root_translation_channels"] == 0
            and binary["scale_channels"] == 0
        )
        out = {"mode": "binary_channel_hygiene", "passed": passed, "binary_channels": binary}
        _write_json(args.out_json, out)
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0 if passed else 2

    try:
        import bpy  # noqa: F401

        in_bpy = True
    except ImportError:
        in_bpy = False

    if not in_bpy and not args.in_process:
        return _reexec_in_bpy("audit-glb", sub_argv)

    solver_metrics = (
        json.loads(Path(args.solver_metrics_json).read_text(encoding="utf-8")) if args.solver_metrics_json else None
    )
    # Honor embedded motion contract (`is_loop` / `archetype`) when CLI omits them
    emb = binary.get("embedded_provenance") if isinstance(binary.get("embedded_provenance"), dict) else {}
    effective_loop = bool(args.loop) or bool(emb.get("is_loop", False))
    effective_arch = args.archetype or emb.get("archetype")

    roundtrip = verify_reimported_glb(
        args.glb_path,
        is_loop=effective_loop,
        z_floor=args.z_floor,
        root_motion_mode=args.root_motion_mode,
    )
    gates = evaluate_10_production_gates(
        roundtrip,
        solver_rec=solver_metrics,
        is_loop=effective_loop,
        root_motion_mode=args.root_motion_mode,
        archetype=effective_arch,
    )
    payload: dict[str, Any] = {
        "schema": gates["schema"],
        "mode": "full_10_gate_production_audit",
        "glb_path": str(Path(args.glb_path).resolve()),
        "glb_sha256": roundtrip.get("glb_sha256"),
        "root_motion_mode": args.root_motion_mode,
        "binary_channels": roundtrip.get("binary_channels"),
        "solver_evidence_present": gates["solver_evidence_present"],
        "contact_pad_coverage": gates["contact_pad_coverage"],
        "roundtrip": roundtrip,
        "gates": gates,
    }
    _write_json(args.out_json, payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if gates["all_passed"] else 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="monster_sop.py vnext", description=__doc__)
    sub = parser.add_subparsers(dest="subcmd", required=True)

    p_skin = sub.add_parser("skin", help="Stage 1 purify + geodesic Laplacian skin + prop protection + Gate 1 audit")
    p_skin.add_argument("input_glb")
    p_skin.add_argument("--out-dir", required=True)
    p_skin.add_argument("--archetype", default="quadruped")
    p_skin.add_argument("--forward-axis", default="auto", choices=("auto", "+Y", "-Y"))
    p_skin.add_argument("--top-k", type=int, default=4)
    p_skin.add_argument("--alpha", type=float, default=14.0)
    p_skin.add_argument("--polish-alpha", type=float, default=4.0)
    p_skin.add_argument("--no-symmetrize", action="store_true")
    p_skin.add_argument("--export-preview-glb", action="store_true")
    p_skin.add_argument("--out-json", default=None)
    p_skin.add_argument("--in-process", action="store_true")

    p_solve = sub.add_parser("solve", help="Stage 2 differentiable spatio-temporal motion solve")
    p_solve.add_argument("--rig-npz", required=True)
    p_solve.add_argument("--contact-pads", default=None)
    p_solve.add_argument("--prior", choices=("trot", "pounce", "biped_walk", "biped_run"), default=None)
    p_solve.add_argument("--input-npz", default=None)
    p_solve.add_argument("--action-name", default="trot_loop")
    p_solve.add_argument("--frames", type=int, default=48)
    p_solve.add_argument("--fps", type=float, default=None)
    p_solve.add_argument("--loop", action="store_true")
    p_solve.add_argument("--also-in-place", action="store_true")
    p_solve.add_argument("--harmonics", type=int, default=7)
    p_solve.add_argument("--adam-steps", type=int, default=260)
    p_solve.add_argument("--lbfgs-steps", type=int, default=45)
    p_solve.add_argument("--device", default="cpu")
    p_solve.add_argument("--out-dir", required=True)
    p_solve.add_argument("--out-json", default=None)

    p_ret = sub.add_parser("retarget", help="Track A topology-aware cross-morphology 3D retargeting")
    p_ret.add_argument("--rig-npz", required=True)
    p_ret.add_argument("--contact-pads", default=None)
    p_ret.add_argument("--clip-json", default=None)
    p_ret.add_argument("--action-name", default="retarget_gallop_loop")
    p_ret.add_argument("--frames", type=int, default=36)
    p_ret.add_argument("--fps", type=float, default=24.0)
    p_ret.add_argument("--harmonics", type=int, default=6)
    p_ret.add_argument("--adam-steps", type=int, default=260)
    p_ret.add_argument("--lbfgs-steps", type=int, default=45)
    p_ret.add_argument("--device", default="cpu")
    p_ret.add_argument("--out-dir", required=True)
    p_ret.add_argument("--out-json", default=None)

    p_vid = sub.add_parser("video-recon", help="Track B Zero-Train Analysis-by-Synthesis 3D video motion recovery")
    p_vid.add_argument("--rig-npz", required=True)
    p_vid.add_argument("--contact-pads", default=None)
    p_vid.add_argument("--proxy-npz", required=True)
    p_vid.add_argument("--camera-json", action="append", required=True)
    p_vid.add_argument("--video-path", action="append", required=True)
    p_vid.add_argument("--out-npz", required=True)
    p_vid.add_argument("--out-json", default=None)
    p_vid.add_argument("--stage1-steps", type=int, default=220)
    p_vid.add_argument("--stage2-steps", type=int, default=140)
    p_vid.add_argument("--lbfgs-steps", type=int, default=45)
    p_vid.add_argument("--device", default="cpu")

    p_bake = sub.add_parser("bake-glb", help="Stage 3 clean engine-grade GLB bake + binary TRS sanitizer")
    p_bake.add_argument("--rig-blend", required=True)
    p_bake.add_argument("--motion-npz", required=True)
    p_bake.add_argument("--out-glb", required=True)
    p_bake.add_argument("--action-name", default="monster_action")
    p_bake.add_argument("--out-json", default=None)
    p_bake.add_argument("--in-process", action="store_true")

    p_aud = sub.add_parser("audit-glb", help="Stage 4 binary glTF hygiene check & multi-mesh 10-gate roundtrip audit")
    p_aud.add_argument("glb_path")
    p_aud.add_argument("--full-roundtrip", action="store_true")
    p_aud.add_argument("--loop", action="store_true")
    p_aud.add_argument("--root-motion-mode", choices=("root_motion", "in_place"), default="root_motion")
    p_aud.add_argument("--z-floor", type=float, default=None)
    p_aud.add_argument("--archetype", default=None)
    p_aud.add_argument("--solver-metrics-json", default=None)
    p_aud.add_argument("--out-json", default=None)
    p_aud.add_argument("--in-process", action="store_true")

    return parser


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    args = parser.parse_args(raw_argv)
    if args.subcmd == "skin":
        return _cmd_skin(args, raw_argv)
    if args.subcmd == "solve":
        return _cmd_solve(args)
    if args.subcmd == "retarget":
        return _cmd_retarget(args)
    if args.subcmd == "video-recon":
        return _cmd_video_recon(args)
    if args.subcmd == "bake-glb":
        return _cmd_bake_glb(args, raw_argv)
    if args.subcmd == "audit-glb":
        return _cmd_audit_glb(args, raw_argv)
    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
