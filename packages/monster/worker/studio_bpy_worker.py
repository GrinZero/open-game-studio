#!/usr/bin/env python3
"""studio_bpy_worker.py — Headless Blender 5.2 (bpy) Worker for Colab G4 & Local Monster Studio.

Bridges VAST-AI SkinTokens output (.glb) with:
  0. [Pre-Stage 1] `sanitize_input_mesh_for_skintokens` (`--mode sanitize_input`):
     Automatically joins split sub-meshes, applies all unapplied Object Transforms (`Ctrl+A`),
     removes loose vertices/degenerate faces, recalculates outward-consistent face normals,
     and centers the mesh on the ground plane (`X=0, Y=0, Z_min=0`) before feeding to SkinTokens!
  1. [Stage 1] 4-Candidate Geometric Audit (multi-ray parity + surface-distance containment check,
     4-quadrant limb extremity coverage supporting raised front claws, left-right symmetry check,
     and Air-Bridging Chord Repair), Finger-Weight Merging & Pruning, and Bone Classification.
  2. [Stage 2] Dual-Orthographic Camera Studio (`1344x768` or 2K `2560x1440` split-screen)
     synthesizing 5,000 stratified decoupled poses (40% synergistic, 30% decoupled, 15% anti-phase/extreme,
     15% cross-midline self-occlusion; 50% crisp static + 50% inter-frame shutter blur) with an automatic
     Pose Coverage & Decoupling Rank Audit Gate.
  3. [Stage 4] Procedural Constrained Random Continuous Animation Synthesizer (96 frames @ 24 FPS)
     using sparse keyframes + Blender native `AUTO_CLAMPED` Bezier spline interpolation.
  4. [Stage 6] Two-Stage Swing + Child-Plane Twist Quaternion IK Retargeter (`bake_3d_joints_to_animated_glb`):
     - Resets pose to Rest Pose at each frame to eliminate multi-frame holonomy twist accumulation;
     - Uses child-bone hinge plane normals (`d_parent x d_child`) to recover exact axial Twist on
       multi-segment limbs (hind legs, knees, ankles, forearms).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import sys
from pathlib import Path
from typing import Any

_dependency_dir = os.environ.get("MONSTER_BLENDER_DEPS")
if _dependency_dir:
    sys.path.append(_dependency_dir)
else:
    _local_deps = (
        Path(__file__).resolve().parents[1]
        / ".venv"
        / "lib"
        / f"python{sys.version_info.major}.{sys.version_info.minor}"
        / "site-packages"
    )
    if _local_deps.is_dir():
        sys.path.append(str(_local_deps))

from bone_taxonomy import (  # noqa: E402
    ARCHETYPE_SPECS,
    BONE_TAXONOMY_SCHEMA,
    DEFAULT_SYNTH_SAMPLES,
    G1_SYNC_VIEWS,
    G1_VIEWS,
    apply_joint_limits_profile,
    audit_boundary_exploration_coverage,
    audit_pose_dataset_coverage,
    build_bounded_local_euler_rotation,
    canonicalize_rig_bone_names_in_blender,
    clamp_local_delta_euler,
    classify_rig_bones,
    effective_sampling_limits_for_bone,
    probe_rig_joint_limits,
    reconstruct_frames_with_kind_solvers,
    resolve_joint_limits_profile_from_paths,
    sample_root_translation_offset,
    sample_stratified_pose_euler_dict,
    select_g2_boundary_regime,
    select_pose_sampling_regime,
    solve_bone_rotation_by_kind,
    synthesize_archetype_pose_eulers,
    validate_canonical_rig_bone_names,
)
from pose_features import (  # noqa: E402
    DATASET_SCHEMA,
    bone_motion_blur_speed_factor,
    compute_mesh_edge_stretch_metric,
    dataset_signature,
    dense_grid_shape,
    dense_surface_enabled,
    export_npz_labels_enabled,
    features_enabled,
    fold_digits_enabled,
    idle_split_filename,
    keypoint_mode,
    lbs_deform_vertices_numpy,
    pipeline_feature_flags,
    rasterize_ortho_dense_rest_map_numpy,
    rig_contract_v3_enabled,
    studio_resolution,
    studio_view_order,
    three_view_enabled,
    visibility_mode,
)

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import numpy as np  # noqa: E402

try:
    import bpy
    from mathutils import Euler, Matrix, Quaternion, Vector
    from mathutils.bvhtree import BVHTree

    HAS_BPY = True
except ImportError:
    bpy = None  # type: ignore
    Euler = Matrix = Quaternion = Vector = BVHTree = Any  # type: ignore
    HAS_BPY = False


def require_bpy() -> None:
    if not HAS_BPY:
        raise RuntimeError(
            "studio_bpy_worker.py requires `bpy==5.2.3` for 3D scene operations "
            "(e.g. `/content/monster-bpy/venv/bin/python` on Colab G4 or local Blender Python)."
        )


# ==============================================================================
# 0. Pre-Stage 1: Automatic Input Mesh Sanitizer & Orientation Normalizer
# ==============================================================================


def clear_scene() -> None:
    """Resets the Blender scene to a clean empty state."""
    require_bpy()
    bpy.ops.wm.read_factory_settings(use_empty=True)


def sanitize_input_mesh_for_skintokens(
    input_glb_path: str,
    out_glb_path: str,
    yaw_deg: float = 0.0,
    orientation_contract_path: str | None = None,
) -> dict[str, Any]:
    """Prepares a raw or decimated proxy 3D mesh for SkinTokens preserving user orientation."""
    clear_scene()
    bpy.ops.import_scene.gltf(filepath=str(input_glb_path))
    mesh_objs = [o for o in bpy.data.objects if o.type == "MESH"]
    if not mesh_objs:
        raise ValueError(f"No MESH objects found in {input_glb_path}")

    # glTF placement/axis/unit transforms commonly live on parent empties.
    # Detaching and deleting those nodes must not discard the visible world mesh.
    mesh_worlds = {obj: obj.matrix_world.copy() for obj in mesh_objs}
    for obj in mesh_objs:
        obj.parent = None
    for obj in list(bpy.data.objects):
        if obj.type != "MESH":
            bpy.data.objects.remove(obj, do_unlink=True)

    bpy.ops.object.select_all(action="DESELECT")
    for m in mesh_objs:
        m.matrix_world = mesh_worlds[m]
        m.select_set(True)
    bpy.context.view_layer.objects.active = mesh_objs[0]
    if len(mesh_objs) > 1:
        bpy.ops.object.join()
    mesh_obj = bpy.context.view_layer.objects.active

    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.delete_loose(use_verts=True, use_edges=True, use_faces=False)
    bpy.ops.mesh.remove_doubles(threshold=1e-4)
    bpy.ops.mesh.normals_make_consistent(inside=False)
    bpy.ops.object.mode_set(mode="OBJECT")

    from skeleton_postprocess import find_facing

    mesh_obj.data.calc_loop_triangles()
    verts = np.array([[v.co.x, v.co.y, v.co.z] for v in mesh_obj.data.vertices], dtype=np.float64)
    tris = np.array(
        [[int(lt.vertices[0]), int(lt.vertices[1]), int(lt.vertices[2])] for lt in mesh_obj.data.loop_triangles],
        dtype=np.int32,
    )
    auto_yaw_deg = 0.0
    automatic_facing_applied = False
    if abs(float(yaw_deg)) > 1e-6:
        applied_yaw = float(yaw_deg)
    else:
        facing = find_facing(verts, triangles=tris)
        if float(facing.get("symmetry", 0.0)) >= 0.80:
            auto_yaw_deg = float(facing.get("yaw_to_minus_y_deg", 0.0))
            automatic_facing_applied = True
        applied_yaw = auto_yaw_deg
    if abs(applied_yaw) > 1e-6:
        mesh_obj.rotation_mode = "XYZ"
        mesh_obj.rotation_euler = (0.0, 0.0, math.radians(applied_yaw))
        bpy.ops.object.transform_apply(location=False, rotation=True, scale=False)
        verts = np.array([[v.co.x, v.co.y, v.co.z] for v in mesh_obj.data.vertices], dtype=np.float64)

    bmin = verts.min(axis=0)
    bmax = verts.max(axis=0)
    cx = 0.5 * (bmin[0] + bmax[0])
    cy = 0.5 * (bmin[1] + bmax[1])
    z0 = bmin[2]
    for v in mesh_obj.data.vertices:
        v.co.x -= cx
        v.co.y -= cy
        v.co.z -= z0
    mesh_obj.data.update()

    Path(out_glb_path).parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.gltf(filepath=str(out_glb_path), export_format="GLB")
    report = {
        "input_glb": str(input_glb_path),
        "sanitized_glb": str(out_glb_path),
        "num_vertices": len(mesh_obj.data.vertices),
        "num_faces": len(mesh_obj.data.polygons),
        "bbox_extent_xyz": [round(float(x), 4) for x in (bmax - bmin)],
        "yaw_applied_deg": float(applied_yaw),
        "auto_yaw_applied_deg": float(auto_yaw_deg),
        "automatic_facing_applied": bool(automatic_facing_applied),
    }
    print(f"[Mesh Sanitizer] Prepared clean mesh for SkinTokens: {report}")
    return report


# ==============================================================================
# 1. Stage 1: Candidate Geometric Audit, Air-Chord Repair & Bone Classifier
# ==============================================================================


def ensure_mesh_has_visible_material(mesh_obj: Any) -> None:
    """Assigns a high-contrast studio clay PBR material if the imported mesh lacks materials."""
    if mesh_obj.data.materials and any(m is not None for m in mesh_obj.data.materials):
        return
    mat = bpy.data.materials.get("MonsterStudioClay") or bpy.data.materials.new(name="MonsterStudioClay")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (0.72, 0.68, 0.62, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.55
    mesh_obj.data.materials.append(mat)


def load_glb_and_find_rig(glb_path: str, fps: float | None = None) -> tuple[Any, Any]:
    """Imports a .glb file, removes `glTF_not_exported` empties, and returns (mesh_obj, armature_obj)."""
    clear_scene()
    if fps is not None:
        from video_timing import set_scene_fps

        set_scene_fps(bpy.context.scene, fps)
    bpy.ops.import_scene.gltf(filepath=str(glb_path))
    mesh_objs = [o for o in bpy.data.objects if o.type == "MESH"]
    arm_objs = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    if not mesh_objs or not arm_objs:
        raise ValueError(f"GLB {glb_path} missing MESH or ARMATURE object.")
    bpy.ops.object.select_all(action="DESELECT")
    for m in mesh_objs:
        m.select_set(True)
    bpy.context.view_layer.objects.active = mesh_objs[0]
    if len(mesh_objs) > 1:
        bpy.ops.object.join()
    active_mesh = bpy.context.view_layer.objects.active
    ensure_mesh_has_visible_material(active_mesh)
    return active_mesh, arm_objs[0]


def is_point_inside_or_near_mesh(bvh: Any, pt_local: Any, surface_tol: float) -> bool:
    """Robustly tests whether a point is inside the mesh or within `surface_tol` of thin structures."""
    location, normal, _, dist = bvh.find_nearest(pt_local)
    if location is None:
        return False
    if dist is not None and float(dist) <= surface_tol:
        return True
    if normal is not None and (pt_local - location).dot(normal) <= 0.0:
        return True
    inside_votes = 0
    for axis_dir in (
        Vector((1.0, 0.0, 0.0)),
        Vector((-1.0, 0.0, 0.0)),
        Vector((0.0, 1.0, 0.0)),
        Vector((0.0, -1.0, 0.0)),
        Vector((0.0, 0.0, 1.0)),
        Vector((0.0, 0.0, -1.0)),
    ):
        hit_loc, hit_norm, _, _ = bvh.ray_cast(pt_local, axis_dir)
        if hit_loc is not None and hit_norm is not None and axis_dir.dot(hit_norm) > 0.0:
            inside_votes += 1
    return inside_votes >= 3


def score_candidate_rig(glb_path: str) -> dict[str, Any]:
    """Evaluates a SkinTokens candidate .glb on 4 geometric criteria."""
    mesh_obj, arm_obj = load_glb_and_find_rig(glb_path)
    bpy.context.view_layer.update()

    depsgraph = bpy.context.evaluated_depsgraph_get()
    bvh = BVHTree.FromObject(mesh_obj, depsgraph)
    mw_arm = arm_obj.matrix_world
    mw_mesh_inv = mesh_obj.matrix_world.inverted()

    verts_w = [mesh_obj.matrix_world @ v.co for v in mesh_obj.data.vertices]
    zs = np.array([v.z for v in verts_w])
    xs = np.array([v.x for v in verts_w])
    ys = np.array([v.y for v in verts_w])
    z_min, z_max = float(zs.min()), float(zs.max())
    height = max(1e-4, z_max - z_min)
    surface_tol = 0.028 * height

    bones = arm_obj.data.bones
    if len(bones) < 6:
        return {"path": str(glb_path), "valid": False, "score": -999.0, "reason": "Too few bones (<6)"}

    total_samples = 0
    outside_samples = 0
    protruding_bones: list[str] = []
    air_bridging_bones: list[str] = []

    for bone in bones:
        h_w = mw_arm @ bone.head_local
        t_w = mw_arm @ bone.tail_local
        b_len = float((t_w - h_w).length)
        bone_out = 0
        mid_out = 0
        for idx_a, alpha in enumerate(np.linspace(0.15, 0.92, 6)):
            pt_w = h_w.lerp(t_w, float(alpha))
            pt_m = mw_mesh_inv @ pt_w
            total_samples += 1
            if not is_point_inside_or_near_mesh(bvh, pt_m, surface_tol):
                outside_samples += 1
                bone_out += 1
                if 1 <= idx_a <= 4:
                    mid_out += 1
        head_in = is_point_inside_or_near_mesh(bvh, mw_mesh_inv @ h_w, surface_tol * 1.4)
        tail_in = is_point_inside_or_near_mesh(bvh, mw_mesh_inv @ t_w, surface_tol * 1.4)
        if head_in and tail_in and mid_out >= 3 and b_len > 0.18 * height:
            air_bridging_bones.append(bone.name)
        elif bone_out >= 4 or not tail_in:
            protruding_bones.append(bone.name)

    outside_ratio = outside_samples / max(1, total_samples)

    y_mid = float(0.5 * (ys.min() + ys.max()))
    bone_pts = [mw_arm @ b.tail_local for b in bones] + [mw_arm @ b.head_local for b in bones]

    quadrants_covered = 0
    for x_sign in (-1.0, 1.0):
        for is_front in (True, False):
            mask = (xs * x_sign > 0.04 * height) & ((ys < y_mid) if is_front else (ys >= y_mid))
            if not np.any(mask):
                quadrants_covered += 1
                continue
            q_z_min = float(zs[mask].min())
            has_limb_bone = any(
                (p.x * x_sign > 0.02 * height)
                and ((p.y < y_mid + 0.08 * height) if is_front else (p.y >= y_mid - 0.08 * height))
                and (p.z <= q_z_min + 0.25 * height)
                for p in bone_pts
            )
            if has_limb_bone:
                quadrants_covered += 1

    grounded_ok = quadrants_covered >= 3

    heads = np.array([[p.x, p.y, p.z] for p in [mw_arm @ b.head_local for b in bones]])
    mirrored = heads.copy()
    mirrored[:, 0] *= -1.0
    dists = np.linalg.norm(heads[:, None, :] - mirrored[None, :, :], axis=-1)
    sym_chamfer = float(np.mean(np.min(dists, axis=1)) / height)

    count_penalty = 0.0
    if len(bones) < 18:
        count_penalty = 35.0
    elif len(bones) > 105:
        count_penalty = 15.0

    score = (
        25.0 * quadrants_covered
        - 120.0 * outside_ratio
        - 45.0 * sym_chamfer
        - 8.0 * len(air_bridging_bones)
        - count_penalty
    )
    return {
        "path": str(glb_path),
        "valid": grounded_ok and outside_ratio < 0.38 and len(bones) >= 15,
        "score": round(score, 3),
        "grounded_ok": grounded_ok,
        "quadrants_covered": f"{quadrants_covered}/4",
        "outside_ratio": round(outside_ratio, 4),
        "sym_chamfer": round(sym_chamfer, 4),
        "num_bones": len(bones),
        "protruding_bones": protruding_bones,
        "air_bridging_bones": air_bridging_bones,
    }


def repair_air_bridging_chords_and_prune(
    mesh_obj: Any,
    arm_obj: Any,
    protruding_bones: list[str],
    air_bridging_bones: list[str],
) -> None:
    """Repairs `air_bridging_bones` and prunes `protruding_bones` with lossless weight merging."""
    if air_bridging_bones:
        bpy.context.view_layer.objects.active = arm_obj
        bpy.ops.object.mode_set(mode="EDIT")
        for b_name in air_bridging_bones:
            eb = arm_obj.data.edit_bones.get(b_name)
            if not eb:
                continue
            eb.use_connect = False
            vec = eb.tail - eb.head
            if vec.length > 1e-4:
                eb.tail = eb.head + vec.normalized() * min(vec.length * 0.22, 0.06)
        bpy.ops.object.mode_set(mode="OBJECT")

    merge_child_weights_and_prune(mesh_obj, arm_obj, protruding_bones)


def merge_child_weights_and_prune(mesh_obj: Any, arm_obj: Any, bones_to_remove: list[str]) -> None:
    """Safely folds/deletes finger or protruding terminal bones by accumulating their
    vertex_group skinning weights into their parent bone BEFORE deleting the bones.
    """
    if not bones_to_remove:
        return

    def bone_depth(b_name: str) -> int:
        d = 0
        b = arm_obj.data.bones.get(b_name)
        while b and b.parent:
            d += 1
            b = b.parent
        return d

    sorted_remove = sorted(set(bones_to_remove), key=bone_depth, reverse=True)
    for b_name in sorted_remove:
        bone = arm_obj.data.bones.get(b_name)
        if not bone or not bone.parent:
            continue
        p_name = bone.parent.name
        if b_name in mesh_obj.vertex_groups:
            vg_child = mesh_obj.vertex_groups[b_name]
            vg_parent = mesh_obj.vertex_groups.get(p_name) or mesh_obj.vertex_groups.new(name=p_name)
            child_idx = vg_child.index
            for v in mesh_obj.data.vertices:
                for g in v.groups:
                    if g.group == child_idx and g.weight > 1e-5:
                        vg_parent.add([v.index], g.weight, "ADD")
            mesh_obj.vertex_groups.remove(vg_child)

    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")
    for b_name in sorted_remove:
        if b_name in arm_obj.data.edit_bones:
            arm_obj.data.edit_bones.remove(arm_obj.data.edit_bones[b_name])
    bpy.ops.object.mode_set(mode="OBJECT")


def classify_anonymous_bones_and_assign_limits(
    mesh_obj: Any,
    arm_obj: Any,
    prune_digits: bool | None = None,
    canonicalize_names: bool | None = None,
) -> tuple[list[str], dict[str, Any]]:
    """Solves SkinTokens' anonymous bone naming (`bone_0, bone_1...`) via 3D graph topology
    and enriches metadata with the configured canonical bone taxonomy (V3 anatomical names by default).
    IMPORTANT: In Blender PoseBone local space, the Y axis (`euler[1]`) is the longitudinal
    twist/roll axis along the bone shaft. Because a 2-point `(head, tail)` segment cannot observe
    pure longitudinal shaft spin on terminal bones, we constrain local Y roll (`limits[1]`) tightly
    on hinges, feet, and distal chains!
    """
    mw_arm = arm_obj.matrix_world
    verts_w = [mesh_obj.matrix_world @ v.co for v in mesh_obj.data.vertices]
    bbox_min = np.min([[v.x, v.y, v.z] for v in verts_w], axis=0)
    bbox_max = np.max([[v.x, v.y, v.z] for v in verts_w], axis=0)
    extent = bbox_max - bbox_min
    height = float(max(1e-4, extent[2]))
    width = float(max(1e-4, extent[0]))

    if prune_digits is None:
        prune_digits = os.environ.get("MONSTER_PRUNE_DIGITS", "0").strip().lower() in ("1", "true", "on")
    if canonicalize_names is None:
        canonicalize_names = os.environ.get("MONSTER_CANONICALIZE_BONE_NAMES", "1").strip().lower() in (
            "1",
            "true",
            "on",
        )

    # Step A: Optionally detect dense distal finger/toe clusters to fold into the hand/foot bone
    finger_bones: list[str] = []
    if prune_digits:
        for bone in arm_obj.data.bones:
            if len(bone.children) >= 3:
                short_children = [
                    c for c in bone.children if (mw_arm @ c.tail_local - mw_arm @ c.head_local).length < 0.085 * height
                ]
                if len(short_children) >= 3:
                    for sc in short_children:
                        finger_bones.append(sc.name)
                        for desc in sc.children_recursive:
                            finger_bones.append(desc.name)
        merge_child_weights_and_prune(mesh_obj, arm_obj, finger_bones)

    # Step B: Classify skeleton and assign biomechanical Euler limits (in radians)
    # Note: limits = [(X_pitch_lo, X_pitch_hi), (Y_roll_lo, Y_roll_hi), (Z_yaw_lo, Z_yaw_hi)]
    bone_meta: dict[str, Any] = {}
    deg = math.radians
    for bone in arm_obj.data.bones:
        h_w = mw_arm @ bone.head_local
        t_w = mw_arm @ bone.tail_local
        vec = t_w - h_w
        depth = 0
        curr = bone
        while curr.parent:
            depth += 1
            curr = curr.parent

        if bone.parent is None:
            role = "root"
            limits = [(-deg(12), deg(12)), (-deg(6), deg(6)), (-deg(15), deg(15))]
            chain_corr = 0.0
        elif abs(h_w.x) < 0.10 * width and vec.y > 0.02 * height and h_w.y > 0.10 * height and len(bone.children) <= 1:
            role = "tail"
            limits = [(-deg(18), deg(18)), (-deg(3), deg(3)), (-deg(14), deg(14))]
            chain_corr = 0.75
        elif abs(h_w.x) < 0.08 * width and abs(t_w.x) < 0.08 * width:
            # Midline sagittal chain (spine, chest, neck, head, jaw facing -Y toward Cam_Front)
            role = "spine"
            limits = [(-deg(15), deg(15)), (-deg(3), deg(3)), (-deg(15), deg(15))]
            chain_corr = 0.65
        elif bone.parent and abs((mw_arm @ bone.parent.head_local).x) < 0.10 * width:
            # Hip / Shoulder ball-and-socket: allow X/Z swing, keep longitudinal Y roll moderate
            role = "ball_socket"
            limits = [(-deg(45), deg(55)), (-deg(6), deg(6)), (-deg(25), deg(25))]
            chain_corr = 0.0
        elif len(bone.children) >= 1 and depth >= 2:
            # Mid-limb joint (Knee / Hock / Elbow): allow bidirectional swing for uncalibrated bone rolls
            role = "hinge"
            limits = [(-deg(45), deg(95)), (-deg(25), deg(25)), (-deg(35), deg(35))]
            chain_corr = 0.0
        else:
            # Terminal foot / paw / claw / tentacle segment: lock unobservable Y shaft roll to [-2°, +2°]!
            role = "distal_chain"
            limits = [(-deg(25), deg(30)), (-deg(2), deg(2)), (-deg(10), deg(10))]
            chain_corr = 0.50

        bone_meta[bone.name] = {
            "parent": bone.parent.name if bone.parent else None,
            "children": [c.name for c in bone.children],
            "role": role,
            "depth": depth,
            "rest_head_world": [round(float(h_w.x), 5), round(float(h_w.y), 5), round(float(h_w.z), 5)],
            "rest_tail_world": [round(float(t_w.x), 5), round(float(t_w.y), 5), round(float(t_w.z), 5)],
            "rest_length": round(float(vec.length), 5),
            "rest_rot_mat_world": [[float(v) for v in row] for row in (mw_arm @ bone.matrix_local).to_3x3()],
            "matrix_local": [[float(v) for v in row] for row in bone.matrix_local],
            "pose_basis": [[float(v) for v in row] for row in arm_obj.pose.bones[bone.name].matrix_basis],
            "limits_rad": [[round(lo, 4), round(hi, 4)] for (lo, hi) in limits],
            "limits_source": "stage1_heuristic",
            "chain_corr": chain_corr,
        }

    bmin_list = [round(float(x), 5) for x in bbox_min]
    bmax_list = [round(float(x), 5) for x in bbox_max]
    bone_meta = classify_rig_bones(bone_meta, bbox_min=bmin_list, bbox_max=bmax_list)

    rename_map: dict[str, str] = {}
    if canonicalize_names:
        rename_map = canonicalize_rig_bone_names_in_blender(arm_obj, [mesh_obj], bone_meta)
        remapped_meta: dict[str, Any] = {}
        for old_name, info in bone_meta.items():
            new_name = rename_map.get(old_name, old_name)
            info["legacy_name"] = old_name
            info["canonical_name"] = new_name
            if info.get("parent") in rename_map:
                info["parent"] = rename_map[info["parent"]]
            info["children"] = [rename_map.get(c, c) for c in info.get("children", [])]
            remapped_meta[new_name] = info
        bone_meta = remapped_meta

    return finger_bones, {
        "bone_taxonomy_schema": BONE_TAXONOMY_SCHEMA,
        "bbox_min": bmin_list,
        "bbox_max": bmax_list,
        "num_active_bones": len(bone_meta),
        "folded_finger_bones": finger_bones,
        "canonical_rename_map": rename_map,
        "bone_naming_validation": validate_canonical_rig_bone_names(bone_meta),
        "bones": bone_meta,
    }


def render_candidates_contact_sheet(reports: list[dict[str, Any]], out_jpg_path: Path) -> None:
    """Renders a 2x2 visual contact sheet overlaying individual bone segments (`head -> tail`)."""
    from PIL import Image, ImageDraw

    panels: list[Image.Image] = []
    for idx, rep in enumerate(reports[:4]):
        p_w, p_h = 480, 480
        canvas = Image.new("RGB", (p_w, p_h), (18, 22, 30))
        draw = ImageDraw.Draw(canvas)
        try:
            mesh_obj, arm_obj = load_glb_and_find_rig(rep["path"])
            verts_w = [mesh_obj.matrix_world @ v.co for v in mesh_obj.data.vertices]
            bmin = np.min([[v.x, v.y, v.z] for v in verts_w], axis=0).tolist()
            bmax = np.max([[v.x, v.y, v.z] for v in verts_w], axis=0).tolist()
            calib = {
                "center": [0.5 * (bmin[i] + bmax[i]) for i in range(3)],
                "ortho_scale": float(max(bmax[i] - bmin[i] for i in range(3)) * 1.35),
                "panel_width": p_w,
                "panel_height": p_h,
            }
            mw = arm_obj.matrix_world
            for bone in arm_obj.data.bones:
                uv_h, _ = project_3d_to_dual_ortho_pixels(mw @ bone.head_local, calib)
                uv_t, _ = project_3d_to_dual_ortho_pixels(mw @ bone.tail_local, calib)
                if bone.name in rep.get("protruding_bones", []):
                    color = (235, 75, 75)
                elif bone.name in rep.get("air_bridging_bones", []):
                    color = (240, 130, 255)
                else:
                    color = (80, 220, 165)
                draw.line([(uv_h[0], uv_h[1]), (uv_t[0], uv_t[1])], fill=color, width=3)
                draw.ellipse([uv_h[0] - 4, uv_h[1] - 4, uv_h[0] + 4, uv_h[1] + 4], fill=(255, 215, 90))
        except Exception:
            pass
        header = (
            f"Candidate #{idx} | Score: {rep.get('score')} | Valid: {rep.get('valid')}\n"
            f"Bones: {rep.get('num_bones')} | Outside: {rep.get('outside_ratio')} | Limbs: {rep.get('quadrants_covered')}"
        )
        draw.rectangle([0, 0, p_w, 46], fill=(10, 12, 18))
        draw.text((10, 8), header, fill=(240, 244, 255))
        panels.append(canvas)

    while len(panels) < 4:
        panels.append(Image.new("RGB", (480, 480), (18, 22, 30)))

    grid = Image.new("RGB", (960, 960), (12, 14, 20))
    grid.paste(panels[0], (0, 0))
    grid.paste(panels[1], (480, 0))
    grid.paste(panels[2], (0, 480))
    grid.paste(panels[3], (480, 480))
    out_jpg_path.parent.mkdir(parents=True, exist_ok=True)
    grid.save(out_jpg_path, quality=92)


# ==============================================================================
# 2. Shared-Scale Dual-Orthographic Camera Rig & Closed-Form Projection Math
# ==============================================================================


def configure_blender_gpu_rendering(scene: Any, samples: int | None = None) -> dict[str, Any]:
    """Default to EEVEE 8 spp; opt-in Cycles retains GPU OIDN and persistent data.

    Resolve both legacy EEVEE and EEVEE Next identifiers. Never silently use
    Workbench for production images; report the actual backend in calibration.
    """
    require_bpy()
    if samples is None:
        samples = int(os.environ.get("MONSTER_CYCLES_SAMPLES", "16"))
    preferred_engine = os.environ.get("MONSTER_RENDER_ENGINE", "EEVEE").strip().upper()
    eevee_samples = max(1, int(os.environ.get("MONSTER_EEVEE_SAMPLES", "8")))
    if preferred_engine not in ("CYCLES", "AUTO", "EEVEE", "BLENDER_EEVEE", "BLENDER_EEVEE_NEXT"):
        raise ValueError(f"Unsupported MONSTER_RENDER_ENGINE: {preferred_engine}")
    active_backend: str | None = None
    gpu_enabled = False

    if preferred_engine in ("CYCLES", "AUTO"):
        try:
            scene.render.engine = "CYCLES"
            scene.cycles.samples = int(samples)
            scene.cycles.use_adaptive_sampling = True
            scene.cycles.use_denoising = True
            scene.cycles.denoiser = "OPENIMAGEDENOISE"
            if hasattr(scene.cycles, "denoising_use_gpu"):
                scene.cycles.denoising_use_gpu = True
            if hasattr(scene.cycles, "denoising_prefilter"):
                scene.cycles.denoising_prefilter = "ACCURATE"
            if hasattr(scene.cycles, "denoising_quality"):
                scene.cycles.denoising_quality = "HIGH"
            scene.render.use_persistent_data = True

            cycles_addon = bpy.context.preferences.addons.get("cycles")
            if cycles_addon and hasattr(cycles_addon, "preferences"):
                prefs = cycles_addon.preferences
                for backend in ("OPTIX", "CUDA", "METAL", "HIP", "ONEAPI"):
                    try:
                        prefs.compute_device_type = backend
                        if hasattr(prefs, "get_devices"):
                            prefs.get_devices()
                        elif hasattr(prefs, "refresh_devices"):
                            prefs.refresh_devices()
                        matched = [d for d in prefs.devices if getattr(d, "type", None) == backend]
                        if matched:
                            # Enable only GPU devices for the chosen backend; disable CPU hybrid device
                            # so slow CPU threads never steal tiles or bottleneck GPU frame completion.
                            for d in prefs.devices:
                                d.use = getattr(d, "type", None) == backend
                            if backend == "METAL" and hasattr(prefs, "kernel_optimization_level"):
                                prefs.kernel_optimization_level = "OFF"
                            scene.cycles.device = "GPU"
                            active_backend = backend
                            gpu_enabled = True
                            break
                    except Exception:
                        continue
        except Exception:
            pass

    if preferred_engine not in ("CYCLES", "AUTO") or scene.render.engine != "CYCLES" or not gpu_enabled:
        for eng in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"):
            try:
                scene.render.engine = eng
                break
            except TypeError:
                continue
        else:
            raise RuntimeError("No supported GPU render engine available")
        scene.eevee.taa_render_samples = eevee_samples
        active_backend = "EEVEE"
        gpu_enabled = True

    for vt in ("AgX", "Filmic", "Standard"):
        try:
            scene.view_settings.view_transform = vt
            if vt == "AgX":
                scene.view_settings.look = "AgX - Medium High Contrast"
            break
        except TypeError:
            continue

    return {
        "engine": str(scene.render.engine),
        "requested_engine": preferred_engine,
        "blender_version": bpy.app.version_string,
        "device": str(getattr(scene.cycles, "device", "CPU")) if scene.render.engine == "CYCLES" else "GPU",
        "backend": active_backend,
        "samples": int(getattr(scene.cycles, "samples", samples)) if scene.render.engine == "CYCLES" else eevee_samples,
        "denoiser": str(getattr(scene.cycles, "denoiser", "")) if scene.render.engine == "CYCLES" else None,
        "denoising_use_gpu": bool(getattr(scene.cycles, "denoising_use_gpu", False))
        if scene.render.engine == "CYCLES"
        else False,
        "use_persistent_data": bool(getattr(scene.render, "use_persistent_data", False)),
    }


def setup_dual_orthographic_studio(
    bbox_min: list[float],
    bbox_max: list[float],
    panel_w: int | None = None,
    panel_h: int | None = None,
    enable_3view: bool | None = None,
) -> dict[str, Any]:
    """Configures GPU-accelerated renderer (EEVEE by default, optional Cycles GPU OIDN),
    aimed studio lighting, and strictly calibrated orthographic cameras (`Cam_Front` looking +Y,
    `Cam_Side` looking -X, and optional `Cam_Right` looking +X when 3-view mode is enabled)
    with `sensor_fit="VERTICAL"`.
    """
    require_bpy()
    use_3view = three_view_enabled() if enable_3view is None else bool(enable_3view)
    num_views = 3 if use_3view else 2
    view_order = list(studio_view_order(use_3view))
    if panel_w is None or panel_h is None:
        def_pw, def_ph, _, _ = studio_resolution(enable_3view=use_3view)
        panel_w = def_pw if panel_w is None else int(panel_w)
        panel_h = def_ph if panel_h is None else int(panel_h)
    scene = bpy.context.scene
    render_config = configure_blender_gpu_rendering(scene)

    scene.render.resolution_x = panel_w
    scene.render.resolution_y = panel_h
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = False
    scene.render.image_settings.file_format = "JPEG"
    scene.render.image_settings.quality = 94

    world = bpy.data.worlds.get("World") or bpy.data.worlds.new("World")
    scene.world = world
    world.use_nodes = True
    bg_node = world.node_tree.nodes.get("Background")
    if bg_node:
        bg_node.inputs[0].default_value = (0.035, 0.04, 0.055, 1.0)
        bg_node.inputs[1].default_value = 1.0

    bmin = np.array(bbox_min, dtype=float)
    bmax = np.array(bbox_max, dtype=float)
    center = 0.5 * (bmin + bmax)
    center_vec = Vector((float(center[0]), float(center[1]), float(center[2])))
    ortho_scale = float(np.max(bmax - bmin) * 1.48)
    dist = ortho_scale * 2.5

    for l_name, loc, energy in [
        ("KeyLight", (2.5, -3.5, 4.0), 900.0),
        ("FillLight", (-3.0, 2.5, 3.0), 550.0),
        ("RimLight", (0.0, 3.5, 4.5), 700.0),
    ]:
        old_light = bpy.data.objects.get(l_name)
        if old_light is not None:
            bpy.data.objects.remove(old_light, do_unlink=True)
        ldata = bpy.data.lights.new(name=l_name, type="AREA")
        ldata.energy = energy
        ldata.size = 3.0
        lobj = bpy.data.objects.new(name=l_name, object_data=ldata)
        bpy.context.collection.objects.link(lobj)
        lobj.location = loc
        lobj.rotation_euler = (center_vec - lobj.location).to_track_quat("-Z", "Y").to_euler()

    def make_ortho_cam(name: str, loc: tuple[float, float, float], rot: tuple[float, float, float]) -> Any:
        cdata = bpy.data.cameras.new(name=name)
        lens = float(os.environ.get("MONSTER_CAMERA_LENS", "0"))
        cdata.type = "PERSP" if lens > 0 else "ORTHO"
        if lens > 0:
            cdata.lens = lens
        cdata.sensor_fit = "VERTICAL"
        cdata.ortho_scale = ortho_scale
        cdata.clip_start = 0.05
        cdata.clip_end = dist * 4.0
        cobj = bpy.data.objects.new(name=name, object_data=cdata)
        bpy.context.collection.objects.link(cobj)
        cobj.location = loc
        cobj.rotation_euler = Euler(rot, "XYZ")
        return cobj

    cam_front = make_ortho_cam(
        "Cam_Front",
        loc=(float(center[0]), float(center[1] - dist), float(center[2])),
        rot=(math.pi / 2.0, 0.0, 0.0),
    )
    cam_side = make_ortho_cam(
        "Cam_Side",
        loc=(float(center[0] + dist), float(center[1]), float(center[2])),
        rot=(math.pi / 2.0, 0.0, math.pi / 2.0),
    )
    cam_right = (
        make_ortho_cam(
            "Cam_Right",
            loc=(float(center[0] - dist), float(center[1]), float(center[2])),
            rot=(math.pi / 2.0, 0.0, -math.pi / 2.0),
        )
        if use_3view
        else None
    )
    if os.environ.get("MONSTER_STUDIO_LAYOUT") == "stacked":
        if cam_right is not None:
            raise ValueError("stacked layout requires two cameras")
        cam_front.location = (float(center[0] + dist), float(center[1]), float(center[2]))
        cam_front.rotation_euler = (math.pi / 2, 0, math.pi / 2)
        cam_side.location = (float(center[0]), float(center[1]), float(center[2] + dist))
        cam_side.rotation_euler = (0, 0, math.pi / 2)
        view_order = ["side", "top"]
    bpy.context.view_layer.update()
    from studio_camera import Camera

    named_cameras = dict(
        zip(view_order, [cam_side, cam_front, cam_right] if cam_right is not None else [cam_front, cam_side])
    )
    camera_payload = {name: Camera.from_blender(obj, panel_w, panel_h).as_dict() for name, obj in named_cameras.items()}

    return {
        "cam_front": cam_front,
        "cam_side": cam_side,
        "cam_right": cam_right,
        "render_config": render_config,
        "calibration": {
            "center": [round(float(c), 5) for c in center],
            "ortho_scale": round(ortho_scale, 5),
            "panel_width": panel_w,
            "panel_height": panel_h,
            "composite_width": panel_w if os.environ.get("MONSTER_STUDIO_LAYOUT") == "stacked" else panel_w * num_views,
            "composite_height": panel_h * num_views
            if os.environ.get("MONSTER_STUDIO_LAYOUT") == "stacked"
            else panel_h,
            "num_views": num_views,
            "view_order": view_order,
            "render_config": render_config,
            "cameras": camera_payload,
            "layout": os.environ.get("MONSTER_STUDIO_LAYOUT", "horizontal"),
        },
    }


def project_3d_to_dual_ortho_pixels(pt_world: Any, calib: dict[str, Any]) -> tuple[list[float], list[float]]:
    """Closed-form projection from 3D world coordinates (X, Y, Z) to Front and Side view pixels."""
    if hasattr(pt_world, "x"):
        px, py, pz = float(pt_world.x), float(pt_world.y), float(pt_world.z)
    else:
        px, py, pz = float(pt_world[0]), float(pt_world[1]), float(pt_world[2])

    if calib.get("cameras"):
        from studio_camera import cameras_from_calibration

        cams = cameras_from_calibration(calib)
        views = calib["view_order"]
        front = cams.get("front", cams[views[0]])
        side = cams.get("side", cams[views[1]])
        return front.project([px, py, pz]).tolist(), side.project([px, py, pz]).tolist()
    cx, cy, cz = calib["center"]
    S = float(calib["ortho_scale"])
    W = float(calib["panel_width"])
    H = float(calib["panel_height"])
    span_x = S * (W / H)
    span_z = S

    u_F = ((px - cx) / span_x + 0.5) * W
    v_F = (0.5 - (pz - cz) / span_z) * H

    u_S = ((py - cy) / span_x + 0.5) * W
    v_S = (0.5 - (pz - cz) / span_z) * H

    return [round(float(u_F), 3), round(float(v_F), 3)], [round(float(u_S), 3), round(float(v_S), 3)]


def project_3d_to_right_ortho_pixels(pt_world: Any, calib: dict[str, Any]) -> list[float]:
    """Closed-form projection from 3D world coordinates (X, Y, Z) to Right view (`Cam_Right` at -X looking +X) pixels."""
    if hasattr(pt_world, "x"):
        _, py, pz = float(pt_world.x), float(pt_world.y), float(pt_world.z)
    else:
        _, py, pz = float(pt_world[0]), float(pt_world[1]), float(pt_world[2])

    if calib.get("cameras"):
        from studio_camera import cameras_from_calibration

        point = [float(x) for x in pt_world]
        return cameras_from_calibration(calib)["right"].project(point).tolist()
    _, cy, cz = calib["center"]
    S = float(calib["ortho_scale"])
    W = float(calib["panel_width"])
    H = float(calib["panel_height"])
    span_x = S * (W / H)
    span_z = S

    u_R = ((cy - py) / span_x + 0.5) * W
    v_R = (0.5 - (pz - cz) / span_z) * H
    return [round(float(u_R), 3), round(float(v_R), 3)]


def triangulate_dual_ortho_pixels_to_3d(
    uv_front: list[float] | np.ndarray,
    uv_side: list[float] | np.ndarray,
    calib: dict[str, Any],
    conf_front: float = 1.0,
    conf_side: float = 1.0,
    uv_right: list[float] | np.ndarray | None = None,
    conf_right: float = 1.0,
) -> list[float]:
    """Closed-form inverse of `project_3d_to_dual_ortho_pixels` (and optional `project_3d_to_right_ortho_pixels`)."""
    cx, cy, cz = calib["center"]
    S = float(calib["ortho_scale"])
    W = float(calib["panel_width"])
    H = float(calib["panel_height"])
    span_x = S * (W / H)
    span_z = S

    u_F, v_F = float(uv_front[0]), float(uv_front[1])
    u_S, v_S = float(uv_side[0]), float(uv_side[1])
    w_F = max(1e-4, float(conf_front)) ** 2
    w_S = max(1e-4, float(conf_side)) ** 2

    X = cx + (u_F / W - 0.5) * span_x
    Y_S = cy + (u_S / W - 0.5) * span_x
    Z_F = cz + (0.5 - v_F / H) * span_z
    Z_S = cz + (0.5 - v_S / H) * span_z

    if uv_right is not None:
        u_R, v_R = float(uv_right[0]), float(uv_right[1])
        w_R = max(1e-4, float(conf_right)) ** 2
        Y_R = cy - (u_R / W - 0.5) * span_x
        Z_R = cz + (0.5 - v_R / H) * span_z
        Y = (w_S * Y_S + w_R * Y_R) / (w_S + w_R)
        Z = (w_F * Z_F + w_S * Z_S + w_R * Z_R) / (w_F + w_S + w_R)
    else:
        Y = Y_S
        Z = (w_F * Z_F + w_S * Z_S) / (w_F + w_S)
    return [round(float(X), 5), round(float(Y), 5), round(float(Z), 5)]


def render_split_screen_frame(
    cam_front: Any,
    cam_side: Any,
    out_png_path: Path,
    tmp_dir: Path,
    cam_right: Any = None,
) -> None:
    """Renders studio cameras and horizontally concatenates them into a composite frame:
      - 2-view mode (`cam_right is None`): `[ Front | Side ]` (`W * 2`)
      - 3-view mode (`cam_right is not None`): `[ Left (cam_side) | Front (cam_front) | Right (cam_right) ]` (`W * 3`)
    Uses Linux RAM disk (`/dev/shm`) when available to avoid disk/FUSE writes during synthesis.
    """
    scene = bpy.context.scene
    shm_dir = Path("/dev/shm")
    scratch_dir = shm_dir if (shm_dir.is_dir() and os.access(shm_dir, os.W_OK)) else tmp_dir
    pid = os.getpid()
    f_path = scratch_dir / f"_tmp_front_{pid}.jpg"
    s_path = scratch_dir / f"_tmp_side_{pid}.jpg"

    scene.camera = cam_front
    scene.render.filepath = str(f_path)
    bpy.ops.render.render(write_still=True)

    scene.camera = cam_side
    scene.render.filepath = str(s_path)
    bpy.ops.render.render(write_still=True)

    try:
        from PIL import Image

        im_f = Image.open(f_path).convert("RGB")
        im_s = Image.open(s_path).convert("RGB")

        if cam_right is not None:
            r_path = scratch_dir / f"_tmp_right_{pid}.jpg"
            scene.camera = cam_right
            scene.render.filepath = str(r_path)
            bpy.ops.render.render(write_still=True)
            im_r = Image.open(r_path).convert("RGB")
            comp = Image.new("RGB", (im_s.width + im_f.width + im_r.width, im_f.height))
            comp.paste(im_s, (0, 0))
            comp.paste(im_f, (im_s.width, 0))
            comp.paste(im_r, (im_s.width + im_f.width, 0))
            comp.save(out_png_path)
            return

        stacked = os.environ.get("MONSTER_STUDIO_LAYOUT") == "stacked"
        comp = Image.new("RGB", (im_f.width, im_f.height * 2) if stacked else (im_f.width + im_s.width, im_f.height))
        comp.paste(im_f, (0, 0))
        comp.paste(im_s, (0, im_f.height) if stacked else (im_f.width, 0))
        comp.save(out_png_path)
    except ImportError:

        def _load_rgba_array(img_path: Path) -> tuple[np.ndarray, int, int]:
            loaded = bpy.data.images.load(str(img_path), check_existing=False)
            w, h = int(loaded.size[0]), int(loaded.size[1])
            buf = np.empty(w * h * 4, dtype=np.float32)
            loaded.pixels.foreach_get(buf)
            bpy.data.images.remove(loaded)
            return buf.reshape(h, w, 4), w, h

        arr_f, wf, hf = _load_rgba_array(f_path)
        arr_s, ws, _ = _load_rgba_array(s_path)
        if cam_right is not None:
            r_path = scratch_dir / f"_tmp_right_{pid}.jpg"
            scene.camera = cam_right
            scene.render.filepath = str(r_path)
            bpy.ops.render.render(write_still=True)
            arr_r, wr, _ = _load_rgba_array(r_path)
            merged = np.concatenate([arr_s, arr_f, arr_r], axis=1)
            total_w = ws + wf + wr
        else:
            stacked = os.environ.get("MONSTER_STUDIO_LAYOUT") == "stacked"
            merged = np.concatenate([arr_f, arr_s], axis=0 if stacked else 1)
            total_w = wf if stacked else wf + ws
            if stacked:
                hf *= 2
        out_img = bpy.data.images.new("Studio_Split_Frame", width=total_w, height=hf, alpha=True)
        out_img.pixels.foreach_set(merged.ravel())
        out_img.filepath_raw = str(out_png_path)
        out_img.file_format = "PNG" if out_png_path.suffix.lower() == ".png" else "JPEG"
        out_img.save()
        bpy.data.images.remove(out_img)


# ==============================================================================
# 3. Stage 2 (5,000 Stratified Poses + 50% Motion Blur + Coverage Audit) & Stage 4 (96-Frame Exam)
# ==============================================================================


def keyframe_pose_shutter(arm_obj, bones_meta, pose, rng, *, reader_v3=False, events=None, report=None):
    """Center labels stay exact; only fitted joints receive shutter motion."""
    events, report = events or {}, report or {}
    use_speed_prior = False
    fitted = set(report.get("fitted_bones", ()))
    roots = set(report.get("motion_roots", ()))
    for name, rot in pose.items():
        pb = arm_obj.pose.bones[name]
        info = bones_meta[name]
        limits = effective_sampling_limits_for_bone(info, enforce_anatomical_floor=True)
        speed = (
            0.55
            * bone_motion_blur_speed_factor(
                str(info.get("kind", "limb")),
                str(info.get("sub_role", "")),
                int(info.get("chain_index", 0)),
            )
            if use_speed_prior
            else 1.0
        )
        if reader_v3 and info.get("kind") in ("limb", "wing") and events.get("strike"):
            speed *= 2.5
        if reader_v3 and name in roots and not name.startswith("Prop_"):
            limits = [[-math.pi, math.pi]] * 3
            if events.get("lunge"):
                speed *= 2.5
        delta = [rng.uniform(-0.5, 0.5) * speed for _ in range(3)]
        fixed = bool(info.get("fixed_local") or info.get("kind") == "rigid")
        frozen = fixed or (reader_v3 and name not in fitted)
        if not pb.children and not info.get("allow_leaf_twist", False):
            delta[1] = 0.0
        if fixed:
            delta = [0.0, 0.0, 0.0]
        for frame, sign in ((0, -1), (1, 0), (2, 1)):
            # A frozen saved basis is not a zero-angle joint. Neither random
            # shutter offsets nor limit clipping may alter it, including p0.
            angles = (
                rot
                if reader_v3 and (frozen or sign == 0)
                else [float(np.clip(rot[i] + sign * delta[i], limits[i][0], limits[i][1])) for i in range(3)]
            )
            pb.rotation_euler = Euler(angles, "XYZ")
            pb.keyframe_insert(data_path="rotation_euler", frame=frame)
    bpy.context.scene.frame_set(1)


def sample_in_limit_pose(
    arm_obj: Any,
    bones_meta: dict[str, Any],
    rng: random.Random,
    sample_idx: int | None = None,
    sample_root_location: bool = False,
    rig_height: float = 1.0,
    joint_limits_profile: dict[str, Any] | None = None,
    boundary_exploration: bool = False,
    sampling_skin=None,
    sampling_cameras=None,
    sampling_events=None,
    sampling_report=None,
) -> dict[str, list[float]]:
    """Use the same video2rig start-pose distribution for v3 G2 and training.
    Legacy rigs retain their existing sampler.
    """
    v3 = any(b.get("anatomical_role") for b in bones_meta.values()) and all(
        "." in n
        or n in ("Root", "Hips", "Head", "Jaw")
        or n.startswith(("Spine", "Neck", "Tail", "Flex", "Ear", "Limb", "Rigid", "Prop_"))
        for n in bones_meta
    )
    if not v3:
        sampled_raw, _regime = sample_stratified_pose_euler_dict(
            bones_meta,
            rng,
            sample_idx=sample_idx,
            joint_limits_profile=joint_limits_profile,
            boundary_exploration=boundary_exploration,
        )
    v3_translation = None
    prop_translations = {}
    v3_report = {} if sampling_report is None else sampling_report
    if v3:
        from pose_sampling_v3 import POSE_POLICY, sample_start_pose
        from pose_sampling_v3 import sampling_events as choose_events
        from reprojection_solver import RigModel, sample_v3_pose

        fitted = RigModel(bones_meta, skin=sampling_skin)
        sampled_raw, calm = sample_start_pose(fitted, rng)
        events = choose_events(rng, calm=calm, motion_blur=bool((sampling_events or {}).get("motion_blur")))
        if sampling_events is not None:
            events.update(sampling_events)
        sampled_raw, v3_translation, prop_translations = sample_v3_pose(
            bones_meta,
            sampled_raw,
            rng,
            skin=sampling_skin,
            cameras=sampling_cameras,
            events=events,
            diagnostics=v3_report,
        )
        v3_report.update(
            sampling_policy=POSE_POLICY,
            calm=calm,
            sampling_regime="video2rig_calm" if calm else "video2rig_active",
            sampling_purpose="g2_preview" if boundary_exploration else "training",
        )
        # The solver already resolved frozen ancestor bases and promoted world
        # roots. Apply its complete local pose without resetting those offsets.
        for b_name, raw in sampled_raw.items():
            pb = arm_obj.pose.bones.get(b_name)
            if pb is not None:
                pb.rotation_mode = "XYZ"
                pb.rotation_euler = Euler(raw, "XYZ")
                pb.location = v3_report["local_translations"].get(b_name, (0.0, 0.0, 0.0))
        bpy.context.view_layer.update()
        return sampled_raw
    for b_name, raw in sampled_raw.items():
        pb = arm_obj.pose.bones.get(b_name)
        if pb is not None:
            pb.rotation_mode = "XYZ"
            pb.rotation_euler = Euler(raw, "XYZ")
            pb.location = (0.0, 0.0, 0.0)
    bpy.context.view_layer.update()
    sampled_eulers: dict[str, list[float]] = {}
    for b_name, raw in sampled_raw.items():
        pbone = arm_obj.pose.bones.get(b_name)
        if not pbone:
            continue
        rot = list(raw)
        if (
            not pbone.children
            and pbone.parent is not None
            and not b_name.startswith("Prop_")
            and not bool(bones_meta.get(b_name, {}).get("allow_leaf_twist", False))
        ):
            rot[1] = 0.0
        pbone.rotation_mode = "XYZ"
        pbone.rotation_euler = Euler(rot, "XYZ")
        motion_roots = set(v3_report.get("motion_roots", ()))
        if pbone.parent is None or b_name in motion_roots:
            if v3_translation is not None:
                xyz = prop_translations.get(b_name, v3_translation) if b_name in motion_roots else (0.0, 0.0, 0.0)
                if pbone.parent is not None:
                    parent = pbone.parent
                    basis = (
                        arm_obj.matrix_world
                        @ parent.matrix
                        @ parent.bone.matrix_local.inverted()
                        @ pbone.bone.matrix_local
                    ).to_3x3()
                    pbone.location = basis.inverted() @ Vector(xyz)
                else:
                    delta_arm = arm_obj.matrix_world.to_3x3().inverted() @ Vector(xyz)
                    pbone.location = pbone.bone.matrix_local.to_3x3().inverted() @ delta_arm
            elif sample_root_location:
                dx, dy, dz = sample_root_translation_offset(
                    bones_meta=bones_meta,
                    rng=rng,
                    sample_idx=sample_idx,
                    joint_limits_profile=joint_limits_profile,
                    boundary_exploration=boundary_exploration,
                )
                delta_arm = arm_obj.matrix_world.to_3x3().inverted() @ Vector((dx, dy, dz))
                pbone.location = pbone.bone.matrix_local.to_3x3().inverted() @ delta_arm
            else:
                pbone.location = Vector((0.0, 0.0, 0.0))
        sampled_eulers[b_name] = rot
    bpy.context.view_layer.update()
    return sampled_eulers


def _extract_rig_lbs_skinning_in_rest(
    mesh_obj: Any,
    arm_obj: Any,
    bone_names: list[str],
    calib: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Extracts rest-pose world vertices `(V, 3)`, top-4 LBS bone skinning indices `(V, 4)` and
    normalized weights `(V, 4)`, triangle indices `(F, 3)`, and rest-pose bone transforms
    `(rest_heads, rest_R)` for analytical/differentiable LBS surface correspondence refinement.
    Also enforces `use_deform_preserve_volume = False` on Armature modifiers so Blender's rendered
    surface matches pure Linear Blend Skinning (`lbs_deform_vertices_numpy`).
    """
    require_bpy()
    for mod in getattr(mesh_obj, "modifiers", []):
        if getattr(mod, "type", None) == "ARMATURE" and hasattr(mod, "use_deform_preserve_volume"):
            mod.use_deform_preserve_volume = False

    start_basis = {pb.name: np.array(pb.matrix_basis).tolist() for pb in arm_obj.pose.bones}
    start_matrices = np.array([np.array(arm_obj.matrix_world @ arm_obj.pose.bones[n].matrix) for n in bone_names])
    evaluated = mesh_obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    evaluated_mesh = evaluated.to_mesh()
    try:
        posed_source = np.array([list(evaluated.matrix_world @ v.co) for v in evaluated_mesh.vertices])
    finally:
        evaluated.to_mesh_clear()
    for pbone in arm_obj.pose.bones:
        pbone.rotation_mode = "XYZ"
        pbone.rotation_euler = (0.0, 0.0, 0.0)
        pbone.location = (0.0, 0.0, 0.0)
        pbone.scale = (1.0, 1.0, 1.0)
    bpy.context.view_layer.update()

    mw_mesh = mesh_obj.matrix_world
    mw_arm = arm_obj.matrix_world
    verts_list = [[float(w.x), float(w.y), float(w.z)] for w in (mw_mesh @ v.co for v in mesh_obj.data.vertices)]
    rest_verts = np.asarray(verts_list, dtype=np.float32)
    V = int(rest_verts.shape[0])

    mesh_obj.data.calc_loop_triangles()
    triangles = np.asarray(
        [[int(lt.vertices[0]), int(lt.vertices[1]), int(lt.vertices[2])] for lt in mesh_obj.data.loop_triangles],
        dtype=np.int32,
    )

    bone_to_idx = {b_name: idx for idx, b_name in enumerate(bone_names)}
    vg_to_bone: dict[int, int] = {}
    for vg in mesh_obj.vertex_groups:
        if vg.name in bone_to_idx:
            vg_to_bone[int(vg.index)] = int(bone_to_idx[vg.name])

    rest_heads = np.zeros((len(bone_names), 3), dtype=np.float64)
    rest_tails = np.zeros((len(bone_names), 3), dtype=np.float64)
    rest_R = np.zeros((len(bone_names), 3, 3), dtype=np.float64)
    for b_idx, b_name in enumerate(bone_names):
        db = arm_obj.data.bones[b_name]
        hw = mw_arm @ db.head_local
        tw = mw_arm @ db.tail_local
        rm = (mw_arm @ db.matrix_local).to_3x3()
        rest_heads[b_idx] = [float(hw.x), float(hw.y), float(hw.z)]
        rest_tails[b_idx] = [float(tw.x), float(tw.y), float(tw.z)]
        rest_R[b_idx] = [[float(v) for v in row] for row in rm]

    skin_indices = np.zeros((V, 4), dtype=np.int32)
    skin_weights = np.zeros((V, 4), dtype=np.float32)
    bone_mids = 0.5 * (rest_heads + rest_tails)

    for v_idx, v in enumerate(mesh_obj.data.vertices):
        pairs: list[tuple[int, float]] = []
        for g in v.groups:
            b_idx = vg_to_bone.get(int(g.group))
            w_val = float(g.weight)
            if b_idx is not None and w_val > 1e-6:
                pairs.append((b_idx, w_val))
        if not pairs:
            dists = np.linalg.norm(bone_mids - rest_verts[v_idx].astype(np.float64)[None, :], axis=-1)
            nearest_b = int(np.argmin(dists))
            skin_indices[v_idx, 0] = nearest_b
            skin_weights[v_idx, 0] = 1.0
            continue
        pairs.sort(key=lambda item: item[1], reverse=True)
        top_pairs = pairs[:4]
        w_sum = max(1e-8, sum(item[1] for item in top_pairs))
        for k_i, (b_idx, w_val) in enumerate(top_pairs):
            skin_indices[v_idx, k_i] = int(b_idx)
            skin_weights[v_idx, k_i] = float(w_val / w_sum)

    lbs_rest = lbs_deform_vertices_numpy(rest_verts, skin_indices, skin_weights, rest_heads, rest_R, rest_heads, rest_R)
    rest_identity_err = float(np.max(np.linalg.norm(lbs_rest - rest_verts, axis=-1))) if V > 0 else 0.0
    if calib is not None:
        calib["lbs_skinning_gate"] = {
            "num_vertices": V,
            "num_triangles": int(triangles.shape[0]),
            "rest_identity_max_err": round(rest_identity_err, 7),
            "preserve_volume_disabled": True,
        }
    return {
        "bone_names": list(bone_names),
        "pose_basis": start_basis,
        "start_verts": posed_source.astype(np.float32),
        "start_matrices_world": start_matrices,
        "rest_coords": rest_verts,
        "rest_verts": rest_verts,
        "skin_indices": skin_indices,
        "skin_weights": skin_weights,
        "triangles": triangles,
        "rest_heads": rest_heads.astype(np.float32),
        "rest_R": rest_R.astype(np.float32),
    }


def extract_rig_lbs_skinning_and_verify_gate(mesh_obj, arm_obj, bone_names, calib=None):
    """Read bind/start geometry without leaving the caller in a different pose.

    All meshes in a split character must be evaluated at the same saved p0. Each
    extraction restores matrix_basis and rotation modes even if validation fails.
    """
    pose = {pb.name: (pb.rotation_mode, pb.matrix_basis.copy()) for pb in arm_obj.pose.bones}
    try:
        return _extract_rig_lbs_skinning_in_rest(mesh_obj, arm_obj, bone_names, calib)
    finally:
        for pb in arm_obj.pose.bones:
            mode, basis = pose[pb.name]
            pb.rotation_mode = mode
            pb.matrix_basis = basis
        bpy.context.view_layer.update()


def _resolve_joint_limits_profile(
    meta: dict[str, Any],
    meta_path: str | None = None,
    limits_path: str | None = None,
    *extra_paths: str | Path | None,
) -> tuple[dict[str, Any] | None, Path | None]:
    """Resolves `joint_limits.json` from explicit `--limits_path` or adjacent to `studio_rig_meta.json`,
    and applies it in-memory to `meta["bones"]`.
    """
    profile, cand_str = resolve_joint_limits_profile_from_paths(
        limits_path,
        meta_path,
        *extra_paths,
        fallback_profile=meta.get("joint_limits_profile") if isinstance(meta, dict) else None,
    )
    if isinstance(profile, dict) and isinstance(meta.get("bones"), dict):
        meta["bones"] = apply_joint_limits_profile(
            meta["bones"],
            profile,
            bbox_min=meta.get("bbox_min"),
            bbox_max=meta.get("bbox_max"),
        )
        return profile, (Path(cand_str) if cand_str else None)
    return None, None


def extract_complete_rig_skinning(mesh_objs: list[Any], arm_obj: Any, bone_names: list[str]) -> dict[str, Any]:
    """Measure every bound part, including separate rigid shells and soles."""
    parts = [
        o
        for o in mesh_objs
        if any(
            getattr(m, "type", None) == "ARMATURE" and getattr(m, "object", None) == arm_obj
            for m in getattr(o, "modifiers", [])
        )
    ]
    if not parts:
        raise ValueError("Joint-limit probing requires actual meshes bound to the selected armature")
    extracted = [extract_rig_lbs_skinning_and_verify_gate(o, arm_obj, bone_names) for o in parts]
    merged = dict(extracted[0])
    merged["triangles"] = np.concatenate(
        [part["triangles"] + sum(len(p["rest_verts"]) for p in extracted[:i]) for i, part in enumerate(extracted)],
        axis=0,
    )
    for key in ("rest_verts", "rest_coords", "start_verts", "skin_indices", "skin_weights"):
        merged[key] = np.concatenate([part[key] for part in extracted], axis=0)
    merged["measured_mesh_names"] = [o.name for o in parts]
    return merged


def sop_probe_joint_limits(
    blend_path: str,
    meta_path: str,
    out_limits_path: str | None = None,
    monster_id: str = "monster",
    archetype: str = "humanoid",
) -> dict[str, Any]:
    """Headless Blender worker mode (`--mode probe_joint_limits`) that runs the Geometric & LBS
    Axis Probe on `rigged_pruned.blend` + `studio_rig_meta.json` and writes `joint_limits.json`.
    """
    require_bpy()
    bpy.ops.wm.open_mainfile(filepath=str(blend_path))
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    arm_objs = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    mesh_objs = [o for o in bpy.data.objects if o.type == "MESH"]
    arm_obj = arm_objs[0] if arm_objs else None
    mesh_obj = mesh_objs[0] if mesh_objs else None

    rig_skinning: dict[str, Any] | None = None
    if arm_obj is not None and mesh_obj is not None and isinstance(meta.get("bones"), dict):
        rig_skinning = extract_complete_rig_skinning(mesh_objs, arm_obj, sorted(meta["bones"]))

    profile = probe_rig_joint_limits(
        meta.get("bones", {}),
        monster_id=monster_id or str(meta.get("monster_id", "monster")),
        archetype=archetype or str(meta.get("archetype", "humanoid")),
        bbox_min=meta.get("bbox_min"),
        bbox_max=meta.get("bbox_max"),
        rig_skinning=rig_skinning,
        lbs_evaluator_fn=lbs_deform_vertices_numpy if rig_skinning is not None else None,
        stretch_metric_fn=compute_mesh_edge_stretch_metric if rig_skinning is not None else None,
    )
    target_limits = Path(out_limits_path) if out_limits_path else (Path(meta_path).parent / "joint_limits.json")
    target_limits.parent.mkdir(parents=True, exist_ok=True)
    if rig_skinning is not None:
        import hashlib

        skin_path = target_limits.with_name(target_limits.stem + "_rig_skinning.npz")
        arrays = {
            key: rig_skinning[key]
            for key in (
                "rest_verts",
                "start_verts",
                "start_matrices_world",
                "skin_indices",
                "skin_weights",
                "triangles",
                "rest_heads",
                "rest_R",
            )
            if key in rig_skinning
        }
        np.savez_compressed(skin_path, bone_names=np.asarray(rig_skinning["bone_names"]), **arrays)
        profile["rig_skinning"] = {
            "path": str(skin_path),
            "sha256": hashlib.sha256(skin_path.read_bytes()).hexdigest(),
            "blend_sha256": hashlib.sha256(Path(blend_path).read_bytes()).hexdigest(),
        }
    target_limits.write_text(json.dumps(profile, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[Joint Limits Probe Complete] Wrote {target_limits} ({len(profile.get('bones', {}))} bones)")
    return profile


def generate_stage2_synthetic_dataset(
    blend_path: str,
    meta_path: str,
    out_dir: str,
    num_samples: int = DEFAULT_SYNTH_SAMPLES,
    seed: int = 42,
    limits_path: str | None = None,
    boundary_exploration: bool = False,
) -> None:
    """Renders the Stage 2 synthetic dataset (default 5,000 stratified decoupled dual-view images)
    and verifies the dataset with `audit_pose_dataset_coverage`.
    """
    require_bpy()
    bpy.ops.wm.open_mainfile(filepath=str(blend_path))
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    joint_limits_profile, resolved_limits_path = _resolve_joint_limits_profile(
        meta, meta_path=meta_path, limits_path=limits_path
    )

    arm_obj = [o for o in bpy.data.objects if o.type == "ARMATURE"][0]
    mesh_objs = [o for o in bpy.data.objects if o.type == "MESH"]
    mesh_obj = mesh_objs[0] if mesh_objs else None
    studio = setup_dual_orthographic_studio(meta["bbox_min"], meta["bbox_max"])
    cam_f, cam_s, cam_r, calib = (
        studio["cam_front"],
        studio["cam_side"],
        studio.get("cam_right"),
        studio["calibration"],
    )
    meta["calibration"] = calib
    from studio_camera import export_cameras

    camera_names = dict(zip(calib["view_order"], [cam_s, cam_f, cam_r] if cam_r is not None else [cam_f, cam_s]))
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    export_cameras(out_path / "cameras.json", camera_names, calib["panel_width"], calib["panel_height"])
    img_dir = out_path / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    reader_v3 = rig_contract_v3_enabled() and meta.get("reader_contract") == "monster-reader-v3"
    if reader_v3:
        # The source's saved p0 is the generator's first frame, not the bind pose.
        for pbone in arm_obj.pose.bones:
            basis = meta["bones"].get(pbone.name, {}).get("pose_basis")
            if basis is not None:
                pbone.matrix_basis = Matrix(basis)
    else:
        for pbone in arm_obj.pose.bones:
            pbone.rotation_mode = "XYZ"
            pbone.rotation_euler = (0.0, 0.0, 0.0)
    bpy.context.view_layer.update()
    idle_name = idle_split_filename(
        calib["composite_width"],
        calib["composite_height"],
        enable_3view=(cam_r is not None),
    )
    render_split_screen_frame(cam_f, cam_s, out_path / idle_name, out_path, cam_right=cam_r)

    reader_v3 = rig_contract_v3_enabled() and meta.get("reader_contract") == "monster-reader-v3"
    video_calib = dict(calib)
    if reader_v3 and not boundary_exploration:
        studio = setup_dual_orthographic_studio(meta["bbox_min"], meta["bbox_max"], panel_w=896, panel_h=896)
        cam_f, cam_s, cam_r, calib = (
            studio["cam_front"],
            studio["cam_side"],
            studio.get("cam_right"),
            studio["calibration"],
        )
    enhanced = features_enabled()
    if reader_v3 and not enhanced:
        raise ValueError("V3 Reader requires depth/visibility labels enabled")
    dense_enabled = bool(enhanced and (reader_v3 or dense_surface_enabled()) and mesh_obj is not None)
    rig_skinning: dict[str, Any] | None = None
    dense_dir = out_path / "dense"
    dense_hm_h, dense_hm_w = dense_grid_shape(int(calib["panel_width"]), int(calib["panel_height"]))
    sorted_bones_for_skin = sorted(meta["bones"])
    if enhanced:
        from pose_visibility import SurfaceVisibilitySampler, randomize_studio_lighting

        calib["depth_scale"] = max(1e-4, float(np.max(np.array(meta["bbox_max"]) - np.array(meta["bbox_min"]))))
        calib["depth_reference"] = "fixed_studio_center"
        calib["camera_contract"] = (
            "monster-calibrated-camera-v1"
            if reader_v3
            else "left_minus_x_front_plus_y_right_plus_x_orthographic"
            if cam_r is not None
            else "front_plus_y_side_minus_x_orthographic"
        )
        calib["camera_world_matrices"] = {
            "front": [list(row) for row in cam_f.matrix_world],
            "side": [list(row) for row in cam_s.matrix_world],
        }
        if cam_r is not None:
            calib["camera_world_matrices"]["right"] = [list(row) for row in cam_r.matrix_world]
        if dense_enabled and mesh_obj is not None:
            dense_dir.mkdir(parents=True, exist_ok=True)
            rig_skinning = extract_complete_rig_skinning(mesh_objs, arm_obj, sorted_bones_for_skin)
            rig_skinning["rest_lengths"] = np.array([meta["bones"][n]["rest_length"] for n in sorted_bones_for_skin])
            rig_skinning["height"] = float(meta["bbox_max"][2] - meta["bbox_min"][2])
            np.savez_compressed(
                out_path / "rig_skinning.npz",
                bone_names=np.asarray(rig_skinning["bone_names"]),
                rest_verts=rig_skinning["rest_verts"],
                start_verts=rig_skinning["start_verts"],
                start_matrices_world=rig_skinning["start_matrices_world"],
                start_pose_basis=np.array([rig_skinning["pose_basis"][name] for name in sorted_bones_for_skin]),
                skin_indices=rig_skinning["skin_indices"],
                skin_weights=rig_skinning["skin_weights"],
                triangles=rig_skinning["triangles"],
                rest_heads=rig_skinning["rest_heads"],
                rest_R=rig_skinning["rest_R"],
                rest_lengths=rig_skinning["rest_lengths"],
                height=rig_skinning["height"],
            )
        meta["calibration"] = calib
        (out_path / "studio_rig_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        visibility = SurfaceVisibilitySampler(arm_obj, sorted(meta["bones"]), calib["depth_scale"])
    signature = dataset_signature(blend_path, meta_path, num_samples, seed)
    rng = random.Random(seed)
    light_rng = random.Random(seed + 10000)
    scene = bpy.context.scene
    if enhanced:
        scene.render.motion_blur_position = "CENTER"
    bones_meta = classify_rig_bones(
        meta["bones"],
        bbox_min=meta.get("bbox_min"),
        bbox_max=meta.get("bbox_max"),
    )
    if joint_limits_profile is not None:
        bones_meta = apply_joint_limits_profile(bones_meta, joint_limits_profile)
    bone_names = list(bones_meta.keys())
    records = []
    from reader_v3 import rasterize_dense_fields
    from reprojection_solver import surface_keypoints
    from studio_camera import Camera
    from video2rig_blender import StripRenderer, attach_reader_points

    extra_points = (
        surface_keypoints(bones_meta, sorted_bones_for_skin, rig_skinning)
        if (reader_v3 and keypoint_mode() == "video2rig")
        else []
    )
    camera_objects = dict(zip(calib["view_order"], [cam_s, cam_f, cam_r] if cam_r is not None else [cam_f, cam_s]))
    sampling_cameras = [
        Camera.from_blender(camera, calib["panel_width"], calib["panel_height"]) for camera in camera_objects.values()
    ]
    from strip_renderer import strip_settings

    strip = (
        StripRenderer(camera_objects, out_path, layout=calib.get("layout", "horizontal"))
        if not boundary_exploration
        and all(c.data.type == "ORTHO" for c in camera_objects.values())
        and strip_settings()["enabled"]
        else None
    )
    from pose_mesh_guard import PoseMeshGuard

    mesh_guard = PoseMeshGuard(mesh_objs, arm_obj, rig_skinning) if boundary_exploration and reader_v3 else None
    rejected_draws = []
    for idx in range(num_samples):
        use_blur = idx >= (num_samples // 2)
        arm_obj.animation_data_clear()
        arm_obj.animation_data_create()
        scene.frame_set(1)

        regime = (
            select_g2_boundary_regime(idx, rng, total_samples=num_samples)
            if boundary_exploration
            else select_pose_sampling_regime(idx, rng)
        )

        sample_events = {"motion_blur": use_blur} if reader_v3 else None
        for draw_attempt in range(128):
            sample_report = {}
            pose_f1 = sample_in_limit_pose(
                arm_obj,
                bones_meta,
                rng,
                sample_idx=idx,
                sample_root_location=bool(boundary_exploration or joint_limits_profile is not None),
                joint_limits_profile=joint_limits_profile,
                boundary_exploration=boundary_exploration,
                sampling_skin=rig_skinning if reader_v3 else None,
                sampling_cameras=sampling_cameras if reader_v3 else None,
                sampling_events=sample_events,
                sampling_report=sample_report,
            )
            pose_metrics = mesh_guard.evaluate() if mesh_guard is not None else None
            if pose_metrics is None or pose_metrics["passed"]:
                break
            rejected_draws.append(
                {
                    "sample_index": idx,
                    "attempt": draw_attempt,
                    "seed": seed,
                    "reason": "mesh_acceptance",
                    "metrics": pose_metrics,
                }
            )
        else:
            raise RuntimeError(f"G2 mesh acceptance exhausted 128 deterministic redraws for pose {idx + 1}")
        if reader_v3:
            regime = sample_report["sampling_regime"]
            sample_events = sample_report["events"]
        if enhanced and use_blur:
            # Symmetric shutter samples around the labeled pose at frame 1.
            # Put keyframes on both sides; labels always refer to the center pose.
            keyframe_pose_shutter(
                arm_obj,
                bones_meta,
                pose_f1,
                rng,
                reader_v3=reader_v3,
                events=sample_events,
                report=sample_report,
            )
            scene.render.use_motion_blur = True
            sampled_shutter = light_rng.uniform(0.35, 0.9)
            scene.render.motion_blur_shutter = 0.5 if strip is not None else sampled_shutter
        elif use_blur:
            for b_name, rot in pose_f1.items():
                pb = arm_obj.pose.bones[b_name]
                pb.rotation_euler = Euler(rot, "XYZ")
                pb.keyframe_insert(data_path="rotation_euler", frame=1)
            scene.frame_set(2)
            for b_name in bone_names:
                info = bones_meta[b_name]
                pb = arm_obj.pose.bones[b_name]
                if info.get("role") not in ("root", "spine") and not info.get("fixed_local") and rng.random() < 0.45:
                    lims = effective_sampling_limits_for_bone(info, enforce_anatomical_floor=True)
                    delta = [rng.uniform(-0.35, 0.35) for _ in range(3)]
                    if not pb.children and not bool(info.get("allow_leaf_twist", False)):
                        delta[1] = 0.0
                    rot2 = [float(np.clip(pose_f1[b_name][i] + delta[i], lims[i][0], lims[i][1])) for i in range(3)]
                    pb.rotation_euler = Euler(rot2, "XYZ")
                pb.keyframe_insert(data_path="rotation_euler", frame=2)
            scene.frame_set(1)
            scene.render.use_motion_blur = True
            scene.render.motion_blur_shutter = 0.5 if strip is not None else 0.65
        else:
            scene.render.use_motion_blur = False

        bpy.context.view_layer.update()
        lighting = randomize_studio_lighting(studio, light_rng) if enhanced else None
        bpy.context.view_layer.update()
        if enhanced:
            visibility.update()
        img_name = f"pose_{idx:05d}.jpg"
        if strip is not None:
            strip.enqueue(img_dir / img_name)
        else:
            render_split_screen_frame(cam_f, cam_s, img_dir / img_name, out_path, cam_right=cam_r)

        joints_gt = {}
        mw = arm_obj.matrix_world
        for b_name in bone_names:
            pb = arm_obj.pose.bones[b_name]
            head_w = mw @ pb.head
            tail_w = mw @ pb.tail
            uv_f_h, uv_s_h = project_3d_to_dual_ortho_pixels(head_w, calib)
            uv_f_t, uv_s_t = project_3d_to_dual_ortho_pixels(tail_w, calib)
            joints_gt[b_name] = {
                "head_3d": [round(float(head_w.x), 5), round(float(head_w.y), 5), round(float(head_w.z), 5)],
                "tail_3d": [round(float(tail_w.x), 5), round(float(tail_w.y), 5), round(float(tail_w.z), 5)],
                "front_uv_head": uv_f_h,
                "side_uv_head": uv_s_h,
                "front_uv_tail": uv_f_t,
                "side_uv_tail": uv_s_t,
                "euler_xyz": [round(float(x), 5) for x in pose_f1[b_name]],
            }
            if cam_r is not None:
                joints_gt[b_name]["right_uv_head"] = project_3d_to_right_ortho_pixels(head_w, calib)
                joints_gt[b_name]["right_uv_tail"] = project_3d_to_right_ortho_pixels(tail_w, calib)
            if enhanced:
                aux_cameras = [("front", cam_f), ("side", cam_s)]
                if cam_r is not None:
                    aux_cameras.append(("right", cam_r))
                for view, camera in aux_cameras:
                    for endpoint, point in (("head", head_w), ("tail", tail_w)):
                        joints_gt[b_name][f"{view}_{endpoint}_aux"] = visibility.label(point, b_name, camera, calib)
        record_item: dict[str, Any] = {
            "image": img_name,
            "motion_blur": use_blur,
            "sampling_regime": regime,
            "joints": joints_gt,
            "label_frame": 1,
            "shutter": float(scene.render.motion_blur_shutter) if use_blur else 0.0,
            "lighting": lighting,
            "v3_sampling": sample_report if reader_v3 else None,
        }
        reader_pts_3d = None
        reader_owners = None
        if reader_v3:
            reader_pts_3d, reader_owners = attach_reader_points(
                record_item, arm_obj, sorted_bones_for_skin, extra_points, camera_objects, visibility, calib
            )
            from reader_v3 import creature_crop_box
            from video2rig_blender import _evaluated_vertices_world

            surface = np.concatenate([_evaluated_vertices_world(obj) for obj in mesh_objs if not obj.hide_render])
            record_item["creature_crops"] = {
                view: creature_crop_box(camera.project(surface)).tolist()
                for view, camera in zip(camera_objects, sampling_cameras)
            }
        if dense_enabled and rig_skinning is not None:
            posed_heads = np.zeros((len(sorted_bones_for_skin), 3), dtype=np.float64)
            posed_R = np.zeros((len(sorted_bones_for_skin), 3, 3), dtype=np.float64)
            for b_idx, b_name in enumerate(sorted_bones_for_skin):
                pb = arm_obj.pose.bones[b_name]
                hw = mw @ pb.head
                rm = (mw @ pb.matrix).to_3x3()
                posed_heads[b_idx] = [float(hw.x), float(hw.y), float(hw.z)]
                posed_R[b_idx] = [[float(v) for v in row] for row in rm]
            posed_verts = lbs_deform_vertices_numpy(
                rig_skinning["rest_verts"],
                rig_skinning["skin_indices"],
                rig_skinning["skin_weights"],
                rig_skinning["rest_heads"],
                rig_skinning["rest_R"],
                posed_heads,
                posed_R,
            )
            dense_payload: dict[str, np.ndarray] = {}
            dense_views_to_render = ["front", "side"] + (["right"] if cam_r is not None else [])
            vis_mode = visibility_mode()
            for v_key in list(camera_objects) if reader_v3 else dense_views_to_render:
                if reader_v3:
                    v_cam = Camera.from_blender(camera_objects[v_key], calib["panel_width"], calib["panel_height"])
                    fields = rasterize_dense_fields(posed_verts, rig_skinning, v_cam)
                    for key, value in fields.items():
                        dense_payload[f"{v_key}_{key}"] = value
                    if reader_pts_3d is not None and reader_owners is not None and vis_mode in ("zbuffer", "hybrid"):
                        from reader_v3 import compute_zbuffer_visibility

                        zb_vis = compute_zbuffer_visibility(
                            posed_verts,
                            rig_skinning,
                            v_cam,
                            reader_pts_3d,
                            reader_owners,
                            bones_meta,
                            bone_names=sorted_bones_for_skin,
                        )
                        record_item["reader_points"][v_key]["zbuffer_visible"] = [bool(x > 0.5) for x in zb_vis]
                        if vis_mode == "zbuffer":
                            record_item["reader_points"][v_key]["visibility"] = [float(x) for x in zb_vis]
                    continue
                d_map = rasterize_ortho_dense_rest_map_numpy(
                    posed_verts,
                    rig_skinning["rest_verts"],
                    rig_skinning["triangles"],
                    calib,
                    view=v_key,
                    grid_w=dense_hm_w,
                    grid_h=dense_hm_h,
                )
                dense_payload[f"{v_key}_mask"] = (d_map["mask"] > 0.5).astype(np.uint8)
                dense_payload[f"{v_key}_rest_xyz"] = d_map["rest_xyz"].astype(np.float16)
            dense_file = f"pose_{idx:05d}_dense.npz"
            np.savez_compressed(dense_dir / dense_file, **dense_payload)
            record_item["dense_map"] = dense_file
        if pose_metrics is not None:
            record_item["metrics"] = pose_metrics
        records.append(record_item)

    if strip is not None:
        strip.flush()
    # Preserve the exact rendered sampling evidence even if a later audit fails.
    (out_path / "sampling_records.json").write_text(
        json.dumps(
            {
                "signature": signature,
                "seed": seed,
                "bones": bones_meta,
                "samples": records,
                "rejection_redraw_log": rejected_draws,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    from pose_sampling_v3 import sampling_audit_inputs

    audit_records, audit_meta = sampling_audit_inputs(records, bones_meta)
    coverage_audit = audit_pose_dataset_coverage(
        audit_records, audit_meta, enforce_anatomical_floor=not boundary_exploration
    )
    if boundary_exploration:
        coverage_audit["boundary_exploration_audit"] = audit_boundary_exploration_coverage(
            audit_records, audit_meta, joint_limits_profile=None if reader_v3 else joint_limits_profile
        )
    if resolved_limits_path is not None:
        coverage_audit["joint_limits_path"] = str(resolved_limits_path)
    with open(out_path / "pose_coverage_audit.json", "w", encoding="utf-8") as f:
        json.dump(coverage_audit, f, indent=2, ensure_ascii=False)
    if not coverage_audit.get("passed", False):
        raise RuntimeError(f"[Stage 2 Pose Coverage Audit Gate Failed] {coverage_audit.get('failures')}")

    kp_names = [n + "." + e for n in sorted_bones_for_skin for e in ("head", "tail")] + [
        p["name"] for p in extra_points
    ]
    if reader_v3 and export_npz_labels_enabled():
        from reader_v3 import export_video2rig_npz_labels

        export_video2rig_npz_labels(
            out_path, records, bones_meta, sorted_bones_for_skin, extra_points, calib, keypoint_names=kp_names
        )
    with open(out_path / "keypoints_gt.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "schema": DATASET_SCHEMA if enhanced else "monster-pose-legacy-v1",
                "signature": signature,
                "depth_visibility_enabled": enhanced,
                "render_pipeline": strip.stats
                if strip is not None
                else {"mode": "individual", "render_calls": num_samples * len(camera_objects)},
                "dense_surface_enabled": dense_enabled,
                "bone_names": sorted(bone_names),
                "visibility_method": "skin_weight_surface_proxy_v1" if enhanced else None,
                "joint_limits_schema": joint_limits_profile.get("schema")
                if isinstance(joint_limits_profile, dict)
                else None,
                "joint_limits_profile": joint_limits_profile,
                "coverage_audit": coverage_audit,
                "calibration": video_calib if reader_v3 else calib,
                "samples": records,
                "rejection_redraw_log": rejected_draws,
                "training_calibration": calib,
                "reader_contract": "monster-reader-v3" if reader_v3 else None,
                "start_pose_contract": "monster-start-pose-v1" if reader_v3 else None,
                "context_geometry_contract": "monster-context-pose-v1" if reader_v3 else None,
                "sampling_contract": "monster-calibrated-sampling-v2" if reader_v3 else None,
                "bones": bones_meta if reader_v3 else None,
                "idle_reference": idle_name,
                "extra_points": extra_points,
                "pipeline_feature_flags": pipeline_feature_flags(),
                "keypoint_names": kp_names,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )


def synthesize_stage4_exam_sequence(
    blend_path: str,
    meta_path: str,
    out_dir: str,
    total_frames: int = 96,
    key_step: int = 12,
    seed: int = 100,
    limits_path: str | None = None,
) -> None:
    """Synthesizes a smooth, continuous constrained random animation sequence (96 frames = 4s @ 24 FPS)."""
    require_bpy()
    bpy.ops.wm.open_mainfile(filepath=str(blend_path))
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    joint_limits_profile, _ = _resolve_joint_limits_profile(meta, meta_path=meta_path, limits_path=limits_path)

    arm_obj = [o for o in bpy.data.objects if o.type == "ARMATURE"][0]
    saved_calib = meta.get("calibration", {})
    saved_3view = (int(saved_calib.get("num_views", 2)) == 3) if "num_views" in saved_calib else None
    studio = setup_dual_orthographic_studio(
        meta["bbox_min"],
        meta["bbox_max"],
        panel_w=saved_calib.get("panel_width"),
        panel_h=saved_calib.get("panel_height"),
        enable_3view=saved_3view,
    )
    cam_f, cam_s, cam_r, calib = (
        studio["cam_front"],
        studio["cam_side"],
        studio.get("cam_right"),
        studio["calibration"],
    )

    rng = random.Random(seed)
    bones_meta = meta["bones"]
    from studio_camera import cameras_from_calibration

    exam_cameras = list(cameras_from_calibration(calib).values())
    exam_skin = (
        extract_complete_rig_skinning(
            [obj for obj in bpy.context.scene.objects if obj.type == "MESH"], arm_obj, sorted(bones_meta)
        )
        if meta.get("reader_contract") == "monster-reader-v3"
        else None
    )
    arm_obj.animation_data_clear()
    arm_obj.animation_data_create()

    for f_idx in range(0, total_frames + 1, key_step):
        bpy.context.scene.frame_set(f_idx)
        sample_in_limit_pose(
            arm_obj,
            bones_meta,
            rng,
            sample_idx=f_idx // max(1, key_step),
            joint_limits_profile=joint_limits_profile,
            sample_root_location=bool(joint_limits_profile is not None),
            sampling_skin=exam_skin,
            sampling_cameras=exam_cameras,
        )
        for pbone in arm_obj.pose.bones:
            pbone.keyframe_insert(data_path="rotation_euler", frame=f_idx)
            if (pbone.parent is None and joint_limits_profile is not None) or meta.get(
                "reader_contract"
            ) == "monster-reader-v3":
                pbone.keyframe_insert(data_path="location", frame=f_idx)

    if arm_obj.animation_data and arm_obj.animation_data.action:
        action = arm_obj.animation_data.action
        fcurves = list(getattr(action, "fcurves", ()))
        for layer in getattr(action, "layers", ()):
            for strip in getattr(layer, "strips", ()):
                for bag in getattr(strip, "channelbags", ()):
                    fcurves.extend(getattr(bag, "fcurves", ()))
        for fc in fcurves:
            for kp in fc.keyframe_points:
                kp.interpolation = "BEZIER"
                kp.handle_left_type = "AUTO_CLAMPED"
                kp.handle_right_type = "AUTO_CLAMPED"

    out_path = Path(out_dir)
    frames_dir = out_path / "exam_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    bpy.context.scene.render.use_motion_blur = True
    bpy.context.scene.render.motion_blur_shutter = 0.5

    gt_trajectory = []
    mw = arm_obj.matrix_world
    for f_idx in range(total_frames):
        bpy.context.scene.frame_set(f_idx)
        bpy.context.view_layer.update()
        frame_file = f"exam_{f_idx:04d}.jpg"
        render_split_screen_frame(cam_f, cam_s, frames_dir / frame_file, out_path, cam_right=cam_r)

        frame_bones = {}
        for b_name in bones_meta:
            pb = arm_obj.pose.bones[b_name]
            h_w = mw @ pb.head
            t_w = mw @ pb.tail
            rot_mat = (mw @ pb.matrix).to_3x3()
            frame_bones[b_name] = {
                "head_3d": [round(float(h_w.x), 5), round(float(h_w.y), 5), round(float(h_w.z), 5)],
                "tail_3d": [round(float(t_w.x), 5), round(float(t_w.y), 5), round(float(t_w.z), 5)],
                "rot_mat_world": [[round(float(v), 5) for v in row] for row in rot_mat],
            }
        gt_trajectory.append({"frame": f_idx, "image": frame_file, "bones": frame_bones})

    with open(out_path / "exam_gt.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "calibration": calib,
                "bones_meta": bones_meta,
                "joint_limits_profile": joint_limits_profile,
                "frames": gt_trajectory,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )


# ==============================================================================
# 4. Stage 6: Bounded Local-Euler + Multi-Child Observability IK & Savitzky-Golay Baker
# ==============================================================================


def euler_xyz_to_matrix_numpy(rx: float, ry: float, rz: float) -> np.ndarray:
    """Computes Blender's extrinsic `'XYZ'` PoseBone local rotation matrix `Rz(rz) @ Ry(ry) @ Rx(rx)`."""
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    return np.array(
        [
            [cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx],
            [sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx],
            [-sy, cy * sx, cy * cx],
        ],
        dtype=np.float64,
    )


def minimum_swing_matrix_numpy(curr_dir: np.ndarray, target_dir: np.ndarray) -> np.ndarray:
    """Computes the minimum-angle rotation matrix in SO(3) mapping `curr_dir -> target_dir`."""
    u = curr_dir / max(1e-8, float(np.linalg.norm(curr_dir)))
    v = target_dir / max(1e-8, float(np.linalg.norm(target_dir)))
    cross = np.cross(u, v)
    sin_a = float(np.linalg.norm(cross))
    cos_a = float(np.clip(np.dot(u, v), -1.0, 1.0))
    if sin_a < 1e-6:
        return np.eye(3, dtype=np.float64) if cos_a >= 0.0 else -np.eye(3, dtype=np.float64)
    axis = cross / sin_a
    K = np.array(
        [[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]],
        dtype=np.float64,
    )
    return np.eye(3, dtype=np.float64) + sin_a * K + (1.0 - cos_a) * (K @ K)


def solve_rx_rz_given_ry(d_loc: np.ndarray, ry: float = 0.0) -> tuple[float, float]:
    """Exact closed-form inverse of Blender's `'XYZ'` PoseBone local Euler matrix:
    `Rz(rz) @ Ry(ry) @ Rx(rx) @ [0, 1, 0]^T = d_loc`.
    Recovers the exact `(rx, rz)` pitch and yaw angles given longitudinal roll `ry`,
    automatically accounting for the Baker-Campbell-Hausdorff `1/2 * rx * rz` Euler coupling twist!
    """
    cy = math.cos(ry)
    sy = math.sin(ry)
    sx = float(np.clip(d_loc[2] / max(1e-6, cy), -1.0, 1.0))
    rx = math.asin(sx)
    cx = math.cos(rx)
    a = sy * sx
    b = cx
    sin_rz = a * float(d_loc[1]) - b * float(d_loc[0])
    cos_rz = a * float(d_loc[0]) + b * float(d_loc[1])
    rz = math.atan2(sin_rz, cos_rz)
    return rx, rz


def build_clamped_local_euler_rotation(
    d_loc: np.ndarray,
    ry: float,
    rx_lims: tuple[float, float] | list[float],
    rz_lims: tuple[float, float] | list[float],
) -> np.ndarray:
    """Constructs the PoseBone local rotation matrix `R_loc` whose Y-axis points along unit vector
    `d_loc` while locking longitudinal roll to `ry` and clamping `(rx, rz)` within anatomical limits
    (`rx_lims`, `rz_lims`) across both inverse-sine branches without any post-clamp `minimum_swing` override.
    """
    return build_bounded_local_euler_rotation(d_loc, ry, rx_lims, rz_lims)


def compute_swing_and_child_plane_twist_matrix(
    curr_dir: np.ndarray,
    target_dir: np.ndarray,
    curr_child_dir: np.ndarray | None = None,
    target_child_dir: np.ndarray | None = None,
    max_twist_rad: float = math.radians(6.0),
) -> np.ndarray:
    """Observability-damped Swing + Twist rotation matrix in SO(3).
    Uses smooth quadratic observability weighting near collinearity (`n_curr, n_targ > 0.16`)
    and a conservative anatomical twist cap so near-collinear limbs never snap by +/-32 deg.
    """
    v = target_dir / max(1e-8, float(np.linalg.norm(target_dir)))
    R_swing = minimum_swing_matrix_numpy(curr_dir, v)
    if curr_child_dir is None or target_child_dir is None or max_twist_rad <= 1e-6:
        return R_swing

    c_curr = R_swing @ (curr_child_dir / max(1e-8, float(np.linalg.norm(curr_child_dir))))
    c_targ = target_child_dir / max(1e-8, float(np.linalg.norm(target_child_dir)))

    p_curr = c_curr - np.dot(c_curr, v) * v
    p_targ = c_targ - np.dot(c_targ, v) * v
    n_curr = float(np.linalg.norm(p_curr))
    n_targ = float(np.linalg.norm(p_targ))
    if n_curr < 0.16 or n_targ < 0.16:
        return R_swing

    obs = min(1.0, ((min(n_curr, n_targ) - 0.16) / 0.25) ** 2)
    p_curr /= n_curr
    p_targ /= n_targ
    twist_cos = float(np.clip(np.dot(p_curr, p_targ), -1.0, 1.0))
    twist_sin = float(np.dot(v, np.cross(p_curr, p_targ)))
    twist_angle = float(np.clip(obs * math.atan2(twist_sin, twist_cos), -max_twist_rad, max_twist_rad))

    Kv = np.array(
        [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]],
        dtype=np.float64,
    )
    R_twist = np.eye(3, dtype=np.float64) + math.sin(twist_angle) * Kv + (1.0 - math.cos(twist_angle)) * (Kv @ Kv)
    return R_twist @ R_swing


def solve_bounded_bone_rotation_matrix(
    b_name: str,
    R_init: np.ndarray,
    frame_bones: dict[str, Any],
    bones_meta: dict[str, Any],
    rest_R: dict[str, np.ndarray],
    children_map: dict[str, list[str]],
    curr_ry_map: dict[str, float],
    prev_ry_map: dict[str, float],
    raw_obs_bones: dict[str, dict[str, Any]] | None = None,
) -> tuple[np.ndarray, float]:
    """Solves bone `b_name`'s 3x3 world rotation matrix `R_final` using Layer 3 Kind-Specific
    Solvers (`solve_bone_rotation_by_kind`) when taxonomy metadata is present, or falls back
    to Bounded Local-Euler + Multi-Child Observability & Rigid Child-Head Lever-Arm IK.
    """
    info = bones_meta.get(b_name, {})
    if "kind" in info or "fixed_local" in info:
        return solve_bone_rotation_by_kind(
            b_name=b_name,
            R_init=R_init,
            frame_bones=frame_bones,
            bones_meta=bones_meta,
            rest_R=rest_R,
            children_map=children_map,
            curr_ry_map=curr_ry_map,
            prev_ry_map=prev_ry_map,
            raw_obs_bones=raw_obs_bones,
        )
    b_data = frame_bones[b_name]
    h_b = np.array(b_data["head_3d"], dtype=np.float64)
    t_b = np.array(b_data["tail_3d"], dtype=np.float64)
    vec = t_b - h_b
    norm_v = float(np.linalg.norm(vec))
    if norm_v < 1e-7:
        return R_init.copy(), 0.0
    v = vec / norm_v
    d_loc = R_init.T @ v

    deg = math.radians
    default_lims = [[-deg(35), deg(45)], [-deg(5), deg(5)], [-deg(18), deg(18)]]
    lims = info.get("limits_rad", default_lims)
    rx_lims = (float(lims[0][0]), float(lims[0][1]))
    ry_lo, ry_hi = float(lims[1][0]), float(lims[1][1])
    rz_lims = (float(lims[2][0]), float(lims[2][1]))

    p_name = info.get("parent")
    corr = float(info.get("chain_corr", 0.0))
    ry_prior = (
        float(np.clip(corr * curr_ry_map.get(p_name, 0.0), ry_lo, ry_hi))
        if (corr > 0.0 and p_name in curr_ry_map)
        else 0.0
    )
    if b_name in prev_ry_map:
        ry_prior = 0.55 * prev_ry_map[b_name] + 0.45 * ry_prior

    valid_children = [c for c in children_map.get(b_name, []) if c in frame_bones and c in rest_R]
    if not valid_children or (ry_hi - ry_lo) < 1e-4:
        ry_best = 0.0 if not valid_children else ry_prior
        R_loc = build_clamped_local_euler_rotation(d_loc, ry_best, rx_lims, rz_lims)
        return R_init @ R_loc, ry_best

    rest_h_b = np.array(info.get("rest_head_world", h_b), dtype=np.float64)
    rest_t_b = np.array(info.get("rest_tail_world", t_b), dtype=np.float64)

    grid_ry = np.linspace(ry_lo, ry_hi, 11)
    best_ry = ry_prior
    best_cost = 1e18
    for ry_cand in grid_ry:
        ry_f = float(ry_cand)
        R_cand = R_init @ build_clamped_local_euler_rotation(d_loc, ry_f, rx_lims, rz_lims)
        cost = 1.25 * ((ry_f - ry_prior) ** 2)
        for c in valid_children:
            c_info = bones_meta.get(c, {})
            c_data = frame_bones[c]
            h_c = np.array(c_data["head_3d"], dtype=np.float64)
            t_c = np.array(c_data["tail_3d"], dtype=np.float64)

            # A) Disconnected child-head rigid lever-arm constraint (only when child head is offset from parent tail)
            if "rest_head_world" in c_info and "rest_head_world" in info and "rest_tail_world" in info:
                rest_h_c = np.array(c_info["rest_head_world"], dtype=np.float64)
                gap_rest = float(np.linalg.norm(rest_h_c - rest_t_b))
                if gap_rest > 0.008:
                    r_rest = rest_h_c - rest_h_b
                    r_curr = (R_cand @ rest_R[b_name].T) @ r_rest
                    r_targ = h_c - h_b
                    p_c = r_curr - np.dot(r_curr, v) * v
                    p_t = r_targ - np.dot(r_targ, v) * v
                    nc, nt = float(np.linalg.norm(p_c)), float(np.linalg.norm(p_t))
                    if nc > 0.015 and (0.45 * nc <= nt <= 1.85 * nc):
                        ang_diff = math.atan2(
                            float(np.dot(v, np.cross(p_c / nc, p_t / nt))),
                            float(np.clip(np.dot(p_c / nc, p_t / nt), -1.0, 1.0)),
                        )
                        w_lever = min(12.0, (nc / 0.06) ** 2)
                        cost += w_lever * (ang_diff**2)

            # B) Child shaft anatomical limit & hinge-plane constraint
            vec_c = t_c - h_c
            norm_c = float(np.linalg.norm(vec_c))
            if norm_c < 1e-6:
                continue
            v_c = vec_c / norm_c
            sin_perp = float(np.linalg.norm(v_c - np.dot(v_c, v) * v))
            if sin_perp > 0.16:
                c_lims = c_info.get("limits_rad", default_lims)
                R_c_init = R_cand @ (rest_R[b_name].T @ rest_R[c])
                d_c_loc = R_c_init.T @ v_c
                sx_c = float(np.clip(d_c_loc[2], -1.0, 1.0))
                rx1 = math.asin(sx_c)
                rx2 = (math.pi - rx1) if rx1 >= 0.0 else (-math.pi - rx1)
                c_best_pen = 1e18
                c_rz_span = float(c_lims[2][1]) - float(c_lims[2][0])
                for rxc in (rx1, rx2):
                    pen_x = max(0.0, float(c_lims[0][0]) - rxc) + max(0.0, rxc - float(c_lims[0][1]))
                    cxc = math.cos(rxc)
                    rzc = math.atan2(-cxc * float(d_c_loc[0]), cxc * float(d_c_loc[1]))
                    pen_z = max(0.0, float(c_lims[2][0]) - rzc) + max(0.0, rzc - float(c_lims[2][1]))
                    hinge_pull = 0.25 * (rzc**2) if c_rz_span <= math.radians(15.0) else 0.0
                    pen = (pen_x**2) + 8.0 * (pen_z**2) + hinge_pull
                    if pen < c_best_pen:
                        c_best_pen = pen
                cost += (sin_perp**2) * c_best_pen * 6.0

        if cost < best_cost:
            best_cost = cost
            best_ry = ry_f

    R_loc_best = build_clamped_local_euler_rotation(d_loc, best_ry, rx_lims, rz_lims)
    return R_init @ R_loc_best, best_ry


def mat_to_quat_wxyz_numpy(R: np.ndarray) -> np.ndarray:
    """Converts a 3x3 rotation matrix to a unit quaternion `[w, x, y, z]`."""
    tr = float(np.trace(R))
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif (R[0, 0] > R[1, 1]) and (R[0, 0] > R[2, 2]):
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    return q / max(1e-12, float(np.linalg.norm(q)))


def quat_wxyz_to_mat_numpy(q: np.ndarray) -> np.ndarray:
    """Converts a quaternion `[w, x, y, z]` to a 3x3 rotation matrix."""
    w, x, y, z = q / max(1e-12, float(np.linalg.norm(q)))
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def smooth_rotation_matrices_savgol(R_seq: np.ndarray, gaussian_passes: int = 1) -> np.ndarray:
    """Applies zero-phase 5-tap quadratic Savitzky-Golay filtering (`[-3, 12, 17, 12, -3]/35`)
    plus optional 3-tap Gaussian smoothing on antipodal-aligned unit quaternions.
    Preserves full motion amplitude while eliminating frame-to-frame high-frequency jitter.
    """
    T = R_seq.shape[0]
    if T < 5:
        return R_seq
    qs = np.zeros((T, 4), dtype=np.float64)
    for t in range(T):
        q = mat_to_quat_wxyz_numpy(R_seq[t])
        if t > 0 and float(np.dot(q, qs[t - 1])) < 0.0:
            q = -q
        qs[t] = q
    pad5 = np.pad(qs, ((2, 2), (0, 0)), mode="edge")
    qs = (-3.0 * pad5[:-4] + 12.0 * pad5[1:-3] + 17.0 * pad5[2:-2] + 12.0 * pad5[3:-1] - 3.0 * pad5[4:]) / 35.0
    for ts in range(T):
        qs[ts] /= max(1e-12, float(np.linalg.norm(qs[ts])))
    for _ in range(gaussian_passes):
        pad3 = np.pad(qs, ((1, 1), (0, 0)), mode="edge")
        qs = 0.22 * pad3[:-2] + 0.56 * pad3[1:-1] + 0.22 * pad3[2:]
        for ts in range(T):
            qs[ts] /= max(1e-12, float(np.linalg.norm(qs[ts])))
    out = np.zeros_like(R_seq)
    for t in range(T):
        out[t] = quat_wxyz_to_mat_numpy(qs[t])
    return out


def bake_3d_joints_to_animated_glb(
    blend_path: str,
    joints_3d_json: str,
    out_glb_path: str,
    fps: float | None = None,
    meta_path: str | None = None,
    limits_path: str | None = None,
) -> None:
    """Retargets triangulated 3D joint trajectories onto the Blender Armature in parent-to-child
    topological order using:
      1. Frame-start Rest-Pose Reset (eliminates multi-frame quaternion holonomy twist drift);
      2. Bounded Local-Euler + Multi-Child Observability & Rigid Child-Head Lever-Arm IK Solver;
      3. Zero-phase 5-Frame Quaternion Savitzky-Golay Temporal Filtering;
      4. Continuous Quaternion Sign Alignment (`q.dot(prev_q) >= 0`) for smooth glTF interpolation.
    """
    require_bpy()
    bpy.ops.wm.open_mainfile(filepath=str(blend_path))
    with open(joints_3d_json, "r", encoding="utf-8") as f:
        traj_data = json.load(f)
    from video_timing import VideoTiming, set_scene_fps

    timing = VideoTiming.from_trajectory(traj_data, 24 if fps is None else fps)
    if fps is not None and not math.isclose(float(fps), timing.fps, rel_tol=1e-9):
        raise ValueError("Explicit bake FPS differs from trajectory FPS")

    bones_meta: dict[str, Any] = {}
    if meta_path and Path(meta_path).exists():
        with open(meta_path, "r", encoding="utf-8") as f:
            bones_meta = json.load(f).get("bones", {})
    elif isinstance(traj_data.get("bones_meta"), dict):
        bones_meta = traj_data["bones_meta"]
    else:
        cand_meta = Path(blend_path).parent / "studio_rig_meta.json"
        if cand_meta.exists():
            with open(cand_meta, "r", encoding="utf-8") as f:
                bones_meta = json.load(f).get("bones", {})

    frames_list = traj_data["frames"]
    total_frames = len(frames_list)
    scene = bpy.context.scene
    set_scene_fps(scene, timing.fps)
    scene.frame_start = 0
    scene.frame_end = max(0, math.ceil(max((float(f.get("frame", i)) for i, f in enumerate(frames_list)), default=0)))

    arm_obj = [o for o in bpy.data.objects if o.type == "ARMATURE"][0]
    mesh_objs = [o for o in bpy.data.objects if o.type == "MESH"]
    if not bones_meta and mesh_objs:
        _, auto_meta = classify_anonymous_bones_and_assign_limits(mesh_objs[0], arm_obj, canonicalize_names=False)
        bones_meta = auto_meta.get("bones", {})

    arm_obj.animation_data_clear()
    arm_obj.animation_data_create()

    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="POSE")

    topo_bones: list[Any] = []
    visited: set[str] = set()

    def visit(pb: Any) -> None:
        if pb.name in visited:
            return
        if pb.parent:
            visit(pb.parent)
        visited.add(pb.name)
        topo_bones.append(pb)

    for pb in arm_obj.pose.bones:
        visit(pb)

    mw_arm = arm_obj.matrix_world
    mw_inv = mw_arm.inverted()

    rest_R: dict[str, np.ndarray] = {}
    children_map: dict[str, list[str]] = {pb.name: [c.name for c in pb.children] for pb in topo_bones}
    for pb in topo_bones:
        b_name = pb.name
        R0 = np.array((mw_arm @ pb.bone.matrix_local).to_3x3(), dtype=np.float64)
        rest_R[b_name] = R0
        info = bones_meta.setdefault(b_name, {})
        info.setdefault("parent", pb.parent.name if pb.parent else None)
        info["children"] = children_map[b_name]
        h_w = mw_arm @ pb.bone.head_local
        t_w = mw_arm @ pb.bone.tail_local
        info.setdefault("rest_head_world", [float(h_w.x), float(h_w.y), float(h_w.z)])
        info.setdefault("rest_tail_world", [float(t_w.x), float(t_w.y), float(t_w.z)])
        info.setdefault("rest_length", float((t_w - h_w).length))
        info.setdefault("rest_rot_mat_world", [[float(v) for v in row] for row in R0])

    bones_meta = classify_rig_bones(bones_meta)
    joint_limits_profile, _ = resolve_joint_limits_profile_from_paths(
        limits_path,
        meta_path,
        blend_path,
        joints_3d_json,
        fallback_profile=traj_data.get("joint_limits_profile") if isinstance(traj_data, dict) else None,
    )
    if joint_limits_profile is not None:
        bones_meta = apply_joint_limits_profile(bones_meta, joint_limits_profile)

    first_frame_bones = frames_list[0].get("bones", {}) if frames_list else {}
    any_precomputed_rot = any(
        isinstance(b_info, dict) and "rot_mat_world" in b_info for b_info in first_frame_bones.values()
    )
    if traj_data.get("reader_contract") == "monster-reader-v3":
        for frame in frames_list:
            for pb in topo_bones:
                observed = frame.get("bones", {}).get(pb.name, {})
                rotation = np.asarray(observed.get("rot_mat_world", []), float)
                head = np.asarray(observed.get("head_3d", []), float)
                if (
                    rotation.shape != (3, 3)
                    or head.shape != (3,)
                    or not np.isfinite(rotation).all()
                    or not np.isfinite(head).all()
                    or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-4)
                    or np.linalg.det(rotation) < 0.999
                ):
                    raise ValueError(f"V3 bake requires a finite world pose for {pb.name} in every frame")
    if total_frames > 0 and not any_precomputed_rot:
        sorted_bnames = sorted(bones_meta.keys())
        num_b = len(sorted_bnames)
        pts_3d = np.zeros((total_frames, 2 * num_b, 3), dtype=np.float64)
        trust = np.full((total_frames, 2 * num_b), 0.90, dtype=np.float64)
        for t_i, f_item in enumerate(frames_list):
            fb = f_item.get("bones", {})
            for b_i, bn in enumerate(sorted_bnames):
                b_obs = fb.get(bn, {})
                h3 = b_obs.get("head_3d", bones_meta[bn].get("rest_head_world", [0.0, 0.0, 0.0]))
                t3 = b_obs.get("tail_3d", bones_meta[bn].get("rest_tail_world", [0.0, 0.0, 0.04]))
                c_val = float(b_obs.get("confidence", 0.90))
                pts_3d[t_i, 2 * b_i] = h3
                pts_3d[t_i, 2 * b_i + 1] = t3
                trust[t_i, 2 * b_i] = c_val
                trust[t_i, 2 * b_i + 1] = c_val
        frames_solved, _ = reconstruct_frames_with_kind_solvers(
            pts_3d=pts_3d,
            trust=trust,
            bone_names=sorted_bnames,
            classified_bones=bones_meta,
        )
        frames_list = frames_solved

    # Step 1: Solve bounded world rotation matrices across all frames in topological order
    solved_world_R: dict[str, np.ndarray] = {
        pb.name: np.zeros((total_frames, 3, 3), dtype=np.float64) for pb in topo_bones
    }
    has_precomputed_rot = False
    prev_ry_map: dict[str, float] = {}
    for f_idx, frame_item in enumerate(frames_list):
        b_dict = frame_item["bones"]
        curr_ry_map: dict[str, float] = {}
        posed_R: dict[str, np.ndarray] = {}
        for pb in topo_bones:
            b_name = pb.name
            p_name = pb.parent.name if pb.parent else None
            if p_name and p_name in posed_R:
                R_init = posed_R[p_name] @ (rest_R[p_name].T @ rest_R[b_name])
            else:
                R_init = rest_R[b_name]
            if b_name not in b_dict:
                posed_R[b_name] = R_init
                solved_world_R[b_name][f_idx] = R_init
                continue
            if "rot_mat_world" in b_dict[b_name]:
                R_pre = np.array(b_dict[b_name]["rot_mat_world"], dtype=np.float64)
                if (
                    joint_limits_profile is not None
                    and b_name in bones_meta
                    and not (
                        traj_data.get("reader_contract") == "monster-reader-v3"
                        and (p_name is None or bones_meta[b_name].get("kind") == "root")
                    )
                ):
                    b_info = bones_meta[b_name]
                    if b_info.get("kind") == "rigid" or bool(b_info.get("fixed_local", False)):
                        R_pre = R_init
                        if traj_data.get("reader_contract") == "monster-reader-v3":
                            # Zero fitted DOF fixes a bone at its saved local
                            # basis, which need not be the identity bind pose.
                            R_pre = R_init @ np.asarray(b_info.get("pose_basis", np.eye(4)), dtype=float)[:3, :3]
                    elif "limits_rad" in b_info:
                        delta_pre = clamp_local_delta_euler(R_init.T @ R_pre, b_info["limits_rad"])
                        R_pre = R_init @ delta_pre
                posed_R[b_name] = R_pre
                solved_world_R[b_name][f_idx] = R_pre
                has_precomputed_rot = True
                continue
            R_final, ry_best = solve_bounded_bone_rotation_matrix(
                b_name=b_name,
                R_init=R_init,
                frame_bones=b_dict,
                bones_meta=bones_meta,
                rest_R=rest_R,
                children_map=children_map,
                curr_ry_map=curr_ry_map,
                prev_ry_map=prev_ry_map,
                raw_obs_bones=b_dict,
            )
            posed_R[b_name] = R_final
            curr_ry_map[b_name] = ry_best
            prev_ry_map[b_name] = ry_best
            solved_world_R[b_name][f_idx] = R_final

    # Step 2: Apply 5-frame Quaternion Savitzky-Golay temporal smoothing when not already smoothed
    if total_frames >= 5 and not has_precomputed_rot:
        for pb in topo_bones:
            b_name = pb.name
            depth = int(bones_meta.get(b_name, {}).get("depth", 1))
            passes = 1 if depth >= 2 else 0
            solved_world_R[b_name] = smooth_rotation_matrices_savgol(solved_world_R[b_name], gaussian_passes=passes)

    # Step 3: Bake smoothed world rotation matrices into Blender PoseBones
    prev_quats: dict[str, Any] = {}
    for f_idx, frame_item in enumerate(frames_list):
        bake_frame = float(frame_item.get("frame", f_idx))
        scene.frame_set(math.floor(bake_frame), subframe=bake_frame % 1)
        b_dict = frame_item["bones"]

        for pb in topo_bones:
            pb.rotation_mode = "QUATERNION"
            pb.rotation_quaternion = Quaternion((1.0, 0.0, 0.0, 0.0))
            if pb.parent is None:
                pb.location = Vector((0.0, 0.0, 0.0))
        bpy.context.view_layer.update()

        for pbone in topo_bones:
            b_name = pbone.name
            if b_name not in b_dict:
                continue
            head_gt = Vector(b_dict[b_name]["head_3d"])
            if traj_data.get("reader_contract") == "monster-reader-v3":
                target = Matrix.Identity(4)
                rotation = solved_world_R[b_name][f_idx]
                for row in range(3):
                    for col in range(3):
                        target[row][col] = float(rotation[row, col])
                target.translation = head_gt
                pbone.matrix = mw_inv @ target
                bpy.context.view_layer.update()
                quat = pbone.rotation_quaternion.copy()
                if b_name in prev_quats and quat.dot(prev_quats[b_name]) < 0:
                    quat = -quat
                    pbone.rotation_quaternion = quat
                prev_quats[b_name] = quat.copy()
                pbone.keyframe_insert(data_path="location", frame=bake_frame)
                pbone.keyframe_insert(data_path="rotation_quaternion", frame=bake_frame)
                continue
            if pbone.parent is None:
                delta_arm = mw_inv @ head_gt - pbone.bone.head_local
                pbone.location = pbone.bone.matrix_local.to_3x3().inverted() @ delta_arm
                pbone.keyframe_insert(data_path="location", frame=bake_frame)

            R_targ_w = solved_world_R[b_name][f_idx]
            R_curr_w = np.array((mw_arm @ pbone.matrix).to_3x3(), dtype=np.float64)
            R_local_delta = R_curr_w.T @ R_targ_w
            qw, qx, qy, qz = mat_to_quat_wxyz_numpy(R_local_delta)
            local_delta = Quaternion((float(qw), float(qx), float(qy), float(qz)))
            q_new = pbone.rotation_quaternion @ local_delta

            if b_name in prev_quats and q_new.dot(prev_quats[b_name]) < 0.0:
                q_new = -q_new
            prev_quats[b_name] = q_new.copy()

            pbone.rotation_quaternion = q_new
            pbone.keyframe_insert(data_path="rotation_quaternion", frame=bake_frame)
            bpy.context.view_layer.update()

    bpy.ops.object.mode_set(mode="OBJECT")
    Path(out_glb_path).parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=str(out_glb_path),
        export_format="GLB",
        export_animations=True,
        export_frame_range=True,
        export_force_sampling=traj_data.get("reader_contract") != "monster-reader-v3",
    )


def verify_exam_glb_roundtrip(
    baked_glb_path: str,
    exam_gt_json_path: str,
    out_report_path: str,
) -> dict[str, Any]:
    """Re-imports a baked Stage 4 exam `.glb` into Blender, steps through all frames, and computes
    BOTH the 3D Bone Vector Directional Error (`directional_mpjre_deg`) AND the Full SO(3) 3x3
    Rotation Matrix Geodesic Error (`full_rot_mpjre_deg`, including Axial Twist / Roll) against
    `exam_gt.json`.
    """
    require_bpy()
    with open(exam_gt_json_path, "r", encoding="utf-8") as f:
        gt_data = json.load(f)
    from video_timing import VideoTiming

    fps = VideoTiming.from_trajectory(gt_data).fps if gt_data.get("reader_contract") == "monster-reader-v3" else None
    _, arm_obj = load_glb_and_find_rig(baked_glb_path, fps=fps)

    dir_errors: dict[str, list[float]] = {}
    full_rot_errors: dict[str, list[float]] = {}
    non_leaf_rot_errors: dict[str, list[float]] = {}

    mw = arm_obj.matrix_world
    leaf_bones = {b.name for b in arm_obj.data.bones if len(b.children) == 0}

    for f_item in gt_data["frames"]:
        f_idx = float(f_item["frame"])
        bpy.context.scene.frame_set(math.floor(f_idx), subframe=f_idx % 1)
        bpy.context.view_layer.update()
        for b_name, b_gt in f_item["bones"].items():
            pb = arm_obj.pose.bones.get(b_name)
            if not pb:
                continue
            h_pr = mw @ pb.head
            t_pr = mw @ pb.tail
            v_pr = np.array([h_pr.x, h_pr.y, h_pr.z]) - np.array([t_pr.x, t_pr.y, t_pr.z])
            v_pr = -v_pr  # tail - head
            v_gt = np.array(b_gt["tail_3d"], dtype=np.float64) - np.array(b_gt["head_3d"], dtype=np.float64)
            n_gt = float(np.linalg.norm(v_gt))
            n_pr = float(np.linalg.norm(v_pr))
            if n_gt > 1e-6 and n_pr > 1e-6:
                cos_d = float(np.clip(np.dot(v_gt / n_gt, v_pr / n_pr), -1.0, 1.0))
                dir_errors.setdefault(b_name, []).append(math.degrees(math.acos(cos_d)))

            if "rot_mat_world" in b_gt:
                R_gt = np.array(b_gt["rot_mat_world"], dtype=np.float64)
                R_pr = np.array((mw @ pb.matrix).to_3x3(), dtype=np.float64)
                tr = float(np.clip((np.trace(R_gt.T @ R_pr) - 1.0) * 0.5, -1.0, 1.0))
                ang_so3 = math.degrees(math.acos(tr))
                full_rot_errors.setdefault(b_name, []).append(ang_so3)
                if b_name not in leaf_bones:
                    non_leaf_rot_errors.setdefault(b_name, []).append(ang_so3)

    per_bone_dir = {k: round(float(np.mean(v)), 3) for k, v in dir_errors.items()}
    per_bone_full = {k: round(float(np.mean(v)), 3) for k, v in full_rot_errors.items()}
    per_bone_non_leaf = {k: round(float(np.mean(v)), 3) for k, v in non_leaf_rot_errors.items()}

    dir_mpjre = round(float(np.mean(list(per_bone_dir.values()))), 3) if per_bone_dir else 999.0
    dir_max = round(float(np.max(list(per_bone_dir.values()))), 3) if per_bone_dir else 999.0
    full_mpjre = round(float(np.mean(list(per_bone_full.values()))), 3) if per_bone_full else dir_mpjre
    full_max = round(float(np.max(list(per_bone_full.values()))), 3) if per_bone_full else dir_max
    non_leaf_mpjre = round(float(np.mean(list(per_bone_non_leaf.values()))), 3) if per_bone_non_leaf else full_mpjre

    report = {
        "glb_roundtrip_verified": True,
        "baked_glb": str(baked_glb_path),
        "directional_mpjre_deg": dir_mpjre,
        "directional_max_bone_deg": dir_max,
        "full_rot_mpjre_deg": full_mpjre,
        "full_rot_max_bone_deg": full_max,
        "non_leaf_full_rot_mpjre_deg": non_leaf_mpjre,
        "exam_passed": (dir_mpjre < 3.5) and (non_leaf_mpjre < 3.5) and (full_max < 8.0),
        "per_bone_directional_deg": per_bone_dir,
        "per_bone_full_rot_deg": per_bone_full,
    }
    Path(out_report_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(
        f"[GLB Round-Trip Exam] Dir MPJRE={dir_mpjre:.2f}° | Full SO(3) MPJRE={full_mpjre:.2f}° "
        f"(Non-Leaf={non_leaf_mpjre:.2f}°, Max={full_max:.2f}°)"
    )
    return report


def _sanitize_preflight_meshes(meshes: list[Any]) -> list[dict[str, Any]]:
    """Automatically cleans loose vertices, wire edges, zero-area degenerate faces, and exact duplicate
    faces on the prepared copy without welding independent sheets or altering UVs/sharp normals.
    """
    import bmesh

    summaries: list[dict[str, Any]] = []
    for obj in meshes:
        bm = bmesh.new()
        try:
            bm.from_mesh(obj.data)
            initial_verts = len(bm.verts)
            initial_faces = len(bm.faces)
            removed_degenerate_faces = 0
            removed_duplicate_faces = 0
            removed_wire_edges = 0
            removed_loose_vertices = 0

            for _ in range(3):
                bm.verts.ensure_lookup_table()
                bm.edges.ensure_lookup_table()
                bm.faces.ensure_lookup_table()

                # Probe with the exact 1e-7 position weld used by _preflight_mesh_metrics
                bm_probe = bm.copy()
                try:
                    orig_layer = bm_probe.faces.layers.int.new("orig_idx")
                    bm_probe.faces.ensure_lookup_table()
                    for idx, f_p in enumerate(bm_probe.faces):
                        f_p[orig_layer] = idx
                    bmesh.ops.remove_doubles(bm_probe, verts=list(bm_probe.verts), dist=1e-7)
                    bm_probe.verts.ensure_lookup_table()
                    bm_probe.faces.ensure_lookup_table()
                    for index, vertex in enumerate(bm_probe.verts):
                        vertex.index = index
                    surviving_indices: set[int] = set()
                    probe_degen: set[int] = set()
                    probe_dup: set[int] = set()
                    seen_keys: set[tuple[int, ...]] = set()
                    for f_p in bm_probe.faces:
                        orig_idx = int(f_p[orig_layer])
                        surviving_indices.add(orig_idx)
                        key = tuple(sorted(v.index for v in f_p.verts))
                        if len(set(key)) < 3 or f_p.calc_area() <= 1e-12:
                            probe_degen.add(orig_idx)
                        elif key in seen_keys:
                            probe_dup.add(orig_idx)
                        else:
                            seen_keys.add(key)
                    collapsed_indices = set(range(len(bm.faces))) - surviving_indices
                    probe_degen |= collapsed_indices
                finally:
                    bm_probe.free()

                degen_faces = [bm.faces[idx] for idx in sorted(probe_degen) if idx < len(bm.faces)]
                dup_faces = [bm.faces[idx] for idx in sorted(probe_dup - probe_degen) if idx < len(bm.faces)]
                for face in bm.faces:
                    if face.calc_area() <= 1e-12 and face not in degen_faces and face not in dup_faces:
                        degen_faces.append(face)

                if degen_faces or dup_faces:
                    removed_degenerate_faces += len(degen_faces)
                    removed_duplicate_faces += len(dup_faces)
                    bmesh.ops.delete(bm, geom=degen_faces + dup_faces, context="FACES_ONLY")

                bm.edges.ensure_lookup_table()
                wire_edges = [e for e in bm.edges if e.is_wire]
                if wire_edges:
                    removed_wire_edges += len(wire_edges)
                    bmesh.ops.delete(bm, geom=wire_edges, context="EDGES")

                bm.verts.ensure_lookup_table()
                loose_verts = [v for v in bm.verts if not v.link_edges]
                if loose_verts:
                    removed_loose_vertices += len(loose_verts)
                    bmesh.ops.delete(bm, geom=loose_verts, context="VERTS")

                if not (degen_faces or dup_faces or wire_edges or loose_verts):
                    break

            modified = bool(
                removed_degenerate_faces
                or removed_duplicate_faces
                or removed_wire_edges
                or removed_loose_vertices
                or len(bm.verts) != initial_verts
                or len(bm.faces) != initial_faces
            )
            if modified:
                bm.to_mesh(obj.data)
                obj.data.update()
            summaries.append(
                {
                    "name": obj.name,
                    "modified": modified,
                    "initial_vertices": initial_verts,
                    "initial_faces": initial_faces,
                    "final_vertices": len(bm.verts),
                    "final_faces": len(bm.faces),
                    "removed_degenerate_faces": removed_degenerate_faces,
                    "removed_duplicate_faces": removed_duplicate_faces,
                    "removed_wire_edges": removed_wire_edges,
                    "removed_loose_vertices": removed_loose_vertices,
                }
            )
        finally:
            bm.free()
    bpy.context.view_layer.update()
    return summaries


def _preflight_mesh_metrics(meshes: list[Any]) -> list[dict[str, Any]]:
    """Measure topology without deleting intentional openings or altering the source."""
    import bmesh

    results = []
    for obj in meshes:
        bm = bmesh.new()
        try:
            bm.from_mesh(obj.data)
            # glTF splits vertices at UV/normal seams; audit coincident positions on a copy.
            raw_vertices = len(bm.verts)
            raw_non_manifold_edges = sum(len(e.link_faces) > 2 for e in bm.edges)
            raw_inconsistent_edges = sum(e.is_manifold and not e.is_contiguous for e in bm.edges)
            bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=1e-7)
            bm.verts.ensure_lookup_table()
            for index, vertex in enumerate(bm.verts):
                vertex.index = index
            seen, duplicate_faces = set(), 0
            for face in bm.faces:
                key = tuple(sorted(v.index for v in face.verts))
                duplicate_faces += int(key in seen)
                seen.add(key)
            components, visited = 0, set()
            for vertex in bm.verts:
                if vertex.index in visited:
                    continue
                components += 1
                stack = [vertex]
                visited.add(vertex.index)
                while stack:
                    v = stack.pop()
                    for edge in v.link_edges:
                        other = edge.other_vert(v)
                        if other.index not in visited:
                            visited.add(other.index)
                            stack.append(other)
            boundary_edges = sum(e.is_boundary for e in bm.edges)
            non_manifold_junctions = sum(len(e.link_faces) > 2 for e in bm.edges)
            inconsistent_winding_edges = sum(e.is_manifold and not e.is_contiguous for e in bm.edges)
            results.append(
                {
                    "name": obj.name,
                    "vertices": len(bm.verts),
                    "raw_gltf_vertices": raw_vertices,
                    "topology_position_weld_tolerance": 1e-7,
                    "faces": len(bm.faces),
                    "connected_components": components,
                    "boundary_edges": boundary_edges,
                    "non_manifold_junctions": non_manifold_junctions,
                    "inconsistent_winding_edges": inconsistent_winding_edges,
                    "raw_non_manifold_junctions": raw_non_manifold_edges,
                    "raw_inconsistent_winding_edges": raw_inconsistent_edges,
                    "requires_watertight_shell_fallback": bool(
                        boundary_edges > 0 or non_manifold_junctions > 0 or inconsistent_winding_edges > 0
                    ),
                    "loose_vertices": sum(not v.link_edges for v in bm.verts),
                    "wire_edges": sum(e.is_wire for e in bm.edges),
                    "degenerate_faces": sum(f.calc_area() <= 1e-12 for f in bm.faces),
                    "duplicate_faces": duplicate_faces,
                }
            )
        finally:
            bm.free()
    return results


def _preflight_bounds(meshes: list[Any]) -> tuple[np.ndarray, np.ndarray]:
    points = np.array([list(obj.matrix_world @ v.co) for obj in meshes for v in obj.data.vertices], dtype=np.float64)
    if not len(points) or not np.isfinite(points).all():
        raise ValueError("Preflight requires nonempty, finite mesh geometry")
    return points.min(axis=0), points.max(axis=0)


def _render_preflight_views(
    bmin: np.ndarray,
    bmax: np.ndarray,
    output: Path,
    *,
    color_type: str = "TEXTURE",
    prefix: str = "preflight",
) -> None:
    """Render real geometry with Blender only; no Pillow dependency or placeholder images."""
    scene = bpy.context.scene
    # Workbench is available in background Blender on CPU-only desktops as well as Colab.
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.display.shading.light = "STUDIO"
    scene.display.shading.color_type = color_type
    scene.display.shading.show_shadows = True
    scene.display.shading.show_cavity = True
    scene.display.shading.background_type = "WORLD"
    world = bpy.data.worlds.new(f"{prefix}_World")
    world.color = (0.035, 0.04, 0.055)
    scene.world = world
    width, height = 672, 768
    scene.render.resolution_x, scene.render.resolution_y = width, height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    center = (bmin + bmax) * 0.5
    scale = max(float(bmax[2] - bmin[2]), float(max(bmax[:2] - bmin[:2])) * height / width) * 1.2
    distance = max(scale * 3.0, 1.0)
    panels = []
    temp_cameras: list[tuple[Any, Any]] = []
    try:
        for name, offset in [("front", (0.0, -distance, 0.0)), ("side", (distance, 0.0, 0.0))]:
            data = bpy.data.cameras.new(f"{prefix}_" + name)
            data.type, data.ortho_scale = "ORTHO", scale
            data.sensor_fit, data.clip_start, data.clip_end = "VERTICAL", 0.001, distance * 4
            camera = bpy.data.objects.new(data.name, data)
            bpy.context.collection.objects.link(camera)
            temp_cameras.append((camera, data))
            camera.location = Vector(center) + Vector(offset)
            camera.rotation_euler = (Vector(center) - camera.location).to_track_quat("-Z", "Y").to_euler()
            scene.camera = camera
            scene.render.filepath = str(output.parent / (f"{prefix}_" + name + ".png"))
            bpy.ops.render.render(write_still=True)
            loaded = bpy.data.images.load(scene.render.filepath, check_existing=False)
            pixels = np.empty(width * height * 4, dtype=np.float32)
            loaded.pixels.foreach_get(pixels)
            panels.append(pixels.reshape(height, width, 4))
            bpy.data.images.remove(loaded)
        image = bpy.data.images.new(f"{prefix}_Front_Side", width=width * 2, height=height, alpha=True)
        image.pixels.foreach_set(np.concatenate(panels, axis=1).ravel())
        image.filepath_raw, image.file_format = str(output), "PNG"
        image.save()
        bpy.data.images.remove(image)
    finally:
        for cam_obj, cam_data in temp_cameras:
            bpy.data.objects.remove(cam_obj, do_unlink=True)
            bpy.data.cameras.remove(cam_data)


def _export_and_render_watertight_shell(
    shell: Any,
    meshes: list[Any],
    bmin: np.ndarray,
    bmax: np.ndarray,
    out_glb: Path,
    out_png: Path,
) -> dict[str, Any]:
    """Exports video2rig's smooth Blender OpenVDB Voxel Remesh watertight shell (`watertight_shell.glb`)
    and renders a 4-panel `preflight_watertight_shell.png` (1344x1536:
    Top-Left: Shell Front | Top-Right: Shell Side | Bottom-Left: Original Model 3/4 | Bottom-Right: Shell 3/4)
    using video2rig's NeutralClay (0.35, 0.55, 0.65, 1.0) material for Human-in-the-Loop review.
    """
    from skimage.measure import marching_cubes

    if (
        getattr(shell, "remesh_verts", None) is not None
        and getattr(shell, "remesh_faces", None) is not None
        and len(shell.remesh_verts) >= 3
        and len(shell.remesh_faces) >= 1
    ):
        verts = np.asarray(shell.remesh_verts, dtype=float)
        faces = np.asarray(shell.remesh_faces, dtype=int)
        method = "blender_voxel_remesh"
    else:
        verts, faces, _, _ = marching_cubes(shell.solid.astype(float), level=0.5)
        verts = shell.origin + verts * shell.step
        faces = faces.astype(int)
        method = "marching_cubes_fallback"

    shell_data = bpy.data.meshes.new("WatertightShellMesh")
    shell_data.from_pydata(verts.tolist(), [], faces.tolist())
    shell_data.update()
    clay_mat = bpy.data.materials.new(name="NeutralClay")
    if getattr(clay_mat, "node_tree", None) is None:
        clay_mat.use_nodes = True
    bsdf = clay_mat.node_tree.nodes.get("Principled BSDF") if clay_mat.node_tree else None
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (0.35, 0.55, 0.65, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.6
    clay_mat.diffuse_color = (0.35, 0.55, 0.65, 1.0)
    shell_data.materials.append(clay_mat)
    shell_obj = bpy.data.objects.new("WatertightShell", shell_data)
    shell_obj.color = (0.35, 0.55, 0.65, 1.0)
    bpy.context.collection.objects.link(shell_obj)

    orig_hide = [(obj, obj.hide_render) for obj in meshes]
    has_textures = any(
        obj.data.materials
        and any(
            mat and getattr(mat, "node_tree", None) and any(n.type == "TEX_IMAGE" for n in mat.node_tree.nodes)
            for mat in obj.data.materials
        )
        for obj in meshes
    )
    temp_cameras: list[tuple[Any, Any]] = []
    try:
        bpy.ops.object.select_all(action="DESELECT")
        shell_obj.select_set(True)
        bpy.context.view_layer.objects.active = shell_obj
        out_glb.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.export_scene.gltf(
            filepath=str(out_glb),
            export_format="GLB",
            export_animations=False,
            use_selection=True,
        )

        scene = bpy.context.scene
        scene.render.engine = "BLENDER_WORKBENCH"
        scene.display.shading.light = "STUDIO"
        scene.display.shading.show_shadows = True
        scene.display.shading.show_cavity = True
        scene.display.shading.show_backface_culling = False
        scene.display.shading.background_type = "WORLD"
        world = bpy.data.worlds.new("PreflightShellWorld")
        world.color = (0.05, 0.05, 0.06)
        scene.world = world
        width, height = 672, 768
        scene.render.resolution_x, scene.render.resolution_y = width, height
        scene.render.resolution_percentage = 100
        scene.render.image_settings.file_format = "PNG"
        center = (bmin + bmax) * 0.5
        scale = max(float(bmax[2] - bmin[2]), float(max(bmax[:2] - bmin[:2])) * height / width) * 1.2
        distance = max(scale * 3.0, 1.0)
        panels: dict[str, np.ndarray] = {}
        cam_specs = [
            ("front", (0.0, -distance, 0.0), True),
            ("side", (distance, 0.0, 0.0), True),
            ("source_three_quarter", (distance * 0.7, -distance * 0.9, distance * 0.4), False),
            ("three_quarter", (distance * 0.7, -distance * 0.9, distance * 0.4), True),
        ]
        for name, offset, show_shell in cam_specs:
            for obj, _ in orig_hide:
                obj.hide_render = bool(show_shell)
            shell_obj.hide_render = not bool(show_shell)
            scene.display.shading.color_type = "OBJECT" if show_shell else ("TEXTURE" if has_textures else "MATERIAL")
            bpy.context.view_layer.update()
            data = bpy.data.cameras.new("PreflightShell_" + name)
            data.type, data.ortho_scale = "ORTHO", scale
            data.sensor_fit, data.clip_start, data.clip_end = "VERTICAL", 0.001, distance * 4
            camera = bpy.data.objects.new(data.name, data)
            bpy.context.collection.objects.link(camera)
            temp_cameras.append((camera, data))
            camera.location = Vector(center) + Vector(offset)
            camera.rotation_euler = (Vector(center) - camera.location).to_track_quat("-Z", "Y").to_euler()
            scene.camera = camera
            scene.render.filepath = str(out_png.parent / ("preflight_shell_" + name + ".png"))
            bpy.ops.render.render(write_still=True)
            loaded = bpy.data.images.load(scene.render.filepath, check_existing=False)
            pixels = np.empty(width * height * 4, dtype=np.float32)
            loaded.pixels.foreach_get(pixels)
            panels[name] = pixels.reshape(height, width, 4)
            bpy.data.images.remove(loaded)

        # Blender image pixel origin is bottom-left:
        # bottom row = [source_three_quarter | three_quarter], top row = [front | side]
        top_row = np.concatenate([panels["front"], panels["side"]], axis=1)
        bottom_row = np.concatenate([panels["source_three_quarter"], panels["three_quarter"]], axis=1)
        grid = np.concatenate([bottom_row, top_row], axis=0)
        image = bpy.data.images.new("Preflight_Watertight_Shell", width=width * 2, height=height * 2, alpha=True)
        image.pixels.foreach_set(grid.ravel())
        image.filepath_raw, image.file_format = str(out_png), "PNG"
        image.save()
        bpy.data.images.remove(image)
    finally:
        for cam_obj, cam_data in temp_cameras:
            bpy.data.objects.remove(cam_obj, do_unlink=True)
            bpy.data.cameras.remove(cam_data)
        for obj, hidden in orig_hide:
            obj.hide_render = hidden
        bpy.data.objects.remove(shell_obj, do_unlink=True)
        bpy.data.meshes.remove(shell_data)
        if clay_mat.name in bpy.data.materials and clay_mat.users == 0:
            bpy.data.materials.remove(clay_mat)
        bpy.context.view_layer.update()
    return {
        "method": method,
        "mesh_glb_path": str(out_glb),
        "preview_image_path": str(out_png),
        "preview_panels": [
            "top_left: shell_front",
            "top_right: shell_side",
            "bottom_left: source_three_quarter",
            "bottom_right: shell_three_quarter",
        ],
        "shell_mesh_vertices": int(len(verts)),
        "shell_mesh_faces": int(len(faces)),
    }


def _preflight_scene_meshes() -> list[Any]:
    # glTF imports hidden bone display meshes into the scene. They are not model geometry.
    shapes = {
        pb.custom_shape
        for arm in bpy.context.scene.objects
        if arm.type == "ARMATURE"
        for pb in arm.pose.bones
        if pb.custom_shape is not None
    }
    return [
        obj for obj in bpy.context.scene.objects if obj.type == "MESH" and obj not in shapes and not obj.hide_render
    ]


def sop_preflight_check(
    input_glb: str,
    out_dir: str,
    monster_id: str = "monster",
    *,
    out_glb: str | None = None,
    out_report: str | None = None,
    yaw_deg: float = 0.0,
    canonicalize_existing_rig: bool = True,
) -> dict[str, Any]:
    """Export, reimport, measure and render the actual prepared input before U1."""
    require_bpy()
    clear_scene()
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    export_path = Path(out_glb or out_p / "rig_input_variant.glb")
    report_path = Path(out_report or out_p / "bpy_preflight.json")
    bpy.ops.import_scene.gltf(filepath=str(input_glb))
    bpy.context.view_layer.update()
    meshes = _preflight_scene_meshes()
    arms = [o for o in bpy.context.scene.objects if o.type == "ARMATURE"]
    if not meshes:
        raise ValueError("No MESH objects found in preflight input")
    # A complete, packed source backup precedes normalization and any bone renaming.
    bpy.ops.file.pack_all()
    bpy.ops.wm.save_as_mainfile(filepath=str(out_p / "decorations_backup.blend"), compress=False)
    decorations = [
        o.name
        for o in meshes
        if any(
            k in o.name.lower()
            for k in ("armor", "cape", "cloak", "pendant", "horn", "ornament", "weapon", "hair", "skirt", "ribbon")
        )
    ]
    manifest = {
        "monster_id": monster_id,
        "source_model": str(input_glb),
        "backup": "decorations_backup.blend",
        "detached_decorations": [],
        "review_candidates": decorations,
        "note": "No semantic parts removed automatically; inspect candidates against the complete backup.",
    }
    (out_p / "decoration_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    yaw = Matrix.Rotation(math.radians(yaw_deg), 4, "Z")
    roots = [o for o in bpy.context.scene.objects if o.parent is None]
    for root in roots:
        root.matrix_world = yaw @ root.matrix_world
    bpy.context.view_layer.update()
    bmin, bmax = _preflight_bounds(meshes)
    offset = Vector((-float((bmin[0] + bmax[0]) / 2), -float((bmin[1] + bmax[1]) / 2), -float(bmin[2])))
    for root in roots:
        root.matrix_world = Matrix.Translation(offset) @ root.matrix_world
    bpy.context.view_layer.update()
    if not arms:
        # Freeze each world matrix before detaching parents; keep all split parts assembled.
        transforms = [(o, o.matrix_world.copy()) for o in meshes]
        for obj, world_matrix in transforms:
            obj.parent = None
            obj.data = obj.data.copy()
            obj.data.transform(world_matrix)
            obj.matrix_world = Matrix.Identity(4)
            obj.data.update()
        bpy.context.view_layer.update()
    sanitization = _sanitize_preflight_meshes(meshes)
    rig_meta = {}
    for arm in arms:
        _, meta = classify_anonymous_bones_and_assign_limits(
            meshes[0], arm, prune_digits=False, canonicalize_names=False
        )
        if canonicalize_existing_rig:
            rename = canonicalize_rig_bone_names_in_blender(arm, meshes, meta["bones"])
            meta["canonical_rename_map"] = rename
            meta["bones"] = {
                rename.get(k, k): {
                    **v,
                    "legacy_name": k,
                    "parent": rename.get(v.get("parent"), v.get("parent")),
                    "children": [rename.get(c, c) for c in v.get("children", [])],
                }
                for k, v in meta["bones"].items()
            }
        rig_meta[arm.name] = meta
    if arms:
        (out_p / "studio_rig_meta.json").write_text(
            json.dumps({"schema_version": 2, "armatures": rig_meta}, indent=2), encoding="utf-8"
        )
    bmin_before, bmax_before = _preflight_bounds(meshes)
    export_path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.object.select_all(action="DESELECT")
    for obj in [*meshes, *arms]:
        obj.select_set(True)
        parent = obj.parent
        while parent is not None:
            parent.select_set(True)
            parent = parent.parent
    bpy.ops.export_scene.gltf(
        filepath=str(export_path), export_format="GLB", export_animations=True, use_selection=True
    )
    # All checks and views below concern the exported input, not just the source scene.
    clear_scene()
    bpy.ops.import_scene.gltf(filepath=str(export_path))
    bpy.context.view_layer.update()
    meshes = _preflight_scene_meshes()
    arms = [o for o in bpy.context.scene.objects if o.type == "ARMATURE"]
    post_roundtrip_sanitization = _sanitize_preflight_meshes(meshes)
    if any(item["modified"] for item in post_roundtrip_sanitization):
        for s_item, p_item in zip(sanitization, post_roundtrip_sanitization):
            s_item["modified"] = bool(s_item["modified"] or p_item["modified"])
            s_item["final_vertices"] = p_item["final_vertices"]
            s_item["final_faces"] = p_item["final_faces"]
            for k in (
                "removed_degenerate_faces",
                "removed_duplicate_faces",
                "removed_wire_edges",
                "removed_loose_vertices",
            ):
                s_item[k] += p_item[k]
        bpy.ops.object.select_all(action="DESELECT")
        for obj in [*meshes, *arms]:
            obj.select_set(True)
            parent = obj.parent
            while parent is not None:
                parent.select_set(True)
                parent = parent.parent
        bpy.ops.export_scene.gltf(
            filepath=str(export_path), export_format="GLB", export_animations=True, use_selection=True
        )
        clear_scene()
        bpy.ops.import_scene.gltf(filepath=str(export_path))
        bpy.context.view_layer.update()
        meshes = _preflight_scene_meshes()
        arms = [o for o in bpy.context.scene.objects if o.type == "ARMATURE"]
    from video2rig_blender import export_shell

    bmin, bmax = _preflight_bounds(meshes)
    shell_path = out_p / "shell.npz"
    shell_glb_path = out_p / "watertight_shell.glb"
    shell_png_path = out_p / "preflight_watertight_shell.png"
    if any(len(o.data.polygons) > 0 for o in meshes):
        shell, _, _ = export_shell(meshes, shell_path)
        surface_voxels = int(np.count_nonzero(shell.surface))
        solid_voxels = int(np.count_nonzero(shell.solid))
        shell_render_info = _export_and_render_watertight_shell(
            shell,
            meshes,
            bmin,
            bmax,
            shell_glb_path,
            shell_png_path,
        )
        watertight_shell_info = {
            "path": str(shell_path),
            **shell_render_info,
            "voxel_size": float(shell.step),
            "grid_shape": [int(x) for x in shell.solid.shape],
            "surface_voxels": surface_voxels,
            "solid_voxels": solid_voxels,
            "watertight_ready": bool(
                surface_voxels > 0 and solid_voxels > 0 and shell_render_info["shell_mesh_faces"] > 0
            ),
        }
    else:
        np.savez_compressed(
            shell_path, thin=np.zeros((1, 1, 1), dtype=np.uint8), solid=np.zeros((1, 1, 1), dtype=np.uint8)
        )
        watertight_shell_info = {
            "path": str(shell_path),
            "mesh_glb_path": None,
            "preview_image_path": None,
            "shell_mesh_vertices": 0,
            "shell_mesh_faces": 0,
            "voxel_size": 0.0,
            "grid_shape": [1, 1, 1],
            "surface_voxels": 0,
            "solid_voxels": 0,
            "watertight_ready": False,
        }
    metrics = _preflight_mesh_metrics(meshes)
    bone_names = [b.name for arm in arms for b in arm.data.bones]
    validation = (
        validate_canonical_rig_bone_names(bone_names)
        if arms
        else {"valid": True, "total_bones": 0, "non_canonical_bones": [], "status": "not_applicable"}
    )
    clean_geometry_ok = all(
        m["faces"] > 0
        and not any(
            m[k]
            for k in (
                "loose_vertices",
                "wire_edges",
                "degenerate_faces",
                "duplicate_faces",
            )
        )
        for m in metrics
    )
    strict_surface_manifold = all(
        not any(m[k] for k in ("non_manifold_junctions", "inconsistent_winding_edges")) for m in metrics
    )
    watertight_shell_fallback_active = bool(
        any(m["boundary_edges"] or m["non_manifold_junctions"] or m["inconsistent_winding_edges"] for m in metrics)
    )
    geometry_ok = bool(clean_geometry_ok and (strict_surface_manifold or watertight_shell_info["watertight_ready"]))
    tolerance = max(float(max(bmax - bmin)) * 1e-5, 1e-5)
    roundtrip_ok = bool(
        np.allclose(bmin, bmin_before, atol=tolerance, rtol=0)
        and np.allclose(bmax, bmax_before, atol=tolerance, rtol=0)
    )
    origin_ok = bool(abs(bmin[2]) <= tolerance and np.all(np.abs((bmin[:2] + bmax[:2]) * 0.5) <= tolerance))
    _render_preflight_views(bmin, bmax, out_p / "preflight_front_side.png")
    checks = {
        "origin_and_transforms_ok": origin_ok,
        "glb_roundtrip_verified": roundtrip_ok,
        "topology_independence_checked": True,
        "mesh_quality_checked": True,
        "mesh_quality_ok": geometry_ok,
        "strict_surface_manifold": strict_surface_manifold,
        "watertight_shell_ready": watertight_shell_info["watertight_ready"],
        "watertight_shell_rendered": bool(watertight_shell_info.get("preview_image_path")),
        "watertight_shell_checked": False,
        "watertight_shell_fallback_active": watertight_shell_fallback_active,
        "front_side_rendered": True,
        "front_side_occlusion_checked": False,
        "pose_orientation_checked": False,
        "side_limb_occlusion_ratio": None,
        "bone_naming_validation": validation,
    }
    report = {
        "schema_version": 2,
        "monster_id": monster_id,
        "mesh_count": len(meshes),
        "armature_count": len(arms),
        "bone_names": bone_names,
        "bbox_min": bmin.tolist(),
        "bbox_max": bmax.tolist(),
        "mesh_sanitization": sanitization,
        "watertight_shell": watertight_shell_info,
        "mesh_metrics": metrics,
        "checks": checks,
        "bone_naming_validation": validation,
        "automatic_ready": geometry_ok and roundtrip_ok and origin_ok and validation["valid"],
        "visual_review_required": True,
        "human_in_the_loop_required": True,
        "render_engine": "BLENDER_WORKBENCH",
        "limitations": [
            "Boundary edges and multi-sheet junctions are backed by the automatic watertight voxel shell (shell.npz / watertight_shell.glb) and 100^3 outer-shell Bone Heat fallback; show preflight_front_side.png and preflight_watertight_shell.png to the user for Human-in-the-Loop confirmation before U1 upload.",
            "Pose, anatomical occlusion, welded decorations, watertight shell integrity and internal faces require visual inspection and user confirmation; no limb occlusion ratio was inferred.",
        ],
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


_G1_KIND_RGBA: dict[str, tuple[float, float, float, float]] = {
    "ROOT": (0.96, 0.62, 0.04, 1.0),
    "RIGID": (0.66, 0.33, 0.97, 1.0),
    "SPINE": (0.22, 0.74, 0.97, 1.0),
    "NECK": (0.22, 0.78, 0.96, 1.0),
    "HEAD": (0.20, 0.83, 0.60, 1.0),
    "JAW": (0.98, 0.44, 0.52, 1.0),
    "LIMB": (0.38, 0.65, 0.98, 1.0),
    "ARM": (0.98, 0.36, 0.36, 1.0),
    "LEG": (0.62, 0.45, 1.00, 1.0),
    "FLEG": (0.98, 0.45, 0.68, 1.0),
    "HLEG": (0.45, 0.65, 1.00, 1.0),
    "WING": (0.51, 0.55, 0.97, 1.0),
    "FLEX": (0.96, 0.45, 0.71, 1.0),
    "TAIL": (0.18, 0.83, 0.75, 1.0),
    "DIGIT": (0.98, 0.80, 0.08, 1.0),
    "TENT": (0.85, 0.40, 0.92, 1.0),
    "CAPE": (0.95, 0.80, 0.35, 1.0),
    "HAIR": (0.95, 0.80, 0.35, 1.0),
    "FIN": (0.35, 0.90, 0.82, 1.0),
    "EAR": (0.98, 0.70, 0.40, 1.0),
    "EXT": (0.75, 0.78, 0.84, 1.0),
}

_G1_CANDIDATE_BADGE_RGB: tuple[tuple[float, float, float], ...] = (
    (0.24, 0.82, 0.56),
    (0.32, 0.68, 0.98),
    (0.98, 0.68, 0.24),
    (0.86, 0.46, 0.98),
)


def _ensure_armature_modifier(mesh_obj: Any, arm_obj: Any) -> None:
    """Ensures `mesh_obj` has an active ARMATURE modifier pointing to `arm_obj`."""
    for mod in mesh_obj.modifiers:
        if mod.type == "ARMATURE":
            if mod.object is None:
                mod.object = arm_obj
            return
    mod = mesh_obj.modifiers.new(name="Armature", type="ARMATURE")
    mod.object = arm_obj


def _evaluate_candidate_rig_geometry(
    mesh_objs: list[Any],
    arm_obj: Any,
    source_path: str,
) -> dict[str, Any]:
    """Evaluates a candidate rig across all its scene meshes without destroying independent sub-meshes."""
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    bvhs = [
        (m, m.matrix_world.inverted(), BVHTree.FromObject(m, depsgraph)) for m in mesh_objs if len(m.data.polygons) > 0
    ]
    mw_arm = arm_obj.matrix_world

    verts_w = [m.matrix_world @ v.co for m in mesh_objs for v in m.data.vertices]
    if not verts_w:
        return {"path": str(source_path), "valid": False, "score": -999.0, "reason": "Empty mesh vertices"}
    zs = np.array([v.z for v in verts_w], dtype=np.float64)
    xs = np.array([v.x for v in verts_w], dtype=np.float64)
    ys = np.array([v.y for v in verts_w], dtype=np.float64)
    z_min, z_max = float(zs.min()), float(zs.max())
    height = max(1e-4, z_max - z_min)
    surface_tol = 0.028 * height

    bones = arm_obj.data.bones
    if len(bones) < 4:
        return {"path": str(source_path), "valid": False, "score": -999.0, "reason": "Too few bones (<4)"}

    def _inside_any_mesh(pt_world: Any, tol: float) -> bool:
        for _, mw_inv, bvh in bvhs:
            if is_point_inside_or_near_mesh(bvh, mw_inv @ pt_world, tol):
                return True
        return False

    total_samples = 0
    outside_samples = 0
    protruding_bones: list[str] = []
    air_bridging_bones: list[str] = []

    for bone in bones:
        h_w = mw_arm @ bone.head_local
        t_w = mw_arm @ bone.tail_local
        b_len = float((t_w - h_w).length)
        bone_out = 0
        mid_out = 0
        for idx_a, alpha in enumerate(np.linspace(0.15, 0.92, 6)):
            pt_w = h_w.lerp(t_w, float(alpha))
            total_samples += 1
            if not _inside_any_mesh(pt_w, surface_tol):
                outside_samples += 1
                bone_out += 1
                if 1 <= idx_a <= 4:
                    mid_out += 1
        head_in = _inside_any_mesh(h_w, surface_tol * 1.4)
        tail_in = _inside_any_mesh(t_w, surface_tol * 1.4)
        if head_in and tail_in and mid_out >= 3 and b_len > 0.18 * height:
            air_bridging_bones.append(bone.name)
        elif bone_out >= 4 or not tail_in:
            protruding_bones.append(bone.name)

    outside_ratio = outside_samples / max(1, total_samples)
    y_mid = float(0.5 * (ys.min() + ys.max()))
    bone_pts = [mw_arm @ b.tail_local for b in bones] + [mw_arm @ b.head_local for b in bones]

    quadrants_covered = 0
    for x_sign in (-1.0, 1.0):
        for is_front in (True, False):
            mask = (xs * x_sign > 0.04 * height) & ((ys < y_mid) if is_front else (ys >= y_mid))
            if not np.any(mask):
                quadrants_covered += 1
                continue
            q_z_min = float(zs[mask].min())
            has_limb_bone = any(
                (p.x * x_sign > 0.02 * height)
                and ((p.y < y_mid + 0.08 * height) if is_front else (p.y >= y_mid - 0.08 * height))
                and (p.z <= q_z_min + 0.25 * height)
                for p in bone_pts
            )
            if has_limb_bone:
                quadrants_covered += 1

    grounded_ok = quadrants_covered >= 3
    heads = np.array([[p.x, p.y, p.z] for p in [mw_arm @ b.head_local for b in bones]], dtype=np.float64)
    mirrored = heads.copy()
    mirrored[:, 0] *= -1.0
    dists = np.linalg.norm(heads[:, None, :] - mirrored[None, :, :], axis=-1)
    sym_chamfer = float(np.mean(np.min(dists, axis=1)) / height)

    count_penalty = 0.0
    if len(bones) < 10:
        count_penalty = 20.0
    elif len(bones) > 105:
        count_penalty = 15.0

    score = (
        25.0 * quadrants_covered
        - 120.0 * outside_ratio
        - 45.0 * sym_chamfer
        - 8.0 * len(air_bridging_bones)
        - count_penalty
    )
    return {
        "path": str(source_path),
        "valid": grounded_ok and outside_ratio < 0.42 and len(bones) >= 6,
        "score": round(score, 3),
        "grounded_ok": grounded_ok,
        "quadrants_covered": f"{quadrants_covered}/4",
        "outside_ratio": round(outside_ratio, 4),
        "sym_chamfer": round(sym_chamfer, 4),
        "num_bones": len(bones),
        "protruding_bones": protruding_bones,
        "air_bridging_bones": air_bridging_bones,
    }


def _classify_and_canonicalize_candidate_rig(
    mesh_objs: list[Any],
    arm_obj: Any,
    audit_report: dict[str, Any] | None = None,
    prepared_bones: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Classifies bones across all scene meshes and canonicalizes bone + vertex-group names across every sub-mesh."""
    bmin, bmax = _preflight_bounds(mesh_objs)
    bbox_min = [round(float(x), 5) for x in bmin]
    bbox_max = [round(float(x), 5) for x in bmax]
    mw_arm = arm_obj.matrix_world
    raw_bones: dict[str, Any] = {}
    for b in arm_obj.data.bones:
        h_w = mw_arm @ b.head_local
        t_w = mw_arm @ b.tail_local
        raw_bones[b.name] = {
            "head": [float(h_w.x), float(h_w.y), float(h_w.z)],
            "tail": [float(t_w.x), float(t_w.y), float(t_w.z)],
            "rest_length": float((t_w - h_w).length),
            "rest_rot_mat_world": np.array((mw_arm @ b.matrix_local).to_3x3()).tolist(),
            "pose_basis": np.array(arm_obj.pose.bones[b.name].matrix_basis).tolist(),
            "parent": b.parent.name if b.parent else None,
            "children": [c.name for c in b.children],
        }
    if prepared_bones is not None:
        # Rest geometry has already measured the anatomy (notably flat wings).
        # Preserve those semantics before the final classification/name decision.
        for name, info in raw_bones.items():
            prepared = prepared_bones.get(name, {})
            for key in ("kind", "side", "flatness", "winged", "role"):
                if key in prepared:
                    info[key] = prepared[key]
    bone_meta = classify_rig_bones(raw_bones, bbox_min, bbox_max)
    if prepared_bones is not None:
        for name, info in bone_meta.items():
            for key in (
                "hinge",
                "jaw_hinge",
                "axis_roles",
                "axis_role_source",
                "limits_rad",
                "fixed_local",
                "weapon",
                "paired_arc_fractions",
                "pose_basis",
                "frozen_start_channels_rad",
            ):
                if key in prepared_bones.get(name, {}):
                    info[key] = prepared_bones[name][key]
            if info.get("hinge"):
                info["limits_source"] = "geometry_hinge"
            elif info.get("jaw_hinge"):
                info["limits_source"] = "geometry_jaw_hinge"
            if info.get("canonical_name", "").startswith(
                ("Hand", "Foot", "FrontPaw", "HindPaw", "WingHand", "Head")
            ) and not info.get("fixed_local"):
                info["allow_leaf_twist"] = True
                info["limits_rad"][1] = [-math.pi, math.pi]
                info["limits_source"] = "v3_observable_twist"
            if info.get("parent") is None:
                info.update(
                    rotation_parameterization="axis_angle",
                    limits_rad=[[-math.pi, math.pi]] * 3,
                    limits_source="v3_global_so3",
                )
    rename_map = canonicalize_rig_bone_names_in_blender(arm_obj, mesh_objs, bone_meta)
    remapped_meta: dict[str, Any] = {}
    for old_name, info in bone_meta.items():
        new_name = rename_map.get(old_name, old_name)
        info["legacy_name"] = old_name
        info["canonical_name"] = new_name
        if info.get("parent") in rename_map:
            info["parent"] = rename_map[info["parent"]]
        info["children"] = [rename_map.get(c, c) for c in info.get("children", [])]
        remapped_meta[new_name] = info

    if audit_report is not None:
        audit_report["protruding_bones"] = [rename_map.get(b, b) for b in audit_report.get("protruding_bones", [])]
        audit_report["air_bridging_bones"] = [rename_map.get(b, b) for b in audit_report.get("air_bridging_bones", [])]

    validation = validate_canonical_rig_bone_names(remapped_meta)
    if not validation.get("valid", False):
        raise ValueError(
            f"Candidate rig failed canonical bone naming validation: {validation.get('non_canonical_bones')}"
        )

    return {
        "bone_taxonomy_schema": BONE_TAXONOMY_SCHEMA if rig_contract_v3_enabled() else "monster-bone-taxonomy-v2",
        "bbox_min": bbox_min,
        "bbox_max": bbox_max,
        "num_active_bones": len(remapped_meta),
        "folded_finger_bones": [],
        "canonical_rename_map": rename_map,
        "bone_naming_validation": validation,
        "audit_report": audit_report or {},
        "bones": remapped_meta,
    }


def _nearest_bone_name(arm_obj: Any, target_obj: Any) -> str:
    """Finds the bone in `arm_obj` whose midpoint is closest to `target_obj`'s world bounding center."""
    bmin, bmax = _preflight_bounds([target_obj])
    center = Vector(((bmin[0] + bmax[0]) * 0.5, (bmin[1] + bmax[1]) * 0.5, (bmin[2] + bmax[2]) * 0.5))
    mw_arm = arm_obj.matrix_world
    best_name = arm_obj.data.bones[0].name
    best_dist = float("inf")
    for bone in arm_obj.data.bones:
        mid = 0.5 * ((mw_arm @ bone.head_local) + (mw_arm @ bone.tail_local))
        dist = float((mid - center).length)
        if dist < best_dist:
            best_dist = dist
            best_name = bone.name
    return best_name


def _restore_detached_decorations(
    mesh_objs: list[Any],
    arm_obj: Any,
    decor_manifest_path: str | None,
) -> list[dict[str, Any]]:
    """Restores any decorations detached prior to U1 from `decorations_backup.blend`:
    - `rigid` decorations: bound via Bone Parent to the target or nearest canonical bone.
    - `flex` decorations: bound as an independent sub-mesh via nearest-surface weight transfer
      (`DATA_TRANSFER`) + `ARMATURE` modifier (never joined/welded to the body mesh).
    """
    if not decor_manifest_path:
        return []
    manifest_p = Path(decor_manifest_path)
    if not manifest_p.is_file():
        return []
    try:
        manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    except Exception:
        return []

    detached = manifest.get("detached_decorations") or []
    if not detached:
        return []

    backup_rel = manifest.get("backup") or "decorations_backup.blend"
    backup_p = Path(backup_rel) if Path(backup_rel).is_absolute() else (manifest_p.parent / backup_rel)
    if not backup_p.is_file():
        raise FileNotFoundError(
            f"decoration_manifest.json lists detached_decorations={detached}, "
            f"but backup file '{backup_p}' does not exist."
        )

    existing_names = {o.name for o in bpy.context.scene.objects}
    specs: list[dict[str, Any]] = []
    for entry in detached:
        if isinstance(entry, str):
            specs.append({"name": entry, "mode": "flex", "target_bone": None})
        elif isinstance(entry, dict) and entry.get("name"):
            specs.append(
                {
                    "name": str(entry["name"]),
                    "mode": str(entry.get("mode", "flex")).lower(),
                    "target_bone": entry.get("target_bone"),
                }
            )

    wanted_names = [s["name"] for s in specs if s["name"] not in existing_names]
    if wanted_names:
        with bpy.data.libraries.load(str(backup_p), link=False) as (data_from, data_to):
            available = set(data_from.objects)
            data_to.objects = [n for n in wanted_names if n in available]
        for obj in data_to.objects:
            if obj is not None:
                bpy.context.collection.objects.link(obj)
                ensure_mesh_has_visible_material(obj)

    bpy.context.view_layer.update()
    restored_records: list[dict[str, Any]] = []
    body_source = mesh_objs[0]

    for spec in specs:
        obj = bpy.context.scene.objects.get(spec["name"])
        if obj is None or obj.type != "MESH":
            continue
        mode = spec["mode"] if spec["mode"] in ("rigid", "flex") else "flex"
        target_bone = spec.get("target_bone")
        if not target_bone or target_bone not in arm_obj.data.bones:
            target_bone = _nearest_bone_name(arm_obj, obj)

        if mode == "rigid":
            world_mat = obj.matrix_world.copy()
            obj.parent = arm_obj
            obj.parent_type = "BONE"
            obj.parent_bone = target_bone
            obj.matrix_world = world_mat
        else:
            # Independent skinned sub-mesh: transfer weights from body mesh without joining vertices
            if obj != body_source:
                bpy.ops.object.select_all(action="DESELECT")
                obj.select_set(True)
                bpy.context.view_layer.objects.active = obj
                dt_mod = obj.modifiers.new(name="DecorWeightTransfer", type="DATA_TRANSFER")
                dt_mod.object = body_source
                dt_mod.use_vert_data = True
                dt_mod.data_types_verts = {"VGROUP_WEIGHTS"}
                dt_mod.vert_mapping = "POLYINTERP_NEAREST"
                try:
                    bpy.ops.object.datalayout_transfer(modifier=dt_mod.name)
                    bpy.ops.object.modifier_apply(modifier=dt_mod.name)
                except Exception:
                    obj.modifiers.remove(dt_mod)
                    vg = obj.vertex_groups.get(target_bone) or obj.vertex_groups.new(name=target_bone)
                    vg.add(list(range(len(obj.data.vertices))), 1.0, "REPLACE")
            _ensure_armature_modifier(obj, arm_obj)

        if obj not in mesh_objs:
            mesh_objs.append(obj)
        restored_records.append(
            {
                "name": obj.name,
                "mode": mode,
                "target_bone": target_bone,
                "independent_submesh": True,
            }
        )

    bpy.context.view_layer.update()
    return restored_records


def _build_octahedral_bone_geometry_arrays(
    arm_obj: Any,
    bones_meta: dict[str, Any],
    posed: bool = False,
) -> tuple[list[tuple[float, float, float]], list[tuple[int, int, int]], list[int], list[str]]:
    """Builds 3D Octahedral bone prism + joint octahedron vertices/faces for `arm_obj`."""
    mw = arm_obj.matrix_world
    verts: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int]] = []
    face_mat_indices: list[int] = []
    kind_order = list(_G1_KIND_RGBA.keys())
    kind_to_idx = {k: i for i, k in enumerate(kind_order)}

    bone_iter = arm_obj.pose.bones if posed else arm_obj.data.bones
    for b in bone_iter:
        b_name = b.name
        info = bones_meta.get(b_name, {})
        kind = str(info.get("kind") or b_name.split("_")[0]).upper()
        mat_idx = kind_to_idx.get(kind, kind_to_idx["EXT"])

        if posed:
            h = mw @ b.head
            t = mw @ b.tail
        else:
            h = mw @ b.head_local
            t = mw @ b.tail_local

        vec = t - h
        length = float(vec.length)
        if length < 1e-5:
            continue

        d = vec.normalized()
        up = Vector((0.0, 1.0, 0.0)) if abs(d.y) < 0.9 else Vector((1.0, 0.0, 0.0))
        u = d.cross(up).normalized()
        v = d.cross(u).normalized()

        radius = max(0.012, min(0.055, length * 0.13))
        waist = h + vec * 0.22
        base = len(verts)
        verts.extend(
            [
                (float(h.x), float(h.y), float(h.z)),
                (float((waist + u * radius).x), float((waist + u * radius).y), float((waist + u * radius).z)),
                (float((waist + v * radius).x), float((waist + v * radius).y), float((waist + v * radius).z)),
                (float((waist - u * radius).x), float((waist - u * radius).y), float((waist - u * radius).z)),
                (float((waist - v * radius).x), float((waist - v * radius).y), float((waist - v * radius).z)),
                (float(t.x), float(t.y), float(t.z)),
            ]
        )
        oct_faces = [
            (base + 0, base + 1, base + 2),
            (base + 0, base + 2, base + 3),
            (base + 0, base + 3, base + 4),
            (base + 0, base + 4, base + 1),
            (base + 5, base + 2, base + 1),
            (base + 5, base + 3, base + 2),
            (base + 5, base + 4, base + 3),
            (base + 5, base + 1, base + 4),
        ]
        faces.extend(oct_faces)
        face_mat_indices.extend([mat_idx] * 8)

    return verts, faces, face_mat_indices, kind_order


def _create_octahedral_overlay_mesh_obj(
    arm_obj: Any,
    bones_meta: dict[str, Any],
    posed: bool = False,
) -> Any:
    """Creates a 3D mesh object representing Blender's Octahedral armature colored by canonical KIND."""
    verts, faces, face_mat_indices, kind_order = _build_octahedral_bone_geometry_arrays(
        arm_obj, bones_meta, posed=posed
    )
    mesh_data = bpy.data.meshes.new("G1_OctahedralOverlayMesh")
    if verts and faces:
        mesh_data.from_pydata(verts, [], faces)
    mesh_data.update()

    for kind in kind_order:
        mat_name = f"G1_OctBone_{kind}"
        mat = bpy.data.materials.get(mat_name)
        if mat is None:
            mat = bpy.data.materials.new(mat_name)
        mat.diffuse_color = _G1_KIND_RGBA[kind]
        mesh_data.materials.append(mat)

    for poly, m_idx in zip(mesh_data.polygons, face_mat_indices):
        poly.material_index = m_idx

    overlay_obj = bpy.data.objects.new("G1_OctahedralOverlayObj", mesh_data)
    bpy.context.collection.objects.link(overlay_obj)
    return overlay_obj


def _update_octahedral_overlay_mesh_obj(
    overlay_obj: Any,
    arm_obj: Any,
    bones_meta: dict[str, Any],
    posed: bool = True,
) -> None:
    """Updates vertex positions of `overlay_obj` in-place to match the current armature pose."""
    verts, _, _, _ = _build_octahedral_bone_geometry_arrays(arm_obj, bones_meta, posed=posed)
    if len(verts) == len(overlay_obj.data.vertices) and verts:
        flat = np.array(verts, dtype=np.float32).ravel()
        overlay_obj.data.vertices.foreach_set("co", flat)
        overlay_obj.data.update()


def _create_g1_cameras(
    shared_bmin: np.ndarray,
    shared_bmax: np.ndarray,
    width: int,
    height: int,
    padding: float = 1.38,
) -> dict[str, Any]:
    """Creates calibrated orthographic cameras for `front`, `side`, `back`, and `three_quarter` views."""
    center = 0.5 * (shared_bmin + shared_bmax)
    span = np.maximum(shared_bmax - shared_bmin, 1e-3)
    aspect = float(width) / float(max(1, height))
    horiz_span = float(max(span[0], span[1]) * 1.15)
    vert_span = float(span[2])
    # In Blender ORTHO camera, ortho_scale is the largest dimension (width when width >= height).
    if aspect >= 1.0:
        ortho_scale = max(horiz_span, vert_span * aspect) * padding
    else:
        ortho_scale = max(vert_span, horiz_span / max(1e-3, aspect)) * padding
    dist = max(float(np.max(span)) * 4.0, 3.0)

    view_specs = {
        "front": (
            (float(center[0]), float(center[1] - dist), float(center[2])),
            (math.radians(90.0), 0.0, 0.0),
        ),
        "side": (
            (float(center[0] + dist), float(center[1]), float(center[2])),
            (math.radians(90.0), 0.0, math.radians(90.0)),
        ),
        "back": (
            (float(center[0]), float(center[1] + dist), float(center[2])),
            (math.radians(90.0), 0.0, math.radians(180.0)),
        ),
        "three_quarter": (
            (
                float(center[0] + dist * 0.68),
                float(center[1] - dist * 0.68),
                float(center[2] + dist * 0.30),
            ),
            (math.radians(72.0), 0.0, math.radians(45.0)),
        ),
    }

    cams: dict[str, Any] = {}
    for view_name, (loc, rot) in view_specs.items():
        cam_data = bpy.data.cameras.new(f"G1_Cam_{view_name}")
        cam_data.type = "ORTHO"
        cam_data.ortho_scale = float(ortho_scale)
        cam_obj = bpy.data.objects.new(f"G1_Cam_{view_name}", cam_data)
        cam_obj.location = loc
        cam_obj.rotation_euler = (Vector(center.tolist()) - cam_obj.location).to_track_quat("-Z", "Y").to_euler()
        bpy.context.collection.objects.link(cam_obj)
        cams[view_name] = cam_obj

    bpy.context.view_layer.update()
    return cams


def _render_mesh_with_octahedral_overlay_array(
    scene: Any,
    cam_obj: Any,
    mesh_objs: list[Any],
    overlay_obj: Any,
    width: int,
    height: int,
    tmp_dir: Path,
    tag: str,
) -> np.ndarray:
    """Renders two `BLENDER_WORKBENCH` passes (`mesh_objs` studio pass + `overlay_obj` X-ray bone pass)
    and returns the alpha-composited `(height, width, 4)` float32 RGBA buffer.
    """
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.camera = cam_obj

    if not scene.world:
        scene.world = bpy.data.worlds.new("G1_StudioWorld")
    scene.world.color = (0.09, 0.11, 0.14)

    mesh_pass_path = tmp_dir / f"_g1_mesh_{tag}.png"
    bone_pass_path = tmp_dir / f"_g1_bone_{tag}.png"

    # Pass 1: 3D character mesh with Studio lighting (texture / material surface)
    for m in mesh_objs:
        m.hide_render = False
    overlay_obj.hide_render = True
    scene.render.film_transparent = False
    scene.display.shading.light = "STUDIO"
    has_textures = any(
        m.data.materials
        and any(
            mat and mat.use_nodes and any(n.type == "TEX_IMAGE" for n in mat.node_tree.nodes)
            for mat in m.data.materials
        )
        for m in mesh_objs
    )
    scene.display.shading.color_type = "TEXTURE" if has_textures else "MATERIAL"
    scene.display.shading.show_backface_culling = False
    scene.render.filepath = str(mesh_pass_path)
    bpy.ops.render.render(write_still=True)

    # Pass 2: 3D Octahedral bone overlay (X-ray in-front layer)
    for m in mesh_objs:
        m.hide_render = True
    overlay_obj.hide_render = False
    scene.render.film_transparent = True
    scene.display.shading.light = "STUDIO"
    scene.display.shading.color_type = "MATERIAL"
    scene.render.filepath = str(bone_pass_path)
    bpy.ops.render.render(write_still=True)

    for m in mesh_objs:
        m.hide_render = False
    overlay_obj.hide_render = True

    img_m = bpy.data.images.load(str(mesh_pass_path), check_existing=False)
    img_b = bpy.data.images.load(str(bone_pass_path), check_existing=False)
    buf_m = np.empty(width * height * 4, dtype=np.float32)
    buf_b = np.empty(width * height * 4, dtype=np.float32)
    img_m.pixels.foreach_get(buf_m)
    img_b.pixels.foreach_get(buf_b)
    bpy.data.images.remove(img_m)
    bpy.data.images.remove(img_b)

    arr_m = buf_m.reshape(height, width, 4)
    arr_b = buf_b.reshape(height, width, 4)
    alpha = arr_b[:, :, 3:4] * 0.80
    out_rgb = arr_m[:, :, :3] * (1.0 - alpha) + arr_b[:, :, :3] * alpha
    out_rgba = np.concatenate([np.clip(out_rgb, 0.0, 1.0), np.ones((height, width, 1), dtype=np.float32)], axis=-1)
    return out_rgba


def _save_rgba_buffer_png(rgba: np.ndarray, out_path: Path, reusable_img: Any = None) -> None:
    """Writes a `(H, W, 4)` float32 RGBA numpy array to `out_path` via `bpy.data.images`."""
    height, width = int(rgba.shape[0]), int(rgba.shape[1])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img = reusable_img or bpy.data.images.new("G1_OutPNG", width=width, height=height, alpha=True)
    img.pixels.foreach_set(rgba.ravel())
    img.filepath_raw = str(out_path)
    img.file_format = "PNG"
    img.save()
    if reusable_img is None:
        bpy.data.images.remove(img)


def _extract_deformed_world_vertices_and_triangles(
    mesh_objs: list[Any],
    collect_triangles: bool = False,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Extracts deformed world-space vertex positions (after Armature evaluation) across all `mesh_objs`."""
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    all_verts: list[np.ndarray] = []
    all_tris: list[np.ndarray] = []
    v_offset = 0

    for m_obj in mesh_objs:
        eval_obj = m_obj.evaluated_get(depsgraph)
        eval_mesh = eval_obj.to_mesh()
        try:
            n_v = len(eval_mesh.vertices)
            if n_v == 0:
                continue
            co_local = np.empty(n_v * 3, dtype=np.float64)
            eval_mesh.vertices.foreach_get("co", co_local)
            pts_local = co_local.reshape(n_v, 3)
            mw = np.array(eval_obj.matrix_world, dtype=np.float64)
            pts_world = pts_local @ mw[:3, :3].T + mw[:3, 3]
            all_verts.append(pts_world)

            if collect_triangles:
                eval_mesh.calc_loop_triangles()
                n_t = len(eval_mesh.loop_triangles)
                if n_t > 0:
                    tris = np.empty(n_t * 3, dtype=np.int64)
                    eval_mesh.loop_triangles.foreach_get("vertices", tris)
                    all_tris.append(tris.reshape(n_t, 3) + v_offset)
            v_offset += n_v
        finally:
            eval_obj.to_mesh_clear()

    verts_arr = np.concatenate(all_verts, axis=0) if all_verts else np.zeros((0, 3), dtype=np.float64)
    if not collect_triangles:
        return verts_arr, None
    tris_arr = np.concatenate(all_tris, axis=0) if all_tris else np.zeros((0, 3), dtype=np.int64)
    return verts_arr, tris_arr


def _count_unweighted_vertices(mesh_objs: list[Any], arm_obj: Any) -> tuple[int, int]:
    """Counts total vertices and vertices with zero skin weight on `arm_obj` bones."""
    bone_names = {b.name for b in arm_obj.data.bones}
    total_verts = 0
    unweighted = 0
    for m_obj in mesh_objs:
        if m_obj.parent == arm_obj and m_obj.parent_type == "BONE" and m_obj.parent_bone in bone_names:
            total_verts += len(m_obj.data.vertices)
            continue
        valid_group_indices = {vg.index for vg in m_obj.vertex_groups if vg.name in bone_names}
        for v in m_obj.data.vertices:
            total_verts += 1
            w_sum = sum(g.weight for g in v.groups if g.group in valid_group_indices)
            if w_sum <= 1e-4:
                unweighted += 1
    return total_verts, unweighted


def _call_prepare_candidate(
    meshes: list[Any],
    arm_obj: Any,
    out_dir: Path,
    bones: dict[str, Any],
    fold_digits: bool = False,
    skinning_mode: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    import inspect

    from video2rig_blender import prepare_candidate

    sig = inspect.signature(prepare_candidate)
    kwargs: dict[str, Any] = {"fold_digits": fold_digits}
    if "skinning_mode" in sig.parameters:
        kwargs["skinning_mode"] = skinning_mode
    return prepare_candidate(meshes, arm_obj, out_dir, bones, **kwargs)


def audit_and_prune_candidates(
    candidates: list[str],
    blend_path: str | None,
    meta_path: str,
    skinning_mode: str | None = None,
) -> dict[str, Any]:
    """Scores candidate rigs, prunes chords on best candidate, and prepares canonical rig."""
    reports = [score_candidate_rig(str(c)) for c in candidates]
    contact_path = Path(meta_path).parent / "candidates_contact_sheet.jpg"
    render_candidates_contact_sheet(reports, contact_path)

    best = max(reports, key=lambda r: r["score"])
    mesh_obj, arm_obj = load_glb_and_find_rig(best["path"])
    repair_air_bridging_chords_and_prune(
        mesh_obj,
        arm_obj,
        best["protruding_bones"],
        best.get("air_bridging_bones", []),
    )
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    if rig_contract_v3_enabled():
        from video2rig_blender import ensure_prop_bones

        ensure_prop_bones(meshes, arm_obj)
        mw_arm = arm_obj.matrix_world
        raw_bones = {}
        for b in arm_obj.data.bones:
            h_w = mw_arm @ b.head_local
            t_w = mw_arm @ b.tail_local
            raw_bones[b.name] = {
                "head": [float(h_w.x), float(h_w.y), float(h_w.z)],
                "tail": [float(t_w.x), float(t_w.y), float(t_w.z)],
                "parent": b.parent.name if b.parent else None,
                "children": [c.name for c in b.children],
            }
        prepared, geometry_report = _call_prepare_candidate(
            meshes,
            arm_obj,
            Path(meta_path).parent,
            raw_bones,
            fold_digits=fold_digits_enabled(),
            skinning_mode=skinning_mode,
        )
        rig_meta = _classify_and_canonicalize_candidate_rig(meshes, arm_obj, audit_report=best, prepared_bones=prepared)
        rig_meta.update(reader_contract="monster-reader-v3", skeleton_postprocess=geometry_report)
    else:
        rig_meta = _classify_and_canonicalize_candidate_rig(meshes, arm_obj, audit_report=best, prepared_bones=None)
    rig_meta["pipeline_feature_flags"] = pipeline_feature_flags()
    rig_meta["audit_reports"] = reports
    rig_meta["selected_candidate"] = best["path"]
    rig_meta["contact_sheet_path"] = str(contact_path)
    if skinning_mode:
        rig_meta["skinning_mode"] = skinning_mode
    Path(meta_path).parent.mkdir(parents=True, exist_ok=True)
    Path(meta_path).write_text(json.dumps(rig_meta, indent=2, ensure_ascii=False), encoding="utf-8")
    if blend_path:
        Path(blend_path).parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(blend_path), compress=False)
    print(f"[Stage 1 Audit Complete] Best candidate: {best['path']} (score={best['score']})")
    return rig_meta


def sop_prepare_g1_candidates(
    candidates: list[str],
    out_dir: str,
    decor_manifest: str | None = None,
    archetype: str = "humanoid",
    orientation_reference_glb: str | None = None,
    orientation_contract_path: str | None = None,
    skinning_mode: str | None = None,
) -> dict[str, Any]:
    """SOP Stage 2: Headless Blender 4-candidate preparation, canonical bone naming,
    decoration restoration, 16-view 3D Octahedral bone renders, real mesh deformation audit,
    and 2x2 synchronized motion comparison frame rendering.
    """
    require_bpy()
    if len(candidates) < 4:
        raise ValueError(f"G1 requires 4 candidate GLB files, got {len(candidates)}: {candidates}")
    for c_path in candidates[:4]:
        if not Path(c_path).is_file():
            raise FileNotFoundError(f"G1 candidate GLB not found: {c_path}")

    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p / "_tmp_render"
    tmp_p.mkdir(parents=True, exist_ok=True)

    spec = ARCHETYPE_SPECS.get(archetype, ARCHETYPE_SPECS["humanoid"])
    total_frames = int(spec["frames"])
    fps = int(spec["fps"])

    results: list[dict[str, Any]] = []
    all_bmins: list[np.ndarray] = []
    all_bmaxs: list[np.ndarray] = []

    # Step 1: Import each candidate GLB, preserve independent sub-meshes, evaluate rig geometry,
    # canonicalize bone names across all meshes, restore detached decorations, and save uncompressed .blend.
    for idx, c_path in enumerate(candidates[:4]):
        cid = f"candidate_{idx}"
        clear_scene()
        bpy.ops.import_scene.gltf(filepath=str(c_path))
        bpy.context.view_layer.update()

        mesh_objs = _preflight_scene_meshes()
        arm_objs = [o for o in bpy.context.scene.objects if o.type == "ARMATURE"]
        if not mesh_objs or not arm_objs:
            raise ValueError(f"Candidate {cid} ({c_path}) is missing MESH or ARMATURE objects.")
        arm_obj = arm_objs[0]
        for m_obj in mesh_objs:
            ensure_mesh_has_visible_material(m_obj)
            _ensure_armature_modifier(m_obj, arm_obj)

        audit_rep = _evaluate_candidate_rig_geometry(mesh_objs, arm_obj, str(c_path))
        if rig_contract_v3_enabled():
            from video2rig_blender import ensure_prop_bones

            ensure_prop_bones(mesh_objs, arm_obj)
            mw_arm = arm_obj.matrix_world
            raw_bones = {}
            for b in arm_obj.data.bones:
                h_w = mw_arm @ b.head_local
                t_w = mw_arm @ b.tail_local
                raw_bones[b.name] = {
                    "head": [float(h_w.x), float(h_w.y), float(h_w.z)],
                    "tail": [float(t_w.x), float(t_w.y), float(t_w.z)],
                    "parent": b.parent.name if b.parent else None,
                    "children": [c.name for c in b.children],
                }
            prepared, geometry_report = _call_prepare_candidate(
                mesh_objs,
                arm_obj,
                out_p / cid,
                raw_bones,
                fold_digits=fold_digits_enabled(),
                skinning_mode=skinning_mode,
            )
            rig_meta = _classify_and_canonicalize_candidate_rig(
                mesh_objs, arm_obj, audit_report=audit_rep, prepared_bones=prepared
            )
            (out_p / cid / "skeleton_postprocess.json").write_text(json.dumps(geometry_report, indent=2) + "\n")
            rig_meta["skeleton_postprocess"] = geometry_report
            rig_meta["reader_contract"] = "monster-reader-v3"
        else:
            rig_meta = _classify_and_canonicalize_candidate_rig(
                mesh_objs, arm_obj, audit_report=audit_rep, prepared_bones=None
            )
        rig_meta["pipeline_feature_flags"] = pipeline_feature_flags()
        if skinning_mode:
            rig_meta["skinning_mode"] = skinning_mode
        restored_decor = _restore_detached_decorations(mesh_objs, arm_obj, decor_manifest)
        rig_meta["restored_decorations"] = restored_decor
        rig_meta["g1_driver"] = {"contract": "rest-pose-archetype-eulers-v1"}

        bmin, bmax = _preflight_bounds(mesh_objs)
        all_bmins.append(bmin)
        all_bmaxs.append(bmax)
        rig_meta["bbox_min"] = [round(float(x), 5) for x in bmin]
        rig_meta["bbox_max"] = [round(float(x), 5) for x in bmax]

        arm_obj.data.display_type = "OCTAHEDRAL"
        arm_obj.show_in_front = True

        c_dir = out_p / cid
        c_dir.mkdir(parents=True, exist_ok=True)
        c_meta_path = c_dir / "studio_rig_meta.json"
        top_meta_path = out_p / f"{cid}_rig_meta.json"
        meta_json = json.dumps(rig_meta, indent=2, ensure_ascii=False)
        c_meta_path.write_text(meta_json, encoding="utf-8")
        top_meta_path.write_text(meta_json, encoding="utf-8")

        blend_path = out_p / f"{cid}_full.blend"
        full_glb_path = out_p / f"{cid}_full.glb"
        bpy.ops.wm.save_as_mainfile(filepath=str(blend_path), compress=False)

        bpy.ops.object.select_all(action="DESELECT")
        for obj in [*mesh_objs, arm_obj]:
            obj.select_set(True)
            parent = obj.parent
            while parent is not None:
                parent.select_set(True)
                parent = parent.parent
        bpy.ops.export_scene.gltf(
            filepath=str(full_glb_path),
            export_format="GLB",
            export_animations=False,
            use_selection=True,
        )

        results.append(
            {
                "candidate_id": cid,
                "path": str(c_path),
                "blend_path": str(blend_path),
                "full_glb_path": str(full_glb_path),
                "meta_path": str(top_meta_path),
                "bones": sorted(rig_meta.get("bones", {}).keys()),
                "num_bones": len(rig_meta.get("bones", {})),
                "audit_report": audit_rep,
                "restored_decorations": restored_decor,
                "archetype": archetype,
            }
        )

    shared_bmin = np.min(np.stack(all_bmins, axis=0), axis=0)
    shared_bmax = np.max(np.stack(all_bmaxs, axis=0), axis=0)
    shared_height = float(max(1e-4, shared_bmax[2] - shared_bmin[2]))

    # Step 2: Render the 16 static views (`cand_{0..3}_{front,side,back,three_quarter}_octahedral.png`)
    # and the per-candidate posed motion panels (`640x360`) + real mesh deformation metrics in a single
    # `.blend` open per candidate!
    static_w, static_h = 640, 640
    panel_w, panel_h = 640, 360

    motion_bmins, motion_bmaxs = [shared_bmin], [shared_bmax]
    for c_info in results:
        bpy.ops.wm.open_mainfile(filepath=str(c_info["blend_path"]))
        arm = next(o for o in bpy.context.scene.objects if o.type == "ARMATURE")
        meshes = _preflight_scene_meshes()
        full_meta = json.loads(Path(c_info["meta_path"]).read_text(encoding="utf-8"))
        meta = full_meta.get("bones", {})
        for frame_index in range(total_frames):
            eulers = synthesize_archetype_pose_eulers(meta, archetype, frame_index, total_frames)
            for name, values in eulers.items():
                bone = arm.pose.bones.get(name)
                if bone is not None:
                    bone.rotation_mode = "XYZ"
                    bone.rotation_euler = Euler(tuple(float(v) for v in values), "XYZ")
            bpy.context.view_layer.update()
            vertices, _ = _extract_deformed_world_vertices_and_triangles(meshes, collect_triangles=False)
            if len(vertices):
                motion_bmins.append(np.min(vertices, axis=0))
                motion_bmaxs.append(np.max(vertices, axis=0))
        for pb in arm.pose.bones:
            pb.rotation_mode = "XYZ"
            pb.rotation_euler = (0.0, 0.0, 0.0)
            pb.location = (0.0, 0.0, 0.0)
            pb.scale = (1.0, 1.0, 1.0)
        bpy.context.view_layer.update()

    motion_bmin = np.min(np.stack(motion_bmins), axis=0)
    motion_bmax = np.max(np.stack(motion_bmaxs), axis=0)

    # panel_cache[(view, frame_idx)][cand_idx] -> uint8 (panel_h, panel_w, 4)
    panel_cache: dict[tuple[str, int], dict[int, np.ndarray]] = {
        (v, f_idx): {} for v in G1_SYNC_VIEWS for f_idx in range(total_frames)
    }
    follow_through_issues: dict[str, Any] = {}
    static_views_rendered: list[str] = []

    for idx, c_info in enumerate(results):
        cid = c_info["candidate_id"]
        blend_path = Path(c_info["blend_path"])
        rig_meta = json.loads(Path(c_info["meta_path"]).read_text(encoding="utf-8"))
        bones_meta = rig_meta.get("bones", {})

        bpy.ops.wm.open_mainfile(filepath=str(blend_path))
        bpy.context.view_layer.update()
        scene = bpy.context.scene
        mesh_objs = _preflight_scene_meshes()
        arm_obj = [o for o in scene.objects if o.type == "ARMATURE"][0]

        for pb in arm_obj.pose.bones:
            pb.rotation_mode = "XYZ"
            pb.rotation_euler = (0.0, 0.0, 0.0)
            pb.location = (0.0, 0.0, 0.0)
            pb.scale = (1.0, 1.0, 1.0)
        bpy.context.view_layer.update()

        overlay_obj = _create_octahedral_overlay_mesh_obj(arm_obj, bones_meta, posed=False)
        static_cams = _create_g1_cameras(shared_bmin, shared_bmax, static_w, static_h, padding=1.35)

        for view_name in G1_VIEWS:
            rgba = _render_mesh_with_octahedral_overlay_array(
                scene,
                static_cams[view_name],
                mesh_objs,
                overlay_obj,
                static_w,
                static_h,
                tmp_p,
                tag=f"{cid}_static_{view_name}",
            )
            out_png = out_p / f"cand_{idx}_{view_name}_octahedral.png"
            _save_rgba_buffer_png(rgba, out_png)
            static_views_rendered.append(out_png.name)

        # Now evaluate real mesh deformation across the archetype motion timeline and render sync panels
        sync_cams = _create_g1_cameras(motion_bmin, motion_bmax, panel_w, panel_h, padding=1.46)
        rest_verts, triangles = _extract_deformed_world_vertices_and_triangles(mesh_objs, collect_triangles=True)
        total_verts, unweighted_verts = _count_unweighted_vertices(mesh_objs, arm_obj)

        max_disp_m = 0.0
        max_stretch_ratio = 1.0
        max_bad_edge_ratio = 0.0
        max_step_delta = 0.0
        prev_eulers: dict[str, tuple[float, float, float]] | None = None
        exercised_bones: set[str] = set()
        badge_rgb = np.array(_G1_CANDIDATE_BADGE_RGB[idx % len(_G1_CANDIDATE_BADGE_RGB)], dtype=np.float32)

        for f_idx in range(total_frames):
            eulers = synthesize_archetype_pose_eulers(bones_meta, archetype, f_idx, total_frames)
            for b_name, vals in eulers.items():
                if sum(abs(v) for v in vals) > 1e-3:
                    exercised_bones.add(b_name)
                pb = arm_obj.pose.bones.get(b_name)
                if pb is not None:
                    pb.rotation_mode = "XYZ"
                    pb.rotation_euler = Euler((float(vals[0]), float(vals[1]), float(vals[2])), "XYZ")

            if prev_eulers is not None:
                for b_name, vals in eulers.items():
                    pv = prev_eulers.get(b_name, [0.0] * len(vals))
                    step = max((abs(vals[i] - pv[i]) for i in range(min(len(vals), len(pv)))), default=0.0)
                    if step > max_step_delta:
                        max_step_delta = step
            prev_eulers = eulers

            posed_verts, _ = _extract_deformed_world_vertices_and_triangles(mesh_objs, collect_triangles=False)
            if len(posed_verts) == len(rest_verts) and len(rest_verts) > 0:
                disp = float(np.max(np.linalg.norm(posed_verts - rest_verts, axis=1)))
                if disp > max_disp_m:
                    max_disp_m = disp
                if triangles is not None and len(triangles) > 0:
                    stretch = compute_mesh_edge_stretch_metric(rest_verts, posed_verts, triangles)
                    max_stretch_ratio = max(max_stretch_ratio, float(stretch["max_stretch_ratio"]))
                    max_bad_edge_ratio = max(max_bad_edge_ratio, float(stretch["bad_edge_ratio"]))

            _update_octahedral_overlay_mesh_obj(overlay_obj, arm_obj, bones_meta, posed=True)
            for view_name in G1_SYNC_VIEWS:
                panel_rgba = _render_mesh_with_octahedral_overlay_array(
                    scene,
                    sync_cams[view_name],
                    mesh_objs,
                    overlay_obj,
                    panel_w,
                    panel_h,
                    tmp_p,
                    tag=f"{cid}_{view_name}_f{f_idx:04d}",
                )
                panel_rgba[panel_h - 12 : panel_h - 4, 8:56, :3] = badge_rgb
                panel_cache[(view_name, f_idx)][idx] = (np.clip(panel_rgba, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)

        # Restore rest pose
        for pb in arm_obj.pose.bones:
            pb.rotation_mode = "XYZ"
            pb.rotation_euler = (0.0, 0.0, 0.0)
            pb.location = (0.0, 0.0, 0.0)
            pb.scale = (1.0, 1.0, 1.0)
        bpy.context.view_layer.update()

        norm_disp = max_disp_m / shared_height
        audit_rep = c_info["audit_report"]
        issues: list[str] = []
        blocking_issues: list[str] = []
        if norm_disp < 0.005:
            blocking_issues.append("mesh_not_deforming_with_armature")
            issues.append("mesh_not_deforming_with_armature")
        if total_verts > 0 and (unweighted_verts / float(total_verts)) > 0.10:
            issues.append(f"unweighted_vertices_ratio={round(unweighted_verts / float(total_verts), 4)}")
        if max_bad_edge_ratio > 0.15 or max_stretch_ratio > 6.0:
            blocking_issues.append("severe_skin_stretch_or_tearing")
            issues.append("severe_skin_stretch_or_tearing")
        if max_step_delta > 0.65:
            blocking_issues.append("excessive_inter_frame_pop")
            issues.append("excessive_inter_frame_pop")
        if audit_rep.get("protruding_bones"):
            issues.append(f"protruding_bones={len(audit_rep['protruding_bones'])}")
        if audit_rep.get("air_bridging_bones"):
            issues.append(f"air_bridging_bones={len(audit_rep['air_bridging_bones'])}")

        status = "FAIL" if blocking_issues else ("WARN" if issues else "PASS")
        follow_through_issues[cid] = {
            "archetype": archetype,
            "action": spec["action"],
            "frames": total_frames,
            "fps": fps,
            "active_bones_exercised": len(exercised_bones),
            "driver": rig_meta["g1_driver"],
            "reference_pose": "rest_pose",
            "pipeline_feature_flags": rig_meta.get("pipeline_feature_flags", {}),
            "total_vertices": total_verts,
            "unweighted_vertices": unweighted_verts,
            "max_vertex_displacement_m": round(max_disp_m, 5),
            "max_vertex_displacement_norm": round(norm_disp, 5),
            "max_edge_stretch_ratio": round(max_stretch_ratio, 4),
            "max_bad_edge_ratio": round(max_bad_edge_ratio, 4),
            "max_step_delta_rad": round(max_step_delta, 4),
            "geometric_score": audit_rep.get("score"),
            "outside_ratio": audit_rep.get("outside_ratio"),
            "quadrants_covered": audit_rep.get("quadrants_covered"),
            "restored_decorations": c_info["restored_decorations"],
            "issues": issues,
            "blocking_issues": blocking_issues,
            "status": status,
        }

    # Step 3: Assemble 2x2 synchronized comparison frames (`1280x720`) for `front`, `side`, `three_quarter`
    comp_w, comp_h = panel_w * 2, panel_h * 2
    comp_img = bpy.data.images.new("G1_SyncComposite", width=comp_w, height=comp_h, alpha=True)
    sync_frame_counts: dict[str, int] = {}

    for view_name in G1_SYNC_VIEWS:
        view_dir = out_p / "sync_frames" / view_name
        view_dir.mkdir(parents=True, exist_ok=True)
        for f_idx in range(total_frames):
            panels = panel_cache[(view_name, f_idx)]
            # Blender image buffer row 0 is bottom, row comp_h-1 is top:
            # Top row (rows panel_h..2*panel_h): [cand_0 | cand_1]
            # Bottom row (rows 0..panel_h): [cand_2 | cand_3]
            top_row = np.concatenate([panels[0], panels[1]], axis=1)
            bot_row = np.concatenate([panels[2], panels[3]], axis=1)
            grid_u8 = np.concatenate([bot_row, top_row], axis=0)
            grid_f32 = grid_u8.astype(np.float32) / 255.0
            # Draw subtle 2px center crosshairs dividing the 4 quadrants
            grid_f32[panel_h - 1 : panel_h + 1, :, :3] = 0.22
            grid_f32[:, panel_w - 1 : panel_w + 1, :3] = 0.22
            out_frame_path = view_dir / f"sync_frame_{f_idx:04d}.png"
            _save_rgba_buffer_png(grid_f32, out_frame_path, reusable_img=comp_img)
        sync_frame_counts[view_name] = total_frames

    for tmp_file in tmp_p.glob("*.png"):
        try:
            tmp_file.unlink()
        except OSError:
            pass
    try:
        tmp_p.rmdir()
    except OSError:
        pass

    summary = {
        "schema_version": 2,
        "render_engine": "BLENDER_WORKBENCH",
        "archetype": archetype,
        "action": spec["action"],
        "frames": total_frames,
        "fps": fps,
        "shared_bbox_min": [round(float(x), 5) for x in shared_bmin],
        "shared_bbox_max": [round(float(x), 5) for x in shared_bmax],
        "candidates": results,
        "static_views_rendered": static_views_rendered,
        "sync_frame_counts": sync_frame_counts,
        "follow_through_issues": follow_through_issues,
        "decor_manifest": decor_manifest,
    }
    (out_p / "bpy_g1_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def sop_verify_delivery_glb(
    glb_path: str, is_loop: bool = False, out_report: str | None = None, joints_json: str | None = None
) -> dict[str, Any]:
    """Read the delivered file in Blender, including actual animation endpoints/predicted poses."""
    require_bpy()
    trajectory = json.loads(Path(joints_json).read_text()) if joints_json else None
    clear_scene()
    if trajectory:
        from video_timing import VideoTiming, set_scene_fps

        set_scene_fps(bpy.context.scene, VideoTiming.from_trajectory(trajectory).fps)
    bpy.ops.import_scene.gltf(filepath=str(glb_path))
    bpy.context.view_layer.update()
    arms = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    report = {"glb_path": str(glb_path), "valid": False, "is_loop": bool(is_loop)}
    if not arms:
        report["reason"] = "no_armature"
    else:
        arm = arms[0]
        data = arm.animation_data
        actions = (
            [data.action]
            if data and data.action
            else [strip.action for track in (data.nla_tracks if data else []) for strip in track.strips if strip.action]
        )
        skinned = any(
            m.type == "ARMATURE" and m.object == arm
            for obj in bpy.data.objects
            if obj.type == "MESH"
            for m in obj.modifiers
        )
        naming = validate_canonical_rig_bone_names({b.name: {} for b in arm.data.bones})
        if (not actions and (trajectory is not None or is_loop)) or not skinned or not naming["valid"]:
            report["reason"] = "missing_animation_or_skin_or_canonical_bones"
        else:
            first = min(float(a.frame_range[0]) for a in actions) if actions else 0.0
            last = max(float(a.frame_range[1]) for a in actions) if actions else 0.0
            scene = bpy.context.scene

            def snapshot(frame):
                scene.frame_set(math.floor(frame), subframe=frame % 1)
                bpy.context.view_layer.update()
                return {pb.name: np.asarray(arm.matrix_world @ pb.matrix, dtype=float) for pb in arm.pose.bones}

            a, b = snapshot(first), snapshot(last)
            jump = max(float(np.linalg.norm(a[n][:3, 3] - b[n][:3, 3])) for n in a)
            angle = max(
                math.degrees(math.acos(float(np.clip((np.trace(a[n][:3, :3].T @ b[n][:3, :3]) - 1) / 2, -1, 1))))
                for n in a
            )
            head_error = rotation_error = 0.0
            checked = 0
            errors = []
            for frame in (trajectory or {}).get("frames", []):
                actual = snapshot(float(frame["frame"]))
                for name, expected in frame["bones"].items():
                    if name not in actual:
                        errors.append("missing_bone:" + name)
                        continue
                    head_error = max(head_error, float(np.linalg.norm(actual[name][:3, 3] - expected["head_3d"])))
                    rotation_error = max(
                        rotation_error, float(np.linalg.norm(actual[name][:3, :3] - expected["rot_mat_world"]))
                    )
                checked += 1
            if head_error > 2e-4 or rotation_error > 1e-3:
                errors.append("delivered_animation_differs_from_trajectory")
            report.update(
                valid=not errors,
                reason=errors or None,
                frame_start=first,
                frame_end=last,
                max_joint_seam_jump=jump,
                max_joint_seam_rotation_deg=angle,
                seam_passed=(jump <= 0.12 and angle <= 18) if is_loop else True,
                trajectory_frames_checked=checked,
                pose_max_head_error=head_error,
                pose_max_rotation_error=rotation_error,
            )
    if out_report:
        Path(out_report).parent.mkdir(parents=True, exist_ok=True)
        Path(out_report).write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Headless Blender 5.2 Studio Worker for Monster Pipeline")
    parser.add_argument(
        "--mode",
        required=True,
        choices=[
            "sanitize_input",
            "normalize_candidate_frames",
            "audit",
            "probe_joint_limits",
            "render_3000",
            "render_5000",
            "render_g2_50",
            "render_exam",
            "bake_ik",
            "verify_exam_glb",
            "preflight_check",
            "prepare_g1_candidates",
            "verify_delivery_glb",
            "render_v3_review",
            "export_cameras",
        ],
    )
    parser.add_argument("--input_glb", help="Raw input GLB for sanitize_input or preflight_check mode")
    parser.add_argument("--monster_id", default="monster", help="Monster ID for SOP modes")
    parser.add_argument("--canonicalize_existing_rig", type=int, default=1, choices=[0, 1])
    parser.add_argument("--orientation_reference_glb", help="Fingerprint-bound visually reviewed input")
    parser.add_argument("--orientation_contract", help="User-confirmed orientation contract JSON")
    parser.add_argument("--yaw_deg", type=float, default=0.0, help="Optional Z-axis rotation in degrees")
    parser.add_argument("--candidates", nargs="*", help="Candidate GLB files for Stage 1 audit or G1 pack")
    parser.add_argument("--decor_manifest", help="Path to decorations_manifest.json for G1 restoration")
    parser.add_argument("--archetype", default="humanoid", help="Motion archetype for G1 test motion")
    parser.add_argument("--blend_path", help="Path to rigged_pruned.blend")
    parser.add_argument("--meta_path", help="Path to studio_rig_meta.json")
    parser.add_argument("--limits_path", help="Path to joint_limits.json (monster-joint-limits-v1)")
    parser.add_argument(
        "--fold-digits", action="store_true", help="Explicitly fold short digit branches; default keeps fingers/toes"
    )
    parser.add_argument(
        "--lens", type=float, help="Pinhole focal length in millimeters; zero uses orthographic cameras"
    )
    parser.add_argument("--video_path", help="Independent source video for actual v3 GLB readback review")
    parser.add_argument("--out_dir", help="Output directory for renders / metadata")
    parser.add_argument("--joints_json", help="Input 3D joint trajectory JSON for Stage 6 IK baking")
    parser.add_argument("--out_glb", help="Output GLB path for sanitize_input or Stage 6 bake_ik")
    parser.add_argument("--glb_path", help="GLB path for verify_delivery_glb mode")
    parser.add_argument("--is_loop", type=int, default=0, help="Whether the action clip is a loop (1 or 0)")
    parser.add_argument("--exam_gt_json", help="Path to exam_gt.json for verify_exam_glb mode")
    parser.add_argument("--out_report", help="Output JSON report path for verify_exam_glb or verify_delivery_glb mode")
    parser.add_argument("--num_samples", type=int, default=DEFAULT_SYNTH_SAMPLES)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--exam_frames", type=int, default=96)
    parser.add_argument(
        "--skinning_mode",
        choices=["bone_heat", "skintokens"],
        default=None,
        help="Skinning algorithm: 'bone_heat' (welded heat binding) or 'skintokens' (SkinTokens weights)",
    )
    import sys as _sys

    raw_argv = _sys.argv[1:]
    if "--" in raw_argv:
        raw_argv = raw_argv[raw_argv.index("--") + 1 :]
    args = parser.parse_args(raw_argv)

    skinning_mode = args.skinning_mode or os.environ.get("MONSTER_SKINNING_MODE", "bone_heat")
    if args.fold_digits:
        os.environ["MONSTER_FOLD_DIGITS"] = "1"
    if args.lens is not None:
        if args.lens < 0:
            raise ValueError("--lens must be nonnegative")
        os.environ["MONSTER_CAMERA_LENS"] = str(args.lens)
    if args.mode == "export_cameras":
        bpy.ops.wm.open_mainfile(filepath=str(args.blend_path))
        from studio_camera import export_cameras

        scene = bpy.context.scene
        export_cameras(
            args.out_report or str(Path(args.blend_path).with_name("cameras.json")),
            {o.name: o for o in scene.objects if o.type == "CAMERA"},
            scene.render.resolution_x,
            scene.render.resolution_y,
        )
    elif args.mode == "sanitize_input":
        sanitize_input_mesh_for_skintokens(
            args.input_glb, args.out_glb, yaw_deg=args.yaw_deg, orientation_contract_path=args.orientation_contract
        )

    elif args.mode == "preflight_check":
        sop_preflight_check(
            args.input_glb,
            args.out_dir,
            monster_id=args.monster_id,
            out_glb=args.out_glb,
            out_report=args.out_report,
            yaw_deg=args.yaw_deg,
            canonicalize_existing_rig=bool(args.canonicalize_existing_rig),
        )

    elif args.mode == "prepare_g1_candidates":
        sop_prepare_g1_candidates(
            args.candidates or [],
            args.out_dir,
            decor_manifest=args.decor_manifest,
            archetype=args.archetype,
            orientation_reference_glb=args.orientation_reference_glb,
            orientation_contract_path=args.orientation_contract,
            skinning_mode=skinning_mode,
        )

    elif args.mode == "render_v3_review":
        from video2rig_blender import render_v3_review

        render_v3_review(args.blend_path, args.meta_path, args.joints_json, args.video_path, args.out_dir)

    elif args.mode == "normalize_candidate_frames":
        # Pass-through: preserves candidate GLBs directly without rigid mutation
        if args.out_dir and args.candidates:
            out_d = Path(args.out_dir)
            out_d.mkdir(parents=True, exist_ok=True)
            for i, c in enumerate(args.candidates):
                src = Path(c)
                dst = out_d / f"candidate_{i}.glb"
                if src.resolve() != dst.resolve() and src.is_file():
                    shutil.copy2(src, dst)

    elif args.mode == "audit":
        audit_and_prune_candidates(
            args.candidates or [],
            args.blend_path,
            args.meta_path,
            skinning_mode=skinning_mode,
        )

    elif args.mode == "probe_joint_limits":
        sop_probe_joint_limits(
            args.blend_path,
            args.meta_path,
            out_limits_path=args.limits_path or args.out_report,
            monster_id=args.monster_id,
            archetype=args.archetype,
        )

    elif args.mode in ("render_3000", "render_5000", "render_g2_50"):
        samples = 50 if args.mode == "render_g2_50" and args.num_samples == DEFAULT_SYNTH_SAMPLES else args.num_samples
        generate_stage2_synthetic_dataset(
            args.blend_path,
            args.meta_path,
            args.out_dir,
            samples,
            seed=args.seed,
            limits_path=args.limits_path,
            boundary_exploration=(args.mode == "render_g2_50"),
        )
        print(f"[Stage 2 Render Complete] Generated {samples} dual-view pairs in {args.out_dir}")

    elif args.mode == "render_exam":
        synthesize_stage4_exam_sequence(
            args.blend_path,
            args.meta_path,
            args.out_dir,
            args.exam_frames,
            limits_path=args.limits_path,
        )
        print(f"[Stage 4 Exam Sequence Complete] Rendered {args.exam_frames} continuous frames in {args.out_dir}")

    elif args.mode == "bake_ik":
        bake_3d_joints_to_animated_glb(
            args.blend_path,
            args.joints_json,
            args.out_glb,
            meta_path=args.meta_path,
            limits_path=args.limits_path,
        )
        print(f"[Stage 6 IK Bake Complete] Exported {args.out_glb}")

    elif args.mode == "verify_exam_glb":
        verify_exam_glb_roundtrip(args.out_glb or args.input_glb, args.exam_gt_json, args.out_report)

    elif args.mode == "verify_delivery_glb":
        sop_verify_delivery_glb(
            args.glb_path or args.out_glb or args.input_glb, bool(args.is_loop), args.out_report, args.joints_json
        )


if __name__ == "__main__":
    main()
