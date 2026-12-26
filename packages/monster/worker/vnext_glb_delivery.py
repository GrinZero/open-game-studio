"""vnext_glb_delivery.py — Engine-Grade Clean GLB Baking, Binary Channel Sanitizer,
Multi-Mesh Independent Roundtrip Verification, Provenance Binding, and Strict 10-Gate Auditor.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import struct
from pathlib import Path
from typing import Any

import numpy as np


AUDIT_SCHEMA_VERSION = "monster-vnext-10gate-audit-v3"

PROP_BONE_PREFIXES = (
    "Prop_",
    "Weapon",
    "Quiver",
    "Bow",
    "Arrow",
    "Shield",
    "Staff",
    "Scabbard",
)
_PROP_MESH_RE = re.compile(
    r"(^|[_\.\s\-])(prop|arrow|backarrow|readyarrow|bow|bowstring|quiver|weapon|shield|scabbard|binding|vinetie)([_\.\d\s\-]|$)",
    re.IGNORECASE,
)


def compute_file_sha256(path: Path | str) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_bone_names_sha256(bone_names: list[str]) -> str:
    return hashlib.sha256("\n".join(str(b) for b in bone_names).encode("utf-8")).hexdigest()


def is_prop_bone_name(name: str) -> bool:
    return name.startswith(PROP_BONE_PREFIXES)


def is_prop_mesh_name(name: str) -> bool:
    if name.startswith("Prop_"):
        return True
    return bool(_PROP_MESH_RE.search(name)) or name.lower().startswith(("backarrow", "readyarrow", "bowstring"))


def is_prop_mesh_object(obj: Any) -> bool:
    """Classify a Blender mesh object as a prop via name pattern OR actual prop-bone binding (>=90% weight / bone parent)."""
    if is_prop_mesh_name(obj.name):
        return True
    if getattr(obj, "parent_type", "") == "BONE" and is_prop_bone_name(getattr(obj, "parent_bone", "") or ""):
        return True
    vgs = list(getattr(obj, "vertex_groups", []) or [])
    if not vgs or not getattr(obj, "data", None):
        return False
    vg_names = [vg.name for vg in vgs]
    prop_idx = {i for i, nm in enumerate(vg_names) if is_prop_bone_name(nm)}
    if not prop_idx:
        return False
    total_w = 0.0
    prop_w = 0.0
    for v in obj.data.vertices:
        for g in v.groups:
            w = float(g.weight)
            total_w += w
            if g.group in prop_idx:
                prop_w += w
    return total_w > 1e-6 and (prop_w / total_w) >= 0.90


def is_flexible_prop_mesh_name(name: str) -> bool:
    """Only explicit flexible bowstrings/ribbons may deform relative to their anchor bone (NOT rigid bindings!)."""
    low = name.lower()
    return ("bowstring" in low) and ("binding" not in low)


def _is_finite_nonneg(val: Any) -> bool:
    try:
        f = float(val)
    except (TypeError, ValueError):
        return False
    return math.isfinite(f) and f >= 0.0


def required_contact_quadrants(archetype: str | None) -> tuple[str, ...]:
    arch = (archetype or "").lower()
    if arch in ("biped", "winged"):
        return ("L", "R")
    if arch in ("quadruped", "manylegs"):
        return ("FL", "FR", "HL", "HR")
    return ()


def unwrap_solver_metrics(raw: dict[str, Any] | None) -> dict[str, Any] | None:
    """Accept either flat solver metrics JSON or full `solve`/`retarget` stdout JSON with nested `metrics`."""
    if not isinstance(raw, dict):
        return None
    if isinstance(raw.get("metrics"), dict):
        merged = dict(raw["metrics"])
        for k in (
            "archetype",
            "provenance",
            "contact_pad_coverage",
            "contact_pad_quadrants",
            "contact_pads",
            "stance_sample_count",
            "per_pad_stance_frames",
        ):
            if k in raw and k not in merged:
                merged[k] = raw[k]
        return merged
    return dict(raw)


def evaluate_contact_pad_coverage(
    solver_metrics: dict[str, Any] | None,
    archetype: str | None = None,
) -> dict[str, Any]:
    """Live-recompute spatial support coverage from `per_pad_stance_frames`.

    NEVER trusts a stale precomputed `contact_pad_coverage.complete` flag that contradicts
    `per_pad_stance_frames`, and NEVER grants pass on unknown archetype without an explicit contract.
    """
    arch = (
        archetype
        or (str(solver_metrics.get("archetype")) if isinstance(solver_metrics, dict) and solver_metrics.get("archetype") else None)
    )
    req = list(required_contact_quadrants(arch))
    if not isinstance(solver_metrics, dict):
        return {
            "archetype": arch,
            "required": req,
            "present": [],
            "missing": req or ["unknown_archetype"],
            "stance_sample_count": 0,
            "complete": False,
        }

    # Unknown archetype without explicit required quadrants MUST fail!
    if not req:
        return {
            "archetype": arch,
            "required": [],
            "present": [],
            "missing": ["unknown_archetype"],
            "stance_sample_count": 0,
            "complete": False,
        }

    present_set: set[str] = set()
    stance_samples = 0
    pp = solver_metrics.get("per_pad_stance_frames")
    if isinstance(pp, dict) and len(pp) > 0:
        for k, v in pp.items():
            try:
                cnt = int(v)
            except (TypeError, ValueError):
                cnt = -1
            if cnt < 0:
                return {
                    "archetype": arch,
                    "required": req,
                    "present": [],
                    "missing": req,
                    "stance_sample_count": 0,
                    "complete": False,
                }
            if cnt > 0:
                present_set.add(str(k))
                stance_samples += cnt
        # If solver also reported stance_sample_count, ensure it matches recomputed sum
        reported_cnt = solver_metrics.get("stance_sample_count")
        if reported_cnt is not None and int(reported_cnt) != stance_samples:
            return {
                "archetype": arch,
                "required": req,
                "present": sorted(present_set),
                "missing": ["stance_count_mismatch"],
                "stance_sample_count": stance_samples,
                "complete": False,
            }
    else:
        # Without per_pad_stance_frames we cannot verify per-quadrant coverage!
        return {
            "archetype": arch,
            "required": req,
            "present": [],
            "missing": req,
            "stance_sample_count": 0,
            "complete": False,
        }

    # Reject quadruped 4-quadrant evidence folded silently into biped L/R unless archetype explicitly matches
    sm_arch = solver_metrics.get("archetype")
    if sm_arch and str(sm_arch).lower() != str(arch).lower():
        return {
            "archetype": arch,
            "required": req,
            "present": sorted(present_set),
            "missing": [f"archetype_mismatch:{sm_arch}!={arch}"],
            "stance_sample_count": stance_samples,
            "complete": False,
        }

    missing = [q for q in req if q not in present_set]
    complete = (len(missing) == 0) and (stance_samples > 0)
    return {
        "archetype": arch,
        "required": req,
        "present": sorted(present_set),
        "missing": missing,
        "stance_sample_count": int(stance_samples),
        "complete": bool(complete),
    }


def _find_gltf_root_bone_names(gltf: dict[str, Any]) -> set[str]:
    """Identify true root bone name(s) solely from glTF skin hierarchy (no parent within skin joints)."""
    nodes = gltf.get("nodes", [])
    skins = gltf.get("skins", [])
    root_names: set[str] = set()
    for skin in skins:
        joints = [j for j in skin.get("joints", []) if isinstance(j, int) and 0 <= j < len(nodes)]
        joint_set = set(joints)
        has_parent_joint: set[int] = set()
        for ji in joints:
            for ch in nodes[ji].get("children", []):
                if ch in joint_set:
                    has_parent_joint.add(ch)
        for ji in joints:
            if ji not in has_parent_joint:
                nm = nodes[ji].get("name")
                if nm:
                    root_names.add(str(nm))
        if len(root_names) > 1 and not has_parent_joint:
            skel = skin.get("skeleton")
            if isinstance(skel, int) and 0 <= skel < len(nodes) and nodes[skel].get("name"):
                root_names = {str(nodes[skel]["name"])}
            elif "Root" in root_names:
                root_names = {"Root"}
    if not root_names:
        root_names.add("Root")
    return root_names


def _read_glb_json(glb_path: Path | str) -> tuple[int, dict[str, Any], bytes, int]:
    p = Path(glb_path)
    data = p.read_bytes()
    if len(data) < 20:
        raise ValueError(f"GLB too small ({len(data)} bytes): {p}")
    magic, version, _ = struct.unpack_from("<III", data, 0)
    if magic != 0x46546C67:
        raise ValueError(f"Invalid GLB magic in {p}")
    chunk_len, chunk_type = struct.unpack_from("<II", data, 12)
    if chunk_type != 0x4E4F534A or 20 + chunk_len > len(data):
        raise ValueError(f"Invalid or missing JSON chunk in {p}")
    gltf = json.loads(data[20 : 20 + chunk_len].decode("utf-8"))
    return int(version), gltf, data[20 + chunk_len :], len(data)


def strip_constant_child_trs_in_glb(
    glb_path: Path | str,
    *,
    root_node_names: tuple[str, ...] | None = None,
    extras_provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Strip non-Root child translation (including Prop_*) and all scale channels from glTF 2.0 binary tracks."""
    p = Path(glb_path)
    version, gltf, bin_rest, _ = _read_glb_json(p)
    nodes = gltf.get("nodes", [])
    root_set = set(root_node_names) if root_node_names else _find_gltf_root_bone_names(gltf)

    removed_child_t = 0
    removed_scale = 0
    for anim in gltf.get("animations", []):
        kept = []
        for ch in anim.get("channels", []):
            tgt = ch.get("target", {})
            ni = tgt.get("node")
            ch_path = tgt.get("path")
            nname = nodes[ni].get("name", "") if isinstance(ni, int) and 0 <= ni < len(nodes) else ""
            if ch_path == "scale":
                removed_scale += 1
                continue
            if ch_path == "translation" and nname not in root_set:
                removed_child_t += 1
                continue
            kept.append(ch)
        anim["channels"] = kept

    if extras_provenance is not None:
        asset = gltf.setdefault("asset", {"version": "2.0"})
        extras = asset.setdefault("extras", {})
        extras["monster_vnext_provenance"] = extras_provenance

    new_json = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    pad = (4 - (len(new_json) % 4)) % 4
    new_json += b" " * pad
    new_total = 12 + 8 + len(new_json) + len(bin_rest)
    out = (
        struct.pack("<III", 0x46546C67, version, new_total)
        + struct.pack("<II", len(new_json), 0x4E4F534A)
        + new_json
        + bin_rest
    )
    p.write_bytes(out)
    return {
        "removed_child_translation_channels": removed_child_t,
        "removed_scale_channels": removed_scale,
    }


def inspect_glb_binary_channels(
    glb_path: Path | str,
    *,
    root_node_names: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Parse GLB JSON header directly (zero Blender dependency) to audit animation channel hygiene & root hierarchy."""
    version, gltf, _, total_len = _read_glb_json(glb_path)
    nodes = gltf.get("nodes", [])
    anims = gltf.get("animations", [])
    meshes = gltf.get("meshes", [])
    skins = gltf.get("skins", [])
    accessors = gltf.get("accessors", [])
    root_set = set(root_node_names) if root_node_names else _find_gltf_root_bone_names(gltf)

    root_t: list[str] = []
    child_t: list[str] = []
    prop_t: list[str] = []
    rot_nodes: list[str] = []
    scale_nodes: list[str] = []

    for anim in anims:
        for ch in anim.get("channels", []):
            tgt = ch.get("target", {})
            ni = tgt.get("node")
            ch_path = tgt.get("path")
            nname = nodes[ni].get("name", f"node_{ni}") if isinstance(ni, int) and 0 <= ni < len(nodes) else "unknown"
            if ch_path == "translation":
                if nname in root_set:
                    root_t.append(nname)
                else:
                    if is_prop_bone_name(nname):
                        prop_t.append(nname)
                    child_t.append(nname)
            elif ch_path == "rotation":
                rot_nodes.append(nname)
            elif ch_path == "scale":
                scale_nodes.append(nname)

    # Strict deformable skin presence check on binary glTF JSON
    has_deformable_skin_contract = False
    for node in nodes:
        mi = node.get("mesh")
        si = node.get("skin")
        if not (isinstance(mi, int) and 0 <= mi < len(meshes) and isinstance(si, int) and 0 <= si < len(skins)):
            continue
        skin = skins[si]
        if not skin.get("joints"):
            continue
        for prim in meshes[mi].get("primitives", []):
            attrs = prim.get("attributes", {})
            if all(k in attrs for k in ("POSITION", "JOINTS_0", "WEIGHTS_0")):
                pos_acc = accessors[attrs["POSITION"]] if isinstance(attrs["POSITION"], int) and attrs["POSITION"] < len(accessors) else None
                if pos_acc and int(pos_acc.get("count", 0)) > 0:
                    has_deformable_skin_contract = True
                    break

    prov = gltf.get("asset", {}).get("extras", {}).get("monster_vnext_provenance")
    return {
        "glb_version": version,
        "glb_size_mb": round(total_len / (1024 * 1024), 3),
        "meshes_count": len(meshes),
        "skins_count": len(skins),
        "has_deformable_skin_contract": has_deformable_skin_contract,
        "root_bone_names": sorted(root_set),
        "animations_count": len(anims),
        "root_translation_channels": len(root_t),
        "prop_translation_channels": len(prop_t),
        "non_root_translation_channels": len(child_t),
        "non_root_translation_node_names": child_t,
        "rotation_channels": len(rot_nodes),
        "scale_channels": len(scale_nodes),
        "embedded_provenance": prov if isinstance(prov, dict) else None,
    }


def _load_npz_strict_no_torch(
    npz_path: Path | str,
    *,
    required_keys: tuple[str, ...] = (),
    max_total_bytes: int = 256 * 1024 * 1024,
) -> dict[str, np.ndarray]:
    """Pure NumPy/zipfile strict NPZ loader (no torch dep, allow_pickle=False, rejects object/NaN/Inf/zip bombs)."""
    import zipfile

    p = Path(npz_path)
    with zipfile.ZipFile(p, "r") as zf:
        total = sum(info.file_size for info in zf.infolist())
        if total > max_total_bytes:
            raise ValueError(f"NPZ uncompressed size {total} exceeds limit {max_total_bytes}")
    out: dict[str, np.ndarray] = {}
    with np.load(p, allow_pickle=False) as raw:
        for key in raw.files:
            arr = raw[key]
            if arr.dtype.kind == "O":
                raise ValueError(f"NPZ key {key!r} uses disallowed object dtype")
            if arr.dtype.kind in ("f", "c") and not np.all(np.isfinite(arr)):
                raise ValueError(f"NPZ key {key!r} contains NaN or Inf")
            out[key] = np.array(arr, copy=True)
    for req in required_keys:
        if req not in out:
            raise KeyError(f"NPZ missing required key {req!r}")
    return out


def bake_clean_vnext_glb(
    rig_blend_path: Path | str,
    motion_npz_path: Path | str,
    out_glb_path: Path | str,
    *,
    action_name: str = "monster_action",
) -> dict[str, Any]:
    """Bake solved motion NPZ (strict `allow_pickle=False`) into a clean GLB with embedded provenance."""
    import bpy
    from mathutils import Quaternion, Vector

    motion_npz = Path(motion_npz_path)
    motion_sha = compute_file_sha256(motion_npz)
    sol = _load_npz_strict_no_torch(motion_npz, required_keys=("bone_names", "root_pos", "local_quats", "fps"))

    bpy.ops.wm.open_mainfile(filepath=str(rig_blend_path))
    meshes = [
        o for o in bpy.context.scene.objects
        if o.type == "MESH"
        and not o.name.startswith("glTF_")
        and not any(c.name == "glTF_not_exported" for c in o.users_collection)
    ]
    arms = [o for o in bpy.context.scene.objects if o.type == "ARMATURE"]
    if not meshes or not arms:
        raise RuntimeError(f"Missing mesh/armature in {rig_blend_path}")
    arm = arms[0]

    for m in meshes:
        for mod in m.modifiers:
            if mod.type == "ARMATURE":
                mod.use_deform_preserve_volume = False

    b_names = [str(x) for x in sol["bone_names"]]
    root_pos = np.asarray(sol["root_pos"], dtype=np.float64)
    local_quats = np.asarray(sol["local_quats"], dtype=np.float64)
    fps = int(round(float(np.asarray(sol["fps"]).ravel()[0])))
    is_loop = bool(int(np.asarray(sol["is_loop"]).ravel()[0])) if "is_loop" in sol else False
    meta = json.loads(str(np.asarray(sol["metadata_json"]).item())) if "metadata_json" in sol else {}
    T = len(root_pos)

    scene = bpy.context.scene
    scene.render.fps = fps
    scene.render.fps_base = 1.0
    scene.frame_start = 0
    scene.frame_end = T - 1

    if arm.animation_data:
        arm.animation_data_clear()
    arm.animation_data_create()
    act = bpy.data.actions.new(name=action_name)
    arm.animation_data.action = act

    amw = arm.matrix_world
    root_bones = [b.name for b in arm.data.bones if b.parent is None]
    root_bone_name = root_bones[0] if root_bones else ("Root" if "Root" in arm.data.bones else b_names[0])
    root_rest_world_R_inv = (amw @ arm.data.bones[root_bone_name].matrix_local).to_3x3().inverted()

    for pb in arm.pose.bones:
        pb.rotation_mode = "QUATERNION"
        pb.location = (0.0, 0.0, 0.0)
        pb.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
        pb.scale = (1.0, 1.0, 1.0)

    for t in range(T):
        scene.frame_set(t)
        for bi, bn in enumerate(b_names):
            pb = arm.pose.bones.get(bn)
            if pb is None:
                continue
            q = local_quats[t, bi]
            pb.rotation_mode = "QUATERNION"
            pb.rotation_quaternion = Quaternion(
                (float(q[0]), float(q[1]), float(q[2]), float(q[3]))
            ).normalized()
            pb.keyframe_insert(data_path="rotation_quaternion", frame=t)
            if bn == root_bone_name:
                pb.location = root_rest_world_R_inv @ Vector(
                    (float(root_pos[t, 0]), float(root_pos[t, 1]), float(root_pos[t, 2]))
                )
                pb.keyframe_insert(data_path="location", frame=t)

    arm.hide_viewport = False
    try:
        arm.hide_set(False)
    except Exception:
        pass
    bpy.ops.object.select_all(action="DESELECT")
    for m in meshes:
        m.hide_viewport = False
        try:
            m.hide_set(False)
        except Exception:
            pass
        m.select_set(True)
    arm.select_set(True)
    bpy.context.view_layer.objects.active = arm

    out_glb = Path(out_glb_path)
    out_glb.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=str(out_glb),
        export_format="GLB",
        use_selection=True,
        export_animations=True,
        export_force_sampling=True,
        export_frame_step=1,
        export_optimize_animation_size=True,
        export_optimize_animation_keep_anim_armature=False,
        export_anim_single_armature=True,
        export_bake_animation=False,
        export_skins=True,
        export_all_influences=False,
        export_materials="EXPORT",
        export_yup=True,
    )

    provenance = {
        "schema": "monster-vnext-provenance-v1",
        "action_name": action_name,
        "motion_npz_sha256": motion_sha,
        "bone_names_sha256": compute_bone_names_sha256([b.name for b in arm.data.bones]),
        "frames": T,
        "fps": fps,
        "is_loop": is_loop,
        "archetype": meta.get("archetype"),
        "rig_npz_sha256": meta.get("rig_npz_sha256"),
        "contact_pads_sha256": meta.get("contact_pads_sha256"),
    }
    sanitized = strip_constant_child_trs_in_glb(
        out_glb,
        root_node_names=(root_bone_name,),
        extras_provenance=provenance,
    )
    return {
        "glb_path": str(out_glb),
        "glb_sha256": compute_file_sha256(out_glb),
        "frames": T,
        "fps": fps,
        "is_loop": is_loop,
        "root_bone": root_bone_name,
        "provenance": provenance,
        **sanitized,
    }


def _compute_mesh_set_metrics(
    mesh_objs: list[Any],
    *,
    arm: Any,
    is_loop: bool,
    expected_frames: int,
    z_floor_override: float | None = None,
) -> dict[str, Any]:
    """Multi-mesh evaluation checking body deformation, floor pen, strict multi-vertex prop drift, & loop wrap."""
    import bpy
    from mathutils import Vector

    all_meshes = sorted(mesh_objs, key=lambda o: o.name)
    body_meshes = [m for m in all_meshes if not is_prop_mesh_object(m)]
    prop_meshes = [m for m in all_meshes if is_prop_mesh_object(m)]
    if not body_meshes:
        body_meshes = all_meshes
        prop_meshes = []

    body_rest_info: list[dict[str, Any]] = []
    total_body_verts = 0
    max_inf = 0
    unweighted = 0
    max_w_err = 0.0
    has_skin = False
    rest_min_z_body = 1e9

    for m in body_meshes:
        n_v = len(m.data.vertices)
        total_body_verts += n_v
        has_arm_mod = any(mod.type == "ARMATURE" and mod.object is arm for mod in m.modifiers)
        if has_arm_mod and len(m.vertex_groups) > 0:
            has_skin = True
        for v in m.data.vertices:
            ws = [g.weight for g in v.groups if g.weight > 1e-5]
            if not ws:
                unweighted += 1
            else:
                max_inf = max(max_inf, len(ws))
                max_w_err = max(max_w_err, abs(sum(ws) - 1.0))

        rv = np.array([list(m.matrix_world @ v.co) for v in m.data.vertices], dtype=np.float64)
        if len(rv):
            rest_min_z_body = min(rest_min_z_body, float(rv[:, 2].min()))
        m.data.calc_loop_triangles()
        tris = np.array([[t.vertices[0], t.vertices[1], t.vertices[2]] for t in m.data.loop_triangles], dtype=np.int64)
        if len(tris):
            edges = np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
            rlen = np.linalg.norm(rv[edges[:, 0]] - rv[edges[:, 1]], axis=1)
            ve = rlen > 1e-6
        else:
            edges = np.zeros((0, 2), dtype=np.int64)
            rlen = np.zeros(0, dtype=np.float64)
            ve = np.zeros(0, dtype=bool)
        body_rest_info.append({
            "obj": m,
            "name": m.name,
            "rest_verts": rv,
            "edges": edges,
            "rest_len": rlen,
            "valid_e": ve,
        })

    if rest_min_z_body > 1e8:
        rest_min_z_body = 0.0
    z_floor = float(z_floor_override) if z_floor_override is not None else float(rest_min_z_body)

    # Strict prop attachment tracking: every rigid prop MUST have an anchor bone AND multi-vertex local invariance!
    prop_anchors: list[dict[str, Any]] = []
    unanchored_props: list[str] = []
    for pm in prop_meshes:
        if len(pm.data.vertices) == 0:
            continue
        has_arm_mod = any(mod.type == "ARMATURE" and mod.object is arm for mod in pm.modifiers)
        vg_sums: dict[str, float] = {}
        vg_names = {g.index: g.name for g in pm.vertex_groups}
        if has_arm_mod and vg_names:
            for v in pm.data.vertices:
                for g in v.groups:
                    if g.weight > 1e-4 and g.group in vg_names and vg_names[g.group] in arm.pose.bones:
                        bn = vg_names[g.group]
                        vg_sums[bn] = vg_sums.get(bn, 0.0) + g.weight
        anchor_bone = max(vg_sums, key=vg_sums.get) if vg_sums else None
        if anchor_bone is None and pm.parent is arm and pm.parent_bone and pm.parent_bone in arm.pose.bones:
            anchor_bone = pm.parent_bone
        is_flex = is_flexible_prop_mesh_name(pm.name)
        if anchor_bone is None and not is_flex:
            unanchored_props.append(pm.name)
        # Sample up to 64 deterministic vertices per prop to detect rotation/spin/shear drift!
        nv = len(pm.data.vertices)
        stride_s = max(1, nv // 64)
        sample_idx = np.arange(0, nv, stride_s, dtype=np.int64)
        prop_anchors.append({
            "obj": pm,
            "name": pm.name,
            "anchor_bone": anchor_bone,
            "is_flexible": is_flex,
            "sample_idx": sample_idx,
            "rest_local_pts": None,
        })

    scene = bpy.context.scene
    peak_max_stretch = 1.0
    peak_p999_stretch = 1.0
    peak_p99_stretch = 1.0
    peak_bad_edge = 0.0
    min_body_z_all = 1e9
    min_all_z_all = 1e9
    worst_p99_frame = 0
    worst_bad_edge_frame = 0
    worst_floor_frame = 0
    worst_floor_mesh = ""
    worst_stretch_mesh = ""
    max_prop_drift_mm = 0.0
    worst_prop_name = ""

    body_verts_f0 = body_verts_fend = None
    bone_mats_hist: list[dict[str, Any]] = []
    root_candidates = [b.name for b in arm.data.bones if b.parent is None]
    root_key = root_candidates[0] if root_candidates else next(iter(arm.pose.bones)).name

    for f in range(expected_frames):
        scene.frame_set(f)
        bpy.context.view_layer.update()
        deps = bpy.context.evaluated_depsgraph_get()

        frame_ratios: list[np.ndarray] = []
        frame_body_verts: list[np.ndarray] = []
        frame_max_r = 1.0
        frame_max_mesh = ""

        for info in body_rest_info:
            ev = info["obj"].evaluated_get(deps)
            em = ev.to_mesh()
            pv = np.array([list(ev.matrix_world @ v.co) for v in em.vertices], dtype=np.float64)
            ev.to_mesh_clear()
            frame_body_verts.append(pv)
            if len(pv):
                mz = float(pv[:, 2].min())
                if mz < min_body_z_all:
                    min_body_z_all = mz
                    worst_floor_frame = f
                    worst_floor_mesh = info["name"]
                if mz < min_all_z_all:
                    min_all_z_all = mz
            ve = info["valid_e"]
            if np.any(ve):
                e = info["edges"]
                plen = np.linalg.norm(pv[e[:, 0]] - pv[e[:, 1]], axis=1)
                rat = plen[ve] / info["rest_len"][ve]
                frame_ratios.append(rat)
                mr = float(rat.max())
                if mr > frame_max_r:
                    frame_max_r = mr
                    frame_max_mesh = info["name"]

        if frame_ratios:
            all_r = np.concatenate(frame_ratios)
            f_max = float(all_r.max())
            f_p999 = float(np.percentile(all_r, 99.9))
            f_p99 = float(np.percentile(all_r, 99.0))
            f_bad = float(np.mean((all_r > 1.8) | (all_r < 0.45)))
            if f_max > peak_max_stretch:
                peak_max_stretch = f_max
                worst_stretch_mesh = frame_max_mesh
            peak_p999_stretch = max(peak_p999_stretch, f_p999)
            if f_p99 > peak_p99_stretch:
                peak_p99_stretch = f_p99
                worst_p99_frame = f
            if f_bad > peak_bad_edge:
                peak_bad_edge = f_bad
                worst_bad_edge_frame = f

        bmats = {pb.name: (arm.matrix_world @ pb.matrix).copy() for pb in arm.pose.bones}
        bone_mats_hist.append(bmats)

        for pa in prop_anchors:
            ev = pa["obj"].evaluated_get(deps)
            em = ev.to_mesh()
            pv = np.array([list(ev.matrix_world @ v.co) for v in em.vertices], dtype=np.float64)
            ev.to_mesh_clear()
            if len(pv):
                min_all_z_all = min(min_all_z_all, float(pv[:, 2].min()))
            bn = pa["anchor_bone"]
            if bn and bn in bmats and len(pv) and not pa["is_flexible"]:
                bm_inv = bmats[bn].inverted()
                pts_sub = pv[pa["sample_idx"]]
                local_pts = np.array([list(bm_inv @ Vector(pt.tolist())) for pt in pts_sub], dtype=np.float64)
                if pa["rest_local_pts"] is None:
                    pa["rest_local_pts"] = local_pts
                else:
                    drift_mm = float(np.linalg.norm(local_pts - pa["rest_local_pts"], axis=1).max() * 1000.0)
                    if drift_mm > max_prop_drift_mm:
                        max_prop_drift_mm = drift_mm
                        worst_prop_name = pa["name"]

        if f == 0:
            body_verts_f0 = np.vstack(frame_body_verts) if frame_body_verts else np.zeros((0, 3))
        if f == expected_frames - 1:
            body_verts_fend = np.vstack(frame_body_verts) if frame_body_verts else np.zeros((0, 3))

    if min_body_z_all > 1e8:
        min_body_z_all = z_floor
    if min_all_z_all > 1e8:
        min_all_z_all = z_floor

    loop_rot_err_deg = loop_pos_err_mm = loop_mesh_err_mm = None
    wrap_rot_step_max_deg = interior_rot_step_max_deg = interior_rot_step_p95_deg = None
    wrap_root_acc_mm = interior_root_acc_p95_mm = None
    has_appended_closure_frame = False

    if is_loop and expected_frames >= 2 and bone_mats_hist:
        bm0 = bone_mats_hist[0]
        bm_end = bone_mats_hist[-1]
        root_delta = bm_end[root_key].to_translation() - bm0[root_key].to_translation()
        max_rot = max_pos = 0.0
        for bn in bm0:
            q0 = bm0[bn].to_quaternion().normalized()
            q1 = bm_end[bn].to_quaternion().normalized()
            ang = 2.0 * math.acos(min(1.0, abs(float(q0.dot(q1))))) * 180.0 / math.pi
            max_rot = max(max_rot, ang)
            p0 = bm0[bn].to_translation()
            p1 = bm_end[bn].to_translation() - root_delta
            max_pos = max(max_pos, float((p1 - p0).length) * 1000.0)
        mesh_diff = (
            float(np.linalg.norm((body_verts_fend - np.array(root_delta)[None, :]) - body_verts_f0, axis=1).max() * 1000.0)
            if (body_verts_f0 is not None and body_verts_fend is not None and len(body_verts_f0))
            else 0.0
        )
        loop_rot_err_deg = round(max_rot, 5)
        loop_pos_err_mm = round(max_pos, 5)
        loop_mesh_err_mm = round(mesh_diff, 5)

        if max_rot < 0.5 and max_pos < 1.0 and expected_frames >= 3:
            has_appended_closure_frame = True
            ind_count = expected_frames - 1
        else:
            ind_count = expected_frames

        if ind_count >= 2:
            frame_max_steps = []
            for t in range(ind_count):
                nxt = (t + 1) % ind_count
                bma, bmb = bone_mats_hist[t], bone_mats_hist[nxt]
                smax = 0.0
                for bn in bma:
                    qa = bma[bn].to_quaternion().normalized()
                    qb = bmb[bn].to_quaternion().normalized()
                    smax = max(smax, 2.0 * math.acos(min(1.0, abs(float(qa.dot(qb))))) * 180.0 / math.pi)
                frame_max_steps.append(smax)
            wrap_rot_step_max_deg = round(float(frame_max_steps[-1]), 3)
            if len(frame_max_steps) > 1:
                interior = frame_max_steps[:-1]
                interior_rot_step_max_deg = round(float(max(interior)), 3)
                interior_rot_step_p95_deg = round(float(np.percentile(interior, 95)), 3)

            root_pos_ind = np.array([list(bone_mats_hist[t][root_key].to_translation()) for t in range(ind_count)], dtype=np.float64)
            if has_appended_closure_frame:
                stride = np.array(bone_mats_hist[-1][root_key].to_translation() - bone_mats_hist[0][root_key].to_translation(), dtype=np.float64)
            else:
                stride = np.zeros(3, dtype=np.float64)
            r_next = np.roll(root_pos_ind, -1, axis=0)
            r_next[-1] = r_next[-1] + stride
            r_vel = r_next - root_pos_ind
            r_acc = np.linalg.norm(np.roll(r_vel, -1, axis=0) - r_vel, axis=1) * 1000.0
            # Check worst of seam-leaving (t=ind_count-1) and seam-entering (t=ind_count-2) accelerations!
            wrap_root_acc_mm = round(float(max(r_acc[-1], r_acc[-2] if len(r_acc) >= 2 else r_acc[-1])), 3)
            if len(r_acc) > 2:
                interior_root_acc_p95_mm = round(float(np.percentile(r_acc[:-2], 95)), 3)

    return {
        "vertices": int(total_body_verts),
        "has_deformable_skin": bool(has_skin and total_body_verts > 0),
        "meshes_checked": [m.name for m in body_meshes],
        "prop_meshes_checked": [m.name for m in prop_meshes],
        "unanchored_prop_meshes": unanchored_props,
        "z_floor_used_m": round(z_floor, 5),
        "body_rest_min_z_m": round(rest_min_z_body, 5),
        "bones": len(arm.data.bones),
        "bone_names_sha256": compute_bone_names_sha256([b.name for b in arm.data.bones]),
        "frames_evaluated": int(expected_frames),
        "has_appended_closure_frame": has_appended_closure_frame,
        "max_influences_per_vert": int(max_inf),
        "unweighted_vertices": int(unweighted),
        "max_weight_sum_err": round(float(max_w_err), 6),
        "real_anim_max_edge_stretch": round(peak_max_stretch, 4),
        "real_anim_p999_edge_stretch": round(peak_p999_stretch, 4),
        "real_anim_p99_edge_stretch": round(peak_p99_stretch, 4),
        "real_anim_bad_edge_ratio": round(peak_bad_edge, 6),
        "real_mesh_max_floor_pen_mm": round(max(0.0, (z_floor - min_body_z_all) * 1000.0), 3),
        "real_body_min_z_mm": round(min_body_z_all * 1000.0, 3),
        "real_all_mesh_min_z_mm": round(min_all_z_all * 1000.0, 3),
        "max_prop_drift_mm": round(max_prop_drift_mm, 3),
        "worst_prop_name": worst_prop_name,
        "loop_closure_rot_err_deg": loop_rot_err_deg,
        "loop_closure_bone_pos_err_mm": loop_pos_err_mm,
        "loop_closure_mesh_vert_err_mm": loop_mesh_err_mm,
        "wrap_rot_step_max_deg": wrap_rot_step_max_deg,
        "interior_rot_step_max_deg": interior_rot_step_max_deg,
        "interior_rot_step_p95_deg": interior_rot_step_p95_deg,
        "wrap_root_acc_mm": wrap_root_acc_mm,
        "interior_root_acc_p95_mm": interior_root_acc_p95_mm,
        "worst_frames": {
            "p99_stretch_frame": int(worst_p99_frame),
            "bad_edge_frame": int(worst_bad_edge_frame),
            "floor_pen_frame": int(worst_floor_frame),
            "floor_pen_mesh": worst_floor_mesh,
            "max_stretch_mesh": worst_stretch_mesh,
        },
    }


def verify_reimported_glb(
    glb_path: Path | str,
    *,
    is_loop: bool = False,
    expected_frames: int | None = None,
    z_floor: float | None = None,
    root_motion_mode: str = "root_motion",
) -> dict[str, Any]:
    """Wipe Blender scene completely, re-import exported GLB, and verify ALL deformable meshes & rigid props."""
    import bpy

    p = Path(glb_path)
    bin_audit = inspect_glb_binary_channels(p)
    sha256 = compute_file_sha256(p)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(p))
    meshes = [
        o for o in bpy.context.scene.objects
        if o.type == "MESH"
        and not o.name.startswith("glTF_")
        and not any(c.name == "glTF_not_exported" for c in o.users_collection)
        and len(o.data.vertices) > 0
    ]
    arms = [o for o in bpy.context.scene.objects if o.type == "ARMATURE"]
    if not meshes or not arms:
        raise RuntimeError(f"Re-imported GLB missing mesh or armature: {p}")
    arm = arms[0]

    if expected_frames is None:
        if arm.animation_data and arm.animation_data.action:
            f0, f1 = arm.animation_data.action.frame_range
            expected_frames = max(1, int(round(f1 - f0)) + 1)
        else:
            expected_frames = 1

    mesh_metrics = _compute_mesh_set_metrics(
        meshes,
        arm=arm,
        is_loop=is_loop,
        expected_frames=expected_frames,
        z_floor_override=z_floor,
    )

    return {
        "glb": p.name,
        "glb_sha256": sha256,
        "root_motion_mode": root_motion_mode,
        "binary_channels": bin_audit,
        "embedded_provenance": bin_audit.get("embedded_provenance"),
        **mesh_metrics,
    }


def _gate_entry(status: str, value: Any, threshold: str, detail: str | None = None) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "pass": status == "pass",
        "status": status,
        "value": value,
        "threshold": threshold,
    }
    if detail:
        entry["detail"] = detail
    return entry


def evaluate_10_production_gates(
    verify_rec: dict[str, Any],
    solver_rec: dict[str, Any] | None = None,
    *,
    is_loop: bool = False,
    root_motion_mode: str = "root_motion",
    archetype: str | None = None,
    max_foot_slip_p95_mms: float = 35.0,
) -> dict[str, Any]:
    """Strict 10-Gate Production Contract Auditor with provenance binding, live coverage & wrap displacement."""
    bc = verify_rec["binary_channels"]
    sm = unwrap_solver_metrics(solver_rec)
    arch = archetype or (str(sm.get("archetype")) if isinstance(sm, dict) and sm.get("archetype") else None)
    solver_present = isinstance(sm, dict) and any(
        k in sm for k in ("max_self_collision_mm", "max_anat_limit_viol_deg", "mean_stance_hover_mm", "p95_foot_slip_mms")
    )

    # Provenance cross-check: block reusing another asset's or motion's solver JSON!
    prov_errors: list[str] = []
    required_prov_keys = ("motion_npz_sha256", "bone_names_sha256", "frames", "archetype")
    if solver_present and isinstance(sm, dict):
        sm_prov = sm.get("provenance") if isinstance(sm.get("provenance"), dict) else None
        glb_prov = (
            verify_rec.get("embedded_provenance")
            if isinstance(verify_rec.get("embedded_provenance"), dict)
            else verify_rec.get("provenance")
            if isinstance(verify_rec.get("provenance"), dict)
            else None
        )
        if not sm_prov:
            prov_errors.append("missing_solver_provenance")
        elif not glb_prov:
            prov_errors.append("missing_glb_provenance")
        else:
            for pk in required_prov_keys:
                sv = sm_prov.get(pk) if pk != "frames" else (sm_prov.get("frames") if sm_prov.get("frames") is not None else sm_prov.get("frame_count"))
                gv = glb_prov.get(pk) if pk != "frames" else (glb_prov.get("frames") if glb_prov.get("frames") is not None else glb_prov.get("frame_count"))
                if pk == "frames":
                    sv_ok = isinstance(sv, (int, float)) and not isinstance(sv, bool) and int(sv) > 0 and float(sv) == int(sv)
                    gv_ok = isinstance(gv, (int, float)) and not isinstance(gv, bool) and int(gv) > 0 and float(gv) == int(gv)
                    if not sv_ok:
                        prov_errors.append("missing_solver_frames")
                    elif not gv_ok:
                        prov_errors.append("missing_glb_frames")
                    elif int(sv) != int(gv):
                        prov_errors.append(f"frames_mismatch:{int(sv)}!={int(gv)}")
                elif pk == "archetype":
                    sv_s = str(sv).strip().lower() if isinstance(sv, str) else ""
                    gv_s = str(gv).strip().lower() if isinstance(gv, str) else ""
                    if not sv_s:
                        prov_errors.append("missing_solver_archetype")
                    elif not gv_s:
                        prov_errors.append("missing_glb_archetype")
                    elif sv_s != gv_s:
                        prov_errors.append(f"archetype_mismatch:{sv_s}!={gv_s}")
                else:
                    sv_s = str(sv).strip() if isinstance(sv, str) else ""
                    gv_s = str(gv).strip() if isinstance(gv, str) else ""
                    if not sv_s:
                        prov_errors.append(f"missing_solver_{pk}")
                    elif not gv_s:
                        prov_errors.append(f"missing_glb_{pk}")
                    elif sv_s != gv_s:
                        prov_errors.append(f"{pk}_mismatch")
        if arch and sm.get("archetype") and str(sm["archetype"]).strip().lower() != str(arch).strip().lower():
            prov_errors.append(f"archetype_mismatch:{sm['archetype']}!={arch}")

    coverage = evaluate_contact_pad_coverage(sm, archetype=arch)

    # G01: strictly 0 non-root translation channels (INCLUDING Prop_*!)
    g01_ok = (
        bc.get("animations_count", 0) >= 1
        and bc.get("non_root_translation_channels", 1) == 0
        and bc.get("root_translation_channels", 0) <= 1
    )
    # G02
    g02_ok = bc.get("scale_channels", 1) == 0
    # G03
    has_skin = verify_rec.get("has_deformable_skin", True)
    verts_n = int(verify_rec.get("vertices", 0))
    g03_ok = (
        bool(has_skin)
        and verts_n > 0
        and verify_rec.get("max_influences_per_vert", 99) <= 4
        and verify_rec.get("unweighted_vertices", 1) == 0
        and _is_finite_nonneg(verify_rec.get("max_weight_sum_err"))
        and float(verify_rec.get("max_weight_sum_err", 1.0)) < 1e-4
    )
    # G04
    g04_val = float(verify_rec.get("real_anim_p99_edge_stretch", 99.0))
    g04_ok = math.isfinite(g04_val) and g04_val <= 1.35
    # G05
    g05_val = float(verify_rec.get("real_anim_bad_edge_ratio", 1.0))
    g05_ok = math.isfinite(g05_val) and g05_val <= 0.002
    # G06: floor penetration AND strict multi-vertex prop rigid drift & zero unanchored rigid props!
    g06_val = float(verify_rec.get("real_mesh_max_floor_pen_mm", 999.0))
    prop_drift = float(verify_rec.get("max_prop_drift_mm", 0.0) or 0.0)
    unanchored = list(verify_rec.get("unanchored_prop_meshes") or [])
    prop_ok = (len(unanchored) == 0) and (prop_drift <= 5.0 or len(verify_rec.get("prop_meshes_checked") or []) == 0)
    g06_ok = _is_finite_nonneg(g06_val) and (g06_val <= 3.0) and prop_ok
    g06_parts = []
    if verify_rec.get("prop_meshes_checked"):
        g06_parts.append(f"prop_drift={prop_drift:.2f}mm")
    if unanchored:
        g06_parts.append(f"unanchored={','.join(unanchored)}")
    g06_detail = "; ".join(g06_parts) if g06_parts else None

    # G07: Endpoint closure + independent wrap rotation step + independent wrap ROOT displacement/acceleration!
    if not is_loop:
        g07 = _gate_entry("pass", "once (no loop)", "N/A for :once")
    else:
        rot_err = verify_rec.get("loop_closure_rot_err_deg")
        mesh_err = verify_rec.get("loop_closure_mesh_vert_err_mm")
        wrap_rot = verify_rec.get("wrap_rot_step_max_deg")
        wrap_acc = verify_rec.get("wrap_root_acc_mm")
        int_rot_max = verify_rec.get("interior_rot_step_max_deg")
        int_acc_p95 = verify_rec.get("interior_root_acc_p95_mm")
        if rot_err is None or mesh_err is None or wrap_rot is None or wrap_acc is None:
            g07 = _gate_entry("unknown", "missing loop closure / wrap metrics", "close<=0.5deg&<=1.0mm, wrap_rot & wrap_root_acc required")
        else:
            endpoint_ok = float(mesh_err) <= 1.0 and float(rot_err) <= 0.5
            wrap_rot_limit = max(20.0, float(int_rot_max) * 1.5 + 3.0) if int_rot_max is not None else 20.0
            wrap_acc_limit = max(25.0, float(int_acc_p95) * 2.5 + 8.0) if int_acc_p95 is not None else 25.0
            wrap_rot_ok = math.isfinite(float(wrap_rot)) and float(wrap_rot) <= wrap_rot_limit
            wrap_acc_ok = math.isfinite(float(wrap_acc)) and float(wrap_acc) <= wrap_acc_limit
            val_str = f"close={rot_err}deg/{mesh_err}mm, wrap_rot={wrap_rot}deg, wrap_acc={wrap_acc}mm"
            g07 = _gate_entry(
                "pass" if (endpoint_ok and wrap_rot_ok and wrap_acc_ok) else "fail",
                val_str,
                f"close<=0.5deg&<=1.0mm, wrap_rot<={wrap_rot_limit:.1f}deg, wrap_acc<={wrap_acc_limit:.1f}mm",
            )

    # G08: Self-collision (must have solver evidence, valid provenance, AND explicit positive integer col_pairs_count!)
    col_pairs_n = sm.get("col_pairs_count") if isinstance(sm, dict) else None
    col_pairs_valid = isinstance(col_pairs_n, int) and not isinstance(col_pairs_n, bool) and col_pairs_n > 0
    col_raw = sm.get("max_self_collision_mm_raw", sm.get("max_self_collision_mm")) if isinstance(sm, dict) else None
    if prov_errors:
        g08 = _gate_entry("fail", f"provenance mismatch: {','.join(prov_errors)}", "matching solver provenance")
    elif not solver_present or col_raw is None or not col_pairs_valid:
        g08 = _gate_entry("unknown", "missing solver evidence or invalid/zero col_pairs_count", "<= 5.0 mm (col_pairs_count int > 0)")
    else:
        ok = _is_finite_nonneg(col_raw) and float(col_raw) <= 5.0
        g08 = _gate_entry("pass" if ok else "fail", f"{round(float(col_raw), 3)} mm", "<= 5.0 mm")

    # G09: Swing-Twist anatomical limits
    anat_raw = sm.get("max_anat_limit_viol_deg_raw", sm.get("max_anat_limit_viol_deg")) if isinstance(sm, dict) else None
    if prov_errors:
        g09 = _gate_entry("fail", f"provenance mismatch: {','.join(prov_errors)}", "matching solver provenance")
    elif not solver_present or anat_raw is None:
        g09 = _gate_entry("unknown", "missing solver evidence", "<= 1.0 deg")
    else:
        ok = _is_finite_nonneg(anat_raw) and float(anat_raw) <= 1.0
        g09 = _gate_entry("pass" if ok else "fail", f"{round(float(anat_raw), 3)} deg", "<= 1.0 deg")

    # G10: Contact precision + live-recomputed pad coverage + stance slip P95 (unrounded check!)
    slip_raw = sm.get("p95_foot_slip_mms_raw", sm.get("p95_foot_slip_mms")) if isinstance(sm, dict) else None
    if prov_errors:
        g10 = _gate_entry("fail", f"provenance mismatch: {','.join(prov_errors)}", "matching solver provenance")
    elif not solver_present or sm.get("mean_stance_hover_mm") is None or slip_raw is None:
        g10 = _gate_entry("unknown", "missing solver evidence", f"hover<=2.5mm, slip_p95<={max_foot_slip_p95_mms}mm/s, full pads")
    else:
        hover = float(sm["mean_stance_hover_mm"])
        slip_p95 = float(slip_raw)
        cov_ok = bool(coverage["complete"])
        samples_ok = int(coverage["stance_sample_count"]) > 0
        g10_ok = (
            samples_ok
            and cov_ok
            and _is_finite_nonneg(hover)
            and hover <= 2.5
            and _is_finite_nonneg(slip_p95)
            and slip_p95 <= max_foot_slip_p95_mms
        )
        val_str = f"hover={hover}mm, slip_p95={round(slip_p95, 2)}mm/s, pads={len(coverage['present'])}, samples={coverage['stance_sample_count']}"
        detail_parts = []
        if not samples_ok:
            detail_parts.append("zero_stance_samples")
        if coverage["missing"]:
            detail_parts.append(f"missing_pads={','.join(coverage['missing'])}")
        if slip_p95 > max_foot_slip_p95_mms:
            detail_parts.append(f"slip_p95>{max_foot_slip_p95_mms}")
        g10 = _gate_entry(
            "pass" if g10_ok else "fail",
            val_str,
            f"hover<=2.5mm, slip_p95<={max_foot_slip_p95_mms}mm/s, pads={coverage['required'] or 'required'}",
            "; ".join(detail_parts) if detail_parts else None,
        )

    gates = {
        "G01_zero_child_translation_tracks": _gate_entry(
            "pass" if g01_ok else "fail",
            f"root={bc.get('root_translation_channels', 0)}, child={bc.get('non_root_translation_channels', 0)}",
            "anims>=1, root<=1, child==0",
        ),
        "G02_zero_scale_tracks": _gate_entry(
            "pass" if g02_ok else "fail",
            bc.get("scale_channels", 0),
            "== 0",
        ),
        "G03_engine_skin_weight_contract": _gate_entry(
            "pass" if g03_ok else "fail",
            f"skin={has_skin}, max_inf={verify_rec.get('max_influences_per_vert')}, unwt={verify_rec.get('unweighted_vertices')}, err={verify_rec.get('max_weight_sum_err')}",
            "skin=True, <=4, unwt=0, err<1e-4",
        ),
        "G04_real_mesh_p99_edge_stretch": _gate_entry(
            "pass" if g04_ok else "fail",
            g04_val,
            "<= 1.35x",
        ),
        "G05_real_mesh_bad_edge_ratio": _gate_entry(
            "pass" if g05_ok else "fail",
            f"{g05_val * 100:.4f}%",
            "<= 0.20%",
        ),
        "G06_real_full_mesh_floor_penetration": _gate_entry(
            "pass" if g06_ok else "fail",
            f"{g06_val} mm",
            "<= 3.0 mm" + (" & prop_drift<=5.0mm & anchored" if verify_rec.get("prop_meshes_checked") else ""),
            g06_detail,
        ),
        "G07_loop_closure_c1_contract": g07,
        "G08_full_body_self_collision": g08,
        "G09_swing_twist_anatomical_limits": g09,
        "G10_stance_ground_contact_precision": g10,
    }
    passed_count = sum(1 for g in gates.values() if g["pass"])
    return {
        "schema": AUDIT_SCHEMA_VERSION,
        "root_motion_mode": root_motion_mode,
        "glb_sha256": verify_rec.get("glb_sha256"),
        "provenance_errors": prov_errors,
        "solver_evidence_present": bool(solver_present and not prov_errors),
        "stance_sample_count": int(coverage["stance_sample_count"]),
        "p95_foot_slip_mms": round(float(slip_raw), 2) if (slip_raw is not None and math.isfinite(float(slip_raw))) else None,
        "contact_pad_coverage": coverage,
        "all_passed": passed_count == len(gates),
        "score": f"{passed_count}/{len(gates)}",
        "passed_count": passed_count,
        "total_gates": len(gates),
        "gates": gates,
    }
