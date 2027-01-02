"""vnext_skinning.py — Monster vNext Topology-Spec Rig Purification, Intrinsic Geodesic Skinning,
Equipment Rigid Mount Protection, Spatial Footpad Extraction, and Multi-Mesh Gate 1 Audit.
"""

from __future__ import annotations

import json
import math
import re
import time
from pathlib import Path
from typing import Any

import numpy as np

try:
    from scipy.sparse import csr_matrix, diags, identity
    from scipy.sparse.csgraph import connected_components
    from scipy.sparse.linalg import splu, spsolve
    from scipy.spatial import ConvexHull, cKDTree
except ImportError:  # pragma: no cover - allow pure-NumPy helpers without scipy
    csr_matrix = diags = identity = None  # type: ignore[assignment]
    connected_components = None  # type: ignore[assignment]
    splu = spsolve = None  # type: ignore[assignment]
    ConvexHull = cKDTree = None  # type: ignore[assignment]

_EXP_NEG_50 = math.exp(-50.0)


def _require_scipy(feature: str = "sparse geodesic skinning") -> None:
    if csr_matrix is None or connected_components is None or splu is None:
        raise ImportError(f"scipy is required for {feature}")


RIG_SEMANTICS_SCHEMA = "monster-rig-semantics-vnext-2"

_PARASITIC_PREFIXES = ("HeadX", "Pair", "Flex", "Rigid", "Extra")
_PROP_BONE_PREFIXES = (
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
_CORE_KEEP_PREFIXES = (
    "Root",
    "Hips",
    "Pelvis",
    "Spine",
    "Chest",
    "Neck",
    "Head",
    "Jaw",
    "Tail",
    "Shoulder",
    "Scapula",
    "Arm",
    "UpperArm",
    "LowerArm",
    "Forearm",
    "Hand",
    "Front",
    "UpperLeg",
    "Thigh",
    "LowerLeg",
    "Shin",
    "Foot",
    "HindPaw",
    "Toe",
    "Toes",
    "Hind",
    "Wing",
    "Coxa",
    "Femur",
    "Tibia",
    "Tarsus",
    "Ear",
    "Finger",
    *_PROP_BONE_PREFIXES,
)

_CONTACT_EE_RE = re.compile(
    r"^(Hand|FrontPaw|Foot|HindPaw|Toes?|Tarsus\d*)(\.|$|_)",
    re.IGNORECASE,
)


def is_prop_bone_name(name: str) -> bool:
    return name.startswith(_PROP_BONE_PREFIXES)


def is_prop_mesh_name(name: str) -> bool:
    if name.startswith("Prop_"):
        return True
    # Boundary-aware check so "bow" never matches "Elbow" and avoids sample-specific names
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


def point_to_segment_dist_and_t(pts: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized Euclidean distance from points [N, 3] to line segment a -> b."""
    ab = b - a
    ab2 = float(np.dot(ab, ab))
    if ab2 < 1e-12:
        return np.linalg.norm(pts - a[None, :], axis=1), np.zeros(len(pts), dtype=np.float64)
    ap = pts - a[None, :]
    t = np.clip((ap @ ab) / ab2, 0.0, 1.0)
    proj = a[None, :] + t[:, None] * ab[None, :]
    return np.linalg.norm(pts - proj, axis=1), t


def continuous_top_k_projection(
    W: np.ndarray,
    k: int = 4,
    *,
    tie_break_dists: np.ndarray | None = None,
) -> np.ndarray:
    """C0-continuous projection onto the <=k-sparse probability simplex with deterministic tie-breaking.

    When all top-(k+1) entries are tied (or within 1e-6 flat plateau), selects the top-k indices
    stably by `(tie_break_dists, bone_index)` with uniform 1/k weight so a 1e-9 epsilon perturbation
    never abruptly flips 100% weight from bone 0 to bone 4.
    """
    W = np.asarray(W, dtype=np.float64)
    if W.ndim != 2 or W.shape[0] == 0:
        return W.copy()
    if W.shape[1] <= k:
        W_pos = np.clip(W, 0.0, None)
        row_sum = W_pos.sum(axis=1, keepdims=True)
        zero_r = row_sum.ravel() < 1e-12
        out = np.where(zero_r[:, None], 1.0 / max(W.shape[1], 1), W_pos / np.maximum(row_sum, 1e-12))
        return out

    W_pos = np.clip(W, 0.0, None)
    part = np.partition(W_pos, W_pos.shape[1] - (k + 1), axis=1)
    tau = part[:, W_pos.shape[1] - (k + 1) : W_pos.shape[1] - k]
    W_soft = np.maximum(W_pos - tau, 0.0)

    nz_counts = np.count_nonzero(W_soft > 0.0, axis=1)
    over = np.where(nz_counts > k)[0]
    for r in over:
        if tie_break_dists is not None:
            order = sorted(range(W_soft.shape[1]), key=lambda j: (-W_soft[r, j], float(tie_break_dists[r, j]), j))
            drop = order[k:]
        else:
            order = sorted(range(W_soft.shape[1]), key=lambda j: (-W_soft[r, j], j))
            drop = order[k:]
        W_soft[r, drop] = 0.0

    # Handle exact ties and near-flat plateaus (max - tau < 1e-6) deterministically!
    row_max = W_pos.max(axis=1, keepdims=True)
    flat_tie = ((row_max - tau).ravel() < 1e-6) | (W_soft.sum(axis=1) < 1e-8)
    for r in np.where(flat_tie)[0]:
        rm = float(row_max[r, 0])
        if tie_break_dists is not None:
            order = sorted(
                range(W_pos.shape[1]),
                key=lambda j: (
                    0 if abs(W_pos[r, j] - rm) < 1e-5 else 1,
                    -round(float(W_pos[r, j]), 5),
                    float(tie_break_dists[r, j]),
                    j,
                ),
            )
        else:
            order = sorted(
                range(W_pos.shape[1]),
                key=lambda j: (0 if abs(W_pos[r, j] - rm) < 1e-5 else 1, -round(float(W_pos[r, j]), 5), j),
            )
        top = order[:k]
        W_soft[r] = 0.0
        if rm > 1e-12:
            vals = np.array([W_pos[r, j] for j in top], dtype=np.float64)
            # If practically identical, use exact uniform 1/k
            if float(vals.max() - vals.min()) < 1e-5:
                W_soft[r, top] = 1.0 / len(top)
            else:
                W_soft[r, top] = vals / max(float(vals.sum()), 1e-12)
        else:
            W_soft[r, top[0]] = 1.0

    rsum = np.maximum(W_soft.sum(axis=1, keepdims=True), 1e-12)
    return W_soft / rsum


def detect_duplicate_and_zero_length_bones(
    bone_names: list[str],
    bone_heads: np.ndarray,
    bone_tails: np.ndarray,
    *,
    eps: float = 1e-4,
    protect_props: bool = True,
) -> dict[str, Any]:
    """Detect zero-length (< eps) and coincident-endpoint duplicate bones (head & tail match within eps).

    Returns:
      zero_length_bones: list[str]
      duplicate_bones: dict[removed_name -> kept_canonical_name]
    """
    heads = np.asarray(bone_heads, dtype=np.float64)
    tails = np.asarray(bone_tails, dtype=np.float64)
    zero_len: list[str] = []
    duplicates: dict[str, str] = {}
    kept_sigs: list[tuple[str, np.ndarray, np.ndarray]] = []

    for i, name in enumerate(bone_names):
        if name == "Root" or (protect_props and is_prop_bone_name(name)):
            kept_sigs.append((name, heads[i], tails[i]))
            continue
        length = float(np.linalg.norm(tails[i] - heads[i]))
        if length < eps:
            zero_len.append(name)
            continue
        matched = None
        for kn, kh, kt in kept_sigs:
            if protect_props and is_prop_bone_name(kn):
                continue
            if float(np.linalg.norm(heads[i] - kh)) < eps and float(np.linalg.norm(tails[i] - kt)) < eps:
                matched = kn
                break
        if matched is not None:
            duplicates[name] = matched
        else:
            kept_sigs.append((name, heads[i], tails[i]))

    return {
        "zero_length_bones": zero_len,
        "duplicate_bones": duplicates,
    }


def infer_forward_y_sign(
    bone_names: list[str] | None = None,
    bone_heads: np.ndarray | None = None,
    forward_axis: str = "auto",
) -> float:
    """Return +1.0 if character faces +Y, -1.0 if character faces -Y (never blindly assumes +Y)."""
    fa = (forward_axis or "auto").strip().upper()
    if fa in ("+Y", "Y"):
        return 1.0
    if fa == "-Y":
        return -1.0
    if bone_names and bone_heads is not None and len(bone_names) == len(bone_heads):
        front_ys, back_ys = [], []
        for i, bn in enumerate(bone_names):
            low = bn.lower()
            if low.startswith(("head", "jaw", "neck")):
                front_ys.append(float(bone_heads[i, 1]))
            elif low.startswith(("hips", "pelvis", "thigh", "upperleg", "foot", "tail")):
                back_ys.append(float(bone_heads[i, 1]))
        if front_ys and back_ys:
            diff = float(np.median(front_ys) - np.median(back_ys))
            if abs(diff) > 1e-3:
                return 1.0 if diff > 0.0 else -1.0
    return 1.0


def detect_ground_clusters_by_quadrant(
    verts_w: np.ndarray,
    *,
    archetype: str = "quadruped",
    l_sign: float = 1.0,
    max_z_ratio: float = 0.05,
    z_floor: float | None = None,
    body_y_mid: float | None = None,
    forward_y_sign: float = 1.0,
    min_front_back_sep_ratio: float = 0.12,
) -> dict[str, dict[str, Any]]:
    """Pure spatial-geometry detection of real near-ground vertex support clusters.

    Uses torso/body Y midpoint + `forward_y_sign` + minimum front/back separation so two hind feet
    spanning 8cm can NEVER be falsely split into 4 quadrants (FL/FR/HL/HR).
    """
    verts = np.asarray(verts_w, dtype=np.float64)
    if len(verts) == 0:
        return {}
    zf = float(verts[:, 2].min()) if z_floor is None else float(z_floor)
    H = max(float(verts[:, 2].max() - zf), 1e-4)
    z_thresh = zf + max_z_ratio * H
    low_mask = verts[:, 2] <= z_thresh
    low_idx = np.where(low_mask)[0]
    if len(low_idx) == 0:
        return {}
    low_pts = verts[low_idx]

    clusters: dict[str, dict[str, Any]] = {}
    if archetype == "biped":
        for label, sm in [("L", low_pts[:, 0] * l_sign >= 0.0), ("R", low_pts[:, 0] * l_sign < 0.0)]:
            sel = low_idx[sm]
            if len(sel) >= 4:
                pts = verts[sel]
                clusters[label] = {
                    "vert_indices": sel,
                    "count": int(len(sel)),
                    "centroid": pts.mean(axis=0),
                    "z_min": float(pts[:, 2].min()),
                    "z_min_rel_h": float((pts[:, 2].min() - zf) / H),
                }
        return clusters

    # Quadruped / manylegs: use torso midpoint along forward axis, NOT extreme min/max of near-ground pts!
    fwd_coord = low_pts[:, 1] * float(forward_y_sign)
    if body_y_mid is not None:
        split_fwd = float(body_y_mid) * float(forward_y_sign)
    else:
        split_fwd = 0.5 * (float(verts[:, 1].min()) + float(verts[:, 1].max())) * float(forward_y_sign)

    # Check if ground points genuinely span both front and back halves OR lie solely on one half
    fwd_span = float(fwd_coord.max() - fwd_coord.min())
    min_sep = min_front_back_sep_ratio * H
    if fwd_span < min_sep:
        # All near-ground points belong to a single half (front OR back relative to body midpoint)
        half = "F" if float(np.median(fwd_coord)) >= split_fwd else "H"
        for side, sm in [("L", low_pts[:, 0] * l_sign >= 0.0), ("R", low_pts[:, 0] * l_sign < 0.0)]:
            sel = low_idx[sm]
            if len(sel) >= 4:
                pts = verts[sel]
                clusters[half + side] = {
                    "vert_indices": sel,
                    "count": int(len(sel)),
                    "centroid": pts.mean(axis=0),
                    "z_min": float(pts[:, 2].min()),
                    "z_min_rel_h": float((pts[:, 2].min() - zf) / H),
                }
        return clusters

    for label, cond in [
        ("FL", (low_pts[:, 0] * l_sign >= 0.0) & (fwd_coord >= split_fwd)),
        ("FR", (low_pts[:, 0] * l_sign < 0.0) & (fwd_coord >= split_fwd)),
        ("HL", (low_pts[:, 0] * l_sign >= 0.0) & (fwd_coord < split_fwd)),
        ("HR", (low_pts[:, 0] * l_sign < 0.0) & (fwd_coord < split_fwd)),
    ]:
        sel = low_idx[cond]
        if len(sel) >= 4:
            pts = verts[sel]
            clusters[label] = {
                "vert_indices": sel,
                "count": int(len(sel)),
                "centroid": pts.mean(axis=0),
                "z_min": float(pts[:, 2].min()),
                "z_min_rel_h": float((pts[:, 2].min() - zf) / H),
            }

    # Final safety guard: if front & hind clusters exist on same side but centroids < min_sep, merge to dominant half
    for side in ("L", "R"):
        fk, hk = "F" + side, "H" + side
        if fk in clusters and hk in clusters:
            sep = abs(float(clusters[fk]["centroid"][1] - clusters[hk]["centroid"][1]))
            if sep < min_sep:
                merged_idx = np.concatenate([clusters[fk]["vert_indices"], clusters[hk]["vert_indices"]])
                mpts = verts[merged_idx]
                keep_k = fk if (float(mpts[:, 1].mean()) * forward_y_sign >= split_fwd) else hk
                del_k = hk if keep_k == fk else fk
                clusters[keep_k] = {
                    "vert_indices": merged_idx,
                    "count": int(len(merged_idx)),
                    "centroid": mpts.mean(axis=0),
                    "z_min": float(mpts[:, 2].min()),
                    "z_min_rel_h": float((mpts[:, 2].min() - zf) / H),
                }
                del clusters[del_k]
    return clusters


def _point_to_segment_dist(pts: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Vectorized Euclidean distance from points [N, 3] to line segment a -> b (bit-consistent with point_to_segment_dist_and_t)."""
    ab = b - a
    ab2 = float(np.dot(ab, ab))
    if ab2 < 1e-12:
        return np.linalg.norm(pts - a[None, :], axis=1)
    ap = pts - a[None, :]
    t = np.clip((ap @ ab) / ab2, 0.0, 1.0)
    proj = a[None, :] + t[:, None] * ab[None, :]
    return np.linalg.norm(pts - proj, axis=1)


def _choose_bone_block_width(
    n_verts: int,
    n_bones: int,
    *,
    bone_block_size: int | None = None,
    memory_budget_mb: float = 24.0,
) -> int:
    """Choose bone block width for chunked RHS/solve under a working-set memory budget."""
    if n_bones <= 0:
        return 1
    if bone_block_size is not None:
        return max(1, min(int(bone_block_size), n_bones))
    budget_bytes = max(int(float(memory_budget_mb) * 1024.0 * 1024.0), 1024 * 1024)
    # Keep ~3 block-sized float64 arrays (rhs + sol + temporary) within budget.
    bytes_per_col = max(int(n_verts) * 24, 1)
    adaptive = max(1, budget_bytes // bytes_per_col)
    return max(1, min(adaptive, 32, n_bones))


def _factorize_geodesic_system(M: int, L_loc: Any, alpha_val: float) -> Any:
    """Factorize SPD system (I + alpha * L_loc) once using symmetric minimum-degree ordering."""
    _require_scipy("geodesic Laplacian factorization")
    sys_mat = (identity(M, format="csc") + float(alpha_val) * L_loc).tocsc()
    return splu(sys_mat, permc_spec="MMD_AT_PLUS_A")


def _factorize_geodesic_system_colamd(M: int, L_loc: Any, alpha_val: float) -> Any:
    """Factorize (I + alpha * L_loc) using SciPy spsolve's default COLAMD ordering for exact baseline fallback."""
    _require_scipy("geodesic Laplacian factorization")
    sys_mat = (identity(M, format="csc") + float(alpha_val) * L_loc).tocsc()
    return splu(sys_mat, permc_spec="COLAMD")


def _compute_component_seed_meta(
    c_verts: np.ndarray,
    b_heads: np.ndarray,
    b_tails: np.ndarray,
    bone_hop: np.ndarray,
    b_sides: np.ndarray,
    l_sign: float,
    H: float,
    isolate_lr_midline: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Compute per-vertex nearest bone, min_d, sigma, and baseline-order exp_denom in <=4 MiB vertex chunks."""
    M = len(c_verts)
    n_b = len(b_heads)
    min_d = np.full(M, np.inf, dtype=np.float64)
    nearest_b = np.zeros(M, dtype=np.int32)
    exp_denom = np.empty(M, dtype=np.float64)
    if isolate_lr_midline:
        v_side: np.ndarray | None = np.where(
            c_verts[:, 0] * l_sign > 0.02 * H,
            1,
            np.where(c_verts[:, 0] * l_sign < -0.02 * H, -1, 0),
        ).astype(np.int8, copy=False)
    else:
        v_side = None

    # Keep temporary (v_chunk, n_b) float64 buffer <= 4 MiB while matching baseline exp_l.sum(axis=1) bit-for-bit.
    v_chunk = max(1, min(4096, (4 * 1024 * 1024) // max(n_b * 8, 1)))
    exp_chunk = np.empty((min(M, v_chunk), n_b), dtype=np.float64)
    for vs in range(0, M, v_chunk):
        ve = min(vs + v_chunk, M)
        clen = ve - vs
        pts_c = c_verts[vs:ve]
        md_c = min_d[vs:ve]
        nb_c = nearest_b[vs:ve]
        for bi in range(n_b):
            d_c = _point_to_segment_dist(pts_c, b_heads[bi], b_tails[bi])
            better = d_c < md_c
            if np.any(better):
                md_c[better] = d_c[better]
                nb_c[better] = bi
        sig_c = np.maximum(0.022 * H, 0.30 * md_c)
        vs_c = v_side[vs:ve] if v_side is not None else None
        ec = exp_chunk[:clen]
        ec.fill(_EXP_NEG_50)
        for bi in range(n_b):
            valid_c = bone_hop[nb_c, bi] <= 2
            if isolate_lr_midline and vs_c is not None and b_sides[bi] != 0:
                valid_c &= (vs_c == 0) | (vs_c == b_sides[bi])
            valid_c |= nb_c == bi
            nz_c = np.flatnonzero(valid_c)
            if len(nz_c) > 0:
                d_v = _point_to_segment_dist(pts_c[nz_c], b_heads[bi], b_tails[bi])
                logits_v = -(((d_v - md_c[nz_c]) / sig_c[nz_c]) ** 2)
                ec[nz_c, bi] = np.exp(np.clip(logits_v, -50.0, 0.0))
        exp_denom[vs:ve] = np.maximum(ec.sum(axis=1), 1e-12)
    del exp_chunk
    sigma = np.maximum(0.022 * H, 0.30 * min_d)
    return min_d, nearest_b, sigma, exp_denom, v_side


def _has_dominant_bones_near_tie(col_sums: np.ndarray, n_verts: int) -> bool:
    """Return True if any top-4 dominant_bones ranking pair or rank-4/5 cutoff is within floating-point tie tolerance."""
    n_b = len(col_sums)
    if n_b < 2:
        return False
    order = np.argsort(-col_sums)
    sorted_sums = col_sums[order]
    tol = max(1e-9, 1e-10 * float(max(n_verts, 1)))
    limit = min(4, n_b - 1)
    for i in range(limit):
        a = float(sorted_sums[i])
        b = float(sorted_sums[i + 1])
        if (a > 0.0 or b > 0.0) and abs(a - b) <= tol:
            return True
    return False


def _solve_stage_baseline_colamd_forward(
    M: int,
    n_b: int,
    k_store: int,
    lu_colamd: Any,
    rhs_buf: np.ndarray,
    top_val: np.ndarray,
    top_idx: np.ndarray,
    cur_min_val: np.ndarray,
    cur_min_slot: np.ndarray,
    c_verts: np.ndarray,
    b_heads: np.ndarray,
    b_tails: np.ndarray,
    fill_rhs_fn: Any,
    *,
    block_w: int,
    memory_budget_mb: float = 24.0,
    partial_out: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    return_col_sums: bool = False,
) -> tuple[np.ndarray, np.ndarray, int, np.ndarray | None]:
    """Exact baseline COLAMD forward solve (never adjoint trans='T') within memory budget.

    When M * n_b * 8 fits inside memory_budget_mb, solves the full (M, n_b) RHS in a single forward call
    (bit-identical to scipy.sparse.linalg.spsolve). Otherwise uses blocked forward solves + row-batched
    forward recomputation so memory remains bounded.
    """
    budget_bytes = max(int(float(memory_budget_mb) * 1024.0 * 1024.0), 1024 * 1024)
    full_bytes = int(M) * int(n_b) * 8

    if full_bytes <= budget_bytes:
        rhs_all = np.empty((M, n_b), dtype=np.float64)
        for b0 in range(0, n_b, block_w):
            b1 = min(b0 + block_w, n_b)
            fill_rhs_fn(rhs_all[:, b0:b1], b0, b1)
        sol_all = lu_colamd.solve(rhs_all)
        del rhs_all
        if sol_all.ndim == 1:
            sol_all = sol_all[:, None]
        if n_b <= k_store:
            W_proj = continuous_top_k_projection(sol_all, k=k_store)
            n_ties = 0
        else:
            d_all = _compute_distance_rows(c_verts, b_heads, b_tails)
            W_proj = continuous_top_k_projection(sol_all, k=k_store, tie_break_dists=d_all)
            del d_all
            n_ties = int(len(partial_out[2])) if partial_out is not None else 0
        del sol_all
        out_bidx, out_bw = _pack_projected_rows_to_compact(W_proj, k_store)
        col_sums = W_proj.sum(axis=0) if return_col_sums else None
        del W_proj
        return out_bidx, out_bw, n_ties, col_sums

    # Large-mesh bounded-memory COLAMD forward path.
    if partial_out is not None and not return_col_sums:
        out_bidx, out_bw, tie_rows = partial_out
        n_ties = int(len(tie_rows))
        row_batch = max(1, budget_bytes // max(n_b * 16, 1))
        for s in range(0, n_ties, row_batch):
            sub_rows = tie_rows[s : s + row_batch]
            W_tie = np.empty((len(sub_rows), n_b), dtype=np.float64)
            for b0 in range(0, n_b, block_w):
                b1 = min(b0 + block_w, n_b)
                bw = b1 - b0
                has_nz = fill_rhs_fn(rhs_buf[:, :bw], b0, b1)
                if not has_nz:
                    W_tie[:, b0:b1] = 0.0
                else:
                    sol = lu_colamd.solve(rhs_buf[:, :bw])
                    if sol.ndim == 1:
                        sol = sol[:, None]
                    W_tie[:, b0:b1] = sol[sub_rows, :]
            d_tie = _compute_distance_rows(c_verts[sub_rows], b_heads, b_tails)
            W_proj = continuous_top_k_projection(W_tie, k=k_store, tie_break_dists=d_tie)
            tb, tw = _pack_projected_rows_to_compact(W_proj, k_store)
            out_bidx[sub_rows] = tb
            out_bw[sub_rows] = tw
        return out_bidx, out_bw, n_ties, None

    # Full component forward solve with COLAMD in bone blocks (e.g. giant symmetric dominant_bones fallback or Stage 2).
    if n_b <= k_store:
        W_small = np.empty((M, n_b), dtype=np.float64)
        for b0 in range(0, n_b, block_w):
            b1 = min(b0 + block_w, n_b)
            bw = b1 - b0
            has_nz = fill_rhs_fn(rhs_buf[:, :bw], b0, b1)
            if not has_nz:
                W_small[:, b0:b1] = 0.0
            else:
                sol = lu_colamd.solve(rhs_buf[:, :bw])
                if sol.ndim == 1:
                    sol = sol[:, None]
                W_small[:, b0:b1] = sol
        W_proj = continuous_top_k_projection(W_small, k=k_store)
        del W_small
        out_bidx, out_bw = _pack_projected_rows_to_compact(W_proj, k_store)
        col_sums = W_proj.sum(axis=0) if return_col_sums else None
        del W_proj
        return out_bidx, out_bw, 0, col_sums

    top_val.fill(-1.0)
    top_idx.fill(-1)
    cur_min_val.fill(-1.0)
    cur_min_slot.fill(0)
    for b0 in range(0, n_b, block_w):
        b1 = min(b0 + block_w, n_b)
        bw = b1 - b0
        has_nz = fill_rhs_fn(rhs_buf[:, :bw], b0, b1)
        if not has_nz:
            sol = rhs_buf[:, :bw]
        else:
            sol = lu_colamd.solve(rhs_buf[:, :bw])
            if sol.ndim == 1:
                sol = sol[:, None]
        _streaming_topk_update_block(top_val, top_idx, cur_min_val, cur_min_slot, sol, b0)

    order = np.lexsort((top_idx, -top_val))
    rows_ar = np.arange(M, dtype=np.intp)[:, None]
    sorted_val = top_val[rows_ar, order]
    sorted_idx = top_idx[rows_ar, order]

    rm = sorted_val[:, 0]
    tau = sorted_val[:, k_store]
    w_soft = np.maximum(sorted_val[:, :k_store] - tau[:, None], 0.0)
    s_soft = w_soft.sum(axis=1)
    out_bw = w_soft / np.maximum(s_soft[:, None], 1e-12)
    out_bidx = np.where(out_bw > 0.0, sorted_idx[:, :k_store], -1).astype(np.int32, copy=False)

    tie_rows = np.flatnonzero(((rm - tau) < 1e-5) | (s_soft < 1e-7))
    n_ties = int(len(tie_rows))
    if n_ties > 0:
        row_batch = max(1, budget_bytes // max(n_b * 16, 1))
        for s in range(0, n_ties, row_batch):
            sub_rows = tie_rows[s : s + row_batch]
            W_tie = np.empty((len(sub_rows), n_b), dtype=np.float64)
            for b0 in range(0, n_b, block_w):
                b1 = min(b0 + block_w, n_b)
                bw = b1 - b0
                has_nz = fill_rhs_fn(rhs_buf[:, :bw], b0, b1)
                if not has_nz:
                    W_tie[:, b0:b1] = 0.0
                else:
                    sol = lu_colamd.solve(rhs_buf[:, :bw])
                    if sol.ndim == 1:
                        sol = sol[:, None]
                    W_tie[:, b0:b1] = sol[sub_rows, :]
            d_tie = _compute_distance_rows(c_verts[sub_rows], b_heads, b_tails)
            W_proj = continuous_top_k_projection(W_tie, k=k_store, tie_break_dists=d_tie)
            tb, tw = _pack_projected_rows_to_compact(W_proj, k_store)
            out_bidx[sub_rows] = tb
            out_bw[sub_rows] = tw

    col_sums = None
    if return_col_sums:
        col_sums = np.zeros(n_b, dtype=np.float64)
        for b0 in range(0, n_b, block_w):
            b1 = min(b0 + block_w, n_b)
            bw = b1 - b0
            if _fill_compact_rhs_block(rhs_buf, b0, b1, out_bidx, out_bw):
                col_sums[b0:b1] = rhs_buf[:, :bw].sum(axis=0)
    return out_bidx, out_bw, n_ties, col_sums


def _streaming_topk_update_block(
    top_val: np.ndarray,
    top_idx: np.ndarray,
    cur_min_val: np.ndarray,
    cur_min_slot: np.ndarray,
    blk_vals: np.ndarray,
    b0: int,
) -> None:
    """In-place streaming update of per-vertex top-(k+1) entries across a bone block [b0 : b0 + bw].

    Bones must be streamed in strictly ascending order; on exact value ties, smaller bone indices are kept.
    """
    bw = blk_vals.shape[1]
    for j in range(bw):
        bi = b0 + j
        col = np.clip(blk_vals[:, j], 0.0, None)
        rows = np.flatnonzero(col > cur_min_val)
        if len(rows) == 0:
            continue
        slots = cur_min_slot[rows]
        top_val[rows, slots] = col[rows]
        top_idx[rows, slots] = bi
        sub_v = top_val[rows]
        sub_i = top_idx[rows]
        min_v = sub_v.min(axis=1)
        # Among slots tied at min_v, evict the one with the largest bone index next (unfilled slots have -1).
        cand_idx = np.where(sub_v == min_v[:, None], sub_i, -2)
        new_min_slot = np.argmax(cand_idx, axis=1).astype(np.int32, copy=False)
        cur_min_slot[rows] = new_min_slot
        cur_min_val[rows] = min_v


def _pack_projected_rows_to_compact(W_proj: np.ndarray, k_store: int) -> tuple[np.ndarray, np.ndarray]:
    """Pack dense projected rows (R, n_b) into compact (R, k_store) bone indices and weights."""
    R, n_b = W_proj.shape
    out_bidx = np.full((R, k_store), -1, dtype=np.int32)
    out_bw = np.zeros((R, k_store), dtype=np.float64)
    if R == 0 or n_b == 0 or k_store == 0:
        return out_bidx, out_bw
    for r in range(R):
        row = W_proj[r]
        nz = np.flatnonzero(row > 0.0)
        if len(nz) == 0:
            continue
        if len(nz) > 1:
            order = np.lexsort((nz, -row[nz]))
            nz = nz[order]
        m = min(len(nz), k_store)
        out_bidx[r, :m] = nz[:m].astype(np.int32)
        out_bw[r, :m] = row[nz[:m]]
    return out_bidx, out_bw


def _compute_distance_rows(
    pts: np.ndarray,
    b_heads: np.ndarray,
    b_tails: np.ndarray,
) -> np.ndarray:
    """Compute exact (R, n_b) point-to-bone distances for a small subset of rows."""
    R = len(pts)
    n_b = len(b_heads)
    d_rows = np.empty((R, n_b), dtype=np.float64)
    for bi in range(n_b):
        d_rows[:, bi] = _point_to_segment_dist(pts, b_heads[bi], b_tails[bi])
    return d_rows


def _fill_seed_rhs_block(
    out_buf: np.ndarray,
    b0: int,
    b1: int,
    c_verts: np.ndarray,
    b_heads: np.ndarray,
    b_tails: np.ndarray,
    bone_hop: np.ndarray,
    b_sides: np.ndarray,
    nearest_b: np.ndarray,
    min_d: np.ndarray,
    sigma: np.ndarray,
    exp_denom: np.ndarray,
    v_side: np.ndarray | None,
    isolate_lr_midline: bool,
) -> None:
    """Fill out_buf[:, :b1-b0] with exact W_seed columns for bones [b0 : b1]."""
    base_col = _EXP_NEG_50 / exp_denom
    for j, bi in enumerate(range(b0, b1)):
        valid_col = bone_hop[nearest_b, bi] <= 2
        if isolate_lr_midline and v_side is not None and b_sides[bi] != 0:
            valid_col &= (v_side == 0) | (v_side == b_sides[bi])
        valid_col |= nearest_b == bi
        col_out = out_buf[:, j]
        col_out[:] = base_col
        nz_rows = np.flatnonzero(valid_col)
        if len(nz_rows) > 0:
            d_v = _point_to_segment_dist(c_verts[nz_rows], b_heads[bi], b_tails[bi])
            logits_v = -(((d_v - min_d[nz_rows]) / sigma[nz_rows]) ** 2)
            col_out[nz_rows] = np.exp(np.clip(logits_v, -50.0, 0.0)) / exp_denom[nz_rows]


def _fill_compact_rhs_block(
    out_buf: np.ndarray,
    b0: int,
    b1: int,
    src_bidx: np.ndarray,
    src_bw: np.ndarray,
) -> bool:
    """Scatter compact (M, k) weights into out_buf[:, :b1-b0]; returns True if any entry is nonzero."""
    bw = b1 - b0
    sub = out_buf[:, :bw]
    sub.fill(0.0)
    mask = (src_bidx >= b0) & (src_bidx < b1) & (src_bw > 0.0)
    if not np.any(mask):
        return False
    rows, slots = np.nonzero(mask)
    cols = src_bidx[rows, slots] - b0
    sub[rows, cols] = src_bw[rows, slots]
    return True


def _solve_and_project_blocked_stage(
    M: int,
    n_b: int,
    k: int,
    lu: Any | None,
    rhs_buf: np.ndarray,
    top_val: np.ndarray,
    top_idx: np.ndarray,
    cur_min_val: np.ndarray,
    cur_min_slot: np.ndarray,
    c_verts: np.ndarray,
    b_heads: np.ndarray,
    b_tails: np.ndarray,
    fill_rhs_fn: Any,
    *,
    block_w: int,
    memory_budget_mb: float = 24.0,
    defer_tie_rows_out: list[np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Run one blocked solve + streaming top-(k+1) projection + exact full-column tie recomputation."""
    k_store = max(int(k), 1)
    if n_b <= k_store:
        W_small = np.empty((M, n_b), dtype=np.float64)
        for b0 in range(0, n_b, block_w):
            b1 = min(b0 + block_w, n_b)
            bw = b1 - b0
            has_nz = fill_rhs_fn(rhs_buf[:, :bw], b0, b1)
            if lu is None:
                W_small[:, b0:b1] = rhs_buf[:, :bw]
            elif not has_nz:
                W_small[:, b0:b1] = 0.0
            else:
                sol = lu.solve(rhs_buf[:, :bw])
                if sol.ndim == 1:
                    sol = sol[:, None]
                W_small[:, b0:b1] = sol
        W_proj = continuous_top_k_projection(W_small, k=k_store)
        out_bidx, out_bw = _pack_projected_rows_to_compact(W_proj, k_store)
        return out_bidx, out_bw, 0

    top_val.fill(-1.0)
    top_idx.fill(-1)
    cur_min_val.fill(-1.0)
    cur_min_slot.fill(0)

    for b0 in range(0, n_b, block_w):
        b1 = min(b0 + block_w, n_b)
        bw = b1 - b0
        has_nz = fill_rhs_fn(rhs_buf[:, :bw], b0, b1)
        if lu is None:
            sol = rhs_buf[:, :bw]
        elif not has_nz:
            sol = rhs_buf[:, :bw]  # already all zeros
        else:
            sol = lu.solve(rhs_buf[:, :bw])
            if sol.ndim == 1:
                sol = sol[:, None]
        _streaming_topk_update_block(top_val, top_idx, cur_min_val, cur_min_slot, sol, b0)

    # Sort each row's top-(k+1) descending by value, ascending by bone index.
    order = np.lexsort((top_idx, -top_val))
    rows_ar = np.arange(M, dtype=np.intp)[:, None]
    sorted_val = top_val[rows_ar, order]
    sorted_idx = top_idx[rows_ar, order]

    rm = sorted_val[:, 0]
    tau = sorted_val[:, k_store]
    w_soft = np.maximum(sorted_val[:, :k_store] - tau[:, None], 0.0)
    s_soft = w_soft.sum(axis=1)

    # Normal rows: strictly above flat_tie thresholds with safety margin.
    out_bw = w_soft / np.maximum(s_soft[:, None], 1e-12)
    out_bidx = np.where(out_bw > 0.0, sorted_idx[:, :k_store], -1).astype(np.int32, copy=False)

    # Exact / near-tie rows trigger full-column exact recomputation matching continuous_top_k_projection
    # (strict superset of flat_tie rm-tau<1e-6, s_soft<1e-8, and all rows where round(val, 5) executes).
    tie_rows = np.flatnonzero(((rm - tau) < 1e-5) | (s_soft < 1e-7))
    n_ties = int(len(tie_rows))
    if n_ties > 0 and defer_tie_rows_out is not None and lu is not None:
        defer_tie_rows_out.append(tie_rows)
        return out_bidx, out_bw, n_ties
    if n_ties > 0:
        budget_bytes = max(int(float(memory_budget_mb) * 1024.0 * 1024.0), 1024 * 1024)
        # Choose row batch size so W_tie + d_tie stay well within budget.
        row_batch = max(1, budget_bytes // max(n_b * 16, 1))
        adjoint_max_r = min(n_b // 2, 16, max(1, budget_bytes // max(M * 8, 1)))

        if lu is None:
            for s in range(0, n_ties, row_batch):
                sub_rows = tie_rows[s : s + row_batch]
                W_tie = np.empty((len(sub_rows), n_b), dtype=np.float64)
                for b0 in range(0, n_b, block_w):
                    b1 = min(b0 + block_w, n_b)
                    bw = b1 - b0
                    fill_rhs_fn(rhs_buf[:, :bw], b0, b1)
                    W_tie[:, b0:b1] = rhs_buf[sub_rows, :bw]
                d_tie = _compute_distance_rows(c_verts[sub_rows], b_heads, b_tails)
                W_proj = continuous_top_k_projection(W_tie, k=k_store, tie_break_dists=d_tie)
                tb, tw = _pack_projected_rows_to_compact(W_proj, k_store)
                out_bidx[sub_rows] = tb
                out_bw[sub_rows] = tw
        elif n_ties <= adjoint_max_r:
            # Fast adjoint solve: only n_ties back-substitutions instead of n_b, reusing the same LU factor.
            E_tie = np.zeros((M, n_ties), dtype=np.float64)
            E_tie[tie_rows, np.arange(n_ties)] = 1.0
            G = lu.solve(E_tie, trans="T")
            if G.ndim == 1:
                G = G[:, None]
            W_tie = np.empty((n_ties, n_b), dtype=np.float64)
            for b0 in range(0, n_b, block_w):
                b1 = min(b0 + block_w, n_b)
                bw = b1 - b0
                has_nz = fill_rhs_fn(rhs_buf[:, :bw], b0, b1)
                if not has_nz:
                    W_tie[:, b0:b1] = 0.0
                else:
                    W_tie[:, b0:b1] = G.T @ rhs_buf[:, :bw]
            del E_tie, G
            d_tie = _compute_distance_rows(c_verts[tie_rows], b_heads, b_tails)
            W_proj = continuous_top_k_projection(W_tie, k=k_store, tie_break_dists=d_tie)
            tb, tw = _pack_projected_rows_to_compact(W_proj, k_store)
            out_bidx[tie_rows] = tb
            out_bw[tie_rows] = tw
        else:
            # Row-batched forward recomputation reusing the same LU factor.
            for s in range(0, n_ties, row_batch):
                sub_rows = tie_rows[s : s + row_batch]
                W_tie = np.empty((len(sub_rows), n_b), dtype=np.float64)
                for b0 in range(0, n_b, block_w):
                    b1 = min(b0 + block_w, n_b)
                    bw = b1 - b0
                    has_nz = fill_rhs_fn(rhs_buf[:, :bw], b0, b1)
                    if not has_nz:
                        W_tie[:, b0:b1] = 0.0
                    else:
                        sol = lu.solve(rhs_buf[:, :bw])
                        if sol.ndim == 1:
                            sol = sol[:, None]
                        W_tie[:, b0:b1] = sol[sub_rows, :]
                d_tie = _compute_distance_rows(c_verts[sub_rows], b_heads, b_tails)
                W_proj = continuous_top_k_projection(W_tie, k=k_store, tie_break_dists=d_tie)
                tb, tw = _pack_projected_rows_to_compact(W_proj, k_store)
                out_bidx[sub_rows] = tb
                out_bw[sub_rows] = tw

    return out_bidx, out_bw, n_ties


def expand_compact_weights_dense(
    u_bidx: np.ndarray,
    u_bw: np.ndarray,
    inv: np.ndarray,
    n_bones: int,
    *,
    vertex_chunk: int = 65536,
) -> np.ndarray:
    """Expand compact per-unique-vertex (u_bidx, u_bw, inv) directly into dense (n_v, n_bones) float64."""
    n_v = int(len(inv))
    W_full = np.zeros((n_v, int(n_bones)), dtype=np.float64)
    if n_v == 0 or n_bones <= 0 or u_bidx.size == 0:
        return W_full
    step = max(int(vertex_chunk), 1)
    for s in range(0, n_v, step):
        e = min(s + step, n_v)
        u_sl = inv[s:e]
        b_sl = u_bidx[u_sl]
        w_sl = u_bw[u_sl]
        valid = (b_sl >= 0) & (w_sl > 0.0)
        if np.any(valid):
            r_loc, slot_loc = np.nonzero(valid)
            W_full[s + r_loc, b_sl[r_loc, slot_loc]] = w_sl[r_loc, slot_loc]
    return W_full


def solve_intrinsic_geodesic_weights_compact(
    verts_w: np.ndarray,
    tris: np.ndarray,
    bone_names: list[str],
    bone_parents: list[int],
    bone_heads: np.ndarray,
    bone_tails: np.ndarray,
    *,
    alpha: float = 14.0,
    polish_alpha: float = 4.0,
    max_influences: int = 4,
    rigid_vert_ratio: float = 0.015,
    rigid_diag_ratio: float = 0.22,
    isolate_lr_midline: bool = True,
    bone_block_size: int | None = None,
    memory_budget_mb: float = 24.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Memory-efficient Intrinsic Geodesic Component-Anchor Skinning returning compact (u_bidx, u_bw, inv, report)."""
    t0 = time.perf_counter()
    verts = np.asarray(verts_w, dtype=np.float64)
    tris = np.asarray(tris, dtype=np.int64)
    b_heads = np.asarray(bone_heads, dtype=np.float64)
    b_tails = np.asarray(bone_tails, dtype=np.float64)
    b_mids = 0.5 * (b_heads + b_tails)
    n_v = len(verts)
    n_b = len(bone_names)
    k_store = max(int(max_influences), 1)

    if n_v == 0 or n_b == 0:
        return (
            np.full((0, k_store), -1, dtype=np.int32),
            np.zeros((0, k_store), dtype=np.float64),
            np.zeros((n_v,), dtype=np.int32),
            {
                "method": "geodesic_vnext",
                "elapsed_sec": 0.0,
                "n_verts": n_v,
                "n_unique_verts": 0,
                "n_components": 0,
                "n_deform_bones": n_b,
                "components": [],
            },
        )

    bbox_min = verts.min(axis=0)
    bbox_max = verts.max(axis=0)
    H = max(float(bbox_max[2] - bbox_min[2]), float(np.linalg.norm(bbox_max - bbox_min)) * 0.25, 1e-4)

    weld_eps = max(H * 1e-4, 1e-5)
    q = np.round((verts - bbox_min) / weld_eps).astype(np.int64)
    _, first_idx, inv_raw = np.unique(q, axis=0, return_index=True, return_inverse=True)
    del q
    n_u = len(first_idx)
    del first_idx
    inv = inv_raw.astype(np.int32, copy=False) if n_u < (1 << 31) else inv_raw
    del inv_raw

    u_verts = np.zeros((n_u, 3), dtype=np.float64)
    u_counts = np.bincount(inv, minlength=n_u).astype(np.float64)
    for d in range(3):
        u_verts[:, d] = np.bincount(inv, weights=verts[:, d], minlength=n_u) / u_counts
    del u_counts

    if len(tris) > 0:
        e0 = np.concatenate([inv[tris[:, 0]], inv[tris[:, 1]], inv[tris[:, 2]]])
        e1 = np.concatenate([inv[tris[:, 1]], inv[tris[:, 2]], inv[tris[:, 0]]])
        keep = e0 != e1
        e0, e1 = e0[keep], e1[keep]
        del keep
    else:
        e0 = np.zeros(0, dtype=np.int64)
        e1 = np.zeros(0, dtype=np.int64)

    if len(e0) > 0:
        _require_scipy("mesh connected components and geodesic Laplacian solve")
        lo = np.minimum(e0, e1).astype(np.int64, copy=False)
        hi = np.maximum(e0, e1).astype(np.int64, copy=False)
        del e0, e1
        if n_u < 3_000_000_000:
            ukeys = np.unique(lo * np.int64(n_u) + hi)
            del lo, hi
            ea = (ukeys // np.int64(n_u)).astype(np.int32, copy=False)
            eb = (ukeys % np.int64(n_u)).astype(np.int32, copy=False)
            del ukeys
        else:
            edge_pairs = np.unique(np.stack([lo, hi], axis=1), axis=0)
            del lo, hi
            ea, eb = edge_pairs[:, 0], edge_pairs[:, 1]
            del edge_pairs
        elen = np.linalg.norm(u_verts[ea] - u_verts[eb], axis=1)
        adj_unw = csr_matrix(
            (np.ones(len(ea) * 2, dtype=np.int8), (np.concatenate([ea, eb]), np.concatenate([eb, ea]))),
            shape=(n_u, n_u),
        )
        n_comp, comp_u = connected_components(adj_unw, directed=False)
        del adj_unw
        med_elen = float(np.median(elen[elen > 1e-6])) if np.any(elen > 1e-6) else 0.01 * H
        edge_cond = np.clip(med_elen / np.maximum(elen, 1e-5), 0.1, 500.0) ** 1.25
        del elen
    else:
        del e0, e1
        ea = eb = np.zeros(0, dtype=np.int32)
        edge_cond = np.zeros(0, dtype=np.float64)
        n_comp = 1
        comp_u = np.zeros(n_u, dtype=np.int32)

    # Pre-group vertices by component in a single stable pass (preserves ascending u_ids per component).
    if n_comp == 1:
        v_order = np.arange(n_u, dtype=np.int32)
        comp_offsets = np.array([0, n_u], dtype=np.int64)
    else:
        v_order = np.argsort(comp_u, kind="stable").astype(np.int32, copy=False)
        comp_counts = np.bincount(comp_u, minlength=n_comp)
        comp_offsets = np.zeros(n_comp + 1, dtype=np.int64)
        np.cumsum(comp_counts, out=comp_offsets[1:])
        del comp_counts

    u_bidx = np.full((n_u, k_store), -1, dtype=np.int32)
    u_bw = np.zeros((n_u, k_store), dtype=np.float64)
    comp_report: list[dict[str, Any] | None] = [None] * n_comp

    # Phase 1: Identify and directly assign rigid components BEFORE any distance matrix or Laplacian work.
    geodesic_cids: list[tuple[int, float]] = []
    is_geodesic_comp = np.zeros(n_comp, dtype=np.bool_)
    rigid_skipped_components = 0
    rigid_skipped_verts = 0

    for cid in range(n_comp):
        u_ids = v_order[comp_offsets[cid] : comp_offsets[cid + 1]]
        M = len(u_ids)
        c_verts = u_verts[u_ids]
        c_diag = float(np.linalg.norm(c_verts.max(axis=0) - c_verts.min(axis=0)))
        c_ratio = float(M) / max(n_u, 1)

        if n_comp > 1 and c_ratio < rigid_vert_ratio and c_diag < rigid_diag_ratio * H:
            centroid = c_verts.mean(axis=0)
            cd = np.array(
                [point_to_segment_dist_and_t(centroid[None, :], b_heads[bi], b_tails[bi])[0][0] for bi in range(n_b)]
            )
            best_b = int(np.argmin(cd))
            u_bidx[u_ids, 0] = best_b
            u_bw[u_ids, 0] = 1.0
            rigid_skipped_components += 1
            rigid_skipped_verts += int(M)
            comp_report[cid] = {
                "cid": int(cid),
                "u_verts": int(M),
                "mode": "rigid_lock",
                "bone": bone_names[best_b],
                "diag_over_H": round(c_diag / H, 4),
            }
        else:
            is_geodesic_comp[cid] = True
            geodesic_cids.append((cid, c_diag))

    factorizations_total = 0
    factorizations_reused = 0
    near_tie_recomputed_rows = 0
    colamd_fallback_stages = 0
    block_widths_used: list[int] = []

    if geodesic_cids:
        bone_hop = np.full((n_b, n_b), 99, dtype=np.int32)
        for i in range(n_b):
            bone_hop[i, i] = 0
        for i, p in enumerate(bone_parents):
            if 0 <= p < n_b:
                bone_hop[i, p] = bone_hop[p, i] = 1
        for k_hop in range(n_b):
            bone_hop = np.minimum(bone_hop, bone_hop[:, k_hop : k_hop + 1] + bone_hop[k_hop : k_hop + 1, :])

        b_sides = np.array(
            [1 if bn.endswith(".L") else (-1 if bn.endswith(".R") else 0) for bn in bone_names],
            dtype=np.int32,
        )
        l_xs = [float(b_mids[i, 0]) for i in range(n_b) if b_sides[i] == 1]
        l_sign = 1.0 if (not l_xs or float(np.median(l_xs)) >= 0.0) else -1.0

        # Pre-group edges for geodesic components ONCE (avoid per-component full-mesh scans).
        la_all = lb_all = np.zeros(0, dtype=np.int32)
        lc_all = np.zeros(0, dtype=np.float64)
        edge_offsets = np.zeros(n_comp + 1, dtype=np.int64)
        if len(ea) > 0:
            if n_comp == 1:
                la_all, lb_all, lc_all = ea, eb, edge_cond
                edge_offsets[1] = len(ea)
            else:
                local_idx = np.empty(n_u, dtype=np.int32)
                for cid, _ in geodesic_cids:
                    u_ids = v_order[comp_offsets[cid] : comp_offsets[cid + 1]]
                    local_idx[u_ids] = np.arange(len(u_ids), dtype=np.int32)
                edge_cids = comp_u[ea]
                gmask = is_geodesic_comp[edge_cids]
                g_ea = ea[gmask]
                g_eb = eb[gmask]
                g_ec = edge_cond[gmask]
                g_cids = edge_cids[gmask]
                del edge_cids, gmask
                e_order = np.argsort(g_cids, kind="stable")
                la_all = local_idx[g_ea[e_order]]
                lb_all = local_idx[g_eb[e_order]]
                lc_all = g_ec[e_order]
                del local_idx, g_ea, g_eb, g_ec, e_order
                e_counts = np.bincount(g_cids, minlength=n_comp)
                del g_cids
                np.cumsum(e_counts, out=edge_offsets[1:])
                del e_counts
        del ea, eb, edge_cond, comp_u

        # Reusable scratch buffers across geodesic components (sized lazily to largest needed).
        rhs_buf_pool: np.ndarray | None = None
        top_val_pool: np.ndarray | None = None
        top_idx_pool: np.ndarray | None = None
        min_val_pool: np.ndarray | None = None
        min_slot_pool: np.ndarray | None = None

        for cid, c_diag in geodesic_cids:
            u_ids = v_order[comp_offsets[cid] : comp_offsets[cid + 1]]
            M = len(u_ids)
            c_verts = u_verts[u_ids]

            # Pass 1 & 2 (vertex-chunked <= 4 MiB): nearest bone, min_d, sigma, and baseline-order exp_denom.
            min_d, nearest_b, sigma, exp_denom, v_side = _compute_component_seed_meta(
                c_verts, b_heads, b_tails, bone_hop, b_sides, l_sign, H, isolate_lr_midline
            )

            block_w = _choose_bone_block_width(
                M, n_b, bone_block_size=bone_block_size, memory_budget_mb=memory_budget_mb
            )
            block_widths_used.append(int(block_w))

            if rhs_buf_pool is None or rhs_buf_pool.shape[0] < M or rhs_buf_pool.shape[1] < block_w:
                rhs_buf_pool = None
                rhs_buf_pool = np.empty((M, block_w), dtype=np.float64)
            rhs_buf = rhs_buf_pool[:M, :block_w]

            k_p1 = k_store + 1
            if n_b > k_store:
                if top_val_pool is None or top_val_pool.shape[0] < M:
                    top_val_pool = top_idx_pool = min_val_pool = min_slot_pool = None
                    top_val_pool = np.empty((M, k_p1), dtype=np.float64)
                    top_idx_pool = np.empty((M, k_p1), dtype=np.int32)
                    min_val_pool = np.empty(M, dtype=np.float64)
                    min_slot_pool = np.empty(M, dtype=np.int32)
                top_val = top_val_pool[:M]
                top_idx = top_idx_pool[:M]
                cur_min_val = min_val_pool[:M]
                cur_min_slot = min_slot_pool[:M]
            else:
                top_val = np.empty((0, k_p1), dtype=np.float64)
                top_idx = np.empty((0, k_p1), dtype=np.int32)
                cur_min_val = np.empty(0, dtype=np.float64)
                cur_min_slot = np.empty(0, dtype=np.int32)

            es = int(edge_offsets[cid])
            ee = int(edge_offsets[cid + 1])
            has_edges = ee > es

            def _fill_stage1_rhs(buf: np.ndarray, b0: int, b1: int) -> bool:
                _fill_seed_rhs_block(
                    buf,
                    b0,
                    b1,
                    c_verts,
                    b_heads,
                    b_tails,
                    bone_hop,
                    b_sides,
                    nearest_b,
                    min_d,
                    sigma,
                    exp_denom,
                    v_side,
                    isolate_lr_midline,
                )
                return True

            col_sums_exact: np.ndarray | None = None
            used_colamd_final = False

            if has_edges:
                la = la_all[es:ee]
                lb = lb_all[es:ee]
                lc = lc_all[es:ee]
                A_loc = csr_matrix(
                    (np.concatenate([lc, lc]), (np.concatenate([la, lb]), np.concatenate([lb, la]))),
                    shape=(M, M),
                )
                deg = np.asarray(A_loc.sum(axis=1)).ravel()
                L_loc = (diags(deg) - A_loc).tocsc()
                del A_loc, deg

                lu_stage1 = _factorize_geodesic_system(M, L_loc, float(alpha)) if float(alpha) != 0.0 else None
                used_colamd_stage1 = False
                if lu_stage1 is not None:
                    factorizations_total += 1
                    n_blocks = (n_b + block_w - 1) // block_w
                    if n_blocks > 1:
                        factorizations_reused += n_blocks - 1

                deferred_ties1: list[np.ndarray] = []
                c_bidx, c_bw, ties1 = _solve_and_project_blocked_stage(
                    M,
                    n_b,
                    k_store,
                    lu_stage1,
                    rhs_buf,
                    top_val,
                    top_idx,
                    cur_min_val,
                    cur_min_slot,
                    c_verts,
                    b_heads,
                    b_tails,
                    _fill_stage1_rhs,
                    block_w=block_w,
                    memory_budget_mb=memory_budget_mb,
                    defer_tie_rows_out=deferred_ties1 if lu_stage1 is not None else None,
                )
                if deferred_ties1 and lu_stage1 is not None:
                    # Release MMD factor BEFORE creating baseline COLAMD factor (never hold two LUs).
                    del lu_stage1
                    lu_stage1 = _factorize_geodesic_system_colamd(M, L_loc, float(alpha))
                    used_colamd_stage1 = True
                    factorizations_total += 1
                    colamd_fallback_stages += 1
                    c_bidx, c_bw, ties1, col_sums_exact = _solve_stage_baseline_colamd_forward(
                        M,
                        n_b,
                        k_store,
                        lu_stage1,
                        rhs_buf,
                        top_val,
                        top_idx,
                        cur_min_val,
                        cur_min_slot,
                        c_verts,
                        b_heads,
                        b_tails,
                        _fill_stage1_rhs,
                        block_w=block_w,
                        memory_budget_mb=memory_budget_mb,
                        partial_out=(c_bidx, c_bw, deferred_ties1[0]),
                        return_col_sums=(polish_alpha <= 0.0),
                    )
                near_tie_recomputed_rows += ties1
                used_colamd_final = used_colamd_stage1

                # Free stage-1 seed metadata before polish stage.
                del min_d, nearest_b, sigma, exp_denom, v_side

                if polish_alpha > 0.0:
                    col_sums_exact = None
                    # Strict float equality only: never reuse an LU factor across distinct alpha values.
                    same_alpha = lu_stage1 is not None and float(polish_alpha) == float(alpha)
                    if same_alpha:
                        lu_stage2 = lu_stage1
                        lu_stage1 = None
                        used_colamd_stage2 = used_colamd_stage1
                        factorizations_reused += (n_b + block_w - 1) // block_w
                    else:
                        del lu_stage1
                        lu_stage1 = None
                        if used_colamd_stage1:
                            lu_stage2 = _factorize_geodesic_system_colamd(M, L_loc, float(polish_alpha))
                            used_colamd_stage2 = True
                            colamd_fallback_stages += 1
                        else:
                            lu_stage2 = _factorize_geodesic_system(M, L_loc, float(polish_alpha))
                            used_colamd_stage2 = False
                        factorizations_total += 1
                        n_blocks = (n_b + block_w - 1) // block_w
                        if n_blocks > 1:
                            factorizations_reused += n_blocks - 1

                    src_bidx, src_bw = c_bidx, c_bw

                    def _fill_stage2_rhs(buf: np.ndarray, b0: int, b1: int) -> bool:
                        return _fill_compact_rhs_block(buf, b0, b1, src_bidx, src_bw)

                    if used_colamd_stage2:
                        c_bidx, c_bw, ties2, col_sums_exact = _solve_stage_baseline_colamd_forward(
                            M,
                            n_b,
                            k_store,
                            lu_stage2,
                            rhs_buf,
                            top_val,
                            top_idx,
                            cur_min_val,
                            cur_min_slot,
                            c_verts,
                            b_heads,
                            b_tails,
                            _fill_stage2_rhs,
                            block_w=block_w,
                            memory_budget_mb=memory_budget_mb,
                            return_col_sums=True,
                        )
                    else:
                        deferred_ties2: list[np.ndarray] = []
                        c_bidx, c_bw, ties2 = _solve_and_project_blocked_stage(
                            M,
                            n_b,
                            k_store,
                            lu_stage2,
                            rhs_buf,
                            top_val,
                            top_idx,
                            cur_min_val,
                            cur_min_slot,
                            c_verts,
                            b_heads,
                            b_tails,
                            _fill_stage2_rhs,
                            block_w=block_w,
                            memory_budget_mb=memory_budget_mb,
                            defer_tie_rows_out=deferred_ties2,
                        )
                        if deferred_ties2:
                            del lu_stage2
                            lu_stage2 = _factorize_geodesic_system_colamd(M, L_loc, float(polish_alpha))
                            used_colamd_stage2 = True
                            factorizations_total += 1
                            colamd_fallback_stages += 1
                            c_bidx, c_bw, ties2, col_sums_exact = _solve_stage_baseline_colamd_forward(
                                M,
                                n_b,
                                k_store,
                                lu_stage2,
                                rhs_buf,
                                top_val,
                                top_idx,
                                cur_min_val,
                                cur_min_slot,
                                c_verts,
                                b_heads,
                                b_tails,
                                _fill_stage2_rhs,
                                block_w=block_w,
                                memory_budget_mb=memory_budget_mb,
                                partial_out=(c_bidx, c_bw, deferred_ties2[0]),
                                return_col_sums=True,
                            )
                    near_tie_recomputed_rows += ties2
                    used_colamd_final = used_colamd_stage2
                    del src_bidx, src_bw, lu_stage2
                if lu_stage1 is not None:
                    del lu_stage1

                # Compute dominant_bones column sums; if symmetric/near-tied at top-4 boundary and solved via MMD,
                # verify using baseline COLAMD forward path (after releasing MMD LU above) so report matches baseline.
                if col_sums_exact is not None:
                    col_sums = col_sums_exact
                else:
                    valid_c = (c_bidx >= 0) & (c_bw > 0.0)
                    col_sums = (
                        np.bincount(c_bidx[valid_c], weights=c_bw[valid_c], minlength=n_b)
                        if np.any(valid_c)
                        else np.zeros(n_b, dtype=np.float64)
                    )
                    if (
                        not used_colamd_final
                        and (float(alpha) != 0.0 or polish_alpha > 0.0)
                        and _has_dominant_bones_near_tie(col_sums, M)
                    ):
                        min_d_r, nearest_b_r, sigma_r, exp_denom_r, v_side_r = _compute_component_seed_meta(
                            c_verts, b_heads, b_tails, bone_hop, b_sides, l_sign, H, isolate_lr_midline
                        )

                        def _fill_stage1_retry(buf: np.ndarray, b0: int, b1: int) -> bool:
                            _fill_seed_rhs_block(
                                buf,
                                b0,
                                b1,
                                c_verts,
                                b_heads,
                                b_tails,
                                bone_hop,
                                b_sides,
                                nearest_b_r,
                                min_d_r,
                                sigma_r,
                                exp_denom_r,
                                v_side_r,
                                isolate_lr_midline,
                            )
                            return True

                        lu_c1 = (
                            _factorize_geodesic_system_colamd(M, L_loc, float(alpha)) if float(alpha) != 0.0 else None
                        )
                        if lu_c1 is not None:
                            factorizations_total += 1
                            colamd_fallback_stages += 1
                            c_bidx, c_bw, _, col_sums_c = _solve_stage_baseline_colamd_forward(
                                M,
                                n_b,
                                k_store,
                                lu_c1,
                                rhs_buf,
                                top_val,
                                top_idx,
                                cur_min_val,
                                cur_min_slot,
                                c_verts,
                                b_heads,
                                b_tails,
                                _fill_stage1_retry,
                                block_w=block_w,
                                memory_budget_mb=memory_budget_mb,
                                return_col_sums=(polish_alpha <= 0.0),
                            )
                        else:
                            # Restore un-smoothed Stage 1 seed projection when alpha == 0 so polish runs only once.
                            c_bidx, c_bw, _ = _solve_and_project_blocked_stage(
                                M,
                                n_b,
                                k_store,
                                None,
                                rhs_buf,
                                top_val,
                                top_idx,
                                cur_min_val,
                                cur_min_slot,
                                c_verts,
                                b_heads,
                                b_tails,
                                _fill_stage1_retry,
                                block_w=block_w,
                                memory_budget_mb=memory_budget_mb,
                            )
                            col_sums_c = None
                        del min_d_r, nearest_b_r, sigma_r, exp_denom_r, v_side_r

                        if polish_alpha > 0.0:
                            if lu_c1 is not None and float(polish_alpha) == float(alpha):
                                lu_c2 = lu_c1
                                lu_c1 = None
                            else:
                                del lu_c1
                                lu_c1 = None
                                lu_c2 = _factorize_geodesic_system_colamd(M, L_loc, float(polish_alpha))
                                factorizations_total += 1
                                colamd_fallback_stages += 1
                            src_bidx_r, src_bw_r = c_bidx, c_bw

                            def _fill_stage2_retry(buf: np.ndarray, b0: int, b1: int) -> bool:
                                return _fill_compact_rhs_block(buf, b0, b1, src_bidx_r, src_bw_r)

                            c_bidx, c_bw, _, col_sums_c = _solve_stage_baseline_colamd_forward(
                                M,
                                n_b,
                                k_store,
                                lu_c2,
                                rhs_buf,
                                top_val,
                                top_idx,
                                cur_min_val,
                                cur_min_slot,
                                c_verts,
                                b_heads,
                                b_tails,
                                _fill_stage2_retry,
                                block_w=block_w,
                                memory_budget_mb=memory_budget_mb,
                                return_col_sums=True,
                            )
                            del src_bidx_r, src_bw_r, lu_c2
                        if lu_c1 is not None:
                            del lu_c1
                        if col_sums_c is not None:
                            col_sums = col_sums_c
                del L_loc
            else:
                c_bidx, c_bw, ties1 = _solve_and_project_blocked_stage(
                    M,
                    n_b,
                    k_store,
                    None,
                    rhs_buf,
                    top_val,
                    top_idx,
                    cur_min_val,
                    cur_min_slot,
                    c_verts,
                    b_heads,
                    b_tails,
                    _fill_stage1_rhs,
                    block_w=block_w,
                    memory_budget_mb=memory_budget_mb,
                )
                near_tie_recomputed_rows += ties1
                del min_d, nearest_b, sigma, exp_denom, v_side
                valid_c = (c_bidx >= 0) & (c_bw > 0.0)
                col_sums = (
                    np.bincount(c_bidx[valid_c], weights=c_bw[valid_c], minlength=n_b)
                    if np.any(valid_c)
                    else np.zeros(n_b, dtype=np.float64)
                )

            u_bidx[u_ids] = c_bidx
            u_bw[u_ids] = c_bw

            dom_bones = [bone_names[i] for i in np.argsort(-col_sums)[:4]]
            comp_report[cid] = {
                "cid": int(cid),
                "u_verts": int(M),
                "mode": "intrinsic_geodesic_laplacian",
                "diag_over_H": round(c_diag / H, 4),
                "dominant_bones": dom_bones,
            }
            del c_bidx, c_bw, c_verts

        del rhs_buf_pool, top_val_pool, top_idx_pool, min_val_pool, min_slot_pool
        del la_all, lb_all, lc_all
    else:
        del ea, eb, edge_cond, comp_u

    del u_verts, v_order, comp_offsets
    elapsed = time.perf_counter() - t0
    report = {
        "method": "geodesic_vnext",
        "skinning_mode": "geodesic_vnext",
        "elapsed_sec": round(elapsed, 4),
        "n_verts": int(n_v),
        "n_unique_verts": int(n_u),
        "n_components": int(n_comp),
        "n_deform_bones": int(n_b),
        "weighted_fraction": 1.0,
        "direct_coverage": 1.0,
        "total_vertices": int(n_v),
        "seam_mismatches": 0,
        "max_influences": int(max_influences),
        "components": [c for c in comp_report if c is not None],
        "solver_stats": {
            "compact_storage": True,
            "rigid_skipped_components": int(rigid_skipped_components),
            "rigid_skipped_verts": int(rigid_skipped_verts),
            "geodesic_components": int(len(geodesic_cids)),
            "factorizations_total": int(factorizations_total),
            "factorizations_reused_solves": int(factorizations_reused),
            "near_tie_recomputed_rows": int(near_tie_recomputed_rows),
            "colamd_fallback_stages": int(colamd_fallback_stages),
            "block_widths_used": block_widths_used,
        },
    }
    return u_bidx, u_bw, inv, report


def solve_intrinsic_geodesic_weights_arrays(
    verts_w: np.ndarray,
    tris: np.ndarray,
    bone_names: list[str],
    bone_parents: list[int],
    bone_heads: np.ndarray,
    bone_tails: np.ndarray,
    *,
    alpha: float = 14.0,
    polish_alpha: float = 4.0,
    max_influences: int = 4,
    rigid_vert_ratio: float = 0.015,
    rigid_diag_ratio: float = 0.22,
    isolate_lr_midline: bool = True,
    bone_block_size: int | None = None,
    memory_budget_mb: float = 24.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Pure NumPy/SciPy Intrinsic Geodesic Component-Anchor Skinning solver."""
    t0 = time.perf_counter()
    u_bidx, u_bw, inv, report = solve_intrinsic_geodesic_weights_compact(
        verts_w,
        tris,
        bone_names,
        bone_parents,
        bone_heads,
        bone_tails,
        alpha=alpha,
        polish_alpha=polish_alpha,
        max_influences=max_influences,
        rigid_vert_ratio=rigid_vert_ratio,
        rigid_diag_ratio=rigid_diag_ratio,
        isolate_lr_midline=isolate_lr_midline,
        bone_block_size=bone_block_size,
        memory_budget_mb=memory_budget_mb,
    )
    W_full = expand_compact_weights_dense(u_bidx, u_bw, inv, len(bone_names))
    report["elapsed_sec"] = round(time.perf_counter() - t0, 4)
    return W_full, report


def build_rig_semantics(
    arm_obj: Any,
    archetype: str = "quadruped",
    *,
    body_z_floor: float = 0.0,
    body_height: float = 1.0,
    body_y_mid: float = 0.0,
) -> dict[str, Any]:
    """Emit explicit `monster-rig-semantics-vnext-2` metadata with spatial quadrant & prop markers."""
    semantics: dict[str, Any] = {
        "schema": RIG_SEMANTICS_SCHEMA,
        "archetype": archetype,
        "bones": {},
    }
    mw = arm_obj.matrix_world

    for b in arm_obj.data.bones:
        name = b.name
        side = "L" if name.endswith(".L") else ("R" if name.endswith(".R") else "C")
        prop = is_prop_bone_name(name)
        if prop:
            role = "prop"
        elif name == "Root":
            role = "root"
        elif name in ("Hips", "Pelvis"):
            role = "pelvis"
        elif name.startswith(("Spine", "Chest")):
            role = "spine"
        elif name.startswith("Neck"):
            role = "neck"
        elif name.startswith("Head"):
            role = "head"
        elif name.startswith("Jaw"):
            role = "jaw"
        elif name.startswith("Tail"):
            role = "tail"
        elif name.startswith("Wing"):
            role = "wing"
        elif name.startswith(("Shoulder", "Scapula", "Arm", "UpperArm", "LowerArm", "Forearm", "Hand", "Front")):
            role = "front_limb"
        elif name.startswith(
            (
                "UpperLeg",
                "Thigh",
                "LowerLeg",
                "Shin",
                "Foot",
                "HindPaw",
                "Toe",
                "Hind",
                "Coxa",
                "Femur",
                "Tibia",
                "Tarsus",
            )
        ):
            role = "hind_limb"
        elif name.startswith("Ear"):
            role = "ear"
        elif name.startswith("Finger"):
            role = "digit"
        else:
            role = "other"

        h_world = mw @ b.head_local
        t_world = mw @ b.tail_local
        is_name_contact = bool(_CONTACT_EE_RE.match(name))
        is_near_ground = float(min(h_world.z, t_world.z) - body_z_floor) <= 0.12 * max(body_height, 0.1)
        if prop:
            is_contact_ee = False
            quadrant = None
        elif archetype in ("quadruped", "manylegs"):
            is_contact_ee = is_name_contact and is_near_ground
            if side in ("L", "R"):
                quadrant = ("F" if float(t_world.y) >= body_y_mid else "H") + side
            else:
                quadrant = None
        else:
            is_contact_ee = bool(re.match(r"^(Foot|HindPaw|Toes?)(\.|$|_)", name, re.IGNORECASE)) and is_near_ground
            quadrant = side if side in ("L", "R") else None

        is_hinge = name.startswith(("LowerArm.", "Forearm.", "LowerLeg.", "Shin.", "Tibia."))
        semantics["bones"][name] = {
            "parent": b.parent.name if b.parent else None,
            "role": role,
            "side": side,
            "is_prop": bool(prop),
            "is_contact_ee": bool(is_contact_ee),
            "is_hinge": bool(is_hinge),
            "is_spring": role in ("tail", "ear"),
            "quadrant": quadrant,
            "head_world": [round(float(x), 5) for x in h_world],
            "tail_world": [round(float(x), 5) for x in t_world],
            "length": round(float((t_world - h_world).length), 5),
        }
    return semantics


def _reconstruct_quadruped_front_limbs_if_needed(
    ebones: Any,
    amw: Any,
    amw_inv: Any,
    verts: np.ndarray,
    z_floor: float,
    H: float,
    l_sign: float,
    *,
    forward_y_sign: float = 1.0,
    body_y_mid: float | None = None,
) -> tuple[list[str], list[str]]:
    """Per-side quadruped front limb validation and surgical reconstruction.

    - NEVER touches a healthy front limb side!
    - Respects `forward_y_sign` (`+Y` or `-Y`).
    - Requires real traced mesh support slices (wrist/elbow/shoulder); refuses to fabricate limbs on
      incomplete two-hind-feet-only meshes.
    """
    from mathutils import Vector

    y_mid = 0.5 * (float(verts[:, 1].min()) + float(verts[:, 1].max())) if body_y_mid is None else float(body_y_mid)
    clusters = detect_ground_clusters_by_quadrant(
        verts,
        archetype="quadruped",
        l_sign=l_sign,
        max_z_ratio=0.05,
        z_floor=z_floor,
        body_y_mid=y_mid,
        forward_y_sign=forward_y_sign,
    )

    reconstructed: list[str] = []
    errors: list[str] = []
    sides_to_fix: list[tuple[str, float, str]] = []

    for side, sgn, qk in [("L", l_sign, "FL"), ("R", -l_sign, "FR")]:
        eb = ebones.get(f"Hand.{side}") or ebones.get(f"FrontPaw.{side}")
        healthy = False
        if eb is not None:
            tw = amw @ eb.tail
            is_near = (tw.z - z_floor) <= 0.10 * H
            is_front = (tw.y * forward_y_sign) >= (y_mid * forward_y_sign)
            healthy = is_near and is_front
        if healthy:
            continue
        if qk not in clusters:
            errors.append(f"missing_front_ground_cluster:{qk}")
            continue
        sides_to_fix.append((side, sgn, qk))

    if not sides_to_fix:
        return reconstructed, errors

    spine_cands = [eb for eb in ebones if eb.name.startswith(("Spine", "Chest")) and not is_prop_bone_name(eb.name)]
    split_fwd = y_mid * forward_y_sign

    for side, sgn, qk in sides_to_fix:
        tip_cluster = verts[clusters[qk]["vert_indices"]]
        paw_pt = np.array(
            [
                float(tip_cluster[:, 0].mean()),
                float(tip_cluster[:, 1].mean()),
                float(tip_cluster[:, 2].min()) + 0.015 * H,
            ]
        )
        x_min_abs = max(0.28 * abs(paw_pt[0]), 0.12)
        side_mask = (
            (verts[:, 0] * sgn > x_min_abs)
            & (verts[:, 1] * forward_y_sign > split_fwd - 0.10 * H)
            & (verts[:, 1] * forward_y_sign < paw_pt[1] * forward_y_sign + 0.15 * H)
        )
        limb_pts = verts[side_mask]

        def _slice_mean(z0_r: float, z1_r: float) -> np.ndarray | None:
            sl = limb_pts[(limb_pts[:, 2] >= z_floor + z0_r * H) & (limb_pts[:, 2] < z_floor + z1_r * H)]
            return sl.mean(axis=0) if len(sl) >= 12 else None

        wrist_pt = _slice_mean(0.10, 0.24)
        elbow_pt = _slice_mean(0.24, 0.39)
        shldr_pt = _slice_mean(0.42, 0.56)
        if wrist_pt is None or elbow_pt is None or shldr_pt is None:
            errors.append(f"insufficient_limb_geometry_slices:{qk}")
            continue

        parent_eb = (
            min(
                spine_cands,
                key=lambda eb: float(np.linalg.norm(np.array(0.5 * (amw @ eb.head + amw @ eb.tail)) - shldr_pt)),
            )
            if spine_cands
            else ebones.get("Root")
        )

        def _get_or_make(name: str, head_w: np.ndarray, tail_w: np.ndarray, par: Any) -> Any:
            eb = ebones.get(name)
            if eb is None:
                eb = ebones.new(name)
            eb.head = amw_inv @ Vector(head_w.tolist())
            eb.tail = amw_inv @ Vector(tail_w.tolist())
            if par is not None and eb is not par:
                eb.parent = par
            eb.use_connect = False
            return eb

        b_arm = _get_or_make(f"Arm.{side}", shldr_pt, elbow_pt, parent_eb)
        b_low = _get_or_make(f"LowerArm.{side}", elbow_pt, wrist_pt, b_arm)
        _get_or_make(f"Hand.{side}", wrist_pt, paw_pt, b_low)
        reconstructed.append(qk)

    return reconstructed, errors


def purify_skeleton_by_topology_spec(
    arm_obj: Any,
    mesh_objs: list[Any],
    *,
    archetype: str = "quadruped",
    forward_axis: str = "auto",
    prune_parasitic: bool = True,
    dedupe_coincident: bool = True,
    snap_underground: bool = True,
    symmetrize_pairs: bool = True,
    reconstruct_front_limbs: bool = True,
) -> dict[str, Any]:
    """Topology-Spec driven skeleton purification in Blender:
    1. Protects ALL equipment/prop bones (`Prop_*`, `Weapon.*`, `Quiver*`, `Bow*`, `Arrow*`).
    2. Prunes parasitic non-anatomical offshoots (only non-prop bones).
    3. Deduplicates zero-length (< 1e-4m) and coincident-endpoint duplicate bones (e.g., Tail4..Tail24).
    4. Reconstructs missing/airborne quadruped front limbs from real near-ground mesh clusters.
    5. Snaps underground non-prop joints inside the real body envelope.
    6. Symmetrizes L/R paired limbs without touching prop bones.
    """
    import bpy
    from mathutils import Vector

    body_verts = []
    for m in mesh_objs:
        if (
            m.type == "MESH"
            and not m.name.startswith("glTF_")
            and not is_prop_mesh_object(m)
            and len(m.data.vertices) > 0
        ):
            body_verts.append(np.array([list(m.matrix_world @ v.co) for v in m.data.vertices], dtype=np.float64))
    verts = np.vstack(body_verts) if body_verts else np.zeros((0, 3), dtype=np.float64)
    z_floor = float(verts[:, 2].min()) if len(verts) else 0.0
    H = max(float(verts[:, 2].max() - z_floor) if len(verts) else 1.0, 1e-4)
    y_mid = 0.5 * (float(verts[:, 1].min()) + float(verts[:, 1].max())) if len(verts) else 0.0
    tree = cKDTree(verts) if len(verts) else None

    prev_hide_vp = arm_obj.hide_viewport
    arm_obj.hide_viewport = False
    try:
        arm_obj.hide_set(False)
    except Exception:
        pass
    bpy.ops.object.select_all(action="DESELECT")
    arm_obj.select_set(True)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")
    ebones = arm_obj.data.edit_bones

    amw = arm_obj.matrix_world
    amw_inv = amw.inverted()

    protected_props: list[str] = [eb.name for eb in ebones if is_prop_bone_name(eb.name)]
    removed: list[str] = []
    if prune_parasitic:
        for eb in list(ebones):
            if is_prop_bone_name(eb.name):
                continue
            if eb.name.startswith(_PARASITIC_PREFIXES) or not eb.name.startswith(_CORE_KEEP_PREFIXES):
                removed.append(eb.name)
        for rn in removed:
            eb = ebones.get(rn)
            if eb is not None:
                for ch in list(eb.children):
                    if ch.name not in removed:
                        ch.parent = eb.parent
                ebones.remove(eb)

    removed_dupes: list[str] = []
    removed_zero: list[str] = []
    merged_bone_map: dict[str, str] = {}
    if dedupe_coincident:
        b_list = list(ebones)
        b_names = [eb.name for eb in b_list]
        b_heads = np.array([list(amw @ eb.head) for eb in b_list], dtype=np.float64)
        b_tails = np.array([list(amw @ eb.tail) for eb in b_list], dtype=np.float64)
        dedupe = detect_duplicate_and_zero_length_bones(b_names, b_heads, b_tails, eps=1e-4, protect_props=True)
        removed_zero = dedupe["zero_length_bones"]
        merged_bone_map = dedupe["duplicate_bones"]
        for rn in removed_zero:
            eb = ebones.get(rn)
            if eb is not None:
                par = eb.parent
                for ch in list(eb.children):
                    if ch.name not in removed_zero and ch.name not in merged_bone_map:
                        ch.parent = par
                ebones.remove(eb)
        for rn, keep_name in merged_bone_map.items():
            eb = ebones.get(rn)
            kb = ebones.get(keep_name)
            if eb is not None:
                for ch in list(eb.children):
                    if ch.name not in merged_bone_map and kb is not None:
                        ch.parent = kb
                ebones.remove(eb)
                removed_dupes.append(rn)

    l_xs = [float((amw @ eb.tail).x) for eb in ebones if eb.name.endswith(".L") and not is_prop_bone_name(eb.name)]
    l_sign = 1.0 if (not l_xs or float(np.median(l_xs)) >= 0.0) else -1.0

    b_names_cur = [eb.name for eb in ebones]
    b_heads_cur = np.array([list(amw @ eb.head) for eb in ebones], dtype=np.float64)
    fwd_sign = infer_forward_y_sign(b_names_cur, b_heads_cur, forward_axis=forward_axis)

    reconstructed_front: list[str] = []
    reconstruction_errors: list[str] = []
    if reconstruct_front_limbs and archetype in ("quadruped", "manylegs") and len(verts) > 0:
        reconstructed_front, reconstruction_errors = _reconstruct_quadruped_front_limbs_if_needed(
            ebones, amw, amw_inv, verts, z_floor, H, l_sign, forward_y_sign=fwd_sign, body_y_mid=y_mid
        )

    snapped: list[dict[str, Any]] = []
    if snap_underground and tree is not None:
        for eb in ebones:
            if eb.name == "Root" or is_prop_bone_name(eb.name):
                continue
            for attr in ("head", "tail"):
                pt_w = np.array(amw @ getattr(eb, attr), dtype=np.float64)
                if pt_w[2] < z_floor + 0.010:
                    _, k_i = tree.query(pt_w, k=min(16, len(verts)))
                    local_pts = verts[np.atleast_1d(k_i)]
                    target_w = local_pts.mean(axis=0)
                    target_w[2] = max(float(target_w[2]), z_floor + 0.022)
                    setattr(eb, attr, amw_inv @ Vector(target_w.tolist()))
                    snapped.append(
                        {
                            "bone": eb.name,
                            "end": attr,
                            "from_z_mm": round((pt_w[2] - z_floor) * 1000.0, 1),
                            "to_z_mm": round((target_w[2] - z_floor) * 1000.0, 1),
                        }
                    )
        for eb in ebones:
            if is_prop_bone_name(eb.name):
                continue
            if eb.length < 0.008 * H:
                eb.tail = eb.head + Vector((0.0, 0.025 * H, 0.0))

    sym_pairs = 0
    if symmetrize_pairs:
        reconstructed_sides = {("L" if q.endswith("L") else "R") for q in reconstructed_front}
        for eb in ebones:
            if eb.name.endswith(".L") and not is_prop_bone_name(eb.name):
                # Do not drag a healthy side onto a single-side reconstructed limb
                if (
                    reconstructed_sides
                    and len(reconstructed_sides) == 1
                    and eb.name.startswith(("Arm.", "LowerArm.", "Hand.", "Shoulder."))
                ):
                    continue
                rb = ebones.get(eb.name[:-2] + ".R")
                if rb is None or is_prop_bone_name(rb.name):
                    continue
                hl = np.array(amw @ eb.head, dtype=np.float64)
                hr = np.array(amw @ rb.head, dtype=np.float64)
                tl = np.array(amw @ eb.tail, dtype=np.float64)
                tr = np.array(amw @ rb.tail, dtype=np.float64)
                if (tl[0] * l_sign > 0.0) and (tr[0] * l_sign < 0.0):
                    hx = 0.5 * (hl[0] * l_sign - hr[0] * l_sign)
                    hy = 0.5 * (hl[1] + hr[1])
                    hz = 0.5 * (hl[2] + hr[2])
                    tx = 0.5 * (tl[0] * l_sign - tr[0] * l_sign)
                    ty = 0.5 * (tl[1] + tr[1])
                    tz = 0.5 * (tl[2] + tr[2])
                    eb.head = amw_inv @ Vector((l_sign * hx, hy, hz))
                    rb.head = amw_inv @ Vector((-l_sign * hx, hy, hz))
                    eb.tail = amw_inv @ Vector((l_sign * tx, ty, tz))
                    rb.tail = amw_inv @ Vector((-l_sign * tx, ty, tz))
                    sym_pairs += 1

    kept = [eb.name for eb in ebones]
    bpy.ops.object.mode_set(mode="OBJECT")
    arm_obj.hide_viewport = prev_hide_vp
    bpy.context.view_layer.update()

    # Merge any vertex weights from removed duplicate bones losslessly into kept bone
    if merged_bone_map:
        for m in mesh_objs:
            if m.type != "MESH" or is_prop_mesh_object(m):
                continue
            for old_n, keep_n in merged_bone_map.items():
                og = m.vertex_groups.get(old_n)
                if og is None:
                    continue
                kg = m.vertex_groups.get(keep_n) or m.vertex_groups.new(name=keep_n)
                for v in m.data.vertices:
                    for g in v.groups:
                        if g.group == og.index and g.weight > 1e-6:
                            kg.add([v.index], float(g.weight), "ADD")
                m.vertex_groups.remove(og)

    semantics = build_rig_semantics(arm_obj, archetype=archetype, body_z_floor=z_floor, body_height=H, body_y_mid=y_mid)
    return {
        "kept_bones": kept,
        "forward_y_sign": fwd_sign,
        "protected_prop_bones": protected_props,
        "removed_parasitic_bones": removed,
        "removed_duplicate_bones": removed_dupes,
        "removed_zero_length_bones": removed_zero,
        "merged_bone_map": merged_bone_map,
        "reconstructed_front_limbs": reconstructed_front,
        "reconstruction_errors": reconstruction_errors,
        "snapped_underground_joints": snapped,
        "symmetrized_limb_pairs": sym_pairs,
        "semantics": semantics,
    }


def _preserve_or_lock_prop_mesh_weights(prop_obj: Any, arm_obj: Any, *, preserve_volume_dqs: bool = False) -> str:
    """Keep equipment/prop meshes rigidly/cleanly attached to kept bones (zero breakage)."""
    kept_bone_names = {b.name for b in arm_obj.data.bones}
    vg_names = {g.index: g.name for g in prop_obj.vertex_groups}
    has_valid_weights = False
    for v in prop_obj.data.vertices:
        if any(g.group in vg_names and vg_names[g.group] in kept_bone_names and g.weight > 1e-4 for g in v.groups):
            has_valid_weights = True
            break

    if has_valid_weights:
        # Remove orphaned groups, clamp to Top-4 & re-normalize cleanly
        for g in list(prop_obj.vertex_groups):
            if g.name not in kept_bone_names:
                prop_obj.vertex_groups.remove(g)
        vg_names = {g.index: g.name for g in prop_obj.vertex_groups}
        vg_objs = {g.index: g for g in prop_obj.vertex_groups}
        # Pick dominant fallback bone for any unweighted stray vertex on the prop
        totals: dict[str, float] = {}
        for v in prop_obj.data.vertices:
            for g in v.groups:
                if g.group in vg_names and g.weight > 1e-4:
                    totals[vg_names[g.group]] = totals.get(vg_names[g.group], 0.0) + g.weight
        dom_name = max(totals, key=totals.get) if totals else next(iter(kept_bone_names))
        dom_vg = prop_obj.vertex_groups.get(dom_name) or prop_obj.vertex_groups.new(name=dom_name)
        for v in prop_obj.data.vertices:
            pairs = [(g.group, float(g.weight)) for g in v.groups if g.group in vg_objs and g.weight > 1e-5]
            if not pairs:
                dom_vg.add([v.index], 1.0, "REPLACE")
                continue
            pairs.sort(key=lambda x: (-x[1], x[0]))
            top = pairs[:4]
            s = sum(w for _, w in top)
            drop = [gi for gi, _ in pairs[4:]]
            for gi in drop:
                vg_objs[gi].remove([v.index])
            if s > 1e-8 and abs(s - 1.0) > 1e-5:
                for gi, w in top:
                    vg_objs[gi].add([v.index], w / s, "REPLACE")
        mode = f"preserved_rigid_weights:{dom_name}"
    else:
        # Rigid lock to nearest kept prop bone (or nearest overall bone)
        amw = arm_obj.matrix_world
        pts = np.array([list(prop_obj.matrix_world @ v.co) for v in prop_obj.data.vertices], dtype=np.float64)
        c = pts.mean(axis=0)
        cand_bones = [b for b in arm_obj.data.bones if is_prop_bone_name(b.name)] or [
            b for b in arm_obj.data.bones if b.name != "Root"
        ]
        best_b = min(
            cand_bones,
            key=lambda b: float(
                point_to_segment_dist_and_t(c[None, :], np.array(amw @ b.head_local), np.array(amw @ b.tail_local))[0][
                    0
                ]
            ),
        )
        prop_obj.vertex_groups.clear()
        vg = prop_obj.vertex_groups.new(name=best_b.name)
        vg.add(list(range(len(prop_obj.data.vertices))), 1.0, "REPLACE")
        mode = f"rigid_locked_to:{best_b.name}"

    for mod in list(prop_obj.modifiers):
        if mod.type == "ARMATURE":
            prop_obj.modifiers.remove(mod)
    amod = prop_obj.modifiers.new(name="Armature", type="ARMATURE")
    amod.object = arm_obj
    amod.use_deform_preserve_volume = bool(preserve_volume_dqs)
    return mode


def bind_geodesic_vnext_in_blender(
    meshes: list[Any],
    arm_obj: Any,
    *,
    alpha: float = 14.0,
    polish_alpha: float = 4.0,
    max_influences: int = 4,
    preserve_volume_dqs: bool = False,
) -> dict[str, Any]:
    """Apply intrinsic geodesic skinning to body meshes while preserving rigid bindings on prop/weapon meshes."""
    char_meshes = [
        o
        for o in meshes
        if o.type == "MESH"
        and not o.name.startswith("glTF_")
        and not is_prop_mesh_object(o)
        and not any(c.name == "glTF_not_exported" for c in o.users_collection)
        and len(o.data.vertices) > 0
    ]
    prop_meshes = [
        o
        for o in meshes
        if o.type == "MESH"
        and not o.name.startswith("glTF_")
        and is_prop_mesh_object(o)
        and not any(c.name == "glTF_not_exported" for c in o.users_collection)
        and len(o.data.vertices) > 0
    ]
    if not char_meshes:
        return {
            "method": "geodesic_vnext",
            "skinning_mode": "geodesic_vnext",
            "weighted_fraction": 0.0,
            "direct_coverage": 0.0,
            "total_vertices": 0,
        }

    amw = arm_obj.matrix_world
    deform_bones = [b for b in arm_obj.data.bones if b.name != "Root" and not is_prop_bone_name(b.name)]
    if not deform_bones:
        deform_bones = list(arm_obj.data.bones)
    bone_names = [b.name for b in deform_bones]
    b_idx = {bn: i for i, bn in enumerate(bone_names)}
    bone_parents = [b_idx[b.parent.name] if (b.parent and b.parent.name in b_idx) else -1 for b in deform_bones]
    b_heads = np.array([list(amw @ b.head_local) for b in deform_bones], dtype=np.float64)
    b_tails = np.array([list(amw @ b.tail_local) for b in deform_bones], dtype=np.float64)

    all_verts = []
    all_tris = []
    slices: list[tuple[Any, int, int]] = []
    offset = 0
    for obj in char_meshes:
        v = np.array([list(obj.matrix_world @ p.co) for p in obj.data.vertices], dtype=np.float64)
        obj.data.calc_loop_triangles()
        t = np.array([[offset + int(i) for i in tri.vertices] for tri in obj.data.loop_triangles], dtype=np.int64)
        all_verts.append(v)
        if len(t):
            all_tris.append(t)
        slices.append((obj, offset, offset + len(v)))
        offset += len(v)

    verts_cat = np.vstack(all_verts)
    tris_cat = np.vstack(all_tris) if all_tris else np.zeros((0, 3), dtype=np.int64)

    u_bidx, u_bw, inv, report = solve_intrinsic_geodesic_weights_compact(
        verts_cat,
        tris_cat,
        bone_names,
        bone_parents,
        b_heads,
        b_tails,
        alpha=alpha,
        polish_alpha=polish_alpha,
        max_influences=max_influences,
    )
    del verts_cat, tris_cat

    for obj, start, end in slices:
        obj.vertex_groups.clear()
        vgs = [obj.vertex_groups.new(name=bn) for bn in bone_names]
        u_slice = inv[start:end]
        b_slice = u_bidx[u_slice]
        w_slice = u_bw[u_slice]
        mask = (b_slice >= 0) & (w_slice > 1e-5)
        nz_v, nz_s = np.nonzero(mask)
        if len(nz_v) > 0:
            nz_b = b_slice[nz_v, nz_s]
            nz_w = w_slice[nz_v, nz_s]
            # Stable sort by bone index keeps vertices in ascending order per vertex group.
            order = np.argsort(nz_b, kind="stable")
            nz_b = nz_b[order]
            nz_v = nz_v[order]
            nz_w = nz_w[order]
            splits = np.flatnonzero(np.diff(nz_b)) + 1
            starts = np.concatenate(([0], splits))
            ends = np.concatenate((splits, [len(nz_b)]))
            for gs, ge in zip(starts, ends):
                vg = vgs[int(nz_b[gs])]
                for vi, w in zip(nz_v[gs:ge], nz_w[gs:ge]):
                    vg.add([int(vi)], float(w), "REPLACE")

        for mod in list(obj.modifiers):
            if mod.type == "ARMATURE":
                obj.modifiers.remove(mod)
        amod = obj.modifiers.new(name="Armature", type="ARMATURE")
        amod.object = arm_obj
        amod.use_deform_preserve_volume = bool(preserve_volume_dqs)

    prop_bindings = {}
    for pobj in prop_meshes:
        prop_bindings[pobj.name] = _preserve_or_lock_prop_mesh_weights(
            pobj, arm_obj, preserve_volume_dqs=preserve_volume_dqs
        )
    report["preserved_prop_meshes"] = prop_bindings
    return report


def extract_per_bone_convex_hull_rig_data(
    mesh_obj: Any,
    arm_obj: Any,
    semantics: dict[str, Any] | None = None,
    *,
    archetype: str = "quadruped",
    forward_axis: str = "auto",
    extra_body_meshes: list[Any] | None = None,
    out_npz: Path | str | None = None,
    out_pads_json: Path | str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Export rig math + per-bone ConvexHull floor guard + spatial-validated contact pads (no airborne Hand!)."""
    body_objs = [mesh_obj]
    if extra_body_meshes:
        for m in extra_body_meshes:
            if m is not mesh_obj and not is_prop_mesh_object(m) and not m.name.startswith("glTF_"):
                body_objs.append(m)

    bones_raw = list(arm_obj.data.bones)
    ordered, seen = [], set()
    while len(ordered) < len(bones_raw):
        progressed = False
        for b in bones_raw:
            if b.name not in seen and (b.parent is None or b.parent.name in seen):
                ordered.append(b)
                seen.add(b.name)
                progressed = True
        if not progressed:
            raise RuntimeError("Cycle detected in armature bone hierarchy")

    b_names = [b.name for b in ordered]
    b_idx = {n: i for i, n in enumerate(b_names)}
    parents = [b_idx[b.parent.name] if b.parent else -1 for b in ordered]

    amw = arm_obj.matrix_world
    rest_world, rest_local, heads_w, tails_w, lengths = [], [], [], [], []
    for b in ordered:
        mw_b = amw @ b.matrix_local
        rest_world.append(np.array(mw_b, dtype=np.float32))
        ml = mw_b if b.parent is None else (amw @ b.parent.matrix_local).inverted() @ mw_b
        rest_local.append(np.array(ml, dtype=np.float32))
        hw, tw = amw @ b.head_local, amw @ b.tail_local
        heads_w.append(np.array(hw, dtype=np.float32))
        tails_w.append(np.array(tw, dtype=np.float32))
        lengths.append(float((tw - hw).length))

    rest_world_arr = np.stack(rest_world, axis=0)
    rest_local_arr = np.stack(rest_local, axis=0)
    heads_arr = np.stack(heads_w, axis=0)
    tails_arr = np.stack(tails_w, axis=0)
    lengths_arr = np.array(lengths, dtype=np.float32)

    all_verts_list, all_bidx_list, all_w_list = [], [], []
    for m in body_objs:
        mmw = m.matrix_world
        mv = np.array([list(mmw @ v.co) for v in m.data.vertices], dtype=np.float32)
        vg_to_b = {g.index: b_idx[g.name] for g in m.vertex_groups if g.name in b_idx}
        mb = np.zeros((len(mv), 4), dtype=np.int32)
        mw = np.zeros((len(mv), 4), dtype=np.float32)
        for vi, v in enumerate(m.data.vertices):
            pairs = [(vg_to_b[g.group], float(g.weight)) for g in v.groups if g.group in vg_to_b and g.weight > 1e-5]
            pairs.sort(key=lambda x: (-x[1], x[0]))
            pairs = pairs[:4]
            s = sum(w for _, w in pairs)
            if s > 1e-8:
                for k, (bi, w) in enumerate(pairs):
                    mb[vi, k] = bi
                    mw[vi, k] = w / s
        all_verts_list.append(mv)
        all_bidx_list.append(mb)
        all_w_list.append(mw)

    verts_w = np.vstack(all_verts_list)
    v_bidx = np.vstack(all_bidx_list)
    v_w = np.vstack(all_w_list)
    dom_bone = np.where(v_w[:, 0] > 1e-5, v_bidx[:, 0], -1)
    dom_w = v_w[:, 0]
    z_floor = float(verts_w[:, 2].min())
    H = max(float(verts_w[:, 2].max() - z_floor), 1e-4)
    y_mid = 0.5 * (float(verts_w[:, 1].min()) + float(verts_w[:, 1].max()))

    if semantics is None:
        semantics = build_rig_semantics(
            arm_obj, archetype=archetype, body_z_floor=z_floor, body_height=H, body_y_mid=y_mid
        )

    radii = np.full(len(ordered), 0.04 * H, dtype=np.float32)
    for bi in range(len(ordered)):
        if is_prop_bone_name(b_names[bi]):
            radii[bi] = 0.015 * H
            continue
        mask = (dom_bone == bi) & (dom_w > 0.35)
        if np.sum(mask) < 8:
            radii[bi] = 0.025 * H
            continue
        pts = verts_w[mask].astype(np.float64)
        d, _ = point_to_segment_dist_and_t(pts, heads_arr[bi].astype(np.float64), tails_arr[bi].astype(np.float64))
        radii[bi] = float(np.clip(np.percentile(d, 65), 0.02 * H, 0.14 * H))

    # Per-bone 3D ConvexHull union (excludes prop bones so ground guard tracks body only)
    hull_vert_ids: list[int] = []
    for bi in range(1, len(b_names)):
        if is_prop_bone_name(b_names[bi]):
            continue
        ids = np.where(dom_bone == bi)[0]
        if len(ids) < 6:
            hull_vert_ids.extend(ids.tolist())
            continue
        pts = verts_w[ids]
        try:
            hull = ConvexHull(pts)
            hull_vert_ids.extend(ids[hull.vertices].tolist())
        except Exception:
            for d in range(3):
                hull_vert_ids.append(int(ids[np.argmin(pts[:, d])]))
                hull_vert_ids.append(int(ids[np.argmax(pts[:, d])]))
    hull_vert_ids_arr = np.array(sorted(set(hull_vert_ids)), dtype=np.int64)

    # Spatial-geometry-driven contact pads (HARD threshold: rest_min_z - z_floor <= 5% H!)
    l_xs = [float(tails_arr[i, 0]) for i, bn in enumerate(b_names) if bn.endswith(".L") and not is_prop_bone_name(bn)]
    l_sign = 1.0 if (not l_xs or float(np.median(l_xs)) >= 0.0) else -1.0
    fwd_sign = infer_forward_y_sign(b_names, heads_arr.astype(np.float64), forward_axis=forward_axis)
    clusters = detect_ground_clusters_by_quadrant(
        verts_w,
        archetype=archetype,
        l_sign=l_sign,
        max_z_ratio=0.05,
        z_floor=z_floor,
        body_y_mid=y_mid,
        forward_y_sign=fwd_sign,
    )

    contact_pads: dict[str, Any] = {}
    used_pad_bones: set[int] = set()
    for quad_key, cl in clusters.items():
        ids = cl["vert_indices"]
        pts = verts_w[ids]
        rest_min_z = float(pts[:, 2].min())
        if (rest_min_z - z_floor) > 0.05 * H:
            continue
        dom_vals = dom_bone[ids]
        valid_dom = [
            int(d)
            for d in dom_vals
            if 0 < d < len(b_names) and not is_prop_bone_name(b_names[int(d)]) and int(d) not in used_pad_bones
        ]
        if valid_dom:
            counts: dict[int, int] = {}
            for d in valid_dom:
                counts[d] = counts.get(d, 0) + 1
            best_bi = max(
                counts.keys(),
                key=lambda bi: (
                    1 if _CONTACT_EE_RE.match(b_names[bi]) else 0,
                    counts[bi],
                ),
            )
        else:
            c = pts.mean(axis=0).astype(np.float64)
            limb_cands = [
                i for i in range(1, len(b_names)) if not is_prop_bone_name(b_names[i]) and i not in used_pad_bones
            ]
            if not limb_cands:
                continue
            best_bi = min(
                limb_cands,
                key=lambda bi: float(
                    point_to_segment_dist_and_t(
                        c[None, :], heads_arr[bi].astype(np.float64), tails_arr[bi].astype(np.float64)
                    )[0][0]
                ),
            )

        used_pad_bones.add(best_bi)
        bn = b_names[best_bi]
        pad_key = bn
        try:
            hull = ConvexHull(pts)
            sel = ids[hull.vertices]
        except Exception:
            sel = ids
        if len(sel) > 96:
            # Keep lowest points deterministically for fast differentiable LBS
            ord_z = np.argsort(verts_w[sel, 2])[:96]
            sel = sel[ord_z]
        contact_pads[pad_key] = {
            "bone_idx": int(best_bi),
            "bone_name": bn,
            "quadrant": quad_key,
            "verts_rest_w": verts_w[sel].tolist(),
            "bone_indices": v_bidx[sel].tolist(),
            "bone_weights": v_w[sel].tolist(),
            "rest_min_z": float(verts_w[sel, 2].min()),
            "rest_min_z_rel_h": round(float((verts_w[sel, 2].min() - z_floor) / H), 5),
        }

    # Semantic Swing-Twist limits
    swing_max = np.zeros(len(ordered), dtype=np.float32)
    twist_lim = np.zeros((len(ordered), 2), dtype=np.float32)
    is_hinge = np.zeros(len(ordered), dtype=np.int32)
    roles: list[str] = []
    for i, bn in enumerate(b_names):
        bsem = semantics.get("bones", {}).get(bn, {})
        role = str(bsem.get("role", "other"))
        roles.append(role)
        if role == "root":
            swing_max[i] = 3.14
            twist_lim[i] = [-3.14, 3.14]
        elif role == "prop":
            swing_max[i] = 0.25
            twist_lim[i] = [-0.20, 0.20]
        elif role == "pelvis":
            swing_max[i] = 0.65
            twist_lim[i] = [-0.45, 0.45]
        elif role == "spine":
            swing_max[i] = 0.45
            twist_lim[i] = [-0.35, 0.35]
        elif role == "neck":
            swing_max[i] = 0.42
            twist_lim[i] = [-0.35, 0.35]
        elif role == "head":
            swing_max[i] = 0.60
            twist_lim[i] = [-0.50, 0.50]
        elif role == "tail":
            swing_max[i] = 0.55
            twist_lim[i] = [-0.30, 0.30]
        elif bsem.get("is_hinge", False):
            swing_max[i] = 1.45
            twist_lim[i] = [-0.15, 0.15]
            is_hinge[i] = 1
        elif role in ("front_limb", "hind_limb", "wing"):
            if bn.startswith(("Shoulder", "Scapula", "WingShoulder")):
                swing_max[i] = 0.45
                twist_lim[i] = [-0.25, 0.25]
            elif bsem.get("is_contact_ee", False):
                swing_max[i] = 0.85
                twist_lim[i] = [-0.20, 0.20]
            else:
                swing_max[i] = 1.15
                twist_lim[i] = [-0.45, 0.45]
        else:
            swing_max[i] = 0.50
            twist_lim[i] = [-0.25, 0.25]

    n_b = len(ordered)
    hop = np.full((n_b, n_b), 99, dtype=np.int32)
    for i in range(n_b):
        hop[i, i] = 0
    for i, p in enumerate(parents):
        if p >= 0:
            hop[i, p] = hop[p, i] = 1
    for k in range(n_b):
        hop = np.minimum(hop, hop[:, k : k + 1] + hop[k : k + 1, :])

    def _seg_seg_dist(p1: np.ndarray, q1: np.ndarray, p2: np.ndarray, q2: np.ndarray) -> float:
        u, v, w = q1 - p1, q2 - p2, p1 - p2
        a, b, c = float(np.dot(u, u)), float(np.dot(u, v)), float(np.dot(v, v))
        d, e = float(np.dot(u, w)), float(np.dot(v, w))
        D = a * c - b * b
        sc = float(np.clip((b * e - c * d) / D, 0.0, 1.0)) if D > 1e-8 else 0.0
        tc = float(np.clip((b * sc + e) / max(c, 1e-8), 0.0, 1.0))
        sc = float(np.clip((b * tc - d) / max(a, 1e-8), 0.0, 1.0))
        tc = float(np.clip((b * sc + e) / max(c, 1e-8), 0.0, 1.0))
        return float(np.linalg.norm((p1 + sc * u) - (p2 + tc * v)))

    col_pairs, col_min_dists = [], []
    for i in range(1, n_b):
        if lengths_arr[i] < 0.02 * H or roles[i] in ("prop", "digit"):
            continue
        for j in range(i + 1, n_b):
            if lengths_arr[j] < 0.02 * H or hop[i, j] < 3 or roles[j] in ("prop", "digit"):
                continue
            if roles[i] == roles[j] and roles[i] in ("spine", "neck", "tail"):
                continue
            rest_d = _seg_seg_dist(heads_arr[i], tails_arr[i], heads_arr[j], tails_arr[j])
            target_r = min(float(radii[i] + radii[j]) * 0.65, rest_d * 0.90)
            if target_r > 0.02 * H:
                col_pairs.append([i, j])
                col_min_dists.append(target_r)

    rig_dict = {
        "bone_names": np.array(b_names),
        "parents": np.array(parents, dtype=np.int32),
        "rest_world": rest_world_arr,
        "rest_local": rest_local_arr,
        "heads_w": heads_arr,
        "tails_w": tails_arr,
        "lengths": lengths_arr,
        "radii": radii,
        "swing_max": swing_max,
        "twist_lim": twist_lim,
        "is_hinge": is_hinge,
        "roles": np.array(roles),
        "archetype": np.array([archetype]),
        "col_pairs": np.array(col_pairs, dtype=np.int32).reshape(-1, 2),
        "col_min_dists": np.array(col_min_dists, dtype=np.float32),
        "z_floor": np.array([z_floor], dtype=np.float32),
        "height": np.array([H], dtype=np.float32),
        "floor_guard_verts": verts_w[hull_vert_ids_arr],
        "floor_guard_bidx": v_bidx[hull_vert_ids_arr],
        "floor_guard_bw": v_w[hull_vert_ids_arr],
    }

    if out_npz is not None:
        Path(out_npz).parent.mkdir(parents=True, exist_ok=True)
        np.savez(out_npz, **rig_dict)
    if out_pads_json is not None:
        Path(out_pads_json).parent.mkdir(parents=True, exist_ok=True)
        Path(out_pads_json).write_text(json.dumps(contact_pads, indent=2) + "\n", encoding="utf-8")

    return rig_dict, contact_pads


def audit_rig_deformation_gate(
    mesh_obj: Any,
    arm_obj: Any,
    *,
    archetype: str = "quadruped",
    extra_body_meshes: list[Any] | None = None,
    prop_meshes: list[Any] | None = None,
    max_p99_stretch: float = 1.50,
    max_bad_edge_ratio: float = 0.005,
    max_peak_stretch: float = 4.00,
    max_prop_drift_limit_mm: float = 5.0,
    contact_pad_quadrants: dict[str, str] | None = None,
    reconstruction_errors: list[str] | None = None,
    use_dqs: bool = False,
) -> dict[str, Any]:
    """Automated Gate-1 multi-pose stress audit across ALL body meshes + prop rigid drift check."""
    import bpy
    from bone_taxonomy import classify_rig_bones, synthesize_archetype_pose_eulers
    from mathutils import Euler, Vector

    body_objs = [mesh_obj]
    if extra_body_meshes:
        for m in extra_body_meshes:
            if m is not mesh_obj and not is_prop_mesh_object(m) and not m.name.startswith("glTF_"):
                body_objs.append(m)

    for m in body_objs + (prop_meshes or []):
        for mod in m.modifiers:
            if mod.type == "ARMATURE":
                mod.use_deform_preserve_volume = bool(use_dqs)

    bones_meta = {
        b.name: {
            "parent": b.parent.name if b.parent else None,
            "head": list(arm_obj.matrix_world @ b.head_local),
            "tail": list(arm_obj.matrix_world @ b.tail_local),
        }
        for b in arm_obj.data.bones
    }
    classified = classify_rig_bones(bones_meta)
    synth_arch = (
        "quadruped" if archetype in ("quadruped", "manylegs") else ("humanoid" if archetype == "biped" else archetype)
    )

    mesh_rest = []
    for m in body_objs:
        rv = np.array([list(m.matrix_world @ v.co) for v in m.data.vertices], dtype=np.float64)
        m.data.calc_loop_triangles()
        tris = np.array([[t.vertices[0], t.vertices[1], t.vertices[2]] for t in m.data.loop_triangles], dtype=np.int64)
        edges = (
            np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
            if len(tris)
            else np.zeros((0, 2), dtype=np.int64)
        )
        rlen = np.linalg.norm(rv[edges[:, 0]] - rv[edges[:, 1]], axis=1) if len(edges) else np.zeros(0)
        ve = rlen > 1e-6
        mesh_rest.append((m, edges, rlen, ve))

    prop_anchors = []
    for pm in prop_meshes or []:
        if "bowstring" in pm.name.lower() or len(pm.data.vertices) == 0:
            continue
        vg_names = {g.index: g.name for g in pm.vertex_groups}
        totals: dict[str, float] = {}
        for v in pm.data.vertices:
            for g in v.groups:
                if g.group in vg_names and g.weight > 1e-4 and vg_names[g.group] in arm_obj.pose.bones:
                    totals[vg_names[g.group]] = totals.get(vg_names[g.group], 0.0) + g.weight
        if totals:
            bn = max(totals, key=totals.get)
            prop_anchors.append([pm, bn, None])

    peak_max = 1.0
    peak_p99 = 1.0
    peak_bad = 0.0
    worst_frame = 0
    max_prop_drift_mm = 0.0

    for f_idx in range(16):
        eulers = synthesize_archetype_pose_eulers(classified, synth_arch, f_idx, 16)
        for pb in arm_obj.pose.bones:
            pb.rotation_mode = "XYZ"
            rot = eulers.get(pb.name, (0.0, 0.0, 0.0))
            pb.rotation_euler = Euler((float(rot[0]), float(rot[1]), float(rot[2])), "XYZ")
        bpy.context.view_layer.update()
        deps = bpy.context.evaluated_depsgraph_get()

        all_ratios = []
        for m, edges, rlen, ve in mesh_rest:
            ev = m.evaluated_get(deps)
            em = ev.to_mesh()
            pv = np.array([list(ev.matrix_world @ v.co) for v in em.vertices], dtype=np.float64)
            ev.to_mesh_clear()
            if np.any(ve):
                plen = np.linalg.norm(pv[edges[:, 0]] - pv[edges[:, 1]], axis=1)
                all_ratios.append(plen[ve] / rlen[ve])

        if all_ratios:
            rat = np.concatenate(all_ratios)
            max_r = float(rat.max())
            p99_r = float(np.percentile(rat, 99.0))
            bad_r = float(np.mean((rat > 1.8) | (rat < 0.45)))
            if max_r > peak_max:
                peak_max = max_r
                worst_frame = f_idx
            peak_p99 = max(peak_p99, p99_r)
            peak_bad = max(peak_bad, bad_r)

        for pa in prop_anchors:
            pm, bn, rest_lc = pa
            ev = pm.evaluated_get(deps)
            em = ev.to_mesh()
            pv = np.array([list(ev.matrix_world @ v.co) for v in em.vertices], dtype=np.float64)
            ev.to_mesh_clear()
            bm = arm_obj.matrix_world @ arm_obj.pose.bones[bn].matrix
            lc = bm.inverted() @ Vector(pv.mean(axis=0).tolist())
            if rest_lc is None:
                pa[2] = lc
            else:
                max_prop_drift_mm = max(max_prop_drift_mm, float((lc - rest_lc).length) * 1000.0)

    for pb in arm_obj.pose.bones:
        pb.rotation_mode = "XYZ"
        pb.rotation_euler = (0.0, 0.0, 0.0)
        pb.location = (0.0, 0.0, 0.0)
        pb.scale = (1.0, 1.0, 1.0)
    bpy.context.view_layer.update()

    # Check coincident duplicates remaining
    b_names = [b.name for b in arm_obj.data.bones]
    b_heads = np.array([list(arm_obj.matrix_world @ b.head_local) for b in arm_obj.data.bones], dtype=np.float64)
    b_tails = np.array([list(arm_obj.matrix_world @ b.tail_local) for b in arm_obj.data.bones], dtype=np.float64)
    rem_dupes = detect_duplicate_and_zero_length_bones(b_names, b_heads, b_tails, eps=1e-4, protect_props=True)

    req_quads = (
        {"L", "R"}
        if archetype == "biped"
        else ({"FL", "FR", "HL", "HR"} if archetype in ("quadruped", "manylegs") else set())
    )
    present_quads = set(contact_pad_quadrants.values()) if contact_pad_quadrants is not None else set()
    missing_quads = sorted(req_quads - present_quads) if (contact_pad_quadrants is not None and req_quads) else []
    prop_ok = max_prop_drift_mm <= max_prop_drift_limit_mm
    recon_ok = not bool(reconstruction_errors)

    passed = (
        peak_p99 <= max_p99_stretch
        and peak_bad <= max_bad_edge_ratio
        and peak_max <= max_peak_stretch
        and prop_ok
        and recon_ok
        and len(missing_quads) == 0
        and len(rem_dupes["duplicate_bones"]) == 0
        and len(rem_dupes["zero_length_bones"]) == 0
    )
    return {
        "passed": bool(passed),
        "archetype": archetype,
        "bones": len(arm_obj.data.bones),
        "peak_max_edge_stretch": round(peak_max, 4),
        "peak_p99_edge_stretch": round(peak_p99, 4),
        "peak_bad_edge_ratio": round(peak_bad, 6),
        "worst_frame": int(worst_frame),
        "max_prop_drift_mm": round(max_prop_drift_mm, 3),
        "missing_contact_quadrants": missing_quads,
        "reconstruction_errors": list(reconstruction_errors or []),
        "remaining_duplicate_bones": list(rem_dupes["duplicate_bones"].keys()),
        "remaining_zero_length_bones": rem_dupes["zero_length_bones"],
        "thresholds": {
            "max_p99_stretch": max_p99_stretch,
            "max_bad_edge_ratio": max_bad_edge_ratio,
            "max_peak_stretch": max_peak_stretch,
            "max_prop_drift_mm": max_prop_drift_limit_mm,
        },
    }
