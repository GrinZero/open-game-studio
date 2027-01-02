"""vnext_zero_train_video.py — Monster vNext Track B: Zero-Train Analysis-by-Synthesis 3D Motion Recovery.

Eliminates the legacy 5,000-frame synthetic rendering + 15-epoch DINOv2 retraining loop completely:
  - 0 synthetic training frames, 0 per-creature training epochs.
  - Supports both single-view (standard 3/4 I2V video) and multi-view (e.g. dual 3/4) calibrated streams.
  - Combines Frame-0 Z-buffer visibility rasterization, automatic cast-shadow-stripped foreground
    silhouettes, forward-backward verified pyramidal KLT tracks + dense DIS optical flow, and
    differentiable PyTorch LBS reprojection + physics constraints (ConvexHull floor, 441-pair capsule
    self-collision, Swing-Twist cone limits).
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from vnext_motion_solver import (
    AdaptiveConvergenceController,
    DifferentiableRig,
    batch_segment_distance,
    evaluate_physics_evidence,
    export_hemisphere_continuous_motion_npz,
    load_npz_strict,
    swing_twist_angles_y,
)

DEFAULT_LBS_CHUNK_SIZE = 8
DEFAULT_LBS_MEMORY_BUDGET_MB = 128.0
DEFAULT_TRACK_B_MIN_SILHOUETTE_IOU = 0.65
DEFAULT_TRACK_B_MAX_FLOW_EPE_PX = 6.0


def _is_memory_runtime_error(exc: BaseException) -> bool:
    if isinstance(exc, MemoryError):
        return True
    oom_cls = getattr(torch, "OutOfMemoryError", None)
    if oom_cls is not None and isinstance(exc, oom_cls):
        return True
    msg = str(exc).lower()
    return any(tok in msg for tok in ("out of memory", "not enough memory", "can't allocate", "cannot allocate"))


def estimate_lbs_chunk_bytes(
    n_frames: int,
    n_verts: int,
    n_influences: int,
    n_bones: int,
    *,
    dtype_bytes: int = 4,
    include_host_copy: bool = True,
) -> int:
    """Estimate peak intermediate tensor bytes for batched DifferentiableRig.lbs_transform."""
    frames = max(0, int(n_frames))
    verts = max(0, int(n_verts))
    inf = max(1, int(n_influences))
    bones = max(0, int(n_bones))
    elem_bytes = max(1, int(dtype_bytes))
    if frames == 0:
        return 0
    # g_R + g_R*w (18*K), g_t + g_t*w (6*K), b_R (9), b_t (3), out (3), optional host copy (3)
    per_vert_elems = (24 * inf) + 15 + (3 if include_host_copy else 0)
    per_bone_elems = 12
    return frames * (verts * per_vert_elems + bones * per_bone_elems) * elem_bytes


def resolve_lbs_chunk_size(
    requested_chunk_size: int | None,
    n_sample_frames: int,
    n_verts: int,
    n_influences: int,
    n_bones: int,
    *,
    memory_budget_mb: float | None = DEFAULT_LBS_MEMORY_BUDGET_MB,
    dtype_bytes: int = 4,
    device_type: str = "cpu",
) -> tuple[int, dict[str, Any]]:
    """Choose a safe LBS time-chunk length bounded by requested size and memory budget."""
    req = DEFAULT_LBS_CHUNK_SIZE if requested_chunk_size is None else int(requested_chunk_size)
    if req < 1:
        raise ValueError(f"lbs_chunk_size must be >= 1, got {req}")
    if memory_budget_mb is not None and (not np.isfinite(memory_budget_mb) or memory_budget_mb <= 0.0):
        raise ValueError(f"lbs_memory_budget_mb must be > 0 or None, got {memory_budget_mb}")

    host_copy = str(device_type) != "cpu"
    host_transfer_mode = "cpu_array_view" if not host_copy else "device_to_host_copy"
    if n_sample_frames <= 0:
        return 1, {
            "device_type": str(device_type),
            "host_transfer_mode": host_transfer_mode,
            "requested_lbs_chunk_size": req,
            "effective_lbs_chunk_size": 0,
            "lbs_memory_budget_mb": None if memory_budget_mb is None else float(memory_budget_mb),
            "memory_budget_clamped": False,
            "estimated_per_frame_bytes": 0,
            "estimated_chunk_bytes": 0,
        }

    initial_chunk = max(1, min(req, int(n_sample_frames)))
    per_frame_bytes = estimate_lbs_chunk_bytes(
        1,
        n_verts,
        n_influences,
        n_bones,
        dtype_bytes=dtype_bytes,
        include_host_copy=host_copy,
    )
    effective_chunk = initial_chunk
    clamped = False
    if memory_budget_mb is not None and per_frame_bytes > 0:
        budget_bytes = int(float(memory_budget_mb) * 1024.0 * 1024.0)
        max_by_budget = max(1, budget_bytes // per_frame_bytes)
        if max_by_budget < effective_chunk:
            effective_chunk = max_by_budget
            clamped = True

    return effective_chunk, {
        "device_type": str(device_type),
        "host_transfer_mode": host_transfer_mode,
        "requested_lbs_chunk_size": req,
        "effective_lbs_chunk_size": int(effective_chunk),
        "lbs_memory_budget_mb": None if memory_budget_mb is None else float(memory_budget_mb),
        "memory_budget_clamped": bool(clamped),
        "estimated_per_frame_bytes": int(per_frame_bytes),
        "estimated_chunk_bytes": int(per_frame_bytes * effective_chunk),
    }


def _slice_or_index_frames(tensor: torch.Tensor, frame_indices: list[int]) -> torch.Tensor:
    if len(frame_indices) == 1:
        t0 = frame_indices[0]
        return tensor[t0 : t0 + 1]
    step = frame_indices[1] - frame_indices[0]
    if step > 0 and all(frame_indices[i + 1] - frame_indices[i] == step for i in range(len(frame_indices) - 1)):
        return tensor[frame_indices[0] : frame_indices[-1] + 1 : step]
    idx_t = torch.tensor(frame_indices, dtype=torch.long, device=tensor.device)
    return tensor[idx_t]


def _iter_chunked_lbs_numpy(
    rig: DifferentiableRig,
    wR: torch.Tensor,
    wt: torch.Tensor,
    frame_indices: list[int],
    uvt: torch.Tensor,
    ubit: torch.Tensor,
    ubwt: torch.Tensor,
    *,
    lbs_chunk_size: int | None = DEFAULT_LBS_CHUNK_SIZE,
    lbs_memory_budget_mb: float | None = DEFAULT_LBS_MEMORY_BUDGET_MB,
    stats_out: dict[str, Any] | None = None,
):
    """Yield (chunk_frame_indices, chunk_world_verts_np) with shared batched LBS and memory fallback."""
    device = wR.device
    n_verts = int(uvt.shape[0])
    n_inf = int(ubit.shape[1]) if ubit.ndim >= 2 else 1
    n_bones = int(wR.shape[1])
    cur_chunk, budget_info = resolve_lbs_chunk_size(
        lbs_chunk_size,
        len(frame_indices),
        n_verts,
        n_inf,
        n_bones,
        memory_budget_mb=lbs_memory_budget_mb,
        dtype_bytes=int(uvt.element_size()),
        device_type=str(device.type),
    )
    if stats_out is not None:
        stats_out.update(budget_info)
        stats_out.setdefault("lbs_batch_calls", 0)
        stats_out.setdefault("lbs_frames_evaluated", 0)
        stats_out.setdefault("host_conversions", 0)
        stats_out.setdefault("oom_fallbacks", 0)

    idx = 0
    n_total = len(frame_indices)
    is_cpu = device.type == "cpu"
    while idx < n_total:
        chunk_frames = frame_indices[idx : idx + cur_chunk]
        wR_sub = _slice_or_index_frames(wR, chunk_frames)
        wt_sub = _slice_or_index_frames(wt, chunk_frames)
        try:
            pu_batch_t = rig.lbs_transform(wR_sub, wt_sub, uvt, ubit, ubwt)
            pu_batch_np = pu_batch_t.detach().numpy() if is_cpu else pu_batch_t.detach().cpu().numpy()
            del pu_batch_t
        except Exception as exc:
            if cur_chunk > 1 and _is_memory_runtime_error(exc):
                cur_chunk = max(1, cur_chunk // 2)
                if stats_out is not None:
                    stats_out["oom_fallbacks"] += 1
                    stats_out["effective_lbs_chunk_size"] = int(cur_chunk)
                    stats_out["memory_budget_clamped"] = True
                continue
            raise

        if stats_out is not None:
            stats_out["lbs_batch_calls"] += 1
            stats_out["lbs_frames_evaluated"] += len(chunk_frames)
            stats_out["host_conversions"] += 1

        yield chunk_frames, pu_batch_np
        idx += len(chunk_frames)


def recompute_multiview_flow_visibility(
    rig: DifferentiableRig,
    wR_m: torch.Tensor,
    wt_m: torch.Tensor,
    views: list[dict[str, Any]],
    u_verts: np.ndarray,
    u_tris: np.ndarray,
    u_bidx: np.ndarray,
    u_bw: np.ndarray,
    *,
    num_frames: int,
    rerasterize_stride: int = 4,
    lbs_chunk_size: int | None = DEFAULT_LBS_CHUNK_SIZE,
    lbs_memory_budget_mb: float | None = DEFAULT_LBS_MEMORY_BUDGET_MB,
    uvt: torch.Tensor | None = None,
    ubit: torch.Tensor | None = None,
    ubwt: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Recompute per-view anchor flow visibility via shared time-chunked LBS across active views."""
    device = wR_m.device
    active_views = [vw for vw in views if len(vw["anchor_ids"]) > 0]
    skipped_views = len(views) - len(active_views)
    T_flow = max(int(num_frames) - 1, 0)
    step_r = max(1, int(rerasterize_stride))
    sample_frames = list(range(0, T_flow, step_r)) if (T_flow > 0 and active_views) else []

    stats: dict[str, Any] = {
        "effective_views": len(active_views),
        "skipped_zero_anchor_views": skipped_views,
        "sampled_frames": len(sample_frames),
        "rerasterize_stride": step_r,
        "lbs_batch_calls": 0,
        "lbs_frames_evaluated": 0,
        "host_conversions": 0,
        "rasterize_calls": 0,
        "oom_fallbacks": 0,
    }
    if not sample_frames:
        _, budget_info = resolve_lbs_chunk_size(
            lbs_chunk_size,
            0,
            int(len(u_verts)),
            int(u_bidx.shape[1]) if np.asarray(u_bidx).ndim >= 2 else 1,
            int(wR_m.shape[1]),
            memory_budget_mb=lbs_memory_budget_mb,
            device_type=str(device.type),
        )
        stats.update(budget_info)
        return stats

    if uvt is None:
        uvt = torch.tensor(u_verts, dtype=torch.float32, device=device)
    if ubit is None:
        ubit = torch.tensor(u_bidx, dtype=torch.long, device=device)
    if ubwt is None:
        ubwt = torch.tensor(u_bw, dtype=torch.float32, device=device)

    nv_by_view = [np.ones((T_flow, len(vw["anchor_ids"])), dtype=np.float32) for vw in active_views]
    rasterize_calls = 0

    with torch.no_grad():
        for chunk_frames, pu_batch_np in _iter_chunked_lbs_numpy(
            rig,
            wR_m,
            wt_m,
            sample_frames,
            uvt,
            ubit,
            ubwt,
            lbs_chunk_size=lbs_chunk_size,
            lbs_memory_budget_mb=lbs_memory_budget_mb,
            stats_out=stats,
        ):
            for local_i, t in enumerate(chunk_frames):
                pu = pu_batch_np[local_i]
                end_t = min(t + step_r, T_flow)
                for v_idx, vw in enumerate(active_views):
                    _, _, vt, _, _ = rasterize_visibility_zbuf(
                        pu, u_tris, vw["K_np"], vw["R_np"], vw["t_np"], vw["W"], vw["H"]
                    )
                    rasterize_calls += 1
                    nv_by_view[v_idx][t:end_t] = vt[vw["anchor_ids"]].astype(np.float32)

        for v_idx, vw in enumerate(active_views):
            vw["flow_vis"] = torch.tensor(nv_by_view[v_idx], dtype=torch.float32, device=device)

    stats["rasterize_calls"] = rasterize_calls
    return stats


def project_points_np(
    pts_w: np.ndarray, K: np.ndarray, R_cw: np.ndarray, t_cw: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Project [N, 3] world points to [N, 2] pixels and [N] camera depths."""
    pts_c = (pts_w @ R_cw.T) + t_cw[None, :]
    z = np.maximum(pts_c[:, 2], 1e-4)
    uv = pts_c @ K.T
    return uv[:, :2] / z[:, None], z


def project_points_torch(
    pts_w: torch.Tensor, K: torch.Tensor, R_cw: torch.Tensor, t_cw: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable pinhole projection [..., 3] -> uv [..., 2], depth [...]."""
    pts_c = torch.matmul(pts_w, R_cw.T) + t_cw
    z = torch.clamp(pts_c[..., 2], min=1e-3)
    uvw = torch.matmul(pts_c, K.T)
    return uvw[..., :2] / z.unsqueeze(-1), z


def sample_2d_field(field: torch.Tensor, uv: torch.Tensor, width: int, height: int) -> torch.Tensor:
    """Differentiable bilinear sampling of field [T, C, H, W] at pixel coords uv [T, N, 2]."""
    gx = (uv[..., 0] / max(width - 1, 1)) * 2.0 - 1.0
    gy = (uv[..., 1] / max(height - 1, 1)) * 2.0 - 1.0
    grid = torch.stack([gx, gy], dim=-1).unsqueeze(2)
    sampled = F.grid_sample(field, grid, mode="bilinear", padding_mode="border", align_corners=True)
    return sampled.squeeze(-1).transpose(1, 2)


def rasterize_visibility_zbuf(
    verts_w: np.ndarray,
    tris: np.ndarray,
    K: np.ndarray,
    R_cw: np.ndarray,
    t_cw: np.ndarray,
    width: int,
    height: int,
    depth_tol_m: float = 0.045,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fast painter's-algorithm Z-buffer rasterizer yielding mask, depth image, and visible vertex mask."""
    uv, z = project_points_np(verts_w, K, R_cw, t_cw)
    tri_z = z[tris].mean(axis=1)
    order = np.argsort(-tri_z)

    mask = np.zeros((height, width), dtype=np.uint8)
    depth_img = np.full((height, width), 1e6, dtype=np.float32)

    uv_i = np.round(uv).astype(np.int32)
    for ti in order:
        pts = uv_i[tris[ti]]
        if pts[:, 0].max() < 0 or pts[:, 0].min() >= width or pts[:, 1].max() < 0 or pts[:, 1].min() >= height:
            continue
        cv2.fillConvexPoly(mask, pts, 255)
        cv2.fillConvexPoly(depth_img, pts, float(tri_z[ti]))

    px = np.clip(uv_i[:, 0], 0, width - 1)
    py = np.clip(uv_i[:, 1], 0, height - 1)
    in_bounds = (uv_i[:, 0] >= 2) & (uv_i[:, 0] < width - 2) & (uv_i[:, 1] >= 2) & (uv_i[:, 1] < height - 2)
    vis = in_bounds & (mask[py, px] > 0) & (z <= depth_img[py, px] + depth_tol_m)
    return mask, depth_img, vis, uv, z


def extract_shadow_stripped_silhouettes(
    frames_bgr: list[np.ndarray], f0_model_mask: np.ndarray
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
    """Learn floor cast-shadow color signature from Frame-0 exterior and strip cast shadows across all frames."""
    stack = np.stack(frames_bgr, axis=0).astype(np.float32)
    T = stack.shape[0]
    bg = np.percentile(stack, 85, axis=0)
    f0 = stack[0]
    ext_mask = cv2.dilate(f0_model_mask, np.ones((11, 11), np.uint8)) == 0

    lum_bg = bg.mean(axis=-1) + 1e-3
    lum_f0 = f0.mean(axis=-1)
    chroma_f0 = np.linalg.norm((f0 / (lum_f0[..., None] + 1.0)) - (bg / (lum_bg[..., None] + 1.0)), axis=-1)
    lum_ratio_f0 = lum_f0 / lum_bg

    shadow_px = ext_mask & (lum_ratio_f0 < 0.90)
    if int(np.sum(shadow_px)) > 50:
        shadow_chroma_p95 = float(np.percentile(chroma_f0[shadow_px], 95))
        shadow_lum_p05 = float(np.percentile(lum_ratio_f0[shadow_px], 5))
    else:
        shadow_chroma_p95 = 0.06
        shadow_lum_p05 = 0.50

    masks: list[np.ndarray] = []
    dt_outside: list[np.ndarray] = []
    dt_edge: list[np.ndarray] = []
    kernel3 = np.ones((3, 3), np.uint8)
    kernel5 = np.ones((5, 5), np.uint8)

    for t in range(T):
        img = stack[t]
        lum = img.mean(axis=-1)
        lum_ratio = lum / lum_bg
        chroma = np.linalg.norm((img / (lum[..., None] + 1.0)) - (bg / (lum_bg[..., None] + 1.0)), axis=-1)
        rgb_diff = np.linalg.norm(img - bg, axis=-1)

        is_shadow = (
            (chroma < max(shadow_chroma_p95 * 1.15, 0.055))
            & (lum_ratio > max(shadow_lum_p05 * 0.85, 0.35))
            & (lum_ratio < 0.96)
        )
        fg = ((rgb_diff > 14.0) & (~is_shadow)) | (lum_ratio < max(shadow_lum_p05 * 0.72, 0.28))

        m = fg.astype(np.uint8) * 255
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel5)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, kernel3)
        num_l, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        if num_l > 1:
            max_a = int(stats[1:, cv2.CC_STAT_AREA].max())
            clean_m = np.zeros_like(m)
            for li in range(1, num_l):
                if stats[li, cv2.CC_STAT_AREA] >= max(30, int(0.005 * max_a)):
                    clean_m[labels == li] = 255
            m = clean_m

        if t == 0:
            m = f0_model_mask.copy()

        masks.append(m)
        if np.any(m):
            dt_outside.append(cv2.distanceTransform((m == 0).astype(np.uint8), cv2.DIST_L2, 5).astype(np.float32))
        else:
            dt_outside.append(np.zeros(m.shape, dtype=np.float32))
        edges = cv2.Canny(m, 50, 150)
        if np.any(edges):
            dt_edge.append(cv2.distanceTransform((edges == 0).astype(np.uint8), cv2.DIST_L2, 5).astype(np.float32))
        else:
            dt_edge.append(np.zeros(m.shape, dtype=np.float32))

    return masks, np.stack(dt_outside, axis=0), np.stack(dt_edge, axis=0)


def select_uniform_visible_surface_anchors(
    u_verts: np.ndarray,
    u_bidx: np.ndarray,
    u_bw: np.ndarray,
    vis_mask: np.ndarray,
    uv0: np.ndarray,
    *,
    n_per_bone: int = 34,
    grid_px: float = 9.0,
    seed: int = 42,
) -> np.ndarray:
    """Select spatially stratified visible Frame-0 surface vertices uniformly across every visible bone."""
    del u_verts, u_bw
    vis_ids = np.where(vis_mask)[0]
    if len(vis_ids) == 0:
        return np.zeros((0,), dtype=np.int64)
    dom_b = u_bidx[vis_ids, 0]
    chosen: list[int] = []
    occupied: set[tuple[int, int]] = set()
    rng = np.random.default_rng(seed)

    for bi in np.unique(dom_b):
        b_cands = vis_ids[dom_b == bi].copy()
        rng.shuffle(b_cands)
        cnt = 0
        for vi in b_cands:
            gx = int(round(float(uv0[vi, 0]) / grid_px))
            gy = int(round(float(uv0[vi, 1]) / grid_px))
            if (gx, gy) in occupied:
                continue
            occupied.add((gx, gy))
            chosen.append(int(vi))
            cnt += 1
            if cnt >= n_per_bone:
                break

    return np.array(chosen, dtype=np.int64)


def extract_zero_train_tracks_and_flows(
    frames_bgr: list[np.ndarray], masks: list[np.ndarray], anchor_uv0: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract forward-backward verified pyramidal KLT tracks and dense DIS optical flow fields."""
    T = len(frames_bgr)
    H, W = frames_bgr[0].shape[:2]
    grays = [cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in frames_bgr]
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    dis.setFinestScale(0)

    N = len(anchor_uv0)
    tracks = np.zeros((T, N, 2), dtype=np.float32)
    confs = np.zeros((T, N), dtype=np.float32)
    if N > 0:
        tracks[0] = anchor_uv0.astype(np.float32)
        confs[0] = 1.0

    lk_params = dict(
        winSize=(21, 21),
        maxLevel=4,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
    )

    flows_fwd: list[np.ndarray] = []
    flow_valid: list[np.ndarray] = []
    active = np.ones(N, dtype=bool)
    cur_pts = anchor_uv0.astype(np.float32).reshape(-1, 1, 2) if N > 0 else np.zeros((0, 1, 2), dtype=np.float32)
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)

    for t in range(T - 1):
        g0, g1 = grays[t], grays[t + 1]
        f_fwd = dis.calc(g0, g1, None)
        f_bwd = dis.calc(g1, g0, None)

        map_x = np.clip(xs + f_fwd[..., 0], 0, W - 1)
        map_y = np.clip(ys + f_fwd[..., 1], 0, H - 1)
        bwd_at_fwd = cv2.remap(f_bwd, map_x, map_y, cv2.INTER_LINEAR)
        fb_err_dense = np.linalg.norm(f_fwd + bwd_at_fwd, axis=-1)
        m0 = masks[t] > 0
        m1_at_fwd = cv2.remap((masks[t + 1] > 0).astype(np.float32), map_x, map_y, cv2.INTER_NEAREST) > 0.5
        valid_dense = m0 & m1_at_fwd & (fb_err_dense < 1.8)
        flows_fwd.append(f_fwd.astype(np.float32))
        flow_valid.append(valid_dense.astype(np.float32))

        if N == 0:
            continue

        px0 = np.clip(np.round(cur_pts[:, 0, 0]).astype(np.int32), 0, W - 1)
        py0 = np.clip(np.round(cur_pts[:, 0, 1]).astype(np.int32), 0, H - 1)
        init_next = cur_pts.copy()
        init_next[:, 0, :] += f_fwd[py0, px0]

        nxt_pts, st_fwd, _ = cv2.calcOpticalFlowPyrLK(
            g0, g1, cur_pts, init_next, flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **lk_params
        )
        bwd_pts, st_bwd, _ = cv2.calcOpticalFlowPyrLK(g1, g0, nxt_pts, None, **lk_params)
        fb_err = np.linalg.norm(cur_pts[:, 0, :] - bwd_pts[:, 0, :], axis=-1)

        in_img = (
            (nxt_pts[:, 0, 0] >= 2) & (nxt_pts[:, 0, 0] < W - 2) & (nxt_pts[:, 0, 1] >= 2) & (nxt_pts[:, 0, 1] < H - 2)
        )
        nx_i = np.clip(np.round(nxt_pts[:, 0, 0]).astype(np.int32), 0, W - 1)
        ny_i = np.clip(np.round(nxt_pts[:, 0, 1]).astype(np.int32), 0, H - 1)
        in_sil = masks[t + 1][ny_i, nx_i] > 0

        dis_step = f_fwd[py0, px0]
        klt_step = nxt_pts[:, 0, :] - cur_pts[:, 0, :]
        agree_err = np.linalg.norm(klt_step - dis_step, axis=-1)

        ok = (
            active
            & (st_fwd.ravel() == 1)
            & (st_bwd.ravel() == 1)
            & in_img
            & in_sil
            & (fb_err < 2.0)
            & (agree_err < 3.5)
        )
        active = ok
        tracks[t + 1] = nxt_pts[:, 0, :]
        confs[t + 1] = np.where(ok, np.exp(-0.4 * fb_err) * (0.985 ** (t + 1)), 0.0)
        cur_pts = nxt_pts

    flows_arr = np.stack(flows_fwd, axis=0) if flows_fwd else np.zeros((0, H, W, 2), dtype=np.float32)
    fvalid_arr = np.stack(flow_valid, axis=0) if flow_valid else np.zeros((0, H, W), dtype=np.float32)
    return tracks, confs, flows_arr, fvalid_arr


def load_video_frames(video_or_dir: Path | str, max_frames: int | None = None) -> tuple[list[np.ndarray], float]:
    """Load BGR frames either from a decoded PNG frame directory or directly from an MP4/MOV video."""
    p = Path(video_or_dir)
    if p.is_dir():
        frame_files = sorted(list(p.glob("*.png")) + list(p.glob("*.jpg")))
        if max_frames is not None:
            frame_files = frame_files[:max_frames]
        frames = [cv2.imread(str(fp)) for fp in frame_files]
        if not frames or any(im is None for im in frames):
            raise RuntimeError(f"Failed to read image frames from {p}")
        return frames, 24.0

    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video file: {p}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
        if max_frames is not None and len(frames) >= max_frames:
            break
    cap.release()
    if not frames:
        raise RuntimeError(f"Video contained 0 readable frames: {p}")
    return frames, fps


def prepare_view_bundle(
    u_verts: np.ndarray,
    u_tris: np.ndarray,
    u_bidx: np.ndarray,
    u_bw: np.ndarray,
    camera: dict[str, Any],
    frames_bgr: list[np.ndarray],
    n_bones: int,
    *,
    device: torch.device,
    n_per_bone: int = 34,
    grid_px: float = 9.0,
    n_contour: int = 140,
) -> dict[str, Any]:
    """Precompute Z-buffer visibility, silhouettes, KLT tracks, DIS optical flow, and contour targets for one camera view."""
    K_np = np.asarray(camera["K"], dtype=np.float64)
    R_np = np.asarray(camera["R_cw"], dtype=np.float64)
    t_np = np.asarray(camera["t_cw"], dtype=np.float64)
    H, W = frames_bgr[0].shape[:2]
    T = len(frames_bgr)
    fps = float(camera.get("fps", 24.0))

    f0_mask, _, vis0, uv0, _ = rasterize_visibility_zbuf(u_verts, u_tris, K_np, R_np, t_np, W, H)
    masks, dt_out_np, _ = extract_shadow_stripped_silhouettes(frames_bgr, f0_mask)
    anchor_ids = select_uniform_visible_surface_anchors(
        u_verts, u_bidx, u_bw, vis0, uv0, n_per_bone=n_per_bone, grid_px=grid_px
    )
    tracks_np, confs_np, flows_np, fvalid_np = extract_zero_train_tracks_and_flows(
        frames_bgr, masks, uv0[anchor_ids] if len(anchor_ids) > 0 else np.zeros((0, 2), dtype=np.float32)
    )

    if len(anchor_ids) > 0:
        anc_dom = u_bidx[anchor_ids, 0]
        b_cnt = np.bincount(anc_dom, minlength=n_bones).astype(np.float32)
        anc_bal = 1.0 / np.maximum(b_cnt[anc_dom], 1.0)
        anc_bal /= max(float(anc_bal.mean()), 1e-6)
    else:
        anc_bal = np.zeros((0,), dtype=np.float32)

    c_list = []
    for t in range(T):
        cnts, _ = cv2.findContours(masks[t], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if cnts:
            ac = np.concatenate([c.reshape(-1, 2) for c in cnts], axis=0).astype(np.float32)
            idx = np.linspace(0, len(ac) - 1, n_contour).round().astype(np.int64)
            c_list.append(ac[idx])
        else:
            c_list.append(np.zeros((n_contour, 2), dtype=np.float32))

    return {
        "K_np": K_np,
        "R_np": R_np,
        "t_np": t_np,
        "W": W,
        "H": H,
        "T": T,
        "fps": fps,
        "anchor_ids": anchor_ids,
        "K": torch.tensor(K_np, dtype=torch.float32, device=device),
        "R": torch.tensor(R_np, dtype=torch.float32, device=device),
        "t": torch.tensor(t_np, dtype=torch.float32, device=device),
        "anc_verts": torch.tensor(u_verts[anchor_ids], dtype=torch.float32, device=device),
        "anc_bidx": torch.tensor(u_bidx[anchor_ids], dtype=torch.long, device=device),
        "anc_bw": torch.tensor(u_bw[anchor_ids], dtype=torch.float32, device=device),
        "anc_bal": torch.tensor(anc_bal, dtype=torch.float32, device=device),
        "tracks": torch.tensor(tracks_np, dtype=torch.float32, device=device),
        "confs": torch.tensor(confs_np, dtype=torch.float32, device=device)
        * torch.tensor(anc_bal, dtype=torch.float32, device=device).unsqueeze(0),
        "flows": torch.tensor(flows_np, dtype=torch.float32, device=device).permute(0, 3, 1, 2),
        "fvalid": torch.tensor(fvalid_np, dtype=torch.float32, device=device).unsqueeze(1),
        "dt_out": torch.tensor(dt_out_np, dtype=torch.float32, device=device).unsqueeze(1),
        "contours": torch.tensor(np.stack(c_list, axis=0), dtype=torch.float32, device=device),
        "masks": masks,
        "flow_vis": torch.ones((max(T - 1, 0), len(anchor_ids)), dtype=torch.float32, device=device),
    }


def solve_zero_train_video_to_motion(
    rig: DifferentiableRig,
    proxy_mesh_npz: Path | str | dict[str, np.ndarray],
    view_specs: list[dict[str, Any]],
    *,
    stage1_adam_steps: int = 220,
    stage2_adam_steps: int = 140,
    lbfgs_steps: int = 45,
    rerasterize_stride: int = 4,
    lbs_chunk_size: int | None = DEFAULT_LBS_CHUNK_SIZE,
    lbs_memory_budget_mb: float | None = DEFAULT_LBS_MEMORY_BUDGET_MB,
    out_motion_npz: Path | str | None = None,
    adaptive_budget: bool = False,
    physics_gate_thresholds: dict[str, float] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Unified single-view or multi-view Zero-Train Analysis-by-Synthesis 3D motion solver.

    Each element in `view_specs` must specify:
      - `camera`: dict or path to JSON with `K`, `R_cw`, `t_cw`, and optional `fps`.
      - `frames`: list of BGR np.ndarray OR path to video / frame directory (`video_path`).
    """
    t0 = time.perf_counter()
    rig.sync_contact_pads(verify_content=True)
    device = rig.device
    proxy = (
        load_npz_strict(proxy_mesh_npz, required_keys=("u_verts", "u_tris", "u_bidx", "u_bw"))
        if isinstance(proxy_mesh_npz, (Path, str))
        else proxy_mesh_npz
    )
    u_verts = np.asarray(proxy["u_verts"], dtype=np.float32)
    u_tris = np.asarray(proxy["u_tris"], dtype=np.int32)
    u_bidx = np.asarray(proxy["u_bidx"], dtype=np.int64)
    u_bw = np.asarray(proxy["u_bw"], dtype=np.float32)

    views = []
    for spec in view_specs:
        cam_raw = spec["camera"]
        cam = json.loads(Path(cam_raw).read_text(encoding="utf-8")) if isinstance(cam_raw, (Path, str)) else cam_raw
        if "frames" in spec and spec["frames"] is not None:
            frames_bgr = spec["frames"]
            fps_v = float(cam.get("fps", 24.0))
        else:
            frames_bgr, fps_v = load_video_frames(spec["video_path"])
        cam = {**cam, "fps": float(cam.get("fps", fps_v))}
        views.append(prepare_view_bundle(u_verts, u_tris, u_bidx, u_bw, cam, frames_bgr, rig.n_bones, device=device))
    if not views:
        raise ValueError("At least one calibrated view spec is required")

    t_prep = time.perf_counter() - t0
    T = min(vw["T"] for vw in views)
    fps = views[0]["fps"]

    rng = np.random.default_rng(123)
    sil_ids_list = []
    for bi in range(rig.n_bones):
        cb = np.where(u_bidx[:, 0] == bi)[0]
        if len(cb) > 0:
            sil_ids_list.append(rng.choice(cb, size=min(len(cb), 55), replace=False))
    sil_ids = np.concatenate(sil_ids_list) if sil_ids_list else np.arange(min(len(u_verts), 512))
    sil_v = torch.tensor(u_verts[sil_ids], dtype=torch.float32, device=device)
    sil_bi = torch.tensor(u_bidx[sil_ids], dtype=torch.long, device=device)
    sil_bw = torch.tensor(u_bw[sil_ids], dtype=torch.float32, device=device)

    t_opt0 = time.perf_counter()
    root_dyn = torch.zeros((max(T - 1, 1), 3), dtype=torch.float32, device=device, requires_grad=True)
    omega_dyn = torch.zeros((max(T - 1, 1), rig.n_bones, 3), dtype=torch.float32, device=device, requires_grad=True)
    z_r0 = torch.zeros((1, 3), dtype=torch.float32, device=device)
    z_o0 = torch.zeros((1, rig.n_bones, 3), dtype=torch.float32, device=device)

    # Hoist static rig & per-view sliced tensors outside build_loss().
    zero_scalar = torch.zeros((), dtype=torch.float32, device=device)
    has_col = len(rig.col_pairs) > 0
    col_p = rig.col_pairs[:, 0] if has_col else None
    col_q = rig.col_pairs[:, 1] if has_col else None
    col_min_dists_u0 = rig.col_min_dists.unsqueeze(0) if has_col else None
    hinge_mask = rig.is_hinge[1:]
    has_hinge = bool(hinge_mask.any().item())
    swing_max_child = rig.swing_max[1:].unsqueeze(0)
    twist_hi = rig.twist_lim[1:, 1].unsqueeze(0)
    twist_lo = rig.twist_lim[1:, 0].unsqueeze(0)

    view_cache: list[dict[str, Any]] = []
    for vw in views:
        has_anc = len(vw["anchor_ids"]) > 0 and T > 1
        c_sub = vw["confs"][1:T] if has_anc else None
        fg_after_f0 = sum(int((m > 0).sum()) for m in vw["masks"][1:T])
        view_cache.append(
            {
                "vw": vw,
                "W": vw["W"],
                "H": vw["H"],
                "K": vw["K"],
                "R": vw["R"],
                "t": vw["t"],
                "has_anc": has_anc,
                "fg_after_f0": fg_after_f0,
                "anc_verts": vw["anc_verts"],
                "anc_bidx": vw["anc_bidx"],
                "anc_bw": vw["anc_bw"],
                "tracks_sub": vw["tracks"][1:T] if has_anc else None,
                "c_sub": c_sub,
                "c_sub_denom": torch.clamp(c_sub.sum(), min=1.0) if c_sub is not None else None,
                "flows_sub": vw["flows"][: T - 1] if has_anc else None,
                "fvalid_sub": vw["fvalid"][: T - 1] if has_anc else None,
                "flow_vis_bal": (vw["flow_vis"][: T - 1] * vw["anc_bal"].unsqueeze(0)) if has_anc else None,
                "dt_out_sub": vw["dt_out"][1:T] if T > 1 else None,
                "contours_sub": vw["contours"][1:T:2] if T > 2 else None,
            }
        )

    def _refresh_view_flow_vis_cache() -> None:
        for vc in view_cache:
            if vc["has_anc"]:
                vw = vc["vw"]
                vc["flow_vis_bal"] = vw["flow_vis"][: T - 1] * vw["anc_bal"].unsqueeze(0)

    uvt: torch.Tensor | None = None
    ubit: torch.Tensor | None = None
    ubwt: torch.Tensor | None = None

    def _ensure_proxy_tensors() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        nonlocal uvt, ubit, ubwt
        if uvt is None:
            uvt = torch.tensor(u_verts, dtype=torch.float32, device=device)
        if ubit is None:
            ubit = torch.tensor(u_bidx, dtype=torch.long, device=device)
        if ubwt is None:
            ubwt = torch.tensor(u_bw, dtype=torch.float32, device=device)
        return uvt, ubit, ubwt

    min_iou_thresh = float(
        physics_gate_thresholds.get("min_silhouette_iou", DEFAULT_TRACK_B_MIN_SILHOUETTE_IOU)
        if physics_gate_thresholds
        else DEFAULT_TRACK_B_MIN_SILHOUETTE_IOU
    )
    max_flow_epe_thresh = float(
        physics_gate_thresholds.get("max_flow_epe_px", DEFAULT_TRACK_B_MAX_FLOW_EPE_PX)
        if physics_gate_thresholds
        else DEFAULT_TRACK_B_MAX_FLOW_EPE_PX
    )
    iou_check_frames_sparse = list(range(1, T, max(1, T // 8))) if T > 1 else []
    iou_check_frames_full = list(range(1, T)) if T > 1 else []
    iou_report_frames = list(range(1, T, max(1, T // 16))) if T > 1 else []
    all_views_have_fg = bool(view_cache) and all(vc["fg_after_f0"] > 0 for vc in view_cache)
    final_view0_frame_ious: dict[int, float] | None = None

    def _compute_multiview_silhouette_iou(
        wR_cur: torch.Tensor,
        wt_cur: torch.Tensor,
        *,
        full_check: bool = False,
    ) -> tuple[float | None, list[float], list[dict[int, float]]]:
        eval_frames = iou_check_frames_full if full_check else iou_check_frames_sparse
        if not eval_frames:
            return None, [], [{} for _ in views]
        uvt_t, ubit_t, ubwt_t = _ensure_proxy_tensors()
        per_view_frame_ious: list[dict[int, float]] = [{} for _ in views]
        with torch.no_grad():
            for chunk_frames, pu_batch_np in _iter_chunked_lbs_numpy(
                rig,
                wR_cur,
                wt_cur,
                eval_frames,
                uvt_t,
                ubit_t,
                ubwt_t,
                lbs_chunk_size=lbs_chunk_size,
                lbs_memory_budget_mb=lbs_memory_budget_mb,
            ):
                for local_i, t in enumerate(chunk_frames):
                    pu = pu_batch_np[local_i]
                    for vi, vw in enumerate(views):
                        pm, _, _, _, _ = rasterize_visibility_zbuf(
                            pu, u_tris, vw["K_np"], vw["R_np"], vw["t_np"], vw["W"], vw["H"]
                        )
                        inter = float(np.logical_and(pm > 0, vw["masks"][t] > 0).sum())
                        union = max(float(np.logical_or(pm > 0, vw["masks"][t] > 0).sum()), 1.0)
                        per_view_frame_ious[vi][int(t)] = inter / union
        view_means: list[float] = []
        for fdict in per_view_frame_ious:
            if not fdict:
                view_means.append(0.0)
                continue
            mean_eval = float(np.mean([fdict[t] for t in eval_frames]))
            if full_check and iou_report_frames:
                mean_report = float(np.mean([fdict[t] for t in iou_report_frames]))
                view_means.append(min(mean_eval, mean_report))
            else:
                view_means.append(mean_eval)
        return (min(view_means) if view_means else None), view_means, per_view_frame_ious

    last_evidence: dict[str, Any] = {"passed": False}

    def build_loss(
        stage_scale: float = 1.0,
        *,
        collect_evidence: bool = False,
        check_visual_iou: bool = False,
        full_visual_check: bool = False,
    ) -> torch.Tensor:
        nonlocal last_evidence, final_view0_frame_ious
        rp = torch.cat([z_r0, root_dyn[: T - 1]], dim=0)
        jo = torch.cat([z_o0, omega_dyn[: T - 1]], dim=0)
        wR, wt, wtail = rig.fk(rp, jo)
        # Share per-bone skinning matrices (S_R, S_t) across silhouette, per-view anchors, pads, and floor guard.
        S_R, S_t = rig.compute_skinning_matrices(wR, wt)
        sil_w = rig.lbs_transform_from_skinning(S_R, S_t, sil_v, sil_bi, sil_bw)

        loss_vis = zero_scalar
        flow_epe_by_view: list[float] = []
        valid_flow_by_view: list[float] = []
        for vc in view_cache:
            W, H = vc["W"], vc["H"]
            if vc["has_anc"]:
                anc_w = rig.lbs_transform_from_skinning(S_R, S_t, vc["anc_verts"], vc["anc_bidx"], vc["anc_bw"])
                anc_uv, _ = project_points_torch(anc_w, vc["K"], vc["R"], vc["t"])

                err2 = (anc_uv[1:T] - vc["tracks_sub"]).pow(2).sum(dim=-1)
                l_trk = (vc["c_sub"] * (36.0 * torch.log1p(err2 / 36.0))).sum() / vc["c_sub_denom"]

                uv_c, uv_n = anc_uv[: T - 1], anc_uv[1:T]
                uv_c_det = uv_c.detach()
                obs_f = sample_2d_field(vc["flows_sub"], uv_c_det, W, H)
                obs_v = sample_2d_field(vc["fvalid_sub"], uv_c_det, W, H).squeeze(-1) * vc["flow_vis_bal"]
                ferr2 = ((uv_n - uv_c) - obs_f).pow(2).sum(dim=-1)
                obs_v_sum = obs_v.sum()
                l_flw = (obs_v * (12.0 * torch.log1p(ferr2 / 12.0))).sum() / torch.clamp(obs_v_sum, min=1.0)
                if collect_evidence:
                    with torch.no_grad():
                        vs_val = float(obs_v_sum.item())
                        valid_flow_by_view.append(vs_val)
                        if vs_val > 1e-6:
                            epe_px = float((torch.sqrt(ferr2 + 1e-12) * obs_v).sum().item() / vs_val)
                            flow_epe_by_view.append(epe_px)
            else:
                l_trk = zero_scalar
                l_flw = zero_scalar
                if collect_evidence:
                    valid_flow_by_view.append(0.0)

            sil_uv, _ = project_points_torch(sil_w, vc["K"], vc["R"], vc["t"])
            l_sf = (
                sample_2d_field(vc["dt_out_sub"], sil_uv[1:T], W, H).squeeze(-1).pow(2).mean() if T > 1 else zero_scalar
            )
            if T > 2:
                dmat2 = torch.cdist(vc["contours_sub"], sil_uv[1:T:2], p=2.0).pow(2)
                l_sb = (2500.0 * torch.log1p(dmat2.min(dim=-1).values / 2500.0)).mean()
            else:
                l_sb = zero_scalar
            loss_vis = loss_vis + (5.5 * l_trk + 8.0 * stage_scale * l_flw + 0.55 * l_sf + 0.45 * l_sb)

        if T >= 4:
            rv = rp[1:] - rp[:-1]
            ra = rv[1:] - rv[:-1]
            rj = ra[1:] - ra[:-1]
            qv = jo[1:] - jo[:-1]
            qa = qv[1:] - qv[:-1]
            qj = qa[1:] - qa[:-1]
            loss_smooth = (
                1.0 * (rv.pow(2).mean() + qv.pow(2).mean())
                + 16.0 * (ra.pow(2).mean() + qa.pow(2).mean())
                + 35.0 * (rj.pow(2).mean() + qj.pow(2).mean())
            )
        elif T >= 2:
            rv = rp[1:] - rp[:-1]
            qv = jo[1:] - jo[:-1]
            loss_smooth = 1.0 * (rv.pow(2).mean() + qv.pow(2).mean())
        else:
            loss_smooth = zero_scalar

        sw, tw, sw_xz = swing_twist_angles_y(jo[1:, 1:])
        sw_ex = F.relu(sw - swing_max_child)
        tw_ex = F.relu(tw - twist_hi) + F.relu(twist_lo - tw)
        loss_anat = (
            600.0 * (sw_ex.pow(2).sum(dim=-1).mean() + tw_ex.pow(2).sum(dim=-1).mean())
            + 0.5 * tw.pow(2).mean()
            + 0.04 * jo[1:, 1:].pow(2).mean()
        )
        if has_hinge:
            loss_anat = loss_anat + 100.0 * sw_xz[:, hinge_mask, 1].pow(2).sum(dim=-1).mean()

        fg = (
            rig.lbs_transform_from_skinning(S_R, S_t, rig.fg_verts, rig.fg_bidx, rig.fg_bw)
            if rig.has_lbs_floor_guard
            else None
        )
        pen_floor = F.relu(rig.z_floor - wt[1:, 1:, 2]).pow(2).sum(dim=-1).mean()
        if fg is not None and fg.shape[1] > 0:
            pen_floor = pen_floor + F.relu(rig.z_floor - fg[1:, :, 2]).pow(2).sum(dim=-1).mean()
        if has_col and col_p is not None and col_q is not None and col_min_dists_u0 is not None:
            dists = batch_segment_distance(wt[1:, col_p], wtail[1:, col_p], wt[1:, col_q], wtail[1:, col_q])
            pen_col_t = F.relu(col_min_dists_u0 - dists)
            pen_col = pen_col_t.pow(2).sum(dim=-1).mean()
        else:
            pen_col_t = None
            pen_col = zero_scalar

        if collect_evidence:
            with torch.no_grad():
                # Full-frame (including frame 0), full-rig (bone heads, tails, ALL contact pads, floor guard) physics check.
                pads_all_packed, fg_all = rig.eval_contact_pads_and_floor_guard(wR, wt, skinning=(S_R, S_t))
                z_candidates: list[float] = []
                if wt.shape[1] > 1:
                    z_candidates.append(float(wt[:, 1:, 2].min().item()))
                    z_candidates.append(float(wtail[:, 1:, 2].min().item()))
                elif wt.shape[1] == 1:
                    z_candidates.append(float(wt[:, 0, 2].min().item()))
                    z_candidates.append(float(wtail[:, 0, 2].min().item()))
                if (
                    pads_all_packed is not None
                    and rig._pad_valid_row is not None
                    and bool(rig._pad_valid_row.any().item())
                ):
                    z_candidates.append(float(pads_all_packed[:, rig._pad_valid_row, :, 2].min().item()))
                if fg_all is not None and fg_all.numel() > 0:
                    z_candidates.append(float(fg_all[..., 2].min().item()))
                min_z = min(z_candidates) if z_candidates else rig.z_floor
                max_floor_pen_mm = max(0.0, (rig.z_floor - min_z) * 1000.0)

                if has_col and col_p is not None and col_q is not None and col_min_dists_u0 is not None:
                    dists_all = batch_segment_distance(wt[:, col_p], wtail[:, col_p], wt[:, col_q], wtail[:, col_q])
                    pen_col_all = F.relu(col_min_dists_u0 - dists_all)
                    max_col_mm = float(pen_col_all.max().item() * 1000.0) if pen_col_all.numel() > 0 else 0.0
                else:
                    max_col_mm = 0.0

                sw_all, tw_all, _ = swing_twist_angles_y(jo[:, 1:])
                sw_ex_all = F.relu(sw_all - swing_max_child)
                tw_ex_all = F.relu(tw_all - twist_hi) + F.relu(twist_lo - tw_all)
                if sw_ex_all.numel() > 0:
                    max_anat_deg = float(max(sw_ex_all.max().item(), tw_ex_all.max().item()) * 180.0 / math.pi)
                else:
                    max_anat_deg = 0.0

                phys_ok, ev = evaluate_physics_evidence(
                    max_floor_pen_mm=max_floor_pen_mm,
                    max_self_collision_mm=max_col_mm,
                    max_anat_limit_viol_deg=max_anat_deg,
                    thresholds=physics_gate_thresholds,
                )

                # Visual residual gate: require post-frame-0 foreground coverage, per-view valid flow EPE, and multi-view Silhouette IoU.
                final_view0_frame_ious = None
                max_epe_px: float | None = max(flow_epe_by_view) if flow_epe_by_view else None
                all_views_have_valid_flow = (
                    bool(valid_flow_by_view)
                    and len(valid_flow_by_view) == len(view_cache)
                    and all(v > 1e-6 for v in valid_flow_by_view)
                )
                visual_cov_ok = bool(all_views_have_fg) and (all_views_have_valid_flow or T <= 1)
                flow_epe_ok = (
                    (
                        len(flow_epe_by_view) == len(view_cache)
                        and max_epe_px is not None
                        and math.isfinite(max_epe_px)
                        and max_epe_px <= max_flow_epe_thresh
                    )
                    if all_views_have_valid_flow
                    else (T <= 1)
                )

                min_view_iou: float | None = None
                view_ious: list[float] = []
                eval_frames_count = 0
                if check_visual_iou and phys_ok and visual_cov_ok and flow_epe_ok:
                    min_view_iou, view_ious, per_view_frame_ious = _compute_multiview_silhouette_iou(
                        wR, wt, full_check=full_visual_check
                    )
                    eval_frames_count = len(iou_check_frames_full if full_visual_check else iou_check_frames_sparse)
                    if full_visual_check and per_view_frame_ious:
                        final_view0_frame_ious = per_view_frame_ious[0]
                iou_ok = (
                    (min_view_iou is not None and math.isfinite(min_view_iou) and min_view_iou >= min_iou_thresh)
                    if check_visual_iou
                    else False
                )

                ev["checks"]["visual_coverage"] = bool(visual_cov_ok)
                ev["checks"]["flow_epe"] = bool(flow_epe_ok)
                ev["checks"]["silhouette_iou"] = bool(iou_ok)
                ev["passed"] = bool(phys_ok and visual_cov_ok and flow_epe_ok and iou_ok)
                ev["max_flow_epe_px"] = round(float(max_epe_px), 4) if max_epe_px is not None else None
                ev["valid_flow_views"] = int(sum(1 for v in valid_flow_by_view if v > 1e-6))
                ev["total_views"] = int(len(view_cache))
                ev["iou_frames_evaluated"] = int(eval_frames_count)
                ev["min_view_silhouette_iou"] = round(float(min_view_iou), 4) if min_view_iou is not None else None
                ev["per_view_silhouette_iou"] = [round(v, 4) for v in view_ious]
                ev["thresholds"] = {
                    **ev["thresholds"],
                    "min_silhouette_iou": min_iou_thresh,
                    "max_flow_epe_px": max_flow_epe_thresh,
                }
                last_evidence = ev

        return loss_vis + loss_smooth + loss_anat + 3000.0 * pen_floor + 2500.0 * pen_col

    s1_ctrl = AdaptiveConvergenceController(
        enabled=adaptive_budget and T > 1,
        total_steps=stage1_adam_steps,
        min_steps=max(35, int(round(0.35 * stage1_adam_steps))),
        check_interval=10,
        rel_tol=0.025,
        abs_tol=2.0e-3,
        patience=2,
    )
    stage1_steps_run = 0
    if T > 1 and stage1_adam_steps > 0:
        opt = torch.optim.Adam([root_dyn, omega_dyn], lr=0.030)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=stage1_adam_steps, eta_min=0.002)
        for step_idx in range(stage1_adam_steps):
            check_now = s1_ctrl.should_check(step_idx)
            opt.zero_grad()
            loss = build_loss(1.0, collect_evidence=False)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([root_dyn, omega_dyn], 4.0)
            opt.step()
            sched.step()
            stage1_steps_run = step_idx + 1
            if check_now:
                with torch.no_grad():
                    post_loss = float(build_loss(1.0, collect_evidence=True, check_visual_iou=True).item())
                if s1_ctrl.observe(step_idx, post_loss, bool(last_evidence.get("passed", False)), last_evidence):
                    break

    rerasterize_stats: dict[str, Any] = {
        "effective_views": sum(1 for vw in views if len(vw["anchor_ids"]) > 0),
        "skipped_zero_anchor_views": sum(1 for vw in views if len(vw["anchor_ids"]) == 0),
        "sampled_frames": 0,
        "rerasterize_stride": max(1, int(rerasterize_stride)),
        "lbs_batch_calls": 0,
        "lbs_frames_evaluated": 0,
        "host_conversions": 0,
        "rasterize_calls": 0,
        "oom_fallbacks": 0,
        "device_type": str(device.type),
        "host_transfer_mode": "cpu_array_view" if device.type == "cpu" else "device_to_host_copy",
    }

    s2_ctrl = AdaptiveConvergenceController(
        enabled=adaptive_budget and T > 1,
        total_steps=stage2_adam_steps,
        min_steps=max(30, int(round(0.35 * stage2_adam_steps))),
        check_interval=10,
        rel_tol=0.02 if lbfgs_steps > 0 else 0.01,
        abs_tol=2.0e-3 if lbfgs_steps > 0 else 5.0e-4,
        patience=2,
    )
    stage2_steps_run = 0
    if T > 1 and stage2_adam_steps > 0:
        with torch.no_grad():
            rp_m = torch.cat([z_r0, root_dyn[: T - 1]], dim=0)
            jo_m = torch.cat([z_o0, omega_dyn[: T - 1]], dim=0)
            wR_m, wt_m, _ = rig.fk(rp_m, jo_m)
            if any(len(vw["anchor_ids"]) > 0 for vw in views):
                _ensure_proxy_tensors()
            rerasterize_stats = recompute_multiview_flow_visibility(
                rig,
                wR_m,
                wt_m,
                views,
                u_verts,
                u_tris,
                u_bidx,
                u_bw,
                num_frames=T,
                rerasterize_stride=rerasterize_stride,
                lbs_chunk_size=lbs_chunk_size,
                lbs_memory_budget_mb=lbs_memory_budget_mb,
                uvt=uvt,
                ubit=ubit,
                ubwt=ubwt,
            )
        _refresh_view_flow_vis_cache()

        opt2 = torch.optim.Adam([root_dyn, omega_dyn], lr=0.015)
        sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=stage2_adam_steps, eta_min=0.001)
        for step_idx in range(stage2_adam_steps):
            check_now = s2_ctrl.should_check(step_idx)
            opt2.zero_grad()
            loss = build_loss(1.6, collect_evidence=False)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([root_dyn, omega_dyn], 3.0)
            opt2.step()
            sched2.step()
            stage2_steps_run = step_idx + 1
            if check_now:
                with torch.no_grad():
                    post_loss = float(build_loss(1.6, collect_evidence=True, check_visual_iou=True).item())
                if s2_ctrl.observe(step_idx, post_loss, bool(last_evidence.get("passed", False)), last_evidence):
                    break

    def _run_lbfgs_full(max_iters: int) -> None:
        nonlocal lbfgs_evals_run
        lbfgs_full = torch.optim.LBFGS([root_dyn, omega_dyn], lr=0.8, max_iter=max_iters, line_search_fn="strong_wolfe")

        def closure_full() -> torch.Tensor:
            nonlocal lbfgs_evals_run
            lbfgs_full.zero_grad()
            loss = build_loss(1.6)
            loss.backward()
            lbfgs_evals_run += 1
            return loss

        lbfgs_full.step(closure_full)

    lbfgs_evals_run = 0
    lbfgs_early_stopped = False
    lbfgs_iters_done = 0
    if T > 1 and lbfgs_steps > 0:
        if not adaptive_budget or not s2_ctrl.converged or lbfgs_steps < 20:
            _run_lbfgs_full(lbfgs_steps)
            lbfgs_iters_done = lbfgs_steps
        else:
            chunk_iter = 10
            lbfgs = torch.optim.LBFGS([root_dyn, omega_dyn], lr=0.8, max_iter=chunk_iter, line_search_fn="strong_wolfe")

            def closure_chunk() -> torch.Tensor:
                nonlocal lbfgs_evals_run
                lbfgs.zero_grad()
                loss = build_loss(1.6)
                loss.backward()
                lbfgs_evals_run += 1
                return loss

            with torch.no_grad():
                prev_lbfgs_loss = float(build_loss(1.6, collect_evidence=True, check_visual_iou=True).item())
            while lbfgs_iters_done < lbfgs_steps:
                rem = lbfgs_steps - lbfgs_iters_done
                step_chunk = min(chunk_iter, rem)
                lbfgs.param_groups[0]["max_iter"] = step_chunk
                lbfgs.step(closure_chunk)
                lbfgs_iters_done += step_chunk
                with torch.no_grad():
                    cur_lbfgs_loss = float(build_loss(1.6, collect_evidence=True, check_visual_iou=True).item())
                abs_imp = prev_lbfgs_loss - cur_lbfgs_loss
                rel_imp = abs_imp / max(abs(prev_lbfgs_loss), 1e-6)
                prev_lbfgs_loss = cur_lbfgs_loss
                if (
                    bool(last_evidence.get("passed", False))
                    and math.isfinite(cur_lbfgs_loss)
                    and (rel_imp < 0.01 or abs_imp < 5.0e-4)
                ):
                    lbfgs_early_stopped = lbfgs_iters_done < lbfgs_steps
                    break

    # Final post-optimization verification & hard invariant: never return early-stopped if full-frame evidence fails!
    fallback_extra_adam_steps = 0
    if T > 1:
        with torch.no_grad():
            build_loss(1.6, collect_evidence=True, check_visual_iou=True, full_visual_check=True)
        any_early = s1_ctrl.early_stopped or s2_ctrl.early_stopped or lbfgs_early_stopped
        if adaptive_budget and any_early and not bool(last_evidence.get("passed", False)):
            rem_adam = (stage1_adam_steps - stage1_steps_run) + (stage2_adam_steps - stage2_steps_run)
            if rem_adam > 0:
                opt_rem = torch.optim.Adam([root_dyn, omega_dyn], lr=0.012)
                sched_rem = torch.optim.lr_scheduler.CosineAnnealingLR(opt_rem, T_max=max(1, rem_adam), eta_min=0.001)
                for _ in range(rem_adam):
                    opt_rem.zero_grad()
                    loss = build_loss(1.6, collect_evidence=False)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_([root_dyn, omega_dyn], 3.0)
                    opt_rem.step()
                    sched_rem.step()
                    fallback_extra_adam_steps += 1
            rem_lbfgs = lbfgs_steps - lbfgs_iters_done
            if rem_lbfgs > 0:
                _run_lbfgs_full(rem_lbfgs)
                lbfgs_iters_done += rem_lbfgs
            s1_ctrl.early_stopped = False
            s2_ctrl.early_stopped = False
            lbfgs_early_stopped = False
            with torch.no_grad():
                build_loss(1.6, collect_evidence=True, check_visual_iou=True, full_visual_check=True)

    t_opt = time.perf_counter() - t_opt0
    t_total = time.perf_counter() - t0

    with torch.no_grad():
        pred_root = torch.cat([z_r0, root_dyn[: T - 1]], dim=0) if T > 1 else z_r0.clone()
        pred_omega = torch.cat([z_o0, omega_dyn[: T - 1]], dim=0) if T > 1 else z_o0.clone()
        pred_wR, pred_wt, _ = rig.fk(pred_root, pred_omega)

    # Silhouette IoU check on View 0 (reusing full-frame final verification when available)
    ious: list[float] = []
    vw0 = views[0]
    iou_frames = iou_report_frames
    if iou_frames:
        if final_view0_frame_ious is not None and all(int(t) in final_view0_frame_ious for t in iou_frames):
            ious = [final_view0_frame_ious[int(t)] for t in iou_frames]
        else:
            _ensure_proxy_tensors()
            with torch.no_grad():
                for chunk_frames, pu_batch_np in _iter_chunked_lbs_numpy(
                    rig,
                    pred_wR,
                    pred_wt,
                    iou_frames,
                    uvt,  # type: ignore[arg-type]
                    ubit,  # type: ignore[arg-type]
                    ubwt,  # type: ignore[arg-type]
                    lbs_chunk_size=lbs_chunk_size,
                    lbs_memory_budget_mb=lbs_memory_budget_mb,
                ):
                    for local_i, t in enumerate(chunk_frames):
                        pm, _, _, _, _ = rasterize_visibility_zbuf(
                            pu_batch_np[local_i], u_tris, vw0["K_np"], vw0["R_np"], vw0["t_np"], vw0["W"], vw0["H"]
                        )
                        inter = float(np.logical_and(pm > 0, vw0["masks"][t] > 0).sum())
                        union = max(float(np.logical_or(pm > 0, vw0["masks"][t] > 0).sum()), 1.0)
                        ious.append(inter / union)

    # Infer physically grounded contact probabilities from predicted FK/LBS pad height + XY velocity
    inferred_contacts = np.zeros((T, len(rig.contact_names)), dtype=np.float32)
    contact_inference_mode = "none"
    if len(rig.contact_names) > 0 and T >= 1:
        with torch.no_grad():
            pads_w = rig.contact_pad_world_points(pred_wR, pred_wt)
        dt = 1.0 / max(float(fps), 1e-3)
        z_tol = max(0.030, 0.025 * float(rig.height))
        v_tol = max(0.25, 0.18 * float(rig.height))
        for ci, pw in enumerate(pads_w):
            if pw.shape[1] == 0:
                continue
            min_z = pw[..., 2].min(dim=-1).values.cpu().numpy() - float(rig.z_floor)
            cxy = pw[..., :2].mean(dim=1).cpu().numpy()
            spd = np.zeros(T, dtype=np.float32)
            if T > 1:
                d = np.linalg.norm(cxy[1:] - cxy[:-1], axis=-1) / dt
                spd[:-1] = d
                spd[-1] = d[-1]
            raw_st = (min_z <= z_tol) & (spd <= v_tol)
            # Remove isolated 1-frame contact flickers
            if T >= 3:
                cleaned = raw_st.copy()
                for t_i in range(1, T - 1):
                    if raw_st[t_i] and not raw_st[t_i - 1] and not raw_st[t_i + 1]:
                        cleaned[t_i] = False
                raw_st = cleaned
            inferred_contacts[:, ci] = raw_st.astype(np.float32)
        contact_inference_mode = "predicted_pad_height_velocity"

    if out_motion_npz is not None:
        export_hemisphere_continuous_motion_npz(
            out_motion_npz,
            rig.bone_names,
            pred_root,
            pred_omega,
            fps=float(fps),
            is_loop=False,
            root_motion_stride=None,
            contacts=inferred_contacts if len(rig.contact_names) > 0 else None,
            pad_names=rig.contact_names if len(rig.contact_names) > 0 else None,
        )

    report = {
        "method": "monster_vnext_zero_train_analysis_by_synthesis",
        "synthetic_training_frames": 0,
        "training_epochs": 0,
        "views_used": len(views),
        "frames": int(T),
        "fps": float(fps),
        "contact_inference_mode": contact_inference_mode,
        "inferred_stance_samples": int(inferred_contacts.sum()),
        "visual_prep_sec": round(t_prep, 3),
        "optimization_sec": round(t_opt, 3),
        "total_elapsed_sec": round(t_total, 3),
        "mean_silhouette_iou_view0": round(float(np.mean(ious)) if ious else 1.0, 4),
        "rerasterize_stats": rerasterize_stats,
        "solver_budget": {
            "execution_mode": "adaptive" if adaptive_budget else "fixed",
            "fk_mode": "layered" if rig.use_layered_fk else "serial",
            "n_bones": rig.n_bones,
            "n_fk_layers": rig.n_fk_layers,
            "adaptive_budget": bool(adaptive_budget),
            "stage1_steps_budget": int(stage1_adam_steps),
            "stage1_steps_executed": int(stage1_steps_run),
            "stage1_early_stopped": bool(s1_ctrl.early_stopped),
            "stage2_steps_budget": int(stage2_adam_steps),
            "stage2_steps_executed": int(stage2_steps_run),
            "stage2_early_stopped": bool(s2_ctrl.early_stopped),
            "fallback_extra_adam_steps": int(fallback_extra_adam_steps),
            "total_adam_steps_budget": int(stage1_adam_steps + stage2_adam_steps),
            "total_adam_steps_executed": int(stage1_steps_run + stage2_steps_run + fallback_extra_adam_steps),
            "lbfgs_steps_budget": int(lbfgs_steps),
            "lbfgs_evals_executed": int(lbfgs_evals_run),
            "lbfgs_early_stopped": bool(lbfgs_early_stopped),
            "fallback_to_full_budget": bool(
                adaptive_budget and not s1_ctrl.early_stopped and not s2_ctrl.early_stopped and not lbfgs_early_stopped
            ),
            "physics_evidence": dict(last_evidence),
        },
    }
    return pred_root.detach(), pred_omega.detach(), report
