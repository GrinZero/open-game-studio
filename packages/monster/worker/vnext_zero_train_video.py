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
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from vnext_motion_solver import (
    DifferentiableRig,
    axis_angle_to_quat,
    batch_segment_distance,
    export_hemisphere_continuous_motion_npz,
    load_npz_strict,
    swing_twist_angles_y,
)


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
        dt_outside.append(cv2.distanceTransform((m == 0).astype(np.uint8), cv2.DIST_L2, 5).astype(np.float32))
        edges = cv2.Canny(m, 50, 150)
        dt_edge.append(cv2.distanceTransform((edges == 0).astype(np.uint8), cv2.DIST_L2, 5).astype(np.float32))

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
            (nxt_pts[:, 0, 0] >= 2) & (nxt_pts[:, 0, 0] < W - 2)
            & (nxt_pts[:, 0, 1] >= 2) & (nxt_pts[:, 0, 1] < H - 2)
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
    out_motion_npz: Path | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Unified single-view or multi-view Zero-Train Analysis-by-Synthesis 3D motion solver.

    Each element in `view_specs` must specify:
      - `camera`: dict or path to JSON with `K`, `R_cw`, `t_cw`, and optional `fps`.
      - `frames`: list of BGR np.ndarray OR path to video / frame directory (`video_path`).
    """
    t0 = time.perf_counter()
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
        views.append(
            prepare_view_bundle(u_verts, u_tris, u_bidx, u_bw, cam, frames_bgr, rig.n_bones, device=device)
        )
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
    col_p = rig.col_pairs[:, 0] if len(rig.col_pairs) > 0 else None
    col_q = rig.col_pairs[:, 1] if len(rig.col_pairs) > 0 else None
    hinge_mask = rig.is_hinge[1:]

    def build_loss(stage_scale: float = 1.0) -> torch.Tensor:
        rp = torch.cat([z_r0, root_dyn[: T - 1]], dim=0)
        jo = torch.cat([z_o0, omega_dyn[: T - 1]], dim=0)
        wR, wt, wtail = rig.fk(rp, jo)
        sil_w = rig.lbs_transform(wR, wt, sil_v, sil_bi, sil_bw)

        loss_vis = torch.tensor(0.0, device=device)
        for vw in views:
            W, H = vw["W"], vw["H"]
            if len(vw["anchor_ids"]) > 0 and T > 1:
                anc_w = rig.lbs_transform(wR, wt, vw["anc_verts"], vw["anc_bidx"], vw["anc_bw"])
                anc_uv, _ = project_points_torch(anc_w, vw["K"], vw["R"], vw["t"])

                err2 = (anc_uv[1:T] - vw["tracks"][1:T]).pow(2).sum(dim=-1)
                c_sub = vw["confs"][1:T]
                l_trk = (c_sub * (36.0 * torch.log1p(err2 / 36.0))).sum() / torch.clamp(c_sub.sum(), min=1.0)

                uv_c, uv_n = anc_uv[: T - 1], anc_uv[1:T]
                obs_f = sample_2d_field(vw["flows"][: T - 1], uv_c.detach(), W, H)
                obs_v = (
                    sample_2d_field(vw["fvalid"][: T - 1], uv_c.detach(), W, H).squeeze(-1)
                    * vw["flow_vis"][: T - 1]
                    * vw["anc_bal"].unsqueeze(0)
                )
                ferr2 = ((uv_n - uv_c) - obs_f).pow(2).sum(dim=-1)
                l_flw = (obs_v * (12.0 * torch.log1p(ferr2 / 12.0))).sum() / torch.clamp(obs_v.sum(), min=1.0)
            else:
                l_trk = torch.tensor(0.0, device=device)
                l_flw = torch.tensor(0.0, device=device)

            sil_uv, _ = project_points_torch(sil_w, vw["K"], vw["R"], vw["t"])
            l_sf = sample_2d_field(vw["dt_out"][1:T], sil_uv[1:T], W, H).squeeze(-1).pow(2).mean() if T > 1 else torch.tensor(0.0, device=device)
            if T > 2:
                dmat2 = torch.cdist(vw["contours"][1:T:2], sil_uv[1:T:2], p=2.0).pow(2)
                l_sb = (2500.0 * torch.log1p(dmat2.min(dim=-1).values / 2500.0)).mean()
            else:
                l_sb = torch.tensor(0.0, device=device)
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
            loss_smooth = torch.tensor(0.0, device=device)

        sw, tw, sw_xz = swing_twist_angles_y(jo[1:, 1:])
        sw_ex = F.relu(sw - rig.swing_max[1:].unsqueeze(0))
        tw_ex = F.relu(tw - rig.twist_lim[1:, 1].unsqueeze(0)) + F.relu(rig.twist_lim[1:, 0].unsqueeze(0) - tw)
        loss_anat = (
            600.0 * (sw_ex.pow(2).sum(dim=-1).mean() + tw_ex.pow(2).sum(dim=-1).mean())
            + 0.5 * tw.pow(2).mean()
            + 0.04 * jo[1:, 1:].pow(2).mean()
        )
        if hinge_mask.any():
            loss_anat = loss_anat + 100.0 * sw_xz[:, hinge_mask, 1].pow(2).sum(dim=-1).mean()

        fg = rig.global_floor_guard_points(wR, wt)
        pen_floor = F.relu(rig.z_floor - wt[1:, 1:, 2]).pow(2).sum(dim=-1).mean()
        if fg is not None and fg.shape[1] > 0:
            pen_floor = pen_floor + F.relu(rig.z_floor - fg[1:, :, 2]).pow(2).sum(dim=-1).mean()
        if col_p is not None and col_q is not None:
            dists = batch_segment_distance(wt[1:, col_p], wtail[1:, col_p], wt[1:, col_q], wtail[1:, col_q])
            pen_col = F.relu(rig.col_min_dists.unsqueeze(0) - dists).pow(2).sum(dim=-1).mean()
        else:
            pen_col = torch.tensor(0.0, device=device)

        return loss_vis + loss_smooth + loss_anat + 3000.0 * pen_floor + 2500.0 * pen_col

    if T > 1 and stage1_adam_steps > 0:
        opt = torch.optim.Adam([root_dyn, omega_dyn], lr=0.030)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=stage1_adam_steps, eta_min=0.002)
        for _ in range(stage1_adam_steps):
            opt.zero_grad()
            loss = build_loss(1.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([root_dyn, omega_dyn], 4.0)
            opt.step()
            sched.step()

    if T > 1 and stage2_adam_steps > 0:
        with torch.no_grad():
            rp_m = torch.cat([z_r0, root_dyn[: T - 1]], dim=0)
            jo_m = torch.cat([z_o0, omega_dyn[: T - 1]], dim=0)
            wR_m, wt_m, _ = rig.fk(rp_m, jo_m)
            uvt = torch.tensor(u_verts, dtype=torch.float32, device=device)
            ubit = torch.tensor(u_bidx, dtype=torch.long, device=device)
            ubwt = torch.tensor(u_bw, dtype=torch.float32, device=device)
            step_r = max(1, int(rerasterize_stride))
            for vw in views:
                if len(vw["anchor_ids"]) == 0:
                    continue
                nv = np.ones((T - 1, len(vw["anchor_ids"])), dtype=np.float32)
                for t in range(0, T - 1, step_r):
                    pu = rig.lbs_transform(wR_m[t : t + 1], wt_m[t : t + 1], uvt, ubit, ubwt)[0].cpu().numpy()
                    _, _, vt, _, _ = rasterize_visibility_zbuf(
                        pu, u_tris, vw["K_np"], vw["R_np"], vw["t_np"], vw["W"], vw["H"]
                    )
                    va = vt[vw["anchor_ids"]].astype(np.float32)
                    for dt_i in range(step_r):
                        if t + dt_i < T - 1:
                            nv[t + dt_i] = va
                vw["flow_vis"] = torch.tensor(nv, dtype=torch.float32, device=device)

        opt2 = torch.optim.Adam([root_dyn, omega_dyn], lr=0.015)
        sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=stage2_adam_steps, eta_min=0.001)
        for _ in range(stage2_adam_steps):
            opt2.zero_grad()
            loss = build_loss(1.6)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([root_dyn, omega_dyn], 3.0)
            opt2.step()
            sched2.step()

    if T > 1 and lbfgs_steps > 0:
        lbfgs = torch.optim.LBFGS([root_dyn, omega_dyn], lr=0.8, max_iter=lbfgs_steps, line_search_fn="strong_wolfe")

        def closure() -> torch.Tensor:
            lbfgs.zero_grad()
            loss = build_loss(1.6)
            loss.backward()
            return loss

        lbfgs.step(closure)

    t_opt = time.perf_counter() - t_opt0
    t_total = time.perf_counter() - t0

    with torch.no_grad():
        pred_root = torch.cat([z_r0, root_dyn[: T - 1]], dim=0) if T > 1 else z_r0.clone()
        pred_omega = torch.cat([z_o0, omega_dyn[: T - 1]], dim=0) if T > 1 else z_o0.clone()
        pred_wR, pred_wt, _ = rig.fk(pred_root, pred_omega)
        pred_q = axis_angle_to_quat(pred_omega).cpu().numpy()

    # Silhouette IoU check on View 0
    ious: list[float] = []
    vw0 = views[0]
    uvt = torch.tensor(u_verts, dtype=torch.float32, device=device)
    ubit = torch.tensor(u_bidx, dtype=torch.long, device=device)
    ubwt = torch.tensor(u_bw, dtype=torch.float32, device=device)
    with torch.no_grad():
        for t in range(1, T, max(1, T // 16)):
            pu = rig.lbs_transform(pred_wR[t : t + 1], pred_wt[t : t + 1], uvt, ubit, ubwt)[0].cpu().numpy()
            pm, _, _, _, _ = rasterize_visibility_zbuf(
                pu, u_tris, vw0["K_np"], vw0["R_np"], vw0["t_np"], vw0["W"], vw0["H"]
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
    }
    return pred_root.detach(), pred_omega.detach(), report
