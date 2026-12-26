"""vnext_motion_solver.py — Monster vNext Single Differentiable Spatio-Temporal Motion Solver.

Unifies and replaces legacy per-frame scipy least_squares + 9 conflicting sequential post-processing passes:
  - SO(3) Rodrigues exponential map for Root and all child bones (zero gimbal lock).
  - Exact analytical Swing-Twist cone + twist decomposition along bone longitudinal +Y axis.
  - Exact differentiable Top-4 LBS evaluation for real mesh contact pads AND per-bone 3D ConvexHull floor guard.
  - Full-body vectorized non-adjacent capsule-capsule self-collision avoidance.
  - Exact C-infinity periodic Fourier basis parameterization + spectral k^4 smoothness for `:loop` clips.
  - Supports both `root_motion` and `in_place` engine export modes.
"""

from __future__ import annotations

import json
import math
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F


def load_npz_strict(
    npz_path: Path | str,
    *,
    required_keys: tuple[str, ...] = (),
    max_total_bytes: int = 256 * 1024 * 1024,
) -> dict[str, np.ndarray]:
    """Load an NPZ archive strictly with `allow_pickle=False`, rejecting object arrays, NaN/Inf, and zip bombs."""
    p = Path(npz_path)
    if not p.is_file():
        raise FileNotFoundError(f"NPZ archive not found: {p}")
    with zipfile.ZipFile(p, "r") as zf:
        total_uncompressed = sum(info.file_size for info in zf.infolist())
        if total_uncompressed > max_total_bytes:
            raise ValueError(f"NPZ uncompressed size ({total_uncompressed}) exceeds limit ({max_total_bytes}): {p}")
    with np.load(p, allow_pickle=False) as raw:
        data: dict[str, np.ndarray] = {}
        for k in raw.files:
            arr = raw[k]
            if arr.dtype.kind == "O":
                raise ValueError(f"NPZ member {k!r} uses disallowed object dtype in {p}")
            if arr.dtype.kind in ("f", "c") and arr.size > 0 and not np.all(np.isfinite(arr)):
                raise ValueError(f"NPZ member {k!r} contains non-finite values in {p}")
            data[k] = np.array(arr, copy=True)
    missing = [k for k in required_keys if k not in data]
    if missing:
        raise KeyError(f"NPZ archive {p} missing required keys: {missing}")
    return data


def so3_exp(omega: torch.Tensor) -> torch.Tensor:
    """Rodrigues exponential map: [..., 3] -> [..., 3, 3], smooth at theta -> 0."""
    theta2 = (omega * omega).sum(dim=-1, keepdim=True)
    theta = torch.sqrt(theta2 + 1e-12)
    small = theta < 1e-3
    A = torch.where(small, 1.0 - theta2 / 6.0 + (theta2 * theta2) / 120.0, torch.sin(theta) / theta)
    B = torch.where(small, 0.5 - theta2 / 24.0 + (theta2 * theta2) / 720.0, (1.0 - torch.cos(theta)) / (theta2 + 1e-12))

    wx, wy, wz = omega[..., 0], omega[..., 1], omega[..., 2]
    z = torch.zeros_like(wx)
    K = torch.stack([
        torch.stack([z, -wz, wy], dim=-1),
        torch.stack([wz, z, -wx], dim=-1),
        torch.stack([-wy, wx, z], dim=-1),
    ], dim=-2)
    eye = torch.eye(3, dtype=omega.dtype, device=omega.device).expand_as(K)
    return eye + A[..., None] * K + B[..., None] * (K @ K)


def axis_angle_to_quat(omega: torch.Tensor) -> torch.Tensor:
    """Convert axis-angle [..., 3] to unit quaternion [..., 4] in (w, x, y, z) convention."""
    theta2 = (omega * omega).sum(dim=-1, keepdim=True)
    theta = torch.sqrt(theta2 + 1e-12)
    half = 0.5 * theta
    small = theta < 1e-3
    sinc = torch.where(small, 0.5 - theta2 / 48.0, torch.sin(half) / theta)
    w = torch.cos(half)
    xyz = omega * sinc
    return torch.cat([w, xyz], dim=-1)


def swing_twist_angles_y(omega: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact analytical Swing-Twist decomposition around bone longitudinal +Y axis."""
    q = axis_angle_to_quat(omega)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    t_norm = torch.sqrt(w * w + y * y + 1e-12)
    tw = w / t_norm
    ty = y / t_norm
    twist_angle = 2.0 * torch.atan2(ty, torch.clamp(tw, min=1e-7))

    sw = w * tw + y * ty
    sx = x * tw - z * ty
    sy = y * tw - w * ty
    sz = z * tw + x * ty
    s_vec_norm = torch.sqrt(sx * sx + sy * sy + sz * sz + 1e-12)
    swing_angle = 2.0 * torch.atan2(s_vec_norm, torch.clamp(sw.abs(), min=1e-7))
    swing_xz = torch.stack([sx, sz], dim=-1) * 2.0
    return swing_angle, twist_angle, swing_xz


def batch_segment_distance(
    p1: torch.Tensor, q1: torch.Tensor, p2: torch.Tensor, q2: torch.Tensor
) -> torch.Tensor:
    """Vectorized exact shortest distance between 3D line-segment pairs [T, P, 3]."""
    u = q1 - p1
    v = q2 - p2
    w = p1 - p2
    a = (u * u).sum(dim=-1) + 1e-9
    b = (u * v).sum(dim=-1)
    c = (v * v).sum(dim=-1) + 1e-9
    d = (u * w).sum(dim=-1)
    e = (v * w).sum(dim=-1)
    denom = a * c - b * b

    sc = torch.where(denom > 1e-7, (b * e - c * d) / (denom + 1e-9), torch.zeros_like(a))
    sc = torch.clamp(sc, 0.0, 1.0)
    tc = torch.clamp((b * sc + e) / c, 0.0, 1.0)
    sc = torch.clamp((b * tc - d) / a, 0.0, 1.0)
    tc = torch.clamp((b * sc + e) / c, 0.0, 1.0)

    diff = (p1 + sc.unsqueeze(-1) * u) - (p2 + tc.unsqueeze(-1) * v)
    return torch.sqrt((diff * diff).sum(dim=-1) + 1e-10)


def build_fourier_basis(T: int, n_harmonics: int, device: torch.device) -> torch.Tensor:
    """Periodic Fourier basis [T, 1 + 2*K] guaranteeing exact C-infinity loop closure and exact zero-mean harmonics."""
    t = torch.linspace(0.0, 2.0 * math.pi, T + 1, dtype=torch.float64)[:-1]
    cols = [torch.ones(T, dtype=torch.float64)]
    for k in range(1, n_harmonics + 1):
        c = torch.cos(k * t)
        s = torch.sin(k * t)
        cols.append(c - c.mean())
        cols.append(s - s.mean())
    return torch.stack(cols, dim=1).to(dtype=torch.float32, device=device)


class DifferentiableRig:
    """Vectorized PyTorch FK + Exact Top-4 LBS Contact Pads + 3D ConvexHull Floor Guard + Capsule Self-Collision."""

    def __init__(
        self,
        rig_data: Path | str | dict[str, Any],
        contact_pads: Path | str | dict[str, Any] | None = None,
        *,
        device: str = "cpu",
    ) -> None:
        data = load_npz_strict(rig_data, required_keys=("bone_names", "parents", "roles", "rest_local", "rest_world", "lengths", "swing_max", "twist_lim", "is_hinge", "z_floor", "height")) if isinstance(rig_data, (Path, str)) else rig_data
        self.device = torch.device(device)
        self.bone_names = [str(x) for x in data["bone_names"]]
        self.bone_idx = {n: i for i, n in enumerate(self.bone_names)}
        self.parents = [int(x) for x in data["parents"]]
        self.n_bones = len(self.bone_names)
        self.roles = [str(x) for x in data["roles"]]

        self.rest_local = torch.tensor(data["rest_local"], dtype=torch.float32, device=self.device)
        self.rest_world = torch.tensor(data["rest_world"], dtype=torch.float32, device=self.device)
        self.rest_world_inv = torch.linalg.inv(self.rest_world)
        self.lengths = torch.tensor(data["lengths"], dtype=torch.float32, device=self.device)
        self.swing_max = torch.tensor(data["swing_max"], dtype=torch.float32, device=self.device)
        self.twist_lim = torch.tensor(data["twist_lim"], dtype=torch.float32, device=self.device)
        self.is_hinge = torch.tensor(data["is_hinge"], dtype=torch.bool, device=self.device)
        col_pairs_raw = np.asarray(data["col_pairs"], dtype=np.int64).reshape(-1, 2)
        self.col_pairs = torch.tensor(col_pairs_raw, dtype=torch.long, device=self.device)
        self.col_min_dists = torch.tensor(np.asarray(data["col_min_dists"], dtype=np.float32).reshape(-1), dtype=torch.float32, device=self.device)
        self.z_floor = float(np.asarray(data["z_floor"]).ravel()[0])
        self.height = float(np.asarray(data["height"]).ravel()[0])
        self.archetype = str(np.asarray(data["archetype"]).ravel()[0]) if "archetype" in data else None

        self.has_lbs_floor_guard = "floor_guard_verts" in data and len(data["floor_guard_verts"]) > 0
        if self.has_lbs_floor_guard:
            self.fg_verts = torch.tensor(data["floor_guard_verts"], dtype=torch.float32, device=self.device)
            self.fg_bidx = torch.tensor(data["floor_guard_bidx"], dtype=torch.long, device=self.device)
            self.fg_bw = torch.tensor(data["floor_guard_bw"], dtype=torch.float32, device=self.device)

        self.local_tail = torch.zeros((self.n_bones, 3), dtype=torch.float32, device=self.device)
        self.local_tail[:, 1] = self.lengths

        pads_raw: dict[str, Any] = {}
        if isinstance(contact_pads, (Path, str)) and Path(contact_pads).is_file():
            pads_raw = json.loads(Path(contact_pads).read_text(encoding="utf-8"))
        elif isinstance(contact_pads, dict):
            pads_raw = contact_pads

        self.contact_names = list(pads_raw.keys())
        self.contact_bone_indices = [int(pads_raw[k]["bone_idx"]) for k in self.contact_names]
        self.contact_quadrants: list[str] = []
        self.contact_pads_lbs: list[dict[str, torch.Tensor]] = []
        for k in self.contact_names:
            rec = pads_raw[k]
            q_label = rec.get("quadrant")
            if not q_label:
                low = k.lower()
                is_l = (".l" in low) or ("_l" in low)
                is_r = (".r" in low) or ("_r" in low)
                if self.archetype == "biped":
                    q_label = "L" if is_l else ("R" if is_r else "C")
                else:
                    is_f = any(tok in low for tok in ("hand", "front", "arm", "paw_f"))
                    q_label = ("F" if is_f else "H") + ("L" if is_l else "R")
            self.contact_quadrants.append(str(q_label))
            if "verts_rest_w" in rec:
                self.contact_pads_lbs.append({
                    "mode": "lbs",
                    "verts_w": torch.tensor(rec["verts_rest_w"], dtype=torch.float32, device=self.device),
                    "bidx": torch.tensor(rec["bone_indices"], dtype=torch.long, device=self.device),
                    "bw": torch.tensor(rec["bone_weights"], dtype=torch.float32, device=self.device),
                })
            else:
                self.contact_pads_lbs.append({
                    "mode": "rigid",
                    "bone_idx": int(rec["bone_idx"]),
                    "pad_local": torch.tensor(rec["pad_local"], dtype=torch.float32, device=self.device),
                })
        self.n_contacts = len(self.contact_names)

    def fk(self, root_pos: torch.Tensor, joint_omega: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Batched differentiable FK over T frames."""
        T = root_pos.shape[0]
        local_R_delta = so3_exp(joint_omega)
        rest_R = self.rest_local[:, :3, :3]
        rest_t = self.rest_local[:, :3, 3]

        R_loc = torch.matmul(rest_R.unsqueeze(0), local_R_delta)
        t_loc = rest_t.unsqueeze(0).expand(T, -1, -1)

        world_R_list: list[torch.Tensor] = [None] * self.n_bones  # type: ignore[list-item]
        world_t_list: list[torch.Tensor] = [None] * self.n_bones  # type: ignore[list-item]

        for i in range(self.n_bones):
            p = self.parents[i]
            if p < 0:
                world_R_list[i] = R_loc[:, i]
                world_t_list[i] = t_loc[:, i] + root_pos
            else:
                pR = world_R_list[p]
                pt = world_t_list[p]
                world_R_list[i] = torch.matmul(pR, R_loc[:, i])
                world_t_list[i] = pt + torch.matmul(pR, t_loc[:, i].unsqueeze(-1)).squeeze(-1)

        world_R = torch.stack(world_R_list, dim=1)
        world_t = torch.stack(world_t_list, dim=1)
        world_tails = world_t + torch.matmul(world_R, self.local_tail.unsqueeze(0).unsqueeze(-1)).squeeze(-1)
        return world_R, world_t, world_tails

    def lbs_transform(
        self,
        world_R: torch.Tensor,
        world_t: torch.Tensor,
        verts_w: torch.Tensor,
        bidx: torch.Tensor,
        bw: torch.Tensor,
    ) -> torch.Tensor:
        """Exact differentiable Top-4 Linear Blend Skinning."""
        R_inv = self.rest_world_inv[:, :3, :3]
        t_inv = self.rest_world_inv[:, :3, 3]
        S_R = torch.matmul(world_R, R_inv.unsqueeze(0))
        S_t = world_t + torch.matmul(world_R, t_inv.unsqueeze(0).unsqueeze(-1)).squeeze(-1)

        g_R = S_R[:, bidx]
        g_t = S_t[:, bidx]
        w = bw.unsqueeze(0)
        b_R = (g_R * w[..., None, None]).sum(dim=2)
        b_t = (g_t * w[..., None]).sum(dim=2)
        return torch.einsum("tmij,mj->tmi", b_R, verts_w) + b_t

    def contact_pad_world_points(self, world_R: torch.Tensor, world_t: torch.Tensor) -> list[torch.Tensor]:
        out: list[torch.Tensor] = []
        for pad in self.contact_pads_lbs:
            if pad["mode"] == "lbs":
                out.append(self.lbs_transform(world_R, world_t, pad["verts_w"], pad["bidx"], pad["bw"]))
            else:
                bi = int(pad["bone_idx"])  # type: ignore[arg-type]
                out.append(torch.einsum("tij,mj->tmi", world_R[:, bi], pad["pad_local"]) + world_t[:, bi].unsqueeze(1))
        return out

    def global_floor_guard_points(self, world_R: torch.Tensor, world_t: torch.Tensor) -> torch.Tensor | None:
        if not self.has_lbs_floor_guard:
            return None
        return self.lbs_transform(world_R, world_t, self.fg_verts, self.fg_bidx, self.fg_bw)


def compute_motion_metrics(
    rig: DifferentiableRig,
    root_pos: torch.Tensor,
    joint_omega: torch.Tensor,
    contact_weights: torch.Tensor | None = None,
    *,
    fps: float = 24.0,
    is_loop: bool = True,
    root_motion_stride: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Compute strict production physics & continuity metrics."""
    with torch.no_grad():
        wR, wt, wtail = rig.fk(root_pos, joint_omega)
        pads = rig.contact_pad_world_points(wR, wt)
        fg = rig.global_floor_guard_points(wR, wt)

        all_z = [wt[:, 1:, 2], wtail[:, 1:, 2]] + [p[..., 2] for p in pads]
        if fg is not None:
            all_z.append(fg[..., 2])
        min_z = min(float(z.min().item()) for z in all_z)
        max_pen_mm = max(0.0, (rig.z_floor - min_z) * 1000.0)

        dt = 1.0 / max(fps, 1e-3)
        slip_speeds: list[torch.Tensor] = []
        lowest_slip_speeds: list[torch.Tensor] = []
        contact_hover_mm: list[float] = []
        per_pad_stance_frames: dict[str, int] = {}
        stance_sample_count = 0
        if contact_weights is not None and len(pads) > 0:
            for ci, p in enumerate(pads):
                cw = contact_weights[:, ci]
                quad = rig.contact_quadrants[ci] if ci < len(rig.contact_quadrants) else rig.contact_names[ci]
                pad_z = p[..., 2]
                min_vals = pad_z.min(dim=-1)
                min_pad_z = min_vals.values
                min_idx = min_vals.indices
                stance_mask = cw > 0.5
                n_st = int(stance_mask.sum().item())
                per_pad_stance_frames[quad] = per_pad_stance_frames.get(quad, 0) + n_st
                stance_sample_count += n_st
                if stance_mask.any():
                    hover = (min_pad_z[stance_mask] - rig.z_floor).abs() * 1000.0
                    contact_hover_mm.append(float(hover.mean().item()))
                center_xy = p[..., :2].mean(dim=1)
                t_arange = torch.arange(p.shape[0], device=p.device)
                if is_loop:
                    next_xy = torch.roll(center_xy, shifts=-1, dims=0)
                    next_p = torch.roll(p, shifts=-1, dims=0)
                    if root_motion_stride is not None:
                        next_xy = next_xy.clone()
                        next_xy[-1] = next_xy[-1] + root_motion_stride[:2]
                        next_p = next_p.clone()
                        next_p[-1, :, :2] = next_p[-1, :, :2] + root_motion_stride[:2]
                    dxy = next_xy - center_xy
                    low_dxy = next_p[t_arange, min_idx, :2] - p[t_arange, min_idx, :2]
                    pair_contact = (cw > 0.5) & (torch.roll(cw, shifts=-1, dims=0) > 0.5)
                else:
                    dxy = center_xy[1:] - center_xy[:-1]
                    low_dxy = p[1:][t_arange[:-1], min_idx[:-1], :2] - p[:-1][t_arange[:-1], min_idx[:-1], :2]
                    pair_contact = (cw[:-1] > 0.5) & (cw[1:] > 0.5)
                if pair_contact.any():
                    slip_speeds.append(torch.norm(dxy[pair_contact], dim=-1) / dt * 1000.0)
                    lowest_slip_speeds.append(torch.norm(low_dxy[pair_contact], dim=-1) / dt * 1000.0)

        if slip_speeds:
            all_slips = torch.cat(slip_speeds)
            all_low_slips = torch.cat(lowest_slip_speeds)
            mean_slip_mms: float | None = float(all_slips.mean().item())
            p95_slip_mms: float | None = float(torch.quantile(all_slips, 0.95).item())
            max_slip_mms: float | None = float(all_slips.max().item())
            low_p95_mms: float | None = float(torch.quantile(all_low_slips, 0.95).item())
        else:
            mean_slip_mms = p95_slip_mms = max_slip_mms = low_p95_mms = None

        hover_out: float | None = round(float(np.mean(contact_hover_mm)), 2) if contact_hover_mm else None

        req_quads = ["L", "R"] if rig.archetype == "biped" else (["FL", "FR", "HL", "HR"] if rig.archetype in ("quadruped", "manylegs") else [])
        present_quads = sorted(k for k, v in per_pad_stance_frames.items() if v > 0)
        if req_quads == ["L", "R"]:
            pres_set = set()
            for q in present_quads:
                if q in ("L", "FL", "HL"):
                    pres_set.add("L")
                elif q in ("R", "FR", "HR"):
                    pres_set.add("R")
            present_quads = sorted(pres_set)
        missing_quads = [q for q in req_quads if q not in present_quads]
        cov_complete = (len(missing_quads) == 0 and stance_sample_count > 0) if req_quads else (stance_sample_count > 0)

        if len(rig.col_pairs) > 0:
            p_idx, q_idx = rig.col_pairs[:, 0], rig.col_pairs[:, 1]
            dists = batch_segment_distance(wt[:, p_idx], wtail[:, p_idx], wt[:, q_idx], wtail[:, q_idx])
            pen_col = F.relu(rig.col_min_dists.unsqueeze(0) - dists)
            max_col_mm = float(pen_col.max().item() * 1000.0)
            col_frames = int((pen_col.max(dim=-1).values > 0.002).sum().item())
        else:
            max_col_mm = 0.0
            col_frames = 0

        sw, tw, _ = swing_twist_angles_y(joint_omega[:, 1:])
        sw_viol = F.relu(sw - rig.swing_max[1:].unsqueeze(0))
        tw_viol = F.relu(tw - rig.twist_lim[1:, 1].unsqueeze(0)) + F.relu(rig.twist_lim[1:, 0].unsqueeze(0) - tw)
        max_anat_viol_deg = float(max(sw_viol.max().item(), tw_viol.max().item()) * 180.0 / math.pi)

        r_next = torch.roll(root_pos, shifts=-1, dims=0)
        if root_motion_stride is not None:
            r_next = r_next.clone()
            r_next[-1] = r_next[-1] + root_motion_stride
        root_vel = r_next - root_pos
        root_acc_wrap = float(torch.norm(root_vel[0] - root_vel[-1]).item() * 1000.0)

        q_cur = axis_angle_to_quat(joint_omega)
        q_nxt = torch.roll(q_cur, shifts=-1, dims=0)
        dot_step = (q_cur * q_nxt).sum(dim=-1).abs().clamp(max=1.0)
        ang_step_deg = 2.0 * torch.acos(dot_step) * 180.0 / math.pi
        max_wrap_rot_step_deg = float(ang_step_deg[-1].max().item())

        if is_loop:
            v1 = torch.roll(joint_omega, -1, 0) - joint_omega
            a1 = torch.roll(v1, -1, 0) - v1
            j1 = torch.roll(a1, -1, 0) - a1
        else:
            v1 = joint_omega[1:] - joint_omega[:-1]
            a1 = v1[1:] - v1[:-1]
            j1 = a1[1:] - a1[:-1]
        rms_jerk_deg = float(torch.sqrt((j1 * j1).mean()).item() * 180.0 / math.pi) if j1.numel() else 0.0

        return {
            "archetype": rig.archetype,
            "col_pairs_count": int(len(rig.col_pairs)),
            "max_floor_pen_mm": round(max_pen_mm, 3),
            "mean_foot_slip_mms": round(mean_slip_mms, 2) if mean_slip_mms is not None else None,
            "p95_foot_slip_mms": round(p95_slip_mms, 2) if p95_slip_mms is not None else None,
            "p95_foot_slip_mms_raw": p95_slip_mms,
            "lowest_vert_slip_p95_mms": round(low_p95_mms, 2) if low_p95_mms is not None else None,
            "max_foot_slip_mms": round(max_slip_mms, 2) if max_slip_mms is not None else None,
            "mean_stance_hover_mm": hover_out,
            "stance_sample_count": int(stance_sample_count),
            "per_pad_stance_frames": per_pad_stance_frames,
            "contact_pad_quadrants": list(rig.contact_quadrants),
            "contact_pad_coverage": {
                "archetype": rig.archetype,
                "required": req_quads,
                "present": present_quads,
                "missing": missing_quads,
                "stance_sample_count": int(stance_sample_count),
                "complete": bool(cov_complete),
            },
            "max_self_collision_mm": round(max_col_mm, 3),
            "max_self_collision_mm_raw": max_col_mm,
            "self_collision_frames": col_frames,
            "max_anat_limit_viol_deg": round(max_anat_viol_deg, 3),
            "max_anat_limit_viol_deg_raw": max_anat_viol_deg,
            "wrap_rot_step_max_deg": round(max_wrap_rot_step_deg, 3),
            "wrap_root_acc_mm": round(root_acc_wrap, 3),
            "rms_jerk_deg": round(rms_jerk_deg, 4),
        }


def solve_spatiotemporal_trajectory(
    rig: DifferentiableRig,
    obs_root_pos: torch.Tensor,
    obs_joint_omega: torch.Tensor,
    contact_weights: torch.Tensor | None = None,
    *,
    is_loop: bool = True,
    root_motion_stride: torch.Tensor | None = None,
    n_harmonics: int = 7,
    n_adam_steps: int = 280,
    n_lbfgs_steps: int = 45,
    obs_joint_positions: tuple[torch.Tensor, torch.Tensor] | None = None,
    weights: dict[str, float] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, float, float]:
    """Single Unified Differentiable Spatio-Temporal Trajectory Optimizer."""
    t0 = time.perf_counter()
    w: dict[str, float] = {
        "obs_pos": 10.0,
        "obs_rot": 2.0,
        "smooth_vel": 0.25,
        "smooth_acc": 4.0,
        "smooth_jerk": 16.0,
        "spectral_k4": 0.008,
        "floor": 3000.0,
        "stance_z": 650.0,
        "foot_slip": 5000.0,
        "torso_z": 0.0,
        "self_col": 2200.0,
        "anat": 300.0,
        "hinge_off": 50.0,
    }
    if weights:
        w.update(weights)

    T = obs_joint_omega.shape[0]
    device = rig.device

    if obs_joint_positions is None:
        with torch.no_grad():
            _, tgt_t, tgt_tail = rig.fk(obs_root_pos.to(device), obs_joint_omega.to(device))
    else:
        tgt_t, tgt_tail = obs_joint_positions[0].to(device), obs_joint_positions[1].to(device)

    stride_dev = root_motion_stride.to(device) if root_motion_stride is not None else None
    obs_omega_dev = obs_joint_omega.to(device)
    cw_dev = contact_weights.to(device) if contact_weights is not None else None

    if is_loop:
        K = min(n_harmonics, max(2, T // 4))
        Phi = build_fourier_basis(T, K, device)
        Phi_pinv = torch.linalg.pinv(Phi)
        t_frac = torch.linspace(0.0, 1.0, T + 1, device=device)[:-1].unsqueeze(-1)
        linear_stride = t_frac * stride_dev.unsqueeze(0) if stride_dev is not None else torch.zeros((T, 3), device=device)

        k_orders = [0.0] + [float(k ** 4) for k in range(1, K + 1) for _ in range(2)]
        k4_weights = torch.tensor(k_orders, dtype=torch.float32, device=device)
        k_precond = torch.tensor(
            [1.0] + [1.0 / (1.0 + 0.75 * k) for k in range(1, K + 1) for _ in range(2)],
            dtype=torch.float32,
            device=device,
        )

        with torch.no_grad():
            root_init_periodic = obs_root_pos.to(device) - linear_stride
            c_root_init = Phi_pinv @ root_init_periodic
            c_joint_init = torch.einsum("mt,tbd->mbd", Phi_pinv, obs_omega_dev)
            damp = 1.0 / (1.0 + 0.015 * k4_weights)
            c_root_init = (c_root_init * damp[:, None]) / k_precond[:, None]
            c_joint_init = (c_joint_init * damp[:, None, None]) / k_precond[:, None, None]

        c_root = c_root_init.clone().detach().requires_grad_(True)
        c_joint = c_joint_init.clone().detach().requires_grad_(True)
        opt_params = [c_root, c_joint]

        def decode_traj() -> tuple[torch.Tensor, torch.Tensor]:
            cr = c_root * k_precond[:, None]
            cj = c_joint * k_precond[:, None, None]
            return (Phi @ cr) + linear_stride, torch.einsum("tm,mbd->tbd", Phi, cj)
    else:
        root_pos_var = obs_root_pos.clone().detach().to(device).requires_grad_(True)
        joint_omega_var = obs_omega_dev.clone().detach().requires_grad_(True)
        opt_params = [root_pos_var, joint_omega_var]
        k4_weights = None

        def decode_traj() -> tuple[torch.Tensor, torch.Tensor]:
            return root_pos_var, joint_omega_var

    has_col = len(rig.col_pairs) > 0
    col_p = rig.col_pairs[:, 0] if has_col else None
    col_q = rig.col_pairs[:, 1] if has_col else None
    hinge_mask = rig.is_hinge[1:]

    def compute_loss() -> torch.Tensor:
        root_pos, joint_omega = decode_traj()
        wR, wt, wtail = rig.fk(root_pos, joint_omega)
        pads = rig.contact_pad_world_points(wR, wt)
        fg = rig.global_floor_guard_points(wR, wt)

        l_obs_pos = F.huber_loss(wt[:, 1:], tgt_t[:, 1:], delta=0.05) + F.huber_loss(wtail[:, 1:], tgt_tail[:, 1:], delta=0.05)
        l_obs_rot = F.huber_loss(joint_omega, obs_omega_dev, delta=0.08)
        loss_obs = w["obs_pos"] * l_obs_pos + w["obs_rot"] * l_obs_rot

        if is_loop:
            r_next = torch.roll(root_pos, -1, 0)
            if stride_dev is not None:
                stride_pad = torch.zeros_like(root_pos)
                stride_pad[-1] = stride_dev
                r_next = r_next + stride_pad
            rv = r_next - root_pos
            ra = torch.roll(rv, -1, 0) - rv
            rj = torch.roll(ra, -1, 0) - ra

            qv = torch.roll(joint_omega, -1, 0) - joint_omega
            qa = torch.roll(qv, -1, 0) - qv
            qj = torch.roll(qa, -1, 0) - qa
            spec_pen = (k4_weights[:, None] * (c_root * k_precond[:, None]).pow(2)).mean() + (k4_weights[:, None, None] * (c_joint * k_precond[:, None, None]).pow(2)).mean()  # type: ignore[index]
        else:
            rv = root_pos[1:] - root_pos[:-1]
            ra = rv[1:] - rv[:-1]
            rj = ra[1:] - ra[:-1]
            qv = joint_omega[1:] - joint_omega[:-1]
            qa = qv[1:] - qv[:-1]
            qj = qa[1:] - qa[:-1]
            spec_pen = torch.tensor(0.0, device=device)

        loss_smooth = (
            w["smooth_vel"] * (rv.pow(2).mean() + qv.pow(2).mean())
            + w["smooth_acc"] * (ra.pow(2).mean() + qa.pow(2).mean())
            + w["smooth_jerk"] * (rj.pow(2).mean() + qj.pow(2).mean())
            + w["spectral_k4"] * spec_pen
        )

        pen_bones = (F.relu(rig.z_floor - wt[:, 1:, 2]).pow(2).sum(dim=-1) + F.relu(rig.z_floor - wtail[:, 1:, 2]).pow(2).sum(dim=-1)).mean()
        pen_global = F.relu(rig.z_floor - fg[..., 2]).pow(2).sum(dim=-1).mean() if fg is not None else torch.tensor(0.0, device=device)
        pen_pads = torch.tensor(0.0, device=device)
        stance_z_loss = torch.tensor(0.0, device=device)
        foot_slip_loss = torch.tensor(0.0, device=device)
        for ci, p in enumerate(pads):
            pen_pads = pen_pads + F.relu(rig.z_floor - p[..., 2]).pow(2).sum(dim=-1).mean()
            if cw_dev is not None and ci < cw_dev.shape[1]:
                cw = cw_dev[:, ci]
                pad_min_z = p[..., 2].min(dim=-1).values
                stance_z_loss = stance_z_loss + (cw * (pad_min_z - rig.z_floor).pow(2)).mean()

                pad_xy = p[..., :2]
                if is_loop:
                    pad_xy_next = torch.roll(pad_xy, -1, 0)
                    if stride_dev is not None:
                        sp = torch.zeros((T, 1, 2), dtype=pad_xy.dtype, device=device)
                        sp[-1, 0] = stride_dev[:2]
                        pad_xy_next = pad_xy_next + sp
                    cw_pair = cw * torch.roll(cw, -1, 0)
                else:
                    pad_xy_next = pad_xy[1:]
                    pad_xy = pad_xy[:-1]
                    cw_pair = cw[:-1] * cw[1:]
                dxy2 = (pad_xy_next - pad_xy).pow(2).sum(dim=-1).mean(dim=-1)
                foot_slip_loss = foot_slip_loss + (cw_pair * dxy2).mean()

        obs_rz = obs_root_pos.to(device)[:, 2]
        l_torso_z = F.relu(torch.clamp(obs_rz, min=rig.z_floor) - root_pos[:, 2] - 0.025).pow(2).mean()
        loss_contact = (
            w["floor"] * (pen_bones + pen_pads + pen_global)
            + w["stance_z"] * stance_z_loss
            + w["foot_slip"] * foot_slip_loss
            + w["torso_z"] * l_torso_z
        )

        if has_col and col_p is not None and col_q is not None:
            dists = batch_segment_distance(wt[:, col_p], wtail[:, col_p], wt[:, col_q], wtail[:, col_q])
            pen_col = F.relu(rig.col_min_dists.unsqueeze(0) - dists)
            loss_col = w["self_col"] * pen_col.pow(2).sum(dim=-1).mean()
        else:
            loss_col = torch.tensor(0.0, device=device)

        sw, tw, sw_xz = swing_twist_angles_y(joint_omega[:, 1:])
        sw_excess = F.relu(sw - rig.swing_max[1:].unsqueeze(0))
        tw_excess = F.relu(tw - rig.twist_lim[1:, 1].unsqueeze(0)) + F.relu(rig.twist_lim[1:, 0].unsqueeze(0) - tw)
        loss_anat = w["anat"] * (sw_excess.pow(2).sum(dim=-1).mean() + tw_excess.pow(2).sum(dim=-1).mean())
        if hinge_mask.any():
            loss_anat = loss_anat + w["hinge_off"] * sw_xz[:, hinge_mask, 1].pow(2).sum(dim=-1).mean()

        return loss_obs + loss_smooth + loss_contact + loss_col + loss_anat

    opt = torch.optim.Adam(opt_params, lr=0.035, eps=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, n_adam_steps), eta_min=0.002)
    for _ in range(n_adam_steps):
        opt.zero_grad()
        loss = compute_loss()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(opt_params, 5.0)
        opt.step()
        sched.step()

    if n_lbfgs_steps > 0:
        lbfgs = torch.optim.LBFGS(opt_params, lr=0.9, max_iter=n_lbfgs_steps, line_search_fn="strong_wolfe")
        def closure() -> torch.Tensor:
            lbfgs.zero_grad()
            l = compute_loss()
            l.backward()
            return l
        lbfgs.step(closure)

    elapsed = round(time.perf_counter() - t0, 3)
    with torch.no_grad():
        rp_out, jo_out = decode_traj()
        final_loss = float(compute_loss().item())
    return rp_out.detach(), jo_out.detach(), elapsed, final_loss


def export_hemisphere_continuous_motion_npz(
    out_npz: Path | str,
    bone_names: list[str],
    root_pos: torch.Tensor | np.ndarray,
    joint_omega: torch.Tensor | np.ndarray,
    *,
    fps: float = 24.0,
    is_loop: bool = True,
    root_motion_stride: torch.Tensor | np.ndarray | None = None,
    contacts: torch.Tensor | np.ndarray | None = None,
    pad_names: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Convert solved axis-angle trajectory to hemisphere-continuous unit quaternions, preserving contacts & metadata."""
    jo_t = joint_omega if isinstance(joint_omega, torch.Tensor) else torch.tensor(joint_omega, dtype=torch.float32)
    q = axis_angle_to_quat(jo_t).detach().cpu().numpy()
    rp = root_pos.detach().cpu().numpy() if isinstance(root_pos, torch.Tensor) else np.asarray(root_pos, dtype=np.float32)

    if is_loop:
        q_closed = np.concatenate([q, q[0:1]], axis=0)
        if root_motion_stride is not None:
            st = root_motion_stride.detach().cpu().numpy() if isinstance(root_motion_stride, torch.Tensor) else np.asarray(root_motion_stride, dtype=np.float32)
            r_end = rp[0:1] + st[None, :]
        else:
            r_end = rp[0:1]
        rp_closed = np.concatenate([rp, r_end], axis=0)
    else:
        q_closed = q
        rp_closed = rp

    for b in range(q_closed.shape[1]):
        for t in range(1, q_closed.shape[0]):
            if float(np.dot(q_closed[t - 1, b], q_closed[t, b])) < 0.0:
                q_closed[t, b] = -q_closed[t, b]

    jo_np = jo_t.detach().cpu().numpy().astype(np.float32)
    jo_closed = np.concatenate([jo_np, jo_np[0:1]], axis=0) if is_loop else jo_np

    save_kwargs: dict[str, Any] = {
        "bone_names": np.asarray([str(n) for n in bone_names], dtype=str),
        "root_pos": rp_closed.astype(np.float32),
        "local_quats": q_closed.astype(np.float32),
        "joint_omega": jo_closed.astype(np.float32),
        "fps": np.array([float(fps)], dtype=np.float32),
        "is_loop": np.array([1 if is_loop else 0], dtype=np.int32),
    }
    if root_motion_stride is not None:
        st_np = root_motion_stride.detach().cpu().numpy() if isinstance(root_motion_stride, torch.Tensor) else np.asarray(root_motion_stride, dtype=np.float32)
        save_kwargs["stride_vec"] = st_np.astype(np.float32)
    if contacts is not None:
        c_np = contacts.detach().cpu().numpy() if isinstance(contacts, torch.Tensor) else np.asarray(contacts, dtype=np.float32)
        c_closed = np.concatenate([c_np, c_np[0:1]], axis=0) if (is_loop and c_np.shape[0] == jo_np.shape[0]) else c_np
        save_kwargs["contacts"] = c_closed.astype(np.float32)
    if pad_names is not None:
        save_kwargs["pad_names"] = np.asarray([str(n) for n in pad_names], dtype=str)
    if metadata is not None:
        save_kwargs["metadata_json"] = np.asarray(json.dumps(metadata, ensure_ascii=False), dtype=str)

    out_path = Path(out_npz)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, **save_kwargs)
    return out_path
