"""vnext_retargeting.py — Monster vNext Track A: Topology-Aware Cross-Morphology 3D Motion Retargeting.

Maps normalized external 3D mocap / procedural clips (from arbitrary source bone counts and proportions)
onto ANY target monster rig, jointly solving 3D foot IK, axial chain rotation distribution, exact
3D ConvexHull floor guard, stance foot-lock, capsule self-collision, and C-infinity loop closure inside
the unified PyTorch differentiable solver.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from vnext_motion_solver import (
    AdaptiveConvergenceController,
    DifferentiableRig,
    TrajectoryWarmStartCache,
    _hash_array_into,
    batch_segment_distance,
    build_fourier_basis,
    compute_batched_pad_losses,
    compute_constraint_version,
    compute_motion_metrics,
    compute_solver_fingerprint,
    evaluate_loop_continuity_residuals,
    evaluate_physics_evidence,
    swing_twist_angles_y,
)


def _smooth_pulse(t: torch.Tensor, center: float, width: float) -> torch.Tensor:
    return torch.exp(-0.5 * ((t - center) / max(width, 1e-6)) ** 2)


def _smooth_step(x: torch.Tensor, edge0: float, edge1: float) -> torch.Tensor:
    u = torch.clamp((x - edge0) / max(edge1 - edge0, 1e-6), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def estimate_target_leg_length(rig: DifferentiableRig) -> float:
    """Measure characteristic limb length directly from rest-pose geometry (covers Thigh/Shin/Toes/Tarsus)."""
    candidates = [
        ("Arm.L", "Hand.L"),
        ("Arm.R", "Hand.R"),
        ("UpperArm.L", "FrontPaw.L"),
        ("UpperArm.R", "FrontPaw.R"),
        ("UpperLeg.L", "Toe.L"),
        ("UpperLeg.R", "Toe.R"),
        ("UpperLeg.L", "Foot.L"),
        ("UpperLeg.R", "Foot.R"),
        ("Thigh.L", "Toes.L"),
        ("Thigh.R", "Toes.R"),
        ("Thigh.L", "Foot.L"),
        ("Thigh.R", "Foot.R"),
        ("Thigh.L", "Shin.L"),
        ("Thigh.R", "Shin.R"),
    ]
    leg_lens: list[float] = []
    for root_b, tip_b in candidates:
        if root_b in rig.bone_idx and tip_b in rig.bone_idx:
            p_top = rig.rest_world[rig.bone_idx[root_b], :3, 3]
            p_bot = rig.rest_world[rig.bone_idx[tip_b], :3, 3]
            if tip_b.startswith("Shin."):
                leg_lens.append(float(torch.norm(p_top - p_bot).item()) * 1.9)
            else:
                leg_lens.append(float(torch.norm(p_top - p_bot).item()))
    if leg_lens:
        return max(float(np.mean(leg_lens)), 0.20)
    return max(float(rig.height) * 0.48, 0.25)


def create_generic_canine_gallop_clip(T: int = 36, fps: float = 24.0) -> dict[str, Any]:
    """Scale-invariant rotary quadruped gallop clip (normalized by source leg length)."""
    t = np.linspace(0.0, 1.0, T + 1)[:-1]
    ph = 2.0 * math.pi * t
    src_leg_len = 0.58
    src_stride = 1.40

    src_root_norm = np.zeros((T, 3), dtype=np.float32)
    src_root_norm[:, 1] = (t * src_stride) / src_leg_len
    src_root_norm[:, 2] = (0.14 * np.sin(ph - 0.5) + 0.04) / src_leg_len

    limb_phases = {
        "FL": ph + 0.00,
        "FR": ph + 0.45,
        "HL": ph + math.pi + 0.05,
        "HR": ph + math.pi + 0.50,
    }
    ee_offsets_norm: dict[str, np.ndarray] = {}
    contacts: dict[str, np.ndarray] = {}
    for k, lph in limb_phases.items():
        st = 1.0 / (1.0 + np.exp(8.0 * (np.sin(lph) + 0.25)))
        contacts[k] = st.astype(np.float32)
        swing_y = 0.42 * np.cos(lph)
        lift_z = 0.30 * np.maximum(0.0, np.sin(lph) + 0.15)
        ee_offsets_norm[k] = np.stack([np.zeros(T), swing_y, lift_z], axis=-1).astype(np.float32)

    chain_rotations = {
        "pelvis": np.stack([0.22 * np.sin(ph), 0.04 * np.cos(ph), 0.05 * np.sin(ph)], axis=-1).astype(np.float32),
        "spine": np.stack([-0.34 * np.sin(ph - 0.2), 0.05 * np.sin(ph), 0.06 * np.cos(ph)], axis=-1).astype(np.float32),
        "neck": np.stack([0.24 * np.sin(ph - 0.35), -0.04 * np.sin(ph), 0.03 * np.cos(ph)], axis=-1).astype(np.float32),
        "head": np.stack([0.10 * np.sin(ph - 0.45), np.zeros(T), np.zeros(T)], axis=-1).astype(np.float32),
        "tail": np.stack([0.65 * np.sin(ph - 1.1), np.zeros(T), 0.45 * np.cos(ph - 0.8)], axis=-1).astype(np.float32),
    }
    return {
        "source_rig": "generic_canine_20bones_1.15m",
        "fps": float(fps),
        "is_loop": True,
        "stride_norm": src_stride / src_leg_len,
        "root_norm": src_root_norm,
        "ee_offsets_norm": ee_offsets_norm,
        "contacts": contacts,
        "chain_rotations": chain_rotations,
    }


def build_procedural_quadruped_trot(
    rig: DifferentiableRig,
    T: int = 48,
    stride_scale: float = 1.22,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Biomechanically grounded quadruped diagonal trot gait prior scaled to rig leg length."""
    leg_len = estimate_target_leg_length(rig)
    stride_y = leg_len * stride_scale
    t_norm = torch.linspace(0.0, 1.0, T + 1)[:-1]
    phase = 2.0 * math.pi * t_norm

    root = torch.zeros((T, 3), dtype=torch.float32)
    root[:, 1] = t_norm * stride_y
    root[:, 2] = (0.034 * leg_len) * torch.sin(2.0 * phase - 0.35) + (0.013 * leg_len)
    root[:, 0] = (0.021 * leg_len) * torch.sin(phase)

    omega = torch.zeros((T, rig.n_bones, 3), dtype=torch.float32)

    def set_rot(bn: str, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> None:
        if bn in rig.bone_idx:
            omega[:, rig.bone_idx[bn]] = torch.stack([x, y, z], dim=-1)

    z0 = torch.zeros(T)
    ph_FL = phase
    ph_HR = phase + 0.12
    ph_FR = phase + math.pi
    ph_HL = phase + math.pi + 0.12

    def stance(ph: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(-7.0 * (torch.sin(ph) - 0.02))

    contacts_map = {
        "FL": stance(ph_FL),
        "FR": stance(ph_FR),
        "HL": stance(ph_HL),
        "HR": stance(ph_HR),
    }
    contact_cols = []
    for ci, cname in enumerate(rig.contact_names):
        quad = rig.contact_quadrants[ci] if ci < len(rig.contact_quadrants) else _resolve_contact_key(cname)
        if quad in contacts_map:
            contact_cols.append(contacts_map[quad])
        elif quad == "L":
            contact_cols.append(contacts_map["HL"])
        else:
            contact_cols.append(contacts_map["HR"])
    contacts = torch.stack(contact_cols, dim=-1) if contact_cols else torch.zeros((T, 0), dtype=torch.float32)

    for side, ph_f, ph_h, sgn in [("L", ph_FL, ph_HL, 1.0), ("R", ph_FR, ph_HR, -1.0)]:
        lift_f = F.relu(torch.sin(ph_f))
        set_rot(f"Shoulder.{side}", 0.10 * torch.cos(ph_f), z0, 0.04 * sgn * lift_f)
        set_rot(f"Arm.{side}", -0.28 * torch.cos(ph_f) - 0.10 * lift_f, z0, 0.03 * sgn * lift_f)
        set_rot(f"LowerArm.{side}", 0.36 * lift_f - 0.04, z0, z0)
        set_rot(f"Hand.{side}", -0.18 * lift_f + 0.06 * torch.cos(ph_f), z0, z0)

        lift_h = F.relu(torch.sin(ph_h))
        thigh_rot = (-0.30 * torch.cos(ph_h) - 0.12 * lift_h, z0, -0.025 * sgn * lift_h)
        shin_rot = (0.42 * lift_h + 0.04, z0, z0)
        foot_rot = (-0.26 * lift_h + 0.08 * torch.cos(ph_h), z0, z0)
        toe_rot = (0.14 * lift_h, z0, z0)
        for bn in (f"UpperLeg.{side}", f"Thigh.{side}"):
            set_rot(bn, *thigh_rot)
        for bn in (f"LowerLeg.{side}", f"Shin.{side}"):
            set_rot(bn, *shin_rot)
        for bn in (f"Foot.{side}", f"HindPaw.{side}"):
            set_rot(bn, *foot_rot)
        for bn in (f"Toe.{side}", f"Toes.{side}"):
            set_rot(bn, *toe_rot)
        for bn in rig.bone_names:
            if bn.lower().startswith("tarsus") and bn.endswith(f".{side}"):
                set_rot(bn, *foot_rot)

    set_rot("Hips", 0.05 * torch.sin(2.0 * phase), 0.05 * torch.cos(phase), 0.05 * torch.sin(phase))
    for i, bi in enumerate([idx for idx, r in enumerate(rig.roles) if r == "spine"]):
        n_sp = max(1, sum(1 for r in rig.roles if r == "spine"))
        omega[:, bi] = torch.stack(
            [-0.09 * torch.sin(2.0 * phase) / n_sp, -0.10 * torch.cos(phase) / n_sp, 0.11 * torch.sin(phase) / n_sp],
            dim=-1,
        )
    for i, bi in enumerate([idx for idx, r in enumerate(rig.roles) if r == "neck"]):
        n_nk = max(1, sum(1 for r in rig.roles if r == "neck"))
        omega[:, bi] = torch.stack(
            [0.11 * torch.sin(2.0 * phase - 0.3) / n_nk, z0, -0.075 * torch.sin(phase) / n_nk],
            dim=-1,
        )
    set_rot("Head", -0.04 * torch.sin(2.0 * phase - 0.4), z0, 0.02 * torch.sin(phase))
    tail_ids = [idx for idx, r in enumerate(rig.roles) if r == "tail"]
    for i, bi in enumerate(tail_ids):
        lag = (i + 1) * 0.42
        amp = 0.05 + 0.012 * (i + 1)
        omega[:, bi] = torch.stack([amp * 0.7 * torch.sin(2.0 * phase - lag), z0, amp * torch.sin(phase - lag)], dim=-1)

    stride_vec = torch.tensor([0.0, stride_y, 0.0], dtype=torch.float32)
    return root, omega, contacts, stride_vec


def build_procedural_pounce_slash(
    rig: DifferentiableRig,
    T: int = 60,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Non-looping combat pounce + sweeping forelimb slash prior scaled to rig leg length."""
    leg_len = estimate_target_leg_length(rig)
    u = torch.linspace(0.0, 1.0, T)
    z0 = torch.zeros(T)

    crouch = _smooth_pulse(u, 0.22, 0.11)
    leap = _smooth_pulse(u, 0.46, 0.09)
    slash_l = _smooth_pulse(u, 0.49, 0.085)
    land_dip = _smooth_pulse(u, 0.68, 0.07)
    forward_prog = _smooth_step(u, 0.28, 0.66)

    root = torch.zeros((T, 3), dtype=torch.float32)
    root[:, 1] = (0.80 * leg_len) * forward_prog
    root[:, 2] = (-0.12 * crouch + 0.24 * leap - 0.085 * land_dip) * leg_len
    root[:, 0] = (-0.05 * leg_len) * slash_l

    air_front = _smooth_step(u, 0.29, 0.36) * (1.0 - _smooth_step(u, 0.60, 0.68))
    air_hind = _smooth_step(u, 0.34, 0.40) * (1.0 - _smooth_step(u, 0.62, 0.70))
    c_front = torch.clamp(1.0 - air_front, 0.0, 1.0)
    c_hind = torch.clamp(1.0 - air_hind, 0.0, 1.0)

    contact_cols = []
    for cname in rig.contact_names:
        low = cname.lower()
        if "hand" in low or "front" in low or "arm" in low:
            contact_cols.append(c_front)
        else:
            contact_cols.append(c_hind)
    contacts = torch.stack(contact_cols, dim=-1) if contact_cols else torch.zeros((T, 0), dtype=torch.float32)

    omega = torch.zeros((T, rig.n_bones, 3), dtype=torch.float32)

    def set_rot(bn: str, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> None:
        if bn in rig.bone_idx:
            omega[:, rig.bone_idx[bn]] = torch.stack([x, y, z], dim=-1)

    set_rot("Hips", 0.22 * crouch - 0.26 * leap + 0.16 * land_dip, 0.24 * slash_l, z0)
    spine_ids = [idx for idx, r in enumerate(rig.roles) if r == "spine"]
    for bi in spine_ids:
        n_sp = max(1, len(spine_ids))
        omega[:, bi] = torch.stack(
            [(-0.27 * crouch + 0.42 * leap - 0.22 * land_dip) / n_sp, 0.40 * slash_l / n_sp, -0.18 * slash_l / n_sp],
            dim=-1,
        )
    neck_ids = [idx for idx, r in enumerate(rig.roles) if r == "neck"]
    for bi in neck_ids:
        n_nk = max(1, len(neck_ids))
        omega[:, bi] = torch.stack([(0.30 * crouch - 0.25 * leap) / n_nk, -0.20 * slash_l / n_nk, z0], dim=-1)
    set_rot("Head", -0.18 * crouch + 0.14 * leap + 0.12 * land_dip, -0.16 * slash_l, z0)

    windup_l = _smooth_pulse(u, 0.34, 0.07)
    set_rot("Shoulder.L", -0.25 * windup_l + 0.30 * slash_l, z0, 0.20 * windup_l - 0.18 * slash_l)
    set_rot(
        "Arm.L", -0.55 * windup_l + 0.72 * slash_l - 0.22 * crouch, 0.18 * slash_l, 0.35 * windup_l - 0.30 * slash_l
    )
    set_rot("LowerArm.L", 0.65 * windup_l - 0.25 * slash_l + 0.35 * crouch + 0.30 * land_dip, z0, z0)
    set_rot("Hand.L", -0.35 * windup_l + 0.35 * slash_l, z0, z0)

    set_rot("Shoulder.R", 0.15 * leap, z0, -0.14 * leap)
    set_rot("Arm.R", -0.24 * crouch + 0.45 * leap - 0.20 * land_dip, z0, -0.18 * leap)
    set_rot("LowerArm.R", 0.38 * crouch + 0.25 * leap + 0.32 * land_dip, z0, z0)
    set_rot("Hand.R", -0.18 * leap, z0, z0)

    for side in ("L", "R"):
        set_rot(f"UpperLeg.{side}", -0.45 * crouch + 0.62 * leap - 0.32 * land_dip, z0, z0)
        set_rot(f"LowerLeg.{side}", 0.72 * crouch - 0.30 * leap + 0.52 * land_dip, z0, z0)
        set_rot(f"Foot.{side}", -0.35 * crouch + 0.25 * leap - 0.28 * land_dip, z0, z0)
        set_rot(f"Toe.{side}", 0.18 * crouch + 0.15 * land_dip, z0, z0)

    tail_ids = [idx for idx, r in enumerate(rig.roles) if r == "tail"]
    for i, bi in enumerate(tail_ids):
        whip = _smooth_pulse(u, 0.44 + 0.025 * i, 0.10)
        omega[:, bi] = torch.stack([-0.14 * crouch + 0.22 * whip, z0, -0.18 * whip], dim=-1)

    return root, omega, contacts


def estimate_target_biped_leg_length(rig: DifferentiableRig) -> float:
    """Measure biped leg length strictly from hip/thigh to foot/toes (never averaging arms!)."""
    candidates = [
        ("UpperLeg.L", "Toe.L"),
        ("UpperLeg.R", "Toe.R"),
        ("UpperLeg.L", "Foot.L"),
        ("UpperLeg.R", "Foot.R"),
        ("Thigh.L", "Toes.L"),
        ("Thigh.R", "Toes.R"),
        ("Thigh.L", "Foot.L"),
        ("Thigh.R", "Foot.R"),
        ("Thigh.L", "Shin.L"),
        ("Thigh.R", "Shin.R"),
    ]
    leg_lens: list[float] = []
    for root_b, tip_b in candidates:
        if root_b in rig.bone_idx and tip_b in rig.bone_idx:
            p_top = rig.rest_world[rig.bone_idx[root_b], :3, 3]
            p_bot = rig.rest_world[rig.bone_idx[tip_b], :3, 3]
            dist = float(torch.norm(p_top - p_bot).item())
            leg_lens.append(dist * 1.9 if tip_b.startswith("Shin.") else dist)
    if leg_lens:
        return max(float(np.mean(leg_lens)), 0.25)
    return max(float(rig.height) * 0.45, 0.25)


def _detect_weapon_hands(rig: DifferentiableRig) -> set[str]:
    """Detect which side(s) ('L'/'R') carry a weapon/bow/shield bone descendant in the rig hierarchy."""
    weapon_tokens = ("weapon", "prop_draw", "prop_readyarrow", "bow", "shield", "staff", "sword")
    armed: set[str] = set()
    for i, bn in enumerate(rig.bone_names):
        low = bn.lower()
        if not any(low.startswith(tok) for tok in weapon_tokens):
            continue
        cur = i
        while cur >= 0:
            cname = rig.bone_names[cur]
            if cname.endswith(".L"):
                armed.add("L")
                break
            if cname.endswith(".R"):
                armed.add("R")
                break
            cur = rig.parents[cur]
    return armed


def _quat_mul_np(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    w2, x2, y2, z2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    return np.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        axis=-1,
    )


def _axis_angle_to_quat_np(axis: np.ndarray, angle: np.ndarray | float) -> np.ndarray:
    ax = np.asarray(axis, dtype=np.float64)
    ax = ax / max(float(np.linalg.norm(ax)), 1e-12)
    ang = np.asarray(angle, dtype=np.float64)
    half = 0.5 * ang
    s = np.sin(half)
    c = np.cos(half)
    return np.stack([c, ax[0] * s, ax[1] * s, ax[2] * s], axis=-1)


def _quat_to_axis_angle_np(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    q = np.where(q[..., :1] < 0.0, -q, q)
    q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
    w = np.clip(q[..., 0], -1.0, 1.0)
    xyz = q[..., 1:]
    sin_h = np.linalg.norm(xyz, axis=-1)
    ang = 2.0 * np.arctan2(sin_h, np.maximum(w, 1e-12))
    scale = np.where(sin_h > 1e-7, ang / np.maximum(sin_h, 1e-12), 2.0)
    return (xyz * scale[..., None]).astype(np.float32)


def _biped_empty_arm_omega(
    rig: DifferentiableRig,
    side: str,
    ph_leg: torch.Tensor,
    *,
    fwd_sgn: float,
    drop_rad: float = 1.0,
    swing_amp: float = 0.18,
    elbow_flex: float = 0.13,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Compute anatomically correct upper-arm natural drop + anti-phase sagittal swing from rest world axes.

    Only applies static drop when rest upper arm is nearly horizontal (T-pose). Never adds wrong-axis
    local-Y twist to a sideways bone.
    """
    arm_name = (
        f"Arm.{side}"
        if f"Arm.{side}" in rig.bone_idx
        else (f"UpperArm.{side}" if f"UpperArm.{side}" in rig.bone_idx else None)
    )
    if arm_name is None:
        return None, None
    bi = rig.bone_idx[arm_name]
    R = rig.rest_world[bi, :3, :3].detach().cpu().numpy().astype(np.float64)
    a = R[:, 1]
    a_norm = float(np.linalg.norm(a))
    if a_norm < 1e-6:
        return None, None
    a = a / a_norm

    ph_np = ph_leg.detach().cpu().numpy().astype(np.float64)

    # Check if rest upper arm is nearly horizontal T-pose (|z| < 0.45)
    if abs(float(a[2])) < 0.45:
        out_x = 0.22 if a[0] >= 0.0 else -0.22
        d = np.array([out_x, 0.0, -0.975], dtype=np.float64)
        d = d / float(np.linalg.norm(d))
        cross_ad = np.cross(a, d)
        cn = float(np.linalg.norm(cross_ad))
        if cn > 1e-6:
            axis_w = cross_ad / cn
            axis_loc = R.T @ axis_w
            dot_ad = float(np.clip(np.dot(a, d), -1.0, 1.0))
            max_arc = math.acos(dot_ad)
            eff_drop = min(float(drop_rad), max_arc, 0.96 * float(rig.swing_max[bi].item()))
            q_drop = _axis_angle_to_quat_np(axis_loc, eff_drop)
        else:
            q_drop = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    else:
        q_drop = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

    # Sagittal-plane anti-phase swing mapped cleanly to local frame (opposite sign of same-side hip_pitch).
    swing_axis_loc = R.T @ np.array([1.0, 0.0, 0.0], dtype=np.float64)
    swing_ang = fwd_sgn * float(swing_amp) * np.cos(ph_np)
    q_swing = _axis_angle_to_quat_np(swing_axis_loc, swing_ang)
    # Apply world-mapped sagittal swing on top of static drop
    q_tot = _quat_mul_np(q_swing, np.broadcast_to(q_drop[None, :], q_swing.shape))
    arm_omega = torch.tensor(_quat_to_axis_angle_np(q_tot), dtype=torch.float32)

    # Subtle elbow hinge flex around its local X bend axis (plus small swing follow-through)
    elbow_name = (
        f"LowerArm.{side}"
        if f"LowerArm.{side}" in rig.bone_idx
        else (f"Forearm.{side}" if f"Forearm.{side}" in rig.bone_idx else None)
    )
    elbow_omega = None
    if elbow_name is not None:
        e_bi = rig.bone_idx[elbow_name]
        Re = rig.rest_world[e_bi, :3, :3].detach().cpu().numpy().astype(np.float64)
        e_axis_loc = Re.T @ np.array([1.0, 0.0, 0.0], dtype=np.float64)
        # Positive forward bend keeps forearm naturally bent forward (subtle follow-through)
        e_ang = fwd_sgn * (float(elbow_flex) + 0.05 * np.cos(ph_np))
        elbow_omega = torch.tensor(
            _quat_to_axis_angle_np(_axis_angle_to_quat_np(e_axis_loc, e_ang)),
            dtype=torch.float32,
        )
    return arm_omega, elbow_omega


def build_procedural_biped_walk(
    rig: DifferentiableRig,
    T: int = 48,
    stride_scale: float = 0.88,
    *,
    is_run: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Natural upright bipedal walk/run cycle prior with leg-only stride calibration & geometric arm drop."""
    leg_len = estimate_target_biped_leg_length(rig)
    stride_y = leg_len * stride_scale
    t_norm = torch.linspace(0.0, 1.0, T + 1)[:-1]
    phase = 2.0 * math.pi * t_norm
    z0 = torch.zeros(T)
    fwd_sgn = -1.0 if _biped_faces_neg_y(rig) else 1.0

    # Upright bob & subtle weight shift (run amplifies dynamic motion ONLY, not static arm drop)
    dyn_scale = 1.35 if is_run else 1.0
    bob_amp = (0.044 if is_run else 0.026) * leg_len
    bob_base = (0.028 if is_run else 0.015) * leg_len
    root = torch.zeros((T, 3), dtype=torch.float32)
    root[:, 1] = fwd_sgn * t_norm * stride_y
    root[:, 2] = bob_amp * torch.cos(2.0 * phase) + bob_base
    root[:, 0] = (0.020 * leg_len) * torch.sin(phase)

    omega = torch.zeros((T, rig.n_bones, 3), dtype=torch.float32)

    def set_rot(bn: str, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> None:
        if bn in rig.bone_idx:
            omega[:, rig.bone_idx[bn]] = torch.stack([x, y, z], dim=-1)

    ph_L = phase
    ph_R = phase + math.pi

    def stance(ph: torch.Tensor) -> torch.Tensor:
        thresh = 0.16 if is_run else 0.06
        return torch.sigmoid(-7.0 * (torch.sin(ph) - thresh))

    c_L = stance(ph_L)
    c_R = stance(ph_R)
    contact_cols = []
    for ci, cname in enumerate(rig.contact_names):
        quad = rig.contact_quadrants[ci] if ci < len(rig.contact_quadrants) else _resolve_contact_key(cname)
        contact_cols.append(c_L if "L" in quad else c_R)
    contacts = torch.stack(contact_cols, dim=-1) if contact_cols else torch.zeros((T, 0), dtype=torch.float32)

    for side, ph, sgn in [("L", ph_L, 1.0), ("R", ph_R, -1.0)]:
        swing = F.relu(torch.sin(ph))
        hip_pitch = fwd_sgn * ((-0.38 if is_run else -0.34) * torch.cos(ph) - (0.14 if is_run else 0.09) * swing)
        knee_flex = fwd_sgn * ((0.88 if is_run else 0.68) * swing + (0.08 if is_run else 0.05))
        ankle_pitch = fwd_sgn * ((-0.30 if is_run else -0.24) * swing + 0.14 * torch.cos(ph))
        toe_pitch = fwd_sgn * ((0.24 if is_run else 0.18) * swing)
        for bn in (f"Thigh.{side}", f"UpperLeg.{side}"):
            set_rot(bn, hip_pitch, z0, 0.024 * sgn * torch.sin(ph))
        for bn in (f"Shin.{side}", f"LowerLeg.{side}"):
            set_rot(bn, knee_flex, z0, z0)
        for bn in (f"Foot.{side}", f"HindPaw.{side}"):
            set_rot(bn, ankle_pitch, z0, z0)
        for bn in (f"Toes.{side}", f"Toe.{side}"):
            set_rot(bn, toe_pitch, z0, z0)

    # Upright pelvis & gentle torso counter-rotation
    lean = 0.09 if is_run else 0.03
    set_rot(
        "Hips",
        0.02 * dyn_scale * torch.cos(2.0 * phase),
        0.03 * torch.sin(phase),
        -0.055 * dyn_scale * torch.sin(phase),
    )
    spine_ids = [idx for idx, r in enumerate(rig.roles) if r == "spine"]
    n_sp = max(1, len(spine_ids))
    for bi in spine_ids:
        omega[:, bi] = torch.stack(
            [
                lean * fwd_sgn * torch.ones(T) / n_sp,
                -0.025 * torch.sin(phase) / n_sp,
                0.075 * dyn_scale * torch.sin(phase) / n_sp,
            ],
            dim=-1,
        )
    for bi in [idx for idx, r in enumerate(rig.roles) if r == "neck"]:
        omega[:, bi] = torch.stack([-0.6 * lean * fwd_sgn * torch.ones(T), z0, -0.03 * torch.sin(phase)], dim=-1)
    set_rot("Head", 0.015 * dyn_scale * torch.cos(2.0 * phase), z0, -0.02 * torch.sin(phase))

    # Weapon-aware per-side arm control:
    # - Armed side keeps weapon/bow stabilized (NEVER scaled by run factor!).
    # - Empty-handed T-pose side uses shortest-arc geometric drop (~1.0 rad) + anti-phase sagittal swing!
    armed_sides = _detect_weapon_hands(rig)
    for side, ph_leg in [("L", ph_L), ("R", ph_R)]:
        if side in armed_sides:
            # Gentle bow/weapon stabilization (no wild swing)
            arm_n = f"Arm.{side}" if f"Arm.{side}" in rig.bone_idx else f"UpperArm.{side}"
            el_n = f"LowerArm.{side}" if f"LowerArm.{side}" in rig.bone_idx else f"Forearm.{side}"
            if arm_n in rig.bone_idx:
                sgn_s = 1.0 if side == "L" else -1.0
                set_rot(
                    arm_n, 0.05 * torch.sin(ph_leg + math.pi), 0.28 * sgn_s * torch.ones(T), 0.04 * torch.cos(ph_leg)
                )
            if el_n in rig.bone_idx:
                sgn_s = 1.0 if side == "L" else -1.0
                set_rot(el_n, z0, 0.10 * sgn_s * torch.ones(T), 0.14 * sgn_s * torch.ones(T))
        else:
            arm_om, elbow_om = _biped_empty_arm_omega(
                rig,
                side,
                ph_leg,
                fwd_sgn=fwd_sgn,
                drop_rad=1.0,
                swing_amp=0.34 if is_run else 0.22,
                elbow_flex=0.22 if is_run else 0.13,
            )
            arm_n = f"Arm.{side}" if f"Arm.{side}" in rig.bone_idx else f"UpperArm.{side}"
            el_n = f"LowerArm.{side}" if f"LowerArm.{side}" in rig.bone_idx else f"Forearm.{side}"
            if arm_om is not None and arm_n in rig.bone_idx:
                omega[:, rig.bone_idx[arm_n]] = arm_om
            if elbow_om is not None and el_n in rig.bone_idx:
                omega[:, rig.bone_idx[el_n]] = elbow_om

    stride_vec = torch.tensor([0.0, fwd_sgn * stride_y, 0.0], dtype=torch.float32)
    return root, omega, contacts, stride_vec


def build_procedural_biped_run(
    rig: DifferentiableRig,
    T: int = 36,
    stride_scale: float = 0.96,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Energetic upright bipedal jog/run cycle prior (scales dynamic swing ONLY, never static arm drop)."""
    return build_procedural_biped_walk(rig, T=T, stride_scale=stride_scale, is_run=True)


def _biped_faces_neg_y(rig: DifferentiableRig) -> bool:
    """Detect whether a bipedal character's toes/feet point toward -Y (common Blender glTF import convention)."""
    for f_n, t_n in [("Foot.L", "Toes.L"), ("Foot.R", "Toes.R"), ("Foot.L", "Toe.L")]:
        if f_n in rig.bone_idx and t_n in rig.bone_idx:
            fy = float(rig.rest_world[rig.bone_idx[f_n], 1, 3].item())
            ty = float(rig.rest_world[rig.bone_idx[t_n], 1, 3].item())
            if abs(ty - fy) > 1e-3:
                return ty < fy
    return False


def _resolve_contact_key(cname: str, quadrant: str | None = None) -> str:
    if quadrant in ("FL", "FR", "HL", "HR", "L", "R"):
        return quadrant
    low = cname.lower()
    is_front = any(k in low for k in ("hand", "front", "arm", "paw_f"))
    is_left = (".l" in low) or ("_l" in low) or low.endswith("l")
    if is_front and is_left:
        return "FL"
    if is_front:
        return "FR"
    return "HL" if is_left else "HR"


def _compute_retarget_input_fingerprint(
    ext_clip: dict[str, Any],
    *,
    limb_scale_ratio: float,
) -> str:
    h = hashlib.sha256()
    meta = {
        "source_rig": str(ext_clip.get("source_rig", "")),
        "fps": float(ext_clip.get("fps", 24.0)),
        "is_loop": bool(ext_clip.get("is_loop", True)),
        "stride_norm": float(ext_clip.get("stride_norm", 0.0)),
        "limb_scale_ratio": float(limb_scale_ratio),
    }
    h.update(json.dumps(meta, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    _hash_array_into(h, "root_norm", np.asarray(ext_clip["root_norm"], dtype=np.float32))
    for section in ("ee_offsets_norm", "contacts", "chain_rotations"):
        sec_dict = ext_clip.get(section, {})
        h.update(section.encode("utf-8"))
        for k in sorted(sec_dict.keys()):
            _hash_array_into(h, str(k), np.asarray(sec_dict[k], dtype=np.float32))
    return h.hexdigest()


def retarget_normalized_clip_to_rig(
    rig: DifferentiableRig,
    ext_clip: dict[str, Any],
    *,
    n_harmonics: int = 6,
    n_adam_steps: int = 260,
    n_lbfgs_steps: int = 45,
    limb_scale_ratio: float = 0.82,
    adaptive_budget: bool = False,
    spectral_warmup: bool = True,
    physics_gate_thresholds: dict[str, float] | None = None,
    warm_start_cache: TrajectoryWarmStartCache | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor, dict[str, Any]]:
    """Topology-aware cross-morphology 3D retargeting directly inside the differentiable solver.

    Distributes semantic axial rotations across arbitrary spine/neck/head/tail chain lengths and
    maps normalized 3D foot trajectories to the target rig's contact limbs while enforcing exact
    ConvexHull floor safety, stance foot-lock, capsule self-collision, and Swing-Twist cones.
    """
    t0 = time.perf_counter()
    device = rig.device
    root_norm = np.asarray(ext_clip["root_norm"], dtype=np.float32)
    T = int(root_norm.shape[0])
    fps = float(ext_clip.get("fps", 24.0))
    is_loop = bool(ext_clip.get("is_loop", True))

    tgt_leg_len = estimate_target_leg_length(rig)
    scale = tgt_leg_len * limb_scale_ratio
    stride_norm = float(ext_clip.get("stride_norm", 0.0))
    stride_y = stride_norm * scale
    stride_vec = torch.tensor([0.0, stride_y, 0.0], dtype=torch.float32, device=device) if stride_y > 1e-5 else None

    init_root = torch.tensor(root_norm, dtype=torch.float32, device=device) * scale
    init_omega = torch.zeros((T, rig.n_bones, 3), dtype=torch.float32, device=device)

    chain_rotations = ext_clip.get("chain_rotations", {})

    def distribute_chain(role_name: str, key_candidates: tuple[str, ...], phase_lag: float = 0.0) -> None:
        raw = None
        for k in key_candidates:
            if k in chain_rotations:
                raw = chain_rotations[k]
                break
        if raw is None:
            return
        chain_ids = [i for i, r in enumerate(rig.roles) if r == role_name]
        if not chain_ids:
            return
        n_seg = len(chain_ids)
        tot = torch.tensor(np.asarray(raw, dtype=np.float32), dtype=torch.float32, device=device)
        for idx, bi in enumerate(chain_ids):
            if phase_lag > 0.0 and is_loop:
                shift = int(round(idx * phase_lag))
                seg_rot = torch.roll(tot, shifts=shift, dims=0) / n_seg
            else:
                seg_rot = tot / n_seg
            init_omega[:, bi] = seg_rot

    distribute_chain("pelvis", ("pelvis",))
    distribute_chain("spine", ("spine", "spine_total"))
    distribute_chain("neck", ("neck", "neck_total"))
    distribute_chain("head", ("head",))
    distribute_chain("tail", ("tail", "tail_total"), phase_lag=1.2)

    contacts_list: list[torch.Tensor] = []
    target_ee_world: list[torch.Tensor] = []
    rig.sync_contact_pads(verify_content=True)
    with torch.no_grad():
        wR0, wt0, _ = rig.fk(
            torch.zeros((1, 3), device=device),
            torch.zeros((1, rig.n_bones, 3), device=device),
        )
        rest_pads = rig.contact_pad_world_points(wR0, wt0)

    ee_offsets = ext_clip.get("ee_offsets_norm", {})
    ext_contacts = ext_clip.get("contacts", {})
    for ci, cname in enumerate(rig.contact_names):
        quad = rig.contact_quadrants[ci] if ci < len(rig.contact_quadrants) else None
        sk = _resolve_contact_key(cname, quadrant=quad)
        cw = torch.tensor(np.asarray(ext_contacts.get(sk, np.zeros(T)), dtype=np.float32), device=device)
        contacts_list.append(cw)
        if rest_pads[ci].shape[1] > 0:
            rest_center = rest_pads[ci][0].mean(dim=0)
        else:
            rest_center = torch.zeros((3,), dtype=torch.float32, device=device)
        off_np = np.asarray(ee_offsets.get(sk, np.zeros((T, 3))), dtype=np.float32)
        off = torch.tensor(off_np, dtype=torch.float32, device=device) * scale
        lin_y = torch.zeros((T, 3), dtype=torch.float32, device=device)
        if stride_vec is not None:
            lin_y[:, 1] = torch.linspace(0.0, stride_y, T + 1, device=device)[:-1]
        tgt_p = rest_center.unsqueeze(0) + lin_y + off
        tgt_p[:, 2] = torch.clamp(tgt_p[:, 2], min=rig.z_floor + 0.02)
        target_ee_world.append(tgt_p)

    contacts = torch.stack(contacts_list, dim=-1) if contacts_list else torch.zeros((T, 0), device=device)
    target_ee_stack = torch.stack(target_ee_world, dim=1) if target_ee_world else None

    # Hoist all loop-invariant tensors, masks, and stride pads outside compute_loss().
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

    axial_mask = torch.tensor(
        [r in ("pelvis", "spine", "neck", "head", "tail") for r in rig.roles],
        dtype=torch.bool,
        device=device,
    )
    non_axial_mask = ~axial_mask
    has_axial = bool(axial_mask.any().item())
    has_non_axial = bool(non_axial_mask.any().item())
    init_omega_axial = init_omega[:, axial_mask] if has_axial else None
    init_root_z = init_root[:, 2]

    stride_pad_root: torch.Tensor | None = None
    stride_pad_xy: torch.Tensor | None = None
    if is_loop and stride_vec is not None:
        stride_pad_root = torch.zeros((T, 3), dtype=torch.float32, device=device)
        stride_pad_root[-1] = stride_vec
        stride_pad_xy = torch.zeros((T, 1, 1, 2), dtype=torch.float32, device=device)
        stride_pad_xy[-1, 0, 0] = stride_vec[:2]

    cw_active: torch.Tensor | None = contacts if contacts.shape[1] > 0 else None
    cw_pair: torch.Tensor | None = None
    if cw_active is not None:
        if is_loop:
            cw_pair = cw_active * torch.roll(cw_active, -1, 0)
        elif T > 1:
            cw_pair = cw_active[:-1] * cw_active[1:]

    K = min(n_harmonics, max(2, T // 4)) if is_loop else 0
    retarget_weights = {
        "ee": 18.0,
        "axial": 12.0,
        "root_z": 6.0,
        "limb_reg": 0.15,
        "floor": 3000.0,
        "stance_z": 700.0,
        "foot_slip": 4500.0,
        "self_col": 2500.0,
        "anat": 300.0,
        "hinge_off": 60.0,
    }
    cache_key: tuple[str, str, str, str] | None = None
    cache_hit = False
    cached_entry: dict[str, Any] | None = None
    if warm_start_cache is not None:
        cache_key = warm_start_cache.make_key(
            rig.rig_fingerprint(),
            _compute_retarget_input_fingerprint(ext_clip, limb_scale_ratio=limb_scale_ratio),
            compute_constraint_version(retarget_weights, physics_gate_thresholds=physics_gate_thresholds),
            compute_solver_fingerprint(
                solver_name="retarget_normalized_clip_to_rig",
                n_harmonics=K if is_loop else 0,
                is_loop=is_loop,
                device_type=str(device.type),
                n_adam_steps=n_adam_steps,
                n_lbfgs_steps=n_lbfgs_steps,
                adaptive_budget=adaptive_budget,
                spectral_warmup=spectral_warmup,
                fk_mode=f"{rig.fk_mode}:{'layered' if rig.use_layered_fk else 'serial'}",
                fps=fps,
            ),
        )
        cached_entry = warm_start_cache.get(cache_key)
        cache_hit = cached_entry is not None

    m_full = (1 + 2 * K) if is_loop else 0
    k_low = min(3, K - 1) if (is_loop and K >= 5) else K
    m_low = (1 + 2 * k_low) if is_loop else 0
    use_spectral_warmup = False
    promoted_step: int | None = None
    warmup_max_steps = 0

    split_fourier = False
    c_root_lo: torch.Tensor | None = None
    c_root_hi: torch.Tensor | None = None
    c_joint_lo: torch.Tensor | None = None
    c_joint_hi: torch.Tensor | None = None
    c_root: torch.Tensor | None = None
    c_joint: torch.Tensor | None = None

    if is_loop:
        Phi = build_fourier_basis(T, K, device)
        Phi_pinv = torch.linalg.pinv(Phi)
        t_frac = torch.linspace(0.0, 1.0, T + 1, device=device)[:-1].unsqueeze(-1)
        lin_stride = t_frac * stride_vec.unsqueeze(0) if stride_vec is not None else torch.zeros((T, 3), device=device)
        k_orders = [0.0] + [float(k**4) for k in range(1, K + 1) for _ in range(2)]
        k4_w = torch.tensor(k_orders, dtype=torch.float32, device=device)
        k4_r = k4_w[:, None]
        k4_j = k4_w[:, None, None]

        if cache_hit and cached_entry is not None:
            c_root_init = cached_entry["c_root"].to(device=device, dtype=torch.float32)
            c_joint_init = cached_entry["c_joint"].to(device=device, dtype=torch.float32)
        else:
            with torch.no_grad():
                c_root_init = Phi_pinv @ (init_root - lin_stride)
                c_joint_init = torch.einsum("mt,tbd->mbd", Phi_pinv, init_omega)

        if adaptive_budget and spectral_warmup and K >= 5 and n_adam_steps >= 100 and not cache_hit:
            with torch.no_grad():
                hf_amp_joint = float(c_joint_init[m_low:].abs().max().item()) if c_joint_init.shape[0] > m_low else 0.0
                hf_amp_root = float(c_root_init[m_low:].abs().max().item()) if c_root_init.shape[0] > m_low else 0.0
                hf_energy = float(c_joint_init[m_low:].pow(2).sum().item() + c_root_init[m_low:].pow(2).sum().item())
                tot_energy = float(c_joint_init[1:].pow(2).sum().item() + c_root_init[1:].pow(2).sum().item())
                hf_ratio = hf_energy / max(tot_energy, 1e-8)
                use_spectral_warmup = not (hf_amp_joint > 0.08 or hf_amp_root > 0.05 or hf_ratio > 0.12)

        warmup_max_steps = max(16, int(round(0.15 * n_adam_steps))) if use_spectral_warmup else 0
        if use_spectral_warmup and m_low < m_full:
            split_fourier = True
            c_root_lo = c_root_init[:m_low].clone().detach().requires_grad_(True)
            c_root_hi = c_root_init[m_low:].clone().detach().requires_grad_(False)
            c_joint_lo = c_joint_init[:m_low].clone().detach().requires_grad_(True)
            c_joint_hi = c_joint_init[m_low:].clone().detach().requires_grad_(False)
            opt_params = [c_root_lo, c_joint_lo]
        else:
            c_root = c_root_init.clone().detach().requires_grad_(True)
            c_joint = c_joint_init.clone().detach().requires_grad_(True)
            opt_params = [c_root, c_joint]

        def decode() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            if (
                split_fourier
                and c_root_lo is not None
                and c_root_hi is not None
                and c_joint_lo is not None
                and c_joint_hi is not None
            ):
                c_r = torch.cat([c_root_lo, c_root_hi], dim=0)
                c_j = torch.cat([c_joint_lo, c_joint_hi], dim=0)
            else:
                c_r = c_root  # type: ignore[assignment]
                c_j = c_joint  # type: ignore[assignment]
            return (Phi @ c_r) + lin_stride, torch.einsum("tm,mbd->tbd", Phi, c_j), c_r, c_j
    else:
        if cache_hit and cached_entry is not None:
            c_root = cached_entry["c_root"].to(device=device, dtype=torch.float32).clone().detach().requires_grad_(True)
            c_joint = (
                cached_entry["c_joint"].to(device=device, dtype=torch.float32).clone().detach().requires_grad_(True)
            )
        else:
            c_root = init_root.clone().detach().requires_grad_(True)
            c_joint = init_omega.clone().detach().requires_grad_(True)
        k4_r = None
        k4_j = None
        opt_params = [c_root, c_joint]

        def decode() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            return c_root, c_joint, zero_scalar, zero_scalar  # type: ignore[return-value]

    require_contact_evidence = True
    last_evidence: dict[str, Any] = {"passed": False}

    def compute_loss(*, collect_evidence: bool = False) -> torch.Tensor:
        nonlocal last_evidence
        rp, jo, cr_cur, cj_cur = decode()
        wR, wt, wtail = rig.fk(rp, jo)
        pads_packed, fg = rig.eval_contact_pads_and_floor_guard(wR, wt)

        pen_pads, stance_z, slip, l_ee, pad_ev = compute_batched_pad_losses(
            rig,
            pads_packed,
            cw_active,
            cw_pair,
            is_loop=is_loop,
            stride_pad_xy=stride_pad_xy,
            zero_scalar=zero_scalar,
            target_ee_stack=target_ee_stack,
            compute_evidence=collect_evidence,
            fps_ref=fps,
        )

        l_axial = (
            F.huber_loss(jo[:, axial_mask], init_omega_axial, delta=0.10)
            if (has_axial and init_omega_axial is not None)
            else zero_scalar
        )
        l_root_z = F.huber_loss(rp[:, 2], init_root_z, delta=0.05) + 2.0 * rp[:, 0].pow(2).mean()
        l_limb_reg = 0.15 * jo[:, non_axial_mask].pow(2).mean() if has_non_axial else zero_scalar

        if is_loop:
            r_n = torch.roll(rp, -1, 0)
            if stride_pad_root is not None:
                r_n = r_n + stride_pad_root
            rv = r_n - rp
            ra = torch.roll(rv, -1, 0) - rv
            rj = torch.roll(ra, -1, 0) - ra
            qv = torch.roll(jo, -1, 0) - jo
            qa = torch.roll(qv, -1, 0) - qv
            qj = torch.roll(qa, -1, 0) - qa
            # Spectral regularizer uses the exact decoded (frozen high-freq during warmup) coefficients.
            l_sp = 0.004 * ((k4_r * cr_cur.pow(2)).mean() + (k4_j * cj_cur.pow(2)).mean())  # type: ignore[operator]
        else:
            rv = rp[1:] - rp[:-1]
            ra = rv[1:] - rv[:-1]
            rj = ra[1:] - ra[:-1]
            qv = jo[1:] - jo[:-1]
            qa = qv[1:] - qv[:-1]
            qj = qa[1:] - qa[:-1]
            l_sp = zero_scalar

        l_sm = (
            0.2 * (rv.pow(2).mean() + qv.pow(2).mean())
            + 3.0 * (ra.pow(2).mean() + qa.pow(2).mean())
            + 10.0 * (rj.pow(2).mean() + qj.pow(2).mean())
        )

        pen_hull = (
            F.relu(rig.z_floor - fg[..., 2]).pow(2).sum(dim=-1).mean()
            if (fg is not None and fg.shape[1] > 0)
            else zero_scalar
        )
        pen_bones = F.relu(rig.z_floor - wt[:, 1:, 2]).pow(2).sum(dim=-1).mean()
        if has_col and col_p is not None and col_q is not None and col_min_dists_u0 is not None:
            dists = batch_segment_distance(wt[:, col_p], wtail[:, col_p], wt[:, col_q], wtail[:, col_q])
            pen_col_t = F.relu(col_min_dists_u0 - dists)
            pen_col = pen_col_t.pow(2).sum(dim=-1).mean()
        else:
            pen_col_t = None
            pen_col = zero_scalar

        sw, tw, sw_xz = swing_twist_angles_y(jo[:, 1:])
        sw_ex = F.relu(sw - swing_max_child)
        tw_ex = F.relu(tw - twist_hi) + F.relu(twist_lo - tw)
        l_anat = 300.0 * (sw_ex.pow(2).sum(dim=-1).mean() + tw_ex.pow(2).sum(dim=-1).mean())
        if has_hinge:
            l_anat = l_anat + 60.0 * sw_xz[:, hinge_mask, 1].pow(2).sum(dim=-1).mean()

        if collect_evidence:
            with torch.no_grad():
                z_candidates: list[float] = []
                if wt.shape[1] > 1:
                    z_candidates.append(float(wt[:, 1:, 2].min().item()))
                    z_candidates.append(float(wtail[:, 1:, 2].min().item()))
                elif wt.shape[1] == 1:
                    z_candidates.append(float(wt[:, 0, 2].min().item()))
                    z_candidates.append(float(wtail[:, 0, 2].min().item()))
                if pad_ev["pad_min_z"] is not None:
                    z_candidates.append(float(pad_ev["pad_min_z"]))
                if fg is not None and fg.numel() > 0:
                    z_candidates.append(float(fg[..., 2].min().item()))
                min_z = min(z_candidates) if z_candidates else rig.z_floor
                max_floor_pen_mm = max(0.0, (rig.z_floor - min_z) * 1000.0)
                max_col_mm = (
                    float(pen_col_t.max().item() * 1000.0) if (pen_col_t is not None and pen_col_t.numel() > 0) else 0.0
                )
                if sw_ex.numel() > 0:
                    max_anat_deg = float(max(sw_ex.max().item(), tw_ex.max().item()) * 180.0 / math.pi)
                else:
                    max_anat_deg = 0.0
                if is_loop:
                    loop_ev = evaluate_loop_continuity_residuals(rp, jo, root_motion_stride=stride_vec)
                    wrap_acc_mm: float | None = loop_ev["wrap_root_acc_mm"]
                    wrap_rot_deg: float | None = loop_ev["wrap_rot_step_max_deg"]
                    wrap_rot_lim: float | None = loop_ev["wrap_rot_limit_deg"]
                else:
                    wrap_acc_mm = None
                    wrap_rot_deg = None
                    wrap_rot_lim = None
                _, ev = evaluate_physics_evidence(
                    max_floor_pen_mm=max_floor_pen_mm,
                    max_self_collision_mm=max_col_mm,
                    max_anat_limit_viol_deg=max_anat_deg,
                    mean_stance_hover_mm=pad_ev["mean_stance_hover_mm"],
                    p95_foot_slip_mms=pad_ev["p95_foot_slip_mms"],
                    contact_coverage_complete=pad_ev["contact_coverage_complete"],
                    require_contact_evidence=require_contact_evidence,
                    wrap_root_acc_mm=wrap_acc_mm,
                    wrap_rot_step_max_deg=wrap_rot_deg,
                    wrap_rot_limit_deg=wrap_rot_lim,
                    thresholds=physics_gate_thresholds,
                )
                last_evidence = ev

        return (
            18.0 * l_ee
            + 12.0 * l_axial
            + 6.0 * l_root_z
            + l_limb_reg
            + l_sm
            + l_sp
            + 3000.0 * (pen_hull + pen_pads + pen_bones)
            + 700.0 * stance_z
            + 4500.0 * slip
            + 2500.0 * pen_col
            + l_anat
        )

    min_full_adam_steps = (
        max(30, int(round(0.22 * n_adam_steps))) if not cache_hit else max(15, int(round(0.10 * n_adam_steps)))
    )
    controller = AdaptiveConvergenceController(
        enabled=adaptive_budget,
        total_steps=n_adam_steps,
        min_steps=(warmup_max_steps + min_full_adam_steps) if use_spectral_warmup else min_full_adam_steps,
        check_interval=10,
        rel_tol=0.025 if n_lbfgs_steps > 0 else 0.01,
        abs_tol=2.0e-3 if n_lbfgs_steps > 0 else 5.0e-4,
        patience=2,
    )

    adam_steps_run = 0
    high_modes_active = not split_fourier

    def _promote_high_modes(
        opt_ref: torch.optim.Optimizer, sched_ref: torch.optim.lr_scheduler.CosineAnnealingLR, step_mark: int
    ) -> None:
        nonlocal high_modes_active, promoted_step
        if high_modes_active:
            return
        if c_root_hi is not None and c_joint_hi is not None:
            c_root_hi.requires_grad_(True)
            c_joint_hi.requires_grad_(True)
            cur_lr = float(opt_ref.param_groups[0]["lr"])
            opt_ref.add_param_group({"params": [c_root_hi, c_joint_hi], "lr": cur_lr})
            sched_ref.base_lrs.append(float(sched_ref.base_lrs[0]))
            opt_params.extend([c_root_hi, c_joint_hi])
        high_modes_active = True
        promoted_step = step_mark
        controller.min_steps = step_mark + min_full_adam_steps

    if n_adam_steps > 0:
        opt = torch.optim.Adam(opt_params, lr=0.04)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_adam_steps, eta_min=0.002)
        warmup_prev_loss: float | None = None
        for step_idx in range(n_adam_steps):
            if split_fourier and not high_modes_active and step_idx >= warmup_max_steps:
                _promote_high_modes(opt, sched, step_idx)

            check_now = high_modes_active and controller.should_check(step_idx)
            opt.zero_grad()
            loss = compute_loss(collect_evidence=False)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(opt_params, 5.0)
            opt.step()
            sched.step()
            adam_steps_run = step_idx + 1

            if split_fourier and not high_modes_active and adam_steps_run >= 20 and (adam_steps_run % 10 == 0):
                lv = float(loss.item())
                if warmup_prev_loss is not None and math.isfinite(lv):
                    rel_w = (warmup_prev_loss - lv) / max(abs(warmup_prev_loss), 1e-6)
                    if rel_w < 3.0e-3:
                        _promote_high_modes(opt, sched, adam_steps_run)
                warmup_prev_loss = lv
            elif check_now:
                with torch.no_grad():
                    post_loss = float(compute_loss(collect_evidence=True).item())
                if controller.observe(step_idx, post_loss, bool(last_evidence.get("passed", False)), last_evidence):
                    break

        if split_fourier and not high_modes_active:
            _promote_high_modes(opt, sched, adam_steps_run)

    if (
        split_fourier
        and c_root_lo is not None
        and c_root_hi is not None
        and c_joint_lo is not None
        and c_joint_hi is not None
    ):
        c_root = torch.cat([c_root_lo.detach(), c_root_hi.detach()], dim=0).requires_grad_(True)
        c_joint = torch.cat([c_joint_lo.detach(), c_joint_hi.detach()], dim=0).requires_grad_(True)
        split_fourier = False
        opt_params = [c_root, c_joint]

    def _run_lbfgs_full(max_iters: int) -> None:
        nonlocal lbfgs_evals_run
        lbfgs_full = torch.optim.LBFGS(opt_params, lr=0.9, max_iter=max_iters, line_search_fn="strong_wolfe")

        def closure_full() -> torch.Tensor:
            nonlocal lbfgs_evals_run
            lbfgs_full.zero_grad()
            loss = compute_loss()
            loss.backward()
            lbfgs_evals_run += 1
            return loss

        lbfgs_full.step(closure_full)

    lbfgs_evals_run = 0
    lbfgs_early_stopped = False
    lbfgs_iters_done = 0
    if n_lbfgs_steps > 0:
        if not adaptive_budget or not controller.converged or n_lbfgs_steps < 20:
            _run_lbfgs_full(n_lbfgs_steps)
            lbfgs_iters_done = n_lbfgs_steps
        else:
            chunk_iter = 10
            lbfgs = torch.optim.LBFGS(opt_params, lr=0.9, max_iter=chunk_iter, line_search_fn="strong_wolfe")

            def closure_chunk() -> torch.Tensor:
                nonlocal lbfgs_evals_run
                lbfgs.zero_grad()
                loss = compute_loss()
                loss.backward()
                lbfgs_evals_run += 1
                return loss

            with torch.no_grad():
                prev_lbfgs_loss = float(compute_loss(collect_evidence=True).item())
            while lbfgs_iters_done < n_lbfgs_steps:
                rem = n_lbfgs_steps - lbfgs_iters_done
                step_chunk = min(chunk_iter, rem)
                lbfgs.param_groups[0]["max_iter"] = step_chunk
                lbfgs.step(closure_chunk)
                lbfgs_iters_done += step_chunk
                with torch.no_grad():
                    cur_lbfgs_loss = float(compute_loss(collect_evidence=True).item())
                abs_imp = prev_lbfgs_loss - cur_lbfgs_loss
                rel_imp = abs_imp / max(abs(prev_lbfgs_loss), 1e-6)
                prev_lbfgs_loss = cur_lbfgs_loss
                if (
                    bool(last_evidence.get("passed", False))
                    and math.isfinite(cur_lbfgs_loss)
                    and (rel_imp < 0.01 or abs_imp < 5.0e-4)
                ):
                    lbfgs_early_stopped = lbfgs_iters_done < n_lbfgs_steps
                    break

    with torch.no_grad():
        final_loss = float(compute_loss(collect_evidence=True).item())

    if (
        adaptive_budget
        and (controller.early_stopped or lbfgs_early_stopped)
        and not bool(last_evidence.get("passed", False))
    ):
        rem_adam = n_adam_steps - adam_steps_run
        if rem_adam > 0:
            opt_rem = torch.optim.Adam(opt_params, lr=0.015)
            sched_rem = torch.optim.lr_scheduler.CosineAnnealingLR(opt_rem, T_max=max(1, rem_adam), eta_min=0.002)
            for _ in range(rem_adam):
                opt_rem.zero_grad()
                loss = compute_loss(collect_evidence=False)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(opt_params, 5.0)
                opt_rem.step()
                sched_rem.step()
                adam_steps_run += 1
        rem_lbfgs = n_lbfgs_steps - lbfgs_iters_done
        if rem_lbfgs > 0:
            _run_lbfgs_full(rem_lbfgs)
            lbfgs_iters_done += rem_lbfgs
        controller.early_stopped = False
        lbfgs_early_stopped = False
        with torch.no_grad():
            final_loss = float(compute_loss(collect_evidence=True).item())

    elapsed = round(time.perf_counter() - t0, 3)
    with torch.no_grad():
        rp_out, jo_out, _, _ = decode()

    cache_stored = False
    if (
        warm_start_cache is not None
        and cache_key is not None
        and math.isfinite(final_loss)
        and bool(last_evidence.get("passed", False))
        and c_root is not None
        and c_joint is not None
    ):
        warm_start_cache.put(
            cache_key,
            {
                "c_root": c_root.detach().cpu().clone(),
                "c_joint": c_joint.detach().cpu().clone(),
                "final_loss": final_loss,
            },
        )
        cache_stored = True

    metrics = compute_motion_metrics(
        rig,
        rp_out,
        jo_out,
        contacts if contacts.shape[1] > 0 else None,
        fps=fps,
        is_loop=is_loop,
        root_motion_stride=stride_vec,
    )
    metrics["solve_sec"] = elapsed
    metrics["source_rig"] = str(ext_clip.get("source_rig", "external_clip"))
    metrics["target_leg_len_m"] = round(tgt_leg_len, 3)
    metrics["retargeted_stride_m"] = round(stride_y, 3)
    metrics["solver_budget"] = {
        "execution_mode": "adaptive" if adaptive_budget else "fixed",
        "fk_mode": "layered" if rig.use_layered_fk else "serial",
        "n_bones": rig.n_bones,
        "n_fk_layers": rig.n_fk_layers,
        "fps": float(fps),
        "adaptive_budget": bool(adaptive_budget),
        "spectral_warmup_used": bool(use_spectral_warmup),
        "spectral_promoted_step": promoted_step,
        "adam_steps_budget": int(n_adam_steps),
        "adam_steps_executed": int(adam_steps_run),
        "adam_early_stopped": bool(controller.early_stopped),
        "lbfgs_steps_budget": int(n_lbfgs_steps),
        "lbfgs_evals_executed": int(lbfgs_evals_run),
        "lbfgs_early_stopped": bool(lbfgs_early_stopped),
        "fallback_to_full_budget": bool(adaptive_budget and not controller.early_stopped and not lbfgs_early_stopped),
        "physics_evidence": dict(last_evidence),
        "cache_hit": bool(cache_hit),
        "cache_stored": bool(cache_stored),
    }
    return rp_out.detach(), jo_out.detach(), stride_vec, contacts.detach(), metrics
