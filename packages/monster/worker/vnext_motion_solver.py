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

import hashlib
import json
import math
import time
import zipfile
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

# Empirical CPU crossover thresholds for topology-layered batched FK vs serial traversal.
# Pure chains (avg_width == 1.0) and small skeletons (<16 bones or <8 saved serial steps)
# incur gather/cat allocation overhead on CPU and stay on the direct serial path.
LAYERED_FK_CPU_MIN_BONES = 16
LAYERED_FK_CPU_MIN_SAVED_STEPS = 8
LAYERED_FK_CPU_MIN_AVG_WIDTH = 1.8

SOLVER_CONSTRAINT_VERSION = "vnext_physics_v1"
SOLVER_FINGERPRINT_VERSION = "vnext_b4_layered_fk_v1"

# Strict physical residual thresholds required (jointly with loss plateau) before early convergence.
# All thresholds are strictly tighter than or equal to the 10-gate production acceptance contract
# (G06 floor <= 3.0mm, G07 seam continuity, G08 col <= 5.0mm, G09 anat <= 1.0deg, G10 hover <= 2.5mm & slip <= 35mm/s).
DEFAULT_PHYSICS_EVIDENCE_THRESHOLDS: dict[str, float] = {
    "max_floor_pen_mm": 1.5,
    "max_self_collision_mm": 1.0,
    "max_anat_limit_viol_deg": 0.5,
    "mean_stance_hover_mm": 2.5,
    "p95_foot_slip_mms": 25.0,
    "wrap_root_acc_mm": 4.0,
}


def _hash_array_into(hasher: "hashlib._Hash", name: str, arr: np.ndarray | torch.Tensor | None) -> None:
    hasher.update(name.encode("utf-8"))
    if arr is None:
        hasher.update(b"<None>")
        return
    if isinstance(arr, torch.Tensor):
        np_arr = arr.detach().cpu().contiguous().numpy()
    else:
        np_arr = np.ascontiguousarray(arr)
    hasher.update(str(np_arr.dtype).encode("utf-8"))
    hasher.update(str(np_arr.shape).encode("utf-8"))
    hasher.update(np_arr.tobytes())


def _clone_cache_value(val: Any) -> Any:
    """Recursively deep-copy cache payloads and detach/clone tensors to prevent external mutation."""
    if isinstance(val, torch.Tensor):
        return val.detach().cpu().clone()
    if isinstance(val, np.ndarray):
        return np.array(val, copy=True)
    if isinstance(val, dict):
        return {k: _clone_cache_value(v) for k, v in val.items()}
    if isinstance(val, list):
        return [_clone_cache_value(v) for v in val]
    if isinstance(val, tuple):
        return tuple(_clone_cache_value(v) for v in val)
    return val


class TrajectoryWarmStartCache:
    """Bounded LRU warm-start cache strictly keyed by (rig, input, constraint, solver) fingerprints."""

    def __init__(self, max_entries: int = 16) -> None:
        self.max_entries = max(1, int(max_entries))
        self._store: OrderedDict[tuple[str, str, str, str], dict[str, Any]] = OrderedDict()
        self.hits = 0
        self.misses = 0

    @staticmethod
    def make_key(
        rig_fingerprint: str,
        input_fingerprint: str,
        constraint_version: str,
        solver_fingerprint: str,
    ) -> tuple[str, str, str, str]:
        return (
            str(rig_fingerprint),
            str(input_fingerprint),
            str(constraint_version),
            str(solver_fingerprint),
        )

    def get(self, key: tuple[str, str, str, str]) -> dict[str, Any] | None:
        entry = self._store.get(key)
        if entry is None:
            self.misses += 1
            return None
        self._store.move_to_end(key)
        self.hits += 1
        return _clone_cache_value(entry)

    def put(self, key: tuple[str, str, str, str], payload: dict[str, Any]) -> None:
        self._store[key] = _clone_cache_value(payload)
        self._store.move_to_end(key)
        while len(self._store) > self.max_entries:
            self._store.popitem(last=False)

    def clear(self) -> None:
        self._store.clear()

    def __len__(self) -> int:
        return len(self._store)


def compute_trajectory_input_fingerprint(
    obs_root_pos: torch.Tensor,
    obs_joint_omega: torch.Tensor,
    contact_weights: torch.Tensor | None = None,
    *,
    is_loop: bool = True,
    root_motion_stride: torch.Tensor | None = None,
    obs_joint_positions: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> str:
    h = hashlib.sha256()
    h.update(f"is_loop={int(bool(is_loop))}".encode("utf-8"))
    _hash_array_into(h, "obs_root_pos", obs_root_pos)
    _hash_array_into(h, "obs_joint_omega", obs_joint_omega)
    _hash_array_into(h, "contact_weights", contact_weights)
    _hash_array_into(h, "root_motion_stride", root_motion_stride)
    if obs_joint_positions is not None:
        _hash_array_into(h, "obs_joint_pos_t", obs_joint_positions[0])
        _hash_array_into(h, "obs_joint_pos_tail", obs_joint_positions[1])
    else:
        h.update(b"obs_joint_positions=<None>")
    return h.hexdigest()


def compute_constraint_version(
    weights: dict[str, float],
    *,
    base_version: str = SOLVER_CONSTRAINT_VERSION,
    physics_gate_thresholds: dict[str, float] | None = None,
) -> str:
    payload = {
        "base": str(base_version),
        "weights": {str(k): float(v) for k, v in sorted(weights.items())},
        "thresholds": (
            {str(k): float(v) for k, v in sorted(physics_gate_thresholds.items())} if physics_gate_thresholds else {}
        ),
    }
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()[:16]
    return f"{base_version}:{digest}"


def compute_solver_fingerprint(
    *,
    solver_name: str,
    n_harmonics: int,
    is_loop: bool,
    device_type: str,
    n_adam_steps: int = 0,
    n_lbfgs_steps: int = 0,
    adaptive_budget: bool = False,
    spectral_warmup: bool = False,
    fk_mode: str = "auto",
    fps: float = 24.0,
    solver_version: str = SOLVER_FINGERPRINT_VERSION,
    extra: dict[str, Any] | None = None,
) -> str:
    payload = {
        "solver": str(solver_name),
        "version": str(solver_version),
        "n_harmonics": int(n_harmonics),
        "is_loop": bool(is_loop),
        "device_type": str(device_type),
        "n_adam_steps": int(n_adam_steps),
        "n_lbfgs_steps": int(n_lbfgs_steps),
        "adaptive_budget": bool(adaptive_budget),
        "spectral_warmup": bool(spectral_warmup),
        "fk_mode": str(fk_mode),
        "fps": round(float(fps), 6),
        "extra": extra or {},
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()[:24]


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
    K = torch.stack(
        [
            torch.stack([z, -wz, wy], dim=-1),
            torch.stack([wz, z, -wx], dim=-1),
            torch.stack([-wy, wx, z], dim=-1),
        ],
        dim=-2,
    )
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


def batch_segment_distance(p1: torch.Tensor, q1: torch.Tensor, p2: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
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
        fk_mode: str = "auto",
    ) -> None:
        if fk_mode not in ("auto", "layered", "serial"):
            raise ValueError(f"Unsupported fk_mode={fk_mode!r}; expected 'auto', 'layered', or 'serial'")
        data = (
            load_npz_strict(
                rig_data,
                required_keys=(
                    "bone_names",
                    "parents",
                    "roles",
                    "rest_local",
                    "rest_world",
                    "lengths",
                    "swing_max",
                    "twist_lim",
                    "is_hinge",
                    "z_floor",
                    "height",
                ),
            )
            if isinstance(rig_data, (Path, str))
            else rig_data
        )
        self.device = torch.device(device)
        self.fk_mode = fk_mode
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
        self.col_min_dists = torch.tensor(
            np.asarray(data["col_min_dists"], dtype=np.float32).reshape(-1), dtype=torch.float32, device=self.device
        )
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

        # Precompute topological depths, depth layers, and static rest-pose slices for batched FK.
        self._build_fk_topology()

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
                if (self.archetype or "").lower() in ("biped", "winged"):
                    q_label = "L" if is_l else ("R" if is_r else "C")
                else:
                    is_f = any(tok in low for tok in ("hand", "front", "arm", "paw_f"))
                    q_label = ("F" if is_f else "H") + ("L" if is_l else "R")
            self.contact_quadrants.append(str(q_label))
            if "verts_rest_w" in rec:
                verts_t = torch.tensor(rec["verts_rest_w"], dtype=torch.float32, device=self.device).reshape(-1, 3)
                bidx_t = torch.tensor(rec["bone_indices"], dtype=torch.long, device=self.device)
                bw_t = torch.tensor(rec["bone_weights"], dtype=torch.float32, device=self.device)
                if verts_t.shape[0] == 0:
                    bidx_t = bidx_t.reshape(0, 4) if bidx_t.numel() == 0 else bidx_t
                    bw_t = bw_t.reshape(0, 4) if bw_t.numel() == 0 else bw_t
                self.contact_pads_lbs.append(
                    {
                        "mode": "lbs",
                        "verts_w": verts_t,
                        "bidx": bidx_t,
                        "bw": bw_t,
                    }
                )
            else:
                pad_loc_t = torch.tensor(rec["pad_local"], dtype=torch.float32, device=self.device).reshape(-1, 3)
                self.contact_pads_lbs.append(
                    {
                        "mode": "rigid",
                        "bone_idx": int(rec["bone_idx"]),
                        "pad_local": pad_loc_t,
                    }
                )
        self.n_contacts = len(self.contact_names)

        # Precompute static skinning inverses and packed masked contact pad buffers.
        self._rest_world_inv_R = self.rest_world_inv[:, :3, :3].unsqueeze(0).contiguous()
        self._rest_world_inv_t = self.rest_world_inv[:, :3, 3].unsqueeze(0).unsqueeze(-1).contiguous()
        self._build_packed_contact_pads()

    def _build_fk_topology(self) -> None:
        """Precompute cycle-safe topological bone depths, layer slices, and parent tables.

        Supports multi-root hierarchies (multiple parents[i] < 0), prop/equipment branches,
        and arbitrary bone ordering where parent index may be greater than child index.
        """
        n = self.n_bones
        depths = [-1] * n
        visiting: set[int] = set()

        def _compute_depth(idx: int) -> int:
            if depths[idx] >= 0:
                return depths[idx]
            if idx in visiting:
                raise ValueError(f"Cycle detected in rig hierarchy at bone {idx} ({self.bone_names[idx]})")
            p = self.parents[idx]
            if p < 0:
                depths[idx] = 0
                return 0
            if p >= n:
                raise ValueError(
                    f"Bone {idx} ({self.bone_names[idx]}) references out-of-range parent {p} (n_bones={n})"
                )
            visiting.add(idx)
            d = _compute_depth(p) + 1
            visiting.remove(idx)
            depths[idx] = d
            return d

        for i in range(n):
            _compute_depth(i)

        self.bone_depths: list[int] = depths
        max_depth = max(depths) if n > 0 else -1
        layers: list[list[int]] = [[] for _ in range(max_depth + 1)]
        for i, d in enumerate(depths):
            layers[d].append(i)

        self.fk_layers: list[list[int]] = layers
        self.n_fk_layers: int = len(layers)
        self.root_indices: list[int] = list(layers[0]) if layers else []

        topo_order = [b for lay in layers for b in lay]
        inv_topo_order = [0] * n
        for pos, b in enumerate(topo_order):
            inv_topo_order[b] = pos

        self.topo_order: list[int] = topo_order
        self.inv_topo_order: list[int] = inv_topo_order
        self._is_topo_identity: bool = topo_order == list(range(n))
        self._topo_order_t = torch.tensor(topo_order, dtype=torch.long, device=self.device)
        self._inv_topo_order_t = torch.tensor(inv_topo_order, dtype=torch.long, device=self.device)

        pos_in_layer: dict[int, int] = {}
        for lay in layers:
            for k, b in enumerate(lay):
                pos_in_layer[b] = k

        self._layer_slices: list[tuple[int, int]] = []
        self._layer_parent_idx: list[torch.Tensor | None] = []
        self._layer_parent_mode: list[str] = []
        off = 0
        for d, lay in enumerate(layers):
            width = len(lay)
            self._layer_slices.append((off, off + width))
            off += width
            if d == 0:
                self._layer_parent_idx.append(None)
                self._layer_parent_mode.append("root")
            else:
                prev_width = len(layers[d - 1])
                p_positions = [pos_in_layer[self.parents[b]] for b in lay]
                if prev_width == 1:
                    self._layer_parent_idx.append(None)
                    self._layer_parent_mode.append("broadcast_single")
                elif width == prev_width and p_positions == list(range(width)):
                    self._layer_parent_idx.append(None)
                    self._layer_parent_mode.append("identity")
                else:
                    self._layer_parent_idx.append(torch.tensor(p_positions, dtype=torch.long, device=self.device))
                    self._layer_parent_mode.append("gather")

        self._rest_R_u0 = self.rest_local[:, :3, :3].unsqueeze(0).contiguous()
        self._rest_t_u0 = self.rest_local[:, :3, 3].unsqueeze(0).contiguous()
        if n > 0:
            self._rest_R_topo_u0 = self.rest_local[self._topo_order_t, :3, :3].unsqueeze(0).contiguous()
            rest_t_topo = self.rest_local[self._topo_order_t, :3, 3].contiguous()
        else:
            self._rest_R_topo_u0 = self._rest_R_u0
            rest_t_topo = self.rest_local[:, :3, 3].contiguous()

        self._rest_t_topo_layers: list[torch.Tensor] = []
        for d, (s, e) in enumerate(self._layer_slices):
            if d == 0:
                self._rest_t_topo_layers.append(rest_t_topo[s:e].unsqueeze(0).contiguous())
            else:
                self._rest_t_topo_layers.append(rest_t_topo[s:e].unsqueeze(0).unsqueeze(-1).contiguous())

        self._local_tail_col = self.local_tail.unsqueeze(0).unsqueeze(-1).contiguous()

        # Select batched layered FK vs direct serial traversal using empirical CPU crossover threshold.
        if self.fk_mode == "layered":
            self.use_layered_fk = n > 0
        elif self.fk_mode == "serial":
            self.use_layered_fk = False
        else:
            saved_steps = n - self.n_fk_layers
            avg_width = float(n) / max(1, self.n_fk_layers)
            if self.device.type == "cpu":
                self.use_layered_fk = (
                    n >= LAYERED_FK_CPU_MIN_BONES
                    and saved_steps >= LAYERED_FK_CPU_MIN_SAVED_STEPS
                    and avg_width >= LAYERED_FK_CPU_MIN_AVG_WIDTH
                )
            else:
                self.use_layered_fk = n >= 8 and saved_steps > 0

    def _build_packed_contact_pads(self) -> None:
        """Pack unequal-length LBS and rigid contact pads into masked batched buffers.

        Empty (zero-vertex) pads are marked invalid and excluded from gather/squaring so they never
        leak fake losses or gradients; non-empty pad padding slots gather from that pad's OWN first
        valid vertex so per-pad min is exact for arbitrarily large coordinates without finite bias.
        """
        self._pad_counts_list: list[int] = []
        self._pad_max_verts: int = 0
        self._pad_uniform_len: bool = True
        self._pad_mask: torch.Tensor | None = None
        self._pad_mask_u0: torch.Tensor | None = None
        self._pad_mask_f: torch.Tensor | None = None
        self._pad_valid_row: torch.Tensor | None = None
        self._pad_valid_row_u0: torch.Tensor | None = None
        self._pad_valid_row_f: torch.Tensor | None = None
        self._pad_inv_counts: torch.Tensor | None = None
        self._pad_gather_idx: torch.Tensor | None = None
        self._pad_split_slices: list[tuple[int, int]] = []

        self._pad_lbs_verts: torch.Tensor | None = None
        self._pad_lbs_bidx: torch.Tensor | None = None
        self._pad_lbs_bw: torch.Tensor | None = None
        self._pad_rigid_verts: torch.Tensor | None = None
        self._pad_rigid_bidx: torch.Tensor | None = None
        self._pad_combined_fg_lbs: bool = False
        self._pad_fg_verts: torch.Tensor | None = None
        self._pad_fg_bidx: torch.Tensor | None = None
        self._pad_fg_bw: torch.Tensor | None = None
        self._n_pad_lbs_verts: int = 0
        self._n_pad_rigid_verts: int = 0
        self.n_contacts = len(self.contact_pads_lbs)

        if self.n_contacts == 0:
            self._pad_fast_state, self._pad_snapshot_refs = self._capture_contact_pads_fast_state()
            self._pad_content_digest = self._compute_contact_pads_digest()
            return

        lbs_v_list: list[torch.Tensor] = []
        lbs_bi_list: list[torch.Tensor] = []
        lbs_bw_list: list[torch.Tensor] = []
        rigid_v_list: list[torch.Tensor] = []
        rigid_bi_list: list[torch.Tensor] = []
        pad_kinds: list[tuple[str, int, int]] = []
        lbs_off = 0
        rigid_off = 0

        max_k = 0
        for pad in self.contact_pads_lbs:
            if pad["mode"] == "lbs" and int(pad["verts_w"].shape[0]) > 0:
                max_k = max(max_k, int(pad["bidx"].shape[1]) if pad["bidx"].ndim >= 2 else 1)

        for pad in self.contact_pads_lbs:
            if pad["mode"] == "lbs":
                v = pad["verts_w"].reshape(-1, 3)
                bi = pad["bidx"]
                bw = pad["bw"]
                m = int(v.shape[0])
                if m > 0:
                    if bi.ndim == 1:
                        bi = bi.unsqueeze(-1)
                        bw = bw.unsqueeze(-1)
                    if bi.shape[1] < max_k:
                        pad_k = max_k - int(bi.shape[1])
                        bi = torch.cat([bi, torch.zeros((m, pad_k), dtype=torch.long, device=self.device)], dim=1)
                        bw = torch.cat([bw, torch.zeros((m, pad_k), dtype=torch.float32, device=self.device)], dim=1)
                    lbs_v_list.append(v)
                    lbs_bi_list.append(bi)
                    lbs_bw_list.append(bw)
                pad_kinds.append(("lbs", lbs_off, lbs_off + m))
                lbs_off += m
                self._pad_counts_list.append(m)
            else:
                v = pad["pad_local"].reshape(-1, 3)
                m = int(v.shape[0])
                if m > 0:
                    bi_r = torch.full((m,), int(pad["bone_idx"]), dtype=torch.long, device=self.device)  # type: ignore[arg-type]
                    rigid_v_list.append(v)
                    rigid_bi_list.append(bi_r)
                pad_kinds.append(("rigid", rigid_off, rigid_off + m))
                rigid_off += m
                self._pad_counts_list.append(m)

        self._n_pad_lbs_verts = lbs_off
        self._n_pad_rigid_verts = rigid_off
        if lbs_v_list:
            self._pad_lbs_verts = torch.cat(lbs_v_list, dim=0).contiguous()
            self._pad_lbs_bidx = torch.cat(lbs_bi_list, dim=0).contiguous()
            self._pad_lbs_bw = torch.cat(lbs_bw_list, dim=0).contiguous()
        if rigid_v_list:
            self._pad_rigid_verts = torch.cat(rigid_v_list, dim=0).contiguous()
            self._pad_rigid_bidx = torch.cat(rigid_bi_list, dim=0).contiguous()

        if (
            self._pad_lbs_verts is not None
            and self.has_lbs_floor_guard
            and self.fg_bidx.ndim == 2
            and int(self.fg_bidx.shape[1]) == int(self._pad_lbs_bidx.shape[1])  # type: ignore[union-attr]
        ):
            self._pad_combined_fg_lbs = True
            self._pad_fg_verts = torch.cat([self._pad_lbs_verts, self.fg_verts], dim=0).contiguous()
            self._pad_fg_bidx = torch.cat([self._pad_lbs_bidx, self.fg_bidx], dim=0).contiguous()  # type: ignore[list-item]
            self._pad_fg_bw = torch.cat([self._pad_lbs_bw, self.fg_bw], dim=0).contiguous()  # type: ignore[list-item]

        total_flat = lbs_off + rigid_off
        self._pad_max_verts = max(self._pad_counts_list) if self._pad_counts_list else 0
        self._pad_uniform_len = (
            len(set(self._pad_counts_list)) == 1
            and all(k == pad_kinds[0][0] for k, _, _ in pad_kinds)
            and self._pad_max_verts > 0
        )

        for kind, s, e in pad_kinds:
            if kind == "lbs":
                self._pad_split_slices.append((s, e))
            else:
                self._pad_split_slices.append((lbs_off + s, lbs_off + e))

        if self._pad_max_verts > 0 and total_flat > 0:
            C = self.n_contacts
            M_max = self._pad_max_verts
            mask = torch.zeros((C, M_max), dtype=torch.bool, device=self.device)
            valid_row = torch.zeros((C,), dtype=torch.bool, device=self.device)
            gather_idx = torch.zeros((C, M_max), dtype=torch.long, device=self.device)
            for ci, (s, e) in enumerate(self._pad_split_slices):
                m = e - s
                if m > 0:
                    valid_row[ci] = True
                    mask[ci, :m] = True
                    gather_idx[ci, :m] = torch.arange(s, e, dtype=torch.long, device=self.device)
                    if m < M_max:
                        # Pad remaining slots with THIS pad's own first vertex so min never reads another pad.
                        gather_idx[ci, m:] = s
            self._pad_mask = mask
            self._pad_mask_u0 = mask.unsqueeze(0).contiguous()
            self._pad_mask_f = mask.to(dtype=torch.float32).unsqueeze(0).contiguous()
            self._pad_valid_row = valid_row
            self._pad_valid_row_u0 = valid_row.unsqueeze(0).contiguous()
            self._pad_valid_row_f = valid_row.to(dtype=torch.float32).unsqueeze(0).contiguous()
            counts_t = torch.tensor([max(1, c) for c in self._pad_counts_list], dtype=torch.float32, device=self.device)
            self._pad_inv_counts = (1.0 / counts_t).unsqueeze(0).contiguous()
            self._pad_gather_idx = gather_idx.reshape(-1).contiguous()

        self._pad_fast_state, self._pad_snapshot_refs = self._capture_contact_pads_fast_state()
        self._pad_content_digest = self._compute_contact_pads_digest()

    def _capture_contact_pads_fast_state(self) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
        """Capture lightweight identity + PyTorch tensor._version snapshot of contact pads and floor guard."""
        pad_items: list[tuple[Any, ...]] = []
        refs: list[Any] = []
        for pad in self.contact_pads_lbs:
            mode = pad.get("mode")
            if mode == "lbs":
                v = pad["verts_w"]
                bi = pad["bidx"]
                bw = pad["bw"]
                refs.extend((v, bi, bw))
                pad_items.append(
                    (
                        "lbs",
                        id(v),
                        getattr(v, "_version", None),
                        tuple(v.shape) if isinstance(v, torch.Tensor) else None,
                        id(bi),
                        getattr(bi, "_version", None),
                        tuple(bi.shape) if isinstance(bi, torch.Tensor) else None,
                        id(bw),
                        getattr(bw, "_version", None),
                        tuple(bw.shape) if isinstance(bw, torch.Tensor) else None,
                    )
                )
            else:
                pl = pad["pad_local"]
                refs.append(pl)
                pad_items.append(
                    (
                        "rigid",
                        int(pad["bone_idx"]),  # type: ignore[arg-type]
                        id(pl),
                        getattr(pl, "_version", None),
                        tuple(pl.shape) if isinstance(pl, torch.Tensor) else None,
                    )
                )
        if self.has_lbs_floor_guard:
            refs.extend((self.fg_verts, self.fg_bidx, self.fg_bw))
            fg_state: tuple[Any, ...] = (
                True,
                id(self.fg_verts),
                getattr(self.fg_verts, "_version", None),
                tuple(self.fg_verts.shape),
                id(self.fg_bidx),
                getattr(self.fg_bidx, "_version", None),
                tuple(self.fg_bidx.shape),
                id(self.fg_bw),
                getattr(self.fg_bw, "_version", None),
                tuple(self.fg_bw.shape),
            )
        else:
            fg_state = (False,)
        return (len(self.contact_pads_lbs), tuple(pad_items), fg_state), tuple(refs)

    def _compute_contact_pads_digest(self) -> str:
        """Compute exact content SHA-256 over live contact_pads_lbs and floor_guard tensors."""
        h = hashlib.sha256()
        h.update(f"fg={int(bool(self.has_lbs_floor_guard))}".encode("utf-8"))
        if self.has_lbs_floor_guard:
            _hash_array_into(h, "fg_verts", self.fg_verts)
            _hash_array_into(h, "fg_bidx", self.fg_bidx)
            _hash_array_into(h, "fg_bw", self.fg_bw)
        for ci, pad in enumerate(self.contact_pads_lbs):
            h.update(f"pad_{ci}_{pad['mode']}".encode("utf-8"))
            if pad["mode"] == "lbs":
                _hash_array_into(h, "v", pad["verts_w"])
                _hash_array_into(h, "bi", pad["bidx"])
                _hash_array_into(h, "bw", pad["bw"])
            else:
                h.update(str(int(pad["bone_idx"])).encode("utf-8"))  # type: ignore[arg-type]
                _hash_array_into(h, "pl", pad["pad_local"])
        return h.hexdigest()

    def sync_contact_pads(self, *, verify_content: bool = False) -> bool:
        """Rebuild packed pad & floor-guard buffers if contact_pads_lbs or floor_guard changed since snapshot."""
        fast_state, _ = self._capture_contact_pads_fast_state()
        if fast_state != getattr(self, "_pad_fast_state", None):
            self._build_packed_contact_pads()
            return True
        if verify_content:
            digest = self._compute_contact_pads_digest()
            if digest != getattr(self, "_pad_content_digest", None):
                self._build_packed_contact_pads()
                return True
        return False

    def rig_fingerprint(self) -> str:
        """Live SHA-256 fingerprint binding current rig topology, geometry, limits, floor guard, and contact pads."""
        self.sync_contact_pads(verify_content=True)
        h = hashlib.sha256()
        meta = {
            "bone_names": list(self.bone_names),
            "parents": [int(p) for p in self.parents],
            "roles": list(self.roles),
            "z_floor": float(self.z_floor),
            "height": float(self.height),
            "archetype": self.archetype,
            "fk_mode": self.fk_mode,
            "use_layered_fk": bool(self.use_layered_fk),
            "contact_names": list(self.contact_names),
            "contact_bone_indices": [int(b) for b in self.contact_bone_indices],
            "contact_quadrants": list(self.contact_quadrants),
            "has_lbs_floor_guard": bool(self.has_lbs_floor_guard),
        }
        h.update(json.dumps(meta, sort_keys=True, separators=(",", ":")).encode("utf-8"))
        _hash_array_into(h, "rest_local", self.rest_local)
        _hash_array_into(h, "rest_world", self.rest_world)
        _hash_array_into(h, "lengths", self.lengths)
        _hash_array_into(h, "swing_max", self.swing_max)
        _hash_array_into(h, "twist_lim", self.twist_lim)
        _hash_array_into(h, "is_hinge", self.is_hinge)
        _hash_array_into(h, "col_pairs", self.col_pairs)
        _hash_array_into(h, "col_min_dists", self.col_min_dists)
        if self.has_lbs_floor_guard:
            _hash_array_into(h, "fg_verts", self.fg_verts)
            _hash_array_into(h, "fg_bidx", self.fg_bidx)
            _hash_array_into(h, "fg_bw", self.fg_bw)
        for ci, pad in enumerate(self.contact_pads_lbs):
            h.update(f"pad_{ci}_{pad['mode']}".encode("utf-8"))
            if pad["mode"] == "lbs":
                _hash_array_into(h, "v", pad["verts_w"])
                _hash_array_into(h, "bi", pad["bidx"])
                _hash_array_into(h, "bw", pad["bw"])
            else:
                h.update(str(int(pad["bone_idx"])).encode("utf-8"))  # type: ignore[arg-type]
                _hash_array_into(h, "pl", pad["pad_local"])
        return h.hexdigest()

    def _fk_serial(
        self, root_pos: torch.Tensor, joint_omega: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Direct topological-order serial FK (optimal for short chains and small rigs on CPU)."""
        T = root_pos.shape[0]
        if self.n_bones == 0:
            empty_R = torch.zeros((T, 0, 3, 3), dtype=root_pos.dtype, device=root_pos.device)
            empty_t = torch.zeros((T, 0, 3), dtype=root_pos.dtype, device=root_pos.device)
            return empty_R, empty_t, empty_t

        local_R_delta = so3_exp(joint_omega)
        R_loc = torch.matmul(self._rest_R_u0, local_R_delta)
        t_loc = self._rest_t_u0.expand(T, -1, -1)

        world_R_list: list[torch.Tensor] = [None] * self.n_bones  # type: ignore[list-item]
        world_t_list: list[torch.Tensor] = [None] * self.n_bones  # type: ignore[list-item]

        for i in self.topo_order:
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
        world_tails = world_t + torch.matmul(world_R, self._local_tail_col).squeeze(-1)
        return world_R, world_t, world_tails

    def _fk_layered(
        self, root_pos: torch.Tensor, joint_omega: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Topology-depth batched FK: reduces O(n_bones) serial matmuls to O(max_depth)."""
        T = root_pos.shape[0]
        if self.n_bones == 0:
            empty_R = torch.zeros((T, 0, 3, 3), dtype=root_pos.dtype, device=root_pos.device)
            empty_t = torch.zeros((T, 0, 3), dtype=root_pos.dtype, device=root_pos.device)
            return empty_R, empty_t, empty_t

        omega_topo = joint_omega if self._is_topo_identity else joint_omega[:, self._topo_order_t]
        R_loc = torch.matmul(self._rest_R_topo_u0, so3_exp(omega_topo))

        layer_R: list[torch.Tensor] = []
        layer_t: list[torch.Tensor] = []
        for d, ((s, e), p_mode, p_idx, t_lay) in enumerate(
            zip(self._layer_slices, self._layer_parent_mode, self._layer_parent_idx, self._rest_t_topo_layers)
        ):
            R_d = R_loc[:, s:e]
            if d == 0:
                cur_R = R_d
                cur_t = t_lay + root_pos.unsqueeze(1)
            else:
                prev_R = layer_R[d - 1]
                prev_t = layer_t[d - 1]
                if p_mode == "broadcast_single" or p_mode == "identity":
                    pR = prev_R
                    pt = prev_t
                else:
                    pR = prev_R[:, p_idx]  # type: ignore[index]
                    pt = prev_t[:, p_idx]  # type: ignore[index]
                cur_R = torch.matmul(pR, R_d)
                cur_t = pt + torch.matmul(pR, t_lay).squeeze(-1)
            layer_R.append(cur_R)
            layer_t.append(cur_t)

        world_R_topo = torch.cat(layer_R, dim=1)
        world_t_topo = torch.cat(layer_t, dim=1)
        if self._is_topo_identity:
            world_R = world_R_topo
            world_t = world_t_topo
        else:
            world_R = world_R_topo[:, self._inv_topo_order_t]
            world_t = world_t_topo[:, self._inv_topo_order_t]
        world_tails = world_t + torch.matmul(world_R, self._local_tail_col).squeeze(-1)
        return world_R, world_t, world_tails

    def fk(
        self,
        root_pos: torch.Tensor,
        joint_omega: torch.Tensor,
        *,
        mode: str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Batched differentiable FK over T frames."""
        if mode is None:
            use_layered = self.use_layered_fk
        elif mode == "layered":
            use_layered = True
        elif mode == "serial":
            use_layered = False
        else:
            raise ValueError(f"Unsupported FK mode={mode!r}; expected None, 'layered', or 'serial'")
        if use_layered:
            return self._fk_layered(root_pos, joint_omega)
        return self._fk_serial(root_pos, joint_omega)

    def compute_skinning_matrices(
        self,
        world_R: torch.Tensor,
        world_t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute per-bone LBS skinning deltas (S_R, S_t) once for reuse across pads, floor guard, and mesh anchors."""
        S_R = torch.matmul(world_R, self._rest_world_inv_R)
        S_t = world_t + torch.matmul(world_R, self._rest_world_inv_t).squeeze(-1)
        return S_R, S_t

    def lbs_transform_from_skinning(
        self,
        S_R: torch.Tensor,
        S_t: torch.Tensor,
        verts_w: torch.Tensor,
        bidx: torch.Tensor,
        bw: torch.Tensor,
    ) -> torch.Tensor:
        """Exact differentiable Top-K Linear Blend Skinning using precomputed skinning matrices."""
        g_R = S_R[:, bidx]
        g_t = S_t[:, bidx]
        w = bw.unsqueeze(0)
        b_R = (g_R * w[..., None, None]).sum(dim=2)
        b_t = (g_t * w[..., None]).sum(dim=2)
        return torch.einsum("tmij,mj->tmi", b_R, verts_w) + b_t

    def lbs_transform(
        self,
        world_R: torch.Tensor,
        world_t: torch.Tensor,
        verts_w: torch.Tensor,
        bidx: torch.Tensor,
        bw: torch.Tensor,
    ) -> torch.Tensor:
        """Exact differentiable Top-4 Linear Blend Skinning."""
        S_R, S_t = self.compute_skinning_matrices(world_R, world_t)
        return self.lbs_transform_from_skinning(S_R, S_t, verts_w, bidx, bw)

    def _eval_flat_pads_and_fg(
        self,
        world_R: torch.Tensor,
        world_t: torch.Tensor,
        *,
        include_fg: bool = True,
        skinning: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        self.sync_contact_pads(verify_content=False)
        need_skinning = (self._pad_lbs_verts is not None) or (include_fg and self.has_lbs_floor_guard)
        if need_skinning:
            S_R, S_t = self.compute_skinning_matrices(world_R, world_t) if skinning is None else skinning
        else:
            S_R = S_t = None

        fg_pts: torch.Tensor | None = None
        lbs_pts: torch.Tensor | None = None
        if include_fg and self._pad_combined_fg_lbs and self._pad_fg_verts is not None:
            combined = self.lbs_transform_from_skinning(
                S_R,
                S_t,
                self._pad_fg_verts,
                self._pad_fg_bidx,
                self._pad_fg_bw,  # type: ignore[arg-type]
            )
            lbs_pts = combined[:, : self._n_pad_lbs_verts]
            fg_pts = combined[:, self._n_pad_lbs_verts :]
        else:
            if self._pad_lbs_verts is not None:
                lbs_pts = self.lbs_transform_from_skinning(
                    S_R,
                    S_t,
                    self._pad_lbs_verts,
                    self._pad_lbs_bidx,
                    self._pad_lbs_bw,  # type: ignore[arg-type]
                )
            if include_fg and self.has_lbs_floor_guard:
                fg_pts = self.lbs_transform_from_skinning(S_R, S_t, self.fg_verts, self.fg_bidx, self.fg_bw)  # type: ignore[arg-type]

        rigid_pts: torch.Tensor | None = None
        if self._pad_rigid_verts is not None and self._pad_rigid_bidx is not None:
            rigid_pts = (
                torch.einsum("tmij,mj->tmi", world_R[:, self._pad_rigid_bidx], self._pad_rigid_verts)
                + world_t[:, self._pad_rigid_bidx]
            )

        if lbs_pts is not None and rigid_pts is not None:
            flat_pads = torch.cat([lbs_pts, rigid_pts], dim=1)
        elif lbs_pts is not None:
            flat_pads = lbs_pts
        else:
            flat_pads = rigid_pts
        return flat_pads, fg_pts

    def eval_contact_pads_and_floor_guard(
        self,
        world_R: torch.Tensor,
        world_t: torch.Tensor,
        *,
        skinning: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Evaluate all contact pads as a single masked tensor [T, C, M_max, 3] and floor guard [T, M_fg, 3]."""
        flat_pads, fg_pts = self._eval_flat_pads_and_fg(world_R, world_t, include_fg=True, skinning=skinning)
        if flat_pads is None or self._pad_max_verts == 0 or self._pad_gather_idx is None:
            return None, fg_pts
        T = world_R.shape[0]
        if self._pad_uniform_len:
            packed = flat_pads.view(T, self.n_contacts, self._pad_max_verts, 3)
        else:
            packed = flat_pads[:, self._pad_gather_idx].view(T, self.n_contacts, self._pad_max_verts, 3)
        return packed, fg_pts

    def contact_pad_world_points(self, world_R: torch.Tensor, world_t: torch.Tensor) -> list[torch.Tensor]:
        self.sync_contact_pads(verify_content=False)
        if self.n_contacts == 0:
            return []
        flat_pads, _ = self._eval_flat_pads_and_fg(world_R, world_t, include_fg=False)
        T = world_R.shape[0]
        if flat_pads is None:
            return [torch.zeros((T, 0, 3), dtype=world_R.dtype, device=world_R.device) for _ in range(self.n_contacts)]
        return [flat_pads[:, s:e] for s, e in self._pad_split_slices]

    def global_floor_guard_points(self, world_R: torch.Tensor, world_t: torch.Tensor) -> torch.Tensor | None:
        if not self.has_lbs_floor_guard:
            return None
        return self.lbs_transform(world_R, world_t, self.fg_verts, self.fg_bidx, self.fg_bw)


def evaluate_loop_continuity_residuals(
    root_pos: torch.Tensor,
    joint_omega: torch.Tensor,
    *,
    root_motion_stride: torch.Tensor | None = None,
) -> dict[str, float]:
    """Compute exact G07-aligned periodic seam continuity residuals (root accel + joint rotation step)."""
    with torch.no_grad():
        r_next = torch.roll(root_pos, shifts=-1, dims=0)
        if root_motion_stride is not None:
            r_next = r_next.clone()
            r_next[-1] = r_next[-1] + root_motion_stride
        rv = r_next - root_pos
        wrap_root_acc_mm = float(torch.norm(rv[0] - rv[-1]).item() * 1000.0) if rv.shape[0] >= 2 else 0.0

        q_cur = axis_angle_to_quat(joint_omega)
        q_nxt = torch.roll(q_cur, shifts=-1, dims=0)
        dot_step = (q_cur * q_nxt).sum(dim=-1).abs().clamp(max=1.0)
        ang_step_deg = 2.0 * torch.acos(dot_step) * 180.0 / math.pi
        wrap_rot_step_max_deg = float(ang_step_deg[-1].max().item()) if ang_step_deg.numel() > 0 else 0.0
        interior_rot_step_max_deg = (
            float(ang_step_deg[:-1].max().item()) if (ang_step_deg.shape[0] > 1 and ang_step_deg.numel() > 0) else 0.0
        )
        wrap_rot_limit_deg = max(20.0, interior_rot_step_max_deg * 1.5 + 3.0)
        return {
            "wrap_root_acc_mm": wrap_root_acc_mm,
            "wrap_rot_step_max_deg": wrap_rot_step_max_deg,
            "interior_rot_step_max_deg": interior_rot_step_max_deg,
            "wrap_rot_limit_deg": wrap_rot_limit_deg,
        }


def required_contact_quadrants(archetype: str | None) -> tuple[str, ...]:
    """Required ground-contact quadrants aligned strictly with vnext_glb_delivery.py G10 contract."""
    arch = (archetype or "").lower()
    if arch in ("biped", "winged"):
        return ("L", "R")
    if arch in ("quadruped", "manylegs"):
        return ("FL", "FR", "HL", "HR")
    return ()


def evaluate_contact_coverage(
    archetype: str | None,
    per_pad_stance_frames: dict[str, int],
) -> dict[str, Any]:
    """Compute exact G10-aligned contact pad coverage from real per-quadrant stance frame counts."""
    req = list(required_contact_quadrants(archetype))
    present_set = {str(k) for k, v in per_pad_stance_frames.items() if int(v) > 0}
    stance_samples = sum(int(v) for v in per_pad_stance_frames.values() if int(v) > 0)
    if not req:
        return {
            "archetype": archetype,
            "required": [],
            "present": sorted(present_set),
            "missing": ["unknown_archetype"],
            "stance_sample_count": int(stance_samples),
            "complete": False,
        }
    missing = [q for q in req if q not in present_set]
    complete = (len(missing) == 0) and (stance_samples > 0)
    return {
        "archetype": archetype,
        "required": req,
        "present": sorted(present_set),
        "missing": missing,
        "stance_sample_count": int(stance_samples),
        "complete": bool(complete),
    }


def evaluate_physics_evidence(
    *,
    max_floor_pen_mm: float,
    max_self_collision_mm: float,
    max_anat_limit_viol_deg: float,
    mean_stance_hover_mm: float | None = None,
    p95_foot_slip_mms: float | None = None,
    contact_coverage_complete: bool | None = None,
    require_contact_evidence: bool = False,
    wrap_root_acc_mm: float | None = None,
    wrap_rot_step_max_deg: float | None = None,
    wrap_rot_limit_deg: float | None = None,
    thresholds: dict[str, float] | None = None,
) -> tuple[bool, dict[str, Any]]:
    """Strict physical residual evidence gate aligned with production G06/G07/G08/G09/G10 contracts."""
    th = dict(DEFAULT_PHYSICS_EVIDENCE_THRESHOLDS)
    if thresholds:
        th.update({str(k): float(v) for k, v in thresholds.items()})

    checks: dict[str, bool] = {
        "floor_pen": math.isfinite(max_floor_pen_mm) and max_floor_pen_mm <= th["max_floor_pen_mm"],
        "self_collision": math.isfinite(max_self_collision_mm) and max_self_collision_mm <= th["max_self_collision_mm"],
        "anat_limit": math.isfinite(max_anat_limit_viol_deg)
        and max_anat_limit_viol_deg <= th["max_anat_limit_viol_deg"],
    }
    if require_contact_evidence:
        cov_ok = bool(contact_coverage_complete)
        checks["contact_coverage"] = cov_ok and (mean_stance_hover_mm is not None) and (p95_foot_slip_mms is not None)
        checks["stance_hover"] = (
            mean_stance_hover_mm is not None
            and math.isfinite(mean_stance_hover_mm)
            and mean_stance_hover_mm <= th["mean_stance_hover_mm"]
        )
        checks["foot_slip_p95"] = (
            p95_foot_slip_mms is not None
            and math.isfinite(p95_foot_slip_mms)
            and p95_foot_slip_mms <= th["p95_foot_slip_mms"]
        )
    else:
        if contact_coverage_complete is not None:
            checks["contact_coverage"] = bool(contact_coverage_complete)
        if mean_stance_hover_mm is not None:
            checks["stance_hover"] = (
                math.isfinite(mean_stance_hover_mm) and mean_stance_hover_mm <= th["mean_stance_hover_mm"]
            )
        if p95_foot_slip_mms is not None:
            checks["foot_slip_p95"] = math.isfinite(p95_foot_slip_mms) and p95_foot_slip_mms <= th["p95_foot_slip_mms"]

    if wrap_root_acc_mm is not None:
        checks["wrap_root_acc"] = math.isfinite(wrap_root_acc_mm) and wrap_root_acc_mm <= th["wrap_root_acc_mm"]
    if wrap_rot_step_max_deg is not None:
        rot_lim = float(wrap_rot_limit_deg) if wrap_rot_limit_deg is not None else 20.0
        if "wrap_rot_step_max_deg" in th:
            rot_lim = min(rot_lim, float(th["wrap_rot_step_max_deg"]))
        checks["wrap_rot_step"] = math.isfinite(wrap_rot_step_max_deg) and wrap_rot_step_max_deg <= rot_lim
    else:
        rot_lim = None

    passed = all(checks.values())
    return passed, {
        "passed": passed,
        "checks": checks,
        "max_floor_pen_mm": round(float(max_floor_pen_mm), 4),
        "max_self_collision_mm": round(float(max_self_collision_mm), 4),
        "max_anat_limit_viol_deg": round(float(max_anat_limit_viol_deg), 4),
        "mean_stance_hover_mm": round(float(mean_stance_hover_mm), 4) if mean_stance_hover_mm is not None else None,
        "p95_foot_slip_mms": round(float(p95_foot_slip_mms), 4) if p95_foot_slip_mms is not None else None,
        "contact_coverage_complete": contact_coverage_complete,
        "wrap_root_acc_mm": round(float(wrap_root_acc_mm), 4) if wrap_root_acc_mm is not None else None,
        "wrap_rot_step_max_deg": round(float(wrap_rot_step_max_deg), 4) if wrap_rot_step_max_deg is not None else None,
        "wrap_rot_limit_deg": round(float(rot_lim), 4) if rot_lim is not None else None,
        "thresholds": th,
    }


def compute_batched_pad_losses(
    rig: DifferentiableRig,
    pads_packed: torch.Tensor | None,
    cw_active: torch.Tensor | None,
    cw_pair: torch.Tensor | None,
    *,
    is_loop: bool,
    stride_pad_xy: torch.Tensor | None,
    zero_scalar: torch.Tensor,
    target_ee_stack: torch.Tensor | None = None,
    compute_evidence: bool = False,
    fps_ref: float = 24.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Vectorized masked contact pad floor/stance/slip/EE loss evaluation across unequal & empty pads."""
    evidence: dict[str, Any] = {
        "pad_min_z": None,
        "mean_stance_hover_mm": None,
        "p95_foot_slip_mms": None,
        "contact_coverage_complete": False,
        "stance_sample_count": 0,
        "pair_contact_count": 0,
    }
    if (
        pads_packed is None
        or rig._pad_mask_u0 is None
        or rig._pad_mask_f is None
        or rig._pad_valid_row is None
        or rig._pad_valid_row_u0 is None
        or rig._pad_valid_row_f is None
        or rig._pad_inv_counts is None
    ):
        return zero_scalar, zero_scalar, zero_scalar, zero_scalar, evidence

    pad_mask_u0 = rig._pad_mask_u0  # [1, C, M_max] bool
    pad_mask_f = rig._pad_mask_f  # [1, C, M_max] float
    valid_row = rig._pad_valid_row  # [C] bool
    valid_row_u0 = rig._pad_valid_row_u0  # [1, C] bool
    valid_row_f = rig._pad_valid_row_f  # [1, C] float
    inv_counts = rig._pad_inv_counts  # [1, C] float
    z_floor_t = pads_packed.new_full((), float(rig.z_floor))

    pad_z = pads_packed[..., 2]  # [T, C, M_max]
    # Replace invalid/empty slots with detached z_floor so ReLU & backward are strictly 0.0 on invalid entries.
    pad_z_pen = torch.where(pad_mask_u0, pad_z, z_floor_t)
    pen_z = F.relu(rig.z_floor - pad_z_pen)
    pen_pads = pen_z.pow(2).sum(dim=-1).mean(dim=0).sum()

    if target_ee_stack is not None:
        pads_pts_valid = torch.where(pad_mask_u0.unsqueeze(-1), pads_packed, zero_scalar)
        centers = pads_pts_valid.sum(dim=2) * inv_counts.unsqueeze(-1)
        per_pad_ee = F.huber_loss(centers, target_ee_stack, delta=0.06, reduction="none").mean(dim=(0, 2))
        l_ee = (per_pad_ee * valid_row_f.squeeze(0)).sum()
    else:
        l_ee = zero_scalar

    stance_z_loss = zero_scalar
    foot_slip_loss = zero_scalar
    if cw_active is not None and cw_active.shape[1] > 0:
        C_act = cw_active.shape[1]
        z_act = pad_z[:, :C_act, :]
        mask_act_u0 = pad_mask_u0[:, :C_act, :]
        mask_act_f = pad_mask_f[:, :C_act, :]
        valid_row_act = valid_row_u0[:, :C_act]
        valid_row_act_f = valid_row_f[:, :C_act]
        inv_cnt_act = inv_counts[:, :C_act]

        # Non-empty rows pad with that pad's OWN first valid vertex, so min is exact for ANY coordinate scale;
        # empty rows are replaced with detached z_floor before min/squaring to prevent zero-pad leakage.
        z_act_safe = torch.where(valid_row_act.unsqueeze(-1), z_act, z_floor_t)
        pad_min_z = z_act_safe.min(dim=-1).values  # [T, C_act]
        stance_diff = (pad_min_z - rig.z_floor) * valid_row_act_f
        stance_z_loss = (cw_active * stance_diff.pow(2)).mean(dim=0).sum()

        T = pads_packed.shape[0]
        if is_loop or T > 1:
            pad_xy = torch.where(mask_act_u0.unsqueeze(-1), pads_packed[:, :C_act, :, :2], zero_scalar)
            if is_loop:
                pad_xy_next = torch.roll(pad_xy, -1, 0)
                if stride_pad_xy is not None:
                    pad_xy_next = pad_xy_next + stride_pad_xy
            else:
                pad_xy_next = pad_xy[1:]
                pad_xy = pad_xy[:-1]
            diff2 = (pad_xy_next - pad_xy).pow(2).sum(dim=-1) * mask_act_f
            dxy2 = diff2.sum(dim=-1) * inv_cnt_act
            if cw_pair is not None:
                foot_slip_loss = (cw_pair * dxy2 * valid_row_act_f).mean(dim=0).sum()

        if compute_evidence:
            with torch.no_grad():
                if bool(valid_row.any().item()):
                    evidence["pad_min_z"] = float(pad_z[:, valid_row, :].min().item())

                # Exact G10 / compute_motion_metrics per-pad hover & quadrant coverage evaluation.
                per_pad_hovers: list[float] = []
                per_pad_stance_frames: dict[str, int] = {}
                stance_sample_count = 0
                slip_chunks: list[torch.Tensor] = []
                pair_contact_count = 0
                dt = 1.0 / max(float(fps_ref), 1e-3)
                centers_xy = torch.where(mask_act_u0.unsqueeze(-1), pads_packed[:, :C_act, :, :2], zero_scalar).sum(
                    dim=2
                ) * inv_cnt_act.unsqueeze(-1)
                for ci in range(C_act):
                    if not bool(valid_row[ci].item()):
                        continue
                    cw_i = cw_active[:, ci]
                    stance_mask = cw_i > 0.5
                    n_st = int(stance_mask.sum().item())
                    quad = rig.contact_quadrants[ci] if ci < len(rig.contact_quadrants) else rig.contact_names[ci]
                    per_pad_stance_frames[quad] = per_pad_stance_frames.get(quad, 0) + n_st
                    stance_sample_count += n_st
                    if n_st > 0:
                        hover_i = (pad_min_z[stance_mask, ci] - rig.z_floor).abs() * 1000.0
                        per_pad_hovers.append(float(hover_i.mean().item()))
                    if is_loop:
                        cxy_i = centers_xy[:, ci, :]
                        cxy_n = torch.roll(cxy_i, -1, 0)
                        if stride_pad_xy is not None:
                            cxy_n = cxy_n.clone()
                            cxy_n[-1] = cxy_n[-1] + stride_pad_xy[-1, 0, 0]
                        pair_i = stance_mask & torch.roll(stance_mask, -1, 0)
                    elif T > 1:
                        cxy_i = centers_xy[:-1, ci, :]
                        cxy_n = centers_xy[1:, ci, :]
                        pair_i = stance_mask[:-1] & stance_mask[1:]
                    else:
                        pair_i = None
                    if pair_i is not None and bool(pair_i.any().item()):
                        n_pairs = int(pair_i.sum().item())
                        pair_contact_count += n_pairs
                        slip_chunks.append(torch.norm((cxy_n - cxy_i)[pair_i], dim=-1) / dt * 1000.0)

                if per_pad_hovers:
                    evidence["mean_stance_hover_mm"] = float(np.mean(per_pad_hovers))
                if slip_chunks:
                    all_slips = torch.cat(slip_chunks)
                    evidence["p95_foot_slip_mms"] = float(torch.quantile(all_slips, 0.95).item())

                cov = evaluate_contact_coverage(rig.archetype, per_pad_stance_frames)
                evidence["stance_sample_count"] = int(cov["stance_sample_count"])
                evidence["pair_contact_count"] = pair_contact_count
                evidence["contact_coverage_complete"] = bool(cov["complete"])
    elif compute_evidence:
        with torch.no_grad():
            if bool(valid_row.any().item()):
                evidence["pad_min_z"] = float(pad_z[:, valid_row, :].min().item())

    return pen_pads, stance_z_loss, foot_slip_loss, l_ee, evidence


class AdaptiveConvergenceController:
    """Plateau + strict physics evidence controller with unconditional full-budget fallback."""

    def __init__(
        self,
        *,
        enabled: bool,
        total_steps: int,
        min_steps: int,
        check_interval: int = 10,
        rel_tol: float = 0.02,
        abs_tol: float = 2.0e-3,
        patience: int = 2,
    ) -> None:
        self.enabled = bool(enabled) and total_steps >= max(min_steps + check_interval, 40)
        self.total_steps = int(total_steps)
        self.min_steps = int(min_steps)
        self.check_interval = max(1, int(check_interval))
        self.rel_tol = float(rel_tol)
        self.abs_tol = float(abs_tol)
        self.patience = max(1, int(patience))
        self.best_loss = float("inf")
        self.prev_check_loss: float | None = None
        self.plateau_hits = 0
        self.converged = False
        self.early_stopped = False
        self.last_evidence: dict[str, Any] | None = None
        self.steps_executed = 0

    def should_check(self, step_idx: int) -> bool:
        if not self.enabled:
            return False
        step_num = step_idx + 1
        if step_num < self.min_steps:
            return False
        return (step_num - self.min_steps) % self.check_interval == 0

    def observe(self, step_idx: int, loss_val: float, physics_passed: bool, evidence: dict[str, Any]) -> bool:
        self.steps_executed = step_idx + 1
        self.last_evidence = evidence
        if not math.isfinite(loss_val):
            self.plateau_hits = 0
            return False
        if loss_val < self.best_loss:
            self.best_loss = loss_val

        if not physics_passed:
            self.plateau_hits = 0
            self.prev_check_loss = loss_val
            return False

        if self.prev_check_loss is not None:
            abs_improve = self.prev_check_loss - loss_val
            rel_improve = abs_improve / max(abs(self.prev_check_loss), 1e-6)
            non_increasing = loss_val <= self.best_loss * 1.01 + 1e-6
            if non_increasing and (rel_improve < self.rel_tol or abs_improve < self.abs_tol):
                self.plateau_hits += 1
            else:
                self.plateau_hits = 0
        self.prev_check_loss = loss_val

        if self.plateau_hits >= self.patience:
            self.converged = True
            self.early_stopped = (step_idx + 1) < self.total_steps
            return True
        return False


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
        rig.sync_contact_pads(verify_content=True)
        wR, wt, wtail = rig.fk(root_pos, joint_omega)
        pads = rig.contact_pad_world_points(wR, wt)
        fg = rig.global_floor_guard_points(wR, wt)

        all_z: list[torch.Tensor] = []
        if wt.shape[1] > 1:
            all_z.extend([wt[:, 1:, 2], wtail[:, 1:, 2]])
        elif wt.shape[1] == 1:
            all_z.extend([wt[:, 0, 2], wtail[:, 0, 2]])
        all_z.extend([p[..., 2] for p in pads if p.numel() > 0])
        if fg is not None and fg.numel() > 0:
            all_z.append(fg[..., 2])
        all_z = [z for z in all_z if z.numel() > 0]
        min_z = min((float(z.min().item()) for z in all_z), default=float(rig.z_floor))
        max_pen_mm = max(0.0, (rig.z_floor - min_z) * 1000.0)

        dt = 1.0 / max(fps, 1e-3)
        slip_speeds: list[torch.Tensor] = []
        lowest_slip_speeds: list[torch.Tensor] = []
        contact_hover_mm: list[float] = []
        per_pad_stance_frames: dict[str, int] = {}
        stance_sample_count = 0
        if contact_weights is not None and len(pads) > 0:
            c_act = min(len(pads), int(contact_weights.shape[1])) if contact_weights.ndim >= 2 else 0
            for ci in range(c_act):
                p = pads[ci]
                if p.numel() == 0 or p.shape[1] == 0:
                    continue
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

        cov = evaluate_contact_coverage(rig.archetype, per_pad_stance_frames)
        stance_sample_count = int(cov["stance_sample_count"])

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
        max_anat_viol_deg = (
            float(max(sw_viol.max().item(), tw_viol.max().item()) * 180.0 / math.pi) if sw_viol.numel() > 0 else 0.0
        )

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
            "contact_pad_coverage": cov,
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
    fps: float = 24.0,
    adaptive_budget: bool = False,
    spectral_warmup: bool = True,
    physics_gate_thresholds: dict[str, float] | None = None,
    warm_start_cache: TrajectoryWarmStartCache | None = None,
    diagnostics_out: dict[str, Any] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, float, float]:
    """Single Unified Differentiable Spatio-Temporal Trajectory Optimizer."""
    t0 = time.perf_counter()
    rig.sync_contact_pads(verify_content=True)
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

    obs_root_dev = obs_root_pos.to(device)
    obs_omega_dev = obs_joint_omega.to(device)
    stride_dev = root_motion_stride.to(device) if root_motion_stride is not None else None
    cw_dev = contact_weights.to(device) if contact_weights is not None else None

    if obs_joint_positions is None:
        with torch.no_grad():
            _, tgt_t, tgt_tail = rig.fk(obs_root_dev, obs_omega_dev)
    else:
        tgt_t, tgt_tail = obs_joint_positions[0].to(device), obs_joint_positions[1].to(device)

    # Hoist ONLY non-differentiable static tensors outside compute_loss (preserve autograd on grad-enabled inputs).
    obs_root_needs_grad = bool(obs_root_dev.requires_grad)
    cw_needs_grad = bool(cw_dev is not None and cw_dev.requires_grad)
    tgt_needs_grad = bool(tgt_t.requires_grad or tgt_tail.requires_grad)

    tgt_t_child_static = tgt_t[:, 1:] if not tgt_needs_grad else None
    tgt_tail_child_static = tgt_tail[:, 1:] if not tgt_needs_grad else None
    obs_rz_clamped_static = torch.clamp(obs_root_dev[:, 2], min=rig.z_floor) if not obs_root_needs_grad else None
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

    stride_pad_root: torch.Tensor | None = None
    stride_pad_xy: torch.Tensor | None = None
    if is_loop and stride_dev is not None:
        stride_pad_root = torch.zeros((T, 3), dtype=torch.float32, device=device)
        stride_pad_root[-1] = stride_dev
        stride_pad_xy = torch.zeros((T, 1, 1, 2), dtype=torch.float32, device=device)
        stride_pad_xy[-1, 0, 0] = stride_dev[:2]

    c_act = (
        min(rig.n_contacts, int(cw_dev.shape[1]))
        if (cw_dev is not None and rig.n_contacts > 0 and cw_dev.shape[1] > 0)
        else 0
    )
    cw_active_static: torch.Tensor | None = None
    cw_pair_static: torch.Tensor | None = None
    if c_act > 0 and not cw_needs_grad and cw_dev is not None:
        cw_active_static = cw_dev[:, :c_act]
        if is_loop:
            cw_pair_static = cw_active_static * torch.roll(cw_active_static, -1, 0)
        elif T > 1:
            cw_pair_static = cw_active_static[:-1] * cw_active_static[1:]

    # Strict 4-component fingerprint cache key (if caller provided a cache).
    cache_key: tuple[str, str, str, str] | None = None
    cache_hit = False
    cached_entry: dict[str, Any] | None = None
    K = min(n_harmonics, max(2, T // 4)) if is_loop else 0
    if warm_start_cache is not None:
        cache_key = warm_start_cache.make_key(
            rig.rig_fingerprint(),
            compute_trajectory_input_fingerprint(
                obs_root_dev,
                obs_omega_dev,
                cw_dev,
                is_loop=is_loop,
                root_motion_stride=stride_dev,
                obs_joint_positions=obs_joint_positions,
            ),
            compute_constraint_version(w, physics_gate_thresholds=physics_gate_thresholds),
            compute_solver_fingerprint(
                solver_name="solve_spatiotemporal_trajectory",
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

    # Split low/high Fourier leaf parameters when spectral warmup is active so high-order modes
    # stay strictly frozen during warmup and receive independent Adam state (step=0) on promotion.
    split_fourier = False
    c_root_lo: torch.Tensor | None = None
    c_root_hi: torch.Tensor | None = None
    c_joint_lo: torch.Tensor | None = None
    c_joint_hi: torch.Tensor | None = None
    c_root: torch.Tensor | None = None
    c_joint: torch.Tensor | None = None
    root_pos_var: torch.Tensor | None = None
    joint_omega_var: torch.Tensor | None = None

    if is_loop:
        Phi = build_fourier_basis(T, K, device)
        Phi_pinv = torch.linalg.pinv(Phi)
        t_frac = torch.linspace(0.0, 1.0, T + 1, device=device)[:-1].unsqueeze(-1)
        linear_stride = (
            t_frac * stride_dev.unsqueeze(0) if stride_dev is not None else torch.zeros((T, 3), device=device)
        )

        k_orders = [0.0] + [float(k**4) for k in range(1, K + 1) for _ in range(2)]
        k4_weights = torch.tensor(k_orders, dtype=torch.float32, device=device)
        k_precond = torch.tensor(
            [1.0] + [1.0 / (1.0 + 0.75 * k) for k in range(1, K + 1) for _ in range(2)],
            dtype=torch.float32,
            device=device,
        )
        k4_r = k4_weights[:, None]
        k4_j = k4_weights[:, None, None]
        k_precond_r = k_precond[:, None]
        k_precond_j = k_precond[:, None, None]

        if cache_hit and cached_entry is not None:
            c_root_init = cached_entry["c_root"].to(device=device, dtype=torch.float32)
            c_joint_init = cached_entry["c_joint"].to(device=device, dtype=torch.float32)
        else:
            with torch.no_grad():
                root_init_periodic = obs_root_dev - linear_stride
                root_dc = root_init_periodic.mean(dim=0, keepdim=True)
                joint_dc = obs_omega_dev.mean(dim=0, keepdim=True)
                c_root_init = torch.cat(
                    [root_dc, Phi_pinv[1:] @ (root_init_periodic - root_dc)],
                    dim=0,
                )
                c_joint_init = torch.cat(
                    [joint_dc, torch.einsum("mt,tbd->mbd", Phi_pinv[1:], obs_omega_dev - joint_dc)],
                    dim=0,
                )
                damp = 1.0 / (1.0 + 0.015 * k4_weights)
                c_root_init = (c_root_init * damp[:, None]) / k_precond_r
                c_joint_init = (c_joint_init * damp[:, None, None]) / k_precond_j

        # Skip spectral warmup automatically on hard-tracking or high-frequency dominated signals.
        if adaptive_budget and spectral_warmup and K >= 5 and n_adam_steps >= 100 and not cache_hit:
            with torch.no_grad():
                raw_cj = torch.einsum("mt,tbd->mbd", Phi_pinv, obs_omega_dev)
                raw_cr = Phi_pinv @ (obs_root_dev - linear_stride)
                hf_amp_joint = float(raw_cj[m_low:].abs().max().item()) if raw_cj.shape[0] > m_low else 0.0
                hf_amp_root = float(raw_cr[m_low:].abs().max().item()) if raw_cr.shape[0] > m_low else 0.0
                hf_energy = float(raw_cj[m_low:].pow(2).sum().item() + raw_cr[m_low:].pow(2).sum().item())
                tot_energy = float(raw_cj[1:].pow(2).sum().item() + raw_cr[1:].pow(2).sum().item())
                hf_ratio = hf_energy / max(tot_energy, 1e-8)
                hard_tracking = (
                    w["obs_rot"] > 20.0
                    or w["obs_pos"] > 40.0
                    or (
                        w["smooth_vel"] == 0.0
                        and w["smooth_acc"] == 0.0
                        and w["smooth_jerk"] == 0.0
                        and w["spectral_k4"] == 0.0
                    )
                )
                use_spectral_warmup = not (
                    hard_tracking or hf_amp_joint > 0.08 or hf_amp_root > 0.05 or hf_ratio > 0.12
                )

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

        def decode_traj() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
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
            cr = c_r * k_precond_r
            cj = c_j * k_precond_j
            ac_r = Phi[:, 1:] @ cr[1:]
            ac_j = torch.einsum("tm,mbd->tbd", Phi[:, 1:], cj[1:])
            rp = cr[0:1] + (ac_r - ac_r.mean(dim=0, keepdim=True)) + linear_stride
            jo = cj[0:1] + (ac_j - ac_j.mean(dim=0, keepdim=True))
            return rp, jo, cr, cj
    else:
        if cache_hit and cached_entry is not None:
            root_pos_var = (
                cached_entry["root_pos"].to(device=device, dtype=torch.float32).clone().detach().requires_grad_(True)
            )
            joint_omega_var = (
                cached_entry["joint_omega"].to(device=device, dtype=torch.float32).clone().detach().requires_grad_(True)
            )
        else:
            root_pos_var = obs_root_dev.clone().detach().requires_grad_(True)
            joint_omega_var = obs_omega_dev.clone().detach().requires_grad_(True)
        opt_params = [root_pos_var, joint_omega_var]
        k4_r = None
        k4_j = None

        def decode_traj() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            return root_pos_var, joint_omega_var, zero_scalar, zero_scalar  # type: ignore[return-value]

    require_contact_evidence = True
    last_evidence: dict[str, Any] = {"passed": False}

    def compute_loss(*, collect_evidence: bool = False) -> torch.Tensor:
        nonlocal last_evidence
        root_pos, joint_omega, cr_act, cj_act = decode_traj()
        wR, wt, wtail = rig.fk(root_pos, joint_omega)
        pads_packed, fg = rig.eval_contact_pads_and_floor_guard(wR, wt)

        tgt_t_child = tgt_t[:, 1:] if tgt_t_child_static is None else tgt_t_child_static
        tgt_tail_child = tgt_tail[:, 1:] if tgt_tail_child_static is None else tgt_tail_child_static
        l_obs_pos = F.huber_loss(wt[:, 1:], tgt_t_child, delta=0.05) + F.huber_loss(
            wtail[:, 1:], tgt_tail_child, delta=0.05
        )
        l_obs_rot = F.huber_loss(joint_omega, obs_omega_dev, delta=0.08)
        loss_obs = w["obs_pos"] * l_obs_pos + w["obs_rot"] * l_obs_rot

        if is_loop:
            r_next = torch.roll(root_pos, -1, 0)
            if stride_pad_root is not None:
                r_next = r_next + stride_pad_root
            rv = r_next - root_pos
            ra = torch.roll(rv, -1, 0) - rv
            rj = torch.roll(ra, -1, 0) - ra

            qv = torch.roll(joint_omega, -1, 0) - joint_omega
            qa = torch.roll(qv, -1, 0) - qv
            qj = torch.roll(qa, -1, 0) - qa
            spec_pen = (k4_r * cr_act.pow(2)).mean() + (k4_j * cj_act.pow(2)).mean()  # type: ignore[operator]
        else:
            rv = root_pos[1:] - root_pos[:-1]
            ra = rv[1:] - rv[:-1]
            rj = ra[1:] - ra[:-1]
            qv = joint_omega[1:] - joint_omega[:-1]
            qa = qv[1:] - qv[:-1]
            qj = qa[1:] - qa[:-1]
            spec_pen = zero_scalar

        loss_smooth = (
            w["smooth_vel"] * (rv.pow(2).mean() + qv.pow(2).mean())
            + w["smooth_acc"] * (ra.pow(2).mean() + qa.pow(2).mean())
            + w["smooth_jerk"] * (rj.pow(2).mean() + qj.pow(2).mean())
            + w["spectral_k4"] * spec_pen
        )

        if c_act > 0 and cw_dev is not None:
            if cw_needs_grad:
                cw_active_cur: torch.Tensor | None = cw_dev[:, :c_act]
                cw_pair_cur: torch.Tensor | None = (
                    (cw_active_cur * torch.roll(cw_active_cur, -1, 0))
                    if is_loop
                    else ((cw_active_cur[:-1] * cw_active_cur[1:]) if T > 1 else None)
                )
            else:
                cw_active_cur = cw_active_static
                cw_pair_cur = cw_pair_static
        else:
            cw_active_cur = None
            cw_pair_cur = None

        pen_bones = (
            F.relu(rig.z_floor - wt[:, 1:, 2]).pow(2).sum(dim=-1)
            + F.relu(rig.z_floor - wtail[:, 1:, 2]).pow(2).sum(dim=-1)
        ).mean()
        pen_global = F.relu(rig.z_floor - fg[..., 2]).pow(2).sum(dim=-1).mean() if fg is not None else zero_scalar
        pen_pads, stance_z_loss, foot_slip_loss, _, pad_ev = compute_batched_pad_losses(
            rig,
            pads_packed,
            cw_active_cur,
            cw_pair_cur,
            is_loop=is_loop,
            stride_pad_xy=stride_pad_xy,
            zero_scalar=zero_scalar,
            compute_evidence=collect_evidence,
            fps_ref=fps,
        )

        obs_rz_clamped = (
            torch.clamp(obs_root_dev[:, 2], min=rig.z_floor) if obs_rz_clamped_static is None else obs_rz_clamped_static
        )
        l_torso_z = F.relu(obs_rz_clamped - root_pos[:, 2] - 0.025).pow(2).mean()
        loss_contact = (
            w["floor"] * (pen_bones + pen_pads + pen_global)
            + w["stance_z"] * stance_z_loss
            + w["foot_slip"] * foot_slip_loss
            + w["torso_z"] * l_torso_z
        )

        if has_col and col_p is not None and col_q is not None and col_min_dists_u0 is not None:
            dists = batch_segment_distance(wt[:, col_p], wtail[:, col_p], wt[:, col_q], wtail[:, col_q])
            pen_col = F.relu(col_min_dists_u0 - dists)
            loss_col = w["self_col"] * pen_col.pow(2).sum(dim=-1).mean()
        else:
            pen_col = None
            loss_col = zero_scalar

        sw, tw, sw_xz = swing_twist_angles_y(joint_omega[:, 1:])
        sw_excess = F.relu(sw - swing_max_child)
        tw_excess = F.relu(tw - twist_hi) + F.relu(twist_lo - tw)
        loss_anat = w["anat"] * (sw_excess.pow(2).sum(dim=-1).mean() + tw_excess.pow(2).sum(dim=-1).mean())
        if has_hinge:
            loss_anat = loss_anat + w["hinge_off"] * sw_xz[:, hinge_mask, 1].pow(2).sum(dim=-1).mean()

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
                    float(pen_col.max().item() * 1000.0) if (pen_col is not None and pen_col.numel() > 0) else 0.0
                )
                if sw_excess.numel() > 0:
                    max_anat_deg = float(max(sw_excess.max().item(), tw_excess.max().item()) * 180.0 / math.pi)
                else:
                    max_anat_deg = 0.0
                if is_loop:
                    loop_ev = evaluate_loop_continuity_residuals(root_pos, joint_omega, root_motion_stride=stride_dev)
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

        return loss_obs + loss_smooth + loss_contact + loss_col + loss_anat

    # Minimum steps before full-order early stopping is eligible.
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

    opt: torch.optim.Adam | None = None
    sched: torch.optim.lr_scheduler.CosineAnnealingLR | None = None
    if n_adam_steps > 0:
        opt = torch.optim.Adam(opt_params, lr=0.035, eps=1e-5)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, n_adam_steps), eta_min=0.002)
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
                # Evaluate loss and physics evidence strictly on the POST-update state that would be returned.
                with torch.no_grad():
                    post_loss = float(compute_loss(collect_evidence=True).item())
                if controller.observe(step_idx, post_loss, bool(last_evidence.get("passed", False)), last_evidence):
                    break

        if split_fourier and not high_modes_active:
            _promote_high_modes(opt, sched, adam_steps_run)

    # Consolidate split Fourier parameters into full tensors for L-BFGS / export.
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

    # Final post-optimization verification & hard invariant: never return early-stopped if physics gate fails!
    with torch.no_grad():
        final_loss = float(compute_loss(collect_evidence=True).item())

    if (
        adaptive_budget
        and (controller.early_stopped or lbfgs_early_stopped)
        and not bool(last_evidence.get("passed", False))
    ):
        rem_adam = n_adam_steps - adam_steps_run
        if rem_adam > 0:
            opt_rem = torch.optim.Adam(opt_params, lr=0.015, eps=1e-5)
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
        rp_out, jo_out, _, _ = decode_traj()

    cache_stored = False
    if (
        warm_start_cache is not None
        and cache_key is not None
        and math.isfinite(final_loss)
        and bool(last_evidence.get("passed", False))
    ):
        if is_loop and c_root is not None and c_joint is not None:
            warm_start_cache.put(
                cache_key,
                {
                    "c_root": c_root.detach().cpu().clone(),
                    "c_joint": c_joint.detach().cpu().clone(),
                    "final_loss": final_loss,
                },
            )
            cache_stored = True
        elif not is_loop and root_pos_var is not None and joint_omega_var is not None:
            warm_start_cache.put(
                cache_key,
                {
                    "root_pos": root_pos_var.detach().cpu().clone(),
                    "joint_omega": joint_omega_var.detach().cpu().clone(),
                    "final_loss": final_loss,
                },
            )
            cache_stored = True

    if diagnostics_out is not None:
        diagnostics_out.update(
            {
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
                "fallback_to_full_budget": bool(
                    adaptive_budget and not controller.early_stopped and not lbfgs_early_stopped
                ),
                "physics_evidence": dict(last_evidence),
                "cache_hit": bool(cache_hit),
                "cache_stored": bool(cache_stored),
                "cache_key": cache_key,
            }
        )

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
    rp = (
        root_pos.detach().cpu().numpy()
        if isinstance(root_pos, torch.Tensor)
        else np.asarray(root_pos, dtype=np.float32)
    )

    if is_loop:
        q_closed = np.concatenate([q, q[0:1]], axis=0)
        if root_motion_stride is not None:
            st = (
                root_motion_stride.detach().cpu().numpy()
                if isinstance(root_motion_stride, torch.Tensor)
                else np.asarray(root_motion_stride, dtype=np.float32)
            )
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
        st_np = (
            root_motion_stride.detach().cpu().numpy()
            if isinstance(root_motion_stride, torch.Tensor)
            else np.asarray(root_motion_stride, dtype=np.float32)
        )
        save_kwargs["stride_vec"] = st_np.astype(np.float32)
    if contacts is not None:
        c_np = (
            contacts.detach().cpu().numpy()
            if isinstance(contacts, torch.Tensor)
            else np.asarray(contacts, dtype=np.float32)
        )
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
