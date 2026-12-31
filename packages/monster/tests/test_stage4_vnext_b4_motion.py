"""Stage 4 B4 automated tests for layered batched FK, vectorized pad losses,
low-order spectral warmup, physics-evidence adaptive budget, and strict warm-start caching.
"""

from __future__ import annotations

import ast
import copy
import inspect
import math
import sys
import unittest
from pathlib import Path
from typing import Any

MONSTER_ROOT = Path(__file__).resolve().parents[1]
WORKER_DIR = MONSTER_ROOT / "worker"
if str(WORKER_DIR) not in sys.path:
    sys.path.insert(0, str(WORKER_DIR))


def _has_torch() -> bool:
    try:
        import torch  # noqa: F401
        return True
    except ImportError:
        return False


def _has_cv2_and_torch() -> bool:
    try:
        import cv2  # noqa: F401
        import numpy  # noqa: F401
        import torch  # noqa: F401
        return True
    except ImportError:
        return False


def _build_custom_rig_dict(
    *,
    n_bones: int = 80,
    max_depth: int = 11,
    multi_root: bool = False,
    shuffle_bone_order: bool = False,
    pad_verts: tuple[int, ...] = (5, 13, 9, 17),
    mixed_rigid_pad: bool = False,
    include_pads: bool = True,
    seed: int = 42,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Construct a geometrically clean synthetic quadruped rig with optional multi-root, props, and shuffled order."""
    import numpy as np
    import torch
    import vnext_motion_solver as vms

    rng = np.random.default_rng(seed)
    parents = [-1]
    depths = [0]
    names = ["Root"]
    roles = ["root"]

    prev = 0
    for i in range(1, 6):
        parents.append(prev)
        depths.append(depths[prev] + 1)
        names.append("Hips" if i == 1 else f"Spine_{i - 1}")
        roles.append("pelvis" if i == 1 else "spine")
        prev = len(parents) - 1
    chest = prev

    for i in range(2):
        parents.append(prev)
        depths.append(depths[prev] + 1)
        names.append(f"Neck_{i}" if i == 0 else "Head")
        roles.append("neck" if i == 0 else "head")
        prev = len(parents) - 1
    head_id = prev

    prev = 1
    for i in range(max(1, max_depth - 2)):
        if len(parents) >= n_bones:
            break
        parents.append(prev)
        depths.append(depths[prev] + 1)
        names.append(f"Tail_{i}")
        roles.append("tail")
        prev = len(parents) - 1

    limb_specs = [
        ("FL", chest, ["Shoulder.L", "Arm.L", "LowerArm.L", "Hand.L", "Paw_F.L"]),
        ("FR", chest, ["Shoulder.R", "Arm.R", "LowerArm.R", "Hand.R", "Paw_F.R"]),
        ("HL", 1, ["UpperLeg.L", "LowerLeg.L", "Foot.L", "Toe.L"]),
        ("HR", 1, ["UpperLeg.R", "LowerLeg.R", "Foot.R", "Toe.R"]),
    ]
    pad_bone_names: list[str] = []
    for _, anchor, lnames in limb_specs:
        prev = anchor
        for bn in lnames:
            if len(parents) >= n_bones:
                break
            parents.append(prev)
            depths.append(depths[prev] + 1)
            names.append(bn)
            roles.append("limb")
            prev = len(parents) - 1
        pad_bone_names.append(names[prev])

    if multi_root and len(parents) + 2 <= n_bones:
        r2 = len(parents)
        parents.append(-1)
        depths.append(0)
        names.append("Prop_FloatingOrb_Root")
        roles.append("prop")
        parents.append(r2)
        depths.append(1)
        names.append("Prop_FloatingOrb_Tip")
        roles.append("prop")
    elif multi_root:
        # Ensure multi_root rigs always contain at least two roots even for small n_bones.
        parents[-2] = -1
        depths[-2] = 0
        names[-2] = "Prop_FloatingOrb_Root"
        roles[-2] = "prop"
        parents[-1] = len(parents) - 2
        depths[-1] = 1
        names[-1] = "Prop_FloatingOrb_Tip"
        roles[-1] = "prop"

    upper_anchors = [i for i in range(1, head_id + 1) if depths[i] < max_depth - 1]
    idx_extra = 0
    while len(parents) < n_bones:
        p = upper_anchors[idx_extra % len(upper_anchors)]
        d = depths[p] + 1
        parents.append(p)
        depths.append(d)
        names.append(f"Prop_Gear_{idx_extra}" if idx_extra % 4 == 0 else f"WingRib_{idx_extra}")
        roles.append("prop" if idx_extra % 4 == 0 else "secondary")
        if d < max_depth - 1:
            upper_anchors.append(len(parents) - 1)
        idx_extra += 1

    N = len(parents)
    rest_local = np.tile(np.eye(4, dtype=np.float32), (N, 1, 1))
    lengths = np.full(N, 0.12, dtype=np.float32)
    for i in range(N):
        if parents[i] < 0:
            if i == 0:
                rest_local[i, :3, 3] = [0.0, 0.0, 0.85]
            else:
                rest_local[i, :3, 3] = [0.45, 0.10, 1.05]
        elif "UpperLeg" in names[i] or "Shoulder" in names[i]:
            sgn = -1.0 if ".L" in names[i] else 1.0
            y_off = 0.22 if "Shoulder" in names[i] else -0.18
            rest_local[i, :3, 3] = [0.18 * sgn, y_off, -0.12]
        elif any(k in names[i] for k in ("Arm.", "LowerArm", "Hand", "Paw", "LowerLeg", "Foot", "Toe")):
            rest_local[i, :3, 3] = [0.0, 0.01, -0.16]
        elif "Tail_" in names[i]:
            rest_local[i, :3, 3] = [0.0, -0.09, 0.01]
        elif "Prop_" in names[i] or "WingRib_" in names[i]:
            sgn = -1.0 if (i % 2 == 0) else 1.0
            rest_local[i, :3, 3] = [0.05 * sgn, float(rng.uniform(-0.03, 0.04)), 0.04]
            lengths[i] = 0.08
        else:
            rest_local[i, :3, 3] = [0.0, 0.10, 0.03]

    rest_world = np.zeros_like(rest_local)
    for i in range(N):
        rest_world[i] = rest_local[i] if parents[i] < 0 else (rest_world[parents[i]] @ rest_local[i])

    pad_ids_pre = [names.index(bn) for bn in pad_bone_names]
    min_limb_z = min(float(rest_world[bi, 2, 3]) for bi in pad_ids_pre)
    rest_local[0, 2, 3] += 0.025 - min_limb_z
    for i in range(N):
        rest_world[i] = rest_local[i] if parents[i] < 0 else (rest_world[parents[i]] @ rest_local[i])

    if shuffle_bone_order:
        # Keep index 0 as Root (solver convention: joint_omega[:, 1:] are child/non-root-0 bones),
        # and reverse/shuffle indices 1..N-1 so many parents have index > child index!
        perm = [0] + list(reversed(range(1, N)))
        inv_perm = [0] * N
        for new_i, old_i in enumerate(perm):
            inv_perm[old_i] = new_i
        names = [names[old_i] for old_i in perm]
        roles = [roles[old_i] for old_i in perm]
        parents = [-1 if parents[old_i] < 0 else inv_perm[parents[old_i]] for old_i in perm]
        rest_local = rest_local[perm]
        rest_world = rest_world[perm]
        lengths = lengths[perm]

    wt_t = torch.tensor(rest_world[:, :3, 3], dtype=torch.float32).unsqueeze(0)
    wR_t = torch.tensor(rest_world[:, :3, :3], dtype=torch.float32).unsqueeze(0)
    lt_t = torch.zeros((N, 3), dtype=torch.float32)
    lt_t[:, 1] = torch.tensor(lengths, dtype=torch.float32)
    wtail_t = wt_t + torch.matmul(wR_t, lt_t.unsqueeze(0).unsqueeze(-1)).squeeze(-1)

    col_pairs = []
    for i in range(1, min(N, 36)):
        for j in range(i + 2, min(N, 36)):
            if parents[i] != j and parents[j] != i and parents[i] != parents[j]:
                col_pairs.append([i, j])
    if col_pairs:
        cp_all = torch.tensor(col_pairs, dtype=torch.long)
        d_rest = vms.batch_segment_distance(
            wt_t[:, cp_all[:, 0]], wtail_t[:, cp_all[:, 0]], wt_t[:, cp_all[:, 1]], wtail_t[:, cp_all[:, 1]]
        )[0].numpy()
        valid_pairs = [col_pairs[k] for k in range(len(col_pairs)) if d_rest[k] > 0.14][:80]
    else:
        valid_pairs = []
    col_pairs_arr = np.array(valid_pairs, dtype=np.int64).reshape(-1, 2)
    col_min_dists = np.full((len(col_pairs_arr),), 0.06, dtype=np.float32)

    torso_ids = [i for i, r in enumerate(roles) if r in ("pelvis", "spine", "neck", "head")]
    fg_n = 48
    fg_verts = rng.uniform(-0.20, 0.20, size=(fg_n, 3)).astype(np.float32)
    fg_verts[:, 2] += 0.65
    fg_bidx = rng.choice(torso_ids, size=(fg_n, 4)).astype(np.int64)
    fg_bw = rng.dirichlet(np.ones(4), size=fg_n).astype(np.float32)

    rig_data = {
        "bone_names": np.array(names),
        "parents": np.array(parents, dtype=np.int32),
        "roles": np.array(roles),
        "rest_local": rest_local,
        "rest_world": rest_world,
        "lengths": lengths,
        "swing_max": np.full(N, 1.35, dtype=np.float32),
        "twist_lim": np.tile(np.array([-0.85, 0.85], dtype=np.float32), (N, 1)),
        "is_hinge": np.array([("Lower" in n) for n in names], dtype=bool),
        "col_pairs": col_pairs_arr,
        "col_min_dists": col_min_dists,
        "z_floor": np.array([0.0], dtype=np.float32),
        "height": np.array([1.15], dtype=np.float32),
        "archetype": np.array(["quadruped"]),
        "floor_guard_verts": fg_verts,
        "floor_guard_bidx": fg_bidx,
        "floor_guard_bw": fg_bw,
    }

    pads: dict[str, Any] = {}
    if include_pads:
        quads = ["FL", "FR", "HL", "HR"]
        for pi, bn in enumerate(pad_bone_names):
            bi = names.index(bn)
            nv = pad_verts[pi % len(pad_verts)]
            base = rest_world[bi, :3, 3]
            if mixed_rigid_pad and pi % 2 == 1:
                pad_loc = rng.uniform(-0.025, 0.025, size=(nv, 3)).astype(np.float32)
                pads[bn] = {
                    "bone_idx": bi,
                    "quadrant": quads[pi],
                    "pad_local": pad_loc.tolist(),
                }
            else:
                v = base[None, :] + rng.uniform(-0.025, 0.025, size=(nv, 3)).astype(np.float32)
                v[:, 2] = np.maximum(v[:, 2], 0.005)
                bidx = np.zeros((nv, 4), dtype=np.int64)
                bidx[:, 0] = bi
                bidx[:, 1] = max(0, parents[bi])
                bw = np.zeros((nv, 4), dtype=np.float32)
                bw[:, 0] = 0.8
                bw[:, 1] = 0.2
                pads[bn] = {
                    "bone_idx": bi,
                    "quadrant": quads[pi],
                    "verts_rest_w": v.tolist(),
                    "bone_indices": bidx.tolist(),
                    "bone_weights": bw.tolist(),
                }
    return rig_data, pads


def _build_pure_chain_rig_dict(n_bones: int = 10) -> dict[str, Any]:
    import numpy as np

    parents = [-1] + list(range(n_bones - 1))
    names = ["Root"] + [f"Seg_{i}" for i in range(1, n_bones)]
    roles = ["root"] + ["tail"] * (n_bones - 1)
    rest_local = np.tile(np.eye(4, dtype=np.float32), (n_bones, 1, 1))
    rest_local[0, :3, 3] = [0.0, 0.0, 0.8]
    for i in range(1, n_bones):
        rest_local[i, :3, 3] = [0.0, 0.12, 0.02]
    rest_world = np.zeros_like(rest_local)
    for i in range(n_bones):
        rest_world[i] = rest_local[i] if parents[i] < 0 else (rest_world[parents[i]] @ rest_local[i])
    return {
        "bone_names": np.array(names),
        "parents": np.array(parents, dtype=np.int32),
        "roles": np.array(roles),
        "rest_local": rest_local,
        "rest_world": rest_world,
        "lengths": np.full(n_bones, 0.12, dtype=np.float32),
        "swing_max": np.full(n_bones, 1.3, dtype=np.float32),
        "twist_lim": np.tile(np.array([-0.8, 0.8], dtype=np.float32), (n_bones, 1)),
        "is_hinge": np.zeros(n_bones, dtype=bool),
        "col_pairs": np.zeros((0, 2), dtype=np.int64),
        "col_min_dists": np.zeros((0,), dtype=np.float32),
        "z_floor": np.array([0.0], dtype=np.float32),
        "height": np.array([1.0], dtype=np.float32),
        "archetype": np.array(["quadruped"]),
    }


def _reference_per_pad_losses(
    rig: Any,
    wR: Any,
    wt: Any,
    cw_dev: Any | None,
    *,
    is_loop: bool,
    stride_dev: Any | None,
    target_ee_world: list[Any] | None = None,
) -> tuple[Any, Any, Any, Any]:
    """Reference loop-over-pads loss matching 47aa01d0 baseline exactly."""
    import torch
    import torch.nn.functional as F

    device = wR.device
    T = wR.shape[0]
    pads = []
    for pad in rig.contact_pads_lbs:
        if pad["mode"] == "lbs":
            pads.append(rig.lbs_transform(wR, wt, pad["verts_w"], pad["bidx"], pad["bw"]))
        else:
            bi = int(pad["bone_idx"])
            pads.append(torch.einsum("tij,mj->tmi", wR[:, bi], pad["pad_local"]) + wt[:, bi].unsqueeze(1))

    pen_pads = torch.tensor(0.0, device=device)
    stance_z = torch.tensor(0.0, device=device)
    slip = torch.tensor(0.0, device=device)
    l_ee = torch.tensor(0.0, device=device)
    for ci, p in enumerate(pads):
        pen_pads = pen_pads + F.relu(rig.z_floor - p[..., 2]).pow(2).sum(dim=-1).mean()
        if target_ee_world is not None:
            l_ee = l_ee + F.huber_loss(p.mean(dim=1), target_ee_world[ci], delta=0.06)
        if cw_dev is not None and ci < cw_dev.shape[1]:
            cw = cw_dev[:, ci]
            pad_min_z = p[..., 2].min(dim=-1).values
            stance_z = stance_z + (cw * (pad_min_z - rig.z_floor).pow(2)).mean()
            pxy = p[..., :2]
            if is_loop:
                pxy_n = torch.roll(pxy, -1, 0)
                if stride_dev is not None:
                    sp = torch.zeros((T, 1, 2), dtype=pxy.dtype, device=device)
                    sp[-1, 0] = stride_dev[:2]
                    pxy_n = pxy_n + sp
                cw_p = cw * torch.roll(cw, -1, 0)
                slip = slip + (cw_p * (pxy_n - pxy).pow(2).sum(dim=-1).mean(dim=-1)).mean()
            elif T > 1:
                cw_p = cw[:-1] * cw[1:]
                slip = slip + (cw_p * (pxy[1:] - pxy[:-1]).pow(2).sum(dim=-1).mean(dim=-1)).mean()
    return pen_pads, stance_z, slip, l_ee


class Stage4B4SyntaxAndContractTests(unittest.TestCase):
    """Pure-Python AST & API contract checks (runs under both Python 3.13 venv and system Python 3.15)."""

    def test_target_modules_parse_cleanly_and_preserve_cli_signatures(self):
        expected_defs = {
            "vnext_motion_solver.py": {
                "DifferentiableRig": ("fk", "lbs_transform", "contact_pad_world_points", "global_floor_guard_points", "eval_contact_pads_and_floor_guard"),
                "functions": (
                    "solve_spatiotemporal_trajectory",
                    "compute_motion_metrics",
                    "export_hemisphere_continuous_motion_npz",
                    "compute_batched_pad_losses",
                    "evaluate_physics_evidence",
                ),
                "classes": ("TrajectoryWarmStartCache", "AdaptiveConvergenceController"),
            },
            "vnext_retargeting.py": {
                "functions": (
                    "retarget_normalized_clip_to_rig",
                    "build_procedural_quadruped_trot",
                    "build_procedural_pounce_slash",
                    "build_procedural_biped_walk",
                    "build_procedural_biped_run",
                    "create_generic_canine_gallop_clip",
                ),
            },
            "vnext_zero_train_video.py": {
                "functions": (
                    "solve_zero_train_video_to_motion",
                    "recompute_multiview_flow_visibility",
                    "resolve_lbs_chunk_size",
                    "estimate_lbs_chunk_bytes",
                ),
            },
        }
        for fname, spec in expected_defs.items():
            src = (WORKER_DIR / fname).read_text(encoding="utf-8")
            tree = ast.parse(src, filename=fname)
            top_funcs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
            top_classes = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
            for fn in spec.get("functions", ()):
                self.assertIn(fn, top_funcs, f"Missing function {fn} in {fname}")
            for cls in spec.get("classes", ()):
                self.assertIn(cls, top_classes, f"Missing class {cls} in {fname}")
            if "DifferentiableRig" in spec:
                rig_cls = top_classes["DifferentiableRig"]
                methods = {n.name for n in rig_cls.body if isinstance(n, ast.FunctionDef)}
                for m in spec["DifferentiableRig"]:
                    self.assertIn(m, methods, f"Missing DifferentiableRig.{m}")

        # Verify backward-compatible positional/kwarg defaults for all 3 top-level solvers via AST
        def _arg_names(fname: str, func_name: str) -> tuple[list[str], list[str]]:
            tree = ast.parse((WORKER_DIR / fname).read_text(encoding="utf-8"))
            node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == func_name)
            return [a.arg for a in node.args.args], [a.arg for a in node.args.kwonlyargs]

        pos, kw = _arg_names("vnext_motion_solver.py", "solve_spatiotemporal_trajectory")
        self.assertEqual(pos, ["rig", "obs_root_pos", "obs_joint_omega", "contact_weights"])
        for req_kw in ("is_loop", "root_motion_stride", "n_harmonics", "n_adam_steps", "n_lbfgs_steps", "obs_joint_positions", "weights"):
            self.assertIn(req_kw, kw)

        pos, kw = _arg_names("vnext_retargeting.py", "retarget_normalized_clip_to_rig")
        self.assertEqual(pos, ["rig", "ext_clip"])
        for req_kw in ("n_harmonics", "n_adam_steps", "n_lbfgs_steps", "limb_scale_ratio"):
            self.assertIn(req_kw, kw)

        pos, kw = _arg_names("vnext_zero_train_video.py", "solve_zero_train_video_to_motion")
        self.assertEqual(pos, ["rig", "proxy_mesh_npz", "view_specs"])
        for req_kw in ("stage1_adam_steps", "stage2_adam_steps", "lbfgs_steps", "rerasterize_stride", "lbs_chunk_size", "lbs_memory_budget_mb", "out_motion_npz"):
            self.assertIn(req_kw, kw)


@unittest.skipUnless(_has_torch(), "torch not installed")
class Stage4B4LayeredFkAndVectorizationTests(unittest.TestCase):
    def test_layered_fk_forward_and_backward_equivalence_all_topologies(self):
        import torch
        import vnext_motion_solver as vms

        configs = [
            ("80bone_standard", dict(n_bones=80, max_depth=11, multi_root=False, shuffle_bone_order=False)),
            ("80bone_multiroot_props", dict(n_bones=80, max_depth=11, multi_root=True, shuffle_bone_order=False)),
            ("80bone_shuffled_non_topo", dict(n_bones=80, max_depth=11, multi_root=True, shuffle_bone_order=True)),
            ("small_shuffled", dict(n_bones=12, max_depth=6, multi_root=True, shuffle_bone_order=True)),
        ]
        for label, cfg in configs:
            with self.subTest(config=label):
                rd, pads = _build_custom_rig_dict(**cfg)
                rig_serial = vms.DifferentiableRig(rd, pads, device="cpu", fk_mode="serial")
                rig_layered = vms.DifferentiableRig(rd, pads, device="cpu", fk_mode="layered")
                self.assertFalse(rig_serial.use_layered_fk)
                self.assertTrue(rig_layered.use_layered_fk)

                if cfg["multi_root"]:
                    self.assertGreaterEqual(len(rig_layered.root_indices), 2)
                if cfg["shuffle_bone_order"]:
                    self.assertTrue(any(p > i for i, p in enumerate(rig_layered.parents) if p >= 0))

                torch.manual_seed(7)
                T = 24
                rp = torch.randn((T, 3), dtype=torch.float32, requires_grad=True)
                jo = (torch.randn((T, rig_layered.n_bones, 3), dtype=torch.float32) * 0.35).detach().requires_grad_(True)
                w_r = torch.randn((T, rig_layered.n_bones, 3, 3))
                w_t = torch.randn((T, rig_layered.n_bones, 3))
                w_tl = torch.randn((T, rig_layered.n_bones, 3))

                wR_s, wt_s, wtl_s = rig_serial.fk(rp, jo)
                loss_s = (wR_s * w_r).sum() + (wt_s * w_t).sum() + (wtl_s * w_tl).sum()
                g_rp_s, g_jo_s = torch.autograd.grad(loss_s, (rp, jo))

                wR_l, wt_l, wtl_l = rig_layered.fk(rp, jo)
                loss_l = (wR_l * w_r).sum() + (wt_l * w_t).sum() + (wtl_l * w_tl).sum()
                g_rp_l, g_jo_l = torch.autograd.grad(loss_l, (rp, jo))

                self.assertLess((wR_s - wR_l).abs().max().item(), 1e-5)
                self.assertLess((wt_s - wt_l).abs().max().item(), 1e-5)
                self.assertLess((wtl_s - wtl_l).abs().max().item(), 1e-5)
                self.assertLess((g_rp_s - g_rp_l).abs().max().item(), 2e-4)
                self.assertLess((g_jo_s - g_jo_l).abs().max().item(), 2e-4)

    def test_cycle_and_invalid_parent_rejected(self):
        import numpy as np
        import vnext_motion_solver as vms

        rd = _build_pure_chain_rig_dict(5)
        rd_cyc = copy.deepcopy(rd)
        rd_cyc["parents"] = np.array([1, 2, 0, 2, 3], dtype=np.int32)
        with self.assertRaises(ValueError):
            vms.DifferentiableRig(rd_cyc, None, device="cpu")

        rd_oob = copy.deepcopy(rd)
        rd_oob["parents"] = np.array([-1, 0, 99, 2, 3], dtype=np.int32)
        with self.assertRaises(ValueError):
            vms.DifferentiableRig(rd_oob, None, device="cpu")

    def test_short_chain_cpu_threshold_guard(self):
        import vnext_motion_solver as vms

        # Pure serial chains (even 24 bones!) must stay on serial path on CPU
        for n in (6, 10, 16, 24):
            rig_chain = vms.DifferentiableRig(_build_pure_chain_rig_dict(n), None, device="cpu", fk_mode="auto")
            self.assertFalse(rig_chain.use_layered_fk, f"Pure chain N={n} should stay serial on CPU")

        # Small branched rig (<16 bones) must stay serial on CPU
        rd_small, pads_small = _build_custom_rig_dict(n_bones=12, max_depth=6)
        rig_small = vms.DifferentiableRig(rd_small, pads_small, device="cpu", fk_mode="auto")
        self.assertFalse(rig_small.use_layered_fk)

        # 80-bone ~11-layer rig must automatically enable layered batched FK
        rd80, pads80 = _build_custom_rig_dict(n_bones=80, max_depth=11)
        rig80 = vms.DifferentiableRig(rd80, pads80, device="cpu", fk_mode="auto")
        self.assertTrue(rig80.use_layered_fk)
        self.assertLessEqual(rig80.n_fk_layers, 12)

    def test_masked_unequal_and_mixed_pad_losses_exact_value_and_grad(self):
        import torch
        import vnext_motion_solver as vms

        for mixed in (False, True):
            for is_loop in (True, False):
                for has_stride in (True, False):
                    if not is_loop and has_stride:
                        continue
                    with self.subTest(mixed_rigid=mixed, is_loop=is_loop, has_stride=has_stride):
                        rd, pads = _build_custom_rig_dict(
                            n_bones=32, max_depth=9, pad_verts=(3, 11, 7, 15), mixed_rigid_pad=mixed
                        )
                        rig = vms.DifferentiableRig(rd, pads, device="cpu")
                        T = 16
                        torch.manual_seed(11)
                        rp = torch.randn((T, 3), requires_grad=True)
                        jo = (torch.randn((T, rig.n_bones, 3)) * 0.25).detach().requires_grad_(True)
                        cw = torch.rand((T, rig.n_contacts))
                        stride = torch.tensor([0.0, 0.55, 0.0]) if has_stride else None
                        tgt_ee = [torch.randn((T, 3)) for _ in range(rig.n_contacts)]

                        wR1, wt1, _ = rig.fk(rp, jo)
                        ref_pen, ref_st, ref_sl, ref_ee = _reference_per_pad_losses(
                            rig, wR1, wt1, cw, is_loop=is_loop, stride_dev=stride, target_ee_world=tgt_ee
                        )
                        ref_tot = 3000.0 * ref_pen + 650.0 * ref_st + 5000.0 * ref_sl + 18.0 * ref_ee
                        g_ref = torch.autograd.grad(ref_tot, (rp, jo))

                        wR2, wt2, _ = rig.fk(rp, jo)
                        pads_packed, fg = rig.eval_contact_pads_and_floor_guard(wR2, wt2)
                        stride_pad_xy = None
                        if is_loop and stride is not None:
                            stride_pad_xy = torch.zeros((T, 1, 1, 2))
                            stride_pad_xy[-1, 0, 0] = stride[:2]
                        cw_pair = (cw * torch.roll(cw, -1, 0)) if is_loop else (cw[:-1] * cw[1:])
                        new_pen, new_st, new_sl, new_ee, _ = vms.compute_batched_pad_losses(
                            rig,
                            pads_packed,
                            cw,
                            cw_pair,
                            is_loop=is_loop,
                            stride_pad_xy=stride_pad_xy,
                            zero_scalar=torch.zeros(()),
                            target_ee_stack=torch.stack(tgt_ee, dim=1),
                        )
                        new_tot = 3000.0 * new_pen + 650.0 * new_st + 5000.0 * new_sl + 18.0 * new_ee
                        g_new = torch.autograd.grad(new_tot, (rp, jo))

                        self.assertIsNotNone(fg)
                        torch.testing.assert_close(new_pen, ref_pen, rtol=1e-5, atol=1e-5)
                        torch.testing.assert_close(new_st, ref_st, rtol=1e-5, atol=1e-5)
                        torch.testing.assert_close(new_sl, ref_sl, rtol=1e-5, atol=1e-5)
                        torch.testing.assert_close(new_ee, ref_ee, rtol=1e-5, atol=1e-5)
                        torch.testing.assert_close(g_new[0], g_ref[0], rtol=1e-4, atol=5e-4)
                        torch.testing.assert_close(g_new[1], g_ref[1], rtol=1e-4, atol=5e-4)
                        self.assertTrue(torch.isfinite(g_new[0]).all())
                        self.assertTrue(torch.isfinite(g_new[1]).all())

    def test_fixed_step_solver_equivalence_loop_once_inplace_rootmotion(self):
        import torch
        import vnext_motion_solver as vms
        import vnext_retargeting as vret

        rd, pads = _build_custom_rig_dict(
            n_bones=36, max_depth=9, multi_root=True, shuffle_bone_order=True, pad_verts=(4, 9, 6, 11)
        )
        rig_serial = vms.DifferentiableRig(rd, pads, device="cpu", fk_mode="serial")
        rig_layered = vms.DifferentiableRig(rd, pads, device="cpu", fk_mode="layered")

        r_loop, o_loop, c_loop, s_loop = vret.build_procedural_quadruped_trot(rig_layered, T=24)
        r_once, o_once, c_once = vret.build_procedural_pounce_slash(rig_layered, T=20)

        cases = [
            ("loop_root_motion", r_loop, o_loop, c_loop, True, s_loop),
            ("loop_in_place", r_loop * 0.1, o_loop, c_loop, True, None),
            ("once_root_motion", r_once, o_once, c_once, False, None),
            ("once_in_place", r_once * 0.0, o_once, c_once, False, None),
        ]
        for name, r_in, o_in, c_in, is_loop, stride in cases:
            with self.subTest(case=name):
                rp_s, jo_s, _, loss_s = vms.solve_spatiotemporal_trajectory(
                    rig_serial, r_in, o_in, c_in,
                    is_loop=is_loop, root_motion_stride=stride,
                    n_harmonics=5, n_adam_steps=20, n_lbfgs_steps=0,
                    adaptive_budget=False, spectral_warmup=False,
                )
                rp_l, jo_l, _, loss_l = vms.solve_spatiotemporal_trajectory(
                    rig_layered, r_in, o_in, c_in,
                    is_loop=is_loop, root_motion_stride=stride,
                    n_harmonics=5, n_adam_steps=20, n_lbfgs_steps=0,
                    adaptive_budget=False, spectral_warmup=False,
                )
                self.assertLess((rp_s - rp_l).abs().max().item(), 2e-4)
                self.assertLess((jo_s - jo_l).abs().max().item(), 5e-4)
                self.assertLess(abs(loss_s - loss_l), 2e-4)

    def test_retargeting_fixed_step_equivalence_serial_vs_layered(self):
        import vnext_motion_solver as vms
        import vnext_retargeting as vret

        rd, pads = _build_custom_rig_dict(n_bones=36, max_depth=9, pad_verts=(4, 10, 6, 8))
        rig_s = vms.DifferentiableRig(rd, pads, device="cpu", fk_mode="serial")
        rig_l = vms.DifferentiableRig(rd, pads, device="cpu", fk_mode="layered")
        clip = vret.create_generic_canine_gallop_clip(T=20, fps=24.0)

        rp_s, jo_s, _, _, m_s = vret.retarget_normalized_clip_to_rig(
            rig_s, clip, n_harmonics=4, n_adam_steps=20, n_lbfgs_steps=0,
            adaptive_budget=False, spectral_warmup=False,
        )
        rp_l, jo_l, _, _, m_l = vret.retarget_normalized_clip_to_rig(
            rig_l, clip, n_harmonics=4, n_adam_steps=20, n_lbfgs_steps=0,
            adaptive_budget=False, spectral_warmup=False,
        )
        self.assertLess((rp_s - rp_l).abs().max().item(), 2e-4)
        self.assertLess((jo_s - jo_l).abs().max().item(), 5e-4)
        self.assertEqual(m_s["solver_budget"]["fk_mode"], "serial")
        self.assertEqual(m_l["solver_budget"]["fk_mode"], "layered")

    @unittest.skipUnless(_has_cv2_and_torch(), "cv2/torch not installed")
    def test_track_b_fixed_step_equivalence_serial_vs_layered(self):
        import numpy as np
        import torch
        import vnext_motion_solver as vms
        import vnext_zero_train_video as vz

        rd, pads = _build_custom_rig_dict(n_bones=36, max_depth=9)
        rig_s = vms.DifferentiableRig(rd, pads, device="cpu", fk_mode="serial")
        rig_l = vms.DifferentiableRig(rd, pads, device="cpu", fk_mode="layered")

        u_verts = np.array(
            [[-0.2, 0.15, 0.55], [0.2, 0.15, 0.55], [0.2, 0.45, 0.95], [-0.2, 0.45, 0.95]],
            dtype=np.float32,
        )
        u_tris = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
        u_bidx = np.array([[2, 0, 0, 0]] * 4, dtype=np.int64)
        u_bw = np.array([[1.0, 0.0, 0.0, 0.0]] * 4, dtype=np.float32)

        W, H = 64, 64
        K = np.array([[85.0, 0.0, W / 2.0], [0.0, 85.0, H / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        R_cw = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float64)
        t_cw = np.array([0.0, 0.75, 2.2], dtype=np.float64)
        mask0, _, _, _, _ = vz.rasterize_visibility_zbuf(u_verts, u_tris, K, R_cw, t_cw, W, H)
        frames = []
        for _ in range(6):
            im = np.full((H, W, 3), 220, dtype=np.uint8)
            im[mask0 > 0] = (60, 90, 140)
            frames.append(im)
        proxy = {"u_verts": u_verts, "u_tris": u_tris, "u_bidx": u_bidx, "u_bw": u_bw}
        vspecs = [{"camera": {"K": K.tolist(), "R_cw": R_cw.tolist(), "t_cw": t_cw.tolist(), "fps": 24.0}, "frames": frames}]

        rp_s, jo_s, rep_s = vz.solve_zero_train_video_to_motion(
            rig_s, proxy, vspecs, stage1_adam_steps=10, stage2_adam_steps=6, lbfgs_steps=0, adaptive_budget=False
        )
        rp_l, jo_l, rep_l = vz.solve_zero_train_video_to_motion(
            rig_l, proxy, vspecs, stage1_adam_steps=10, stage2_adam_steps=6, lbfgs_steps=0, adaptive_budget=False
        )
        self.assertLess((rp_s - rp_l).abs().max().item(), 2e-4)
        self.assertLess((jo_s - jo_l).abs().max().item(), 5e-4)
        self.assertEqual(rep_s["solver_budget"]["fk_mode"], "serial")
        self.assertEqual(rep_l["solver_budget"]["fk_mode"], "layered")


@unittest.skipUnless(_has_torch(), "torch not installed")
class Stage4B4AdaptiveBudgetAndCacheTests(unittest.TestCase):
    def test_convergent_case_early_stops_with_strict_physics_evidence(self):
        import vnext_motion_solver as vms
        import vnext_retargeting as vret

        rd, pads = _build_custom_rig_dict(n_bones=40, max_depth=10, pad_verts=(8, 12, 6, 10))
        rig = vms.DifferentiableRig(rd, pads, device="cpu")
        r_p, o_p, c_p, s_p = vret.build_procedural_quadruped_trot(rig, T=36)

        diag: dict[str, Any] = {}
        rp, jo, _, _ = vms.solve_spatiotemporal_trajectory(
            rig, r_p, o_p, c_p,
            is_loop=True, root_motion_stride=s_p,
            n_harmonics=7, n_adam_steps=260, n_lbfgs_steps=45,
            adaptive_budget=True, spectral_warmup=True, diagnostics_out=diag,
        )
        self.assertTrue(diag["spectral_warmup_used"])
        self.assertIsNotNone(diag["spectral_promoted_step"])
        self.assertTrue(diag["physics_evidence"]["passed"])
        self.assertTrue(diag["adam_early_stopped"])
        self.assertLess(diag["adam_steps_executed"], diag["adam_steps_budget"])
        metrics = vms.compute_motion_metrics(rig, rp, jo, c_p, is_loop=True, root_motion_stride=s_p)
        self.assertLessEqual(metrics["max_floor_pen_mm"], 1.5)
        self.assertLessEqual(metrics["max_self_collision_mm"], 1.0)
        self.assertLessEqual(metrics["max_anat_limit_viol_deg"], 0.5)

    def test_unconvergent_counterexample_unconditionally_falls_back_to_full_budget(self):
        import torch
        import vnext_motion_solver as vms
        import vnext_retargeting as vret

        rd, pads = _build_custom_rig_dict(n_bones=32, max_depth=9)
        rig = vms.DifferentiableRig(rd, pads, device="cpu")
        r_p, o_p, c_p, s_p = vret.build_procedural_quadruped_trot(rig, T=24)

        # Counterexample 1: Impossible physics gate (e.g., 0.0mm floor & 0.0mm/s slip) -> MUST run 100% full budget!
        impossible_gate = {
            "max_floor_pen_mm": -1.0,
            "max_self_collision_mm": -1.0,
            "max_anat_limit_viol_deg": -1.0,
            "mean_stance_hover_mm": -1.0,
            "p95_foot_slip_mms": -1.0,
        }
        diag_solver: dict[str, Any] = {}
        vms.solve_spatiotemporal_trajectory(
            rig, r_p, o_p, c_p,
            is_loop=True, root_motion_stride=s_p,
            n_harmonics=6, n_adam_steps=80, n_lbfgs_steps=15,
            adaptive_budget=True, spectral_warmup=True,
            physics_gate_thresholds=impossible_gate,
            diagnostics_out=diag_solver,
        )
        self.assertEqual(diag_solver["adam_steps_executed"], 80)
        self.assertFalse(diag_solver["adam_early_stopped"])
        self.assertFalse(diag_solver["lbfgs_early_stopped"])
        self.assertTrue(diag_solver["fallback_to_full_budget"])
        self.assertFalse(diag_solver["physics_evidence"]["passed"])

        # Counterexample 2: Physically conflicting trajectory with zero floor weight so floor penetration stays high
        dirty_r = r_p.clone()
        dirty_r[:, 2] = -0.35
        diag_dirty: dict[str, Any] = {}
        vms.solve_spatiotemporal_trajectory(
            rig, dirty_r, o_p, c_p,
            is_loop=True, root_motion_stride=s_p,
            n_harmonics=5, n_adam_steps=70, n_lbfgs_steps=0,
            weights={"floor": 0.0, "stance_z": 0.0},
            adaptive_budget=True, spectral_warmup=True,
            diagnostics_out=diag_dirty,
        )
        self.assertEqual(diag_dirty["adam_steps_executed"], 70)
        self.assertFalse(diag_dirty["adam_early_stopped"])
        self.assertTrue(diag_dirty["fallback_to_full_budget"])
        self.assertFalse(diag_dirty["physics_evidence"]["passed"])
        self.assertGreater(diag_dirty["physics_evidence"]["max_floor_pen_mm"], 100.0)

        # Counterexample 3: Retargeting with impossible gate MUST also run full budget
        clip = vret.create_generic_canine_gallop_clip(T=20, fps=24.0)
        _, _, _, _, m_ret = vret.retarget_normalized_clip_to_rig(
            rig, clip, n_harmonics=5, n_adam_steps=70, n_lbfgs_steps=15,
            adaptive_budget=True, spectral_warmup=True,
            physics_gate_thresholds=impossible_gate,
        )
        sb = m_ret["solver_budget"]
        self.assertEqual(sb["adam_steps_executed"], 70)
        self.assertFalse(sb["adam_early_stopped"])
        self.assertFalse(sb["lbfgs_early_stopped"])
        self.assertTrue(sb["fallback_to_full_budget"])

    @unittest.skipUnless(_has_cv2_and_torch(), "cv2/torch not installed")
    def test_track_b_unconvergent_counterexample_falls_back_to_full_budget(self):
        import numpy as np
        import vnext_motion_solver as vms
        import vnext_zero_train_video as vz

        rd, pads = _build_custom_rig_dict(n_bones=24, max_depth=8)
        rig = vms.DifferentiableRig(rd, pads, device="cpu")
        u_verts = np.array(
            [[-0.2, 0.15, 0.55], [0.2, 0.15, 0.55], [0.2, 0.45, 0.95], [-0.2, 0.45, 0.95]],
            dtype=np.float32,
        )
        u_tris = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
        u_bidx = np.array([[2, 0, 0, 0]] * 4, dtype=np.int64)
        u_bw = np.array([[1.0, 0.0, 0.0, 0.0]] * 4, dtype=np.float32)

        W, H = 64, 64
        K = np.array([[85.0, 0.0, W / 2.0], [0.0, 85.0, H / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        R_cw = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float64)
        t_cw = np.array([0.0, 0.75, 2.2], dtype=np.float64)
        mask0, _, _, _, _ = vz.rasterize_visibility_zbuf(u_verts, u_tris, K, R_cw, t_cw, W, H)
        frames = []
        for _ in range(5):
            im = np.full((H, W, 3), 220, dtype=np.uint8)
            im[mask0 > 0] = (60, 90, 140)
            frames.append(im)
        proxy = {"u_verts": u_verts, "u_tris": u_tris, "u_bidx": u_bidx, "u_bw": u_bw}
        vspecs = [{"camera": {"K": K.tolist(), "R_cw": R_cw.tolist(), "t_cw": t_cw.tolist(), "fps": 24.0}, "frames": frames}]

        impossible_gate = {
            "max_floor_pen_mm": -1.0,
            "max_self_collision_mm": -1.0,
            "max_anat_limit_viol_deg": -1.0,
        }
        _, _, rep = vz.solve_zero_train_video_to_motion(
            rig, proxy, vspecs,
            stage1_adam_steps=50, stage2_adam_steps=50, lbfgs_steps=15,
            adaptive_budget=True,
            physics_gate_thresholds=impossible_gate,
        )
        sb = rep["solver_budget"]
        self.assertEqual(sb["stage1_steps_executed"], 50)
        self.assertEqual(sb["stage2_steps_executed"], 50)
        self.assertFalse(sb["stage1_early_stopped"])
        self.assertFalse(sb["stage2_early_stopped"])
        self.assertFalse(sb["lbfgs_early_stopped"])
        self.assertTrue(sb["fallback_to_full_budget"])
        self.assertFalse(sb["physics_evidence"]["passed"])

    def test_warm_start_cache_strict_4d_fingerprint_no_false_reuse(self):
        import copy as _copy
        import torch
        import vnext_motion_solver as vms
        import vnext_retargeting as vret

        rd, pads = _build_custom_rig_dict(n_bones=24, max_depth=8)
        rig = vms.DifferentiableRig(rd, pads, device="cpu")
        r_p, o_p, c_p, s_p = vret.build_procedural_quadruped_trot(rig, T=20)
        cache = vms.TrajectoryWarmStartCache(max_entries=8)

        # 1. Cold run populates cache
        d0: dict[str, Any] = {}
        vms.solve_spatiotemporal_trajectory(
            rig, r_p, o_p, c_p, is_loop=True, root_motion_stride=s_p,
            n_harmonics=5, n_adam_steps=20, n_lbfgs_steps=0,
            warm_start_cache=cache, diagnostics_out=d0,
        )
        self.assertFalse(d0["cache_hit"])
        self.assertEqual(len(cache), 1)
        key0 = d0["cache_key"]

        # 2. Exact identical call MUST hit cache
        d1: dict[str, Any] = {}
        vms.solve_spatiotemporal_trajectory(
            rig, r_p, o_p, c_p, is_loop=True, root_motion_stride=s_p,
            n_harmonics=5, n_adam_steps=20, n_lbfgs_steps=0,
            warm_start_cache=cache, diagnostics_out=d1,
        )
        self.assertTrue(d1["cache_hit"])
        self.assertEqual(d1["cache_key"], key0)
        self.assertEqual(cache.hits, 1)

        # 3. Mutate Dimension 1: rig_fingerprint (change z_floor by 1mm) -> MUST MISS
        rd_mod = _copy.deepcopy(rd)
        rd_mod["z_floor"] = rd_mod["z_floor"] + 0.001
        rig_mod = vms.DifferentiableRig(rd_mod, pads, device="cpu")
        d_rig: dict[str, Any] = {}
        vms.solve_spatiotemporal_trajectory(
            rig_mod, r_p, o_p, c_p, is_loop=True, root_motion_stride=s_p,
            n_harmonics=5, n_adam_steps=10, n_lbfgs_steps=0,
            warm_start_cache=cache, diagnostics_out=d_rig,
        )
        self.assertFalse(d_rig["cache_hit"])
        self.assertNotEqual(d_rig["cache_key"][0], key0[0])

        # 4. Mutate Dimension 2: input_fingerprint (perturb obs_root_pos by 1e-3) -> MUST MISS
        r_mod = r_p.clone()
        r_mod[0, 2] += 1e-3
        d_in: dict[str, Any] = {}
        vms.solve_spatiotemporal_trajectory(
            rig, r_mod, o_p, c_p, is_loop=True, root_motion_stride=s_p,
            n_harmonics=5, n_adam_steps=10, n_lbfgs_steps=0,
            warm_start_cache=cache, diagnostics_out=d_in,
        )
        self.assertFalse(d_in["cache_hit"])
        self.assertNotEqual(d_in["cache_key"][1], key0[1])

        # 5. Mutate Dimension 3: constraint_version (change floor weight) -> MUST MISS
        d_con: dict[str, Any] = {}
        vms.solve_spatiotemporal_trajectory(
            rig, r_p, o_p, c_p, is_loop=True, root_motion_stride=s_p,
            n_harmonics=5, n_adam_steps=10, n_lbfgs_steps=0,
            weights={"floor": 3100.0},
            warm_start_cache=cache, diagnostics_out=d_con,
        )
        self.assertFalse(d_con["cache_hit"])
        self.assertNotEqual(d_con["cache_key"][2], key0[2])

        # 6. Mutate Dimension 4: solver_fingerprint (change n_harmonics) -> MUST MISS
        d_sol: dict[str, Any] = {}
        vms.solve_spatiotemporal_trajectory(
            rig, r_p, o_p, c_p, is_loop=True, root_motion_stride=s_p,
            n_harmonics=4, n_adam_steps=10, n_lbfgs_steps=0,
            warm_start_cache=cache, diagnostics_out=d_sol,
        )
        self.assertFalse(d_sol["cache_hit"])
        self.assertNotEqual(d_sol["cache_key"][3], key0[3])

        # 7. Retargeting cache key isolation from trajectory solver & hit/miss check
        clip = vret.create_generic_canine_gallop_clip(T=20, fps=24.0)
        _, _, _, _, mr1 = vret.retarget_normalized_clip_to_rig(
            rig, clip, n_harmonics=4, n_adam_steps=10, n_lbfgs_steps=0, warm_start_cache=cache
        )
        self.assertFalse(mr1["solver_budget"]["cache_hit"])
        _, _, _, _, mr2 = vret.retarget_normalized_clip_to_rig(
            rig, clip, n_harmonics=4, n_adam_steps=10, n_lbfgs_steps=0, warm_start_cache=cache
        )
        self.assertTrue(mr2["solver_budget"]["cache_hit"])
        clip_mod = _copy.deepcopy(clip)
        clip_mod["stride_norm"] = float(clip_mod["stride_norm"]) + 0.05
        _, _, _, _, mr3 = vret.retarget_normalized_clip_to_rig(
            rig, clip_mod, n_harmonics=4, n_adam_steps=10, n_lbfgs_steps=0, warm_start_cache=cache
        )
        self.assertFalse(mr3["solver_budget"]["cache_hit"])


if __name__ == "__main__":
    unittest.main()
