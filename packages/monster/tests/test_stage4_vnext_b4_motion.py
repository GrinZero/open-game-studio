"""Stage 4 B4 automated tests for layered batched FK, vectorized pad losses,
low-order spectral warmup, physics-evidence adaptive budget, and strict warm-start caching.
"""

from __future__ import annotations

import ast
import copy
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
                "DifferentiableRig": (
                    "fk",
                    "lbs_transform",
                    "contact_pad_world_points",
                    "global_floor_guard_points",
                    "eval_contact_pads_and_floor_guard",
                ),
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
        for req_kw in (
            "is_loop",
            "root_motion_stride",
            "n_harmonics",
            "n_adam_steps",
            "n_lbfgs_steps",
            "obs_joint_positions",
            "weights",
        ):
            self.assertIn(req_kw, kw)

        pos, kw = _arg_names("vnext_retargeting.py", "retarget_normalized_clip_to_rig")
        self.assertEqual(pos, ["rig", "ext_clip"])
        for req_kw in ("n_harmonics", "n_adam_steps", "n_lbfgs_steps", "limb_scale_ratio"):
            self.assertIn(req_kw, kw)

        pos, kw = _arg_names("vnext_zero_train_video.py", "solve_zero_train_video_to_motion")
        self.assertEqual(pos, ["rig", "proxy_mesh_npz", "view_specs"])
        for req_kw in (
            "stage1_adam_steps",
            "stage2_adam_steps",
            "lbfgs_steps",
            "rerasterize_stride",
            "lbs_chunk_size",
            "lbs_memory_budget_mb",
            "out_motion_npz",
        ):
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
                jo = (
                    (torch.randn((T, rig_layered.n_bones, 3), dtype=torch.float32) * 0.35).detach().requires_grad_(True)
                )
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
                    rig_serial,
                    r_in,
                    o_in,
                    c_in,
                    is_loop=is_loop,
                    root_motion_stride=stride,
                    n_harmonics=5,
                    n_adam_steps=20,
                    n_lbfgs_steps=0,
                    adaptive_budget=False,
                    spectral_warmup=False,
                )
                rp_l, jo_l, _, loss_l = vms.solve_spatiotemporal_trajectory(
                    rig_layered,
                    r_in,
                    o_in,
                    c_in,
                    is_loop=is_loop,
                    root_motion_stride=stride,
                    n_harmonics=5,
                    n_adam_steps=20,
                    n_lbfgs_steps=0,
                    adaptive_budget=False,
                    spectral_warmup=False,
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
            rig_s,
            clip,
            n_harmonics=4,
            n_adam_steps=20,
            n_lbfgs_steps=0,
            adaptive_budget=False,
            spectral_warmup=False,
        )
        rp_l, jo_l, _, _, m_l = vret.retarget_normalized_clip_to_rig(
            rig_l,
            clip,
            n_harmonics=4,
            n_adam_steps=20,
            n_lbfgs_steps=0,
            adaptive_budget=False,
            spectral_warmup=False,
        )
        self.assertLess((rp_s - rp_l).abs().max().item(), 2e-4)
        self.assertLess((jo_s - jo_l).abs().max().item(), 5e-4)
        self.assertEqual(m_s["solver_budget"]["fk_mode"], "serial")
        self.assertEqual(m_l["solver_budget"]["fk_mode"], "layered")

    @unittest.skipUnless(_has_cv2_and_torch(), "cv2/torch not installed")
    def test_track_b_fixed_step_equivalence_serial_vs_layered(self):
        import numpy as np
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
        vspecs = [
            {"camera": {"K": K.tolist(), "R_cw": R_cw.tolist(), "t_cw": t_cw.tolist(), "fps": 24.0}, "frames": frames}
        ]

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
            rig,
            r_p,
            o_p,
            c_p,
            is_loop=True,
            root_motion_stride=s_p,
            n_harmonics=7,
            n_adam_steps=260,
            n_lbfgs_steps=45,
            adaptive_budget=True,
            spectral_warmup=True,
            diagnostics_out=diag,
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
            rig,
            r_p,
            o_p,
            c_p,
            is_loop=True,
            root_motion_stride=s_p,
            n_harmonics=6,
            n_adam_steps=80,
            n_lbfgs_steps=15,
            adaptive_budget=True,
            spectral_warmup=True,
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
            rig,
            dirty_r,
            o_p,
            c_p,
            is_loop=True,
            root_motion_stride=s_p,
            n_harmonics=5,
            n_adam_steps=70,
            n_lbfgs_steps=0,
            weights={"floor": 0.0, "stance_z": 0.0},
            adaptive_budget=True,
            spectral_warmup=True,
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
            rig,
            clip,
            n_harmonics=5,
            n_adam_steps=70,
            n_lbfgs_steps=15,
            adaptive_budget=True,
            spectral_warmup=True,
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
        vspecs = [
            {"camera": {"K": K.tolist(), "R_cw": R_cw.tolist(), "t_cw": t_cw.tolist(), "fps": 24.0}, "frames": frames}
        ]

        impossible_gate = {
            "max_floor_pen_mm": -1.0,
            "max_self_collision_mm": -1.0,
            "max_anat_limit_viol_deg": -1.0,
        }
        _, _, rep = vz.solve_zero_train_video_to_motion(
            rig,
            proxy,
            vspecs,
            stage1_adam_steps=50,
            stage2_adam_steps=50,
            lbfgs_steps=15,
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

        # Build a clean stationary passing rig/trajectory so cache stores valid entries.
        d6 = _build_pure_chain_rig_dict(6)
        d6["col_pairs"] = [[1, 5]]
        d6["col_min_dists"] = [0.01]
        pads6 = {
            q: {"bone_idx": 0, "pad_local": [[0.0, 0.0, -float(d6["rest_local"][0, 2, 3])]], "quadrant": q}
            for q in ("FL", "FR", "HL", "HR")
        }
        rig = vms.DifferentiableRig(d6, pads6, device="cpu")
        T = 20
        r_p = torch.zeros((T, 3), dtype=torch.float32)
        o_p = torch.zeros((T, 6, 3), dtype=torch.float32)
        c_p = torch.ones((T, 4), dtype=torch.float32)
        cache = vms.TrajectoryWarmStartCache(max_entries=8)

        # 0. Physically unqualified run MUST NOT be stored in cache (P1-6)
        rd_dirty, pads_dirty = _build_custom_rig_dict(n_bones=24, max_depth=8)
        rig_dirty = vms.DifferentiableRig(rd_dirty, pads_dirty, device="cpu")
        r_d, o_d, c_d, s_d = vret.build_procedural_quadruped_trot(rig_dirty, T=20)
        r_d[:, 2] = -0.35
        d_unqual: dict[str, Any] = {}
        vms.solve_spatiotemporal_trajectory(
            rig_dirty,
            r_d,
            o_d,
            c_d,
            is_loop=True,
            root_motion_stride=s_d,
            n_harmonics=5,
            n_adam_steps=3,
            n_lbfgs_steps=0,
            weights={"floor": 0.0, "stance_z": 0.0},
            warm_start_cache=cache,
            diagnostics_out=d_unqual,
        )
        self.assertFalse(d_unqual["physics_evidence"]["passed"])
        self.assertFalse(d_unqual["cache_stored"])
        self.assertEqual(len(cache), 0)

        # 1. Cold passing run populates cache
        d0: dict[str, Any] = {}
        vms.solve_spatiotemporal_trajectory(
            rig,
            r_p,
            o_p,
            c_p,
            is_loop=True,
            root_motion_stride=None,
            n_harmonics=5,
            n_adam_steps=10,
            n_lbfgs_steps=0,
            warm_start_cache=cache,
            diagnostics_out=d0,
        )
        self.assertFalse(d0["cache_hit"])
        self.assertTrue(d0["physics_evidence"]["passed"])
        self.assertTrue(d0["cache_stored"])
        self.assertEqual(len(cache), 1)
        key0 = d0["cache_key"]

        # 2. Mutating get() return OR put() payload MUST NOT poison cached tensors (P1-6)
        got = cache.get(key0)
        self.assertIsNotNone(got)
        got["c_root"][0, 0] = 123.0  # type: ignore[index]
        got_again = cache.get(key0)
        self.assertNotAlmostEqual(float(got_again["c_root"][0, 0].item()), 123.0, places=2)  # type: ignore[index]

        ext_payload = {"x": torch.tensor([1.0])}
        cache.put(("ext", "a", "b", "c"), ext_payload)
        ext_payload["x"].add_(9.0)
        self.assertAlmostEqual(float(cache.get(("ext", "a", "b", "c"))["x"][0].item()), 1.0, places=6)  # type: ignore[index]

        # 3. Exact identical call MUST hit cache (and not be poisoned by step 2)
        d1: dict[str, Any] = {}
        rp1, _, _, _ = vms.solve_spatiotemporal_trajectory(
            rig,
            r_p,
            o_p,
            c_p,
            is_loop=True,
            root_motion_stride=None,
            n_harmonics=5,
            n_adam_steps=10,
            n_lbfgs_steps=0,
            warm_start_cache=cache,
            diagnostics_out=d1,
        )
        self.assertTrue(d1["cache_hit"])
        self.assertEqual(d1["cache_key"], key0)
        self.assertLess(float(rp1.abs().max().item()), 1.0)

        # 4. In-place mutation on SAME rig instance (z_floor / swing_max) MUST MISS (P1-6)
        rig_mut = vms.DifferentiableRig(d6, pads6, device="cpu")
        rig_mut.z_floor += 0.05
        d_same_z: dict[str, Any] = {}
        vms.solve_spatiotemporal_trajectory(
            rig_mut,
            r_p,
            o_p,
            c_p,
            is_loop=True,
            root_motion_stride=None,
            n_harmonics=5,
            n_adam_steps=10,
            n_lbfgs_steps=0,
            warm_start_cache=cache,
            diagnostics_out=d_same_z,
        )
        self.assertFalse(d_same_z["cache_hit"])
        self.assertNotEqual(d_same_z["cache_key"][0], key0[0])

        rig_mut2 = vms.DifferentiableRig(d6, pads6, device="cpu")
        rig_mut2.swing_max[2] = 0.01
        d_same_sw: dict[str, Any] = {}
        vms.solve_spatiotemporal_trajectory(
            rig_mut2,
            r_p,
            o_p,
            c_p,
            is_loop=True,
            root_motion_stride=None,
            n_harmonics=5,
            n_adam_steps=10,
            n_lbfgs_steps=0,
            warm_start_cache=cache,
            diagnostics_out=d_same_sw,
        )
        self.assertFalse(d_same_sw["cache_hit"])
        self.assertNotEqual(d_same_sw["cache_key"][0], key0[0])

        # 5. Mutate input_fingerprint, constraint_version, and ALL solver_fingerprint dimensions -> MUST MISS
        r_mod = r_p.clone()
        r_mod[0, 2] += 1e-3
        d_in: dict[str, Any] = {}
        vms.solve_spatiotemporal_trajectory(
            rig,
            r_mod,
            o_p,
            c_p,
            is_loop=True,
            root_motion_stride=None,
            n_harmonics=5,
            n_adam_steps=10,
            n_lbfgs_steps=0,
            warm_start_cache=cache,
            diagnostics_out=d_in,
        )
        self.assertFalse(d_in["cache_hit"])

        d_con: dict[str, Any] = {}
        vms.solve_spatiotemporal_trajectory(
            rig,
            r_p,
            o_p,
            c_p,
            is_loop=True,
            root_motion_stride=None,
            n_harmonics=5,
            n_adam_steps=10,
            n_lbfgs_steps=0,
            weights={"floor": 3100.0},
            warm_start_cache=cache,
            diagnostics_out=d_con,
        )
        self.assertFalse(d_con["cache_hit"])

        for tag, kw in [
            ("n_harmonics", dict(n_harmonics=4)),
            ("n_adam_steps", dict(n_adam_steps=11)),
            ("n_lbfgs_steps", dict(n_lbfgs_steps=1)),
            ("adaptive_budget", dict(adaptive_budget=True)),
            ("spectral_warmup", dict(spectral_warmup=False)),
            ("fps", dict(fps=60.0)),
        ]:
            di: dict[str, Any] = {}
            base_kw: dict[str, Any] = dict(
                is_loop=True, root_motion_stride=None, n_harmonics=5, n_adam_steps=10, n_lbfgs_steps=0
            )
            base_kw.update(kw)
            vms.solve_spatiotemporal_trajectory(
                rig, r_p, o_p, c_p, warm_start_cache=cache, diagnostics_out=di, **base_kw
            )
            self.assertFalse(di["cache_hit"], f"Solver config change ({tag}) falsely hit cache")

        rig_lay = vms.DifferentiableRig(d6, pads6, device="cpu", fk_mode="layered")
        d_fk: dict[str, Any] = {}
        vms.solve_spatiotemporal_trajectory(
            rig_lay,
            r_p,
            o_p,
            c_p,
            is_loop=True,
            root_motion_stride=None,
            n_harmonics=5,
            n_adam_steps=10,
            n_lbfgs_steps=0,
            warm_start_cache=cache,
            diagnostics_out=d_fk,
        )
        self.assertFalse(d_fk["cache_hit"])

        # 6. Retargeting cache rejects invalid results & isolates by step budget and clip
        clip_clean = {
            "source_rig": "stationary_test",
            "fps": 24.0,
            "is_loop": True,
            "stride_norm": 0.0,
            "root_norm": [[0.0, 0.0, 0.0]] * T,
            "ee_offsets_norm": {q: [[0.0, 0.0, 0.0]] * T for q in ("FL", "FR", "HL", "HR")},
            "contacts": {q: [1.0] * T for q in ("FL", "FR", "HL", "HR")},
            "chain_rotations": {},
        }
        cache.clear()
        # Unconverged 10-step retarget fails strict 2.5mm hover gate -> MUST NOT store
        _, _, _, _, mr_unconv = vret.retarget_normalized_clip_to_rig(
            rig, clip_clean, n_harmonics=4, n_adam_steps=10, n_lbfgs_steps=0, warm_start_cache=cache
        )
        self.assertFalse(mr_unconv["solver_budget"]["physics_evidence"]["passed"])
        self.assertFalse(mr_unconv["solver_budget"]["cache_stored"])
        self.assertEqual(len(cache), 0)

        # Stationary passing retarget (0 steps -> exact 0mm hover/floor/slip) -> MUST store and hit on repeat
        _, _, _, _, mr1 = vret.retarget_normalized_clip_to_rig(
            rig, clip_clean, n_harmonics=4, n_adam_steps=0, n_lbfgs_steps=0, warm_start_cache=cache
        )
        self.assertFalse(mr1["solver_budget"]["cache_hit"])
        self.assertTrue(mr1["solver_budget"]["physics_evidence"]["passed"])
        self.assertTrue(mr1["solver_budget"]["cache_stored"])
        _, _, _, _, mr2 = vret.retarget_normalized_clip_to_rig(
            rig, clip_clean, n_harmonics=4, n_adam_steps=0, n_lbfgs_steps=0, warm_start_cache=cache
        )
        self.assertTrue(mr2["solver_budget"]["cache_hit"])
        # Different step count MUST miss
        _, _, _, _, mr3 = vret.retarget_normalized_clip_to_rig(
            rig, clip_clean, n_harmonics=4, n_adam_steps=1, n_lbfgs_steps=0, warm_start_cache=cache
        )
        self.assertFalse(mr3["solver_budget"]["cache_hit"])
        clip_mod = _copy.deepcopy(clip_clean)
        clip_mod["stride_norm"] = 0.05
        _, _, _, _, mr4 = vret.retarget_normalized_clip_to_rig(
            rig, clip_mod, n_harmonics=4, n_adam_steps=0, n_lbfgs_steps=0, warm_start_cache=cache
        )
        self.assertFalse(mr4["solver_budget"]["cache_hit"])

    def test_p1_1_post_update_violation_never_early_stops(self):
        import torch
        import vnext_motion_solver as vms

        d = _build_pure_chain_rig_dict(6)
        d["col_pairs"] = [[1, 5]]
        d["col_min_dists"] = [0.01]
        p = {
            q: {"bone_idx": 0, "pad_local": [[0.0, 0.0, -float(d["rest_local"][0, 2, 3])]], "quadrant": q}
            for q in ("FL", "FR", "HL", "HR")
        }
        rig = vms.DifferentiableRig(d, p, device="cpu")
        T = 16
        N = 80
        # Scan deterministic initial heights whose pre-step residual passes (<1.5mm) while post-step violates (>1.51mm)
        z = torch.linspace(0.00001, 0.2, 20000).requires_grad_()
        opt = torch.optim.Adam([z], lr=0.035, eps=1e-5)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=N, eta_min=0.002)
        snaps = []
        for i in range(50):
            if i in (29, 39, 49):
                snaps.append(z.detach().clone())
            opt.zero_grad()
            (4.0 * z.square().sum() / T).backward()
            opt.step()
            sched.step()
        z1, z2, z3 = snaps
        cond = (
            (z2.abs() <= 0.006)
            & (z3.abs() <= 0.006)
            & (z2 > -0.0015)
            & (z3 > -0.0015)
            & (z < -0.00151)
            & (z2.abs() < z1.abs())
            & (z3.abs() < z2.abs())
        )
        cands = torch.linspace(0.00001, 0.2, 20000)[cond]
        self.assertGreater(len(cands), 0)

        for start in cands[:5]:
            x = torch.zeros((T, 3), dtype=torch.float32)
            x[:, 2] = start
            y = torch.zeros((T, 6, 3), dtype=torch.float32)
            c = torch.ones((T, 4), dtype=torch.float32)
            diag: dict[str, Any] = {}
            vms.solve_spatiotemporal_trajectory(
                rig,
                x,
                y,
                c,
                is_loop=False,
                n_adam_steps=N,
                n_lbfgs_steps=0,
                weights={"floor": 0.0, "obs_pos": 0.0, "stance_z": 1.0},
                adaptive_budget=True,
                diagnostics_out=diag,
            )
            # Hard invariant: never early_stopped with failing physics_evidence!
            if diag["adam_early_stopped"]:
                self.assertTrue(diag["physics_evidence"]["passed"])

    def test_p1_3_delivery_g07_g10_aligned_gates(self):
        import torch
        import vnext_motion_solver as vms

        T = 32
        off = {
            k: 0.0
            for k in "obs_pos obs_rot smooth_vel smooth_acc smooth_jerk spectral_k4 floor stance_z foot_slip torso_z self_col anat hinge_off".split()
        }
        for tag in ("clean", "hover4", "rare", "zero", "fps60", "rotation"):
            with self.subTest(gate_case=tag):
                d = _build_pure_chain_rig_dict(6)
                d["col_pairs"] = [[1, 5]]
                d["col_min_dists"] = [0.01]
                x = torch.zeros((T, 3), dtype=torch.float32)
                y = torch.zeros((T, 6, 3), dtype=torch.float32)
                c = torch.ones((T, 4), dtype=torch.float32)
                pads: dict[str, Any] = {}
                for i, q in enumerate(("FL", "FR", "HL", "HR")):
                    z = 0.004 if tag == "hover4" else 0.0
                    if tag == "rare" and i == 0:
                        z = 0.04
                        c[1:, 0] = 0.0
                    pads[q] = {
                        "bone_idx": 0,
                        "pad_local": [[0.0, 0.0, z - float(d["rest_local"][0, 2, 3])]],
                        "quadrant": q,
                    }
                if tag == "zero":
                    c.zero_()
                if tag == "fps60":
                    x[:, 0] = torch.arange(T, dtype=torch.float32) * 0.00085
                if tag == "rotation":
                    t = torch.arange(T, dtype=torch.float32) + 0.5
                    for k in range(1, 9):
                        y[:, 5, 0] += 0.37 * (1.0 + 0.015 * (k**4)) * torch.sin(t * k * 2.0 * math.pi / T) / k
                is_loop = tag == "rotation"
                rig = vms.DifferentiableRig(d, pads, device="cpu")
                diag: dict[str, Any] = {}
                vms.solve_spatiotemporal_trajectory(
                    rig,
                    x,
                    y,
                    c,
                    is_loop=is_loop,
                    n_harmonics=8,
                    n_adam_steps=80,
                    n_lbfgs_steps=0,
                    weights=off,
                    fps=60.0 if tag == "fps60" else 24.0,
                    adaptive_budget=True,
                    diagnostics_out=diag,
                )
                if tag == "clean":
                    self.assertTrue(diag["adam_early_stopped"])
                    self.assertTrue(diag["physics_evidence"]["passed"])
                else:
                    self.assertEqual(diag["adam_steps_executed"], 80)
                    self.assertFalse(diag["adam_early_stopped"])
                    self.assertTrue(diag["fallback_to_full_budget"])
                    self.assertFalse(diag["physics_evidence"]["passed"])

    def test_p1_4_autograd_preserved_on_differentiable_inputs(self):
        import vnext_motion_solver as vms
        import vnext_retargeting as vret

        rd, pads = _build_custom_rig_dict(n_bones=24, max_depth=8)
        rig = vms.DifferentiableRig(rd, pads, device="cpu")
        for idx in (0, 1, 2):  # obs_root_pos, obs_joint_omega, contact_weights
            with self.subTest(grad_input_idx=idx):
                inputs = list(vret.build_procedural_quadruped_trot(rig, T=20))
                inputs[idx] = inputs[idx].detach().requires_grad_(True)
                rp, jo, _, loss = vms.solve_spatiotemporal_trajectory(
                    rig,
                    inputs[0],
                    inputs[1],
                    inputs[2],
                    root_motion_stride=inputs[3],
                    n_adam_steps=3,
                    n_lbfgs_steps=0,
                )
                self.assertTrue(math.isfinite(loss))
                self.assertEqual(tuple(rp.shape), (20, 3))
                self.assertEqual(tuple(jo.shape), (20, rig.n_bones, 3))

    def test_p1_5_retarget_true_freeze_independent_adam_and_hard_tracking_guard(self):
        import torch
        import vnext_motion_solver as vms
        import vnext_retargeting as vret

        # 1. Hard-tracking high-frequency signal automatically skips spectral warmup -> zero degradation
        T = 32
        rig6 = vms.DifferentiableRig(_build_pure_chain_rig_dict(6), device="cpu")
        t = torch.arange(T, dtype=torch.float32) / T
        stride = torch.tensor([0.0, 0.35, 0.0], dtype=torch.float32)
        x = torch.zeros((T, 3), dtype=torch.float32)
        x[:, 1] = stride[1] * t
        x[:, 2] = 0.15 * (1.0 - torch.cos(t * math.pi * 2.0 * 5.0))
        y = torch.zeros((T, 6, 3), dtype=torch.float32)
        y[:, 5, 0] = 0.45 * torch.sin(2.0 * math.pi * 5.0 * t)
        w_hard = {
            "smooth_vel": 0.0,
            "smooth_acc": 0.0,
            "smooth_jerk": 0.0,
            "spectral_k4": 0.0,
            "obs_rot": 1000.0,
            "obs_pos": 50.0,
        }
        d_no, d_yes = {}, {}
        _, b_no, _, l_no = vms.solve_spatiotemporal_trajectory(
            rig6,
            x,
            y,
            is_loop=True,
            n_adam_steps=100,
            n_lbfgs_steps=0,
            n_harmonics=5,
            root_motion_stride=stride,
            weights=w_hard,
            adaptive_budget=True,
            spectral_warmup=False,
            diagnostics_out=d_no,
        )
        _, b_yes, _, l_yes = vms.solve_spatiotemporal_trajectory(
            rig6,
            x,
            y,
            is_loop=True,
            n_adam_steps=100,
            n_lbfgs_steps=0,
            n_harmonics=5,
            root_motion_stride=stride,
            weights=w_hard,
            adaptive_budget=True,
            spectral_warmup=True,
            diagnostics_out=d_yes,
        )
        self.assertFalse(d_yes["spectral_warmup_used"])
        self.assertAlmostEqual(l_no, l_yes, places=4)
        self.assertLess((b_no - b_yes).abs().max().item(), 1e-4)

        # 2. Smooth retarget clip activates warmup: high-freq stays strictly frozen before promotion & gets step=1.0 on promotion
        rd, pads = _build_custom_rig_dict(n_bones=32, max_depth=9)
        rig32 = vms.DifferentiableRig(rd, pads, device="cpu")
        clip = vret.create_generic_canine_gallop_clip(T=32)
        orig_step = torch.optim.Adam.step
        hi_steps: list[float] = []
        pre_promo_groups: list[int] = []

        def _spy_step(opt_self, *args, **kwargs):
            pre_promo_groups.append(len(opt_self.param_groups))
            res = orig_step(opt_self, *args, **kwargs)
            if len(opt_self.param_groups) >= 2:
                p_hi = opt_self.param_groups[1]["params"][1]
                hi_steps.append(float(opt_self.state[p_hi]["step"].item()))
            return res

        torch.optim.Adam.step = _spy_step  # type: ignore[method-assign]
        try:
            _, _, _, _, m_ret = vret.retarget_normalized_clip_to_rig(
                rig32,
                clip,
                n_harmonics=6,
                n_adam_steps=100,
                n_lbfgs_steps=0,
                adaptive_budget=True,
                spectral_warmup=True,
            )
        finally:
            torch.optim.Adam.step = orig_step  # type: ignore[method-assign]
        sb = m_ret["solver_budget"]
        self.assertTrue(sb["spectral_warmup_used"])
        self.assertEqual(pre_promo_groups[0], 1)  # high-freq not in Adam during warmup
        self.assertGreater(len(hi_steps), 0)
        self.assertEqual(hi_steps[0], 1.0)  # independent fresh Adam step upon promotion

    @unittest.skipUnless(_has_cv2_and_torch(), "cv2/torch not installed")
    def test_p1_2_track_b_visual_and_full_rig_physics_gates(self):
        import numpy as np
        import torch
        import vnext_motion_solver as vms
        import vnext_zero_train_video as vz

        def _make_vid(rig_obj, T_len: int = 12, moving: bool = True):
            gx, gz = np.meshgrid(np.linspace(-0.22, 0.22, 5), np.linspace(0.35, 1.05, 5))
            u_verts = np.stack([gx.ravel(), np.full(gx.size, 0.15), gz.ravel()], axis=-1).astype(np.float32)
            tris = []
            for rr in range(4):
                for cc in range(4):
                    i0 = rr * 5 + cc
                    tris.append([i0, i0 + 1, i0 + 6])
                    tris.append([i0, i0 + 6, i0 + 5])
            u_tris = np.array(tris, dtype=np.int32)
            u_bidx = np.zeros((len(u_verts), 4), dtype=np.int64)
            u_bidx[:, 0] = 2
            u_bw = np.zeros((len(u_verts), 4), dtype=np.float32)
            u_bw[:, 0] = 1.0
            W, H = 64, 64
            K = np.array([[85.0, 0.0, W / 2.0], [0.0, 85.0, H / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            R_cw = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float64)
            t_cw = np.array([0.0, 0.7, 2.2], dtype=np.float64)
            gt_rp = torch.zeros((T_len, 3))
            gt_jo = torch.zeros((T_len, rig_obj.n_bones, 3))
            if moving:
                gt_rp[:, 0] = 0.22 * torch.sin(torch.linspace(0.0, 1.5, T_len))
                gt_jo[:, 2, 2] = 0.12 * torch.sin(torch.linspace(0.0, 1.5, T_len))
            with torch.no_grad():
                gwR, gwt, _ = rig_obj.fk(gt_rp, gt_jo)
                gv = rig_obj.lbs_transform(
                    gwR, gwt, torch.tensor(u_verts), torch.tensor(u_bidx), torch.tensor(u_bw)
                ).numpy()
            frames = []
            for t_i in range(T_len):
                mask, _, _, _, _ = vz.rasterize_visibility_zbuf(gv[t_i], u_tris, K, R_cw, t_cw, W, H)
                im = np.full((H, W, 3), 225, dtype=np.uint8)
                im[mask > 0] = (55, 90, 145)
                frames.append(im)
            proxy = {"u_verts": u_verts, "u_tris": u_tris, "u_bidx": u_bidx, "u_bw": u_bw}
            specs = [
                {
                    "camera": {"K": K.tolist(), "R_cw": R_cw.tolist(), "t_cw": t_cw.tolist(), "fps": 24.0},
                    "frames": frames,
                }
            ]
            return proxy, specs

        orig_prep = vz.prepare_view_bundle
        for mode in ("static", "flow", "pad"):
            with self.subTest(track_b_counterexample=mode):
                seen = []

                def _inject(*a, **kw):
                    vw = orig_prep(*a, **kw)
                    if mode == "flow":
                        vw["flows"].zero_()
                        vw["flows"][:, 0].fill_(90.0 if not seen else -90.0)
                        vw["fvalid"].fill_(1.0)
                    seen.append(vw)
                    return vw

                vz.prepare_view_bundle = _inject  # type: ignore[assignment]
                try:
                    rd, pads = _build_custom_rig_dict(n_bones=24, max_depth=8)
                    if mode == "pad":
                        pads["root_bad_rigid"] = {"bone_idx": 0, "pad_local": [[0.0, 0.0, -0.95]]}
                    rig = vms.DifferentiableRig(rd, pads, device="cpu")
                    proxy, specs = _make_vid(rig, T_len=12, moving=(mode != "static"))
                    _, _, rep = vz.solve_zero_train_video_to_motion(
                        rig,
                        proxy,
                        specs * (2 if mode == "flow" else 1),
                        stage1_adam_steps=50,
                        stage2_adam_steps=50,
                        lbfgs_steps=20,
                        adaptive_budget=True,
                    )
                finally:
                    vz.prepare_view_bundle = orig_prep  # type: ignore[assignment]
                sb = rep["solver_budget"]
                self.assertEqual(sb["stage1_steps_executed"], 50)
                self.assertEqual(sb["stage2_steps_executed"], 50)
                self.assertFalse(sb["stage1_early_stopped"])
                self.assertFalse(sb["stage2_early_stopped"])
                self.assertFalse(sb["lbfgs_early_stopped"])
                self.assertTrue(sb["fallback_to_full_budget"])
                self.assertFalse(sb["physics_evidence"]["passed"])
                if mode == "pad":
                    self.assertGreater(sb["physics_evidence"]["max_floor_pen_mm"], 200.0)
                elif mode == "flow":
                    self.assertGreater(sb["physics_evidence"]["max_flow_epe_px"], 50.0)
                elif mode == "static":
                    self.assertFalse(sb["physics_evidence"]["checks"]["visual_coverage"])

    def test_p2_1_extreme_coords_and_empty_pad_zero_leakage(self):
        import torch
        import vnext_motion_solver as vms

        zero = torch.tensor(0.0)
        # 1. Extreme coordinate (1.1e6) on short pad -> exact stance loss & gradient ONLY on bone 1, 0.0 on bone 0
        d = _build_pure_chain_rig_dict(2)
        d["z_floor"] = [0.25]
        p_large = {
            "long": {"bone_idx": 0, "pad_local": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]},
            "short": {"bone_idx": 1, "pad_local": [[0.0, 0.0, 1100000.0]]},
        }
        rig_l = vms.DifferentiableRig(d, p_large, device="cpu")
        U = torch.eye(3).repeat(2, 2, 1, 1)
        W = torch.zeros((2, 2, 3), requires_grad=True)
        pack, _ = rig_l.eval_contact_pads_and_floor_guard(U, W)
        cw = torch.tensor([[0.0, 1.0], [0.0, 1.0]])
        _, st_loss, _, _, _ = vms.compute_batched_pad_losses(
            rig_l, pack, cw, None, is_loop=False, stride_pad_xy=None, zero_scalar=zero, compute_evidence=True
        )
        gz = torch.autograd.grad(st_loss, W)[0][0, :, 2]
        self.assertTrue(torch.isfinite(gz).all())
        self.assertEqual(float(gz[0].item()), 0.0)
        self.assertAlmostEqual(float(gz[1].item()), 1099999.75, delta=1.0)

        # 2. Mixed empty (zero-vertex) pad -> exact 0.0 loss, [0.0, 0.0] gradient, zero NaN
        p_empty = {
            "long": {"bone_idx": 0, "pad_local": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]},
            "empty": {"bone_idx": 1, "pad_local": []},
        }
        rig_e = vms.DifferentiableRig(d, p_empty, device="cpu")
        W2 = torch.zeros((2, 2, 3), requires_grad=True)
        pack_e, _ = rig_e.eval_contact_pads_and_floor_guard(U, W2)
        _, st_e, _, _, _ = vms.compute_batched_pad_losses(
            rig_e, pack_e, cw, None, is_loop=False, stride_pad_xy=None, zero_scalar=zero, compute_evidence=True
        )
        gz_e = torch.autograd.grad(st_e, W2)[0][0, :, 2]
        self.assertEqual(float(st_e.item()), 0.0)
        self.assertEqual(gz_e.tolist(), [0.0, 0.0])

    def test_p2_2_default_cli_fixed_step_semantics_and_explicit_adaptive(self):
        import torch
        import vnext_motion_solver as vms
        import vnext_retargeting as vret

        d = _build_pure_chain_rig_dict(6)
        d["col_pairs"] = [[1, 5]]
        d["col_min_dists"] = [0.01]
        pads = {
            q: {"bone_idx": 0, "pad_local": [[0.0, 0.0, -float(d["rest_local"][0, 2, 3])]], "quadrant": q}
            for q in ("FL", "FR", "HL", "HR")
        }
        rig = vms.DifferentiableRig(d, pads, device="cpu")
        T = 24
        x = torch.zeros((T, 3), dtype=torch.float32)
        y = torch.zeros((T, 6, 3), dtype=torch.float32)
        c = torch.ones((T, 4), dtype=torch.float32)

        # Default mode MUST honor exact explicit n_adam_steps=80 without silent reduction
        diag_fixed: dict[str, Any] = {}
        vms.solve_spatiotemporal_trajectory(
            rig, x, y, c, is_loop=False, n_adam_steps=80, n_lbfgs_steps=0, diagnostics_out=diag_fixed
        )
        self.assertEqual(diag_fixed["execution_mode"], "fixed")
        self.assertFalse(diag_fixed["adaptive_budget"])
        self.assertEqual(diag_fixed["adam_steps_executed"], 80)
        self.assertFalse(diag_fixed["adam_early_stopped"])

        # Explicit adaptive_budget=True engages early convergence on clean stationary clip
        diag_adapt: dict[str, Any] = {}
        vms.solve_spatiotemporal_trajectory(
            rig,
            x,
            y,
            c,
            is_loop=False,
            n_adam_steps=80,
            n_lbfgs_steps=0,
            adaptive_budget=True,
            diagnostics_out=diag_adapt,
        )
        self.assertEqual(diag_adapt["execution_mode"], "adaptive")
        self.assertTrue(diag_adapt["adaptive_budget"])
        self.assertTrue(diag_adapt["adam_early_stopped"])
        self.assertLess(diag_adapt["adam_steps_executed"], 80)
        self.assertTrue(diag_adapt["physics_evidence"]["passed"])

        # Default retargeting MUST also run exact explicit steps
        clip = vret.create_generic_canine_gallop_clip(T=20)
        _, _, _, _, m_ret = vret.retarget_normalized_clip_to_rig(rig, clip, n_adam_steps=60, n_lbfgs_steps=0)
        self.assertEqual(m_ret["solver_budget"]["execution_mode"], "fixed")
        self.assertEqual(m_ret["solver_budget"]["adam_steps_executed"], 60)
        self.assertFalse(m_ret["solver_budget"]["adam_early_stopped"])

    def test_r2_p1_6_inplace_pad_and_floor_guard_mutation_syncs_and_matches_fresh_rig(self):
        import numpy as np
        import torch
        import vnext_motion_solver as vms

        d = _build_pure_chain_rig_dict(6)
        d["col_pairs"] = np.array([[1, 5]], dtype=np.int64)
        d["col_min_dists"] = np.array([0.01], dtype=np.float32)
        pads = {
            q: {"bone_idx": 0, "pad_local": [[0.0, 0.0, -float(d["rest_local"][0, 2, 3])]], "quadrant": q}
            for q in ("FL", "FR", "HL", "HR")
        }
        x = torch.zeros((24, 3), dtype=torch.float32)
        y = torch.zeros((24, 6, 3), dtype=torch.float32)
        c = torch.ones((24, 4), dtype=torch.float32)
        cache = vms.TrajectoryWarmStartCache(16)

        rig = vms.DifferentiableRig(d, pads, device="cpu")
        d_orig: dict[str, Any] = {}
        _, _, _, loss_orig = vms.solve_spatiotemporal_trajectory(
            rig,
            x,
            y,
            c,
            is_loop=False,
            n_adam_steps=80,
            n_lbfgs_steps=0,
            adaptive_budget=True,
            warm_start_cache=cache,
            diagnostics_out=d_orig,
        )
        self.assertTrue(d_orig["physics_evidence"]["passed"])
        self.assertTrue(d_orig["cache_stored"])
        self.assertLess(d_orig["adam_steps_executed"], 80)
        self.assertAlmostEqual(loss_orig, 0.0, places=5)

        # Mutate rigid pad_local in-place by -0.04m: solver, metrics, and cache MUST match a freshly built rig.
        rig.contact_pads_lbs[0]["pad_local"][0, 2] -= 0.04
        d_mut: dict[str, Any] = {}
        rp_mut, jo_mut, _, loss_mut = vms.solve_spatiotemporal_trajectory(
            rig,
            x,
            y,
            c,
            is_loop=False,
            n_adam_steps=80,
            n_lbfgs_steps=0,
            adaptive_budget=True,
            warm_start_cache=cache,
            diagnostics_out=d_mut,
        )
        wR_m, wt_m, _ = rig.fk(rp_mut, jo_mut)
        actual_pen_mm = max(
            0.0, -float((wR_m[:, 0] @ rig.contact_pads_lbs[0]["pad_local"][0] + wt_m[:, 0])[:, 2].min().item()) * 1000.0
        )
        self.assertNotEqual(d_mut["cache_key"][0], d_orig["cache_key"][0])
        self.assertFalse(d_mut["cache_hit"])
        self.assertFalse(d_mut["physics_evidence"]["passed"])
        self.assertFalse(d_mut["cache_stored"])
        self.assertEqual(d_mut["adam_steps_executed"], 80)
        self.assertAlmostEqual(d_mut["physics_evidence"]["max_floor_pen_mm"], actual_pen_mm, delta=0.05)
        self.assertGreater(actual_pen_mm, 5.0)

        pads_fresh = copy.deepcopy(pads)
        pads_fresh["FL"]["pad_local"][0][2] -= 0.04
        rig_fresh = vms.DifferentiableRig(d, pads_fresh, device="cpu")
        self.assertEqual(rig_fresh.rig_fingerprint(), rig.rig_fingerprint())
        d_fresh: dict[str, Any] = {}
        rp_fresh, jo_fresh, _, loss_fresh = vms.solve_spatiotemporal_trajectory(
            rig_fresh,
            x,
            y,
            c,
            is_loop=False,
            n_adam_steps=80,
            n_lbfgs_steps=0,
            adaptive_budget=True,
            warm_start_cache=cache,
            diagnostics_out=d_fresh,
        )
        self.assertFalse(d_fresh["cache_hit"])
        self.assertEqual(d_mut["cache_stored"], d_fresh["cache_stored"])
        self.assertEqual(d_mut["adam_steps_executed"], d_fresh["adam_steps_executed"])
        self.assertEqual(d_mut["physics_evidence"]["passed"], d_fresh["physics_evidence"]["passed"])
        self.assertAlmostEqual(
            d_mut["physics_evidence"]["max_floor_pen_mm"], d_fresh["physics_evidence"]["max_floor_pen_mm"], places=3
        )
        self.assertAlmostEqual(loss_mut, loss_fresh, places=5)
        self.assertLess((rp_mut - rp_fresh).abs().max().item(), 1e-5)
        self.assertLess((jo_mut - jo_fresh).abs().max().item(), 1e-5)

        # Also verify LBS pad & floor_guard combined buffer refreshes on in-place mutation.
        rd_lbs, pads_lbs = _build_custom_rig_dict(n_bones=24, max_depth=8)
        rig_lbs = vms.DifferentiableRig(rd_lbs, pads_lbs, device="cpu")
        self.assertTrue(rig_lbs._pad_combined_fg_lbs)
        z0 = torch.zeros((2, 3), dtype=torch.float32)
        o0 = torch.zeros((2, rig_lbs.n_bones, 3), dtype=torch.float32)
        wR0, wt0, _ = rig_lbs.fk(z0, o0)
        p_before, fg_before = rig_lbs.eval_contact_pads_and_floor_guard(wR0, wt0)
        self.assertIsNotNone(p_before)
        self.assertIsNotNone(fg_before)
        rig_lbs.contact_pads_lbs[0]["verts_w"][0, 2] -= 0.05
        rig_lbs.fg_verts[0, 2] -= 0.07
        p_after, fg_after = rig_lbs.eval_contact_pads_and_floor_guard(wR0, wt0)
        self.assertAlmostEqual(float((p_before[0, 0, 0, 2] - p_after[0, 0, 0, 2]).item()), 0.05, places=4)
        self.assertAlmostEqual(float((fg_before[0, 0, 2] - fg_after[0, 0, 2]).item()), 0.07, places=4)

    def test_r2_p1_3_g10_coverage_blocks_missing_winged_and_padless_quadruped(self):
        import numpy as np
        import torch
        import vnext_glb_delivery as vgd
        import vnext_motion_solver as vms
        import vnext_retargeting as vret

        d = _build_pure_chain_rig_dict(6)
        d["col_pairs"] = np.array([[1, 5]], dtype=np.int64)
        d["col_min_dists"] = np.array([0.01], dtype=np.float32)
        base_pad = {"bone_idx": 0, "pad_local": [[0.0, 0.0, -float(d["rest_local"][0, 2, 3])]]}
        x = torch.zeros((24, 3), dtype=torch.float32)
        y = torch.zeros((24, 6, 3), dtype=torch.float32)
        c_full = torch.ones((24, 4), dtype=torch.float32)

        cases = [
            ("quadruped_empty", "quadruped", [], False, False),
            ("quadruped_full", "quadruped", ["FL", "FR", "HL", "HR"], False, True),
            ("winged_missing_R", "winged", ["L", "R"], True, False),
            ("biped_full", "biped", ["L", "R"], False, True),
            ("winged_full", "winged", ["L", "R"], False, True),
            ("unknown_arch", "mystery_blob", ["L", "R"], False, False),
        ]
        for tag, arch, qs, drop_r, expect_pass in cases:
            with self.subTest(case=tag):
                d_case = dict(d)
                d_case["archetype"] = np.array([arch])
                pads_case = {q: dict(base_pad, quadrant=q) for q in qs}
                rig = vms.DifferentiableRig(d_case, pads_case, device="cpu")
                cw = c_full[:, : len(qs)].clone() if qs else None
                if drop_r and cw is not None:
                    cw[:, 1] = 0.0
                cache = vms.TrajectoryWarmStartCache(4)
                diag: dict[str, Any] = {}
                rp, jo, _, _ = vms.solve_spatiotemporal_trajectory(
                    rig,
                    x,
                    y,
                    cw,
                    is_loop=False,
                    n_adam_steps=80,
                    n_lbfgs_steps=0,
                    adaptive_budget=True,
                    warm_start_cache=cache,
                    diagnostics_out=diag,
                )
                metrics = vms.compute_motion_metrics(rig, rp, jo, cw, is_loop=False)
                deliv_cov = vgd.evaluate_contact_pad_coverage(metrics, archetype=arch)
                self.assertEqual(bool(deliv_cov["complete"]), expect_pass)
                self.assertEqual(bool(diag["physics_evidence"]["passed"]), expect_pass)
                self.assertEqual(bool(diag["cache_stored"]), expect_pass)
                if expect_pass:
                    self.assertTrue(diag["adam_early_stopped"])
                    self.assertLess(diag["adam_steps_executed"], 80)
                else:
                    self.assertFalse(diag["adam_early_stopped"])
                    self.assertEqual(diag["adam_steps_executed"], 80)
                    self.assertEqual(len(cache), 0)

        # Padless quadruped in retargeting MUST also refuse early stop & cache storage.
        d_quad = dict(d)
        d_quad["archetype"] = np.array(["quadruped"])
        rig_nopad = vms.DifferentiableRig(d_quad, {}, device="cpu")
        clip_stat = {
            "source_rig": "stationary_nopad",
            "fps": 24.0,
            "is_loop": False,
            "stride_norm": 0.0,
            "root_norm": [[0.0, 0.0, 0.0]] * 24,
            "ee_offsets_norm": {},
            "contacts": {},
            "chain_rotations": {},
        }
        cache_ret = vms.TrajectoryWarmStartCache(4)
        _, _, _, _, m_ret = vret.retarget_normalized_clip_to_rig(
            rig_nopad,
            clip_stat,
            n_adam_steps=80,
            n_lbfgs_steps=0,
            adaptive_budget=True,
            warm_start_cache=cache_ret,
        )
        sb = m_ret["solver_budget"]
        self.assertEqual(sb["adam_steps_executed"], 80)
        self.assertFalse(sb["adam_early_stopped"])
        self.assertFalse(sb["physics_evidence"]["passed"])
        self.assertFalse(sb["cache_stored"])
        self.assertEqual(len(cache_ret), 0)

    def test_r2_p2_1_mixed_empty_pad_metrics_and_retargeting_no_crash(self):
        import numpy as np
        import torch
        import vnext_motion_solver as vms
        import vnext_retargeting as vret

        d = _build_pure_chain_rig_dict(6)
        d["col_pairs"] = np.array([[1, 5]], dtype=np.int64)
        d["col_min_dists"] = np.array([0.01], dtype=np.float32)
        pads = {
            q: {"bone_idx": 0, "pad_local": [[0.0, 0.0, -float(d["rest_local"][0, 2, 3])]], "quadrant": q}
            for q in ("FL", "FR", "HL", "HR")
        }
        pads["FL"]["pad_local"] = []
        rig = vms.DifferentiableRig(d, pads, device="cpu")
        x = torch.zeros((24, 3), dtype=torch.float32)
        y = torch.zeros((24, 6, 3), dtype=torch.float32)
        c = torch.ones((24, 4), dtype=torch.float32)

        diag: dict[str, Any] = {}
        rp, jo, _, loss = vms.solve_spatiotemporal_trajectory(
            rig,
            x,
            y,
            c,
            is_loop=False,
            n_adam_steps=2,
            n_lbfgs_steps=0,
            adaptive_budget=True,
            diagnostics_out=diag,
        )
        self.assertTrue(math.isfinite(loss))
        self.assertFalse(diag["physics_evidence"]["passed"])
        self.assertFalse(diag["physics_evidence"]["checks"]["contact_coverage"])

        # compute_motion_metrics MUST NOT crash on empty pad, must skip FL without shifting FR/HL/HR columns.
        metrics = vms.compute_motion_metrics(rig, rp, jo, c, is_loop=False)
        self.assertEqual(metrics["per_pad_stance_frames"], {"FR": 24, "HL": 24, "HR": 24})
        self.assertEqual(metrics["stance_sample_count"], 72)
        self.assertFalse(metrics["contact_pad_coverage"]["complete"])
        self.assertEqual(metrics["contact_pad_coverage"]["missing"], ["FL"])

        # Retargeting with the same mixed-empty-pad rig MUST return cleanly without RuntimeError.
        clip = vret.create_generic_canine_gallop_clip(T=24)
        rp_r, jo_r, _, contacts_r, m_r = vret.retarget_normalized_clip_to_rig(
            rig, clip, n_adam_steps=2, n_lbfgs_steps=0
        )
        self.assertEqual(tuple(rp_r.shape), (24, 3))
        self.assertEqual(tuple(jo_r.shape), (24, 6, 3))
        self.assertEqual(tuple(contacts_r.shape), (24, 4))
        self.assertFalse(m_r["contact_pad_coverage"]["complete"])
        self.assertIn("FL", m_r["contact_pad_coverage"]["missing"])

    @unittest.skipUnless(_has_cv2_and_torch(), "cv2/torch not installed")
    def test_r2_p1_2_and_p2_track_b_full_frame_gate_multiview_all_and_stage_accounting(self):
        import numpy as np
        import torch
        import vnext_motion_solver as vms
        import vnext_zero_train_video as vz

        def _make_16f_video(shift: int = 10):
            V = np.array(
                [[-0.2, 0.15, 0.55], [0.2, 0.15, 0.55], [0.2, 0.45, 0.95], [-0.2, 0.45, 0.95]], dtype=np.float32
            )
            F = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
            proxy = {
                "u_verts": V,
                "u_tris": F,
                "u_bidx": np.array([[2, 0, 0, 0]] * 4, dtype=np.int64),
                "u_bw": np.array([[1.0, 0.0, 0.0, 0.0]] * 4, dtype=np.float32),
            }
            K = np.array([[85.0, 0.0, 32.0], [0.0, 85.0, 32.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            R = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float64)
            t = np.array([0.0, 0.75, 2.2], dtype=np.float64)
            mask = vz.rasterize_visibility_zbuf(V, F, K, R, t, 64, 64)[0]
            frames = []
            for i in range(16):
                im = np.full((64, 64, 3), 220, dtype=np.uint8)
                im[np.roll(mask, round(shift * math.sin(i)), axis=1) > 0] = (60, 90, 140)
                frames.append(im)
            spec = {"camera": {"K": K.tolist(), "R_cw": R.tolist(), "t_cw": t.tolist(), "fps": 24.0}, "frames": frames}
            return proxy, [spec]

        rd, pads = _build_custom_rig_dict(n_bones=24, max_depth=8)
        rig = vms.DifferentiableRig(rd, pads, device="cpu")

        # 1. Intermittent dropout on even frames [2,4,6,8]: odd frames IoU >= 0.65, full 1..15 frames IoU < 0.65.
        # Final gate MUST evaluate all 15 frames, block early stop, trigger fallback, and report truthful stage counts!
        proxy, specs = _make_16f_video(shift=10)
        for fi in (2, 4, 6, 8):
            specs[0]["frames"][fi].fill(220)

        counts: dict[float, int] = {}
        orig_step = torch.optim.Adam.step

        def _count_step(opt_self, *args, **kwargs):
            lr_key = round(float(opt_self.defaults["lr"]), 4)
            counts[lr_key] = counts.get(lr_key, 0) + 1
            return orig_step(opt_self, *args, **kwargs)

        torch.optim.Adam.step = _count_step  # type: ignore[method-assign]
        try:
            _, _, rep = vz.solve_zero_train_video_to_motion(
                rig,
                proxy,
                specs,
                stage1_adam_steps=120,
                stage2_adam_steps=80,
                lbfgs_steps=25,
                adaptive_budget=True,
            )
        finally:
            torch.optim.Adam.step = orig_step  # type: ignore[method-assign]

        sb = rep["solver_budget"]
        ev = sb["physics_evidence"]
        self.assertEqual(ev["iou_frames_evaluated"], 15)
        self.assertLess(rep["mean_silhouette_iou_view0"], 0.65)
        self.assertAlmostEqual(ev["min_view_silhouette_iou"], rep["mean_silhouette_iou_view0"], places=4)
        self.assertFalse(ev["checks"]["silhouette_iou"])
        self.assertFalse(ev["passed"])
        self.assertFalse(sb["stage1_early_stopped"])
        self.assertFalse(sb["stage2_early_stopped"])
        self.assertFalse(sb["lbfgs_early_stopped"])
        self.assertTrue(sb["fallback_to_full_budget"])
        # Truthful per-stage & fallback step accounting (must match actual optimizer invocations per lr!)
        self.assertEqual(sb["stage1_steps_executed"], counts.get(0.03, 0))
        self.assertEqual(sb["stage2_steps_executed"], counts.get(0.015, 0))
        self.assertEqual(sb["fallback_extra_adam_steps"], counts.get(0.012, 0))
        self.assertGreater(sb["fallback_extra_adam_steps"], 0)
        self.assertLess(sb["stage1_steps_executed"], 120)
        self.assertEqual(sb["total_adam_steps_budget"], 200)
        self.assertEqual(sb["total_adam_steps_executed"], 200)
        self.assertEqual(
            sb["stage1_steps_executed"] + sb["stage2_steps_executed"] + sb["fallback_extra_adam_steps"],
            sb["total_adam_steps_executed"],
        )

        # 2. Multi-view ALL-flow semantics: view 0 has valid flow, view 1 has zero valid flow -> MUST fail visual_coverage!
        proxy2, specs2 = _make_16f_video(shift=10)
        spec_v1 = copy.deepcopy(specs2[0])
        orig_prep = vz.prepare_view_bundle
        view_idx = [0]

        def _zero_v1_flow(*a, **kw):
            vw = orig_prep(*a, **kw)
            if view_idx[0] == 1:
                vw["fvalid"].zero_()
            view_idx[0] += 1
            return vw

        vz.prepare_view_bundle = _zero_v1_flow  # type: ignore[assignment]
        try:
            _, _, rep_mv = vz.solve_zero_train_video_to_motion(
                rig,
                proxy2,
                [specs2[0], spec_v1],
                stage1_adam_steps=45,
                stage2_adam_steps=40,
                lbfgs_steps=0,
                adaptive_budget=True,
            )
        finally:
            vz.prepare_view_bundle = orig_prep  # type: ignore[assignment]
        sb_mv = rep_mv["solver_budget"]
        ev_mv = sb_mv["physics_evidence"]
        self.assertEqual(ev_mv["total_views"], 2)
        self.assertEqual(ev_mv["valid_flow_views"], 1)
        self.assertFalse(ev_mv["checks"]["visual_coverage"])
        self.assertFalse(ev_mv["passed"])
        self.assertTrue(sb_mv["fallback_to_full_budget"])
        self.assertEqual(sb_mv["stage1_steps_executed"], 45)
        self.assertEqual(sb_mv["stage2_steps_executed"], 40)
        self.assertEqual(sb_mv["fallback_extra_adam_steps"], 0)


if __name__ == "__main__":
    unittest.main()
