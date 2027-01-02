"""CPU-only unit tests for Monster vNext engine (Phase 1–3):
1. Intrinsic Geodesic Laplacian skinning + Continuous Top-4 soft-threshold projection.
2. Unified PyTorch Differentiable Spatio-Temporal Motion Solver (loop closure, Swing-Twist, floor, collision).
3. Track A Topology-Aware Cross-Morphology Retargeting.
4. Track B Zero-Train Analysis-by-Synthesis visual prep & synthetic 3D recovery.
5. Clean GLB Binary TRS Channel Sanitizer + 10-Gate Production Auditor.
6. Colab Guard TTL lease expiration & nested candidate path detection.
7. Non-blocking async job endpoints (submit_job / poll_job / cancel_job) + MonsterClient contract.
"""

from __future__ import annotations

import importlib.util
import json
import math
import struct
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
WORKER_DIR = ROOT / "worker"
SOP_DIR = ROOT / "skills/monster-workflow/scripts"
for _p in (str(ROOT), str(WORKER_DIR), str(SOP_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _load_mod(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_minimal_glb(path: Path, gltf_dict: dict, bin_payload: bytes = b"\x00\x00\x00\x00") -> Path:
    json_bytes = json.dumps(gltf_dict, separators=(",", ":")).encode("utf-8")
    json_pad = (4 - (len(json_bytes) % 4)) % 4
    json_bytes += b" " * json_pad
    bin_pad = (4 - (len(bin_payload) % 4)) % 4
    bin_bytes = bin_payload + b"\x00" * bin_pad
    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_bytes)
    data = (
        struct.pack("<III", 0x46546C67, 2, total_len)
        + struct.pack("<II", len(json_bytes), 0x4E4F534A)
        + json_bytes
        + struct.pack("<II", len(bin_bytes), 0x004E4942)
        + bin_bytes
    )
    path.write_bytes(data)
    return path


def _build_synthetic_quadruped_rig_dict():
    import numpy as np

    # Compact 10-bone quadruped fixture: Root, Hips, Spine1, Neck1, Head, Tail1, Arm.L/Hand.L, Arm.R/Hand.R
    bones = [
        ("Root", -1, "root", [0.0, 0.0, 0.0], [0.0, 0.2, 0.0]),
        ("Hips", 0, "pelvis", [0.0, 0.0, 0.9], [0.0, 0.15, 0.9]),
        ("Spine1", 1, "spine", [0.0, 0.15, 0.9], [0.0, 0.45, 0.95]),
        ("Neck1", 2, "neck", [0.0, 0.45, 0.95], [0.0, 0.65, 1.15]),
        ("Head", 3, "head", [0.0, 0.65, 1.15], [0.0, 0.85, 1.18]),
        ("Tail1", 1, "tail", [0.0, -0.05, 0.9], [0.0, -0.35, 1.0]),
        ("Arm.L", 2, "limb", [-0.25, 0.42, 0.90], [-0.25, 0.42, 0.45]),
        ("Hand.L", 6, "paw", [-0.25, 0.42, 0.45], [-0.25, 0.45, 0.05]),
        ("Arm.R", 2, "limb", [0.25, 0.42, 0.90], [0.25, 0.42, 0.45]),
        ("Hand.R", 8, "paw", [0.25, 0.42, 0.45], [0.25, 0.45, 0.05]),
    ]
    n_b = len(bones)
    rest_world = np.zeros((n_b, 4, 4), dtype=np.float32)
    lengths = np.zeros((n_b,), dtype=np.float32)
    parents = np.array([b[1] for b in bones], dtype=np.int32)
    roles = np.array([b[2] for b in bones])
    names = np.array([b[0] for b in bones])

    for i, (_, _, _, h, t) in enumerate(bones):
        h_v = np.array(h, dtype=np.float64)
        t_v = np.array(t, dtype=np.float64)
        L = float(np.linalg.norm(t_v - h_v))
        y_ax = (t_v - h_v) / max(L, 1e-8)
        ref = np.array([0.0, 0.0, 1.0]) if abs(y_ax[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        x_ax = np.cross(y_ax, ref)
        x_ax /= max(float(np.linalg.norm(x_ax)), 1e-8)
        z_ax = np.cross(x_ax, y_ax)
        M = np.eye(4, dtype=np.float64)
        M[:3, 0] = x_ax
        M[:3, 1] = y_ax
        M[:3, 2] = z_ax
        M[:3, 3] = h_v
        rest_world[i] = M.astype(np.float32)
        lengths[i] = L

    rest_local = np.zeros_like(rest_world)
    for i in range(n_b):
        if parents[i] < 0:
            rest_local[i] = rest_world[i]
        else:
            rest_local[i] = np.linalg.inv(rest_world[parents[i]]) @ rest_world[i]

    # Floor guard vertices placed on feet & torso
    fg_verts = np.array(
        [
            [-0.25, 0.45, 0.01],
            [0.25, 0.45, 0.01],
            [0.0, 0.30, 0.85],
            [0.0, 0.80, 1.10],
        ],
        dtype=np.float32,
    )
    fg_bidx = np.array([[7, 0, 0, 0], [9, 0, 0, 0], [2, 0, 0, 0], [4, 0, 0, 0]], dtype=np.int32)
    fg_bw = np.array([[1, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0]], dtype=np.float32)

    contact_pads = {
        "Hand.L": {
            "bone_idx": 7,
            "verts_rest_w": [[-0.27, 0.45, 0.005], [-0.23, 0.45, 0.005]],
            "bone_indices": [[7, 0, 0, 0], [7, 0, 0, 0]],
            "bone_weights": [[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]],
        },
        "Hand.R": {
            "bone_idx": 9,
            "verts_rest_w": [[0.23, 0.45, 0.005], [0.27, 0.45, 0.005]],
            "bone_indices": [[9, 0, 0, 0], [9, 0, 0, 0]],
            "bone_weights": [[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]],
        },
    }
    rig_data = {
        "bone_names": names,
        "parents": parents,
        "roles": roles,
        "rest_world": rest_world,
        "rest_local": rest_local,
        "lengths": lengths,
        "swing_max": np.full((n_b,), math.radians(55.0), dtype=np.float32),
        "twist_lim": np.tile(np.array([[-math.radians(30.0), math.radians(30.0)]], dtype=np.float32), (n_b, 1)),
        "is_hinge": np.zeros((n_b,), dtype=np.bool_),
        "col_pairs": np.array([[7, 9], [6, 8]], dtype=np.int64),
        "col_min_dists": np.array([0.12, 0.14], dtype=np.float32),
        "z_floor": np.array([0.0], dtype=np.float32),
        "height": np.array([1.3], dtype=np.float32),
        "floor_guard_verts": fg_verts,
        "floor_guard_bidx": fg_bidx,
        "floor_guard_bw": fg_bw,
    }
    return rig_data, contact_pads


class VNextSkinningTests(unittest.TestCase):
    def test_continuous_top4_projection_has_no_step_discontinuity(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy not installed")
        import vnext_skinning as vs

        # Smooth transition across rank-4 / rank-5 tie boundary:
        # At alpha=0.5, channels 3 and 4 tie at 0.10. Hard truncation jumps by 0.10;
        # soft-threshold projection must change continuously!
        w_a = np.array([[0.35, 0.30, 0.15, 0.101, 0.099, 0.0]], dtype=np.float64)
        w_b = np.array([[0.35, 0.30, 0.15, 0.099, 0.101, 0.0]], dtype=np.float64)
        p_a = vs.continuous_top_k_projection(w_a, k=4)
        p_b = vs.continuous_top_k_projection(w_b, k=4)
        self.assertLessEqual(int((p_a > 0).sum()), 4)
        self.assertLessEqual(int((p_b > 0).sum()), 4)
        self.assertAlmostEqual(float(p_a.sum()), 1.0, places=6)
        self.assertAlmostEqual(float(p_b.sum()), 1.0, places=6)
        max_jump = float(np.abs(p_a - p_b).max())
        self.assertLess(max_jump, 0.01, f"Expected smooth transition across rank-4/5 tie, got jump={max_jump}")

    def test_continuous_top4_flat_tie_is_deterministic(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy not installed")
        import vnext_skinning as vs

        w_tie = np.array([[0.2, 0.2, 0.2, 0.2, 0.2]], dtype=np.float64)
        w_eps = np.array([[0.2, 0.2, 0.2, 0.2, 0.2 + 1e-9]], dtype=np.float64)
        p_tie = vs.continuous_top_k_projection(w_tie, k=4)
        p_eps = vs.continuous_top_k_projection(w_eps, k=4)
        self.assertTrue(np.allclose(p_tie, p_eps, atol=1e-6), f"1e-9 jitter flipped weights: {p_tie} vs {p_eps}")
        self.assertAlmostEqual(float(p_tie.sum()), 1.0, places=6)

    def test_duplicate_zero_length_and_ground_clusters(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy not installed")
        import vnext_skinning as vs

        names = ["Root", "Tail4", "Tail5", "TinyZero", "Prop_Quiver", "Prop_Arrow1"]
        heads = np.array(
            [
                [0.0, 0.0, 0.0],
                [0.077, 1.267, 1.219],
                [0.077, 1.267, 1.219],  # exact duplicate of Tail4
                [0.0, 0.5, 0.5],  # zero length
                [0.17, 0.24, 1.60],
                [0.17, 0.24, 1.60],  # prop bones must NOT be deduplicated!
            ]
        )
        tails = np.array(
            [
                [0.0, 0.1, 0.0],
                [0.101, 1.434, 1.207],
                [0.101, 1.434, 1.207],
                [0.0, 0.5, 0.5],
                [0.17, 0.24, 1.90],
                [0.17, 0.24, 1.90],
            ]
        )
        res = vs.detect_duplicate_and_zero_length_bones(names, heads, tails, eps=1e-4, protect_props=True)
        self.assertEqual(res["zero_length_bones"], ["TinyZero"])
        self.assertEqual(res["duplicate_bones"], {"Tail5": "Tail4"})

        # Near-ground clusters ignore airborne vertices at z=0.55m!
        pts = np.vstack(
            [
                np.tile([0.5, 0.6, 0.01], (6, 1)),  # FL
                np.tile([-0.5, 0.6, 0.01], (6, 1)),  # FR
                np.tile([0.4, -1.2, 0.005], (6, 1)),  # HL
                np.tile([-0.4, -1.2, 0.005], (6, 1)),  # HR
                np.tile([0.3, -0.9, 0.56], (20, 1)),  # airborne Hand — ignored!
                np.array([[0.0, 0.0, 2.4]]),  # top of head
            ]
        )
        clusters = vs.detect_ground_clusters_by_quadrant(pts, archetype="quadruped", max_z_ratio=0.05)
        self.assertEqual(set(clusters.keys()), {"FL", "FR", "HL", "HR"})
        for c in clusters.values():
            self.assertLessEqual(c["z_min_rel_h"], 0.05)

    def test_geodesic_skinning_isolates_close_disconnected_shells_and_preserves_seams(self):
        try:
            import numpy as np
            import scipy  # noqa: F401
        except ImportError:
            self.skipTest("numpy/scipy not installed")
        import vnext_skinning as vs

        # Two tiny disconnected quad shells separated by ONLY 1cm in 3D space (Euclidean BoneHeat bleeds across!),
        # plus a UV-seam duplicate vertex on shell A.
        verts = np.array(
            [
                # Shell A (x = 0.0, y in [0, 1], z in [0, 1]) + duplicate seam vertex 4 == vertex 0
                [0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 1.0, 1.0],
                [0.0, 0.0, 1.0],
                [0.0, 0.0, 0.0],  # UV seam duplicate of vertex 0
                # Shell B (x = 0.01, only 1cm away! Completely disconnected mesh component)
                [0.01, 0.0, 0.0],
                [0.01, 1.0, 0.0],
                [0.01, 1.0, 1.0],
                [0.01, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        tris = np.array(
            [
                [0, 1, 2],
                [4, 2, 3],
                [5, 6, 7],
                [5, 7, 8],
            ],
            dtype=np.int32,
        )
        # Bone 0 sits inside Shell A (x = -0.05), Bone 1 sits inside Shell B (x = +0.06)
        bone_heads = np.array([[-0.05, 0.5, 0.1], [0.06, 0.5, 0.1]], dtype=np.float64)
        bone_tails = np.array([[-0.05, 0.5, 0.9], [0.06, 0.5, 0.9]], dtype=np.float64)

        W, report = vs.solve_intrinsic_geodesic_weights_arrays(
            verts,
            tris,
            ["Arm.L", "Arm.R"],
            [-1, -1],
            bone_heads,
            bone_tails,
            max_influences=4,
            rigid_vert_ratio=0.05,
        )
        self.assertEqual(W.shape, (len(verts), 2))
        self.assertEqual(report["n_components"], 2)
        # UV seam duplicates must have bit-identical weights
        self.assertTrue(np.allclose(W[0], W[4], atol=1e-7))
        # Shell A (0..4) belongs to Bone 0, Shell B (5..8) belongs to Bone 1 — NO cross-gap bleed!
        self.assertGreater(float(W[0:5, 0].mean()), 0.95)
        self.assertGreater(float(W[5:9, 1].mean()), 0.95)


class VNextSolverAndRetargetTests(unittest.TestCase):
    def test_differentiable_solver_loop_closure_floor_and_limits(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed")
        import vnext_motion_solver as vms

        rig_data, pads = _build_synthetic_quadruped_rig_dict()
        rig = vms.DifferentiableRig(rig_data, pads, device="cpu")
        T = 16
        # Inject dirty trajectory: negative floor dive (-12cm) + wild tail violation (2.2 rad)
        obs_root = torch.zeros((T, 3), dtype=torch.float32)
        obs_root[:, 2] = -0.12
        obs_omega = torch.zeros((T, rig.n_bones, 3), dtype=torch.float32)
        obs_omega[:, 5, 0] = 2.2  # exceeds tail swing limit without lifting forelimbs
        contacts = torch.ones((T, len(rig.contact_names)), dtype=torch.float32)

        before = vms.compute_motion_metrics(rig, obs_root, obs_omega, contacts, is_loop=True)
        self.assertGreater(before["max_floor_pen_mm"], 100.0)
        self.assertGreater(before["max_anat_limit_viol_deg"], 50.0)

        r_opt, w_opt, sec, _ = vms.solve_spatiotemporal_trajectory(
            rig,
            obs_root,
            obs_omega,
            contacts,
            is_loop=True,
            n_harmonics=4,
            n_adam_steps=80,
            n_lbfgs_steps=15,
        )
        after = vms.compute_motion_metrics(rig, r_opt, w_opt, contacts, is_loop=True)
        self.assertGreaterEqual(sec, 0.0)
        self.assertLess(after["max_floor_pen_mm"], 5.0)
        self.assertLess(after["max_anat_limit_viol_deg"], 5.0)
        self.assertLess(after["wrap_root_acc_mm"], 5.0)

    def test_track_a_cross_morphology_retarget_and_export_npz(self):
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("torch not installed")
        import vnext_motion_solver as vms
        import vnext_retargeting as vret

        rig_data, pads = _build_synthetic_quadruped_rig_dict()
        rig = vms.DifferentiableRig(rig_data, pads, device="cpu")
        clip = vret.create_generic_canine_gallop_clip(T=16, fps=24.0)
        rp, jo, stride_vec, contacts, metrics = vret.retarget_normalized_clip_to_rig(
            rig, clip, n_harmonics=4, n_adam_steps=50, n_lbfgs_steps=10
        )
        self.assertEqual(tuple(rp.shape), (16, 3))
        self.assertEqual(tuple(jo.shape), (16, rig.n_bones, 3))
        self.assertIsNotNone(stride_vec)
        self.assertIsNotNone(contacts)
        self.assertLess(metrics["max_floor_pen_mm"], 10.0)

        with tempfile.TemporaryDirectory() as tmp:
            out_npz = Path(tmp) / "gallop.npz"
            vms.export_hemisphere_continuous_motion_npz(
                out_npz,
                rig.bone_names,
                rp,
                jo,
                is_loop=True,
                root_motion_stride=stride_vec,
                contacts=contacts,
                pad_names=[str(p.get("name", f"pad_{i}")) for i, p in enumerate(rig.contact_pads_lbs)],
            )
            self.assertTrue(out_npz.is_file())
            saved = vms.load_npz_strict(out_npz)
            self.assertIn("joint_omega", saved)
            self.assertIn("local_quats", saved)
            self.assertIn("contacts", saved)
            self.assertIn("pad_names", saved)

    def test_biped_walk_and_run_priors(self):
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("torch not installed")
        import vnext_motion_solver as vms
        import vnext_retargeting as vret

        rig_data, pads = _build_synthetic_quadruped_rig_dict()
        rig = vms.DifferentiableRig(rig_data, pads, device="cpu")
        r_w, o_w, c_w, s_w = vret.build_procedural_biped_walk(rig, T=24)
        self.assertEqual(tuple(r_w.shape), (24, 3))
        self.assertEqual(tuple(o_w.shape), (24, rig.n_bones, 3))
        self.assertEqual(c_w.shape[0], 24)
        self.assertIsNotNone(s_w)
        r_r, o_r, _, _ = vret.build_procedural_biped_run(rig, T=18)
        self.assertEqual(tuple(r_r.shape), (18, 3))
        self.assertEqual(tuple(o_r.shape), (18, rig.n_bones, 3))

    def test_track_b_zero_train_synthetic_smoke(self):
        try:
            import cv2  # noqa: F401
            import numpy as np
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("cv2/numpy/torch not installed")
        import vnext_motion_solver as vms
        import vnext_zero_train_video as vz

        rig_data, pads = _build_synthetic_quadruped_rig_dict()
        rig = vms.DifferentiableRig(rig_data, pads, device="cpu")

        # Tiny 2-triangle proxy mesh on torso
        u_verts = np.array(
            [
                [-0.2, 0.2, 0.7],
                [0.2, 0.2, 0.7],
                [0.2, 0.6, 1.1],
                [-0.2, 0.6, 1.1],
            ],
            dtype=np.float32,
        )
        u_tris = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
        u_bidx = np.array([[2, 0, 0, 0]] * 4, dtype=np.int64)
        u_bw = np.array([[1, 0, 0, 0]] * 4, dtype=np.float32)

        W, H = 96, 96
        K = np.array([[100.0, 0.0, W / 2.0], [0.0, 100.0, H / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        # Camera at (0, -2.5, 0.9) looking along +Y: cam_x=+X, cam_y=-Z, cam_z=+Y
        R_cw = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float64)
        t_cw = np.array([0.0, 0.9, 2.5], dtype=np.float64)

        mask0, _, vis0, _, _ = vz.rasterize_visibility_zbuf(u_verts, u_tris, K, R_cw, t_cw, W, H)
        self.assertTrue(bool(vis0.any()))

        # Build 4 synthetic RGB frames with colored silhouette on light gray bg
        frames = []
        for _ in range(4):
            img = np.full((H, W, 3), 220, dtype=np.uint8)
            img[mask0 > 0] = (60, 90, 140)
            frames.append(img)

        proxy = {"u_verts": u_verts, "u_tris": u_tris, "u_bidx": u_bidx, "u_bw": u_bw}
        cam = {"K": K.tolist(), "R_cw": R_cw.tolist(), "t_cw": t_cw.tolist(), "fps": 24.0}
        rp, jo, rep = vz.solve_zero_train_video_to_motion(
            rig,
            proxy,
            [{"camera": cam, "frames": frames}],
            stage1_adam_steps=10,
            stage2_adam_steps=5,
            lbfgs_steps=0,
        )
        self.assertEqual(rep["synthetic_training_frames"], 0)
        self.assertEqual(rep["training_epochs"], 0)
        self.assertEqual(tuple(rp.shape), (4, 3))
        self.assertEqual(tuple(jo.shape), (4, rig.n_bones, 3))


class VNextDeliveryAndGuardTests(unittest.TestCase):
    def test_glb_channel_sanitizer_and_10_gate_auditor(self):
        import vnext_glb_delivery as vgd

        from evals.vnext_gates import audit_glb_binary_hygiene, evaluate_vnext_delivery_report

        gltf = {
            "asset": {"version": "2.0"},
            "nodes": [
                {"name": "Root", "children": [1, 2, 3]},
                {"name": "Hips"},
                {"name": "Arm.L"},
                {"name": "Prop_Sword"},
            ],
            "skins": [{"name": "Rig", "joints": [0, 1, 2, 3]}],
            "animations": [
                {
                    "name": "trot_loop",
                    "channels": [
                        {"sampler": 0, "target": {"node": 0, "path": "translation"}},
                        {"sampler": 1, "target": {"node": 0, "path": "rotation"}},
                        {"sampler": 2, "target": {"node": 1, "path": "translation"}},  # phantom child T
                        {"sampler": 3, "target": {"node": 1, "path": "rotation"}},
                        {"sampler": 4, "target": {"node": 2, "path": "scale"}},  # phantom scale
                        {"sampler": 5, "target": {"node": 2, "path": "rotation"}},
                        {"sampler": 6, "target": {"node": 3, "path": "translation"}},  # Prop_ non-root T MUST fail G01!
                    ],
                    "samplers": [],
                }
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            glb = _make_minimal_glb(Path(tmp) / "test_dirty.glb", gltf)
            pre = vgd.inspect_glb_binary_channels(glb)
            # BOTH Hips and Prop_Sword are non-root children -> 2 non-root translation channels
            self.assertEqual(pre["non_root_translation_channels"], 2)
            self.assertEqual(pre["prop_translation_channels"], 1)
            self.assertEqual(pre["scale_channels"], 1)
            self.assertFalse(audit_glb_binary_hygiene(glb)["passed"])

            strip_res = vgd.strip_constant_child_trs_in_glb(glb)
            self.assertEqual(strip_res["removed_child_translation_channels"], 2)
            self.assertEqual(strip_res["removed_scale_channels"], 1)

            hygiene = audit_glb_binary_hygiene(glb)
            self.assertTrue(hygiene["passed"])
            self.assertEqual(hygiene["binary_channels"]["root_translation_channels"], 1)
            self.assertEqual(hygiene["binary_channels"]["prop_translation_channels"], 0)
            self.assertEqual(hygiene["binary_channels"]["non_root_translation_channels"], 0)
            self.assertEqual(hygiene["binary_channels"]["scale_channels"], 0)

        # Verify 10-gate evaluator pass & ALL strict fail behaviors
        rt_ok = {
            "binary_channels": hygiene["binary_channels"],
            "glb_sha256": "abc123",
            "has_deformable_skin": True,
            "vertices": 1000,
            "max_influences_per_vert": 4,
            "unweighted_vertices": 0,
            "max_weight_sum_err": 0.0,
            "real_anim_p99_edge_stretch": 1.12,
            "real_anim_bad_edge_ratio": 0.0002,
            "real_mesh_max_floor_pen_mm": 0.64,
            "unanchored_prop_meshes": [],
            "max_prop_drift_mm": 0.01,
            "loop_closure_rot_err_deg": 0.001,
            "loop_closure_mesh_vert_err_mm": 0.001,
            "wrap_rot_step_max_deg": 5.0,
            "interior_rot_step_max_deg": 6.0,
            "wrap_root_acc_mm": 3.5,
            "interior_root_acc_p95_mm": 4.0,
            "frames": 49,
            "independent_frames": 48,
            "provenance": {
                "motion_npz_sha256": "msha",
                "bone_names_sha256": "bsha",
                "archetype": "quadruped",
                "frames": 48,
                "independent_frames": 48,
                "fps": 24.0,
            },
        }
        sm_ok = {
            "archetype": "quadruped",
            "col_pairs_count": 410,
            "max_self_collision_mm": 0.5,
            "max_self_collision_mm_raw": 0.5,
            "max_anat_limit_viol_deg": 0.3,
            "max_anat_limit_viol_deg_raw": 0.3,
            "mean_stance_hover_mm": 0.8,
            "p95_foot_slip_mms": 18.0,
            "p95_foot_slip_mms_raw": 18.0,
            "stance_sample_count": 96,
            "per_pad_stance_frames": {"FL": 24, "FR": 24, "HL": 24, "HR": 24},
            "contact_pad_coverage": {
                "archetype": "quadruped",
                "required": ["FL", "FR", "HL", "HR"],
                "present": ["FL", "FR", "HL", "HR"],
                "missing": [],
                "stance_sample_count": 96,
                "complete": True,
            },
            "provenance": {
                "motion_npz_sha256": "msha",
                "bone_names_sha256": "bsha",
                "archetype": "quadruped",
                "frames": 48,
                "fps": 24.0,
            },
        }
        # Nested {"metrics": ...} format must work identically
        res_ok = evaluate_vnext_delivery_report(
            rt_ok,
            solver_metrics={"metrics": sm_ok},
            is_loop=True,
            root_motion_mode="root_motion",
            archetype="quadruped",
        )
        self.assertTrue(res_ok["all_passed"], f"Expected 10/10 pass, got: {res_ok['gates']}")
        self.assertEqual(res_ok["passed_count"], 10)
        self.assertIsNotNone(res_ok["binary_channels"])

        # Missing solver evidence MUST FAIL G08-G10 (no N/A -> PASS!)
        res_no_sm = evaluate_vnext_delivery_report(rt_ok, is_loop=True, root_motion_mode="root_motion")
        self.assertFalse(res_no_sm["all_passed"])
        for gk in (
            "G08_full_body_self_collision",
            "G09_swing_twist_anatomical_limits",
            "G10_stance_ground_contact_precision",
        ):
            self.assertFalse(res_no_sm["gates"][gk]["pass"])
            self.assertEqual(res_no_sm["gates"][gk]["status"], "unknown")

        # Missing front contact pads (only HL, HR) MUST FAIL G10!
        sm_missing_front = {
            **sm_ok,
            "stance_sample_count": 48,
            "per_pad_stance_frames": {"HL": 24, "HR": 24},
            "contact_pad_coverage": {
                "archetype": "quadruped",
                "required": ["FL", "FR", "HL", "HR"],
                "present": ["HL", "HR"],
                "missing": ["FL", "FR"],
                "stance_sample_count": 48,
                "complete": False,
            },
        }
        res_mf = evaluate_vnext_delivery_report(
            rt_ok, solver_metrics=sm_missing_front, is_loop=True, archetype="quadruped"
        )
        self.assertFalse(res_mf["all_passed"])
        self.assertFalse(res_mf["gates"]["G10_stance_ground_contact_precision"]["pass"])

        # Contradictory per_pad_stance_frames (FL=FR=0 while coverage lies complete=True) MUST FAIL G10!
        sm_contra = {
            **sm_ok,
            "stance_sample_count": 100,
            "per_pad_stance_frames": {"FL": 0, "FR": 0, "HL": 49, "HR": 51},
        }
        res_contra = evaluate_vnext_delivery_report(
            rt_ok, solver_metrics=sm_contra, is_loop=True, archetype="quadruped"
        )
        self.assertFalse(res_contra["gates"]["G10_stance_ground_contact_precision"]["pass"])

        # Cross-asset provenance mismatch (Hunter solver JSON fed to Spirit GLB) MUST FAIL G08-G10!
        sm_wrong_asset = {
            **sm_ok,
            "provenance": {
                **sm_ok["provenance"],
                "motion_npz_sha256": "other_hunter_sha",
                "bone_names_sha256": "other_bones",
            },
        }
        res_cross = evaluate_vnext_delivery_report(
            rt_ok, solver_metrics=sm_wrong_asset, is_loop=True, archetype="quadruped"
        )
        self.assertFalse(res_cross["all_passed"])
        self.assertFalse(res_cross["gates"]["G08_full_body_self_collision"]["pass"])

        # Unknown archetype MUST FAIL G10!
        res_unk = evaluate_vnext_delivery_report(
            rt_ok, solver_metrics={**sm_ok, "archetype": "mystery_blob"}, is_loop=True, archetype="mystery_blob"
        )
        self.assertFalse(res_unk["gates"]["G10_stance_ground_contact_precision"]["pass"])

        # Zero col_pairs_count AND deleted col_pairs_count MUST BOTH FAIL G08!
        res_zero_col = evaluate_vnext_delivery_report(
            rt_ok, solver_metrics={**sm_ok, "col_pairs_count": 0}, is_loop=True, archetype="quadruped"
        )
        self.assertFalse(res_zero_col["gates"]["G08_full_body_self_collision"]["pass"])
        sm_no_col = {k: v for k, v in sm_ok.items() if k != "col_pairs_count"}
        res_no_col = evaluate_vnext_delivery_report(
            rt_ok, solver_metrics=sm_no_col, is_loop=True, archetype="quadruped"
        )
        self.assertFalse(res_no_col["gates"]["G08_full_body_self_collision"]["pass"])

        # Deleted provenance.motion_npz_sha256 MUST FAIL G08-G10 (no bypass by key deletion!)
        sm_no_msha = {
            **sm_ok,
            "provenance": {k: v for k, v in sm_ok["provenance"].items() if k != "motion_npz_sha256"},
        }
        res_no_msha = evaluate_vnext_delivery_report(
            rt_ok, solver_metrics=sm_no_msha, is_loop=True, archetype="quadruped"
        )
        self.assertFalse(res_no_msha["all_passed"])
        for gk in (
            "G08_full_body_self_collision",
            "G09_swing_twist_anatomical_limits",
            "G10_stance_ground_contact_precision",
        ):
            self.assertFalse(res_no_msha["gates"][gk]["pass"])

        # Unanchored detached rigid prop MUST FAIL G06!
        res_unanchored = evaluate_vnext_delivery_report(
            {**rt_ok, "unanchored_prop_meshes": ["Bow_Mesh"]}, solver_metrics=sm_ok, is_loop=True, archetype="quadruped"
        )
        self.assertFalse(res_unanchored["gates"]["G06_real_full_mesh_floor_penetration"]["pass"])

        # Zero stance samples MUST FAIL G10!
        sm_zero = {
            **sm_ok,
            "stance_sample_count": 0,
            "per_pad_stance_frames": {},
            "contact_pad_coverage": {
                "archetype": "quadruped",
                "required": ["FL", "FR", "HL", "HR"],
                "present": [],
                "missing": ["FL", "FR", "HL", "HR"],
                "stance_sample_count": 0,
                "complete": False,
            },
        }
        res_zero = evaluate_vnext_delivery_report(rt_ok, solver_metrics=sm_zero, is_loop=True, archetype="quadruped")
        self.assertFalse(res_zero["gates"]["G10_stance_ground_contact_precision"]["pass"])

        # High stance foot slip MUST FAIL G10!
        sm_slip = {**sm_ok, "p95_foot_slip_mms": 250.51, "p95_foot_slip_mms_raw": 250.51}
        res_slip = evaluate_vnext_delivery_report(rt_ok, solver_metrics=sm_slip, is_loop=True, archetype="quadruped")
        self.assertFalse(res_slip["gates"]["G10_stance_ground_contact_precision"]["pass"])

        # Wrap-seam jump (29.5 deg vs interior 6.0 deg) MUST FAIL G07 even if appended endpoint matches!
        rt_wrap = {**rt_ok, "wrap_rot_step_max_deg": 29.53, "interior_rot_step_max_deg": 6.0}
        res_wrap = evaluate_vnext_delivery_report(rt_wrap, solver_metrics=sm_ok, is_loop=True, archetype="quadruped")
        self.assertFalse(res_wrap["gates"]["G07_loop_closure_c1_contract"]["pass"])

        # 750 mm lateral root jump across loop seam MUST FAIL G07!
        rt_jump750 = {**rt_ok, "wrap_root_acc_mm": 756.09, "interior_root_acc_p95_mm": 4.0}
        res_jump750 = evaluate_vnext_delivery_report(
            rt_jump750, solver_metrics=sm_ok, is_loop=True, archetype="quadruped"
        )
        self.assertFalse(res_jump750["gates"]["G07_loop_closure_c1_contract"]["pass"])

        # Missing wrap metrics on :loop MUST FAIL G07!
        rt_no_wrap = {k: v for k, v in rt_ok.items() if k not in ("wrap_rot_step_max_deg", "wrap_root_acc_mm")}
        res_no_wrap = evaluate_vnext_delivery_report(
            rt_no_wrap, solver_metrics=sm_ok, is_loop=True, archetype="quadruped"
        )
        self.assertFalse(res_no_wrap["gates"]["G07_loop_closure_c1_contract"]["pass"])

        # Full audit.json wrapper payload accepted by evals/vnext_gates.py
        audit_wrapper = {"binary_channels": rt_ok["binary_channels"], "roundtrip": rt_ok, "solver_metrics": sm_ok}
        res_wrap_ok = evaluate_vnext_delivery_report(audit_wrapper, is_loop=True, archetype="quadruped")
        self.assertTrue(res_wrap_ok["all_passed"])

        rt_bad = {**rt_ok, "real_mesh_max_floor_pen_mm": 76.0}
        res_bad = evaluate_vnext_delivery_report(
            rt_bad, solver_metrics=sm_ok, is_loop=True, root_motion_mode="root_motion"
        )
        self.assertFalse(res_bad["all_passed"])
        self.assertFalse(res_bad["gates"]["G06_real_full_mesh_floor_penetration"]["pass"])

    def test_colab_guard_lease_ttl_pruning_and_nested_candidates_lookup(self):
        guard = _load_mod("monster_sop_colab_guard", "skills/monster-workflow/scripts/sop_colab_guard.py")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proj = root / "proj"
            drive = root / "drive"
            # 1. Expired lease gets pruned automatically
            reg_path = drive / "runtime" / "active_sessions.json"
            reg_path.parent.mkdir(parents=True, exist_ok=True)
            stale_ts = time.time() - guard.DEFAULT_LEASE_TTL_SEC - 600.0
            reg_path.write_text(
                json.dumps(
                    {
                        "sessions": {
                            "stale_sess": {
                                "session_id": "stale_sess",
                                "monster_id": "m1",
                                "stage": "stage5_video_iteration",
                                "status": "ACTIVE",
                                "updated_unix": stale_ts,
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )
            with patch.object(guard, "REPO_ROOT", root / "repo"):
                loaded = guard.load_active_sessions(drive)
                self.assertEqual(loaded, {})

            # 2. Nested rig/<version>/candidates/candidate_0..3.glb is detected
            cand_dir = proj / "scratch/work/m1/rig/v1/candidates"
            cand_dir.mkdir(parents=True, exist_ok=True)
            drive_cand_dir = drive / "monsters/m1/candidates"
            drive_cand_dir.mkdir(parents=True, exist_ok=True)
            for idx in range(4):
                (cand_dir / f"candidate_{idx}.glb").write_bytes(b"glb")
                (drive_cand_dir / f"candidate_{idx}.glb").write_bytes(b"glb")
            with (
                patch.object(guard, "REPO_ROOT", root / "repo"),
                patch.dict("os.environ", {"MONSTER_SKIP_PS_SCAN": "1"}),
            ):
                eval_res = guard.evaluate_safe_shutdown(
                    "m1",
                    "stage1_candidates_fetched",
                    project_root=proj,
                    drive_root=drive,
                )
            self.assertTrue(eval_res["allowed"], msg=eval_res)


class VNextAsyncWorkerTests(unittest.TestCase):
    def test_async_job_endpoints_submit_poll_cancel_and_client(self):
        server = _load_mod("monster_server_async", "worker/colab_g4_worker_server.py")
        client_mod = _load_mod("monster_client_async", "integration/monster_client.py")

        with tempfile.TemporaryDirectory() as server_tmp:
            s_root = Path(server_tmp)
            with (
                patch.object(server, "DRIVE_ROOT", s_root / "drive"),
                patch.object(server, "WORK_ROOT", s_root / "work"),
            ):
                sub = json.loads(server.api_submit_job("noop", "wolf_01", json.dumps({"hello": "vnext"})))
                self.assertIn("job_id", sub)
                jid = sub["job_id"]

                # Poll until completed (noop finishes in milliseconds)
                deadline = time.time() + 3.0
                snap = {}
                while time.time() < deadline:
                    snap = json.loads(server.api_poll_job(jid))
                    if snap.get("status") in ("completed", "failed", "cancelled"):
                        break
                    time.sleep(0.02)
                self.assertEqual(snap.get("status"), "completed")
                self.assertEqual(snap.get("result"), {"ok": True, "echo": {"hello": "vnext"}})

                # Cancel unknown job reports job_not_found cleanly
                missing = json.loads(server.api_cancel_job("mjob_does_not_exist"))
                self.assertEqual(missing.get("error"), "job_not_found")

        # Client async methods pass exact protocol payload
        class AsyncFakeTransport:
            def __init__(self, url, **kwargs):
                self.calls = []

            def predict(self, *args, api_name):
                self.calls.append((api_name, args))
                if api_name == "/heartbeat":
                    return json.dumps(
                        {
                            "protocol_version": 1,
                            "status": "READY",
                            "orientation_contract": client_mod.PROTOCOL["orientation_contract"],
                        }
                    )
                if api_name == "/submit_job":
                    return json.dumps({"job_id": "mjob_1234", "status": "queued"})
                if api_name == "/poll_job":
                    return json.dumps({"job_id": "mjob_1234", "status": "completed"})
                if api_name == "/cancel_job":
                    return json.dumps({"job_id": "mjob_1234", "status": "cancelled"})
                return "{}"

        with tempfile.TemporaryDirectory() as tmp:
            cli = client_mod.MonsterClient(
                {"url": "https://example.gradio.live", "username": "monster", "token": "tok"},
                tmp,
                client_factory=AsyncFakeTransport,
                file_handler=lambda f: f,
            )
            r_sub = cli.submit_job("noop", "wolf_01", {"k": 1})
            r_pol = cli.poll_job("mjob_1234")
            r_can = cli.cancel_job("mjob_1234")
            self.assertEqual(r_sub["job_id"], "mjob_1234")
            self.assertEqual(r_pol["status"], "completed")
            self.assertEqual(r_can["status"], "cancelled")


class VNextRound1HardeningTests(unittest.TestCase):
    def test_load_npz_strict_rejects_object_pickle_and_non_finite(self):
        import numpy as np
        from vnext_motion_solver import load_npz_strict

        with tempfile.TemporaryDirectory() as tmp:
            p_obj = Path(tmp) / "evil.npz"
            np.savez(p_obj, bad=np.array([{"a": 1}], dtype=object))
            with self.assertRaises(ValueError):
                load_npz_strict(p_obj)

            p_nan = Path(tmp) / "nan.npz"
            np.savez(p_nan, arr=np.array([0.0, np.nan], dtype=np.float32))
            with self.assertRaises(ValueError):
                load_npz_strict(p_nan)

            p_ok = Path(tmp) / "ok.npz"
            np.savez(
                p_ok, bone_names=np.array(["Root", "Hips"], dtype=str), vals=np.array([1.0, 2.0], dtype=np.float32)
            )
            data = load_npz_strict(p_ok, required_keys=("bone_names", "vals"))
            self.assertEqual(list(data["bone_names"]), ["Root", "Hips"])

    def test_prop_mesh_classification_does_not_match_elbow(self):
        from vnext_skinning import is_prop_mesh_name

        self.assertFalse(is_prop_mesh_name("Elbow"))
        self.assertFalse(is_prop_mesh_name("Left_Elbow_Mesh"))
        self.assertFalse(is_prop_mesh_name("ThornSpirit_Body"))
        self.assertTrue(is_prop_mesh_name("ThornSpirit_Bow"))
        self.assertTrue(is_prop_mesh_name("Prop_Quiver"))
        self.assertTrue(is_prop_mesh_name("BackArrow_01_Bud"))

    def test_quadrant_detector_does_not_split_two_hind_feet_into_four(self):
        import numpy as np
        from vnext_skinning import detect_ground_clusters_by_quadrant

        # 2.0 m tall model with ONLY two hind feet at y in [-1.04, -0.96] (span 0.08m << 0.12*2.0=0.24m)
        rng = np.random.default_rng(7)
        left_hind = np.column_stack(
            [rng.uniform(-0.35, -0.25, 40), rng.uniform(-1.04, -0.96, 40), rng.uniform(0.0, 0.04, 40)]
        )
        right_hind = np.column_stack(
            [rng.uniform(0.25, 0.35, 40), rng.uniform(-1.04, -0.96, 40), rng.uniform(0.0, 0.04, 40)]
        )
        body_top = np.array([[0.0, 0.0, 2.0], [0.0, 0.8, 1.4], [0.0, -0.9, 1.2]])
        verts = np.vstack([left_hind, right_hind, body_top]).astype(np.float64)

        quads = detect_ground_clusters_by_quadrant(verts, archetype="quadruped", forward_y_sign=1.0, body_y_mid=0.0)
        self.assertNotIn("FL", quads)
        self.assertNotIn("FR", quads)
        self.assertIn("HL", quads)
        self.assertIn("HR", quads)

        # Forward axis -Y flips front/back AND left/right (right-handed Z-up: x<0 is FR, x>0 is FL)
        front_neg_y_right = np.column_stack(
            [rng.uniform(-0.35, -0.25, 30), rng.uniform(-1.05, -0.95, 30), rng.uniform(0.0, 0.04, 30)]
        )
        front_neg_y_left = np.column_stack(
            [rng.uniform(0.25, 0.35, 30), rng.uniform(-1.05, -0.95, 30), rng.uniform(0.0, 0.04, 30)]
        )
        verts_neg = np.vstack([front_neg_y_right, front_neg_y_left, body_top]).astype(np.float64)
        quads_neg = detect_ground_clusters_by_quadrant(
            verts_neg, archetype="quadruped", forward_y_sign=-1.0, body_y_mid=0.0
        )
        self.assertIn("FL", quads_neg)
        self.assertIn("FR", quads_neg)
        self.assertNotIn("HL", quads_neg)
        self.assertNotIn("HR", quads_neg)

    def test_track_a_retarget_npz_and_video_recon_preserve_contacts_and_fps(self):
        import numpy as np
        from vnext_motion_solver import export_hemisphere_continuous_motion_npz, load_npz_strict

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "motion_30fps.npz"
            rp = np.zeros((12, 3), dtype=np.float32)
            jo = np.zeros((12, 3, 3), dtype=np.float32)
            contacts = np.zeros((12, 2), dtype=np.float32)
            contacts[:6, 0] = 1.0
            contacts[6:, 1] = 1.0
            export_hemisphere_continuous_motion_npz(
                p,
                bone_names=["Root", "Leg.L", "Leg.R"],
                root_pos=rp,
                joint_omega=jo,
                fps=30.0,
                is_loop=True,
                contacts=contacts,
                pad_names=["Leg.L", "Leg.R"],
            )
            loaded = load_npz_strict(
                p, required_keys=("bone_names", "local_quats", "joint_omega", "fps", "contacts", "pad_names")
            )
            self.assertAlmostEqual(float(np.asarray(loaded["fps"]).reshape(-1)[0]), 30.0, places=4)
            # is_loop=True appends frame 0 as the closure frame -> 12 + 1 = 13
            self.assertEqual(tuple(loaded["contacts"].shape), (13, 2))
            self.assertEqual(float(loaded["contacts"][:6, 0].sum()), 6.0)
            self.assertEqual(float(loaded["contacts"][6:12, 0].sum()), 0.0)
            self.assertEqual(float(loaded["contacts"][12, 0]), float(loaded["contacts"][0, 0]))


if __name__ == "__main__":
    unittest.main()
