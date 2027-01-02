"""Stage 4 B3 tests: Memory-efficient Intrinsic Geodesic Skinning (vnext_skinning.py).

Covers:
  1. Pure-NumPy streaming top-(k+1) projection, near-tie exact recomputation, compact storage & expansion
     (runs on both Monster venv Python 3.13 and system Python 3.15 without scipy).
  2. Early rigid-component detection & batch assignment before geodesic distance/Laplacian allocation.
  3. Sparse LU factorization reuse for same (component, alpha) and separate factorization for distinct polish_alpha.
  4. Exact equivalence vs 47aa01d0 full-column dense baseline across multi-component meshes, dual alpha/polish_alpha,
     distant-bone propagation (no premature truncation), and varying bone block widths.
  5. Near-tie / flat-tie exact full-column recomputation (both adjoint and row-batched paths) with zero tie-break drift.
  6. Compact Blender binding (zero dense W_full), prop/equipment protection, and Gate 1 deformation audit equivalence.
  7. Isolated-subprocess large-mesh peak RSS & tracemalloc memory reduction (>= 35% RSS drop, <= 10% runtime overhead).
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WORKER_DIR = ROOT / "worker"
for _p in (str(ROOT), str(WORKER_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import vnext_skinning as vs  # noqa: E402


def _has_scipy() -> bool:
    try:
        import scipy.sparse  # noqa: F401
        import scipy.sparse.linalg  # noqa: F401

        return True
    except ImportError:
        return False


def _reference_baseline_solve_arrays(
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
) -> tuple[np.ndarray, dict]:
    """Exact 47aa01d0 dense full-column reference implementation for standalone equivalence & memory tests."""
    from scipy.sparse import csr_matrix, diags, identity
    from scipy.sparse.csgraph import connected_components
    from scipy.sparse.linalg import spsolve

    verts = np.asarray(verts_w, dtype=np.float64)
    tris = np.asarray(tris, dtype=np.int64)
    b_heads = np.asarray(bone_heads, dtype=np.float64)
    b_tails = np.asarray(bone_tails, dtype=np.float64)
    b_mids = 0.5 * (b_heads + b_tails)
    n_v = len(verts)
    n_b = len(bone_names)

    if n_v == 0 or n_b == 0:
        return np.zeros((n_v, n_b), dtype=np.float64), {"n_components": 0, "components": []}

    bbox_min = verts.min(axis=0)
    bbox_max = verts.max(axis=0)
    H = max(float(bbox_max[2] - bbox_min[2]), float(np.linalg.norm(bbox_max - bbox_min)) * 0.25, 1e-4)

    weld_eps = max(H * 1e-4, 1e-5)
    q = np.round((verts - bbox_min) / weld_eps).astype(np.int64)
    _, first_idx, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
    n_u = len(first_idx)
    u_verts = np.zeros((n_u, 3), dtype=np.float64)
    u_counts = np.bincount(inv).astype(np.float64)
    for d in range(3):
        u_verts[:, d] = np.bincount(inv, weights=verts[:, d]) / u_counts

    if len(tris) > 0:
        e0 = np.concatenate([inv[tris[:, 0]], inv[tris[:, 1]], inv[tris[:, 2]]])
        e1 = np.concatenate([inv[tris[:, 1]], inv[tris[:, 2]], inv[tris[:, 0]]])
        keep = e0 != e1
        e0, e1 = e0[keep], e1[keep]
    else:
        e0 = np.zeros(0, dtype=np.int64)
        e1 = np.zeros(0, dtype=np.int64)

    if len(e0) > 0:
        lo = np.minimum(e0, e1)
        hi = np.maximum(e0, e1)
        edge_pairs = np.unique(np.stack([lo, hi], axis=1), axis=0)
        ea, eb = edge_pairs[:, 0], edge_pairs[:, 1]
        elen = np.linalg.norm(u_verts[ea] - u_verts[eb], axis=1)
        adj_unw = csr_matrix(
            (np.ones(len(ea) * 2, dtype=np.int8), (np.concatenate([ea, eb]), np.concatenate([eb, ea]))),
            shape=(n_u, n_u),
        )
        n_comp, comp_u = connected_components(adj_unw, directed=False)
        med_elen = float(np.median(elen[elen > 1e-6])) if np.any(elen > 1e-6) else 0.01 * H
        edge_cond = np.clip(med_elen / np.maximum(elen, 1e-5), 0.1, 500.0) ** 1.25
    else:
        ea = eb = np.zeros(0, dtype=np.int64)
        edge_cond = np.zeros(0, dtype=np.float64)
        n_comp = 1
        comp_u = np.zeros(n_u, dtype=np.int32)

    bone_hop = np.full((n_b, n_b), 99, dtype=np.int32)
    for i in range(n_b):
        bone_hop[i, i] = 0
    for i, p in enumerate(bone_parents):
        if 0 <= p < n_b:
            bone_hop[i, p] = bone_hop[p, i] = 1
    for k in range(n_b):
        bone_hop = np.minimum(bone_hop, bone_hop[:, k : k + 1] + bone_hop[k : k + 1, :])

    dists = np.empty((n_u, n_b), dtype=np.float64)
    for bi in range(n_b):
        dists[:, bi], _ = vs.point_to_segment_dist_and_t(u_verts, b_heads[bi], b_tails[bi])

    b_sides = np.array(
        [1 if bn.endswith(".L") else (-1 if bn.endswith(".R") else 0) for bn in bone_names],
        dtype=np.int32,
    )
    l_xs = [float(b_mids[i, 0]) for i in range(n_b) if b_sides[i] == 1]
    l_sign = 1.0 if (not l_xs or float(np.median(l_xs)) >= 0.0) else -1.0

    W_u = np.zeros((n_u, n_b), dtype=np.float64)
    comp_report = []

    for cid in range(n_comp):
        u_ids = np.where(comp_u == cid)[0]
        M = len(u_ids)
        c_verts = u_verts[u_ids]
        c_diag = float(np.linalg.norm(c_verts.max(axis=0) - c_verts.min(axis=0)))
        c_ratio = float(M) / max(n_u, 1)

        if n_comp > 1 and c_ratio < rigid_vert_ratio and c_diag < rigid_diag_ratio * H:
            centroid = c_verts.mean(axis=0)
            cd = np.array(
                [vs.point_to_segment_dist_and_t(centroid[None, :], b_heads[bi], b_tails[bi])[0][0] for bi in range(n_b)]
            )
            best_b = int(np.argmin(cd))
            W_u[u_ids, best_b] = 1.0
            comp_report.append(
                {
                    "cid": int(cid),
                    "u_verts": int(M),
                    "mode": "rigid_lock",
                    "bone": bone_names[best_b],
                    "diag_over_H": round(c_diag / H, 4),
                }
            )
            continue

        d_sub = dists[u_ids]
        min_d = d_sub.min(axis=1)
        nearest_b = np.argmin(d_sub, axis=1)

        hop_mask = bone_hop[nearest_b] <= 2
        if isolate_lr_midline:
            v_side = np.where(
                c_verts[:, 0] * l_sign > 0.02 * H,
                1,
                np.where(c_verts[:, 0] * l_sign < -0.02 * H, -1, 0),
            )
            same_or_center = (b_sides[None, :] == 0) | (v_side[:, None] == 0) | (b_sides[None, :] == v_side[:, None])
            valid_mask = hop_mask & same_or_center
        else:
            valid_mask = hop_mask
        valid_mask[np.arange(M), nearest_b] = True

        sigma = np.maximum(0.022 * H, 0.30 * min_d)[:, None]
        logits = -(((d_sub - min_d[:, None]) / sigma) ** 2)
        logits = np.where(valid_mask, logits, -1e9)
        exp_l = np.exp(np.clip(logits, -50.0, 0.0))
        W_seed = exp_l / np.maximum(exp_l.sum(axis=1, keepdims=True), 1e-12)

        if len(ea) > 0:
            local_idx = np.full(n_u, -1, dtype=np.int32)
            local_idx[u_ids] = np.arange(M, dtype=np.int32)
            em = (local_idx[ea] >= 0) & (local_idx[eb] >= 0)
            la = local_idx[ea[em]]
            lb = local_idx[eb[em]]
            lc = edge_cond[em]
            A_loc = csr_matrix(
                (np.concatenate([lc, lc]), (np.concatenate([la, lb]), np.concatenate([lb, la]))),
                shape=(M, M),
            )
            deg = np.asarray(A_loc.sum(axis=1)).ravel()
            L_loc = (diags(deg) - A_loc).tocsc()

            W_diff = spsolve(identity(M, format="csc") + float(alpha) * L_loc, W_seed)
            if W_diff.ndim == 1:
                W_diff = W_diff[:, None]
            W_diff = vs.continuous_top_k_projection(W_diff, k=max_influences, tie_break_dists=d_sub)

            if polish_alpha > 0.0:
                W_diff = spsolve(identity(M, format="csc") + float(polish_alpha) * L_loc, W_diff)
                if W_diff.ndim == 1:
                    W_diff = W_diff[:, None]
                W_diff = vs.continuous_top_k_projection(W_diff, k=max_influences, tie_break_dists=d_sub)
        else:
            W_diff = vs.continuous_top_k_projection(W_seed, k=max_influences, tie_break_dists=d_sub)

        W_u[u_ids] = W_diff
        dom_bones = [bone_names[i] for i in np.argsort(-W_diff.sum(axis=0))[:4]]
        comp_report.append(
            {
                "cid": int(cid),
                "u_verts": int(M),
                "mode": "intrinsic_geodesic_laplacian",
                "diag_over_H": round(c_diag / H, 4),
                "dominant_bones": dom_bones,
            }
        )

    return W_u[inv], {"n_components": int(n_comp), "components": comp_report}


def _make_multicomp_rig_fixture(nx: int = 20, ny: int = 20, n_rigid: int = 3):
    """Build a multi-component mesh (2 geodesic shells + UV seam dupes + rigid buckles) & 12-bone skeleton."""
    xs = np.linspace(-0.45, 0.45, nx, dtype=np.float64)
    ys = np.linspace(-0.45, 0.45, ny, dtype=np.float64)
    gx, gy = np.meshgrid(xs, ys, indexing="xy")
    gz = 0.85 + 0.22 * np.sin(gx * 3.0) + 0.14 * np.cos(gy * 2.5)
    v_main = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
    i0 = (np.arange(ny - 1)[:, None] * nx + np.arange(nx - 1)[None, :]).ravel()
    t_main = np.vstack(
        [
            np.column_stack([i0, i0 + 1, i0 + nx + 1]),
            np.column_stack([i0, i0 + nx + 1, i0 + nx]),
        ]
    )

    # Secondary non-rigid geodesic component (large enough to exceed rigid_vert_ratio)
    nx2, ny2 = 8, 8
    xs2 = np.linspace(-0.35, 0.35, nx2, dtype=np.float64)
    ys2 = np.linspace(0.15, 0.45, ny2, dtype=np.float64)
    gx2, gy2 = np.meshgrid(xs2, ys2, indexing="xy")
    v_sec = np.column_stack([gx2.ravel(), gy2.ravel(), np.full(gx2.size, 1.18, dtype=np.float64)])
    off2 = len(v_main)
    j0 = (np.arange(ny2 - 1)[:, None] * nx2 + np.arange(nx2 - 1)[None, :]).ravel()
    t_sec = (
        np.vstack(
            [
                np.column_stack([j0, j0 + 1, j0 + nx2 + 1]),
                np.column_stack([j0, j0 + nx2 + 1, j0 + nx2]),
            ]
        )
        + off2
    )

    # UV seam duplicates of main vertices
    v_seam = v_main[[0, 5, 17]].copy()
    off_r = off2 + len(v_sec) + len(v_seam)

    verts_list = [v_main, v_sec, v_seam]
    tris_list = [t_main, t_sec]
    centers = [
        np.array([0.36, 0.25, 0.92]),
        np.array([-0.36, 0.25, 0.92]),
        np.array([0.0, -0.32, 0.80]),
        np.array([0.22, -0.22, 0.86]),
    ]
    for r_idx in range(n_rigid):
        c = centers[r_idx % len(centers)]
        rv = np.array(
            [
                c + [0.0, 0.0, 0.0],
                c + [0.02, 0.0, 0.0],
                c + [0.01, 0.02, 0.0],
                c + [0.01, 0.01, 0.02],
            ],
            dtype=np.float64,
        )
        rt = np.array([[0, 1, 2], [0, 1, 3], [1, 2, 3], [0, 2, 3]], dtype=np.int64) + off_r
        verts_list.append(rv)
        tris_list.append(rt)
        off_r += len(rv)

    verts = np.vstack(verts_list)
    tris = np.vstack(tris_list)

    bone_names = [
        "Hips",
        "Spine",
        "Chest",
        "Neck",
        "Head",
        "Arm.L",
        "LowerArm.L",
        "Hand.L",
        "Arm.R",
        "LowerArm.R",
        "Hand.R",
        "Tail1",
    ]
    bone_parents = [-1, 0, 1, 2, 3, 2, 5, 6, 2, 8, 9, 0]
    bone_heads = np.array(
        [
            [0.0, -0.05, 0.72],
            [0.0, 0.10, 0.82],
            [0.0, 0.24, 0.92],
            [0.0, 0.36, 1.02],
            [0.0, 0.44, 1.12],
            [0.18, 0.24, 0.92],
            [0.32, 0.24, 0.88],
            [0.44, 0.24, 0.84],
            [-0.18, 0.24, 0.92],
            [-0.32, 0.24, 0.88],
            [-0.44, 0.24, 0.84],
            [0.0, -0.25, 0.76],
        ],
        dtype=np.float64,
    )
    bone_tails = bone_heads + np.array([0.0, 0.08, 0.08], dtype=np.float64)
    return verts, tris, bone_names, bone_parents, bone_heads, bone_tails


# ---------------------------------------------------------------------------
# Group 1: Pure-NumPy tests (run on both Python 3.13 venv & system Python 3.15)
# ---------------------------------------------------------------------------


class Stage4B3PureNumpyTests(unittest.TestCase):
    def test_streaming_topk_matches_continuous_projection_across_block_sizes(self):
        rng = np.random.default_rng(2027)
        M, n_b, k = 64, 15, 4
        W = rng.exponential(scale=0.15, size=(M, n_b))
        # Inject challenging rows: exact flat tie, near-flat tie, rank-4/5 tie, all-zero row, negative noise.
        W[0] = 0.2
        W[1] = 0.2
        W[1, 12] = 0.2 + 5e-7  # within flat_tie < 1e-6 plateau!
        W[2] = 0.0
        W[2, [1, 4, 7, 10, 13]] = [0.200004, 0.2, 0.2, 0.2, 0.2]  # near-tie margin (4e-6)
        W[3] = 0.0  # all zeros
        W[4] = -1e-9  # slightly negative
        W[5] = np.array([0.35, 0.25, 0.15, 0.10, 0.10, 0.05] + [0.0] * (n_b - 6))

        c_verts = rng.uniform(-1.0, 1.0, size=(M, 3))
        b_heads = rng.uniform(-1.0, 1.0, size=(n_b, 3))
        b_tails = b_heads + np.array([0.0, 0.0, 0.2])
        d_ref = vs._compute_distance_rows(c_verts, b_heads, b_tails)

        W_ref = vs.continuous_top_k_projection(W, k=k, tie_break_dists=d_ref)

        for bw in (1, 2, 3, 5, 11, n_b):
            rhs_buf = np.empty((M, bw), dtype=np.float64)
            top_val = np.empty((M, k + 1), dtype=np.float64)
            top_idx = np.empty((M, k + 1), dtype=np.int32)
            cur_min_val = np.empty(M, dtype=np.float64)
            cur_min_slot = np.empty(M, dtype=np.int32)

            def _fill(buf: np.ndarray, b0: int, b1: int) -> bool:
                buf[:, : b1 - b0] = W[:, b0:b1]
                return True

            bidx, bw_arr, n_ties = vs._solve_and_project_blocked_stage(
                M,
                n_b,
                k,
                None,
                rhs_buf,
                top_val,
                top_idx,
                cur_min_val,
                cur_min_slot,
                c_verts,
                b_heads,
                b_tails,
                _fill,
                block_w=bw,
            )
            self.assertGreaterEqual(n_ties, 5, f"Expected near/flat tie rows to trigger exact recompute (bw={bw})")
            W_got = vs.expand_compact_weights_dense(bidx, bw_arr, np.arange(M, dtype=np.int32), n_b)
            max_err = float(np.abs(W_ref - W_got).max())
            self.assertLess(max_err, 1e-14, f"bw={bw} max_err={max_err}")
            self.assertTrue(np.array_equal(W_ref > 1e-12, W_got > 1e-12), f"bw={bw} tie-break drift detected")

    def test_compact_expansion_and_no_edges_equivalence(self):
        # Runs without scipy when tris is empty!
        angles = np.linspace(0.0, 2.0 * math.pi, 8, endpoint=False)
        b_heads = np.column_stack([0.4 * np.cos(angles), 0.4 * np.sin(angles), np.zeros(8)])
        b_tails = b_heads + np.array([0.0, 0.0, 0.25])
        b_heads[2] *= 0.9999998
        b_tails[2] = b_heads[2] + np.array([0.0, 0.0, 0.25])
        bn = [f"B{i}" for i in range(8)]
        bp = [-1] + [0] * 7
        verts = np.array(
            [
                [0.0, 0.0, 0.12],  # exact flat tie among 8 bones
                [0.0, 0.0, 0.12],  # UV seam duplicate
                [1e-8, 0.0, 0.12],  # near-flat tie
                [0.25, 0.10, 0.12],
                [-0.20, -0.18, 0.12],
            ],
            dtype=np.float64,
        )
        tris = np.zeros((0, 3), dtype=np.int64)

        u_bidx, u_bw, inv, rep_c = vs.solve_intrinsic_geodesic_weights_compact(
            verts, tris, bn, bp, b_heads, b_tails, isolate_lr_midline=False, bone_block_size=2
        )
        self.assertEqual(u_bidx.shape[1], 4)
        self.assertEqual(u_bw.shape, u_bidx.shape)
        self.assertGreater(rep_c["solver_stats"]["near_tie_recomputed_rows"], 0)
        self.assertTrue(np.allclose(u_bw.sum(axis=1), 1.0, atol=1e-12))

        W_from_compact = vs.expand_compact_weights_dense(u_bidx, u_bw, inv, len(bn))
        W_arr, rep_a = vs.solve_intrinsic_geodesic_weights_arrays(
            verts, tris, bn, bp, b_heads, b_tails, isolate_lr_midline=False, bone_block_size=5
        )
        self.assertLess(float(np.abs(W_from_compact - W_arr).max()), 1e-14)
        self.assertTrue(np.allclose(W_arr[0], W_arr[1], atol=1e-15))
        self.assertEqual(rep_a["n_unique_verts"], len(u_bidx))

    def test_adaptive_block_width_respects_memory_budget(self):
        bw_small = vs._choose_bone_block_width(5_000, 120, memory_budget_mb=24.0)
        bw_large = vs._choose_bone_block_width(300_000, 120, memory_budget_mb=24.0)
        self.assertGreater(bw_small, bw_large)
        self.assertGreaterEqual(bw_large, 1)
        self.assertLessEqual(bw_large, 6)
        self.assertEqual(vs._choose_bone_block_width(300_000, 120, bone_block_size=7), 7)
        self.assertEqual(vs._choose_bone_block_width(100, 5, bone_block_size=20), 5)


# ---------------------------------------------------------------------------
# Group 2: Sparse solver, factorization reuse, equivalence & near-tie tests
# ---------------------------------------------------------------------------


class Stage4B3SparseSolverTests(unittest.TestCase):
    def setUp(self) -> None:
        if not _has_scipy():
            self.skipTest("scipy not installed")

    def test_rigid_components_skipped_before_distance_and_laplacian(self):
        verts, tris, bn, bp, bh, bt = _make_multicomp_rig_fixture(nx=18, ny=18, n_rigid=4)

        factor_calls = []
        orig_factor = vs._factorize_geodesic_system

        def _spy_factor(M, L_loc, alpha_val):
            factor_calls.append((M, float(alpha_val)))
            return orig_factor(M, L_loc, alpha_val)

        with patch.object(vs, "_factorize_geodesic_system", side_effect=_spy_factor):
            u_bidx, u_bw, inv, rep = vs.solve_intrinsic_geodesic_weights_compact(
                verts, tris, bn, bp, bh, bt, alpha=14.0, polish_alpha=4.0, bone_block_size=4
            )

        stats = rep["solver_stats"]
        self.assertEqual(stats["rigid_skipped_components"], 4)
        self.assertEqual(stats["rigid_skipped_verts"], 16)
        self.assertEqual(stats["geodesic_components"], 2)
        # 2 geodesic components x 2 distinct alphas = 4 factorizations (0 for the 4 rigid components!)
        self.assertEqual(len(factor_calls), 4)
        self.assertEqual(stats["factorizations_total"], 4)
        self.assertTrue(all(M >= 64 for M, _ in factor_calls))

        # All-rigid mesh (many tiny disconnected tetrahedra): 0 geodesic components, 0 factorizations, 0 per-vert dists!
        rng = np.random.default_rng(9)
        r_verts, r_tris = [], []
        off = 0
        for i in range(80):
            c = np.array([rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5), rng.uniform(0.6, 1.2)])
            rv = np.array([c, c + [0.01, 0, 0], c + [0, 0.01, 0], c + [0, 0, 0.01]])
            rt = np.array([[0, 1, 2], [0, 1, 3], [1, 2, 3]]) + off
            r_verts.append(rv)
            r_tris.append(rt)
            off += 4
        all_rv = np.vstack(r_verts)
        all_rt = np.vstack(r_tris)

        dist_calls = []
        orig_dist = vs._point_to_segment_dist
        factor_calls.clear()
        with (
            patch.object(vs, "_factorize_geodesic_system", side_effect=_spy_factor),
            patch.object(
                vs,
                "_point_to_segment_dist",
                side_effect=lambda *a, **kw: (dist_calls.append(1), orig_dist(*a, **kw))[1],
            ),
        ):
            W_rigid, rep_rigid = vs.solve_intrinsic_geodesic_weights_arrays(
                all_rv, all_rt, bn, bp, bh, bt, rigid_vert_ratio=0.05, rigid_diag_ratio=0.22
            )
        W_rigid_ref, _ = _reference_baseline_solve_arrays(
            all_rv, all_rt, bn, bp, bh, bt, rigid_vert_ratio=0.05, rigid_diag_ratio=0.22
        )
        self.assertEqual(len(factor_calls), 0)
        self.assertEqual(len(dist_calls), 0)
        self.assertEqual(rep_rigid["solver_stats"]["rigid_skipped_components"], 80)
        self.assertEqual(rep_rigid["solver_stats"]["geodesic_components"], 0)
        self.assertTrue(np.array_equal(W_rigid, W_rigid_ref))

    def test_factorization_reuse_same_alpha_and_separate_polish_alpha(self):
        verts, tris, bn, bp, bh, bt = _make_multicomp_rig_fixture(nx=14, ny=14, n_rigid=2)
        # Keep only the main single component (196 verts) + 2 rigid components (8 verts)
        # Remove secondary 64-vert component by rebuilding a clean 1-geodesic + 2-rigid fixture
        xs = np.linspace(-0.4, 0.4, 16)
        ys = np.linspace(-0.4, 0.4, 16)
        gx, gy = np.meshgrid(xs, ys, indexing="xy")
        v0 = np.column_stack([gx.ravel(), gy.ravel(), (0.9 + 0.1 * np.sin(gx * 3.0)).ravel()])
        i0 = (np.arange(15)[:, None] * 16 + np.arange(15)[None, :]).ravel()
        t0 = np.vstack([np.column_stack([i0, i0 + 1, i0 + 17]), np.column_stack([i0, i0 + 17, i0 + 16])])

        splu_alphas: list[float] = []
        orig_factor = vs._factorize_geodesic_system

        def _spy_factor(M, L_loc, alpha_val):
            splu_alphas.append(float(alpha_val))
            return orig_factor(M, L_loc, alpha_val)

        # 1. Single stage (polish_alpha == 0): 12 bones / block_size 3 = 4 solves, ONLY 1 factorization
        splu_alphas.clear()
        with patch.object(vs, "_factorize_geodesic_system", side_effect=_spy_factor):
            _, rep_no_pol = vs.solve_intrinsic_geodesic_weights_arrays(
                v0, t0, bn, bp, bh, bt, alpha=14.0, polish_alpha=0.0, bone_block_size=3
            )
        self.assertEqual(splu_alphas, [14.0])
        self.assertEqual(rep_no_pol["solver_stats"]["factorizations_total"], 1)
        self.assertEqual(rep_no_pol["solver_stats"]["factorizations_reused_solves"], 3)

        # 2. Same polish_alpha == alpha: 2 stages x 4 blocks = 8 block solves, STILL ONLY 1 factorization!
        splu_alphas.clear()
        with patch.object(vs, "_factorize_geodesic_system", side_effect=_spy_factor):
            W_same, rep_same = vs.solve_intrinsic_geodesic_weights_arrays(
                v0, t0, bn, bp, bh, bt, alpha=12.0, polish_alpha=12.0, bone_block_size=3
            )
        self.assertEqual(splu_alphas, [12.0])
        self.assertEqual(rep_same["solver_stats"]["factorizations_total"], 1)
        self.assertEqual(rep_same["solver_stats"]["factorizations_reused_solves"], 7)

        W_same_ref, _ = _reference_baseline_solve_arrays(v0, t0, bn, bp, bh, bt, alpha=12.0, polish_alpha=12.0)
        self.assertLess(float(np.abs(W_same - W_same_ref).max()), 1e-12)

        # 3. Different polish_alpha != alpha: MUST factorize TWICE with distinct alphas [14.0, 4.0]
        splu_alphas.clear()
        with patch.object(vs, "_factorize_geodesic_system", side_effect=_spy_factor):
            W_diff, rep_diff = vs.solve_intrinsic_geodesic_weights_arrays(
                v0, t0, bn, bp, bh, bt, alpha=14.0, polish_alpha=4.0, bone_block_size=3
            )
        self.assertEqual(splu_alphas, [14.0, 4.0])
        self.assertEqual(rep_diff["solver_stats"]["factorizations_total"], 2)
        W_diff_ref, _ = _reference_baseline_solve_arrays(v0, t0, bn, bp, bh, bt, alpha=14.0, polish_alpha=4.0)
        self.assertLess(float(np.abs(W_diff - W_diff_ref).max()), 1e-12)
        # Ensure different polish_alpha actually produced different weights from reusing wrong alpha=14.0
        self.assertGreater(float(np.abs(W_diff - W_same).max()), 1e-3)

    def test_blocked_solve_exact_equivalence_vs_full_column_baseline(self):
        verts, tris, bn, bp, bh, bt = _make_multicomp_rig_fixture(nx=20, ny=20, n_rigid=3)

        configs = [
            {"alpha": 14.0, "polish_alpha": 4.0, "isolate_lr_midline": True},
            {"alpha": 10.0, "polish_alpha": 10.0, "isolate_lr_midline": True},
            {"alpha": 14.0, "polish_alpha": 0.0, "isolate_lr_midline": False},
            {"alpha": 0.0, "polish_alpha": 4.0, "isolate_lr_midline": True},
        ]
        for cfg in configs:
            W_ref, rep_ref = _reference_baseline_solve_arrays(verts, tris, bn, bp, bh, bt, **cfg)
            for bbs in (1, 3, 7, None):
                W_new, rep_new = vs.solve_intrinsic_geodesic_weights_arrays(
                    verts, tris, bn, bp, bh, bt, bone_block_size=bbs, **cfg
                )
                max_err = float(np.abs(W_ref - W_new).max())
                self.assertLess(max_err, 1e-11, f"cfg={cfg} bbs={bbs} max_err={max_err}")
                self.assertTrue(np.array_equal(W_ref > 1e-9, W_new > 1e-9), f"cfg={cfg} bbs={bbs} support mismatch")
                self.assertEqual(rep_ref["components"], rep_new["components"])
                self.assertTrue(np.allclose(W_new.sum(axis=1), 1.0, atol=1e-12))
                self.assertLessEqual(int((W_new > 1e-12).sum(axis=1).max()), 4)

        # Distant-bone propagation test: long strip with 12-bone chain, large alpha so bones >2 hops away propagate!
        xs = np.linspace(0.0, 2.0, 40)
        ys = np.linspace(-0.08, 0.08, 4)
        gx, gy = np.meshgrid(xs, ys, indexing="xy")
        v_strip = np.column_stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)])
        i0 = (np.arange(3)[:, None] * 40 + np.arange(39)[None, :]).ravel()
        t_strip = np.vstack(
            [
                np.column_stack([i0, i0 + 1, i0 + 41]),
                np.column_stack([i0, i0 + 41, i0 + 40]),
            ]
        )
        bn_c = [f"Chain{i}" for i in range(12)]
        bp_c = [-1] + list(range(11))
        bh_c = np.column_stack([np.linspace(0.0, 1.9, 12), np.zeros(12), np.zeros(12)])
        bt_c = bh_c + np.array([0.15, 0.0, 0.0])

        W_c_ref, _ = _reference_baseline_solve_arrays(
            v_strip, t_strip, bn_c, bp_c, bh_c, bt_c, alpha=80.0, polish_alpha=20.0
        )
        W_c_new, _ = vs.solve_intrinsic_geodesic_weights_arrays(
            v_strip, t_strip, bn_c, bp_c, bh_c, bt_c, alpha=80.0, polish_alpha=20.0, bone_block_size=2
        )
        self.assertLess(float(np.abs(W_c_ref - W_c_new).max()), 1e-12)
        self.assertTrue(np.array_equal(W_c_ref > 1e-9, W_c_new > 1e-9))
        # Confirm that distant bone (index >= 3) genuinely propagated to vertex 0 (nearest bone 0, >2 hops away!)
        self.assertGreater(float(W_c_new[0, 3:].sum()), 1e-4)

    def test_near_tie_rows_trigger_exact_recompute_both_adjoint_and_batched(self):
        # Case A: Few tied vertices (adjoint trans='T' path)
        angles = np.linspace(0.0, 2.0 * math.pi, 8, endpoint=False)
        bh = np.column_stack([0.4 * np.cos(angles), 0.4 * np.sin(angles), np.zeros(8)])
        bt = bh + np.array([0.0, 0.0, 0.2])
        bh[3] *= 0.9999999
        bt[3] = bh[3] + np.array([0.0, 0.0, 0.2])
        bn = [f"B{i}" for i in range(8)]
        bp = [-1] + [0] * 7
        v_sym = np.array(
            [
                [0.0, 0.0, 0.1],
                [1e-8, 0.0, 0.1],
                [0.0, 1e-8, 0.1],
                [0.02, 0.0, 0.1],
                [-0.02, 0.0, 0.1],
                [0.0, 0.02, 0.1],
                [0.0, -0.02, 0.1],
                [0.0, 0.0, 0.3],
                [0.0, 0.0, -0.1],
            ],
            dtype=np.float64,
        )
        t_sym = np.array([[0, 3, 5], [0, 5, 4], [0, 4, 6], [0, 6, 3], [1, 3, 7], [2, 5, 8], [0, 1, 2]], dtype=np.int64)

        W_ref_a, _ = _reference_baseline_solve_arrays(
            v_sym, t_sym, bn, bp, bh, bt, alpha=20.0, polish_alpha=6.0, isolate_lr_midline=False
        )
        W_new_a, rep_a = vs.solve_intrinsic_geodesic_weights_arrays(
            v_sym, t_sym, bn, bp, bh, bt, alpha=20.0, polish_alpha=6.0, isolate_lr_midline=False, bone_block_size=2
        )
        self.assertGreater(rep_a["solver_stats"]["near_tie_recomputed_rows"], 0)
        self.assertGreaterEqual(rep_a["solver_stats"]["colamd_fallback_stages"], 1)
        self.assertLess(float(np.abs(W_ref_a - W_new_a).max()), 1e-10)
        self.assertTrue(np.array_equal(W_ref_a > 1e-9, W_new_a > 1e-9))

        # Case B: Many tied vertices (>16) -> verify exact baseline match + bounded-memory COLAMD forward path
        angles10 = np.linspace(0.0, 2.0 * math.pi, 10, endpoint=False)
        bh10 = np.column_stack([0.5 * np.cos(angles10), 0.5 * np.sin(angles10), np.zeros(10)])
        bt10 = np.column_stack([0.5 * np.cos(angles10), 0.5 * np.sin(angles10), np.ones(10)])
        bh10[6] *= 0.99999995
        bt10[6, :2] = bh10[6, :2]
        bn10 = [f"Ring{i}" for i in range(10)]
        bp10 = [-1] + [0] * 9
        zs = np.linspace(0.1, 0.9, 36)
        v_many = np.column_stack([np.zeros(36), np.zeros(36), zs])
        t_many = np.array([[i, i + 1, i + 2] for i in range(34)], dtype=np.int64)

        W_ref_b, _ = _reference_baseline_solve_arrays(
            v_many, t_many, bn10, bp10, bh10, bt10, alpha=14.0, polish_alpha=4.0, isolate_lr_midline=False
        )
        W_new_b, rep_b = vs.solve_intrinsic_geodesic_weights_arrays(
            v_many,
            t_many,
            bn10,
            bp10,
            bh10,
            bt10,
            alpha=14.0,
            polish_alpha=4.0,
            isolate_lr_midline=False,
            bone_block_size=3,
        )
        self.assertGreaterEqual(rep_b["solver_stats"]["near_tie_recomputed_rows"], 20)
        self.assertGreaterEqual(rep_b["solver_stats"]["colamd_fallback_stages"], 1)
        self.assertLess(float(np.abs(W_ref_b - W_new_b).max()), 1e-10)
        self.assertTrue(np.array_equal(W_ref_b > 1e-9, W_new_b > 1e-9))

        # Case C: Direct _solve_and_project_blocked_stage on a non-symmetric strictly diagonally dominant matrix
        # verifies the retained adjoint trans='T' path (1..16 rows) and row-batched forward path (>16 rows) stay exact!
        from scipy.sparse import csc_matrix
        from scipy.sparse.linalg import splu as sp_splu

        rng = np.random.default_rng(314)
        M_ns, n_b_ns = 41, 40
        off = rng.uniform(0.0, 0.02, size=(M_ns, M_ns))
        np.fill_diagonal(off, 0.0)
        A_ns = np.diag(1.0 + off.sum(axis=1)) - off
        self.assertGreater(float(np.abs(A_ns - A_ns.T).max()), 1e-3)
        lu_ns = sp_splu(csc_matrix(A_ns))
        # Build RHS so exactly 5 rows (adjoint) or 20 rows (row-batched) land in flat_tie
        for n_flat in (5, 20):
            X_target = rng.exponential(0.3, size=(M_ns, n_b_ns))
            X_target[:n_flat] = 1.0 / n_b_ns
            B_ns = A_ns @ X_target
            pts_ns = rng.uniform(-0.5, 0.5, size=(M_ns, 3))
            bh_ns = rng.uniform(-0.5, 0.5, size=(n_b_ns, 3))
            bt_ns = bh_ns + np.array([0.0, 0.0, 0.2])
            d_ns = vs._compute_distance_rows(pts_ns, bh_ns, bt_ns)
            W_ref_ns = vs.continuous_top_k_projection(lu_ns.solve(B_ns), k=4, tie_break_dists=d_ns)

            bw_ns = 8
            rhs_buf = np.empty((M_ns, bw_ns), dtype=np.float64)
            tv = np.empty((M_ns, 5), dtype=np.float64)
            ti = np.empty((M_ns, 5), dtype=np.int32)
            mv = np.empty(M_ns, dtype=np.float64)
            ms = np.empty(M_ns, dtype=np.int32)

            def _fill_ns(buf, b0, b1):
                buf[:, : b1 - b0] = B_ns[:, b0:b1]
                return True

            bidx_ns, bw_out_ns, nt_ns = vs._solve_and_project_blocked_stage(
                M_ns,
                n_b_ns,
                4,
                lu_ns,
                rhs_buf,
                tv,
                ti,
                mv,
                ms,
                pts_ns,
                bh_ns,
                bt_ns,
                _fill_ns,
                block_w=bw_ns,
            )
            self.assertGreaterEqual(nt_ns, n_flat)
            W_got_ns = vs.expand_compact_weights_dense(bidx_ns, bw_out_ns, np.arange(M_ns, dtype=np.int32), n_b_ns)
            self.assertLess(float(np.abs(W_ref_ns - W_got_ns).max()), 1e-12)

    @staticmethod
    def _make_sheet(nx: int, ny: int) -> tuple[np.ndarray, np.ndarray]:
        xs = np.linspace(-0.5, 0.5, nx, dtype=np.float64)
        ys = np.linspace(-0.5, 0.5, ny, dtype=np.float64)
        gx, gy = np.meshgrid(xs, ys, indexing="xy")
        v = np.column_stack([gx.ravel(), gy.ravel(), np.zeros(gx.size, dtype=np.float64)])
        i0 = (np.arange(ny - 1)[:, None] * nx + np.arange(nx - 1)[None, :]).ravel()
        t = np.vstack(
            [
                np.column_stack([i0, i0 + 1, i0 + nx + 1]),
                np.column_stack([i0, i0 + nx + 1, i0 + nx]),
            ]
        )
        return v, t

    @classmethod
    def _make_tie64_fixture(cls, n: int = 5, scale: float = 0.01):
        v, t = cls._make_sheet(n, n)
        h = np.array([[-0.35 if j % 2 == 0 else 0.35, 0.0, -0.2 - j * 0.002] for j in range(64)], dtype=np.float64)
        h[:, 2] = -0.25 - np.arange(64) / 256.0
        h[:, 0] = np.sign(h[:, 0]) * 0.25
        v[:, 1] *= scale
        return v.astype(np.float32), t, [f"B{i}" for i in range(64)], [-1] + [0] * 63, h, h * np.array([1.0, 1.0, -1.0])

    def test_r1_k1_boundary_crossing_zero_drift(self):
        # Round 1 P1 counterexample (k1.py): 2 bones, 1 triangle, k=1 right on the rm - tau = 1e-6 discontinuity.
        x = 0.49751315011181996
        verts = np.array([[-0.5, 0.0, 0.0], [x, 0.0, 0.0], [-0.001, 0.5, 0.0]], dtype=np.float64)
        tris = np.array([[0, 1, 2]], dtype=np.int64)
        bn = ["left", "right"]
        bp = [-1, 0]
        bh = np.array([[-0.25, 0.0, -0.25], [0.25, 0.0, -0.25]], dtype=np.float64)
        bt = np.array([[-0.25, 0.0, 0.25], [0.25, 0.0, 0.25]], dtype=np.float64)

        for po in (0.0, 4.0, 14.0):
            W_ref, rep_ref = _reference_baseline_solve_arrays(
                verts, tris, bn, bp, bh, bt, alpha=14.0, polish_alpha=po, max_influences=1
            )
            W_new, rep_new = vs.solve_intrinsic_geodesic_weights_arrays(
                verts, tris, bn, bp, bh, bt, alpha=14.0, polish_alpha=po, max_influences=1
            )
            self.assertLess(float(np.abs(W_ref - W_new).max()), 1e-12, f"k1 drift at polish_alpha={po}")
            self.assertTrue(np.array_equal(W_ref > 1e-5, W_new > 1e-5))
            self.assertEqual(rep_ref["components"], rep_new["components"])

    def test_r1_tie_64bone_round5_boundary_and_isolate_forward_recompute(self):
        # Round 1 P1 counterexamples (tie.py 5x5 & 15x15): 64 bones right on 0.015625 round(val, 5) midpoint.
        for n, sc in ((5, 0.01), (15, 0.6)):
            verts, tris, bn, bp, bh, bt = self._make_tie64_fixture(n, sc)
            for po in (0.0, 4.0):
                W_ref, rep_ref = _reference_baseline_solve_arrays(verts, tris, bn, bp, bh, bt, polish_alpha=po)
                W_new, rep_new = vs.solve_intrinsic_geodesic_weights_arrays(
                    verts, tris, bn, bp, bh, bt, polish_alpha=po
                )
                self.assertLess(float(np.abs(W_ref - W_new).max()), 1e-12, f"tie n={n} po={po}")
                self.assertTrue(np.array_equal(W_ref > 1e-5, W_new > 1e-5))
                self.assertEqual(rep_ref["components"], rep_new["components"])

        # Round 1 P1 counterexample (isolate.py): 3-vertex degenerate polyline, 64 bones, alpha=10, polish=0.
        _, _, bn, bp, bh, bt = self._make_tie64_fixture(5, 0.01)
        v_iso = np.array([[-0.5, 0.0, 0.0], [0.0, 0.0, 0.0], [0.5, 0.0, 0.0]], dtype=np.float64)
        t_iso = np.array([[0, 1, 0], [1, 2, 1]], dtype=np.int64)
        W_iso_ref, _ = _reference_baseline_solve_arrays(v_iso, t_iso, bn, bp, bh, bt, alpha=10.0, polish_alpha=0.0)
        W_iso_new, _ = vs.solve_intrinsic_geodesic_weights_arrays(
            v_iso, t_iso, bn, bp, bh, bt, alpha=10.0, polish_alpha=0.0
        )
        self.assertLess(float(np.abs(W_iso_ref - W_iso_new).max()), 1e-12)
        self.assertEqual(np.flatnonzero(W_iso_new[1]).tolist(), np.flatnonzero(W_iso_ref[1]).tolist())

    def test_r1_strict_polish_alpha_equality_and_small_distinct_alphas(self):
        # Round 1 P2 counterexample (alpha.py): alpha=1e-13 vs polish_alpha=1e-12 MUST factorize twice!
        v = np.array([[0.01999, 0.0, 0.0], [0.02011, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        t = np.array([[0, 1, 2]], dtype=np.int64)
        h = np.array([[0.03, 0.0, 0.0], [-0.001, 0.0, 0.0]], dtype=np.float64)
        bn = ["B.L", "B.R"]
        bp = [-1, 0]
        for al, po, exp_fact in (
            (1e-13, 1e-12, 2),
            (1e-13, 1e-13, 1),
            (1e-13, 1.2e-12, 2),
            (14.0, 14.0, 1),
            (14.0, 4.0, 2),
            (14.0, 0.0, 1),
        ):
            W_ref, _ = _reference_baseline_solve_arrays(v, t, bn, bp, h, h + [0.0, 0.0, 1.0], alpha=al, polish_alpha=po)
            W_new, rep = vs.solve_intrinsic_geodesic_weights_arrays(
                v, t, bn, bp, h, h + [0.0, 0.0, 1.0], alpha=al, polish_alpha=po
            )
            self.assertEqual(rep["solver_stats"]["factorizations_total"], exp_fact, f"alpha={al}, polish={po}")
            self.assertLess(float(np.abs(W_ref - W_new).max()), 1e-12, f"alpha={al}, polish={po}")

    def test_r1_symmetric_dominant_bones_order_matches_baseline(self):
        # Round 1 P2 counterexample (simple.py): symmetric Arm.R / Arm.L dominant_bones order must match baseline.
        for n in range(2, 10):
            v, t = self._make_sheet(n, n)
            for x0 in (0.2, 0.5):
                h = np.array([[-x0, 0.0, -0.2], [x0, 0.0, -0.2]], dtype=np.float64)
                W_ref, rep_ref = _reference_baseline_solve_arrays(
                    v, t, ["Arm.R", "Arm.L"], [-1, 0], h, h + [0.0, 0.0, 0.4]
                )
                W_new, rep_new = vs.solve_intrinsic_geodesic_weights_arrays(
                    v, t, ["Arm.R", "Arm.L"], [-1, 0], h, h + [0.0, 0.0, 0.4]
                )
                self.assertEqual(rep_new["components"], rep_ref["components"], f"simple drift n={n}, x={x0}")
                self.assertLess(float(np.abs(W_ref - W_new).max()), 1e-13)

    def test_r2_alpha_zero_symmetric_fallback_does_not_double_polish(self):
        # Round 2 P1 counterexample (zero.py): alpha=0, polish_alpha=4 on symmetric grids (2x2, 3x3, 5x5, 7x7, 9x9)
        # must restore un-smoothed Stage 1 projection before COLAMD polish (never smooth twice!).
        for n in (2, 3, 5, 7, 9):
            v, t = self._make_sheet(n, n)
            h = np.array([[-0.2, 0.0, -0.2], [0.2, 0.0, -0.2]], dtype=np.float64)
            W_ref, rep_ref = _reference_baseline_solve_arrays(
                v, t, ["Arm.R", "Arm.L"], [-1, 0], h, h + [0.0, 0.0, 0.4], alpha=0.0, polish_alpha=4.0
            )
            W_new, rep_new = vs.solve_intrinsic_geodesic_weights_arrays(
                v, t, ["Arm.R", "Arm.L"], [-1, 0], h, h + [0.0, 0.0, 0.4], alpha=0.0, polish_alpha=4.0
            )
            self.assertLess(float(np.abs(W_ref - W_new).max()), 1e-13, f"zero.py drift at n={n}")
            self.assertEqual(rep_new["components"], rep_ref["components"], f"zero.py components drift at n={n}")

    def test_r2_single_live_lu_factor_during_same_alpha_second_stage_tie_fallback(self):
        # Round 2 P2 counterexample (lifetime.py): WeakSet monitors real splu instances so peak live count is strictly <= 1
        # even when Stage 1 has 0 ties, polish_alpha == alpha transfers ownership, and Stage 2 hits a tie fallback.
        import weakref

        orig_splu = vs.splu
        live: weakref.WeakSet = weakref.WeakSet()
        peak_live = [0]
        created_order: list[str] = []

        class _TrackedLU:
            def __init__(self, *args, **kwargs):
                self.spec = kwargs.get("permc_spec", "COLAMD")
                self._lu = orig_splu(*args, **kwargs)
                live.add(self)
                created_order.append(self.spec)
                peak_live[0] = max(peak_live[0], len(live))

            def solve(self, *args, **kwargs):
                return self._lu.solve(*args, **kwargs)

        v = np.array([[-0.15, -0.5, 0.0], [-0.15, 0.5, 0.0], [math.sqrt(0.75) - 0.15, 0.0, 0.0]], dtype=np.float64)
        t = np.array([[0, 1, 2]], dtype=np.int64)
        h = np.array([[-0.25, 0.0, -0.25], [0.25, 0.0, -0.25]], dtype=np.float64)
        bt = h + np.array([0.0, 0.0, 0.5], dtype=np.float64)

        for al, po in ((1.0, 0.0), (1.0, 1.0), (0.9, 1.0)):
            peak_live[0] = 0
            created_order.clear()
            W_ref, rep_ref = _reference_baseline_solve_arrays(
                v, t, ["left", "right"], [-1, 0], h, bt, alpha=al, polish_alpha=po, max_influences=1
            )
            with patch.object(vs, "splu", _TrackedLU):
                W_new, rep_new = vs.solve_intrinsic_geodesic_weights_arrays(
                    v, t, ["left", "right"], [-1, 0], h, bt, alpha=al, polish_alpha=po, max_influences=1
                )
            self.assertEqual(peak_live[0], 1, f"Peak live LU exceeded 1 for alpha={al}, polish={po}: {created_order}")
            self.assertEqual(len(live), 0, f"Leaked LU handle after solve for alpha={al}, polish={po}")
            self.assertLess(float(np.abs(W_ref - W_new).max()), 1e-13, f"lifetime drift alpha={al}, polish={po}")
            self.assertEqual(rep_new["components"], rep_ref["components"])


# ---------------------------------------------------------------------------
# Group 3: Blender compact binding, prop protection & Gate 1 audit equivalence
# ---------------------------------------------------------------------------


class _MockVec:
    def __init__(self, xyz):
        self._a = np.asarray(xyz, dtype=np.float64).reshape(3)

    @property
    def x(self) -> float:
        return float(self._a[0])

    @property
    def y(self) -> float:
        return float(self._a[1])

    @property
    def z(self) -> float:
        return float(self._a[2])

    @property
    def length(self) -> float:
        return float(np.linalg.norm(self._a))

    def __iter__(self):
        return iter(self._a.tolist())

    def __array__(self, dtype=None, copy=None):
        return np.asarray(self._a, dtype=dtype)

    def __len__(self) -> int:
        return 3

    def __getitem__(self, idx: int) -> float:
        return float(self._a[idx])

    def __sub__(self, other: "_MockVec") -> "_MockVec":
        return _MockVec(self._a - other._a)

    def __add__(self, other: "_MockVec") -> "_MockVec":
        return _MockVec(self._a + other._a)


class _MockMat:
    def __init__(self, mat: np.ndarray | None = None):
        self._m = np.eye(4, dtype=np.float64) if mat is None else np.asarray(mat, dtype=np.float64).reshape(4, 4)

    def inverted(self) -> "_MockMat":
        return _MockMat(np.linalg.inv(self._m))

    def __matmul__(self, other):
        if isinstance(other, _MockMat):
            return _MockMat(self._m @ other._m)
        if isinstance(other, _MockVec):
            p = np.append(other._a, 1.0)
            return _MockVec((self._m @ p)[:3])
        arr = np.asarray(other, dtype=np.float64)
        return _MockVec((self._m @ np.append(arr, 1.0))[:3])


class _MockEuler:
    def __init__(self, xyz, order: str = "XYZ"):
        self.xyz = tuple(float(v) for v in xyz)
        self.order = order

    def to_matrix3(self) -> np.ndarray:
        rx, ry, rz = self.xyz
        cx, sx = math.cos(rx), math.sin(rx)
        cy, sy = math.cos(ry), math.sin(ry)
        cz, sz = math.cos(rz), math.sin(rz)
        Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
        Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
        Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
        return Rz @ Ry @ Rx


class _MockVertGroupElem:
    def __init__(self, group: int, weight: float):
        self.group = group
        self.weight = weight


class _MockBpyVert:
    def __init__(self, index: int, co: np.ndarray, groups_store: dict[int, dict[int, float]]):
        self.index = index
        self.co = _MockVec(co)
        self._groups_store = groups_store

    @property
    def groups(self):
        return [_MockVertGroupElem(gi, w) for gi, w in self._groups_store.get(self.index, {}).items()]


class _MockVertexGroup:
    def __init__(self, index: int, name: str, groups_store: dict[int, dict[int, float]]):
        self.index = index
        self.name = name
        self._groups_store = groups_store

    def add(self, indices: list[int], weight: float, mode: str) -> None:
        for vi in indices:
            d = self._groups_store.setdefault(int(vi), {})
            if mode == "ADD":
                d[self.index] = d.get(self.index, 0.0) + float(weight)
            else:
                d[self.index] = float(weight)

    def remove(self, indices: list[int]) -> None:
        for vi in indices:
            d = self._groups_store.get(int(vi))
            if d is not None:
                d.pop(self.index, None)


class _MockVertexGroupCollection(list):
    def __init__(self, groups_store: dict[int, dict[int, float]]):
        super().__init__()
        self._groups_store = groups_store

    def clear(self) -> None:
        super().clear()
        self._groups_store.clear()

    def new(self, name: str) -> _MockVertexGroup:
        vg = _MockVertexGroup(len(self), name, self._groups_store)
        self.append(vg)
        return vg

    def get(self, name: str):
        for g in self:
            if g.name == name:
                return g
        return None

    def remove(self, vg: _MockVertexGroup) -> None:
        super().remove(vg)
        for d in self._groups_store.values():
            d.pop(vg.index, None)


class _MockLoopTri:
    def __init__(self, verts3):
        self.vertices = tuple(int(i) for i in verts3)


class _MockModifier:
    def __init__(self, name: str, type: str):
        self.name = name
        self.type = type
        self.object = None
        self.use_deform_preserve_volume = False


class _MockModifiers(list):
    def new(self, name: str, type: str) -> _MockModifier:
        m = _MockModifier(name, type)
        self.append(m)
        return m


class _MockMeshData:
    def __init__(self, coords: np.ndarray, tris: np.ndarray, groups_store: dict[int, dict[int, float]]):
        self._coords = np.asarray(coords, dtype=np.float64)
        self._tris = np.asarray(tris, dtype=np.int64)
        self.vertices = [_MockBpyVert(i, self._coords[i], groups_store) for i in range(len(self._coords))]
        self.loop_triangles: list[_MockLoopTri] = []

    def calc_loop_triangles(self) -> None:
        self.loop_triangles = [_MockLoopTri(t) for t in self._tris]


class _MockMeshObj:
    def __init__(self, name: str, coords: np.ndarray, tris: np.ndarray):
        self.name = name
        self.type = "MESH"
        self.matrix_world = _MockMat()
        self.users_collection = []
        self._groups_store: dict[int, dict[int, float]] = {}
        self.vertex_groups = _MockVertexGroupCollection(self._groups_store)
        self.data = _MockMeshData(coords, tris, self._groups_store)
        self.modifiers = _MockModifiers()
        self._eval_mesh = None

    def evaluated_get(self, deps):
        return _MockEvalObj(self)


class _MockEvalObj:
    def __init__(self, obj: _MockMeshObj):
        self._obj = obj
        self.matrix_world = obj.matrix_world

    def to_mesh(self):
        # Compute real LBS deformation from current armature pose!
        arm = next((m.object for m in self._obj.modifiers if m.type == "ARMATURE" and m.object is not None), None)
        coords = self._obj.data._coords
        if arm is None:
            return _MockMeshData(coords, self._obj.data._tris, {})
        vg_to_b = {g.index: g.name for g in self._obj.vertex_groups if g.name in arm.pose.bones}
        rest_inv = {bn: np.linalg.inv(arm._rest_mats[bn]) for bn in arm._rest_mats}
        pose_mats = {bn: arm.pose.bones[bn].matrix._m for bn in arm._rest_mats}
        out = np.zeros_like(coords)
        for vi in range(len(coords)):
            gmap = self._obj._groups_store.get(vi, {})
            p_h = np.append(coords[vi], 1.0)
            acc = np.zeros(3, dtype=np.float64)
            wsum = 0.0
            for gi, w in gmap.items():
                bn = vg_to_b.get(gi)
                if bn is not None and w > 0.0:
                    M = pose_mats[bn] @ rest_inv[bn]
                    acc += w * (M @ p_h)[:3]
                    wsum += w
            out[vi] = acc / wsum if wsum > 1e-8 else coords[vi]
        return _MockMeshData(out, self._obj.data._tris, {})

    def to_mesh_clear(self) -> None:
        pass


class _MockBone:
    def __init__(self, name: str, parent: "_MockBone | None", head: np.ndarray, tail: np.ndarray):
        self.name = name
        self.parent = parent
        self.head_local = _MockVec(head)
        self.tail_local = _MockVec(tail)


class _MockPoseBone:
    def __init__(self, bone: _MockBone):
        self.name = bone.name
        self.bone = bone
        self.rotation_mode = "XYZ"
        self.rotation_euler = _MockEuler((0.0, 0.0, 0.0))
        self.location = (0.0, 0.0, 0.0)
        self.scale = (1.0, 1.0, 1.0)
        self.matrix = _MockMat()


class _MockPoseBoneCollection:
    """Blender-like PoseBone collection supporting both `name in bones`, `bones[name]`, and `for pb in bones`."""

    def __init__(self, mapping: dict[str, _MockPoseBone]):
        self._map = mapping

    def __iter__(self):
        return iter(self._map.values())

    def __contains__(self, key: object) -> bool:
        return key in self._map

    def __getitem__(self, key: str) -> _MockPoseBone:
        return self._map[key]


class _MockArmObj:
    def __init__(self, bones_spec: list[tuple[str, str | None, list[float], list[float]]]):
        self.name = "Rig"
        self.type = "ARMATURE"
        self.matrix_world = _MockMat()
        by_name: dict[str, _MockBone] = {}
        bones: list[_MockBone] = []
        for nm, par, h, t in bones_spec:
            b = _MockBone(
                nm, by_name.get(par) if par else None, np.array(h, dtype=np.float64), np.array(t, dtype=np.float64)
            )
            by_name[nm] = b
            bones.append(b)
        self.data = types.SimpleNamespace(bones=bones)
        self.pose = types.SimpleNamespace(bones=_MockPoseBoneCollection({b.name: _MockPoseBone(b) for b in bones}))
        self._rest_mats: dict[str, np.ndarray] = {}
        for b in bones:
            M = np.eye(4, dtype=np.float64)
            M[:3, 3] = b.head_local._a
            self._rest_mats[b.name] = M
        self.update_pose()

    def update_pose(self) -> None:
        world: dict[str, np.ndarray] = {}
        for b in self.data.bones:
            pb = self.pose.bones[b.name]
            rot = (
                pb.rotation_euler.to_matrix3()
                if isinstance(pb.rotation_euler, _MockEuler)
                else _MockEuler(pb.rotation_euler).to_matrix3()
            )
            T_rel = np.eye(4, dtype=np.float64)
            if b.parent is None:
                T_rel[:3, 3] = b.head_local._a
                R_mat = np.eye(4, dtype=np.float64)
                R_mat[:3, :3] = rot
                world[b.name] = T_rel @ R_mat
            else:
                T_rel[:3, 3] = b.head_local._a - b.parent.head_local._a
                R_mat = np.eye(4, dtype=np.float64)
                R_mat[:3, :3] = rot
                world[b.name] = world[b.parent.name] @ T_rel @ R_mat
            pb.matrix = _MockMat(world[b.name])


class Stage4B3BlenderAndGate1Tests(unittest.TestCase):
    def setUp(self) -> None:
        if not _has_scipy():
            self.skipTest("scipy not installed")

    def _build_scene(self):
        verts, tris, bn, bp, bh, bt = _make_multicomp_rig_fixture(nx=12, ny=12, n_rigid=2)
        # Split body into two mesh objects: main torso+rigid and secondary upper patch
        n_main = 12 * 12
        m_body1 = _MockMeshObj("Body_Main", verts[:n_main], tris[tris[:, 0] < n_main])
        # Build second body mesh with secondary geodesic shell + 2 rigid buckles
        v_other = verts[n_main:]
        t_other = tris[tris[:, 0] >= n_main] - n_main
        m_body2 = _MockMeshObj("Body_Armor", v_other, t_other)

        # Prop mesh 1: already weighted to Prop_BowBone (must be preserved)
        p_bow_v = np.array(
            [[0.30, 0.25, 0.90], [0.32, 0.25, 0.90], [0.31, 0.28, 0.92], [0.31, 0.26, 0.95]], dtype=np.float64
        )
        p_bow_t = np.array([[0, 1, 2], [0, 1, 3], [1, 2, 3]], dtype=np.int64)
        m_bow = _MockMeshObj("Prop_Bow", p_bow_v, p_bow_t)
        vg_bow = m_bow.vertex_groups.new("Prop_BowBone")
        vg_bow.add([0, 1, 2, 3], 1.0, "REPLACE")

        # Prop mesh 2: unweighted quiver (must rigid-lock to nearest prop bone Prop_QuiverBone)
        p_quiv_v = np.array(
            [[-0.18, 0.15, 0.96], [-0.16, 0.15, 0.96], [-0.17, 0.18, 0.98], [-0.17, 0.16, 1.02]], dtype=np.float64
        )
        p_quiv_t = np.array([[0, 1, 2], [0, 1, 3], [1, 2, 3]], dtype=np.int64)
        m_quiv = _MockMeshObj("Prop_Quiver", p_quiv_v, p_quiv_t)

        bones_spec = [("Root", None, [0.0, 0.0, 0.0], [0.0, 0.1, 0.0])]
        for i, name in enumerate(bn):
            par = "Root" if bp[i] < 0 else bn[bp[i]]
            bones_spec.append((name, par, bh[i].tolist(), bt[i].tolist()))
        bones_spec.append(("Prop_BowBone", "Hand.L", [0.30, 0.25, 0.90], [0.30, 0.25, 1.05]))
        bones_spec.append(("Prop_QuiverBone", "Chest", [-0.18, 0.15, 0.95], [-0.18, 0.15, 1.15]))
        arm = _MockArmObj(bones_spec)
        return arm, [m_body1, m_body2], [m_bow, m_quiv]

    def _extract_weight_matrix(self, obj: _MockMeshObj, bone_names: list[str]) -> np.ndarray:
        b_map = {bn: i for i, bn in enumerate(bone_names)}
        vg_to_col = {g.index: b_map[g.name] for g in obj.vertex_groups if g.name in b_map}
        W = np.zeros((len(obj.data.vertices), len(bone_names)), dtype=np.float64)
        for vi, gmap in obj._groups_store.items():
            for gi, w in gmap.items():
                if gi in vg_to_col:
                    W[vi, vg_to_col[gi]] = w
        return W

    def test_blender_compact_binding_prop_protection_and_gate1_audit_equivalence(self):
        arm_new, body_new, props_new = self._build_scene()
        arm_ref, body_ref, props_ref = self._build_scene()

        # 1. Run new bind_geodesic_vnext_in_blender and verify dense expansion is NEVER called!
        with patch.object(
            vs,
            "expand_compact_weights_dense",
            side_effect=AssertionError("Dense expansion must not be called in Blender path"),
        ):
            rep_new = vs.bind_geodesic_vnext_in_blender(body_new + props_new, arm_new, alpha=14.0, polish_alpha=4.0)

        # 2. Bind reference scene using exact 47aa01d0 dense solver + baseline vertex group write
        deform_bones = [b for b in arm_ref.data.bones if b.name != "Root" and not vs.is_prop_bone_name(b.name)]
        bone_names = [b.name for b in deform_bones]
        b_idx = {bn: i for i, bn in enumerate(bone_names)}
        bone_parents = [b_idx[b.parent.name] if (b.parent and b.parent.name in b_idx) else -1 for b in deform_bones]
        bh = np.array([list(arm_ref.matrix_world @ b.head_local) for b in deform_bones], dtype=np.float64)
        bt = np.array([list(arm_ref.matrix_world @ b.tail_local) for b in deform_bones], dtype=np.float64)
        all_v, all_t, slices = [], [], []
        off = 0
        for obj in body_ref:
            v = obj.data._coords.copy()
            t = obj.data._tris + off
            all_v.append(v)
            all_t.append(t)
            slices.append((obj, off, off + len(v)))
            off += len(v)
        W_ref, _ = _reference_baseline_solve_arrays(
            np.vstack(all_v), np.vstack(all_t), bone_names, bone_parents, bh, bt, alpha=14.0, polish_alpha=4.0
        )
        for obj, s, e in slices:
            obj.vertex_groups.clear()
            vgs = [obj.vertex_groups.new(bn) for bn in bone_names]
            W_sl = W_ref[s:e]
            for bi in range(len(bone_names)):
                col = W_sl[:, bi]
                for vi in np.where(col > 1e-5)[0]:
                    vgs[bi].add([int(vi)], float(col[vi]), "REPLACE")
            amod = obj.modifiers.new("Armature", "ARMATURE")
            amod.object = arm_ref
        for pobj in props_ref:
            vs._preserve_or_lock_prop_mesh_weights(pobj, arm_ref)

        # Compare every body vertex weight and prop binding
        for m_n, m_r in zip(body_new, body_ref):
            Wn = self._extract_weight_matrix(m_n, bone_names)
            Wr = self._extract_weight_matrix(m_r, bone_names)
            self.assertLess(float(np.abs(Wn - Wr).max()), 1e-12)
            self.assertTrue(np.array_equal(Wn > 1e-5, Wr > 1e-5))

        self.assertEqual(rep_new["preserved_prop_meshes"]["Prop_Bow"], "preserved_rigid_weights:Prop_BowBone")
        self.assertEqual(rep_new["preserved_prop_meshes"]["Prop_Quiver"], "rigid_locked_to:Prop_QuiverBone")

        # 3. Run Gate 1 deformation audit (vnext_skinning.py:1387+) on both scenes with mock bpy/mathutils
        def _run_gate1(arm_obj, body_objs, prop_objs):
            fake_bpy = types.ModuleType("bpy")
            fake_bpy.context = types.SimpleNamespace(
                view_layer=types.SimpleNamespace(update=arm_obj.update_pose),
                evaluated_depsgraph_get=lambda: object(),
            )
            fake_mu = types.ModuleType("mathutils")
            fake_mu.Euler = _MockEuler
            fake_mu.Vector = _MockVec
            with patch.dict(sys.modules, {"bpy": fake_bpy, "mathutils": fake_mu}):
                return vs.audit_rig_deformation_gate(
                    body_objs[0],
                    arm_obj,
                    archetype="quadruped",
                    extra_body_meshes=body_objs[1:],
                    prop_meshes=prop_objs,
                )

        g1_new = _run_gate1(arm_new, body_new, props_new)
        g1_ref = _run_gate1(arm_ref, body_ref, props_ref)
        self.assertEqual(g1_new, g1_ref)
        self.assertEqual(g1_new["max_prop_drift_mm"], 0.0)

    def test_r1_real_blender_long_gate1_equivalence_if_available(self):
        import shutil
        import sysconfig

        blender_cands = [
            "/Applications/Blender 5.1.2.app/Contents/MacOS/Blender",
            "/Applications/Blender.app/Contents/MacOS/Blender",
            shutil.which("blender"),
        ]
        blender_bin = next((p for p in blender_cands if p and Path(p).is_file()), None)
        if not blender_bin:
            self.skipTest("Blender binary not available locally")

        site_pkgs = sysconfig.get_paths().get("purelib", "")
        probe = r"""
import json, sys, types
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True
worker_dir, root_dir, site_pkgs = sys.argv[-3], sys.argv[-2], sys.argv[-1]
sys.path[:0] = [worker_dir, root_dir]
if site_pkgs and site_pkgs not in sys.path:
    sys.path.append(site_pkgs)
import bpy
import vnext_skinning as cand
from tests.test_stage4_vnext_b3_skinning import _reference_baseline_solve_arrays, Stage4B3SparseSolverTests

def _no_dense(*a, **kw):
    raise RuntimeError("dense expansion must not be called in Blender binding")
cand.expand_compact_weights_dense = _no_dense

def _make_obj(name, v, t):
    m = bpy.data.meshes.new(name)
    m.from_pydata(v.tolist(), [], np.asarray(t).tolist())
    m.update()
    o = bpy.data.objects.new(name, m)
    bpy.context.collection.objects.link(o)
    return o

def _run(use_baseline: bool):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    v, t, b, p, h, tails = Stage4B3SparseSolverTests._make_tie64_fixture(5, 0.01)
    h = h.copy(); tails = tails.copy()
    h[:, 2] *= 4.0; tails[:, 2] *= 4.0
    arm = bpy.data.armatures.new("Rig")
    a = bpy.data.objects.new("Rig", arm)
    bpy.context.collection.objects.link(a)
    bpy.context.view_layer.objects.active = a
    bpy.ops.object.mode_set(mode="EDIT")
    def _bone(name, head, tail, parent=None):
        e = arm.edit_bones.new(name); e.head = head; e.tail = tail
        if parent: e.parent = arm.edit_bones[parent]
    _bone("Root", [0, 0, -0.8], [0, 0, -0.6])
    for i, nm in enumerate(b):
        _bone(nm, h[i], tails[i], "Root" if p[i] < 0 else b[p[i]])
    for j, x in enumerate([0.45, -0.45]):
        nm = ["Prop_Bow", "Prop_Quiver"][j]
        _bone(nm + "Bone", [x, 0.19, 0.1], [x, 0.19, 0.3], b[-1 - j])
    bpy.ops.object.mode_set(mode="OBJECT")
    body = [_make_obj("Torso", v, t)]
    pts = np.array([[0., 0., 0.], [.02, 0., 0.], [.01, .01, .01], [.01, .01, -.01]])
    faces = [[0, 1, 2], [0, 3, 1], [0, 2, 3], [1, 3, 2]]
    props = []
    for j, x in enumerate([0.45, -0.45]):
        nm = ["Prop_Bow", "Prop_Quiver"][j]
        o = _make_obj(nm, pts + [x, 0.19, 0.11], faces)
        if j == 0:
            o.vertex_groups.new(name=nm + "Bone").add([0, 1, 2, 3], 1.0, "REPLACE")
        props.append(o)
    bpy.context.view_layer.update()
    if use_baseline:
        deform = [bn for bn in a.data.bones if bn.name != "Root" and not cand.is_prop_bone_name(bn.name)]
        bnames = [bn.name for bn in deform]
        bidx = {bn: i for i, bn in enumerate(bnames)}
        bpar = [bidx[bn.parent.name] if (bn.parent and bn.parent.name in bidx) else -1 for bn in deform]
        bh = np.array([list(a.matrix_world @ bn.head_local) for bn in deform], dtype=np.float64)
        bt = np.array([list(a.matrix_world @ bn.tail_local) for bn in deform], dtype=np.float64)
        body[0].data.calc_loop_triangles()
        vc = np.array([list(body[0].matrix_world @ pt.co) for pt in body[0].data.vertices], dtype=np.float64)
        tc = np.array([[int(k) for k in tri.vertices] for tri in body[0].data.loop_triangles], dtype=np.int64)
        W, _ = _reference_baseline_solve_arrays(vc, tc, bnames, bpar, bh, bt)
        body[0].vertex_groups.clear()
        vgs = [body[0].vertex_groups.new(name=bn) for bn in bnames]
        for bi in range(len(bnames)):
            col = W[:, bi]
            for vi in np.where(col > 1e-5)[0]:
                vgs[bi].add([int(vi)], float(col[vi]), "REPLACE")
        amod = body[0].modifiers.new(name="Armature", type="ARMATURE")
        amod.object = a
        for po in props:
            cand._preserve_or_lock_prop_mesh_weights(po, a)
    else:
        cand.bind_geodesic_vnext_in_blender(body + props, a)
    groups = [{body[0].vertex_groups[g.group].name: float(g.weight) for g in vert.groups} for vert in body[0].data.vertices]
    gate = cand.audit_rig_deformation_gate(body[0], a, prop_meshes=props)
    return {"groups": groups, "gate": gate}

out = {"base": _run(True), "cand": _run(False)}
print("BLENDER_LONG_JSON:" + json.dumps(out))
"""
        proc = subprocess.run(
            [
                blender_bin,
                "--background",
                "--factory-startup",
                "-t",
                "2",
                "--python-exit-code",
                "1",
                "--python-expr",
                probe,
                "--",
                str(WORKER_DIR),
                str(ROOT),
                site_pkgs,
            ],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            self.fail(f"Blender long Gate 1 probe failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
        payload_line = next((ln for ln in proc.stdout.splitlines() if ln.startswith("BLENDER_LONG_JSON:")), None)
        self.assertIsNotNone(payload_line, proc.stdout)
        res = json.loads(payload_line.split("BLENDER_LONG_JSON:", 1)[1])
        base_g, cand_g = res["base"]["groups"], res["cand"]["groups"]
        max_w_diff = 0.0
        for g0, g1 in zip(base_g, cand_g):
            for k in set(g0) | set(g1):
                max_w_diff = max(max_w_diff, abs(g0.get(k, 0.0) - g1.get(k, 0.0)))
        self.assertLess(max_w_diff, 1e-6)
        self.assertEqual(res["cand"]["gate"], res["base"]["gate"])
        self.assertTrue(res["cand"]["gate"]["passed"])


# ---------------------------------------------------------------------------
# Group 4: Isolated-subprocess large-mesh peak memory & runtime gate test
# ---------------------------------------------------------------------------


class Stage4B3MemoryBenchmarkTests(unittest.TestCase):
    def setUp(self) -> None:
        if not _has_scipy():
            self.skipTest("scipy not installed")

    def test_large_mesh_memory_peak_reduction_and_runtime_budget(self):
        # 220x220 (~48.4k unique verts + 8 rigid components) x 96 bones:
        # Fast (~3-4s total across 3 isolated subprocesses) yet clearly exposes the dense NxB memory cliff.
        bench_code = r"""
import json, resource, sys, time, tracemalloc
import numpy as np

mode = sys.argv[1]
nx = int(sys.argv[2])
ny = int(sys.argv[3])
n_bones = int(sys.argv[4])

sys.path.insert(0, sys.argv[5])
sys.path.insert(0, sys.argv[6])
import vnext_skinning as vs
from tests.test_stage4_vnext_b3_skinning import _reference_baseline_solve_arrays

xs = np.linspace(-0.5, 0.5, nx, dtype=np.float64)
ys = np.linspace(-0.5, 0.5, ny, dtype=np.float64)
gx, gy = np.meshgrid(xs, ys, indexing="xy")
gz = 1.0 + 0.3 * np.sin(gx * 3.0) * np.cos(gy * 3.0)
v_main = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
i0 = (np.arange(ny - 1)[:, None] * nx + np.arange(nx - 1)[None, :]).ravel()
t_main = np.vstack([
    np.column_stack([i0, i0 + 1, i0 + nx + 1]),
    np.column_stack([i0, i0 + nx + 1, i0 + nx]),
])
verts_list = [v_main]
tris_list = [t_main]
off = len(v_main)
rng = np.random.default_rng(42)
for _ in range(8):
    cx, cy, cz = rng.uniform(-0.4, 0.4), rng.uniform(-0.4, 0.4), 1.0 + rng.uniform(-0.2, 0.2)
    pv = np.column_stack([
        cx + rng.uniform(-0.02, 0.02, 40),
        cy + rng.uniform(-0.02, 0.02, 40),
        cz + rng.uniform(-0.02, 0.02, 40),
    ])
    pt = np.column_stack([
        np.zeros(38, dtype=np.int64),
        np.arange(1, 39, dtype=np.int64),
        np.arange(2, 40, dtype=np.int64),
    ]) + off
    verts_list.append(pv)
    tris_list.append(pt)
    off += 40

verts = np.vstack(verts_list)
tris = np.vstack(tris_list)
bn, bp, bh, bt = [], [], [], []
for bi in range(n_bones):
    side = ".L" if bi % 3 == 1 else (".R" if bi % 3 == 2 else "")
    bn.append(f"Bone{bi}{side}")
    bp.append(-1 if bi == 0 else (bi - 1 if bi < 8 else bi % 8))
    x = -0.4 + 0.8 * ((bi % 8) / 7.0)
    y = -0.4 + 0.8 * ((bi // 8) / max((n_bones // 8) - 1, 1))
    bh.append([x, y, 0.85])
    bt.append([x, y + 0.05, 1.15])
bh = np.array(bh, dtype=np.float64)
bt = np.array(bt, dtype=np.float64)

tracemalloc.start()
t0 = time.perf_counter()
if mode == "baseline":
    _reference_baseline_solve_arrays(verts, tris, bn, bp, bh, bt)
elif mode == "new_arrays":
    vs.solve_intrinsic_geodesic_weights_arrays(verts, tris, bn, bp, bh, bt)
else:
    vs.solve_intrinsic_geodesic_weights_compact(verts, tris, bn, bp, bh, bt)
dt = time.perf_counter() - t0
_, peak = tracemalloc.get_traced_memory()
tracemalloc.stop()
rss_mib = None
if sys.platform.startswith("linux"):
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as _f:
            for _line in _f:
                if _line.startswith("VmHWM:"):
                    rss_mib = int(_line.split()[1]) / 1024.0
                    break
    except OSError:
        rss_mib = None
if rss_mib is None:
    rss_raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports ru_maxrss in bytes, Linux reports KiB
    rss_mib = rss_raw / (1024 * 1024) if sys.platform == "darwin" else rss_raw / 1024.0
print(json.dumps({
    "mode": mode,
    "elapsed_s": dt,
    "tracemalloc_peak_mib": peak / (1024 * 1024),
    "ru_maxrss_mib": rss_mib,
}))
"""
        results = {}
        for mode in ("baseline", "new_arrays", "new_compact"):
            proc = subprocess.run(
                [sys.executable, "-c", bench_code, mode, "220", "220", "96", str(WORKER_DIR), str(ROOT)],
                capture_output=True,
                text=True,
                check=True,
            )
            results[mode] = json.loads(proc.stdout.strip().splitlines()[-1])

        base = results["baseline"]
        arr = results["new_arrays"]
        cmp = results["new_compact"]

        rss_drop_arrays = 1.0 - (arr["ru_maxrss_mib"] / base["ru_maxrss_mib"])
        rss_drop_compact = 1.0 - (cmp["ru_maxrss_mib"] / base["ru_maxrss_mib"])
        tm_drop_arrays = 1.0 - (arr["tracemalloc_peak_mib"] / base["tracemalloc_peak_mib"])
        tm_drop_compact = 1.0 - (cmp["tracemalloc_peak_mib"] / base["tracemalloc_peak_mib"])

        self.assertGreaterEqual(rss_drop_arrays, 0.35, f"Expected >=35% RSS drop (arrays): {results}")
        self.assertGreaterEqual(rss_drop_compact, 0.45, f"Expected >=45% RSS drop (compact): {results}")
        self.assertGreaterEqual(tm_drop_arrays, 0.70, f"Expected >=70% tracemalloc drop (arrays): {results}")
        self.assertGreaterEqual(tm_drop_compact, 0.80, f"Expected >=80% tracemalloc drop (compact): {results}")
        self.assertLessEqual(arr["elapsed_s"], base["elapsed_s"] * 1.10, f"Runtime regression >10%: {results}")
        self.assertLessEqual(cmp["elapsed_s"], base["elapsed_s"] * 1.10, f"Runtime regression >10%: {results}")


if __name__ == "__main__":
    unittest.main()
