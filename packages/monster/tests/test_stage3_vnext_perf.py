"""Stage 3 B1 + B2 regression, equivalence, boundary-precision, and call-count tests.

Covers:
  - B1 (vnext_zero_train_video.py): multi-view shared chunked LBS, zero-anchor view filtering,
    chunk sizes 1/4/8, CPU vs device host-transfer attribution, memory budget clamping & OOM
    fallback down to chunk size 1, and numerical/trajectory equivalence vs per-view baseline.
  - B2 (vnext_glb_delivery.py): foreach_get batched vertex reading + reusable buffer, chunked
    float64 world transforms (row/column-major, translation, negative scale / reflection),
    varying topology reallocation safety, finally mesh release, single-pass p99/p99.9 quantiles,
    critical gate-boundary exact recomputation (G04/G05/G06 zero boundary flip), and 96-frame
    x 100k-vertex batch-read call reduction.
"""

from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "worker") not in sys.path:
    sys.path.insert(0, str(ROOT / "worker"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import vnext_glb_delivery as vgd  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers for B1 synthetic multi-view fixtures
# ---------------------------------------------------------------------------

def _build_synthetic_rig_and_proxy(n_verts_grid: int = 8):
    """Build a small quadruped DifferentiableRig and subdivided proxy mesh."""
    import vnext_motion_solver as vms
    from tests.test_vnext_engine import _build_synthetic_quadruped_rig_dict

    rig_data, pads = _build_synthetic_quadruped_rig_dict()
    rig = vms.DifferentiableRig(rig_data, pads, device="cpu")

    # Build a 2D subdivided sheet on torso + limbs so both views see distinct anchors across bones.
    xs = np.linspace(-0.28, 0.28, n_verts_grid, dtype=np.float32)
    ys = np.linspace(-0.25, 0.65, n_verts_grid, dtype=np.float32)
    verts = []
    bidx = []
    bw = []
    for yi, y in enumerate(ys):
        for xi, x in enumerate(xs):
            z = 0.72 + 0.35 * (yi / max(n_verts_grid - 1, 1)) + 0.03 * np.sin(3.0 * xi)
            verts.append([float(x), float(y), float(z)])
            if y < 0.05:
                b0, b1 = 1, 2
                w0 = 0.75
            elif y < 0.35:
                b0, b1 = 2, 3
                w0 = 0.70
            else:
                b0, b1 = 3, 2
                w0 = 0.80
            bidx.append([b0, b1, 0, 0])
            bw.append([w0, 1.0 - w0, 0.0, 0.0])

    tris = []
    for yi in range(n_verts_grid - 1):
        for xi in range(n_verts_grid - 1):
            i0 = yi * n_verts_grid + xi
            i1 = i0 + 1
            i2 = i0 + n_verts_grid
            i3 = i2 + 1
            tris.append([i0, i1, i3])
            tris.append([i0, i3, i2])

    u_verts = np.asarray(verts, dtype=np.float32)
    u_tris = np.asarray(tris, dtype=np.int32)
    u_bidx = np.asarray(bidx, dtype=np.int64)
    u_bw = np.asarray(bw, dtype=np.float32)
    return rig, u_verts, u_tris, u_bidx, u_bw


def _look_at_camera(cam_pos: np.ndarray, target: np.ndarray, width: int = 96, height: int = 96, focal: float = 110.0):
    forward = target - cam_pos
    forward = forward / np.linalg.norm(forward)
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(forward, world_up)
    right = right / np.linalg.norm(right)
    down = np.cross(forward, right)
    R_cw = np.stack([right, down, forward], axis=0)
    t_cw = -(R_cw @ cam_pos)
    K = np.array([[focal, 0.0, width / 2.0], [0.0, focal, height / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return {"K": K, "R_cw": R_cw, "t_cw": t_cw, "W": width, "H": height, "fps": 24.0}


def _baseline_recompute_flow_vis(rig, wR_m, wt_m, views, u_verts, u_tris, u_bidx, u_bw, num_frames: int, stride: int):
    """Exact pre-B1 per-view, per-frame reference loop."""
    import torch
    import vnext_zero_train_video as vz

    device = wR_m.device
    uvt = torch.tensor(u_verts, dtype=torch.float32, device=device)
    ubit = torch.tensor(u_bidx, dtype=torch.long, device=device)
    ubwt = torch.tensor(u_bw, dtype=torch.float32, device=device)
    step_r = max(1, int(stride))
    lbs_calls = 0
    rast_calls = 0
    with torch.no_grad():
        for vw in views:
            if len(vw["anchor_ids"]) == 0:
                continue
            nv = np.ones((num_frames - 1, len(vw["anchor_ids"])), dtype=np.float32)
            for t in range(0, num_frames - 1, step_r):
                pu = rig.lbs_transform(wR_m[t : t + 1], wt_m[t : t + 1], uvt, ubit, ubwt)[0].cpu().numpy()
                lbs_calls += 1
                _, _, vt, _, _ = vz.rasterize_visibility_zbuf(
                    pu, u_tris, vw["K_np"], vw["R_np"], vw["t_np"], vw["W"], vw["H"]
                )
                rast_calls += 1
                va = vt[vw["anchor_ids"]].astype(np.float32)
                for dt_i in range(step_r):
                    if t + dt_i < num_frames - 1:
                        nv[t + dt_i] = va
            vw["flow_vis"] = torch.tensor(nv, dtype=torch.float32, device=device)
    return lbs_calls, rast_calls


# ---------------------------------------------------------------------------
# Helpers for B2 synthetic mesh fixtures
# ---------------------------------------------------------------------------

class _MockVertex:
    __slots__ = ("co",)

    def __init__(self, co: np.ndarray) -> None:
        self.co = co


class _MockVertices:
    """Synthetic Blender-like vertex collection supporting foreach_get('co', buf) and indexing."""

    def __init__(self, coords: np.ndarray) -> None:
        self._coords = np.ascontiguousarray(coords, dtype=np.float64)
        self.foreach_get_count = 0

    def __len__(self) -> int:
        return int(self._coords.shape[0])

    def __getitem__(self, idx: int) -> _MockVertex:
        return _MockVertex(self._coords[idx])

    def __iter__(self):
        for i in range(len(self._coords)):
            yield _MockVertex(self._coords[i])

    def foreach_get(self, attr: str, buf: np.ndarray) -> None:
        if attr != "co":
            raise KeyError(attr)
        flat = self._coords.reshape(-1)
        if buf.size != flat.size:
            raise ValueError(f"Buffer length {buf.size} != expected {flat.size}")
        buf[:] = flat
        self.foreach_get_count += 1


class _MockMesh:
    def __init__(self, coords: np.ndarray) -> None:
        self.vertices = _MockVertices(coords)


def _ref_transform_matrix_point(M: np.ndarray, pt: np.ndarray, *, float32_sim: bool = False) -> np.ndarray:
    """Exact original-style per-vertex matrix-vector transform (optionally simulating Blender float32 mathutils)."""
    if float32_sim:
        M32 = np.asarray(M, dtype=np.float32)
        p32 = np.asarray(pt, dtype=np.float32)
        res32 = M32[:3, :3] @ p32 + M32[:3, 3]
        return res32.astype(np.float64)
    M64 = np.asarray(M, dtype=np.float64)
    p64 = np.asarray(pt, dtype=np.float64)
    out = M64[:3, :3] @ p64 + M64[:3, 3]
    if not (M64[3, 0] == 0.0 and M64[3, 1] == 0.0 and M64[3, 2] == 0.0 and M64[3, 3] == 1.0):
        w = float(M64[3, :3] @ p64 + M64[3, 3])
        out = out / w
    return out


def _reference_mesh_sequence_eval(
    body_specs: list[dict],
    prop_specs: list[dict],
    frames_data: list[dict],
    *,
    z_floor: float,
    float32_sim: bool = False,
) -> dict:
    """Exact pre-B2 per-vertex reference evaluator for parity verification."""
    peak_max = 1.0
    peak_p999 = 1.0
    peak_p99 = 1.0
    peak_bad = 0.0
    min_body_z = 1e9
    min_all_z = 1e9
    worst_p99_f = 0
    worst_bad_f = 0
    worst_floor_f = 0
    worst_floor_m = ""
    worst_stretch_m = ""
    max_prop_drift = 0.0
    worst_prop_name = ""
    prop_rest_local: dict[str, np.ndarray | None] = {p["name"]: None for p in prop_specs}
    f0_verts = fend_verts = None

    n_frames = len(frames_data)
    for f, fdata in enumerate(frames_data):
        frame_ratios = []
        frame_body_verts = []
        frame_max_r = 1.0
        frame_max_m = ""
        for spec, b_eval in zip(body_specs, fdata["bodies"]):
            coords = b_eval["coords"]
            M = b_eval["matrix_world"]
            pv = np.array([_ref_transform_matrix_point(M, coords[i], float32_sim=float32_sim) for i in range(len(coords))], dtype=np.float64) if len(coords) else np.zeros((0, 3), dtype=np.float64)
            frame_body_verts.append(pv)
            if len(pv):
                mz = float(pv[:, 2].min())
                if mz < min_body_z:
                    min_body_z = mz
                    worst_floor_f = f
                    worst_floor_m = spec["name"]
                if mz < min_all_z:
                    min_all_z = mz
            ve = spec["valid_edges"]
            if len(ve) and len(pv):
                in_b = (ve[:, 0] < len(pv)) & (ve[:, 1] < len(pv))
                e = ve[in_b]
                if len(e):
                    rlen = spec["ref_valid_rest_len"][in_b] if "ref_valid_rest_len" in spec else spec["valid_rest_len"][in_b]
                    plen = np.linalg.norm(pv[e[:, 0]] - pv[e[:, 1]], axis=1)
                    rat = plen / rlen
                    frame_ratios.append(rat)
                    mr = float(rat.max())
                    if mr > frame_max_r:
                        frame_max_r = mr
                        frame_max_m = spec["name"]

        if frame_ratios:
            all_r = np.concatenate(frame_ratios)
            f_max = float(all_r.max())
            f_p999 = float(np.percentile(all_r, 99.9))
            f_p99 = float(np.percentile(all_r, 99.0))
            f_bad = float(np.mean((all_r > 1.8) | (all_r < 0.45)))
            if f_max > peak_max:
                peak_max = f_max
                worst_stretch_m = frame_max_m
            peak_p999 = max(peak_p999, f_p999)
            if f_p99 > peak_p99:
                peak_p99 = f_p99
                worst_p99_f = f
            if f_bad > peak_bad:
                peak_bad = f_bad
                worst_bad_f = f

        bmats = fdata["bmats"]
        for pspec, p_eval in zip(prop_specs, fdata["props"]):
            coords = p_eval["coords"]
            M = p_eval["matrix_world"]
            pv = np.array([_ref_transform_matrix_point(M, coords[i], float32_sim=float32_sim) for i in range(len(coords))], dtype=np.float64) if len(coords) else np.zeros((0, 3), dtype=np.float64)
            if len(pv):
                min_all_z = min(min_all_z, float(pv[:, 2].min()))
            bn = pspec["anchor_bone"]
            if bn and bn in bmats and len(pv) and not pspec["is_flexible"]:
                bm_inv = np.linalg.inv(bmats[bn])
                s_idx = pspec["sample_idx"]
                s_idx = s_idx[s_idx < len(pv)]
                if len(s_idx):
                    pts_sub = pv[s_idx]
                    local_pts = np.array([_ref_transform_matrix_point(bm_inv, pt, float32_sim=float32_sim) for pt in pts_sub], dtype=np.float64)
                    if prop_rest_local[pspec["name"]] is None:
                        prop_rest_local[pspec["name"]] = local_pts
                    else:
                        n_c = min(len(local_pts), len(prop_rest_local[pspec["name"]]))
                        drift = float(np.linalg.norm(local_pts[:n_c] - prop_rest_local[pspec["name"]][:n_c], axis=1).max() * 1000.0)
                        if drift > max_prop_drift:
                            max_prop_drift = drift
                            worst_prop_name = pspec["name"]

        if f == 0:
            f0_verts = np.vstack(frame_body_verts) if frame_body_verts else np.zeros((0, 3))
        if f == n_frames - 1:
            fend_verts = np.vstack(frame_body_verts) if frame_body_verts else np.zeros((0, 3))

    return {
        "peak_max_stretch": peak_max,
        "peak_p999_stretch": peak_p999,
        "peak_p99_stretch": peak_p99,
        "peak_bad_edge": peak_bad,
        "min_body_z_all": min_body_z if min_body_z < 1e8 else z_floor,
        "min_all_z_all": min_all_z if min_all_z < 1e8 else z_floor,
        "worst_p99_frame": worst_p99_f,
        "worst_bad_edge_frame": worst_bad_f,
        "worst_floor_frame": worst_floor_f,
        "worst_floor_mesh": worst_floor_m,
        "worst_stretch_mesh": worst_stretch_m,
        "max_prop_drift_mm": max_prop_drift,
        "worst_prop_name": worst_prop_name,
        "body_verts_f0": f0_verts,
        "body_verts_fend": fend_verts,
    }


# ---------------------------------------------------------------------------
# B1 Tests
# ---------------------------------------------------------------------------

class Stage3B1SharedLbsTests(unittest.TestCase):
    def _require_b1_deps(self):
        try:
            import cv2  # noqa: F401
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("cv2/torch not installed")

    def _make_dual_views_96f(self, rig, u_verts, u_tris, u_bidx, u_bw, *, include_empty_view: bool = False):
        import torch
        import vnext_zero_train_video as vz

        T = 96
        t_axis = torch.linspace(0.0, 2.0 * np.pi, T, dtype=torch.float32)
        rp = torch.zeros((T, 3), dtype=torch.float32)
        rp[:, 0] = 0.04 * torch.sin(t_axis)
        rp[:, 1] = 0.06 * torch.sin(0.5 * t_axis)
        jo = torch.zeros((T, rig.n_bones, 3), dtype=torch.float32)
        jo[:, 1, 2] = 0.25 * torch.sin(t_axis)
        jo[:, 2, 0] = 0.18 * torch.cos(t_axis)
        jo[:, 3, 1] = 0.22 * torch.sin(2.0 * t_axis)
        with torch.no_grad():
            wR, wt, _ = rig.fk(rp, jo)

        cam0 = _look_at_camera(np.array([1.8, -2.1, 1.35]), np.array([0.0, 0.2, 0.85]))
        cam1 = _look_at_camera(np.array([-1.9, -1.9, 1.25]), np.array([0.0, 0.2, 0.85]))

        views = []
        for cam in (cam0, cam1):
            _, _, vis0, _, _ = vz.rasterize_visibility_zbuf(
                u_verts, u_tris, cam["K"], cam["R_cw"], cam["t_cw"], cam["W"], cam["H"]
            )
            anchor_ids = np.where(vis0)[0][::2].astype(np.int64)
            self.assertGreater(len(anchor_ids), 0)
            views.append({
                "K_np": cam["K"],
                "R_np": cam["R_cw"],
                "t_np": cam["t_cw"],
                "W": cam["W"],
                "H": cam["H"],
                "T": T,
                "anchor_ids": anchor_ids,
                "flow_vis": torch.ones((T - 1, len(anchor_ids)), dtype=torch.float32),
            })

        if include_empty_view:
            views.append({
                "K_np": cam0["K"],
                "R_np": cam0["R_cw"],
                "t_np": cam0["t_cw"],
                "W": cam0["W"],
                "H": cam0["H"],
                "T": T,
                "anchor_ids": np.zeros((0,), dtype=np.int64),
                "flow_vis": torch.ones((T - 1, 0), dtype=torch.float32),
            })

        return T, wR, wt, views

    def test_96f_dual_view_call_counts_and_chunk_equivalence(self):
        self._require_b1_deps()
        import vnext_zero_train_video as vz

        rig, u_verts, u_tris, u_bidx, u_bw = _build_synthetic_rig_and_proxy(n_verts_grid=7)
        T, wR, wt, base_views = self._make_dual_views_96f(rig, u_verts, u_tris, u_bidx, u_bw)

        # Reference pre-B1 per-view per-frame baseline: 48 LBS calls, 48 rasterize calls
        ref_views = copy.deepcopy(base_views)
        ref_lbs, ref_rast = _baseline_recompute_flow_vis(
            rig, wR, wt, ref_views, u_verts, u_tris, u_bidx, u_bw, num_frames=T, stride=4
        )
        self.assertEqual(ref_lbs, 48)
        self.assertEqual(ref_rast, 48)

        for chunk_sz, expected_batches in ((8, 3), (4, 6), (1, 24)):
            test_views = copy.deepcopy(base_views)
            real_lbs = rig.lbs_transform
            lbs_invocations = 0
            frames_passed = 0

            def _counting_lbs(*args, **kwargs):
                nonlocal lbs_invocations, frames_passed
                lbs_invocations += 1
                frames_passed += int(args[0].shape[0])
                return real_lbs(*args, **kwargs)

            with patch.object(rig, "lbs_transform", side_effect=_counting_lbs):
                stats = vz.recompute_multiview_flow_visibility(
                    rig,
                    wR,
                    wt,
                    test_views,
                    u_verts,
                    u_tris,
                    u_bidx,
                    u_bw,
                    num_frames=T,
                    rerasterize_stride=4,
                    lbs_chunk_size=chunk_sz,
                    lbs_memory_budget_mb=128.0,
                )

            self.assertEqual(lbs_invocations, expected_batches)
            self.assertEqual(frames_passed, 24)
            self.assertEqual(stats["lbs_batch_calls"], expected_batches)
            self.assertEqual(stats["lbs_frames_evaluated"], 24)
            self.assertEqual(stats["host_conversions"], expected_batches)
            self.assertEqual(stats["rasterize_calls"], 48)
            self.assertEqual(stats["effective_views"], 2)
            self.assertEqual(stats["skipped_zero_anchor_views"], 0)
            self.assertEqual(stats["device_type"], "cpu")
            self.assertEqual(stats["host_transfer_mode"], "cpu_array_view")

            for rv, tv in zip(ref_views, test_views):
                diff = (rv["flow_vis"] - tv["flow_vis"]).abs().max().item()
                self.assertEqual(diff, 0.0, f"flow_vis mismatch for chunk_size={chunk_sz}")

    def test_single_view_and_zero_anchor_view_filtering(self):
        self._require_b1_deps()
        import vnext_zero_train_video as vz

        rig, u_verts, u_tris, u_bidx, u_bw = _build_synthetic_rig_and_proxy(n_verts_grid=6)
        T, wR, wt, views_with_empty = self._make_dual_views_96f(
            rig, u_verts, u_tris, u_bidx, u_bw, include_empty_view=True
        )

        # Single active view
        single_views = [copy.deepcopy(views_with_empty[0])]
        stats_single = vz.recompute_multiview_flow_visibility(
            rig, wR, wt, single_views, u_verts, u_tris, u_bidx, u_bw, num_frames=T, rerasterize_stride=4, lbs_chunk_size=8
        )
        self.assertEqual(stats_single["effective_views"], 1)
        self.assertEqual(stats_single["lbs_batch_calls"], 3)
        self.assertEqual(stats_single["lbs_frames_evaluated"], 24)
        self.assertEqual(stats_single["rasterize_calls"], 24)

        # 2 active views + 1 zero-anchor view: skipped_zero_anchor_views == 1, rasterize still 48
        mixed_views = copy.deepcopy(views_with_empty)
        stats_mixed = vz.recompute_multiview_flow_visibility(
            rig, wR, wt, mixed_views, u_verts, u_tris, u_bidx, u_bw, num_frames=T, rerasterize_stride=4, lbs_chunk_size=8
        )
        self.assertEqual(stats_mixed["effective_views"], 2)
        self.assertEqual(stats_mixed["skipped_zero_anchor_views"], 1)
        self.assertEqual(stats_mixed["lbs_batch_calls"], 3)
        self.assertEqual(stats_mixed["rasterize_calls"], 48)
        self.assertEqual(tuple(mixed_views[2]["flow_vis"].shape), (T - 1, 0))

        # Only zero-anchor views: 0 LBS calls and 0 rasterize calls!
        empty_only = [copy.deepcopy(views_with_empty[2])]
        with patch.object(rig, "lbs_transform", side_effect=AssertionError("LBS should not be called")):
            stats_empty = vz.recompute_multiview_flow_visibility(
                rig, wR, wt, empty_only, u_verts, u_tris, u_bidx, u_bw, num_frames=T, rerasterize_stride=4
            )
        self.assertEqual(stats_empty["effective_views"], 0)
        self.assertEqual(stats_empty["skipped_zero_anchor_views"], 1)
        self.assertEqual(stats_empty["lbs_batch_calls"], 0)
        self.assertEqual(stats_empty["rasterize_calls"], 0)

    def test_memory_budget_clamping_oom_fallback_and_device_attribution(self):
        self._require_b1_deps()
        import vnext_zero_train_video as vz

        # Verify CPU vs non-CPU attribution & budget calculation
        c_cpu, info_cpu = vz.resolve_lbs_chunk_size(
            8, 24, n_verts=100_000, n_influences=4, n_bones=64, memory_budget_mb=128.0, device_type="cpu"
        )
        c_gpu, info_gpu = vz.resolve_lbs_chunk_size(
            8, 24, n_verts=100_000, n_influences=4, n_bones=64, memory_budget_mb=128.0, device_type="cuda"
        )
        self.assertEqual(info_cpu["host_transfer_mode"], "cpu_array_view")
        self.assertEqual(info_gpu["host_transfer_mode"], "device_to_host_copy")
        self.assertGreater(info_gpu["estimated_per_frame_bytes"], info_cpu["estimated_per_frame_bytes"])
        self.assertTrue(info_cpu["memory_budget_clamped"])
        self.assertLess(c_cpu, 8)
        self.assertGreaterEqual(c_cpu, 1)
        self.assertGreaterEqual(c_gpu, 1)

        # Tiny budget forces effective chunk size == 1
        rig, u_verts, u_tris, u_bidx, u_bw = _build_synthetic_rig_and_proxy(n_verts_grid=6)
        T, wR, wt, base_views = self._make_dual_views_96f(rig, u_verts, u_tris, u_bidx, u_bw)
        ref_views = copy.deepcopy(base_views)
        vz.recompute_multiview_flow_visibility(
            rig, wR, wt, ref_views, u_verts, u_tris, u_bidx, u_bw, num_frames=T, rerasterize_stride=4, lbs_chunk_size=8
        )

        clamped_views = copy.deepcopy(base_views)
        stats_clamped = vz.recompute_multiview_flow_visibility(
            rig,
            wR,
            wt,
            clamped_views,
            u_verts,
            u_tris,
            u_bidx,
            u_bw,
            num_frames=T,
            rerasterize_stride=4,
            lbs_chunk_size=8,
            lbs_memory_budget_mb=0.001,
        )
        self.assertEqual(stats_clamped["effective_lbs_chunk_size"], 1)
        self.assertTrue(stats_clamped["memory_budget_clamped"])
        self.assertEqual(stats_clamped["lbs_batch_calls"], 24)
        for rv, cv in zip(ref_views, clamped_views):
            self.assertEqual((rv["flow_vis"] - cv["flow_vis"]).abs().max().item(), 0.0)

        # Simulated OOM inside lbs_transform when chunk > 2 halves chunk size gracefully
        oom_views = copy.deepcopy(base_views)
        real_lbs = rig.lbs_transform

        def _oom_on_large_chunk(wR_s, wt_s, *args, **kwargs):
            if int(wR_s.shape[0]) > 2:
                raise RuntimeError("Simulated out of memory for chunk > 2")
            return real_lbs(wR_s, wt_s, *args, **kwargs)

        with patch.object(rig, "lbs_transform", side_effect=_oom_on_large_chunk):
            stats_oom = vz.recompute_multiview_flow_visibility(
                rig, wR, wt, oom_views, u_verts, u_tris, u_bidx, u_bw, num_frames=T, rerasterize_stride=4, lbs_chunk_size=8
            )
        self.assertEqual(stats_oom["oom_fallbacks"], 2)  # 8 -> 4 -> 2
        self.assertEqual(stats_oom["effective_lbs_chunk_size"], 2)
        self.assertEqual(stats_oom["lbs_batch_calls"], 12)
        self.assertEqual(stats_oom["lbs_frames_evaluated"], 24)
        for rv, ov in zip(ref_views, oom_views):
            self.assertEqual((rv["flow_vis"] - ov["flow_vis"]).abs().max().item(), 0.0)

    def test_end_to_end_multiview_solver_trajectory_and_iou_equivalence(self):
        self._require_b1_deps()
        import torch
        import vnext_motion_solver as vms
        import vnext_zero_train_video as vz

        rig, u_verts, u_tris, u_bidx, u_bw = _build_synthetic_rig_and_proxy(n_verts_grid=6)
        T = 12
        cam0 = _look_at_camera(np.array([1.7, -2.1, 1.3]), np.array([0.0, 0.2, 0.85]), width=72, height=72, focal=95.0)
        cam1 = _look_at_camera(np.array([-1.7, -2.0, 1.25]), np.array([0.0, 0.2, 0.85]), width=72, height=72, focal=95.0)

        # Render synthetic multi-view frames from a known ground-truth motion
        t_axis = torch.linspace(0.0, 1.2, T, dtype=torch.float32)
        gt_rp = torch.zeros((T, 3), dtype=torch.float32)
        gt_rp[:, 0] = 0.03 * torch.sin(t_axis)
        gt_jo = torch.zeros((T, rig.n_bones, 3), dtype=torch.float32)
        gt_jo[:, 2, 2] = 0.14 * torch.sin(t_axis)
        with torch.no_grad():
            gt_wR, gt_wt, _ = rig.fk(gt_rp, gt_jo)
            gt_verts = rig.lbs_transform(
                gt_wR,
                gt_wt,
                torch.tensor(u_verts, dtype=torch.float32),
                torch.tensor(u_bidx, dtype=torch.long),
                torch.tensor(u_bw, dtype=torch.float32),
            ).numpy()

        view_specs = []
        for cam in (cam0, cam1):
            frames = []
            for t in range(T):
                mask, _, _, _, _ = vz.rasterize_visibility_zbuf(
                    gt_verts[t], u_tris, cam["K"], cam["R_cw"], cam["t_cw"], cam["W"], cam["H"]
                )
                img = np.full((cam["H"], cam["W"], 3), 225, dtype=np.uint8)
                img[mask > 0] = (55, 85, 145)
                frames.append(img)
            view_specs.append({
                "camera": {"K": cam["K"].tolist(), "R_cw": cam["R_cw"].tolist(), "t_cw": cam["t_cw"].tolist(), "fps": 24.0},
                "frames": frames,
            })

        proxy = {"u_verts": u_verts, "u_tris": u_tris, "u_bidx": u_bidx, "u_bw": u_bw}

        # Solve with chunk_size=1 (single-frame equivalence baseline) vs chunk_size=4 and chunk_size=8
        torch.manual_seed(0)
        rp1, jo1, rep1 = vz.solve_zero_train_video_to_motion(
            rig, proxy, view_specs, stage1_adam_steps=8, stage2_adam_steps=6, lbfgs_steps=0, rerasterize_stride=2, lbs_chunk_size=1
        )
        torch.manual_seed(0)
        rp4, jo4, rep4 = vz.solve_zero_train_video_to_motion(
            rig, proxy, view_specs, stage1_adam_steps=8, stage2_adam_steps=6, lbfgs_steps=0, rerasterize_stride=2, lbs_chunk_size=4
        )
        torch.manual_seed(0)
        rp8, jo8, rep8 = vz.solve_zero_train_video_to_motion(
            rig, proxy, view_specs, stage1_adam_steps=8, stage2_adam_steps=6, lbfgs_steps=0, rerasterize_stride=2, lbs_chunk_size=8
        )

        # T=12 -> T-1=11 -> stride=2 -> 6 sampled frames
        self.assertEqual(rep1["rerasterize_stats"]["lbs_batch_calls"], 6)
        self.assertEqual(rep4["rerasterize_stats"]["lbs_batch_calls"], 2)
        self.assertEqual(rep8["rerasterize_stats"]["lbs_batch_calls"], 1)
        self.assertEqual(rep8["rerasterize_stats"]["rasterize_calls"], 12)

        for label, rp_k, jo_k, rep_k in (("chunk4", rp4, jo4, rep4), ("chunk8", rp8, jo8, rep8)):
            self.assertLessEqual(float((rp1 - rp_k).abs().max()), 1e-5, f"root diff {label}")
            self.assertLessEqual(float((jo1 - jo_k).abs().max()), 1e-5, f"omega diff {label}")
            self.assertAlmostEqual(rep1["mean_silhouette_iou_view0"], rep_k["mean_silhouette_iou_view0"], places=4)
            self.assertEqual(rep1["inferred_stance_samples"], rep_k["inferred_stance_samples"])

        m1 = vms.compute_motion_metrics(rig, rp1, jo1, is_loop=False)
        m8 = vms.compute_motion_metrics(rig, rp8, jo8, is_loop=False)
        self.assertAlmostEqual(m1["max_self_collision_mm"], m8["max_self_collision_mm"], places=4)
        self.assertAlmostEqual(m1["max_anat_limit_viol_deg"], m8["max_anat_limit_viol_deg"], places=4)
        self.assertAlmostEqual(m1["max_floor_pen_mm"], m8["max_floor_pen_mm"], places=4)


# ---------------------------------------------------------------------------
# B2 Tests
# ---------------------------------------------------------------------------

class Stage3B2BatchedGlbMetricsTests(unittest.TestCase):
    def test_transform_world_chunked_row_col_neg_scale_and_projective(self):
        rng = np.random.default_rng(2026)
        pts = rng.normal(0.0, 2.5, size=(1500, 3)).astype(np.float64)

        # Affine matrix with rotation + non-uniform negative scale (mirror reflection, det < 0) + translation
        ang = 0.73
        R = np.array([
            [np.cos(ang), -np.sin(ang), 0.2],
            [np.sin(ang), np.cos(ang), -0.15],
            [-0.1, 0.25, 1.0],
        ], dtype=np.float64)
        S_neg = np.diag([-1.4, 0.85, 1.2])
        M = np.eye(4, dtype=np.float64)
        M[:3, :3] = R @ S_neg
        M[:3, 3] = np.array([1.25, -3.5, 0.75], dtype=np.float64)
        self.assertLess(float(np.linalg.det(M[:3, :3])), 0.0)

        ref = np.array([_ref_transform_matrix_point(M, p) for p in pts], dtype=np.float64)
        got_row = vgd.transform_vertices_world_chunked(pts, M, chunk_size=257, matrix_order="row_major")
        got_col = vgd.transform_vertices_world_chunked(pts, M.T, chunk_size=257, matrix_order="column_major")
        self.assertLessEqual(float(np.max(np.abs(got_row - ref))), 1e-12)
        self.assertLessEqual(float(np.max(np.abs(got_col - ref))), 1e-12)

        # Non-affine projective bottom row
        M_proj = M.copy()
        M_proj[3, :] = [0.02, -0.01, 0.015, 1.5]
        ref_proj = np.array([_ref_transform_matrix_point(M_proj, p) for p in pts], dtype=np.float64)
        got_proj = vgd.transform_vertices_world_chunked(pts, M_proj, chunk_size=311)
        self.assertLessEqual(float(np.max(np.abs(got_proj - ref_proj))), 1e-12)

        # Empty input safety
        empty = vgd.transform_vertices_world_chunked(np.zeros((0, 3), dtype=np.float64), M)
        self.assertEqual(empty.shape, (0, 3))

    def test_single_pass_quantile_matches_separate_percentiles(self):
        rng = np.random.default_rng(19)
        r1 = rng.lognormal(0.0, 0.22, size=50_000)
        r2 = rng.lognormal(0.05, 0.18, size=30_000)
        all_r = np.concatenate([r1, r2])

        summary = vgd.summarize_frame_edge_ratios([r1, r2])
        self.assertIsNotNone(summary)
        self.assertEqual(summary["max"], float(all_r.max()))
        self.assertEqual(summary["p99"], float(np.percentile(all_r, 99.0)))
        self.assertEqual(summary["p999"], float(np.percentile(all_r, 99.9)))
        self.assertEqual(summary["bad_edge_ratio"], float(np.mean((all_r > 1.8) | (all_r < 0.45))))

    def test_multi_mesh_neg_scale_varying_topology_and_finally_release(self):
        rng = np.random.default_rng(99)

        # Body 0: 400 verts, varying topology on frame 2 (shrinks to 300) and frame 3 (grows to 700)
        rest_b0 = rng.uniform(-0.4, 0.4, size=(400, 3))
        rest_b0[:, 2] += 0.6
        edges_b0 = np.stack([np.arange(0, 399), np.arange(1, 400)], axis=1).astype(np.int64)
        # Body 1: 250 verts with negative-scale world matrix
        rest_b1 = rng.uniform(-0.3, 0.3, size=(250, 3))
        rest_b1[:, 2] += 0.8
        edges_b1 = np.stack([np.arange(0, 249), np.arange(1, 250)], axis=1).astype(np.int64)

        M_b0_rest = np.eye(4, dtype=np.float64)
        M_b1_rest = np.eye(4, dtype=np.float64)
        M_b1_rest[0, 0] = -1.0  # mirror reflection along X

        rv0 = vgd.transform_vertices_world_chunked(rest_b0, M_b0_rest)
        rv1 = vgd.transform_vertices_world_chunked(rest_b1, M_b1_rest)
        rlen0 = np.linalg.norm(rv0[edges_b0[:, 0]] - rv0[edges_b0[:, 1]], axis=1)
        rlen1 = np.linalg.norm(rv1[edges_b1[:, 0]] - rv1[edges_b1[:, 1]], axis=1)

        body_specs = [
            {"name": "Body_Torso", "valid_edges": edges_b0[rlen0 > 1e-6], "valid_rest_len": rlen0[rlen0 > 1e-6]},
            {"name": "Body_MirrorLimb", "valid_edges": edges_b1[rlen1 > 1e-6], "valid_rest_len": rlen1[rlen1 > 1e-6]},
        ]

        # Rigid prop anchored to Hand.R
        prop_local_rest = rng.uniform(-0.1, 0.1, size=(120, 3))
        prop_specs = [{
            "name": "Prop_Sword",
            "anchor_bone": "Hand.R",
            "is_flexible": False,
            "sample_idx": np.arange(0, 120, 2, dtype=np.int64),
            "rest_local_pts": None,
        }]

        # Build 6 frames including varying vertex counts & deliberate prop drift on frame 4 & floor dip on frame 5
        frames_data = []
        for f in range(6):
            M0 = np.eye(4, dtype=np.float64)
            M0[:3, 3] = [0.05 * f, 0.0, -0.002 * f]
            M1 = np.eye(4, dtype=np.float64)
            M1[0, 0] = -1.0
            M1[:3, 3] = [-0.02 * f, 0.03 * f, 0.0]

            c0 = rest_b0.copy()
            c0[:, 0] *= 1.0 + 0.04 * np.sin(f + 0.5)
            if f == 2:
                c0 = c0[:300]  # topology shrinks -> edges >= 300 safely filtered
            elif f == 3:
                extra = rng.uniform(-0.2, 0.2, size=(300, 3))
                extra[:, 2] += 1.0
                c0 = np.vstack([c0, extra])  # topology grows -> safe buffer reallocation
            if f == 5:
                c0[10, 2] = -0.0022  # worst floor frame

            c1 = rest_b1.copy()
            if f == 4:
                c1[:, 1] *= 1.25  # stretch spike

            # Bone matrix for Hand.R moving over time
            bm_hand = np.eye(4, dtype=np.float64)
            ang = 0.2 * f
            bm_hand[:2, :2] = [[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]]
            bm_hand[:3, 3] = [0.3 + 0.04 * f, 0.1, 0.9]
            prop_world = vgd.transform_vertices_world_chunked(prop_local_rest, bm_hand)
            if f == 4:
                prop_world[:, 0] += 0.0032  # 3.2 mm drift on frame 4

            frames_data.append({
                "bodies": [
                    {"coords": c0, "matrix_world": M0},
                    {"coords": c1, "matrix_world": M1},
                ],
                "props": [{"coords": prop_world, "matrix_world": np.eye(4, dtype=np.float64)}],
                "bmats": {"Hand.R": bm_hand},
            })

        z_floor = 0.0
        ref = _reference_mesh_sequence_eval(body_specs, prop_specs, frames_data, z_floor=z_floor)

        releases = 0
        scratch = vgd.VertexTransformBuffer()

        def _frame_eval(f: int):
            nonlocal releases
            fdata = frames_data[f]

            def _make_handle(item):
                def _rel():
                    nonlocal releases
                    releases += 1
                return {
                    "acquire_mesh": lambda it=item: _MockMesh(it["coords"]),
                    "release_mesh": _rel,
                    "matrix_world": item["matrix_world"],
                }

            return (
                [_make_handle(b) for b in fdata["bodies"]],
                [_make_handle(p) for p in fdata["props"]],
                fdata["bmats"],
            )

        got = vgd.evaluate_mesh_sequence_core(
            body_specs,
            copy.deepcopy(prop_specs),
            _frame_eval,
            expected_frames=len(frames_data),
            z_floor=z_floor,
            scratch=scratch,
        )

        # Every evaluated mesh released (6 frames * (2 bodies + 1 prop) = 18)
        self.assertEqual(releases, 18)
        self.assertEqual(got["foreach_get_calls"], 18)
        # Buffer allocated for 400 verts on frame 0, then grew once to 700 verts on frame 3 (shrinks reuse slice!)
        self.assertEqual(scratch.co_allocations, 2)
        self.assertEqual(scratch.world_allocations, 2)

        # 100% numerical parity with reference
        for key in (
            "peak_max_stretch",
            "peak_p999_stretch",
            "peak_p99_stretch",
            "peak_bad_edge",
            "min_body_z_all",
            "min_all_z_all",
            "max_prop_drift_mm",
        ):
            self.assertAlmostEqual(got[key], ref[key], places=10, msg=f"mismatch on {key}")
        for key in (
            "worst_p99_frame",
            "worst_bad_edge_frame",
            "worst_floor_frame",
            "worst_floor_mesh",
            "worst_stretch_mesh",
            "worst_prop_name",
        ):
            self.assertEqual(got[key], ref[key], msg=f"mismatch on {key}")
        self.assertLessEqual(float(np.max(np.abs(got["body_verts_f0"] - ref["body_verts_f0"]))), 1e-12)
        self.assertLessEqual(float(np.max(np.abs(got["body_verts_fend"] - ref["body_verts_fend"]))), 1e-12)

        # Verify finally releases temporary mesh even if an exception occurs mid-frame
        rel_on_err = 0

        def _failing_frame_eval(f: int):
            nonlocal rel_on_err

            def _rel():
                nonlocal rel_on_err
                rel_on_err += 1

            return (
                [{
                    "acquire_mesh": lambda: _MockMesh(rest_b0),
                    "release_mesh": _rel,
                    "matrix_world": np.zeros((3, 3)),  # Invalid shape -> raises ValueError inside try
                }],
                [],
                {},
            )

        with self.assertRaises(ValueError):
            vgd.evaluate_mesh_sequence_core([body_specs[0]], [], _failing_frame_eval, expected_frames=1, z_floor=0.0)
        self.assertEqual(rel_on_err, 1)

    def test_boundary_precision_guard_zero_gate_flip_g04_g05_g06(self):
        """Adversarial float32-vs-float64 boundary test right on G04 (1.35), G05 (1.8/0.45), G06 (3.0mm/5.0mm)."""
        # Matrix with irrational rotation/translation where float32 matmul differs slightly (~1e-7) from float64
        M = np.array([
            [0.81234567, -0.58317654, 0.0, 1.1234567],
            [0.58317654, 0.81234567, 0.0, -2.7654321],
            [0.0, 0.0, 1.0, 0.33333333],
            [0.0, 0.0, 0.0, 1.0],
        ], dtype=np.float64)

        # Build 1000 disjoint edges so we can place ratios directly on 1.35 and 1.80 boundaries
        n_edges = 1000
        rest_coords = np.zeros((2 * n_edges, 3), dtype=np.float64)
        edges = np.zeros((n_edges, 2), dtype=np.int64)
        for i in range(n_edges):
            rest_coords[2 * i] = [0.001 * i, 0.1, 0.0]
            rest_coords[2 * i + 1] = [0.001 * i + 1.0, 0.1, 0.0]
            edges[i] = [2 * i, 2 * i + 1]

        rv_f64 = vgd.transform_vertices_world_chunked(rest_coords, M)
        rv_f32_ref = np.array([_ref_transform_matrix_point(M, p, float32_sim=True) for p in rest_coords], dtype=np.float64)
        rlen_f64 = np.linalg.norm(rv_f64[edges[:, 0]] - rv_f64[edges[:, 1]], axis=1)
        rlen_f32_ref = np.linalg.norm(rv_f32_ref[edges[:, 0]] - rv_f32_ref[edges[:, 1]], axis=1)

        # Deformed frame: 985 edges at 1.0, 13 edges right on 1.35000005, 2 edges right on 1.80000005,
        # and vertex 0 placed right at z = z_floor - 3.0000001 mm
        deformed = rest_coords.copy()
        for i in range(985, 998):
            deformed[2 * i + 1, 0] = rest_coords[2 * i, 0] + 1.35000005
        for i in range(998, 1000):
            deformed[2 * i + 1, 0] = rest_coords[2 * i, 0] + 1.80000005
        z_floor = 0.33333333
        deformed[0, 2] = -0.00300002  # right across 3.0 mm floor penetration boundary

        prop_coords_f0 = np.array([[0.1, 0.2, 0.5], [0.2, 0.3, 0.6]], dtype=np.float64)
        prop_coords_f1 = prop_coords_f0.copy()
        prop_coords_f1[:, 0] += 0.00500002  # right across 5.0 mm prop drift boundary

        body_specs = [{
            "name": "BoundaryBody",
            "valid_edges": edges,
            "valid_rest_len": rlen_f64,
            "ref_valid_rest_len": rlen_f32_ref,
            "ref_rest_len_fn": lambda eids: rlen_f32_ref[eids],
        }]
        prop_specs = [{
            "name": "Prop_Boundary",
            "anchor_bone": "Root",
            "is_flexible": False,
            "sample_idx": np.array([0, 1], dtype=np.int64),
            "rest_local_pts": None,
        }]
        frames_data = [
            {
                "bodies": [{"coords": rest_coords, "matrix_world": M}],
                "props": [{"coords": prop_coords_f0, "matrix_world": M}],
                "bmats": {"Root": np.eye(4, dtype=np.float64)},
            },
            {
                "bodies": [{"coords": deformed, "matrix_world": M}],
                "props": [{"coords": prop_coords_f1, "matrix_world": M}],
                "bmats": {"Root": np.eye(4, dtype=np.float64)},
            },
        ]

        ref = _reference_mesh_sequence_eval(body_specs, prop_specs, frames_data, z_floor=z_floor, float32_sim=True)

        def _ref_vertex_fn_factory(em, mw):
            vs = em.vertices
            return lambda vids: np.array(
                [_ref_transform_matrix_point(mw, vs[int(vi)].co, float32_sim=True) for vi in vids], dtype=np.float64
            )

        def _ref_local_fn_factory(em, mw, bm_inv, s_idx):
            vs = em.vertices
            pts_w = [_ref_transform_matrix_point(mw, vs[int(vi)].co, float32_sim=True) for vi in s_idx]
            return np.array([_ref_transform_matrix_point(bm_inv, pt, float32_sim=True) for pt in pts_w], dtype=np.float64)

        def _frame_eval(f: int):
            fd = frames_data[f]
            return (
                [{
                    "acquire_mesh": lambda c=fd["bodies"][0]["coords"]: _MockMesh(c),
                    "release_mesh": lambda: None,
                    "matrix_world": fd["bodies"][0]["matrix_world"],
                    "ref_vertex_fn_factory": _ref_vertex_fn_factory,
                }],
                [{
                    "acquire_mesh": lambda c=fd["props"][0]["coords"]: _MockMesh(c),
                    "release_mesh": lambda: None,
                    "matrix_world": fd["props"][0]["matrix_world"],
                    "ref_local_fn_factory": _ref_local_fn_factory,
                }],
                fd["bmats"],
            )

        got = vgd.evaluate_mesh_sequence_core(
            body_specs,
            copy.deepcopy(prop_specs),
            _frame_eval,
            expected_frames=2,
            z_floor=z_floor,
        )

        # Boundary guards must have fired for floor_z, p99_frame, and prop_drift
        self.assertGreaterEqual(got["boundary_recomputes"]["floor_z"], 1)
        self.assertGreaterEqual(got["boundary_recomputes"]["p99_frame"], 1)
        self.assertGreaterEqual(got["boundary_recomputes"]["prop_drift"], 1)

        # Exact match against float32-simulated reference -> 100% identical G04/G05/G06 conclusions!
        self.assertEqual(got["peak_p99_stretch"], ref["peak_p99_stretch"])
        self.assertEqual(got["peak_bad_edge"], ref["peak_bad_edge"])
        self.assertEqual(got["min_body_z_all"], ref["min_body_z_all"])
        self.assertEqual(got["max_prop_drift_mm"], ref["max_prop_drift_mm"])

        def _to_verify_rec(res):
            return {
                "binary_channels": {"animations_count": 1, "non_root_translation_channels": 0, "root_translation_channels": 1, "scale_channels": 0},
                "has_deformable_skin": True,
                "vertices": len(rest_coords),
                "max_influences_per_vert": 4,
                "unweighted_vertices": 0,
                "max_weight_sum_err": 0.0,
                "real_anim_p99_edge_stretch": round(res["peak_p99_stretch"], 4),
                "real_anim_bad_edge_ratio": round(res["peak_bad_edge"], 6),
                "real_mesh_max_floor_pen_mm": round(max(0.0, (z_floor - res["min_body_z_all"]) * 1000.0), 3),
                "prop_meshes_checked": ["Prop_Boundary"],
                "unanchored_prop_meshes": [],
                "max_prop_drift_mm": round(res["max_prop_drift_mm"], 3),
            }

        g_ref = vgd.evaluate_10_production_gates(_to_verify_rec(ref), is_loop=False)
        g_got = vgd.evaluate_10_production_gates(_to_verify_rec(got), is_loop=False)
        self.assertEqual(g_got["gates"], g_ref["gates"])

    def test_96f_100k_verts_reduces_python_calls_to_96_batch_reads(self):
        """Verify 96 frames x 100,000-vertex body invokes exactly 96 foreach_get calls with single buffer alloc."""
        n_verts = 100_000
        n_frames = 96
        coords = np.zeros((n_verts, 3), dtype=np.float64)
        coords[:, 0] = np.linspace(0.0, 1.0, n_verts)
        coords[:, 2] = 0.5
        mock_mesh = _MockMesh(coords)
        M = np.eye(4, dtype=np.float64)
        M[:3, 3] = [0.1, -0.2, 0.3]

        body_specs = [{
            "name": "Body_100k",
            "valid_edges": np.zeros((0, 2), dtype=np.int64),
            "valid_rest_len": np.zeros((0,), dtype=np.float64),
        }]
        scratch = vgd.VertexTransformBuffer()

        def _frame_eval(f: int):
            return (
                [{
                    "acquire_mesh": lambda: mock_mesh,
                    "release_mesh": lambda: None,
                    "matrix_world": M,
                }],
                [],
                {},
            )

        res = vgd.evaluate_mesh_sequence_core(
            body_specs,
            [],
            _frame_eval,
            expected_frames=n_frames,
            z_floor=0.0,
            scratch=scratch,
        )
        # 9,600,000 per-vertex Python multiplications -> strictly 96 batch foreach_get reads!
        self.assertEqual(res["foreach_get_calls"], 96)
        self.assertEqual(mock_mesh.vertices.foreach_get_count, 96)
        self.assertEqual(scratch.co_allocations, 1)
        self.assertEqual(scratch.world_allocations, 1)
        self.assertAlmostEqual(res["min_body_z_all"], 0.8, places=10)


if __name__ == "__main__":
    unittest.main()
