#!/usr/bin/env python3
"""dinov2_pose_trainer.py — Partially fine-tuned DINOv2 + Deconv Heatmap Probe, Epipolar Gate & 3D Triangulator.

Implements:
  1. [Stage 3] Partially fine-tuned Meta DINOv2 (`dinov2_vitb14_reg`) + 3-Layer Deconv Keypoint Heatmap Head
               with Differentiable Spatial-to-Numerical Transform (2D DSNT Soft-Argmax) and
               synthetic video degradation (color jitter, compression, Gaussian blur) to bridge
               the Sim-to-Video domain gap on 3,000 synthetic dual-view renders.
  2. [Stage 4] Bone-by-Bone Studio Exam Evaluator (computes both Directional MPJRE and Child-Plane
               Full SO(3) Geodesic Error against `exam_gt.json` before unlocking video generation).
  3. [Stage 5] Cross-View Epipolar Consistency Gate (`|v_F(t) - v_S(t)| < 18px` & `corr(v_F, v_S) > 0.82`)
               to automatically reject split-screen desynchronized MiniMax H3 video generations.
  4. [Stage 6] Dual-Orthographic Ray Triangulation + Squared-Confidence Side-Occlusion Weighting +
               Top-Down Hierarchical Rigid Bone-Length Projection (`||P_tail(t) - P_head(t)|| = L_b`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
from types import MethodType
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
from bone_taxonomy import (
    BONE_TAXONOMY_SCHEMA,
    _build_default_rest_rot_matrix,
    apply_joint_limits_profile,
    classify_rig_bones,
    clean_uv_short_gaps_hampel,
    compute_stratified_motion_metrics,
    reconstruct_frames_with_kind_solvers,
    resolve_joint_limits_profile_from_paths,
    short_gap_fill_1d_or_nd,
    whittaker_smooth_trajectory,
)
from pose_features import (
    DATASET_SCHEMA,
    FEATURE_VERSION,
    decode_mode,
    dense_surface_enabled,
    dinov2_panel_padding,
    features_enabled,
    fuse_depth_visibility,
    match_dense_surface_correspondences,
    pipeline_feature_flags,
    rig_contract_v3_enabled,
    solver_mode,
    validate_enhanced_dataset,
    video_domain_degrade,
)
from pose_finetuning import TrainingConfig, configure_backbone, load_probe_weights, split_pose_indices
from task_progress import (
    PROGRESS_SCHEMA_VERSION,
)
from task_progress import (
    dedupe_paths_preserve_order as _dedupe_paths_preserve_order,
)
from task_progress import (
    format_eta as _format_eta,
)
from task_progress import (
    sample_gpu_telemetry as _sample_gpu_telemetry,
)
from task_progress import (
    write_progress_files as _write_progress_files,
)

try:
    from PIL import Image, ImageEnhance, ImageFilter
except ImportError:
    Image = ImageEnhance = ImageFilter = Any  # type: ignore

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset

    HAS_TORCH = True
except ImportError:
    torch = nn = F = DataLoader = Dataset = Any  # type: ignore
    HAS_TORCH = False


def require_torch() -> None:
    if not HAS_TORCH:
        raise RuntimeError("PyTorch (`torch`) is required for DINOv2 probe training and GPU inference on Colab G4.")


def configure_torch_gpu_acceleration() -> None:
    """Enables CUDA TF32 Tensor Core matmul/convolutions and cuDNN kernel autotuning."""
    if not HAS_TORCH or not torch.cuda.is_available():
        return
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high")
    except Exception:
        pass


def enable_backbone_sdpa_attention(backbone: Any) -> int:
    """Binds PyTorch fused `F.scaled_dot_product_attention` (FlashAttention / cuDNN SDPA) onto
    DINOv2 VisionTransformer attention blocks so high-resolution 2K inputs (`N=9481` tokens)
    never materialize an O(N^2) attention matrix when `xformers` is absent.
    """
    if not HAS_TORCH or not hasattr(F, "scaled_dot_product_attention"):
        return 0
    blocks = getattr(backbone, "blocks", None)
    if blocks is None:
        return 0

    def _sdpa_attention_forward(attn: Any, x: torch.Tensor, attn_bias: Any = None) -> torch.Tensor:
        if attn_bias is not None:
            raise ValueError("Packed attention bias is unsupported in fused SDPA path")
        B, N, C = x.shape
        qkv = attn.qkv(x).reshape(B, N, 3, attn.num_heads, C // attn.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        y = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, scale=getattr(attn, "scale", None))
        return attn.proj_drop(attn.proj(y.transpose(1, 2).reshape(B, N, C)))

    patched = 0
    for block in blocks:
        attn = getattr(block, "attn", None)
        if attn is not None and all(hasattr(attn, attr) for attr in ("qkv", "num_heads", "proj", "proj_drop")):
            attn.forward = MethodType(_sdpa_attention_forward, attn)
            patched += 1
    return patched


# ==============================================================================
# 0. Framework-Agnostic (NumPy + PyTorch) 2D DSNT Soft-Argmax & Heatmap Math
# ==============================================================================


def dsnt_soft_argmax_numpy(logits: np.ndarray, beta: float = 12.0) -> tuple[np.ndarray, np.ndarray]:
    """NumPy reference implementation of 2D Differentiable Spatial-to-Numerical Transform (DSNT)
    with shift-invariant 5x5 local peak probability concentration confidence.
    """
    B, K, H_hm, W_hm = logits.shape
    flat = logits.reshape(B, K, -1) * beta
    flat_max = np.max(flat, axis=-1, keepdims=True)
    exp_flat = np.exp(flat - flat_max)
    probs = (exp_flat / np.sum(exp_flat, axis=-1, keepdims=True)).reshape(B, K, H_hm, W_hm)

    sig_conf = np.max(1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0))), axis=(-2, -1))
    pad_p = np.pad(probs, ((0, 0), (0, 0), (2, 2), (2, 2)), mode="constant")
    win5 = sum(pad_p[:, :, dy : dy + H_hm, dx : dx + W_hm] for dy in range(5) for dx in range(5))
    peak_mass = np.clip(np.max(win5, axis=(-2, -1)), 0.0, 1.0)
    conf = np.maximum(sig_conf, peak_mass).astype(np.float32)

    grid_x = np.linspace(0.0, 1.0, W_hm, dtype=np.float32).reshape(1, 1, 1, W_hm)
    grid_y = np.linspace(0.0, 1.0, H_hm, dtype=np.float32).reshape(1, 1, H_hm, 1)
    exp_u = np.sum(probs * grid_x, axis=(-2, -1))
    exp_v = np.sum(probs * grid_y, axis=(-2, -1))
    coords_norm = np.stack([exp_u, exp_v], axis=-1)
    return coords_norm, conf


# ==============================================================================
# 1. Model Architecture: DINOv2 (vitb14_reg) + Deconv Head + 2D DSNT
# ==============================================================================

if HAS_TORCH:

    def resolve_checkpoint_backbone_name(checkpoint: dict[str, Any] | None, default: str | None = None) -> str:
        from pose_features import backbone_mode

        if isinstance(checkpoint, dict):
            explicit = checkpoint.get("backbone_name")
            if isinstance(explicit, str) and explicit.strip():
                return explicit.strip()
            head_sd = checkpoint.get("head_state_dict")
            if isinstance(head_sd, dict) and "0.weight" in head_sd:
                w0 = head_sd["0.weight"]
                dim0 = int(w0.shape[0]) if hasattr(w0, "shape") and len(w0.shape) >= 1 else 0
                if dim0 == 768:
                    return "dinov2_vitb14_reg"
                if dim0 == 384:
                    return "dinov2-small"
        return default if default is not None else backbone_mode()

    class MonsterDINOv2PoseProbe(nn.Module):
        """DINOv2 (`dinov2-small` default in video2rig mode; `dinov2_vitb14_reg` in legacy mode) with deconvolution heatmap readout.

        The backbone starts frozen; configure_backbone selects training layers explicitly.
        """

        def __init__(
            self,
            num_keypoints: int,
            backbone_name: str | None = None,
            custom_backbone: nn.Module | None = None,
            enable_depth_visibility: bool = False,
            enable_dense_surface: bool = False,
            num_views: int = 2,
            reader_v3: bool = False,
            num_bones: int | None = None,
        ):
            super().__init__()
            from pose_features import backbone_mode

            if backbone_name is None:
                backbone_name = backbone_mode()
            self.num_keypoints = num_keypoints
            self.enable_depth_visibility = bool(enable_depth_visibility)
            self.enable_dense_surface = bool(enable_dense_surface)
            self.num_views = int(num_views)
            self.reader_v3 = reader_v3
            if reader_v3:
                from reader_v3 import ReaderHeads

                nb = int(num_bones) if num_bones is not None else num_keypoints
                self.reader_heads = ReaderHeads(nb, num_keypoints)
            if custom_backbone is not None:
                self.backbone = custom_backbone
            else:
                hub_alias = {
                    "dinov2-small": "dinov2_vits14_reg",
                    "facebook/dinov2-small": "dinov2_vits14",
                    "vits14": "dinov2_vits14",
                    "vits14_reg": "dinov2_vits14_reg",
                    "small": "dinov2_vits14_reg",
                }.get(str(backbone_name).strip().lower(), backbone_name)
                try:
                    self.backbone = torch.hub.load("facebookresearch/dinov2", hub_alias)
                except Exception:
                    from reader_v3 import Video2RigReaderNet

                    self.backbone = Video2RigReaderNet._load_dinov2_small(backbone_name)
            self.backbone_name = str(backbone_name)
            for param in self.backbone.parameters():
                param.requires_grad = False
            self.backbone.eval()
            enable_backbone_sdpa_attention(self.backbone)

            embed_dim = int(
                getattr(
                    self.backbone,
                    "embed_dim",
                    getattr(
                        getattr(self.backbone, "config", None),
                        "hidden_size",
                        384 if "small" in str(backbone_name).lower() or "vits" in str(backbone_name).lower() else 768,
                    ),
                )
            )
            self.embed_dim = embed_dim
            self.head = nn.Sequential(
                nn.ConvTranspose2d(embed_dim, 256, kernel_size=4, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(256),
                nn.GELU(),
                nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(128),
                nn.GELU(),
                nn.Conv2d(128, num_keypoints, kernel_size=1),
            )
            if self.enable_depth_visibility:
                self.aux_head = nn.ModuleDict(
                    {
                        "keypoint_embedding": nn.Embedding(num_keypoints, 16),
                        "readout": nn.Sequential(
                            nn.Linear(embed_dim * 2 + 16 + self.num_views, 256),
                            nn.GELU(),
                            nn.Linear(256, 3),
                        ),
                    }
                )
            if self.enable_dense_surface:
                gn_groups = 16 if embed_dim % 16 == 0 else (8 if embed_dim % 8 == 0 else 1)
                self.dino_multi_fuse = nn.Sequential(
                    nn.Conv2d(embed_dim * 2, embed_dim, kernel_size=1, bias=False),
                    nn.GroupNorm(gn_groups, embed_dim),
                    nn.GELU(),
                )
                self.rgb_detail_branch = nn.Sequential(
                    nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False),
                    nn.GroupNorm(8, 32),
                    nn.GELU(),
                    nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
                    nn.GroupNorm(8, 64),
                    nn.GELU(),
                )
                self.rgb_kp_refine = nn.Conv2d(128 + 64, num_keypoints, kernel_size=3, padding=1)
                nn.init.zeros_(self.rgb_kp_refine.weight)
                if self.rgb_kp_refine.bias is not None:
                    nn.init.zeros_(self.rgb_kp_refine.bias)
                self.dense_head = nn.Sequential(
                    nn.Conv2d(128 + 64, 128, kernel_size=3, padding=1, bias=False),
                    nn.GroupNorm(16, 128),
                    nn.GELU(),
                    nn.Conv2d(128, 5, kernel_size=1),
                )

        def extract_patch_grid(self, x: torch.Tensor) -> torch.Tensor:
            B, _, H, W = x.shape
            h_p, w_p = H // 14, W // 14
            n_tokens = h_p * w_p
            with nullcontext() if any(p.requires_grad for p in self.backbone.parameters()) else torch.no_grad():
                if hasattr(self.backbone, "forward_features"):
                    feats = self.backbone.forward_features(x)["x_norm_patchtokens"]
                elif hasattr(self.backbone, "embeddings") and hasattr(self.backbone, "encoder"):
                    h = self.backbone.embeddings(x)
                    for blk in self.backbone.encoder.layer:
                        h = blk(h)[0]
                    feats = self.backbone.layernorm(h)[:, -n_tokens:, :]
                else:
                    out = self.backbone(x)
                    feats = out.last_hidden_state[:, -n_tokens:, :]
            return feats[:, -n_tokens:, :].transpose(1, 2).reshape(B, -1, h_p, w_p)

        def extract_multi_layer_patch_grid(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            """Extracts both the 4th-from-last layer (`L-4`) and the last layer (`L-1`) patch tokens
            from DINOv2 as spatial feature grids `(B, C, H//14, W//14)`.
            """
            B, _, H, W = x.shape
            h_p, w_p = H // 14, W // 14
            n_tokens = h_p * w_p
            if hasattr(self.backbone, "get_intermediate_layers"):
                blocks = getattr(self.backbone, "blocks", None)
                n_blocks = len(blocks) if blocks is not None else 12
                idx_4th = max(0, n_blocks - 4)
                idx_last = max(0, n_blocks - 1)
                layers = self.backbone.get_intermediate_layers(x, n=[idx_4th, idx_last], norm=True)
                t4 = layers[0][:, -n_tokens:, :].transpose(1, 2).reshape(B, -1, h_p, w_p)
                t_last = layers[-1][:, -n_tokens:, :].transpose(1, 2).reshape(B, -1, h_p, w_p)
                return t4, t_last

            blocks = getattr(self.backbone, "blocks", None)
            if blocks is not None and len(blocks) >= 4:
                captured: list[torch.Tensor] = []
                handle = blocks[-4].register_forward_hook(
                    lambda _m, _inp, out: captured.append(out[0] if isinstance(out, tuple) else out)
                )
                try:
                    last_grid = self.extract_patch_grid(x)
                finally:
                    handle.remove()
                if captured:
                    raw_4 = captured[-1][:, -n_tokens:, :]
                    norm_layer = getattr(self.backbone, "norm", None)
                    if norm_layer is not None:
                        raw_4 = norm_layer(raw_4)
                    t4 = raw_4.transpose(1, 2).reshape(B, -1, h_p, w_p)
                    return t4, last_grid

            last_grid = self.extract_patch_grid(x)
            return last_grid, last_grid

        @staticmethod
        def _decode_logits_dsnt(
            logits: torch.Tensor, *, peak_height_confidence: bool = False
        ) -> tuple[torch.Tensor, torch.Tensor]:
            B, K, H_hm, W_hm = logits.shape
            flat = logits.reshape(B, K, -1)
            probs = F.softmax(flat * 12.0, dim=-1).reshape(B, K, H_hm, W_hm)

            sig_conf = torch.amax(torch.sigmoid(logits), dim=(-2, -1))
            if peak_height_confidence:
                # V3 trains invisible points toward a zero heatmap. Spatial softmax
                # concentration cannot supply visibility: even an almost-zero map
                # has unit probability mass after normalization.
                conf = sig_conf
            else:
                # Preserve the existing v2 checkpoint confidence semantics.
                peak_mass = (F.avg_pool2d(probs.float(), kernel_size=5, stride=1, padding=2) * 25.0).amax(dim=(-2, -1))
                conf = torch.maximum(sig_conf.float(), peak_mass.clamp(0.0, 1.0)).to(logits.dtype)

            grid_x = torch.linspace(0.0, 1.0, W_hm, device=logits.device).view(1, 1, 1, W_hm)
            grid_y = torch.linspace(0.0, 1.0, H_hm, device=logits.device).view(1, 1, H_hm, 1)
            exp_u = torch.sum(probs * grid_x, dim=(-2, -1))
            exp_v = torch.sum(probs * grid_y, dim=(-2, -1))
            coords_norm = torch.stack([exp_u, exp_v], dim=-1)
            if not logits.requires_grad and decode_mode() == "parabola" and bool(torch.isfinite(logits).all()):
                from reader_v3 import decode_heatmap_parabola_torch

                p_coords, p_conf = decode_heatmap_parabola_torch(logits)
                out_conf = p_conf.to(logits.dtype) if peak_height_confidence else conf
                return p_coords.to(logits.dtype), out_conf
            return coords_norm, conf

        def forward_from_features(self, patch_grid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            logits = self.head(patch_grid)
            coords_norm, conf = self._decode_logits_dsnt(logits, peak_height_confidence=self.reader_v3)
            return coords_norm, conf, logits

        def forward(self, x: torch.Tensor, view_ids=None, return_aux: bool = False, context=None):
            dense_out: dict[str, torch.Tensor] = {}
            if self.enable_dense_surface:
                feat_4th, feat_last = self.extract_multi_layer_patch_grid(x)
                patch_grid = self.dino_multi_fuse(torch.cat([feat_last, feat_4th], dim=1))
                trunk_128 = self.head[:-1](patch_grid)
                base_logits = self.head[-1](trunk_128)
                rgb_cue = self.rgb_detail_branch(x)
                if rgb_cue.shape[-2:] != trunk_128.shape[-2:]:
                    rgb_cue = F.interpolate(rgb_cue, size=trunk_128.shape[-2:], mode="bilinear", align_corners=False)
                fused_192 = torch.cat([trunk_128, rgb_cue], dim=1)
                logits = base_logits + self.rgb_kp_refine(fused_192)
                coords, conf = self._decode_logits_dsnt(logits, peak_height_confidence=self.reader_v3)
                if self.reader_v3:
                    reader_logits, reader_aux = self.reader_heads(fused_192, context)
                    logits = logits + reader_logits
                    coords, conf = self._decode_logits_dsnt(logits, peak_height_confidence=True)
                    if "relative_depth" in reader_aux:
                        from reader_v3 import sample_maps

                        reader_aux["point_depth"] = sample_maps(reader_aux["relative_depth"], coords, normalized=True)
                    dense_out.update(reader_aux)
                dense_raw = self.dense_head(fused_192)
                dense_out.update(
                    {
                        "dense_mask_logits": dense_raw[:, 0:1],
                        "dense_rest_xyz": torch.sigmoid(dense_raw[:, 1:4]),
                        "dense_logvar": dense_raw[:, 4:5].clamp(-6.0, 3.0),
                    }
                )
            else:
                patch_grid = self.extract_patch_grid(x)
                coords, conf, logits = self.forward_from_features(patch_grid)

            if not return_aux or (not self.enable_depth_visibility and not self.enable_dense_surface):
                return coords, conf, logits

            aux_dict: dict[str, torch.Tensor] = dict(dense_out)
            if self.enable_depth_visibility:
                if view_ids is None:
                    raise ValueError(
                        "Auxiliary depth/visibility predictions require front=0 / side=1 / right=2 view IDs"
                    )
                B, C, H, W = patch_grid.shape
                weights = F.interpolate(logits.float(), size=(H, W), mode="bilinear", align_corners=False)
                weights = F.softmax(weights.flatten(2) * 12.0, dim=-1)
                local = torch.einsum("bkn,bcn->bkc", weights, patch_grid.float().flatten(2))
                global_features = patch_grid.float().mean(dim=(2, 3))[:, None, :].expand(-1, self.num_keypoints, -1)
                view = (
                    F.one_hot(view_ids.long(), num_classes=self.num_views)
                    .float()[:, None, :]
                    .expand(-1, self.num_keypoints, -1)
                )
                ids = torch.arange(self.num_keypoints, device=x.device)
                identities = self.aux_head["keypoint_embedding"](ids)[None].expand(B, -1, -1)
                aux = self.aux_head["readout"](torch.cat((local, global_features, view, identities), dim=-1))
                aux_dict.update(
                    {
                        "depth": aux[..., 0],
                        "depth_logvar": aux[..., 1].clamp(-6, 3),
                        "visibility_logits": aux[..., 2],
                    }
                )
            return coords, conf, logits, aux_dict


# ==============================================================================
# 2. Synthetic Dual-View Dataset with Video-Domain Degradation
# ==============================================================================

IMAGENET_MEAN_NP = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD_NP = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def random_bool(p: float) -> bool:
    return float(np.random.rand()) < p


def preprocess_panel_crop_numpy(
    pil_img: Image.Image, augment: bool = False, enhanced: bool | None = None
) -> np.ndarray:
    if augment:
        if features_enabled() if enhanced is None else enhanced:
            pil_img = video_domain_degrade(pil_img)
        if random_bool(0.6):
            pil_img = ImageEnhance.Brightness(pil_img).enhance(np.random.uniform(0.75, 1.25))
            pil_img = ImageEnhance.Contrast(pil_img).enhance(np.random.uniform(0.80, 1.20))
            pil_img = ImageEnhance.Color(pil_img).enhance(np.random.uniform(0.80, 1.20))
        if random_bool(0.35):
            pil_img = pil_img.filter(ImageFilter.GaussianBlur(radius=float(np.random.uniform(0.5, 1.6))))

    arr = np.asarray(pil_img.convert("RGB"), dtype=np.float32) / 255.0
    pad_top, pad_bottom, pad_left, pad_right = dinov2_panel_padding(arr.shape[1], arr.shape[0])
    arr_pad = np.pad(arr, ((pad_top, pad_bottom), (pad_left, pad_right), (0, 0)), mode="edge")
    chw = np.transpose(arr_pad, (2, 0, 1))
    return (chw - IMAGENET_MEAN_NP) / IMAGENET_STD_NP


def preprocess_panel_crop(pil_img: Image.Image, augment: bool = False, enhanced: bool | None = None) -> Any:
    chw = preprocess_panel_crop_numpy(pil_img, augment=augment, enhanced=enhanced)
    if HAS_TORCH:
        return torch.from_numpy(chw)
    return chw


if HAS_TORCH:

    class DualPanelMonsterDataset(Dataset):
        def __init__(
            self,
            synth_dir: str,
            bone_names: list[str],
            augment: bool = True,
            enhanced: bool | None = None,
            dense_surface: bool | None = None,
        ):
            self.synth_dir = Path(synth_dir)
            with open(self.synth_dir / "keypoints_gt.json", "r", encoding="utf-8") as f:
                data = json.load(f)
            self.enhanced = features_enabled() if enhanced is None else enhanced
            self.dense_surface = (dense_surface_enabled() if dense_surface is None else bool(dense_surface)) and bool(
                data.get("dense_surface_enabled", False)
            )
            if self.enhanced:
                validate_enhanced_dataset(data, bone_names)
            self.calib = data["calibration"]
            self.num_views = int(self.calib.get("num_views", 3 if len(self.calib.get("view_order", ())) == 3 else 2))
            default_order = ("left", "front", "right") if self.num_views == 3 else ("front", "side")
            self.view_order = tuple(self.calib.get("view_order", default_order))
            self.samples = data["samples"]
            self.bone_names = sorted(bone_names)
            self.augment = augment
            self.rig_skinning: dict[str, Any] | None = None
            skin_npz_path = self.synth_dir / "rig_skinning.npz"
            if skin_npz_path.is_file():
                with np.load(skin_npz_path) as skin_npz:
                    self.rig_skinning = {
                        "rest_verts": skin_npz["rest_verts"].astype(np.float32),
                        "skin_indices": skin_npz["skin_indices"].astype(np.int64),
                        "skin_weights": skin_npz["skin_weights"].astype(np.float32),
                    }

        def __len__(self) -> int:
            return len(self.samples) * self.num_views

        def __getitem__(self, idx: int) -> tuple[torch.Tensor, ...]:
            sample_idx = idx // self.num_views
            panel_idx = idx % self.num_views
            view_name = self.view_order[panel_idx]
            item = self.samples[sample_idx]
            full_img = Image.open(self.synth_dir / "images" / item["image"]).convert("RGB")
            W = self.calib["panel_width"]
            H = self.calib["panel_height"]
            pad_top, pad_bottom, pad_left, pad_right = dinov2_panel_padding(W, H)
            W_pad = float(W + pad_left + pad_right)
            H_pad = float(H + pad_top + pad_bottom)

            crop = full_img.crop((panel_idx * W, 0, (panel_idx + 1) * W, H))
            inp = preprocess_panel_crop(crop, augment=self.augment, enhanced=self.enhanced)

            if view_name == "front":
                uv_key, aux_view, view_id = "front_uv", "front", 0
            elif view_name in ("side", "left"):
                uv_key, aux_view, view_id = "side_uv", "side", 1
            elif view_name == "right":
                uv_key, aux_view, view_id = "right_uv", "right", 2
            else:
                raise ValueError(f"Unsupported studio view '{view_name}'")

            uv_list = []
            for b_name in self.bone_names:
                j = item["joints"][b_name]
                uv_h = j[f"{uv_key}_head"]
                uv_t = j[f"{uv_key}_tail"]
                uv_list.append([(uv_h[0] + pad_left) / W_pad, (uv_h[1] + pad_top) / H_pad])
                uv_list.append([(uv_t[0] + pad_left) / W_pad, (uv_t[1] + pad_top) / H_pad])

            gt_uv = torch.tensor(uv_list, dtype=torch.float32)
            if not self.enhanced:
                return inp, gt_uv
            labels = [
                item["joints"][bone][f"{aux_view}_{endpoint}_aux"]
                for bone in self.bone_names
                for endpoint in ("head", "tail")
            ]
            extra = {
                field: torch.tensor([label[field] for label in labels], dtype=torch.float32)
                for field in ("depth_relative", "visibility_ratio", "visibility_valid", "in_frame", "label_valid")
            }
            extra["view_id"] = torch.tensor(view_id, dtype=torch.long)
            if self.dense_surface and item.get("dense_map"):
                dense_path = self.synth_dir / "dense" / str(item["dense_map"])
                if dense_path.is_file():
                    with np.load(dense_path) as d_npz:
                        m_key = f"{aux_view}_mask"
                        r_key = f"{aux_view}_rest_xyz"
                        if m_key in d_npz and r_key in d_npz:
                            extra["dense_mask"] = torch.from_numpy(d_npz[m_key].astype(np.float32))[None]
                            extra["dense_rest_xyz"] = torch.from_numpy(d_npz[r_key].astype(np.float32))
                            extra["dense_valid"] = torch.tensor(1.0, dtype=torch.float32)
            return inp, gt_uv, extra

    def build_gaussian_target_heatmaps(
        coords_norm: torch.Tensor, H_hm: int = 220, W_hm: int = 192, sigma: float = 2.5
    ) -> torch.Tensor:
        B, K, _ = coords_norm.shape
        device = coords_norm.device
        sigma_eff = sigma * (float(H_hm) / 220.0)
        xs = torch.arange(W_hm, dtype=torch.float32, device=device).view(1, 1, 1, W_hm)
        ys = torch.arange(H_hm, dtype=torch.float32, device=device).view(1, 1, H_hm, 1)
        u_px = coords_norm[:, :, 0:1].unsqueeze(-1) * (W_hm - 1)
        v_px = coords_norm[:, :, 1:2].unsqueeze(-1) * (H_hm - 1)
        dist2 = (xs - u_px) ** 2 + (ys - v_px) ** 2
        return torch.exp(-dist2 / (2.0 * sigma_eff**2))


def masked_mean(values, valid):
    valid = valid.to(values.dtype)
    return (values * valid).sum() / valid.sum().clamp_min(1.0)


def enhanced_pose_losses(pred_uv, logits, aux, gt_uv, labels):
    gt_hm = build_gaussian_target_heatmaps(gt_uv, logits.shape[2], logits.shape[3])
    uv_valid = labels["in_frame"] * labels["label_valid"]
    uv_loss = masked_mean(F.smooth_l1_loss(pred_uv.float(), gt_uv, beta=0.01, reduction="none").mean(-1), uv_valid)
    hm_weight = 1.0 + 19.0 * gt_hm
    hm_loss = masked_mean(((torch.sigmoid(logits.float()) - gt_hm).square() * hm_weight).mean((-1, -2)), uv_valid)
    # Hidden but valid joints retain depth/coordinate supervision.
    residual = aux["depth"].float() - labels["depth_relative"]
    lv = aux["depth_logvar"].float()
    depth_loss = masked_mean(0.5 * (torch.exp(-lv) * residual.square() + lv), labels["label_valid"])
    vis_loss = masked_mean(
        F.binary_cross_entropy_with_logits(
            aux["visibility_logits"].float(), labels["visibility_ratio"], reduction="none"
        ),
        labels["visibility_valid"],
    )
    total_loss = 10.0 * uv_loss + hm_loss + 0.25 * depth_loss + 0.25 * vis_loss
    out = {
        "uv": uv_loss,
        "heatmap": hm_loss,
        "depth": depth_loss,
        "visibility": vis_loss,
    }
    if "dense_mask_logits" in aux and "dense_mask" in labels and "dense_rest_xyz" in labels:
        pred_mask_logits = aux["dense_mask_logits"].float()
        pred_xyz = aux["dense_rest_xyz"].float()
        pred_dlv = aux["dense_logvar"].float()
        gt_mask = labels["dense_mask"].float()
        gt_xyz = labels["dense_rest_xyz"].float()
        if gt_mask.shape[-2:] != pred_mask_logits.shape[-2:]:
            gt_mask = F.interpolate(gt_mask, size=pred_mask_logits.shape[-2:], mode="nearest")
            gt_xyz = F.interpolate(gt_xyz, size=pred_xyz.shape[-2:], mode="bilinear", align_corners=False)

        d_valid = labels.get("dense_valid", torch.ones((gt_mask.shape[0],), device=gt_mask.device, dtype=torch.float32))
        mask_bce = F.binary_cross_entropy_with_logits(pred_mask_logits, gt_mask, reduction="none").mean(dim=(1, 2, 3))
        dense_mask_loss = masked_mean(mask_bce, d_valid)

        # 3x3 morphological interior erosion on foreground mask so boundary pixels do not corrupt rest XYZ
        fg_bin = (gt_mask > 0.5).float()
        fg_eroded = 1.0 - F.max_pool2d(1.0 - fg_bin, kernel_size=3, stride=1, padding=1)
        fg_use = torch.where(fg_eroded.sum(dim=(1, 2, 3), keepdim=True) >= 4.0, fg_eroded, fg_bin)
        fg_denom = fg_use.sum(dim=(1, 2, 3)).clamp_min(1.0)

        xyz_err = F.smooth_l1_loss(pred_xyz, gt_xyz, beta=0.02, reduction="none").mean(dim=1, keepdim=True)
        xyz_per_sample = (xyz_err * fg_use).sum(dim=(1, 2, 3)) / fg_denom
        dense_xyz_loss = masked_mean(xyz_per_sample, d_valid)

        nll_map = 0.5 * (torch.exp(-pred_dlv) * xyz_err + pred_dlv)
        nll_per_sample = (nll_map * fg_use).sum(dim=(1, 2, 3)) / fg_denom
        dense_nll_loss = masked_mean(nll_per_sample, d_valid)

        out["dense_mask"] = dense_mask_loss
        out["dense_xyz"] = dense_xyz_loss
        total_loss = total_loss + dense_mask_loss + 5.0 * dense_xyz_loss + 0.25 * dense_nll_loss
    out["total"] = total_loss
    return out


def _query_telemetry(*, allow_subprocess: bool = False) -> dict[str, Any]:
    """Queries single-instance timestamped GPU telemetry without blocking the training loop (Q10)."""
    return _sample_gpu_telemetry(allow_subprocess=allow_subprocess)


def _build_trainer_progress_targets(
    progress_file: str | None,
    out_ckpt: str,
    synth_dir: str,
    *,
    include_drive_or_global: bool = False,
) -> list[Path]:
    """Builds canonically deduplicated stage-telemetry targets for the trainer (Q5 & Q10).

    By default, the trainer writes ONLY local stage telemetry (`training_progress.json`) and
    NEVER touches `task_progress.json` or global `current_task_progress.json` so outer executors
    exclusively own job terminal status and Drive write throttling.
    """
    raw_targets: list[Path] = []
    if progress_file:
        raw_targets.append(Path(progress_file))
    synth_parent = Path(synth_dir).parent
    raw_targets.append(synth_parent / "training_progress.json")
    if include_drive_or_global:
        ckpt_dir = Path(out_ckpt).parent
        raw_targets.append(ckpt_dir / "training_progress.json")
        raw_targets.append(ckpt_dir / "task_progress.json")
        if synth_parent != ckpt_dir:
            raw_targets.append(synth_parent / "task_progress.json")
        drive_root = os.environ.get("MONSTER_DRIVE_ROOT")
        if drive_root:
            raw_targets.append(Path(drive_root) / "runtime" / "current_task_progress.json")
        work_root = os.environ.get("MONSTER_WORK_ROOT")
        if work_root:
            raw_targets.append(Path(work_root) / "runtime" / "current_task_progress.json")
    return _dedupe_paths_preserve_order(raw_targets)


def train_monster_dinov2_probe(
    synth_dir: str,
    meta_path: str,
    out_ckpt: str,
    epochs: int = 15,
    batch_size: int | None = None,
    lr: float = 1e-3,
    init_checkpoint: str | None = None,
    progress_file: str | None = None,
    training_config: dict[str, Any] | None = None,
    *,
    backbone_name: str | None = None,
    reader_role: str = "base",
    monster_id: str | None = None,
    job_id: str | None = None,
) -> None:
    require_torch()
    from pose_features import backbone_mode

    active_backbone = backbone_name if backbone_name is not None else backbone_mode()
    if reader_role not in {"base", "crops", "dense"}:
        raise ValueError(f"Invalid reader_role: {reader_role!r}")
    config = TrainingConfig.from_environment(training_config)
    batch_size = config.batch_size if batch_size is None else batch_size
    if not math.isfinite(lr) or lr <= 0:
        raise ValueError("lr must be finite and positive")
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and batch_size must be positive")
    if config.mode == "partial" and epochs <= config.warmup_epochs:
        raise ValueError("Partial fine-tuning needs epochs > warmup_epochs")
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    configure_torch_gpu_acceleration()
    meta = json.loads(Path(meta_path).read_text())
    joint_limits_profile, _ = resolve_joint_limits_profile_from_paths(
        meta_path,
        synth_dir,
        out_ckpt,
        fallback_profile=meta.get("joint_limits_profile") if isinstance(meta, dict) else None,
    )
    if isinstance(meta.get("bones"), dict) and joint_limits_profile is not None:
        meta["bones"] = apply_joint_limits_profile(
            meta["bones"],
            joint_limits_profile,
            bbox_min=meta.get("bbox_min"),
            bbox_max=meta.get("bbox_max"),
        )
    bone_names = sorted(meta["bones"])
    num_keypoints = len(bone_names) * 2
    enhanced = features_enabled()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    non_blocking = device.type == "cuda"
    from reader_v3 import READER_CONTRACT, ReaderDataset, resolve_temporal_context_contract

    reader_v3 = rig_contract_v3_enabled()
    if synth_dir and Path(synth_dir).exists():
        kgt_path = Path(synth_dir) / "keypoints_gt.json"
        if kgt_path.exists():
            try:
                kgt = json.loads(kgt_path.read_text(encoding="utf-8"))
                if kgt.get("reader_contract") != READER_CONTRACT:
                    reader_v3 = False
            except Exception:
                pass
        else:
            reader_v3 = False
    DatasetClass = ReaderDataset if reader_v3 else DualPanelMonsterDataset
    if reader_v3 and not enhanced:
        raise ValueError("V3 Reader requires depth/visibility enabled")
    ds = DatasetClass(synth_dir, bone_names, augment=True, enhanced=enhanced)
    num_keypoints = len(ds.keypoint_names) if reader_v3 else num_keypoints
    train_indices, val_indices = split_pose_indices(
        len(ds.samples), ds.num_views, config.validation_fraction, config.seed
    )
    validation_ds = DatasetClass(synth_dir, bone_names, augment=False, enhanced=enhanced)
    default_workers = min(8, max(2, (os.cpu_count() or 4) // 2)) if device.type == "cuda" else 0
    num_workers = int(os.environ.get("MONSTER_DATALOADER_WORKERS", str(default_workers)))
    loader_kwargs: dict[str, Any] = {
        "batch_size": batch_size,
        "shuffle": True,
        "num_workers": num_workers,
        "pin_memory": non_blocking,
    }
    if num_workers > 0 and len(ds) > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = 2
    loader = DataLoader(torch.utils.data.Subset(ds, train_indices), **loader_kwargs)
    validation_loader = DataLoader(
        torch.utils.data.Subset(validation_ds, val_indices), batch_size=batch_size, num_workers=0
    )
    dense_enabled = bool(ds.dense_surface)
    initial = None
    initialized_adapted = False
    initial_sha256 = None
    if init_checkpoint:
        digest = hashlib.sha256()
        with open(init_checkpoint, "rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        initial_sha256 = digest.hexdigest()
        initial = torch.load(init_checkpoint, map_location="cpu", weights_only=False)
        if backbone_name is None:
            active_backbone = resolve_checkpoint_backbone_name(initial, default=active_backbone)
    probe_kwargs: dict[str, Any] = {
        "num_keypoints": num_keypoints,
        "enable_depth_visibility": enhanced,
        "num_views": ds.num_views,
        "enable_dense_surface": dense_enabled,
        "reader_v3": reader_v3,
        "num_bones": len(bone_names),
    }
    if backbone_name is not None:
        probe_kwargs["backbone_name"] = active_backbone
    model = MonsterDINOv2PoseProbe(**probe_kwargs).to(device)
    if initial is not None:
        if (
            initial["bone_names"] != bone_names
            or initial["calibration"] != ds.calib
            or bool(initial.get("depth_visibility_enabled")) != enhanced
            or bool(initial.get("dense_surface_enabled")) != dense_enabled
        ):
            raise ValueError("Initial checkpoint rig, calibration, or heads do not match the dataset")
        if reader_v3 and resolve_temporal_context_contract(initial) != ds.temporal_context_contract:
            raise ValueError(
                "Initial checkpoint uses different temporal context channels; retrain from existing labels without old weights"
            )
        load_probe_weights(model, initial)
        initialized_adapted = "backbone_state_dict" in initial
        del initial
    backbone_params = configure_backbone(model.backbone, config)
    parameters = [p for name, p in model.named_parameters() if not name.startswith("backbone.")]
    groups = [{"params": parameters, "lr": lr}]
    if backbone_params:
        groups.append({"params": backbone_params, "lr": config.backbone_lr})
    optimizer = torch.optim.AdamW(groups, weight_decay=1e-4)
    training_record = {
        **config.as_dict(),
        "batch_size": batch_size,
        "head_lr": lr,
        "train_pose_indices": sorted({i // ds.num_views for i in train_indices}),
        "validation_pose_indices": sorted({i // ds.num_views for i in val_indices}),
        "trainable_backbone_parameters": sum(p.numel() for p in backbone_params),
        "initial_checkpoint": init_checkpoint,
        "initial_checkpoint_sha256": initial_sha256,
        "labels_sha256": hashlib.sha256((Path(synth_dir) / "keypoints_gt.json").read_bytes()).hexdigest(),
    }
    target = Path(out_ckpt)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".pt.tmp")
    best_validation = float("inf")

    def checkpoint_payload():
        payload = {
            "bone_names": bone_names,
            "bones_meta": meta["bones"],
            "num_keypoints": num_keypoints,
            "joint_limits_profile": joint_limits_profile,
            "calibration": ds.calib,
            "num_views": ds.num_views,
            "view_order": list(ds.view_order),
            "head_state_dict": model.head.state_dict(),
            "depth_visibility_enabled": enhanced,
            "dense_surface_enabled": dense_enabled,
            "feature_version": FEATURE_VERSION,
            "dataset_schema": DATASET_SCHEMA if enhanced else "legacy",
            "training_history": list(history),
            "training_config": training_record,
            "backbone_name": active_backbone,
            "reader_role": reader_role,
            "backbone_finetuned": bool(backbone_params) or initialized_adapted,
            "best_validation_loss": best_validation,
            "selected_epoch": ep,
        }
        if reader_v3:
            payload.update(
                reader_contract=READER_CONTRACT,
                reader_window=ds.window,
                temporal_context_contract=ds.temporal_context_contract,
                start_pose_contract=ds.data["start_pose_contract"],
                context_geometry_contract=ds.data["context_geometry_contract"],
                sampling_contract=ds.data["sampling_contract"],
                keypoint_names=ds.keypoint_names,
                extra_points=ds.data["extra_points"],
                reader_heads_state_dict=model.reader_heads.state_dict(),
            )
            with Image.open(Path(synth_dir) / ds.data["idle_reference"]) as idle:
                W, H = ds.calib["panel_width"], ds.calib["panel_height"]
                stacked = ds.calib.get("layout") == "stacked"
                payload["frame0_reference"] = [
                    np.asarray(
                        idle.crop((0, i * H, W, (i + 1) * H) if stacked else (i * W, 0, (i + 1) * W, H)).convert("RGB")
                    )
                    for i in range(ds.num_views)
                ]
        if backbone_params or initialized_adapted:
            payload["backbone_state_dict"] = model.backbone.state_dict()
        if enhanced:
            payload["aux_state_dict"] = model.aux_head.state_dict()
        if dense_enabled:
            for name in ("dino_multi_fuse", "rgb_detail_branch", "rgb_kp_refine", "dense_head"):
                payload[name + "_state_dict"] = getattr(model, name).state_dict()
            if ds.rig_skinning is not None:
                payload["rig_skinning"] = ds.rig_skinning
        return payload

    def batch_losses(batch):
        imgs = batch[0].to(device, non_blocking=non_blocking)
        gt_uv = batch[1].to(device, non_blocking=non_blocking)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=non_blocking):
            if enhanced:
                labels = {key: value.to(device, non_blocking=non_blocking) for key, value in batch[2].items()}
                if reader_v3:
                    from reader_v3 import (
                        dense_reader_losses,
                        inject_contact_shadow_gpu,
                        reader_losses,
                        smear_limbs_capsules_gpu,
                        smear_limbs_gpu,
                        temporal_training_context,
                    )

                    context = temporal_training_context(
                        gt_uv,
                        labels["visibility_ratio"] * labels["in_frame"],
                        model.training,
                        labels["previous_coords"],
                        labels["previous_valid"],
                        twins=getattr(ds, "twins", ()),
                        anti_copy=model.training,
                    )
                    if model.training:
                        limb_ids = [
                            i
                            for i, n in enumerate(bone_names)
                            if meta["bones"][n].get("kind") in ("limb", "digit", "wing")
                        ]
                        if limb_ids:
                            masks = torch.stack([(labels["part"] == i + 1).float() for i in limb_ids], dim=1)
                            masks = F.interpolate(masks, size=imgs.shape[-2:], mode="nearest")
                            directions = torch.stack([gt_uv[:, 2 * i + 1] - gt_uv[:, 2 * i] for i in limb_ids], dim=1)
                            imgs = smear_limbs_gpu(imgs, masks, directions, body_height=labels["body_height"])
                        imgs = smear_limbs_capsules_gpu(imgs, gt_uv, labels["visibility_ratio"] * labels["in_frame"])
                        imgs = inject_contact_shadow_gpu(
                            imgs, labels["feet"], labels["foot_valid"], labels["body_height"]
                        )
                    _, _, logits, aux = model(imgs, labels["view_id"], return_aux=True, context=context)
                    if reader_role == "dense":
                        return dense_reader_losses(
                            aux["part_logits"],
                            aux["local_fields"],
                            labels["part"],
                            labels["local"],
                        )
                    losses = reader_losses(logits, aux, gt_uv, labels)
                    if model.training and bool(torch.rand(()) < 0.25):
                        small = F.interpolate(imgs, size=(224, 224), mode="bilinear", align_corners=False)
                        _, _, crop_logits, crop_aux = model(small, labels["view_id"], return_aux=True, context=context)
                        crop_loss = reader_losses(crop_logits, crop_aux, gt_uv, labels)["total"]
                        losses["crop_reader"] = crop_loss
                        losses["total"] = losses["total"] + 0.5 * crop_loss
                    return losses
                pred_uv, _, logits, aux = model(imgs, labels["view_id"], return_aux=True)
                return enhanced_pose_losses(pred_uv, logits, aux, gt_uv, labels)
            pred_uv, _, logits = model(imgs)
            gt_hm = build_gaussian_target_heatmaps(gt_uv, logits.shape[2], logits.shape[3])
            hm_w = 1.0 + 19.0 * gt_hm
            return {
                "total": 10.0 * F.smooth_l1_loss(pred_uv, gt_uv, beta=0.01)
                + ((torch.sigmoid(logits) - gt_hm).square() * hm_w).mean()
            }

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    history = []
    targets = _build_trainer_progress_targets(progress_file, out_ckpt, synth_dir, include_drive_or_global=False)

    resolved_monster_id = str(
        monster_id or os.environ.get("MONSTER_ACTIVE_MONSTER_ID") or Path(out_ckpt).parent.name or ""
    ).strip()
    resolved_job_id = str(job_id or os.environ.get("MONSTER_ACTIVE_JOB_ID") or "").strip()
    resolved_job_type = str(os.environ.get("MONSTER_ACTIVE_JOB_TYPE") or "train_monster_probe").strip()
    resolved_boot_id = str(os.environ.get("MONSTER_WORKER_BOOT_ID") or "").strip()

    total_start_time = time.time()
    for ep in range(1, epochs + 1):
        epoch_start_time = time.time()
        model.train()
        model.backbone.eval()
        adapting = bool(backbone_params) and ep > config.warmup_epochs
        for param in backbone_params:
            param.requires_grad_(adapting)
        if adapting:
            for block in list(model.backbone.blocks)[-config.unfreeze_last_blocks :]:
                block.train()
        optimizer.zero_grad(set_to_none=True)
        totals_gpu: dict[str, torch.Tensor] = {}
        total_batches = len(loader)
        for step, batch in enumerate(loader, 1):
            losses = batch_losses(batch)
            if not all(bool(torch.isfinite(v).all()) for v in losses.values()):
                raise RuntimeError("Non-finite pose loss; checkpoint was not replaced")
            window_start = ((step - 1) // config.accumulation_steps) * config.accumulation_steps
            window_end = min(total_batches, window_start + config.accumulation_steps)
            window_samples = min(len(train_indices), window_end * batch_size) - window_start * batch_size
            (losses["total"] * (len(batch[0]) / window_samples)).backward()
            if step == window_end:
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm, error_if_nonfinite=True)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            for key, value in losses.items():
                val_det = value.detach().float()
                totals_gpu[key] = totals_gpu[key] + val_det if key in totals_gpu else val_det

            if step == 1 or step % 5 == 0 or step == total_batches:
                now = time.time()
                epoch_elapsed = now - epoch_start_time
                avg_batch_s = epoch_elapsed / max(1, step)
                rem_batches = (total_batches - step) + max(0, epochs - ep) * total_batches
                eta_s = rem_batches * avg_batch_s
                completed_total_steps = (ep - 1) * total_batches + step
                all_total_steps = epochs * total_batches
                pct = min(100.0, max(0.0, 100.0 * completed_total_steps / max(1, all_total_steps)))
                loss_snapshot = {k: round(float(v.detach().cpu().item()), 6) for k, v in losses.items()}
                stamp = datetime.now(ZoneInfo("Asia/Taipei")).strftime("%Y-%m-%d %H:%M:%S")
                telemetry = _query_telemetry()
                progress_payload = {
                    "schema_version": PROGRESS_SCHEMA_VERSION,
                    "monster_id": resolved_monster_id,
                    "job_id": resolved_job_id,
                    "job_type": resolved_job_type,
                    "worker_boot_id": resolved_boot_id,
                    "worker_state": "BUSY",
                    "worker_busy": True,
                    "stage": "training",
                    "stage_display": "微调 DINOv2 主干与姿态头" if adapting else "训练 DINOv2 姿态头",
                    "training_config": training_record,
                    "backbone_adapting": adapting,
                    "status": "running",
                    "epoch": ep,
                    "epochs": epochs,
                    "completed_batches": step,
                    "batches_per_epoch": total_batches,
                    "overall_pct": round(pct, 1),
                    "epoch_elapsed_s": round(epoch_elapsed, 1),
                    "total_elapsed_s": round(now - total_start_time, 1),
                    "started_unix": total_start_time,
                    "stage_started_unix": total_start_time,
                    "eta_seconds": round(eta_s, 1),
                    "eta_str": _format_eta(eta_s),
                    "losses": loss_snapshot,
                    "batch_loss": loss_snapshot,
                    "history": list(history),
                    "gpu": telemetry,
                    "updated_unix": now,
                    "updated_at": stamp,
                }
                _write_progress_files(targets, progress_payload)

        if "total" in totals_gpu and not bool(torch.isfinite(totals_gpu["total"]).all()):
            raise RuntimeError("Non-finite pose loss; checkpoint was not replaced")
        totals = {key: float(value.item()) for key, value in totals_gpu.items()}
        scheduler.step()
        epoch_summary = {"epoch": ep, **{key: value / max(1, len(loader)) for key, value in totals.items()}}
        model.eval()
        val_total, val_count = 0.0, 0
        with torch.inference_mode():
            for batch in validation_loader:
                value = float(batch_losses(batch)["total"].item())
                if not math.isfinite(value):
                    raise RuntimeError("Non-finite validation loss; checkpoint was not replaced")
                val_total += value * len(batch[0])
                val_count += len(batch[0])
        epoch_summary["validation_loss"] = val_total / val_count
        history.append(epoch_summary)
        # Warm-up weights must not win over a model that actually adapted the backbone.
        if (not backbone_params or adapting) and epoch_summary["validation_loss"] < best_validation:
            best_validation = epoch_summary["validation_loss"]
            torch.save(checkpoint_payload(), temporary)
        print(f"[Stage 3 {FEATURE_VERSION} enhanced={enhanced}] {history[-1]}")
        now = time.time()
        rem_batches = max(0, epochs - ep) * total_batches
        avg_batch_s = (now - epoch_start_time) / max(1, total_batches)
        eta_s = rem_batches * avg_batch_s
        pct = min(100.0, max(0.0, 100.0 * ep / max(1, epochs)))
        progress_payload = {
            "schema_version": PROGRESS_SCHEMA_VERSION,
            "monster_id": resolved_monster_id,
            "job_id": resolved_job_id,
            "job_type": resolved_job_type,
            "worker_boot_id": resolved_boot_id,
            "worker_state": "BUSY",
            "worker_busy": True,
            "stage": "training",
            "stage_display": "微调 DINOv2 主干与姿态头" if adapting else "训练 DINOv2 姿态头",
            "training_config": training_record,
            "backbone_adapting": adapting,
            "best_validation_loss": best_validation if math.isfinite(best_validation) else None,
            "status": "running",
            "epoch": ep,
            "epochs": epochs,
            "completed_batches": total_batches,
            "batches_per_epoch": total_batches,
            "overall_pct": round(pct, 1),
            "epoch_elapsed_s": round(now - epoch_start_time, 1),
            "total_elapsed_s": round(now - total_start_time, 1),
            "started_unix": total_start_time,
            "stage_started_unix": total_start_time,
            "eta_seconds": round(eta_s, 1),
            "eta_str": _format_eta(eta_s) if ep < epochs else "训练完成",
            "losses": {k: round(v / max(1, total_batches), 6) for k, v in totals.items()},
            "history": list(history),
            "gpu": _query_telemetry(),
            "updated_unix": now,
            "updated_at": datetime.now(ZoneInfo("Asia/Taipei")).strftime("%Y-%m-%d %H:%M:%S"),
            "training_completed": False,
        }
        _write_progress_files(targets, progress_payload)
    if not temporary.is_file() or not math.isfinite(best_validation):
        raise RuntimeError("No valid trained checkpoint; original checkpoint was not replaced")
    if target.exists():
        stamp = datetime.now(ZoneInfo("Asia/Taipei")).strftime("%Y%m%d%H%M%S%f")
        shutil.copy2(target, target.with_name(f"{target.stem}.before_{stamp}.pt"))
    temporary.replace(target)
    report = {
        "training_config": training_record,
        "history": history,
        "best_validation_loss": best_validation,
        "checkpoint": str(target),
    }
    target.with_suffix(".training.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    progress_payload.update(
        stage="stage3_dinov2_done",
        stage_display="DINOv2 姿态头训练完成（待进入考试）",
        stage_status="completed",
        # Q5: Trainer only emits stage telemetry; outer executor exclusively owns job terminal status!
        status="running" if resolved_job_id else "stage_completed",
        training_completed=True,
        stage_pct=100.0,
        overall_pct=100.0,
        eta_str="训练阶段完成，等待进入考试",
        updated_unix=time.time(),
        updated_at=datetime.now(ZoneInfo("Asia/Taipei")).strftime("%Y-%m-%d %H:%M:%S"),
    )
    _write_progress_files(targets, progress_payload)
    print(f"[Stage 3 Saved] {target} | depth_visibility={enhanced} | dense_surface={dense_enabled}")


# ==============================================================================
# 3. Dual-View Video Inference, Epipolar Consistency Gate & 3D Triangulation
# ==============================================================================


def clean_2d_trajectories_hampel(
    uv_front_all: np.ndarray,
    uv_side_all: np.ndarray,
    conf_front_all: np.ndarray,
    conf_side_all: np.ndarray,
    spike_thresh_px: float = 22.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Detects and interpolates single/multi-frame 2D keypoint tracking spikes (e.g., 196px side-view
    far-leg swap spikes) using a 5-frame rolling median Hampel filter + cross-view vertical epipolar
    consistency check. Works reliably even when raw checkpoint confidences are uniformly low (0.06-0.08).
    """
    T, K, _ = uv_front_all.shape
    uv_f = uv_front_all.astype(np.float64).copy()
    uv_s = uv_side_all.astype(np.float64).copy()
    cf = conf_front_all.astype(np.float64).copy()
    cs = conf_side_all.astype(np.float64).copy()
    if T < 5:
        return uv_f.astype(np.float32), uv_s.astype(np.float32), cf.astype(np.float32), cs.astype(np.float32)

    epi_thresh_px = 24.0 * (float(spike_thresh_px) / 22.0)
    for k in range(K):
        uf, vf = uv_f[:, k, 0], uv_f[:, k, 1]
        us, vs = uv_s[:, k, 0], uv_s[:, k, 1]

        uf_pad = np.pad(uf, (2, 2), mode="edge")
        vf_pad = np.pad(vf, (2, 2), mode="edge")
        us_pad = np.pad(us, (2, 2), mode="edge")
        vs_pad = np.pad(vs, (2, 2), mode="edge")

        uf_med = np.median(np.stack([uf_pad[i : i + T] for i in range(5)], axis=0), axis=0)
        vf_med = np.median(np.stack([vf_pad[i : i + T] for i in range(5)], axis=0), axis=0)
        us_med = np.median(np.stack([us_pad[i : i + T] for i in range(5)], axis=0), axis=0)
        vs_med = np.median(np.stack([vs_pad[i : i + T] for i in range(5)], axis=0), axis=0)

        dev_f = np.hypot(uf - uf_med, vf - vf_med)
        dev_s = np.hypot(us - us_med, vs - vs_med)
        mad_f = float(np.median(dev_f)) + 1.0
        mad_s = float(np.median(dev_s)) + 1.0

        epi_diff = np.abs(vf - vs)
        out_f = (dev_f > max(spike_thresh_px, 3.5 * mad_f)) | ((epi_diff > epi_thresh_px) & (dev_f > dev_s * 1.35))
        out_s = (dev_s > max(spike_thresh_px, 3.5 * mad_s)) | ((epi_diff > epi_thresh_px) & (dev_s > dev_f * 1.35))

        if np.any(cf[:, k] >= 0.45):
            out_f = out_f | (cf[:, k] < 0.35)
        if np.any(cs[:, k] >= 0.45):
            out_s = out_s | (cs[:, k] < 0.35)

        val_f = ~out_f
        if np.any(val_f) and not np.all(val_f):
            uv_f[:, k, 0] = short_gap_fill_1d_or_nd(uf, out_f, max_gap=3)
            uv_f[:, k, 1] = short_gap_fill_1d_or_nd(vf, out_f, max_gap=3)
            cf[out_f, k] *= 0.25

        val_s = ~out_s
        if np.any(val_s) and not np.all(val_s):
            uv_s[:, k, 0] = short_gap_fill_1d_or_nd(us, out_s, max_gap=3)
            uv_s[:, k, 1] = short_gap_fill_1d_or_nd(vs, out_s, max_gap=3)
            cs[out_s, k] *= 0.25

    return uv_f.astype(np.float32), uv_s.astype(np.float32), cf.astype(np.float32), cs.astype(np.float32)


def evaluate_epipolar_consistency_and_triangulate(
    uv_front_all: np.ndarray,
    uv_side_all: np.ndarray,
    conf_front_all: np.ndarray,
    conf_side_all: np.ndarray,
    calib: dict[str, Any],
    bone_names: list[str],
    bones_meta: dict[str, Any] | None = None,
    depth_front_all=None,
    depth_side_all=None,
    visibility_front_all=None,
    visibility_side_all=None,
    logvar_front_all=None,
    logvar_side_all=None,
    uv_right_all: np.ndarray | None = None,
    conf_right_all: np.ndarray | None = None,
    depth_right_all=None,
    visibility_right_all=None,
    logvar_right_all=None,
    dense_correspondences: list[dict[str, np.ndarray]] | None = None,
    rig_skinning: dict[str, Any] | None = None,
    joint_limits_profile: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Pure-math Epipolar Consistency Gate (`|v_F(t) - v_S(t)| < 18px` & `corr > 0.82`),
    5-frame Hampel 2D tracking spike rejection, squared-confidence 3D ray triangulation,
    5-tap Savitzky-Golay quadratic polynomial smoothing, and top-down rigid bone-length projection.
    Supports both 2-view (`front`, `side`) and 3-view (`left`, `front`, `right`) studio observations.
    """
    T, K, _ = uv_front_all.shape
    W, H = float(calib["panel_width"]), float(calib["panel_height"])
    cx, cy, cz = calib["center"]
    S = float(calib["ortho_scale"])
    span_x = S * (W / H)
    span_z = S
    res_scale = H / 768.0
    max_v_diff_px = 18.0 * res_scale
    has_right = uv_right_all is not None and conf_right_all is not None

    # Evaluate raw epipolar gate statistics before spike interpolation so genuine desync is still flagged
    v_diff_fs = np.abs(uv_front_all[:, :, 1] - uv_side_all[:, :, 1])
    if has_right:
        v_diff_fr = np.abs(uv_front_all[:, :, 1] - uv_right_all[:, :, 1])
        v_diff_raw = 0.5 * (v_diff_fs + v_diff_fr)
    else:
        v_diff_raw = v_diff_fs
    mean_v_diff_px = float(np.mean(v_diff_raw))
    vf_mean = np.mean(uv_front_all[:, :, 1], axis=1)
    vs_mean = (
        0.5 * (np.mean(uv_side_all[:, :, 1], axis=1) + np.mean(uv_right_all[:, :, 1], axis=1))
        if has_right
        else np.mean(uv_side_all[:, :, 1], axis=1)
    )
    if np.std(vf_mean) > 1e-3 and np.std(vs_mean) > 1e-3:
        v_corr = float(np.corrcoef(vf_mean, vs_mean)[0, 1])
    else:
        v_corr = 1.0
    gate_passed = bool((mean_v_diff_px < max_v_diff_px) and (v_corr > 0.82))

    # Clean 1-to-3 frame 2D tracking spikes (such as 196px side-view leg crossings)
    uv_f_clean, uv_s_clean, conf_f_clean, conf_s_clean = clean_2d_trajectories_hampel(
        uv_front_all, uv_side_all, conf_front_all, conf_side_all, spike_thresh_px=22.0 * res_scale
    )
    if has_right:
        _, uv_r_clean, _, conf_r_clean = clean_2d_trajectories_hampel(
            uv_front_all, uv_right_all, conf_front_all, conf_right_all, spike_thresh_px=22.0 * res_scale
        )
    else:
        uv_r_clean, conf_r_clean = None, None

    pts_3d = np.zeros((T, K, 3), dtype=np.float32)
    joint_conf = (
        0.5 * (conf_f_clean + np.maximum(conf_s_clean, conf_r_clean))
        if (has_right and conf_r_clean is not None)
        else 0.5 * (conf_f_clean + conf_s_clean)
    )
    for t in range(T):
        u_F, v_F = uv_f_clean[t, :, 0], uv_f_clean[t, :, 1]
        u_S, v_S = uv_s_clean[t, :, 0], uv_s_clean[t, :, 1]
        w_F = np.square(np.clip(conf_f_clean[t], 1e-3, 1.0))
        w_S = np.square(np.clip(conf_s_clean[t], 1e-3, 1.0))

        X = cx + (u_F / W - 0.5) * span_x
        Y_S = cy + (u_S / W - 0.5) * span_x
        Z_F = cz + (0.5 - v_F / H) * span_z
        Z_S = cz + (0.5 - v_S / H) * span_z
        if has_right and uv_r_clean is not None and conf_r_clean is not None:
            u_R, v_R = uv_r_clean[t, :, 0], uv_r_clean[t, :, 1]
            w_R = np.square(np.clip(conf_r_clean[t], 1e-3, 1.0))
            Y_R = cy - (u_R / W - 0.5) * span_x
            Y = (w_S * Y_S + w_R * Y_R) / (w_S + w_R)
            Z_R = cz + (0.5 - v_R / H) * span_z
            Z = (w_F * Z_F + w_S * Z_S + w_R * Z_R) / (w_F + w_S + w_R)
        else:
            Y = Y_S
            Z = (w_F * Z_F + w_S * Z_S) / (w_F + w_S)
        pts_3d[t] = np.stack([X, Y, Z], axis=-1)

    enhanced = depth_front_all is not None
    if enhanced:
        uv_f_enh = clean_uv_short_gaps_hampel(uv_front_all.astype(np.float64), scale=res_scale, max_gap=3)
        uv_s_enh = clean_uv_short_gaps_hampel(uv_side_all.astype(np.float64), scale=res_scale, max_gap=3)
        uv_r_enh = (
            clean_uv_short_gaps_hampel(uv_right_all.astype(np.float64), scale=res_scale, max_gap=3)
            if has_right
            else None
        )
        epipolar_dv_px = np.abs(uv_f_enh[..., 1] - uv_s_enh[..., 1])
        epipolar_gate = np.exp(-0.5 * (epipolar_dv_px / (28.0 * res_scale)) ** 2)
        cs_gated = np.clip(conf_side_all.astype(np.float64) * (0.35 + 0.65 * epipolar_gate), 0.01, 1.0)
        cr_gated = None
        if has_right and uv_r_enh is not None:
            epipolar_dv_fr_px = np.abs(uv_f_enh[..., 1] - uv_r_enh[..., 1])
            epipolar_gate_fr = np.exp(-0.5 * (epipolar_dv_fr_px / (28.0 * res_scale)) ** 2)
            cr_gated = np.clip(conf_right_all.astype(np.float64) * (0.35 + 0.65 * epipolar_gate_fr), 0.01, 1.0)
            epipolar_gate_f = np.maximum(epipolar_gate, epipolar_gate_fr)
            cf_gated = np.clip(conf_front_all.astype(np.float64) * (0.35 + 0.65 * epipolar_gate_f), 0.01, 1.0)
        else:
            cf_gated = np.clip(conf_front_all.astype(np.float64) * (0.35 + 0.65 * epipolar_gate), 0.01, 1.0)
        pts_3d, joint_conf = fuse_depth_visibility(
            uv_f_enh,
            uv_s_enh,
            cf_gated,
            cs_gated,
            calib,
            depth_front_all,
            depth_side_all,
            visibility_front_all,
            visibility_side_all,
            logvar_front_all,
            logvar_side_all,
            uv_right=uv_r_enh,
            conf_right=cr_gated,
            depth_right=depth_right_all,
            visibility_right=visibility_right_all,
            logvar_right=logvar_right_all,
        )
        pts_3d = whittaker_smooth_trajectory(
            np.asarray(pts_3d, dtype=np.float64),
            weights=np.asarray(joint_conf, dtype=np.float64) ** 2,
            lam_accel=4.0,
            lam_jerk=10.0,
        ).astype(np.float32)
        # Adaptive confidence normalization so low-logit checkpoints never zero out stereo_valid
        cf_norm = conf_front_all / np.maximum(1e-4, np.max(conf_front_all, axis=0, keepdims=True).clip(0.25, 1.0))
        cs_norm = conf_side_all / np.maximum(1e-4, np.max(conf_side_all, axis=0, keepdims=True).clip(0.25, 1.0))
        if has_right and visibility_right_all is not None:
            cr_norm = conf_right_all / np.maximum(1e-4, np.max(conf_right_all, axis=0, keepdims=True).clip(0.25, 1.0))
            lat_vis = np.maximum(visibility_side_all, visibility_right_all)
            lat_conf = np.maximum(cs_norm, cr_norm)
            stereo_weight = np.minimum(visibility_front_all, lat_vis) * np.minimum(cf_norm, lat_conf)
            use_r = (visibility_right_all * cr_norm) > (visibility_side_all * cs_norm)
            v_lat = np.where(use_r, uv_right_all[:, :, 1], uv_side_all[:, :, 1])
            v_diff_eval = np.abs(uv_front_all[:, :, 1] - v_lat)
        else:
            stereo_weight = np.minimum(visibility_front_all, visibility_side_all) * np.minimum(cf_norm, cs_norm)
            v_lat = uv_side_all[:, :, 1]
            v_diff_eval = v_diff_raw
        stereo_valid = stereo_weight >= 0.30
        if int(stereo_valid.sum()) >= max(4, int(T * K * 0.05)):
            mean_v_diff_px = float(np.average(v_diff_eval[stereo_valid], weights=stereo_weight[stereo_valid]))
            frame_ok = stereo_valid.sum(axis=1) >= 2
            if int(frame_ok.sum()) >= 3:
                w = np.where(stereo_valid, stereo_weight, 0.0)
                denom = w.sum(axis=1).clip(1e-6)
                vf = (uv_front_all[:, :, 1] * w).sum(axis=1) / denom
                vs = (v_lat * w).sum(axis=1) / denom
                if np.std(vf[frame_ok]) > 1e-3 and np.std(vs[frame_ok]) > 1e-3:
                    v_corr = float(np.corrcoef(vf[frame_ok], vs[frame_ok])[0, 1])
                else:
                    v_corr = 1.0
            else:
                v_corr = 0.0
            gate_passed = bool(mean_v_diff_px < max_v_diff_px and v_corr > 0.82)
        else:
            gate_passed = False

    # 3D trajectory spike cleanup & zero-phase 5-tap Savitzky-Golay smoothing (legacy non-enhanced path)
    if not enhanced:
        for k in range(K):
            b_name = bone_names[k // 2]
            depth = int(bones_meta.get(b_name, {}).get("depth", 1)) if bones_meta else 1
            side_conf_eff = (
                np.maximum(conf_s_clean[:, k], conf_r_clean[:, k])
                if (has_right and conf_r_clean is not None)
                else conf_s_clean[:, k]
            )
            side_valid = side_conf_eff >= 0.45
            if np.any(side_valid) and not np.all(side_valid):
                pts_3d[:, k, 1] = short_gap_fill_1d_or_nd(pts_3d[:, k, 1], ~side_valid, max_gap=3)

            valid_mask = joint_conf[:, k] >= 0.40
            if np.any(valid_mask) and not np.all(valid_mask):
                for dim in (0, 2):
                    pts_3d[:, k, dim] = short_gap_fill_1d_or_nd(pts_3d[:, k, dim], ~valid_mask, max_gap=3)

            if T >= 5:
                # 5-tap symmetric quadratic Savitzky-Golay filter (preserves stride amplitude, removes high-freq noise)
                for dim in range(3):
                    p5 = np.pad(pts_3d[:, k, dim].astype(np.float64), (2, 2), mode="edge")
                    sg = (-3.0 * p5[:-4] + 12.0 * p5[1:-3] + 17.0 * p5[2:-2] + 12.0 * p5[3:-1] - 3.0 * p5[4:]) / 35.0
                    pts_3d[:, k, dim] = sg.astype(np.float32)
                # Light 3-tap Gaussian polish for distal limbs (depth >= 2) when not using enhanced FK solver
                if depth >= 2:
                    for dim in range(3):
                        p3 = np.pad(pts_3d[:, k, dim], (1, 1), mode="edge")
                        pts_3d[:, k, dim] = 0.22 * p3[:-2] + 0.56 * p3[1:-1] + 0.22 * p3[2:]

    classified_meta = classify_rig_bones(bones_meta) if bones_meta else None
    if classified_meta and joint_limits_profile is not None:
        classified_meta = apply_joint_limits_profile(classified_meta, joint_limits_profile)
    if enhanced and classified_meta:
        depth_scale = float(calib.get("depth_scale", max(1e-4, S)))
        frames_out, taxonomy_diag = reconstruct_frames_with_kind_solvers(
            pts_3d=pts_3d.astype(np.float64),
            trust=np.clip(joint_conf.astype(np.float64), 0.01, 1.0),
            bone_names=bone_names,
            classified_bones=classified_meta,
            depth_scale=depth_scale,
            dense_correspondences=dense_correspondences,
            rig_skinning=rig_skinning,
            calib=calib,
        )
        for t in range(T):
            b_map = frames_out[t]["bones"]
            for b_idx, b_name in enumerate(bone_names):
                endpoints = slice(b_idx * 2, b_idx * 2 + 2)
                b_map[b_name]["depth_front_relative"] = depth_front_all[t, endpoints].tolist()
                b_map[b_name]["depth_side_relative"] = depth_side_all[t, endpoints].tolist()
                b_map[b_name]["visibility_front"] = visibility_front_all[t, endpoints].tolist()
                b_map[b_name]["visibility_side"] = visibility_side_all[t, endpoints].tolist()
                b_map[b_name]["depth_std_front"] = np.exp(0.5 * logvar_front_all[t, endpoints]).tolist()
                b_map[b_name]["depth_std_side"] = np.exp(0.5 * logvar_side_all[t, endpoints]).tolist()
                if (
                    has_right
                    and depth_right_all is not None
                    and visibility_right_all is not None
                    and logvar_right_all is not None
                ):
                    b_map[b_name]["depth_right_relative"] = depth_right_all[t, endpoints].tolist()
                    b_map[b_name]["visibility_right"] = visibility_right_all[t, endpoints].tolist()
                    b_map[b_name]["depth_std_right"] = np.exp(0.5 * logvar_right_all[t, endpoints]).tolist()
        return {
            "bone_taxonomy_schema": BONE_TAXONOMY_SCHEMA,
            "depth_visibility_enabled": enhanced,
            "dense_surface_enabled": bool(
                dense_correspondences is not None and rig_skinning is not None and dense_surface_enabled()
            ),
            "gate_passed": gate_passed,
            "mean_epipolar_diff_px": round(mean_v_diff_px, 3),
            "vertical_trajectory_corr": round(v_corr, 4),
            "calibration": calib,
            "bones_meta": classified_meta,
            "joint_limits_profile": joint_limits_profile,
            "taxonomy_diagnostics": taxonomy_diag,
            "frames": frames_out,
        }

    # Top-down hierarchical rigid bone-length projection (parent-first so connected child heads stay locked!)
    topo_order = list(range(len(bone_names)))
    if classified_meta:
        topo_order.sort(key=lambda idx: int(classified_meta.get(bone_names[idx], {}).get("depth", 0)))

    frames_out = []
    for t in range(T):
        b_map: dict[str, Any] = {}
        for b_idx in topo_order:
            b_name = bone_names[b_idx]
            h_pt = pts_3d[t, b_idx * 2].copy()
            t_pt = pts_3d[t, b_idx * 2 + 1].copy()
            if classified_meta and b_name in classified_meta:
                p_name = classified_meta[b_name].get("parent")
                if p_name and p_name in b_map and p_name in classified_meta:
                    rest_h = np.array(classified_meta[b_name].get("rest_head_world", h_pt))
                    rest_pt = np.array(classified_meta[p_name].get("rest_tail_world", h_pt))
                    if float(np.linalg.norm(rest_h - rest_pt)) < 0.015:
                        h_pt = np.array(b_map[p_name]["tail_3d"], dtype=np.float32)
                rest_len = float(classified_meta[b_name].get("rest_length", 0.0))
                if rest_len > 1e-5:
                    vec = t_pt - h_pt
                    norm = float(np.linalg.norm(vec))
                    if norm > 1e-5:
                        t_pt = h_pt + (vec / norm) * rest_len
            b_map[b_name] = {
                "head_3d": [round(float(x), 5) for x in h_pt],
                "tail_3d": [round(float(x), 5) for x in t_pt],
                "confidence": round(float(0.5 * (joint_conf[t, b_idx * 2] + joint_conf[t, b_idx * 2 + 1])), 4),
            }
            if enhanced:
                endpoints = slice(b_idx * 2, b_idx * 2 + 2)
                b_map[b_name]["depth_front_relative"] = depth_front_all[t, endpoints].tolist()
                b_map[b_name]["depth_side_relative"] = depth_side_all[t, endpoints].tolist()
                b_map[b_name]["visibility_front"] = visibility_front_all[t, endpoints].tolist()
                b_map[b_name]["visibility_side"] = visibility_side_all[t, endpoints].tolist()
                b_map[b_name]["depth_std_front"] = np.exp(0.5 * logvar_front_all[t, endpoints]).tolist()
                b_map[b_name]["depth_std_side"] = np.exp(0.5 * logvar_side_all[t, endpoints]).tolist()
                if (
                    has_right
                    and depth_right_all is not None
                    and visibility_right_all is not None
                    and logvar_right_all is not None
                ):
                    b_map[b_name]["depth_right_relative"] = depth_right_all[t, endpoints].tolist()
                    b_map[b_name]["visibility_right"] = visibility_right_all[t, endpoints].tolist()
                    b_map[b_name]["depth_std_right"] = np.exp(0.5 * logvar_right_all[t, endpoints]).tolist()
        frames_out.append({"frame": t, "bones": b_map})

    if classified_meta:
        reconstruct_frame_so3_rotations_from_keypoints(
            frames_out, classified_meta, joint_limits_profile=joint_limits_profile
        )

    return {
        "bone_taxonomy_schema": BONE_TAXONOMY_SCHEMA,
        "depth_visibility_enabled": enhanced,
        "gate_passed": gate_passed,
        "mean_epipolar_diff_px": round(mean_v_diff_px, 3),
        "vertical_trajectory_corr": round(v_corr, 4),
        "calibration": calib,
        "bones_meta": classified_meta,
        "joint_limits_profile": joint_limits_profile,
        "frames": frames_out,
    }


def infer_dual_view_frames(ckpt_path: str, frame_paths: list[Path], custom_backbone: Any = None) -> dict[str, Any]:
    """Runs DINOv2 probe on a sequence of split-screen frames (`1344x768`, `2560x1440`, or `2688x1440`) using
    batched `torch.inference_mode()` + multi-threaded CPU frame decoding to maximize GPU throughput.
    Supports both 2-view (`[Front | Side]`) and 3-view (`[Left | Front | Right]`) studio calibrations.
    """
    require_torch()
    configure_torch_gpu_acceleration()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    non_blocking = device.type == "cuda"
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    bone_names: list[str] = ckpt["bone_names"]
    bones_meta: dict[str, Any] | None = ckpt.get("bones_meta")
    joint_limits_profile, _ = resolve_joint_limits_profile_from_paths(
        ckpt_path,
        frame_paths[0] if frame_paths else None,
        fallback_profile=ckpt.get("joint_limits_profile") if isinstance(ckpt, dict) else None,
    )
    if isinstance(bones_meta, dict) and joint_limits_profile is not None:
        bones_meta = apply_joint_limits_profile(bones_meta, joint_limits_profile)
    if ckpt.get("reader_contract") == "monster-reader-v3" and solver_mode() == "reprojection_v3":
        from video2rig_pipeline import infer_v3_frames

        v3_ckpt = {
            **ckpt,
            "bones_meta": bones_meta if isinstance(bones_meta, dict) else ckpt.get("bones_meta"),
            "joint_limits_profile": joint_limits_profile,
        }
        return infer_v3_frames(v3_ckpt, frame_paths, custom_backbone)
    calib: dict[str, Any] = ckpt["calibration"]
    num_views = int(ckpt.get("num_views", calib.get("num_views", 3 if len(calib.get("view_order", ())) == 3 else 2)))
    default_order = ("left", "front", "right") if num_views == 3 else ("front", "side")
    view_order = tuple(ckpt.get("view_order", calib.get("view_order", default_order)))
    view_id_map = {"front": 0, "side": 1, "left": 1, "right": 2}
    panel_view_ids = [view_id_map[v] for v in view_order]

    W, H = float(calib["panel_width"]), float(calib["panel_height"])
    W_int, H_int = int(W), int(H)
    pad_top, pad_bottom, pad_left, pad_right = dinov2_panel_padding(W_int, H_int)
    W_pad = W + float(pad_left + pad_right)
    H_pad = H + float(pad_top + pad_bottom)

    enhanced = features_enabled() and bool(ckpt.get("depth_visibility_enabled", False))
    if enhanced and "aux_state_dict" not in ckpt:
        raise ValueError("Enhanced checkpoint is missing its auxiliary head")
    if features_enabled() and not enhanced:
        warnings.warn("Legacy checkpoint: depth/visibility unavailable until retraining; using original 2D pipeline.")
    dense_enabled = (
        enhanced
        and dense_surface_enabled()
        and bool(ckpt.get("dense_surface_enabled", False))
        and "dense_head_state_dict" in ckpt
    )
    rig_skinning = ckpt.get("rig_skinning") if dense_enabled else None
    is_v3_ckpt = ckpt.get("reader_contract") == "monster-reader-v3"
    model = MonsterDINOv2PoseProbe(
        num_keypoints=ckpt["num_keypoints"],
        custom_backbone=custom_backbone,
        backbone_name=ckpt.get("backbone_name", "dinov2_vitb14_reg"),
        enable_depth_visibility=enhanced,
        num_views=num_views,
        enable_dense_surface=dense_enabled or is_v3_ckpt,
        reader_v3=is_v3_ckpt,
        num_bones=len(bone_names),
    ).to(device)
    load_probe_weights(model, ckpt)
    model.eval()

    T = len(frame_paths)
    K = ckpt["num_keypoints"]
    uv_front_all = np.zeros((T, K, 2), dtype=np.float32)
    uv_side_all = np.zeros((T, K, 2), dtype=np.float32)
    conf_front_all = np.zeros((T, K), dtype=np.float32)
    conf_side_all = np.zeros((T, K), dtype=np.float32)
    uv_right_all = np.zeros((T, K, 2), dtype=np.float32) if num_views == 3 else None
    conf_right_all = np.zeros((T, K), dtype=np.float32) if num_views == 3 else None
    aux_keys = [
        "depth_front_all",
        "depth_side_all",
        "visibility_front_all",
        "visibility_side_all",
        "logvar_front_all",
        "logvar_side_all",
    ]
    if num_views == 3:
        aux_keys.extend(["depth_right_all", "visibility_right_all", "logvar_right_all"])
    aux_arrays = {key: np.zeros((T, K), dtype=np.float32) for key in aux_keys} if enhanced else {}
    dense_correspondences: list[dict[str, np.ndarray]] | None = (
        [] if (dense_enabled and rig_skinning is not None) else None
    )

    def _load_frame_panels(fp: Path) -> tuple[Any, ...]:
        with Image.open(fp) as raw_im:
            im = raw_im.convert("RGB")
        if im.size != (W_int * num_views, H_int):
            raise ValueError(
                f"Frame {fp.name} resolution {im.width}x{im.height} does not match checkpoint calibration {W_int * num_views}x{H_int}."
            )
        return tuple(
            preprocess_panel_crop(im.crop((p_idx * W_int, 0, (p_idx + 1) * W_int, H_int)), augment=False)
            for p_idx in range(num_views)
        )

    batch_frames = max(1, int(os.environ.get("MONSTER_INFER_BATCH_FRAMES", "8")))
    decode_workers = min(8, max(2, (os.cpu_count() or 4) // 2))
    use_amp = device.type == "cuda"
    with torch.inference_mode(), ThreadPoolExecutor(max_workers=decode_workers) as pool:
        for start_t in range(0, T, batch_frames):
            end_t = min(T, start_t + batch_frames)
            chunk_paths = frame_paths[start_t:end_t]
            panel_tuples = list(pool.map(_load_frame_panels, chunk_paths))
            chunk_len = len(panel_tuples)
            tensors = [tensor for p_tuple in panel_tuples for tensor in p_tuple]
            batch = torch.stack(tensors, dim=0)
            if non_blocking:
                batch = batch.pin_memory()
            batch = batch.to(device, non_blocking=non_blocking)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                if enhanced:
                    view_ids = torch.tensor(panel_view_ids * chunk_len, device=device, dtype=torch.long)
                    coords_norm, conf, _, auxiliary = model(batch, view_ids, return_aux=True)
                    for prefix, key in (
                        ("depth", "depth"),
                        ("visibility", "visibility_logits"),
                        ("logvar", "depth_logvar"),
                    ):
                        values = auxiliary[key].float()
                        if prefix == "visibility":
                            values = torch.sigmoid(values)
                        vals_np = values.cpu().numpy().reshape(chunk_len, num_views, K)
                        for p_idx, v_name in enumerate(view_order):
                            target_view = "side" if v_name == "left" else v_name
                            aux_arrays[f"{prefix}_{target_view}_all"][start_t:end_t] = vals_np[:, p_idx, :]
                    if (
                        dense_correspondences is not None
                        and rig_skinning is not None
                        and "dense_mask_logits" in auxiliary
                    ):
                        H_hm, W_hm = (
                            int(auxiliary["dense_mask_logits"].shape[-2]),
                            int(auxiliary["dense_mask_logits"].shape[-1]),
                        )
                        d_mask_np = (
                            torch.sigmoid(auxiliary["dense_mask_logits"].float())
                            .cpu()
                            .numpy()
                            .reshape(chunk_len, num_views, H_hm, W_hm)
                        )
                        d_xyz_np = (
                            auxiliary["dense_rest_xyz"]
                            .float()
                            .cpu()
                            .numpy()
                            .reshape(chunk_len, num_views, 3, H_hm, W_hm)
                        )
                        d_logvar_np = (
                            auxiliary["dense_logvar"].float().cpu().numpy().reshape(chunk_len, num_views, H_hm, W_hm)
                        )
                        chunk_dense_views = {
                            v_name: {
                                "mask": d_mask_np[:, p_idx],
                                "rest_xyz": d_xyz_np[:, p_idx],
                                "logvar": d_logvar_np[:, p_idx],
                            }
                            for p_idx, v_name in enumerate(view_order)
                        }
                        dense_correspondences.extend(
                            match_dense_surface_correspondences(chunk_dense_views, rig_skinning, calib)
                        )
                else:
                    coords_norm, conf, _ = model(batch)
            coords_np = coords_norm.float().cpu().numpy().reshape(chunk_len, num_views, K, 2)
            conf_np = conf.float().cpu().numpy().reshape(chunk_len, num_views, K)

            for p_idx, v_name in enumerate(view_order):
                u_px = coords_np[:, p_idx, :, 0] * W_pad - float(pad_left)
                v_px = coords_np[:, p_idx, :, 1] * H_pad - float(pad_top)
                if v_name == "front":
                    uv_front_all[start_t:end_t, :, 0] = u_px
                    uv_front_all[start_t:end_t, :, 1] = v_px
                    conf_front_all[start_t:end_t] = conf_np[:, p_idx, :]
                elif v_name in ("side", "left"):
                    uv_side_all[start_t:end_t, :, 0] = u_px
                    uv_side_all[start_t:end_t, :, 1] = v_px
                    conf_side_all[start_t:end_t] = conf_np[:, p_idx, :]
                elif v_name == "right" and uv_right_all is not None and conf_right_all is not None:
                    uv_right_all[start_t:end_t, :, 0] = u_px
                    uv_right_all[start_t:end_t, :, 1] = v_px
                    conf_right_all[start_t:end_t] = conf_np[:, p_idx, :]

    K_base = 2 * len(bone_names)
    if K > K_base:
        uv_front_all = uv_front_all[:, :K_base, :]
        uv_side_all = uv_side_all[:, :K_base, :]
        conf_front_all = conf_front_all[:, :K_base]
        conf_side_all = conf_side_all[:, :K_base]
        if uv_right_all is not None:
            uv_right_all = uv_right_all[:, :K_base, :]
        if conf_right_all is not None:
            conf_right_all = conf_right_all[:, :K_base]
        for k_aux in list(aux_arrays.keys()):
            aux_arrays[k_aux] = aux_arrays[k_aux][:, :K_base]
    res_legacy = evaluate_epipolar_consistency_and_triangulate(
        uv_front_all=uv_front_all,
        uv_side_all=uv_side_all,
        conf_front_all=conf_front_all,
        conf_side_all=conf_side_all,
        calib=calib,
        bone_names=bone_names,
        bones_meta=bones_meta,
        uv_right_all=uv_right_all,
        conf_right_all=conf_right_all,
        dense_correspondences=dense_correspondences,
        rig_skinning=rig_skinning,
        joint_limits_profile=joint_limits_profile,
        **aux_arrays,
    )
    res_legacy["pipeline_feature_flags"] = pipeline_feature_flags()
    return res_legacy


def reconstruct_frame_so3_rotations_from_keypoints(
    frames_pred: list[dict[str, Any]],
    bones_meta: dict[str, Any] | None,
    gt_first_frame_bones: dict[str, Any] | None = None,
    joint_limits_profile: dict[str, Any] | None = None,
) -> None:
    """Reconstructs each bone's 3x3 world rotation matrix `rot_mat_world` in parent-to-child
    topological order using Bounded Local-Euler + Multi-Child Observability & Rigid Child-Head
    Lever-Arm Solver (`solve_bounded_bone_rotation_matrix`) followed by 5-frame Quaternion
    Savitzky-Golay temporal filtering (`smooth_rotation_matrices_savgol`).
    """
    from studio_bpy_worker import (
        minimum_swing_matrix_numpy,
        smooth_rotation_matrices_savgol,
        solve_bounded_bone_rotation_matrix,
    )

    if not frames_pred:
        return
    if all("rot_mat_world" in b_info for b_info in frames_pred[0]["bones"].values()):
        return
    bone_names = list(frames_pred[0]["bones"].keys())
    topo_names = list(bone_names)
    meta_dict: dict[str, Any] = classify_rig_bones({b: dict((bones_meta or {}).get(b, {})) for b in bone_names})
    if joint_limits_profile is not None:
        meta_dict = apply_joint_limits_profile(meta_dict, joint_limits_profile)
    topo_names.sort(key=lambda b: int(meta_dict.get(b, {}).get("depth", 0)))

    # Always reconstruct children_map from parent links so legacy metadata without "children" works!
    children_map: dict[str, list[str]] = {b: [] for b in bone_names}
    for b in bone_names:
        p = meta_dict[b].get("parent")
        if p and p in children_map:
            children_map[p].append(b)
    for b in bone_names:
        meta_dict[b]["children"] = children_map[b]

    rest_R: dict[str, np.ndarray] = {}
    for b in bone_names:
        info = meta_dict[b]
        if "rest_rot_mat_world" in info:
            rest_R[b] = np.array(info["rest_rot_mat_world"], dtype=np.float64)
        elif "rest_head_world" in info and "rest_tail_world" in info:
            v0 = np.array(info["rest_tail_world"], dtype=np.float64) - np.array(
                info["rest_head_world"], dtype=np.float64
            )
            d0 = v0 / max(1e-8, float(np.linalg.norm(v0)))
            if gt_first_frame_bones and b in gt_first_frame_bones and "rot_mat_world" in gt_first_frame_bones[b]:
                R_f0 = np.array(gt_first_frame_bones[b]["rot_mat_world"], dtype=np.float64)
                v_f0 = np.array(gt_first_frame_bones[b]["tail_3d"], dtype=np.float64) - np.array(
                    gt_first_frame_bones[b]["head_3d"], dtype=np.float64
                )
                S_back = minimum_swing_matrix_numpy(v_f0, d0)
                rest_R[b] = S_back @ R_f0
            else:
                rest_R[b] = _build_default_rest_rot_matrix(d0)
        else:
            rest_R[b] = np.eye(3, dtype=np.float64)

    T = len(frames_pred)
    solved_seq: dict[str, np.ndarray] = {b: np.zeros((T, 3, 3), dtype=np.float64) for b in bone_names}
    prev_ry_map: dict[str, float] = {}

    for t, frame_item in enumerate(frames_pred):
        b_dict = frame_item["bones"]
        curr_ry_map: dict[str, float] = {}
        posed_R: dict[str, np.ndarray] = {}
        for b in topo_names:
            p = meta_dict[b].get("parent")
            if p and p in posed_R and p in rest_R:
                R_init = posed_R[p] @ (rest_R[p].T @ rest_R[b])
            else:
                R_init = rest_R[b]
            if b not in b_dict:
                posed_R[b] = R_init
                solved_seq[b][t] = R_init
                continue
            R_final, ry_best = solve_bounded_bone_rotation_matrix(
                b_name=b,
                R_init=R_init,
                frame_bones=b_dict,
                bones_meta=meta_dict,
                rest_R=rest_R,
                children_map=children_map,
                curr_ry_map=curr_ry_map,
                prev_ry_map=prev_ry_map,
            )
            posed_R[b] = R_final
            curr_ry_map[b] = ry_best
            prev_ry_map[b] = ry_best
            solved_seq[b][t] = R_final

    if T >= 5:
        for b in topo_names:
            depth = int(meta_dict[b].get("depth", 1))
            passes = 1 if depth >= 2 else 0
            solved_seq[b] = smooth_rotation_matrices_savgol(solved_seq[b], gaussian_passes=passes)

    for t, frame_item in enumerate(frames_pred):
        b_dict = frame_item["bones"]
        for b in topo_names:
            if b in b_dict:
                b_dict[b]["rot_mat_world"] = [[round(float(x), 5) for x in row] for row in solved_seq[b][t]]


def evaluate_stage4_studio_exam(ckpt_path: str, exam_dir: str, out_report: str) -> dict[str, Any]:
    """Runs the trained DINOv2 probe on the 96-frame Studio Exam sequence, reconstructs 3D
    joint trajectories (`exam_pred_traj.json`) and Full SO(3) rotation matrices, and computes BOTH:
      1. `directional_mpjre_deg` (3D bone vector pointing error, < 3.5 deg gate)
      2. `full_rot_mpjre_deg` & `non_leaf_full_rot_mpjre_deg` (Full SO(3) geodesic rotation error
         including Axial Twist / Roll: `arccos((Tr(R_gt^T R_pred) - 1) / 2)`).
    """
    exam_path = Path(exam_dir)
    with open(exam_path / "exam_gt.json", "r", encoding="utf-8") as f:
        gt_data = json.load(f)

    ckpt_meta = None
    ckpt_limits_profile = None
    if HAS_TORCH and Path(ckpt_path).exists():
        ckpt_obj = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        ckpt_meta = ckpt_obj.get("bones_meta")
        ckpt_limits_profile = ckpt_obj.get("joint_limits_profile")
    joint_limits_profile, _ = resolve_joint_limits_profile_from_paths(
        ckpt_path,
        exam_dir,
        fallback_profile=ckpt_limits_profile or gt_data.get("joint_limits_profile"),
    )
    if ckpt_meta is None and isinstance(gt_data.get("bones_meta"), dict):
        ckpt_meta = gt_data["bones_meta"]
    if isinstance(ckpt_meta, dict) and joint_limits_profile is not None:
        ckpt_meta = apply_joint_limits_profile(ckpt_meta, joint_limits_profile)

    frame_files = [exam_path / "exam_frames" / item["image"] for item in gt_data["frames"]]
    pred_res = infer_dual_view_frames(ckpt_path, frame_files)

    first_gt_bones = gt_data["frames"][0]["bones"] if gt_data.get("frames") else None
    reconstruct_frame_so3_rotations_from_keypoints(
        pred_res["frames"], ckpt_meta, first_gt_bones, joint_limits_profile=joint_limits_profile
    )

    pred_traj_path = exam_path / "exam_pred_traj.json"
    with open(pred_traj_path, "w", encoding="utf-8") as f:
        json.dump(pred_res, f, indent=2, ensure_ascii=False)

    # Reconstruct parent->children map so legacy ckpt_meta without "children" never marks all bones as leaves
    all_bones = list(gt_data["frames"][0]["bones"].keys()) if gt_data.get("frames") else []
    has_children: set[str] = set()
    if ckpt_meta:
        for b, info in ckpt_meta.items():
            if info.get("children"):
                has_children.add(b)
            p = info.get("parent")
            if p:
                has_children.add(p)
    leaf_bones: set[str] = {b for b in all_bones if b not in has_children} if ckpt_meta else set()

    dir_errors: dict[str, list[float]] = {}
    full_rot_errors: dict[str, list[float]] = {}
    non_leaf_rot_errors: dict[str, list[float]] = {}

    for f_gt, f_pred in zip(gt_data["frames"], pred_res["frames"]):
        for b_name, b_gt in f_gt["bones"].items():
            b_pr = f_pred["bones"][b_name]
            v_gt = np.array(b_gt["tail_3d"], dtype=np.float64) - np.array(b_gt["head_3d"], dtype=np.float64)
            v_pr = np.array(b_pr["tail_3d"], dtype=np.float64) - np.array(b_pr["head_3d"], dtype=np.float64)
            n_gt = float(np.linalg.norm(v_gt))
            n_pr = float(np.linalg.norm(v_pr))
            if n_gt > 1e-5 and n_pr > 1e-5:
                cos_sim = float(np.clip(np.dot(v_gt / n_gt, v_pr / n_pr), -1.0, 1.0))
                ang_deg = math.degrees(math.acos(cos_sim))
                dir_errors.setdefault(b_name, []).append(ang_deg)

            if "rot_mat_world" in b_gt and "rot_mat_world" in b_pr:
                R_gt = np.array(b_gt["rot_mat_world"], dtype=np.float64)
                R_pr = np.array(b_pr["rot_mat_world"], dtype=np.float64)
                tr = float(np.clip((np.trace(R_gt.T @ R_pr) - 1.0) * 0.5, -1.0, 1.0))
                so3_deg = math.degrees(math.acos(tr))
                full_rot_errors.setdefault(b_name, []).append(so3_deg)
                if b_name not in leaf_bones:
                    non_leaf_rot_errors.setdefault(b_name, []).append(so3_deg)

    per_bone_dir = {k: round(float(np.mean(v)), 3) for k, v in dir_errors.items()}
    per_bone_full = {k: round(float(np.mean(v)), 3) for k, v in full_rot_errors.items()}
    per_bone_non_leaf = {k: round(float(np.mean(v)), 3) for k, v in non_leaf_rot_errors.items()}

    dir_mpjre = round(float(np.mean(list(per_bone_dir.values()))), 3) if per_bone_dir else 999.0
    dir_max = round(float(np.max(list(per_bone_dir.values()))), 3) if per_bone_dir else 999.0
    full_mpjre = round(float(np.mean(list(per_bone_full.values()))), 3) if per_bone_full else dir_mpjre
    full_max = round(float(np.max(list(per_bone_full.values()))), 3) if per_bone_full else dir_max
    non_leaf_mpjre = round(float(np.mean(list(per_bone_non_leaf.values()))), 3) if per_bone_non_leaf else full_mpjre

    exam_passed = (dir_mpjre < 3.5) and (dir_max < 8.0) and (non_leaf_mpjre < 3.5)

    auxiliary_depth_errors = []
    calib_pred = pred_res.get("calibration") or {}
    if pred_res.get("depth_visibility_enabled") and "center" in calib_pred and "depth_scale" in calib_pred:
        cx, cy, _ = calib_pred["center"]
        depth_scale = float(calib_pred["depth_scale"])
        for f_gt, f_pred in zip(gt_data["frames"], pred_res["frames"]):
            for name, gt_bone in f_gt["bones"].items():
                predicted = f_pred["bones"].get(name, {})
                if "depth_front_relative" not in predicted or "depth_side_relative" not in predicted:
                    continue
                for endpoint_index, endpoint in enumerate(("head", "tail")):
                    x, y, _ = gt_bone[f"{endpoint}_3d"]
                    auxiliary_depth_errors.extend(
                        (
                            abs(predicted["depth_front_relative"][endpoint_index] - (y - cy) / depth_scale),
                            abs(predicted["depth_side_relative"][endpoint_index] - (cx - x) / depth_scale),
                        )
                    )
                    if "depth_right_relative" in predicted:
                        auxiliary_depth_errors.append(
                            abs(predicted["depth_right_relative"][endpoint_index] - (x - cx) / depth_scale)
                        )
    stratified = compute_stratified_motion_metrics(pred_res["frames"], gt_data["frames"], ckpt_meta or {})
    primary_stats = stratified.get("primary_bones", {})

    report = {
        "bone_taxonomy_schema": BONE_TAXONOMY_SCHEMA,
        "depth_mae_relative": float(np.mean(auxiliary_depth_errors)) if auxiliary_depth_errors else None,
        "depth_visibility_enabled": pred_res.get("depth_visibility_enabled", False),
        "feature_version": FEATURE_VERSION,
        "exam_passed": exam_passed,
        "mpjre_deg": dir_mpjre,
        "max_bone_error_deg": dir_max,
        "directional_mpjre_deg": dir_mpjre,
        "directional_max_bone_deg": dir_max,
        "full_rot_mpjre_deg": full_mpjre,
        "full_rot_max_bone_deg": full_max,
        "non_leaf_full_rot_mpjre_deg": non_leaf_mpjre,
        "primary_directional_mpjre_deg": primary_stats.get("direction_mean_deg", dir_mpjre),
        "primary_directional_max_bone_deg": primary_stats.get("direction_max_bone_deg", dir_max),
        "primary_non_leaf_full_rot_mpjre_deg": primary_stats.get("nonleaf_rot_mean_deg", non_leaf_mpjre),
        "metrics_by_kind": stratified.get("by_kind", {}),
        "epipolar_gate_passed": pred_res["gate_passed"],
        "pred_traj_json": str(pred_traj_path),
        "per_bone_mean_deg": per_bone_dir,
        "per_bone_directional_deg": per_bone_dir,
        "per_bone_full_rot_deg": per_bone_full,
    }
    with open(out_report, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(
        f"[Stage 4 Studio Exam] Passed={exam_passed} | Dir MPJRE={dir_mpjre:.2f}° (Max={dir_max:.2f}°) | "
        f"Full SO(3) MPJRE={full_mpjre:.2f}° (Non-Leaf={non_leaf_mpjre:.2f}°, Max={full_max:.2f}°)"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="DINOv2 Probe Trainer, Exam Evaluator & 3D Triangulator")
    parser.add_argument("--mode", required=True, choices=["train", "exam", "infer", "triangulate_video"])
    parser.add_argument("--synth_dir", help="Stage 2 synthetic dataset directory")
    parser.add_argument("--meta_path", help="Path to studio_rig_meta.json")
    parser.add_argument("--ckpt_path", required=True, help="Path to dinov2_head.pt")
    parser.add_argument("--exam_dir", help="Stage 4 exam sequence directory")
    parser.add_argument("--video_frames_dir", help="Directory of extracted video frames for Stage 5/6")
    parser.add_argument("--out_json", help="Output JSON report or 3D trajectory file")
    parser.add_argument(
        "--contact_events", help="Reviewed action-scoped contact event JSON; bound to the exact input trajectory"
    )
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--training_config", help="JSON object overriding MONSTER_* training settings")
    parser.add_argument(
        "--init_checkpoint", help="Optional compatible head or fine-tuned checkpoint to initialize from"
    )
    parser.add_argument("--batch_size", type=int, help="Micro-batch size; default 2")
    parser.add_argument("--progress_file", help="Path to write training progress JSON")
    parser.add_argument("--monster_id", help="Optional character/monster ID for scoped progress tracking")
    parser.add_argument("--job_id", help="Optional active job ID for scoped progress tracking")
    args = parser.parse_args()

    if args.mode == "train":
        train_monster_dinov2_probe(
            args.synth_dir,
            args.meta_path,
            args.ckpt_path,
            epochs=args.epochs,
            progress_file=args.progress_file,
            batch_size=args.batch_size,
            init_checkpoint=args.init_checkpoint,
            training_config=json.loads(args.training_config) if args.training_config else None,
            monster_id=args.monster_id,
            job_id=args.job_id,
        )
    elif args.mode == "exam":
        evaluate_stage4_studio_exam(args.ckpt_path, args.exam_dir, args.out_json)
    elif args.mode in ("infer", "triangulate_video"):
        frames = sorted(Path(args.video_frames_dir).glob("*.jpg")) + sorted(Path(args.video_frames_dir).glob("*.png"))
        res = infer_dual_view_frames(args.ckpt_path, frames)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2, ensure_ascii=False)
        print(
            f"[Stage 5/6 Triangulation] GatePassed={res['gate_passed']} "
            f"(mean_v_diff={res.get('mean_epipolar_diff_px')}px, corr={res.get('vertical_trajectory_corr')})"
        )


if __name__ == "__main__":
    main()
