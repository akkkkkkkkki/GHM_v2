"""Visual + metric-3D (`cam0`) target patch extractor and interleaved prompt splicer.

Implements:
1. Resolution-agnostic continuous 2D SinCos positional encoding for `(u, v) in [0, 1]^2`,
   shared between panoramic `scene_tokens` and localized `<TGT_k>` visual targets.
2. Osprey / 3D-VLA style 1-token foreground-guided local RoI cross-attention (`QK-RMSNorm`
   + learnable zero-value sink) that supports BOTH 2D click points `(u, v)` and optional
   2D bounding boxes `[u1, v1, u2, v2]`, filtering out background depth bleeding at box corners.
3. LayerNorm-aligned gated residual splicing onto `"object A" / "object B"` referent token
   spans inside T5 text sequences, plus explicit masked target tokens for span-free prompts.
"""
from __future__ import annotations

import math
import re
import torch
import torch.nn as nn
import torch.nn.functional as F


REFERENT_LETTERS = "ABCDEFGH"
INLINE_TARGET_TAG_RE = re.compile(r"<\s*(?:target|tgt|obj|object)[_\s]*(\d+)\s*>", re.IGNORECASE)


def build_2d_sincos_pos_embed(
    coords_uv: torch.Tensor,
    embed_dim: int,
    temperature: float = 10000.0,
) -> torch.Tensor:
    """Continuous 2D sinusoidal positional encoding for normalized `(u, v) in [0, 1]^2`.

    Args:
        coords_uv: `(..., 2)` tensor in `[0, 1]`.
        embed_dim: output feature dimension (must be divisible by 4).
    """
    if embed_dim % 4 != 0:
        raise ValueError(f"embed_dim must be divisible by 4 for 2D SinCos PE, got {embed_dim}")
    orig_dtype = coords_uv.dtype
    uv = coords_uv.float() * (2.0 * math.pi)
    quarter = embed_dim // 4
    omega = torch.arange(quarter, device=coords_uv.device, dtype=torch.float32) / float(quarter)
    omega = 1.0 / (temperature ** omega)

    u = uv[..., 0:1] * omega
    v = uv[..., 1:2] * omega
    pe = torch.cat([torch.sin(u), torch.cos(u), torch.sin(v), torch.cos(v)], dim=-1)
    return pe.to(dtype=orig_dtype)


def build_patch_grid_uv(
    grid_h: int,
    grid_w: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return `(1, grid_h * grid_w, 2)` patch-center normalized `(u, v)` coordinates."""
    ys = (torch.arange(grid_h, device=device, dtype=torch.float32) + 0.5) / float(max(grid_h, 1))
    xs = (torch.arange(grid_w, device=device, dtype=torch.float32) + 0.5) / float(max(grid_w, 1))
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    uv = torch.stack([xx, yy], dim=-1).reshape(1, grid_h * grid_w, 2)
    return uv.to(dtype=dtype)


def fourier_encode_3d(xyz: torch.Tensor, num_bands: int = 6) -> torch.Tensor:
    """Encode metric 3D `cam0` coordinates `(..., 3)` into `(..., 3 + 6 * num_bands)`."""
    orig_dtype = xyz.dtype
    x = xyz.float()
    freqs = (2.0 ** torch.arange(num_bands, device=xyz.device, dtype=torch.float32)) * math.pi
    scaled = x[..., None] * freqs  # (..., 3, B)
    flat = scaled.reshape(*x.shape[:-1], 3 * num_bands)
    out = torch.cat([x, torch.sin(flat), torch.cos(flat)], dim=-1)
    return out.to(dtype=orig_dtype)


def resolve_multi_object_coord_xyz(
    *,
    batch_size: int,
    device: torch.device,
    coord_xyz: torch.Tensor | None = None,
    coord_xyz_mask: torch.Tensor | None = None,
    coord_ratio: torch.Tensor | None = None,
    coord_mask: torch.Tensor | None = None,
    scene_xyz_resized: torch.Tensor | None = None,
    scene_valid_hw: torch.Tensor | None = None,
    patch_radius: int = 2,
    depth_inlier_tol_m: float = 0.08,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Resolve `(B, K, 3)` metric `cam0` 3D object coordinates and `(B, K)` validity mask.

    Priority:
      1. Explicit `coord_xyz` `(B, K, 3)` (in `cam0` meters) if provided — enables direct
         multi-object 3D coordinate injection and counterfactual swap/shift at inference.
      2. Lifting `K` 2D slots `coord_ratio` `(B, K, 2)` from `scene_xyz_resized` while
         respecting per-sample `scene_valid_hw` (unpadded H, W in mixed-aspect batches)
         and filtering depth holes / background edge bleeding in a `(2r+1)x(2r+1)` patch.
    """
    B = int(batch_size)
    if coord_xyz is not None:
        xyz = coord_xyz.to(device=device, dtype=torch.float32)
        if xyz.ndim == 1:
            xyz = xyz.view(1, 1, -1).expand(B, 1, -1)
        elif xyz.ndim == 2:
            if xyz.shape[0] == B and xyz.shape[1] == 3 and B != 3:
                xyz = xyz[:, None, :]
            elif B == 1 and xyz.shape[1] == 3:
                xyz = xyz[None, :, :]
            elif xyz.shape[0] == B and xyz.shape[1] == 3:
                xyz = xyz[:, None, :]
            else:
                xyz = xyz[None, :, :].expand(B, -1, -1)
        if xyz.shape[0] == 1 and B > 1:
            xyz = xyz.expand(B, -1, -1)
        if xyz.ndim != 3 or xyz.shape[0] != B or xyz.shape[2] != 3:
            raise ValueError(f"Expected coord_xyz shape (B, K, 3) for B={B}, got {tuple(xyz.shape)}")
        K = xyz.shape[1]
        finite_ok = torch.isfinite(xyz).all(dim=-1) & (xyz.abs().sum(dim=-1) < 50.0)
        raw_mask = coord_xyz_mask if coord_xyz_mask is not None else coord_mask
        if raw_mask is None:
            valid = finite_ok
        else:
            m = raw_mask.to(device=device, dtype=torch.bool)
            if m.ndim == 1:
                m = m[:, None] if (m.shape[0] == B and K == 1) else m[None, :].expand(B, -1)
            if m.shape[0] == 1 and B > 1:
                m = m.expand(B, -1)
            if m.shape != (B, K):
                raise ValueError(f"Expected coord_xyz_mask shape {(B, K)}, got {tuple(m.shape)}")
            valid = m & finite_ok
        xyz_clean = torch.where(valid[..., None], xyz, torch.zeros_like(xyz))
        return xyz_clean, valid

    if coord_ratio is None or scene_xyz_resized is None:
        return (
            torch.zeros((B, 0, 3), device=device, dtype=torch.float32),
            torch.zeros((B, 0), device=device, dtype=torch.bool),
        )

    uv = coord_ratio.to(device=device, dtype=torch.float32)
    if uv.ndim == 1:
        uv = uv.view(1, 1, 2).expand(B, 1, 2)
    elif uv.ndim == 2:
        if uv.shape[0] == B and uv.shape[1] == 2 and B != 2:
            uv = uv[:, None, :]
        elif B == 1 and uv.shape[1] == 2:
            uv = uv[None, :, :]
        elif uv.shape[0] == B and uv.shape[1] == 2:
            uv = uv[:, None, :]
        else:
            uv = uv[None, :, :].expand(B, -1, -1)
    if uv.shape[0] == 1 and B > 1:
        uv = uv.expand(B, -1, -1)
    if uv.ndim != 3 or uv.shape[0] != B or uv.shape[2] != 2:
        raise ValueError(f"Expected coord_ratio shape (B, K, 2) for B={B}, got {tuple(uv.shape)}")

    K = uv.shape[1]
    if K == 0:
        return (
            torch.zeros((B, 0, 3), device=device, dtype=torch.float32),
            torch.zeros((B, 0), device=device, dtype=torch.bool),
        )

    if coord_mask is None:
        uv_valid = torch.isfinite(uv).all(dim=-1)
    else:
        m = coord_mask.to(device=device, dtype=torch.bool)
        if m.ndim == 1:
            m = m[:, None] if (m.shape[0] == B and K == 1) else m[None, :].expand(B, -1)
        if m.shape[0] == 1 and B > 1:
            m = m.expand(B, -1)
        if m.shape != (B, K):
            raise ValueError(f"Expected coord_mask shape {(B, K)}, got {tuple(m.shape)}")
        uv_valid = m & torch.isfinite(uv).all(dim=-1)

    xyz_map = scene_xyz_resized.to(device=device, dtype=torch.float32)
    if xyz_map.ndim == 4 and xyz_map.shape[-1] == 3 and xyz_map.shape[1] != 3:
        xyz_map = xyz_map.permute(0, 3, 1, 2).contiguous()
    if xyz_map.ndim != 4 or xyz_map.shape[0] != B or xyz_map.shape[1] != 3:
        raise ValueError(f"Expected scene_xyz_resized (B,3,H,W), got {tuple(xyz_map.shape)}")
    _, _, H_pad, W_pad = xyz_map.shape

    if scene_valid_hw is not None:
        vhw = scene_valid_hw.to(device=device, dtype=torch.float32)
        if vhw.shape != (B, 2):
            vhw = torch.tensor([[H_pad, W_pad]], device=device, dtype=torch.float32).expand(B, 2)
        valid_h = vhw[:, 0].clamp(1.0, float(H_pad))
        valid_w = vhw[:, 1].clamp(1.0, float(W_pad))
    else:
        valid_h = torch.full((B,), float(H_pad), device=device, dtype=torch.float32)
        valid_w = torch.full((B,), float(W_pad), device=device, dtype=torch.float32)

    uv_clamped = torch.where(uv_valid[..., None], uv.clamp(0.0, 0.9999), torch.zeros_like(uv))
    cx_px = torch.round(uv_clamped[..., 0] * (valid_w[:, None] - 1.0)).long()  # (B, K)
    cy_px = torch.round(uv_clamped[..., 1] * (valid_h[:, None] - 1.0)).long()  # (B, K)

    r = max(int(patch_radius), 0)
    offs = torch.arange(-r, r + 1, device=device, dtype=torch.long)
    dy, dx = torch.meshgrid(offs, offs, indexing="ij")
    P = (2 * r + 1) ** 2
    dist2 = (dx.reshape(-1).float() ** 2 + dy.reshape(-1).float() ** 2)  # (P,)
    mid_idx = P // 2

    max_x = (valid_w[:, None, None].long() - 1).clamp_min(0)
    max_y = (valid_h[:, None, None].long() - 1).clamp_min(0)
    px = (cx_px[:, :, None] + dx.reshape(1, 1, P)).clamp(min=0)
    py = (cy_px[:, :, None] + dy.reshape(1, 1, P)).clamp(min=0)
    px = torch.minimum(px, max_x)
    py = torch.minimum(py, max_y)

    flat_idx = py * W_pad + px  # (B, K, P)
    xyz_flat = xyz_map.reshape(B, 3, H_pad * W_pad)
    gather_idx = flat_idx.reshape(B, 1, K * P).expand(B, 3, K * P)
    patch_xyz = torch.gather(xyz_flat, dim=2, index=gather_idx).reshape(B, 3, K, P).permute(0, 2, 3, 1).contiguous()  # (B, K, P, 3)

    finite_pts = torch.isfinite(patch_xyz).all(dim=-1)
    patch_xyz = torch.where(finite_pts[..., None], patch_xyz, torch.zeros_like(patch_xyz))
    pts_ok = finite_pts & (patch_xyz[..., 2] > 1e-4) & (patch_xyz.abs().sum(dim=-1) < 50.0)  # (B, K, P)
    any_ok = pts_ok.any(dim=-1) & uv_valid  # (B, K)

    center_xyz = patch_xyz[:, :, mid_idx, :]
    center_ok = pts_ok[:, :, mid_idx]

    # When center pixel has valid depth, average inlier neighbors within depth_inlier_tol_m
    inlier = pts_ok & ((patch_xyz[..., 2] - center_xyz[:, :, None, 2]).abs() <= float(depth_inlier_tol_m))
    inlier_sum = inlier.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
    inlier_mean = (patch_xyz * inlier[..., None].float()).sum(dim=2) / inlier_sum

    # Fallback when exact center pixel is a depth hole: nearest valid neighbor in the (2r+1)x(2r+1) window
    masked_dist2 = torch.where(pts_ok, dist2[None, None, :], torch.full_like(patch_xyz[..., 0], 1e9))
    nearest_p = masked_dist2.argmin(dim=-1, keepdim=True)  # (B, K, 1)
    nearest_xyz = torch.gather(patch_xyz, dim=2, index=nearest_p[..., None].expand(B, K, 1, 3)).squeeze(2)

    resolved_xyz = torch.where(center_ok[..., None], inlier_mean, nearest_xyz)
    resolved_xyz = torch.where(any_ok[..., None], resolved_xyz, torch.zeros_like(resolved_xyz))
    return resolved_xyz, any_ok


def normalize_inline_target_tags_for_t5(captions: list[str]) -> list[str]:
    """Convert `<target_0>` / `<tgt_1>` user shorthand to canonical `object A` / `object B`."""
    out = []
    for cap in captions:
        if not isinstance(cap, str):
            out.append("")
            continue

        def _repl(match: re.Match) -> str:
            idx = int(match.group(1))
            letter = REFERENT_LETTERS[min(max(idx, 0), len(REFERENT_LETTERS) - 1)]
            return f"object {letter}"

        out.append(INLINE_TARGET_TAG_RE.sub(_repl, cap))
    return out


def build_referent_span_mask_from_captions(
    tokenizer,
    captions: list[str],
    num_slots: int,
    max_text_len: int,
    device: torch.device,
) -> torch.Tensor:
    """Detect `object A` .. `object H` token spans `(B, num_slots, max_text_len)` for live T5."""
    B = len(captions)
    mask = torch.zeros((B, num_slots, max_text_len), dtype=torch.bool, device=device)
    if num_slots <= 0 or tokenizer is None:
        return mask

    for b, cap in enumerate(captions):
        if not isinstance(cap, str) or "object " not in cap:
            continue
        ids = tokenizer.encode(cap, truncation=True, max_length=max_text_len)
        toks = tokenizer.convert_ids_to_tokens(ids)
        for s in range(min(num_slots, len(REFERENT_LETTERS))):
            letter_tok = f"▁{REFERENT_LETTERS[s]}"
            for i in range(len(toks) - 1):
                if toks[i] in ("▁object", "object") and toks[i + 1] == letter_tok:
                    mask[b, s, i] = True
                    mask[b, s, i + 1] = True
    return mask


class RMSNormLastDim(nn.Module):
    """FP32-safe RMSNorm over the last dimension (used for head-wise QK-Norm)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(dtype=orig_dtype)


class Visual3DTargetExtractor(nn.Module):
    """Extract 1-token foreground-guided visual + metric-3D (`cam0`) target representations.

    Supports both:
    - 2D point prompts `(u, v)` (uses local neighborhood around `(u, v)`)
    - 2D box prompts `[u1, v1, u2, v2]` (samples adaptive `roi_grid_size x roi_grid_size` RoI)
    and automatically suppresses background depth bleeding via QK-RMSNorm + zero-value sink
    local cross-attention anchored on the target center.
    """

    def __init__(
        self,
        scene_dim: int = 512,
        transformer_dim: int = 1024,
        num_heads: int = 8,
        roi_grid_size: int = 5,
        max_slots: int = 8,
        num_3d_bands: int = 6,
        train_point_jitter_std: float = 0.012,
        train_synthetic_box_prob: float = 0.5,
        init_splice_gate: float = 0.1,
        splice_mode: str = "gated_add",
    ):
        super().__init__()
        if transformer_dim % num_heads != 0:
            raise ValueError(f"transformer_dim={transformer_dim} not divisible by num_heads={num_heads}")
        if str(splice_mode) not in {"gated_add", "linear_add"}:
            raise ValueError(f"Invalid splice_mode: {splice_mode!r}")
        self.scene_dim = int(scene_dim)
        self.transformer_dim = int(transformer_dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.transformer_dim // self.num_heads
        self.roi_grid_size = int(roi_grid_size)
        self.max_slots = int(max_slots)
        self.num_3d_bands = int(num_3d_bands)
        self.train_point_jitter_std = float(train_point_jitter_std)
        self.train_synthetic_box_prob = float(train_synthetic_box_prob)
        self.splice_mode = str(splice_mode)

        xyz_feat_dim = 3 + 6 * self.num_3d_bands
        # Per-RoI-point input: scene_dim + rel_xyz_fourier + depth_valid(1) + rel_uv(2)
        roi_in_dim = self.scene_dim + xyz_feat_dim + 1 + 2
        self.roi_kv_proj = nn.Sequential(
            nn.Linear(roi_in_dim, self.transformer_dim),
            nn.GELU(),
            nn.Linear(self.transformer_dim, self.transformer_dim),
            nn.LayerNorm(self.transformer_dim),
        )

        # Query input: center_scene_feat + box_wh_isbox(3)
        self.query_init_proj = nn.Sequential(
            nn.Linear(self.scene_dim + 3, self.transformer_dim),
            nn.GELU(),
            nn.Linear(self.transformer_dim, self.transformer_dim),
            nn.LayerNorm(self.transformer_dim),
        )
        self.slot_embed = nn.Embedding(self.max_slots, self.transformer_dim)
        nn.init.normal_(self.slot_embed.weight, mean=0.0, std=0.02)

        self.q_proj = nn.Linear(self.transformer_dim, self.transformer_dim)
        self.k_proj = nn.Linear(self.transformer_dim, self.transformer_dim)
        self.v_proj = nn.Linear(self.transformer_dim, self.transformer_dim)
        self.q_norm = RMSNormLastDim(self.head_dim)
        self.k_norm = RMSNormLastDim(self.head_dim)
        # Learnable zero-value sink per head so invalid/empty neighborhoods never force noise uptake
        self.roi_sink_logit = nn.Parameter(torch.full((self.num_heads,), -2.0))
        self.attn_out_proj = nn.Linear(self.transformer_dim, self.transformer_dim)

        # Explicit metric 3D anchor + foreground 3D spread + validity flag
        anchor_3d_in = xyz_feat_dim + 3 + 1
        self.anchor_3d_mlp = nn.Sequential(
            nn.Linear(anchor_3d_in, self.transformer_dim),
            nn.SiLU(),
            nn.Linear(self.transformer_dim, self.transformer_dim),
        )

        self.out_norm = nn.LayerNorm(self.transformer_dim)
        self.target_modality_embed = nn.Parameter(torch.zeros(1, 1, self.transformer_dim))
        # Gated residual strength for inline splicing onto "object A / B" spans
        self.splice_gate = nn.Parameter(torch.tensor(float(init_splice_gate)))
        # Learnable scale for shared 2D SinCos PE on panoramic scene tokens & targets
        self.spatial_pe_scale = nn.Parameter(torch.tensor(0.2))

    def add_scene_2d_pos_embed(
        self,
        scene_tokens_proj: torch.Tensor,
        spatial_hw: tuple[int, int] | None,
        patch_size: int = 14,
    ) -> torch.Tensor:
        """Inject resolution-agnostic continuous 2D `(u, v)` SinCos PE into `scene_tokens_proj`."""
        B, N, D = scene_tokens_proj.shape
        if spatial_hw is not None:
            H_p = int(spatial_hw[0]) // int(patch_size)
            W_p = int(spatial_hw[1]) // int(patch_size)
        else:
            side = int(round(math.sqrt(N)))
            H_p, W_p = side, max(N // max(side, 1), 1)
        if H_p * W_p != N:
            return scene_tokens_proj
        grid_uv = build_patch_grid_uv(
            H_p, W_p, device=scene_tokens_proj.device, dtype=scene_tokens_proj.dtype
        )
        pe_2d = build_2d_sincos_pos_embed(grid_uv, D)
        scale = self.spatial_pe_scale.to(dtype=scene_tokens_proj.dtype)
        return scene_tokens_proj + scale * pe_2d

    def _prepare_centers_and_extents(
        self,
        coord_ratio: torch.Tensor,
        coord_valid_mask: torch.Tensor,
        target_bbox: torch.Tensor | None,
        target_bbox_mask: torch.Tensor | None,
        grid_hp: int,
        grid_wp: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Resolve `(B, K, 2)` centers, `(B, K, 2)` half-extents, and `(B, K, 1)` `is_box` flag."""
        B, K, _ = coord_ratio.shape
        device = coord_ratio.device
        centers = coord_ratio.float().clamp(0.0, 0.999)

        default_rx = 1.75 / float(max(grid_wp, 1))
        default_ry = 1.75 / float(max(grid_hp, 1))
        half_ext = torch.empty((B, K, 2), device=device, dtype=torch.float32)
        half_ext[..., 0] = default_rx
        half_ext[..., 1] = default_ry
        is_box = torch.zeros((B, K, 1), device=device, dtype=torch.float32)

        if target_bbox is not None:
            bbox = target_bbox.to(device=device, dtype=torch.float32).clamp(0.0, 1.0)
            if target_bbox_mask is None:
                bmask = coord_valid_mask
            else:
                bmask = target_bbox_mask.to(device=device, dtype=torch.bool) & coord_valid_mask
            box_c = 0.5 * (bbox[..., :2] + bbox[..., 2:4])
            box_half = (0.5 * (bbox[..., 2:4] - bbox[..., :2]).abs()).clamp(min=0.01, max=0.5)
            centers = torch.where(bmask[..., None], box_c, centers)
            half_ext = torch.where(bmask[..., None], box_half, half_ext)
            is_box = torch.where(bmask[..., None], torch.ones_like(is_box), is_box)
        elif self.training:
            if self.train_point_jitter_std > 0.0:
                jitter = torch.randn_like(centers) * self.train_point_jitter_std
                centers = torch.where(
                    coord_valid_mask[..., None],
                    (centers + jitter).clamp(0.001, 0.999),
                    centers,
                )
            if self.train_synthetic_box_prob > 0.0:
                use_syn_box = (
                    torch.rand((B, K), device=device) < self.train_synthetic_box_prob
                ) & coord_valid_mask
                syn_half = torch.empty((B, K, 2), device=device, dtype=torch.float32).uniform_(0.035, 0.14)
                half_ext = torch.where(use_syn_box[..., None], syn_half, half_ext)
                is_box = torch.where(use_syn_box[..., None], torch.ones_like(is_box), is_box)

        return centers, half_ext, is_box

    def forward(
        self,
        *,
        scene_tokens_first: torch.Tensor,
        scene_xyz_resized: torch.Tensor | None,
        spatial_hw: tuple[int, int] | None,
        coord_ratio: torch.Tensor | None,
        coord_mask: torch.Tensor | None,
        has_coord_sample: torch.Tensor | None,
        has_scene_sample: torch.Tensor | None,
        target_bbox: torch.Tensor | None = None,
        target_bbox_mask: torch.Tensor | None = None,
        patch_size: int = 14,
        out_dtype: torch.dtype = torch.float32,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Return `(target_tokens, target_valid_mask)` with shapes `(B, K, D)` and `(B, K)`."""
        if coord_ratio is None or scene_tokens_first is None:
            return None, None

        B = scene_tokens_first.shape[0]
        device = scene_tokens_first.device
        coords = coord_ratio.to(device=device, dtype=torch.float32)
        if coords.ndim == 1:
            coords = coords.view(1, 1, 2).expand(B, 1, 2)
        elif coords.ndim == 2:
            coords = coords[:, None, :] if coords.shape[0] == B else coords[None, :, :].expand(B, -1, -1)
        if coords.shape[1] == 0:
            return (
                torch.zeros((B, 0, self.transformer_dim), device=device, dtype=out_dtype),
                torch.zeros((B, 0), device=device, dtype=torch.bool),
            )

        K = coords.shape[1]
        if coord_mask is None:
            valid = torch.ones((B, K), device=device, dtype=torch.bool)
        else:
            valid = coord_mask.to(device=device, dtype=torch.bool)
            if valid.ndim == 1:
                valid = valid[:, None] if valid.shape[0] == B else valid[None, :].expand(B, -1)
        if has_coord_sample is not None:
            valid = valid & has_coord_sample.to(device=device, dtype=torch.bool)[:, None]
        if has_scene_sample is not None:
            valid = valid & has_scene_sample.to(device=device, dtype=torch.bool)[:, None]

        N_patches = scene_tokens_first.shape[1]
        if spatial_hw is not None:
            H_p = int(spatial_hw[0]) // int(patch_size)
            W_p = int(spatial_hw[1]) // int(patch_size)
        else:
            side = int(round(math.sqrt(N_patches)))
            H_p, W_p = side, max(N_patches // max(side, 1), 1)
        if H_p * W_p != N_patches:
            raise ValueError(
                f"Scene token count {N_patches} does not match spatial_hw={spatial_hw} / patch={patch_size}"
            )

        with torch.autocast(device_type=device.type, enabled=False):
            fmap = (
                scene_tokens_first.float()
                .transpose(1, 2)
                .reshape(B, self.scene_dim, H_p, W_p)
            )
            centers, half_ext, is_box = self._prepare_centers_and_extents(
                coords, valid, target_bbox, target_bbox_mask, H_p, W_p
            )

            M = self.roi_grid_size
            lin = torch.linspace(-1.0, 1.0, M, device=device, dtype=torch.float32)
            gy, gx = torch.meshgrid(lin, lin, indexing="ij")
            rel_offsets = torch.stack([gx, gy], dim=-1).reshape(1, 1, M * M, 2)  # (1,1,M^2,2)

            sample_uv = (centers[:, :, None, :] + rel_offsets * half_ext[:, :, None, :]).clamp(0.0, 1.0)
            grid_norm = sample_uv * 2.0 - 1.0  # (B, K, M^2, 2) in [-1, 1]

            roi_feats = F.grid_sample(
                fmap,
                grid_norm,
                mode="bilinear",
                padding_mode="border",
                align_corners=False,
            )  # (B, scene_dim, K, M^2)
            roi_feats = roi_feats.permute(0, 2, 3, 1).contiguous()  # (B, K, M^2, scene_dim)

            center_grid = (centers * 2.0 - 1.0)[:, :, None, :]  # (B, K, 1, 2)
            center_feat = (
                F.grid_sample(
                    fmap,
                    center_grid,
                    mode="bilinear",
                    padding_mode="border",
                    align_corners=False,
                )
                .squeeze(-1)
                .transpose(1, 2)
                .contiguous()
            )  # (B, K, scene_dim)

            # Sample metric cam0 XYZ with nearest interpolation to prevent depth bleeding
            if scene_xyz_resized is not None:
                xyz_map = scene_xyz_resized.to(device=device, dtype=torch.float32)
                if xyz_map.ndim == 4 and xyz_map.shape[-1] == 3 and xyz_map.shape[1] != 3:
                    xyz_map = xyz_map.permute(0, 3, 1, 2).contiguous()
                roi_xyz = (
                    F.grid_sample(
                        xyz_map,
                        grid_norm,
                        mode="nearest",
                        padding_mode="border",
                        align_corners=False,
                    )
                    .permute(0, 2, 3, 1)
                    .contiguous()
                )  # (B, K, M^2, 3)
                finite_xyz = torch.isfinite(roi_xyz).all(dim=-1)
                roi_xyz = torch.where(finite_xyz[..., None], roi_xyz, torch.zeros_like(roi_xyz))
                xyz_valid_pts = finite_xyz & (roi_xyz[..., 2] > 1e-4) & (roi_xyz.abs().sum(dim=-1) < 50.0)

                mid_idx = (M * M) // 2
                center_xyz = roi_xyz[:, :, mid_idx, :]
                center_xyz_ok = xyz_valid_pts[:, :, mid_idx]

                # Fallback to mean of valid RoI points if exact center pixel missed depth
                any_xyz_ok = xyz_valid_pts.any(dim=-1)
                denom = xyz_valid_pts.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
                mean_valid_xyz = (roi_xyz * xyz_valid_pts[..., None].float()).sum(dim=2) / denom
                anchor_center_xyz = torch.where(center_xyz_ok[..., None], center_xyz, mean_valid_xyz)
                anchor_center_xyz = torch.where(any_xyz_ok[..., None], anchor_center_xyz, torch.zeros_like(anchor_center_xyz))

                rel_xyz = (roi_xyz - anchor_center_xyz[:, :, None, :]).clamp(-1.0, 1.0)
                rel_xyz = torch.where(xyz_valid_pts[..., None], rel_xyz, torch.zeros_like(rel_xyz))
            else:
                roi_xyz = torch.zeros((B, K, M * M, 3), device=device, dtype=torch.float32)
                xyz_valid_pts = torch.zeros((B, K, M * M), device=device, dtype=torch.bool)
                any_xyz_ok = torch.zeros((B, K), device=device, dtype=torch.bool)
                anchor_center_xyz = torch.zeros((B, K, 3), device=device, dtype=torch.float32)
                rel_xyz = torch.zeros_like(roi_xyz)

            rel_xyz_emb = fourier_encode_3d(rel_xyz, num_bands=self.num_3d_bands)
            rel_uv = rel_offsets.expand(B, K, M * M, 2)
            roi_in = torch.cat(
                [roi_feats, rel_xyz_emb, xyz_valid_pts[..., None].float(), rel_uv],
                dim=-1,
            )
            kv_tokens = self.roi_kv_proj(roi_in)  # (B, K, M^2, D)

            q_in = torch.cat([center_feat, half_ext * 2.0, is_box], dim=-1)
            q_token = self.query_init_proj(q_in)  # (B, K, D)
            slot_ids = torch.arange(K, device=device).clamp(max=self.max_slots - 1)
            pe_center = build_2d_sincos_pos_embed(centers, self.transformer_dim)
            q_token = q_token + self.spatial_pe_scale.float() * pe_center + self.slot_embed(slot_ids)[None, :, :]

            # Local Cross-Attention: (B*K, 1, D) attending to (B*K, M^2, D) with QK-RMSNorm + Zero-Value Sink
            BK = B * K
            q = self.q_norm(
                self.q_proj(q_token.reshape(BK, 1, self.transformer_dim))
                .reshape(BK, 1, self.num_heads, self.head_dim)
                .transpose(1, 2)
            )  # (BK, H, 1, d)
            k = self.k_norm(
                self.k_proj(kv_tokens.reshape(BK, M * M, self.transformer_dim))
                .reshape(BK, M * M, self.num_heads, self.head_dim)
                .transpose(1, 2)
            )  # (BK, H, M^2, d)
            v = (
                self.v_proj(kv_tokens.reshape(BK, M * M, self.transformer_dim))
                .reshape(BK, M * M, self.num_heads, self.head_dim)
                .transpose(1, 2)
            )

            scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.head_dim)  # (BK, H, 1, M^2)
            sink_col = self.roi_sink_logit.float().view(1, self.num_heads, 1, 1).expand(BK, -1, 1, 1)
            aug_scores = torch.cat([scores, sink_col], dim=-1)
            probs = torch.softmax(aug_scores, dim=-1)[..., :-1]  # (BK, H, 1, M^2)
            pooled = torch.matmul(probs, v).transpose(1, 2).reshape(B, K, self.transformer_dim)
            pooled = q_token + self.attn_out_proj(pooled)

            # Foreground-attention-weighted metric 3D centroid & spread in cam0
            mean_probs = probs.mean(dim=1).reshape(B, K, M * M)
            valid_w = mean_probs * xyz_valid_pts.float()
            w_sum = valid_w.sum(dim=-1, keepdim=True)
            has_fg_xyz = (w_sum.squeeze(-1) > 1e-5) & any_xyz_ok
            norm_w = valid_w / w_sum.clamp_min(1e-6)
            fg_xyz_mean = torch.where(
                has_fg_xyz[..., None],
                (roi_xyz * norm_w[..., None]).sum(dim=2),
                anchor_center_xyz,
            )
            fg_xyz_var = (
                ((roi_xyz - fg_xyz_mean[:, :, None, :]) ** 2) * norm_w[..., None]
            ).sum(dim=2)
            fg_xyz_std = torch.where(
                has_fg_xyz[..., None],
                torch.sqrt(fg_xyz_var.clamp_min(0.0) + 1e-6).clamp(max=1.0),
                torch.zeros_like(fg_xyz_mean),
            )
            anchor_3d_feat = torch.cat(
                [
                    fourier_encode_3d(fg_xyz_mean, num_bands=self.num_3d_bands),
                    fg_xyz_std,
                    any_xyz_ok[..., None].float(),
                ],
                dim=-1,
            )
            target_tokens = self.out_norm(pooled + self.anchor_3d_mlp(anchor_3d_feat))
            target_tokens = target_tokens + self.target_modality_embed.float()
            target_tokens = target_tokens * valid[..., None].float()

        return target_tokens.to(dtype=out_dtype), valid

    def splice_into_text_tokens(
        self,
        text_tokens: torch.Tensor,
        text_key_padding_mask: torch.Tensor,
        target_tokens: torch.Tensor | None,
        target_valid_mask: torch.Tensor | None,
        target_token_span_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Inject `<TGT_k>` onto `"object A/B"` spans and return unspliced active targets separately.

        Returns:
            spliced_text_tokens: `(B, L_text, D)`
            text_key_padding_mask: `(B, L_text)`
            unspliced_target_tokens: `(B, K, D)` or None
            unspliced_target_padding_mask: `(B, K)` (`True` = masked) or None
        """
        if target_tokens is None or target_valid_mask is None or target_tokens.shape[1] == 0:
            return text_tokens, text_key_padding_mask, None, None

        B, L_text, D = text_tokens.shape
        K = target_tokens.shape[1]
        tgt = target_tokens.to(device=text_tokens.device, dtype=text_tokens.dtype)
        valid = target_valid_mask.to(device=text_tokens.device, dtype=torch.bool)

        if target_token_span_mask is not None:
            span = target_token_span_mask.to(device=text_tokens.device, dtype=torch.bool)
            if span.ndim == 2 and B == 1:
                span = span.unsqueeze(0)
            if span.shape[0] == B and span.shape[1] == K:
                if span.shape[2] < L_text:
                    pad = torch.zeros(
                        (B, K, L_text - span.shape[2]),
                        device=span.device,
                        dtype=torch.bool,
                    )
                    span = torch.cat([span, pad], dim=2)
                elif span.shape[2] > L_text:
                    span = span[:, :, :L_text]
                span = span & valid[:, :, None] & (~text_key_padding_mask[:, None, :])
            else:
                span = torch.zeros((B, K, L_text), device=text_tokens.device, dtype=torch.bool)
        else:
            span = torch.zeros((B, K, L_text), device=text_tokens.device, dtype=torch.bool)

        if self.splice_mode == "linear_add":
            gate = self.splice_gate.to(dtype=text_tokens.dtype)
        else:
            gate = torch.tanh(self.splice_gate).to(dtype=text_tokens.dtype)
        # Sum gated target embeddings onto all matched referent spans (normalizing if overlaps ever occur)
        span_f = span.to(dtype=text_tokens.dtype)  # (B, K, L_text)
        delta = torch.einsum("bkl,bkd->bld", span_f, tgt)
        overlap_cnt = span_f.sum(dim=1, keepdim=False).clamp_min(1.0).unsqueeze(-1)
        spliced_text = text_tokens + gate * (delta / overlap_cnt)

        # Keep ALL valid targets available as clean masked target tokens as well (or unspliced ones);
        # exposing `tgt` with exact `~valid` padding mask lets decoupled / MMDiT streams attend
        # directly to `<TGT_k>` even when the user prompt has no `"object A"` text placeholder!
        target_padding_mask = ~valid
        return spliced_text, text_key_padding_mask, tgt, target_padding_mask
