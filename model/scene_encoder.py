"""
Scene Encoder using DINOv2 for extracting scene features from depth+RGB

Input: 6-channel image (3 xyz + 3 RGB)
Output: sequence of scene tokens for cross-attention with motion

Key design choices:
1. Use pretrained DINOv2 for RGB features
2. Separate branch for XYZ features
3. Fuse XYZ and RGB features
4. Output as sequence of tokens for transformer

TODO/Modification points:
- Adjust fusion strategy (currently simple addition)
- Fine-tune DINOv2 or keep frozen (currently frozen)
"""

import importlib.util
import math
import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from model.network.layer import zero_module


def resize_xyzmap_valid_chw(
    xyz_chw: torch.Tensor,
    size: tuple[int, int],
    min_valid_z: float = 1e-4,
) -> torch.Tensor:
    """Downsample/resize `(B, 3, H, W)` `xyz` using only valid (`z > 0`, finite) pixels."""
    if xyz_chw.ndim != 4 or xyz_chw.shape[1] != 3:
        raise ValueError(
            f"Expected xyz_chw of shape (B, 3, H, W), got {tuple(xyz_chw.shape)}"
        )
    orig_dtype = xyz_chw.dtype
    chw = xyz_chw.float()
    valid = (
        (chw[:, 2:3] > float(min_valid_z))
        & torch.isfinite(chw).all(dim=1, keepdim=True)
    ).float()
    chw_clean = torch.where(valid > 0.5, chw, torch.zeros_like(chw))
    xyz_area = F.interpolate(chw_clean, size=size, mode="area")
    valid_area = F.interpolate(valid, size=size, mode="area")
    out = torch.where(
        valid_area > 1e-6,
        xyz_area / valid_area.clamp(min=1e-6),
        torch.zeros_like(xyz_area),
    )
    return out.to(dtype=orig_dtype).contiguous()


def resize_xyzmap_valid_hwc(
    xyz_hwc: torch.Tensor,
    size: tuple[int, int],
    min_valid_z: float = 1e-4,
) -> torch.Tensor:
    """Downsample/resize `(H, W, 3)` `xyz` using only valid (`z > 0`, finite) pixels."""
    if xyz_hwc.ndim != 3 or xyz_hwc.shape[-1] != 3:
        raise ValueError(
            f"Expected xyz_hwc of shape (H, W, 3), got {tuple(xyz_hwc.shape)}"
        )
    chw = xyz_hwc.permute(2, 0, 1).unsqueeze(0)
    resized = resize_xyzmap_valid_chw(chw, size=size, min_valid_z=min_valid_z)
    return resized.squeeze(0).permute(1, 2, 0).contiguous()


def _fourier_encode_3d_scene(xyz: torch.Tensor, num_bands: int = 6) -> torch.Tensor:
    """Encode metric 3D `cam0` coordinates `(..., 3)` into `(..., 3 + 6 * num_bands)`."""
    x = xyz.float()
    if num_bands <= 0:
        return x
    freqs = (
        2.0 ** torch.arange(num_bands, device=xyz.device, dtype=torch.float32)
    ) * math.pi
    scaled = x[..., None] * freqs
    flat = scaled.reshape(*x.shape[:-1], 3 * num_bands)
    return torch.cat([x, torch.sin(flat), torch.cos(flat)], dim=-1)


def _build_scene_2d_sincos_pe(
    grid_h: int,
    grid_w: int,
    embed_dim: int,
    device: torch.device,
    valid_hw: torch.Tensor | None = None,
    patch_size: int = 14,
    batch_repeat: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build `(BL, H_p * W_p, embed_dim)` 2D `(u, v)` SinCos PE and `(BL, 1, H_p, W_p)` bounds mask."""
    if embed_dim % 4 != 0:
        raise ValueError(f"embed_dim must be divisible by 4, got {embed_dim}")
    row_idx = torch.arange(grid_h, device=device, dtype=torch.float32)
    col_idx = torch.arange(grid_w, device=device, dtype=torch.float32)
    yy, xx = torch.meshgrid(row_idx, col_idx, indexing="ij")  # (H_p, W_p)

    if valid_hw is not None:
        vhw = valid_hw.to(device=device, dtype=torch.long)
        hp_valid = (vhw[:, 0] // int(patch_size)).clamp(min=1, max=max(grid_h, 1))
        wp_valid = (vhw[:, 1] // int(patch_size)).clamp(min=1, max=max(grid_w, 1))
        if batch_repeat > 1:
            hp_valid = hp_valid.repeat_interleave(batch_repeat)
            wp_valid = wp_valid.repeat_interleave(batch_repeat)
        in_bounds = (
            (yy[None, :, :] < hp_valid[:, None, None].float())
            & (xx[None, :, :] < wp_valid[:, None, None].float())
        )  # (BL, H_p, W_p)
        u = ((xx[None, :, :] + 0.5) / wp_valid[:, None, None].float()).clamp(0.0, 1.0)
        v = ((yy[None, :, :] + 0.5) / hp_valid[:, None, None].float()).clamp(0.0, 1.0)
    else:
        in_bounds = torch.ones((1, grid_h, grid_w), device=device, dtype=torch.bool)
        u = ((xx[None, :, :] + 0.5) / float(max(grid_w, 1))).clamp(0.0, 1.0)
        v = ((yy[None, :, :] + 0.5) / float(max(grid_h, 1))).clamp(0.0, 1.0)

    uv = torch.stack([u, v], dim=-1).reshape(u.shape[0], grid_h * grid_w, 2) * (2.0 * math.pi)
    quarter = embed_dim // 4
    omega = torch.arange(quarter, device=device, dtype=torch.float32) / float(max(quarter, 1))
    omega = 1.0 / (10000.0 ** omega)
    u_ang = uv[..., 0:1] * omega
    v_ang = uv[..., 1:2] * omega
    pe = torch.cat(
        [torch.sin(u_ang), torch.cos(u_ang), torch.sin(v_ang), torch.cos(v_ang)],
        dim=-1,
    )
    in_bounds_flat = in_bounds.reshape(in_bounds.shape[0], grid_h * grid_w, 1)
    pe = pe * in_bounds_flat.float()
    return pe, in_bounds[:, None, :, :]


class SceneEncoder(nn.Module):
    """
    Encode scene from depth+RGB to token sequence

    Architecture:
        depth (1ch) -> depth_branch -> depth_features
        RGB (3ch) -> DINOv2 -> rgb_features
        fused_features = depth_features + rgb_features
        fused_features -> projection -> scene_tokens
    """

    def __init__(
        self,
        # Input
        input_channels=6,  # 3 xyz + 3 RGB
        image_size=(224, 224),  # Base size for DINOv2 (can be variable with PE interpolation)
        patch_size=14,  # DINOv2 patch size
        resize_short_side=224,  # Short side used before scene encoding

        # DINOv2 config
        dinov2_model="dinov2_vitl14",  # Options: dinov2_vits14, dinov2_vitb14, dinov2_vitl14
        freeze_dinov2=True,  # Whether to freeze DINOv2 weights
        load_dinov2=True,  # False for training ranks fed by remote frozen-DINO workers
        local_repo_path=None,  # Local DINOv2 repo checkout
        local_checkpoint_path=None,  # Local checkpoint path

        # Output
        latent_dim=512,  # Output dimension for each token
        num_output_tokens=None,  # If None, use all patch tokens from DINOv2

        # XYZ encoder config
        xyz_patch_dim=256,  # Dimension for XYZ patch embeddings

        # Fusion
        fusion_strategy="concat",  # Options: "add", "concat", "cross_attn"

        # Opt-in geometry & spatial-PE upgrades (default False/True for exact legacy parity)
        xyz_valid_downsample=False,
        xyz_anchor_enabled=False,
        xyz_anchor_bands=6,
        xyz_anchor_max_abs_m=10.0,
        xyz_anchor_zero_init=True,
        spatial_2d_pe_enabled=False,
        use_xyz_layernorm=True,

        **kwargs
    ):
        super().__init__()

        self.input_channels = input_channels
        self.image_size = image_size
        self.patch_size = patch_size
        self.resize_short_side = resize_short_side
        self.latent_dim = latent_dim
        self.fusion_strategy = fusion_strategy
        self.freeze_dinov2 = freeze_dinov2
        self.load_dinov2 = bool(load_dinov2)
        self.xyz_patch_dim = xyz_patch_dim
        self.local_repo_path = local_repo_path
        self.local_checkpoint_path = local_checkpoint_path
        self.xyz_valid_downsample = bool(xyz_valid_downsample)
        self.xyz_anchor_enabled = bool(xyz_anchor_enabled)
        self.xyz_anchor_bands = int(xyz_anchor_bands)
        self.xyz_anchor_max_abs_m = float(xyz_anchor_max_abs_m)
        self.xyz_anchor_zero_init = bool(xyz_anchor_zero_init)
        self.spatial_2d_pe_enabled = bool(spatial_2d_pe_enabled)
        self.use_xyz_layernorm = bool(use_xyz_layernorm)

        # DINOv2 feature dimensions
        dinov2_dims = {
            "dinov2_vits14": 384,
            "dinov2_vitb14": 768,
            "dinov2_vitl14": 1024,
        }
        self.dinov2_dim = dinov2_dims.get(dinov2_model, 384)

        # Load pretrained DINOv2 for RGB
        self.rgb_encoder = (
            self._load_dinov2(dinov2_model, freeze_dinov2)
            if self.load_dinov2
            else nn.Identity()
        )

        # XYZ encoder: patch-based (same as DINOv2 structure)
        # Input: (B, 3, H, W) -> patches of 14x14
        # Patch embedding: flatten each patch and project
        self.xyz_patch_embed = nn.Conv2d(
            3,  # xyz channels
            xyz_patch_dim,
            kernel_size=patch_size,
            stride=patch_size,
            bias=True
        )  # This creates non-overlapping patches and projects them

        # LayerNorm for XYZ features (legacy default; disabled in metric-preserving v3)
        self.xyz_norm = nn.LayerNorm(xyz_patch_dim) if self.use_xyz_layernorm else nn.Identity()

        # Fusion layers
        if fusion_strategy == "add":
            # Need to match dimensions first
            self.xyz_to_dinov2_proj = nn.Linear(xyz_patch_dim, self.dinov2_dim)
            self.fusion_proj = nn.Linear(self.dinov2_dim, latent_dim)
        elif fusion_strategy == "concat":
            # Concatenate xyz and rgb features
            self.fusion_proj = nn.Linear(xyz_patch_dim + self.dinov2_dim, latent_dim)
        elif fusion_strategy == "cross_attn":
            # Cross-attention between xyz and RGB
            self.xyz_to_rgb_attn = nn.MultiheadAttention(
                self.dinov2_dim, num_heads=8, batch_first=True
            )
            self.xyz_to_dinov2_proj = nn.Linear(xyz_patch_dim, self.dinov2_dim)
            self.fusion_proj = nn.Linear(self.dinov2_dim, latent_dim)
        else:
            raise ValueError(f"Unknown fusion_strategy: {fusion_strategy}")

        # Optional: reduce number of tokens
        self.num_output_tokens = num_output_tokens
        if num_output_tokens is not None:
            # This will be applied after knowing the actual number of patches
            self.token_reduction = None  # Will be created dynamically
        else:
            self.token_reduction = None

        if self.xyz_anchor_enabled:
            # Metric 3D patch centroid (3 + 6 * bands) + local 3D spread (3) + valid pixel ratio (1).
            # No LayerNorm here so absolute metric position/depth in cam0 is never washed out.
            anchor_in_dim = (3 + 6 * max(self.xyz_anchor_bands, 0)) + 3 + 1
            anchor_out = nn.Linear(latent_dim, latent_dim)
            if self.xyz_anchor_zero_init:
                anchor_out = zero_module(anchor_out)
            self.xyz_anchor_mlp = nn.Sequential(
                nn.Linear(anchor_in_dim, latent_dim),
                nn.SiLU(),
                anchor_out,
            )
        else:
            self.xyz_anchor_mlp = None

        if self.spatial_2d_pe_enabled:
            # Zero-initialized learnable gain on continuous 2D (u, v) SinCos PE:
            # 0 perturbation at step 0 for warm-start, immediate non-zero gradient on step 1.
            self.spatial_2d_pe_scale = nn.Parameter(torch.zeros(1))
        else:
            self.spatial_2d_pe_scale = None

    def _load_dinov2_state_dict(self, checkpoint_path):
        runtime_checkpoint = os.environ.get("GENHAND_DINOV2_RUNTIME_CHECKPOINT")
        load_path = runtime_checkpoint or checkpoint_path
        if runtime_checkpoint and not os.path.isfile(load_path):
            raise FileNotFoundError(
                "GENHAND_DINOV2_RUNTIME_CHECKPOINT does not exist: "
                f"{load_path}"
            )
        try:
            state_dict = torch.load(
                load_path,
                map_location="cpu",
                weights_only=False,
                mmap=True,
            )
        except TypeError:
            state_dict = torch.load(load_path, map_location="cpu")
        if isinstance(state_dict, dict):
            for key in ["state_dict", "model", "teacher", "student"]:
                candidate = state_dict.get(key)
                if isinstance(candidate, dict):
                    state_dict = candidate
                    break
        if not isinstance(state_dict, dict):
            raise TypeError(
                f"Unexpected checkpoint format at {load_path}: {type(state_dict)}"
            )
        if any(key.startswith("module.") for key in state_dict):
            state_dict = {
                key.removeprefix("module."): value
                for key, value in state_dict.items()
            }
        return state_dict

    def _load_local_hubconf_module(self, repo_path):
        hubconf_path = os.path.join(repo_path, "hubconf.py")
        if not os.path.isfile(hubconf_path):
            raise FileNotFoundError(f"DINOv2 hubconf.py not found under {repo_path}")

        module_name = f"_genhand_dinov2_hubconf_{abs(hash(repo_path))}"
        spec = importlib.util.spec_from_file_location(module_name, hubconf_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Could not load spec for {hubconf_path}")

        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def _build_dinov2_from_checkpoint(self, model_name, checkpoint_path, repo_path=None):
        repo_path = os.path.abspath(repo_path) if repo_path else None
        should_pop_repo_path = False
        if repo_path and repo_path not in sys.path:
            sys.path.insert(0, repo_path)
            should_pop_repo_path = True

        try:
            if repo_path:
                hubconf = self._load_local_hubconf_module(repo_path)
                constructor = getattr(hubconf, model_name, None)
            else:
                from dinov2.hub import backbones as dinov2_backbones

                constructor = getattr(dinov2_backbones, model_name, None)

            if constructor is None:
                raise ValueError(f"Unknown DINOv2 model constructor: {model_name}")

            dinov2 = constructor(pretrained=False)
            state_dict = self._load_dinov2_state_dict(checkpoint_path)
            dinov2.load_state_dict(state_dict, strict=True)
            return dinov2
        finally:
            if should_pop_repo_path:
                sys.path.pop(0)

    def _load_dinov2(self, model_name, freeze):
        """Load pretrained DINOv2 model from a local repo + checkpoint."""
        if not self.local_repo_path:
            raise ValueError("SceneEncoder requires local_repo_path for DINOv2 loading.")
        if not self.local_checkpoint_path:
            raise ValueError("SceneEncoder requires local_checkpoint_path for DINOv2 loading.")
        if not os.path.isdir(self.local_repo_path):
            raise FileNotFoundError(
                f"DINOv2 local_repo_path not found: {self.local_repo_path}"
            )
        if not os.path.isfile(self.local_checkpoint_path):
            raise FileNotFoundError(
                f"DINOv2 local_checkpoint_path not found: {self.local_checkpoint_path}"
            )

        print(
            f"Loading local DINOv2 repo={self.local_repo_path} checkpoint={self.local_checkpoint_path}..."
        )
        dinov2 = self._build_dinov2_from_checkpoint(
            model_name,
            self.local_checkpoint_path,
            repo_path=self.local_repo_path,
        )
        print(f"✓ Loaded {model_name} from local repo + checkpoint")

        if freeze:
            for param in dinov2.parameters():
                param.requires_grad = False
            dinov2.eval()

        return dinov2

    def train(self, mode: bool = True):
        """Keep the frozen DINO backbone deterministic during model training."""
        super().train(mode)
        if self.freeze_dinov2 and not isinstance(self.rgb_encoder, nn.Identity):
            self.rgb_encoder.eval()
        return self

    def forward(self, scene_input, return_dict=False, valid_hw=None):
        """
        Args:
            scene_input: (B, L, 6, H, W) or (B, 6, H, W)
                6 channels = [x, y, z, R, G, B]
                H, W should be divisible by patch_size (14)
            valid_hw: optional (B, 2) unpadded `(valid_H, valid_W)` per sample

        Returns:
            scene_tokens: (B, L, N, D) or (B, N, D)
                N = number of tokens (depends on input size)
                D = latent_dim
        """
        # Handle both (B, L, C, H, W) and (B, C, H, W)
        has_time_dim = scene_input.ndim == 5
        if has_time_dim:
            B, L, C, H, W = scene_input.shape
            scene_input = rearrange(scene_input, 'b l c h w -> (b l) c h w')
        else:
            B, C, H, W = scene_input.shape
            L = 1

        assert C == 6, f"Expected 6 channels (xyz + rgb), got {C}"
        assert H % self.patch_size == 0 and W % self.patch_size == 0, \
            f"Image size ({H}x{W}) must be divisible by patch_size ({self.patch_size})"

        # Split xyz and RGB
        xyz = scene_input[:, :3]  # (B*L, 3, H, W)
        rgb = scene_input[:, 3:]  # (B*L, 3, H, W)

        # Encode RGB with DINOv2 (supports variable resolution via PE interpolation)
        if isinstance(self.rgb_encoder, nn.Identity):
            # Dummy features for testing
            num_patches = (H // self.patch_size) * (W // self.patch_size)
            rgb_features = torch.randn(B*L, num_patches, self.dinov2_dim).to(scene_input.device)
        else:
            with torch.set_grad_enabled(not self.freeze_dinov2):
                # DINOv2 forward returns dict with 'x_norm_patchtokens'
                # DINOv2 will automatically interpolate position embeddings for different sizes
                rgb_output = self.rgb_encoder.forward_features(rgb)
                rgb_features = rgb_output['x_norm_patchtokens']  # (B*L, N_patches, dinov2_dim)

        # Encode XYZ with patch embedding
        # When LayerNorm is disabled, sanitize invalid/outlier depth pixels first so
        # metric distances (e.g. 0.35m vs 0.70m) pass linearly without outlier blowup.
        xyz_for_conv = xyz
        if not self.use_xyz_layernorm:
            valid_xyz_px = (
                (xyz[:, 2:3] > 1e-4)
                & torch.isfinite(xyz).all(dim=1, keepdim=True)
            )
            xyz_for_conv = torch.where(
                valid_xyz_px,
                xyz.clamp(-self.xyz_anchor_max_abs_m, self.xyz_anchor_max_abs_m),
                torch.zeros_like(xyz),
            )
        xyz_patches = self.xyz_patch_embed(xyz_for_conv)  # (B*L, xyz_patch_dim, H/14, W/14)

        # Flatten spatial dimensions to get patch tokens (row-major order, same as DINOv2)
        xyz_features = rearrange(xyz_patches, 'bl c h w -> bl (h w) c')  # (B*L, N_patches, xyz_patch_dim)

        # Optional LayerNorm (Identity when use_xyz_layernorm=False to preserve metric depth)
        xyz_features = self.xyz_norm(xyz_features)  # (B*L, N_patches, xyz_patch_dim)

        # Verify token counts match
        num_xyz_tokens = xyz_features.shape[1]
        num_rgb_tokens = rgb_features.shape[1]
        assert num_xyz_tokens == num_rgb_tokens, \
            f"Token count mismatch: xyz {num_xyz_tokens} vs rgb {num_rgb_tokens}"

        # Fuse XYZ and RGB features
        if self.fusion_strategy == "add":
            # Project xyz to dinov2_dim first
            xyz_features = self.xyz_to_dinov2_proj(xyz_features)  # (B*L, N, dinov2_dim)
            fused_features = xyz_features + rgb_features
            scene_tokens = self.fusion_proj(fused_features)  # (B*L, N, latent_dim)
        elif self.fusion_strategy == "concat": # 目前用的是这个
            fused_features = torch.cat([xyz_features, rgb_features], dim=-1)  # (B*L, N, xyz_patch_dim + dinov2_dim)
            scene_tokens = self.fusion_proj(fused_features)  # (B*L, N, latent_dim)
        elif self.fusion_strategy == "cross_attn":
            # XYZ attends to RGB
            xyz_features = self.xyz_to_dinov2_proj(xyz_features)  # (B*L, N, dinov2_dim)
            fused_features, _ = self.xyz_to_rgb_attn(
                xyz_features, rgb_features, rgb_features
            )
            scene_tokens = self.fusion_proj(fused_features)  # (B*L, N, latent_dim)

        if self.xyz_anchor_enabled or self.spatial_2d_pe_enabled:
            grid_h = H // self.patch_size
            grid_w = W // self.patch_size
            with torch.autocast(device_type=scene_input.device.type, enabled=False):
                pe_2d, in_bounds_2d = _build_scene_2d_sincos_pe(
                    grid_h=grid_h,
                    grid_w=grid_w,
                    embed_dim=self.latent_dim,
                    device=scene_input.device,
                    valid_hw=valid_hw,
                    patch_size=self.patch_size,
                    batch_repeat=L,
                )
                if self.xyz_anchor_enabled and self.xyz_anchor_mlp is not None:
                    xyz_fp32 = xyz.float()
                    valid_px = (
                        (xyz_fp32[:, 2:3] > 1e-4)
                        & torch.isfinite(xyz_fp32).all(dim=1, keepdim=True)
                    )
                    max_abs = self.xyz_anchor_max_abs_m
                    xyz_safe = torch.where(
                        valid_px,
                        xyz_fp32.clamp(-max_abs, max_abs),
                        torch.zeros_like(xyz_fp32),
                    )
                    valid_frac = F.avg_pool2d(
                        valid_px.float(),
                        kernel_size=self.patch_size,
                        stride=self.patch_size,
                    )
                    has_valid = (valid_frac > 1e-6) & in_bounds_2d
                    denom = valid_frac.clamp(min=1e-6)
                    xyz_mean = (
                        F.avg_pool2d(
                            xyz_safe,
                            kernel_size=self.patch_size,
                            stride=self.patch_size,
                        )
                        / denom
                    )
                    xyz_sq_mean = (
                        F.avg_pool2d(
                            xyz_safe.pow(2),
                            kernel_size=self.patch_size,
                            stride=self.patch_size,
                        )
                        / denom
                    )
                    xyz_var = (xyz_sq_mean - xyz_mean.pow(2)).clamp(min=0.0)
                    xyz_std = torch.sqrt(xyz_var + 1e-8) * has_valid.float()
                    xyz_mean = torch.where(has_valid, xyz_mean, torch.zeros_like(xyz_mean))

                    xyz_mean_flat = rearrange(xyz_mean, "bl c h w -> bl (h w) c")
                    xyz_std_flat = rearrange(xyz_std, "bl c h w -> bl (h w) c")
                    valid_frac_flat = rearrange(
                        valid_frac * in_bounds_2d.float(), "bl c h w -> bl (h w) c"
                    )
                    has_valid_flat = rearrange(has_valid, "bl c h w -> bl (h w) c")
                    anchor_in = torch.cat(
                        [
                            _fourier_encode_3d_scene(xyz_mean_flat, self.xyz_anchor_bands),
                            xyz_std_flat,
                            valid_frac_flat,
                        ],
                        dim=-1,
                    )
            if self.xyz_anchor_enabled and self.xyz_anchor_mlp is not None:
                anchor_residual = self.xyz_anchor_mlp(anchor_in.to(dtype=scene_tokens.dtype))
                anchor_residual = anchor_residual * has_valid_flat.to(dtype=scene_tokens.dtype)
                scene_tokens = scene_tokens + anchor_residual
            if self.spatial_2d_pe_enabled and self.spatial_2d_pe_scale is not None:
                scene_tokens = scene_tokens + (
                    self.spatial_2d_pe_scale.to(dtype=scene_tokens.dtype)
                    * pe_2d.to(dtype=scene_tokens.dtype)
                )

        # Optional: reduce number of tokens
        if self.num_output_tokens is not None:
            current_num_tokens = scene_tokens.shape[1]
            if self.token_reduction is None or self.token_reduction.in_features != current_num_tokens:
                # Create token reduction layer dynamically based on actual number of tokens
                self.token_reduction = nn.Linear(
                    current_num_tokens, self.num_output_tokens
                ).to(scene_tokens.device)

            # Transpose and reduce spatial dimension
            scene_tokens = rearrange(scene_tokens, 'bl n d -> bl d n')
            scene_tokens = self.token_reduction(scene_tokens)  # (B*L, D, num_output_tokens)
            scene_tokens = rearrange(scene_tokens, 'bl d n -> bl n d')

        # Reshape back to (B, L, N, D) if needed
        if has_time_dim:
            N = scene_tokens.shape[1]
            scene_tokens = rearrange(scene_tokens, '(b l) n d -> b l n d', b=B, l=L)

        if return_dict:
            return {
                'scene_tokens': scene_tokens,
                'rgb_features': rgb_features,
                'xyz_features': xyz_features,
            }

        return scene_tokens


# # TODO: When switching to xyz+RGB (6 channels), modify this class:
# class SceneEncoderXYZ(nn.Module):
#     """
#     Future version: Encode scene from xyz+RGB (6 channels)

#     This will be used when depth->xyz conversion is ready.
#     Key changes:
#     - Input: 6 channels (x, y, z, R, G, B)
#     - xyz encoder: process 3D coordinates
#     - RGB encoder: same DINOv2
#     - Fusion: combine geometric and appearance features
#     """
#     def __init__(self, *args, **kwargs):
#         super().__init__()
#         raise NotImplementedError(
#             "SceneEncoderXYZ not implemented yet. "
#             "Use SceneEncoder with depth+RGB for now."
#         )
