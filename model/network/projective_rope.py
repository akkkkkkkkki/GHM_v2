"""Patch-level Projective RoPE attention for full-image conditions.

The projective Q/K/V/O transforms are adapted from the MIT-licensed reference
for "Cameras as Relative Positional Encoding":
https://github.com/liruilong940607/prope/blob/main/prope/torch.py

MIT License

Copyright (c) Authors of "Cameras as Relative Positional Encoding"

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
from timm.models.vision_transformer import Mlp

from model.network.layer import zero_module


def _invert_se3(transforms: torch.Tensor) -> torch.Tensor:
    rotation_inv = transforms[..., :3, :3].transpose(-1, -2)
    output = torch.zeros_like(transforms)
    output[..., :3, :3] = rotation_inv
    output[..., :3, 3] = -torch.einsum(
        "...ij,...j->...i", rotation_inv, transforms[..., :3, 3]
    )
    output[..., 3, 3] = 1.0
    return output


def _lift_intrinsics(intrinsics: torch.Tensor) -> torch.Tensor:
    output = torch.zeros(
        (*intrinsics.shape[:-2], 4, 4),
        dtype=intrinsics.dtype,
        device=intrinsics.device,
    )
    output[..., :3, :3] = intrinsics
    output[..., 3, 3] = 1.0
    return output


def _invert_intrinsics(intrinsics: torch.Tensor) -> torch.Tensor:
    output = torch.zeros_like(intrinsics)
    output[..., 0, 0] = 1.0 / intrinsics[..., 0, 0]
    output[..., 1, 1] = 1.0 / intrinsics[..., 1, 1]
    output[..., 0, 2] = -intrinsics[..., 0, 2] / intrinsics[..., 0, 0]
    output[..., 1, 2] = -intrinsics[..., 1, 2] / intrinsics[..., 1, 1]
    output[..., 2, 2] = 1.0
    return output


def _expand_intrinsics(
    intrinsics: torch.Tensor,
    batch_size: int,
    num_frames: int,
) -> torch.Tensor:
    if intrinsics.ndim == 3:
        if intrinsics.shape != (batch_size, 3, 3):
            raise ValueError(
                "Expected K shape (B,3,3) or (B,L,3,3), "
                f"got {tuple(intrinsics.shape)}"
            )
        return intrinsics[:, None].expand(batch_size, num_frames, 3, 3)
    if intrinsics.shape != (batch_size, num_frames, 3, 3):
        raise ValueError(
            "Expected K shape (B,3,3) or (B,L,3,3), "
            f"got {tuple(intrinsics.shape)}"
        )
    return intrinsics


def _expand_image_sizes(
    image_sizes: torch.Tensor | None,
    intrinsics: torch.Tensor,
    batch_size: int,
    num_frames: int,
) -> torch.Tensor:
    if image_sizes is None:
        height = (2.0 * intrinsics[..., 1, 2]).abs().clamp_min(1.0)
        width = (2.0 * intrinsics[..., 0, 2]).abs().clamp_min(1.0)
        return torch.stack([height, width], dim=-1)
    if image_sizes.ndim == 2:
        if image_sizes.shape != (batch_size, 2):
            raise ValueError(
                "Expected image_sizes shape (B,2) or (B,L,2), "
                f"got {tuple(image_sizes.shape)}"
            )
        return image_sizes[:, None].expand(batch_size, num_frames, 2)
    if image_sizes.shape != (batch_size, num_frames, 2):
        raise ValueError(
            "Expected image_sizes shape (B,2) or (B,L,2), "
            f"got {tuple(image_sizes.shape)}"
        )
    return image_sizes


def _safe_projective_matrices(
    viewmats: torch.Tensor,
    intrinsics: torch.Tensor,
    image_sizes: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    batch_size, num_frames = viewmats.shape[:2]
    viewmats = viewmats.float()
    intrinsics = _expand_intrinsics(
        intrinsics.to(device=viewmats.device, dtype=torch.float32),
        batch_size,
        num_frames,
    )
    image_sizes = _expand_image_sizes(
        None
        if image_sizes is None
        else image_sizes.to(device=viewmats.device, dtype=torch.float32),
        intrinsics,
        batch_size,
        num_frames,
    )
    rotation = viewmats[..., :3, :3]
    valid = (
        torch.isfinite(viewmats).all(dim=(-1, -2))
        & torch.isfinite(intrinsics).all(dim=(-1, -2))
        & torch.isfinite(image_sizes).all(dim=-1)
        & (rotation.abs().sum(dim=(-1, -2)) > 1e-4)
        & (intrinsics[..., 0, 0].abs() > 1e-6)
        & (intrinsics[..., 1, 1].abs() > 1e-6)
        & (image_sizes > 0).all(dim=-1)
    )

    identity_4 = torch.eye(4, device=viewmats.device, dtype=torch.float32)
    viewmats = torch.where(valid[..., None, None], viewmats, identity_4)
    height = image_sizes[..., 0].clamp_min(1.0)
    width = image_sizes[..., 1].clamp_min(1.0)
    normalized_k = torch.zeros_like(intrinsics)
    normalized_k[..., 0, 0] = intrinsics[..., 0, 0] / width
    normalized_k[..., 1, 1] = intrinsics[..., 1, 1] / height
    normalized_k[..., 0, 2] = intrinsics[..., 0, 2] / width - 0.5
    normalized_k[..., 1, 2] = intrinsics[..., 1, 2] / height - 0.5
    normalized_k[..., 2, 2] = 1.0
    identity_3 = torch.eye(3, device=viewmats.device, dtype=torch.float32)
    normalized_k = torch.where(
        valid[..., None, None], normalized_k, identity_3
    )

    projection = torch.einsum(
        "...ij,...jk->...ik",
        _lift_intrinsics(normalized_k),
        viewmats,
    )
    projection_inv = torch.einsum(
        "...ij,...jk->...ik",
        _invert_se3(viewmats),
        _lift_intrinsics(_invert_intrinsics(normalized_k)),
    )
    return projection, projection_inv


def _apply_projective_block(
    features: torch.Tensor,
    matrix: torch.Tensor,
    *,
    num_frames: int,
    num_patches: int,
) -> torch.Tensor:
    batch_size, num_heads, seq_len, feature_dim = features.shape
    if seq_len != num_frames * num_patches or feature_dim % 4:
        raise ValueError(
            "Invalid projective block shape: "
            f"features={tuple(features.shape)}, frames={num_frames}, "
            f"patches={num_patches}"
        )
    features = features.reshape(
        batch_size,
        num_heads,
        num_frames,
        num_patches,
        feature_dim // 4,
        4,
    )
    return torch.einsum(
        "bfij,bhfpqj->bhfpqi", matrix, features
    ).reshape(batch_size, num_heads, seq_len, feature_dim)


def _spatial_rope_coefficients(
    grid_height: int,
    grid_width: int,
    feature_dim: int,
    *,
    device: torch.device,
) -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    if feature_dim % 2:
        raise ValueError(f"Spatial RoPE feature_dim must be even, got {feature_dim}")
    x_positions = torch.arange(grid_width, device=device).repeat(grid_height)
    y_positions = torch.arange(grid_height, device=device).repeat_interleave(grid_width)
    frequencies = 1.0 / (
        100.0
        ** (
            torch.arange(feature_dim // 2, device=device, dtype=torch.float32)
            / (feature_dim // 2)
        )
    )

    def coefficients(positions: torch.Tensor):
        angles = positions.float()[:, None] * frequencies[None]
        return angles.cos()[None, None], angles.sin()[None, None]

    return coefficients(x_positions), coefficients(y_positions)


def _apply_spatial_rope(
    features: torch.Tensor,
    coefficients: tuple[torch.Tensor, torch.Tensor],
    *,
    num_frames: int,
    inverse: bool = False,
) -> torch.Tensor:
    cos, sin = coefficients
    cos = cos.repeat(1, 1, num_frames, 1).to(features)
    sin = sin.repeat(1, 1, num_frames, 1).to(features)
    x_part, y_part = features.chunk(2, dim=-1)
    if inverse:
        return torch.cat(
            [cos * x_part - sin * y_part, sin * x_part + cos * y_part],
            dim=-1,
        )
    return torch.cat(
        [cos * x_part + sin * y_part, -sin * x_part + cos * y_part],
        dim=-1,
    )


def _apply_prope_input(
    features: torch.Tensor,
    projection_matrix: torch.Tensor,
    x_coefficients: tuple[torch.Tensor, torch.Tensor],
    y_coefficients: tuple[torch.Tensor, torch.Tensor],
    *,
    num_frames: int,
    num_patches: int,
) -> torch.Tensor:
    projective_dim = features.shape[-1] // 2
    x_dim = features.shape[-1] // 4
    projective, x_features, y_features = features.split(
        [projective_dim, x_dim, x_dim], dim=-1
    )
    return torch.cat(
        [
            _apply_projective_block(
                projective,
                projection_matrix,
                num_frames=num_frames,
                num_patches=num_patches,
            ),
            _apply_spatial_rope(
                x_features, x_coefficients, num_frames=num_frames
            ),
            _apply_spatial_rope(
                y_features, y_coefficients, num_frames=num_frames
            ),
        ],
        dim=-1,
    )


def _restore_prope_output(
    features: torch.Tensor,
    projection: torch.Tensor,
    x_coefficients: tuple[torch.Tensor, torch.Tensor],
    y_coefficients: tuple[torch.Tensor, torch.Tensor],
    *,
    num_frames: int,
    num_patches: int,
) -> torch.Tensor:
    projective_dim = features.shape[-1] // 2
    x_dim = features.shape[-1] // 4
    projective, x_features, y_features = features.split(
        [projective_dim, x_dim, x_dim], dim=-1
    )
    return torch.cat(
        [
            _apply_projective_block(
                projective,
                projection,
                num_frames=num_frames,
                num_patches=num_patches,
            ),
            _apply_spatial_rope(
                x_features,
                x_coefficients,
                num_frames=num_frames,
                inverse=True,
            ),
            _apply_spatial_rope(
                y_features,
                y_coefficients,
                num_frames=num_frames,
                inverse=True,
            ),
        ],
        dim=-1,
    )


class ProjectiveRoPEAttention(nn.Module):
    """Self-attention over multi-frame image patches using full PRoPE."""

    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.0):
        super().__init__()
        if embed_dim % num_heads:
            raise ValueError("embed_dim must be divisible by num_heads")
        self.embed_dim = int(embed_dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.embed_dim // self.num_heads
        if self.head_dim % 8:
            raise ValueError(
                "PRoPE head_dim must be divisible by 8, "
                f"got {self.head_dim}"
            )
        self.qkv = nn.Linear(self.embed_dim, self.embed_dim * 3)
        self.proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.attn_dropout = nn.Dropout(dropout)
        self.proj_dropout = nn.Dropout(dropout)

    def forward(
        self,
        tokens: torch.Tensor,
        viewmats: torch.Tensor,
        intrinsics: torch.Tensor,
        image_sizes: torch.Tensor | None,
        frame_mask: torch.Tensor,
        grid_shape: tuple[int, int],
    ) -> torch.Tensor:
        batch_size, num_frames, num_patches, embed_dim = tokens.shape
        grid_height, grid_width = grid_shape
        if num_patches != grid_height * grid_width:
            raise ValueError(
                f"Expected {grid_height * grid_width} patches, got {num_patches}"
            )
        if viewmats.shape != (batch_size, num_frames, 4, 4):
            raise ValueError(
                "Expected viewmats shape "
                f"{(batch_size, num_frames, 4, 4)}, got {tuple(viewmats.shape)}"
            )
        if frame_mask.shape != (batch_size, num_frames):
            raise ValueError(
                f"Expected frame_mask shape {(batch_size, num_frames)}, "
                f"got {tuple(frame_mask.shape)}"
            )

        seq_len = num_frames * num_patches
        qkv = self.qkv(tokens.reshape(batch_size, seq_len, embed_dim))
        qkv = qkv.reshape(
            batch_size,
            seq_len,
            3,
            self.num_heads,
            self.head_dim,
        ).permute(2, 0, 3, 1, 4)
        query, key, value = qkv.unbind(dim=0)

        projection, projection_inv = _safe_projective_matrices(
            viewmats,
            intrinsics,
            image_sizes,
        )
        x_coefficients, y_coefficients = _spatial_rope_coefficients(
            grid_height,
            grid_width,
            self.head_dim // 4,
            device=tokens.device,
        )
        original_dtype = query.dtype
        query = _apply_prope_input(
            query.float(),
            projection.transpose(-1, -2),
            x_coefficients,
            y_coefficients,
            num_frames=num_frames,
            num_patches=num_patches,
        )
        key = _apply_prope_input(
            key.float(),
            projection_inv,
            x_coefficients,
            y_coefficients,
            num_frames=num_frames,
            num_patches=num_patches,
        )
        value = _apply_prope_input(
            value.float(),
            projection_inv,
            x_coefficients,
            y_coefficients,
            num_frames=num_frames,
            num_patches=num_patches,
        )

        scores = torch.matmul(query, key.transpose(-1, -2)) / math.sqrt(
            self.head_dim
        )
        token_mask = frame_mask[:, :, None].expand(
            batch_size, num_frames, num_patches
        ).reshape(batch_size, seq_len)
        scores = scores.masked_fill(
            ~token_mask[:, None, None, :], torch.finfo(scores.dtype).min
        )
        probabilities = torch.softmax(scores, dim=-1)
        has_context = token_mask.any(dim=-1)
        probabilities = torch.where(
            has_context[:, None, None, None],
            probabilities,
            torch.zeros_like(probabilities),
        )
        output = torch.matmul(self.attn_dropout(probabilities), value)
        output = _restore_prope_output(
            output,
            projection,
            x_coefficients,
            y_coefficients,
            num_frames=num_frames,
            num_patches=num_patches,
        )
        output = output.to(dtype=original_dtype)
        output = output.transpose(1, 2).reshape(
            batch_size, seq_len, embed_dim
        )
        output = self.proj_dropout(self.proj(output))
        output = output.reshape(batch_size, num_frames, num_patches, embed_dim)
        return output * frame_mask[:, :, None, None].to(output.dtype)


class FullImagePRoPEBlock(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = ProjectiveRoPEAttention(embed_dim, num_heads, dropout)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = Mlp(
            in_features=embed_dim,
            hidden_features=int(embed_dim * mlp_ratio),
            drop=dropout,
        )

    def forward(self, tokens: torch.Tensor, **attention_kwargs) -> torch.Tensor:
        tokens = tokens + self.attn(self.norm1(tokens), **attention_kwargs)
        return tokens + self.mlp(self.norm2(tokens))


class FullImagePRoPEConditioner(nn.Module):
    """Reduce PRoPE-enriched full-image patches to one condition per frame."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        attention_dim: int = 512,
        num_heads: int = 8,
        num_layers: int = 1,
        temporal_window: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
    ):
        super().__init__()
        if temporal_window <= 0:
            raise ValueError("temporal_window must be positive")
        self.temporal_window = int(temporal_window)
        self.input_proj = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, attention_dim),
        )
        self.blocks = nn.ModuleList(
            [
                FullImagePRoPEBlock(
                    attention_dim,
                    num_heads,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )
        self.output_proj = nn.Sequential(
            nn.LayerNorm(attention_dim),
            nn.Linear(attention_dim, output_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            zero_module(nn.Linear(output_dim, output_dim)),
        )

    def forward(
        self,
        patch_tokens: torch.Tensor,
        viewmats: torch.Tensor,
        intrinsics: torch.Tensor,
        image_sizes: torch.Tensor | None,
        frame_mask: torch.Tensor,
        grid_shape: tuple[int, int],
    ) -> torch.Tensor:
        if patch_tokens.ndim != 4:
            raise ValueError(
                "Expected patch_tokens shape (B,L,N,C), "
                f"got {tuple(patch_tokens.shape)}"
            )
        tokens = self.input_proj(patch_tokens)
        outputs = []
        num_frames = tokens.shape[1]
        for start in range(0, num_frames, self.temporal_window):
            end = min(start + self.temporal_window, num_frames)
            window = tokens[:, start:end]
            window_kwargs = {
                "viewmats": viewmats[:, start:end],
                "intrinsics": (
                    intrinsics
                    if intrinsics.ndim == 3
                    else intrinsics[:, start:end]
                ),
                "image_sizes": (
                    None
                    if image_sizes is None
                    else (
                        image_sizes
                        if image_sizes.ndim == 2
                        else image_sizes[:, start:end]
                    )
                ),
                "frame_mask": frame_mask[:, start:end],
                "grid_shape": grid_shape,
            }
            for block in self.blocks:
                window = block(window, **window_kwargs)
            outputs.append(window)
        tokens = torch.cat(outputs, dim=1)
        frame_features = tokens.mean(dim=2)
        conditions = self.output_proj(frame_features)
        return conditions * frame_mask[..., None].to(conditions.dtype)
