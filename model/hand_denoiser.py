"""
Hand Denoiser - Transformer-based denoiser for hand motion generation

Based on GENMO's genmo_denoiser.py but adapted for:
1. Dual-hand MANO parameters
2. Scene condition (depth+RGB) with cross-attention
3. Text condition with cross-attention
4. Scene-Text fusion (方案1: scene and text attend to each other first)

Key architecture:
    x_t (noisy motion) + conditions -> Transformer -> x_0 (denoised motion)

Conditions:
    - 2D keypoints (kp2d): 21 joints per hand
    - Camera info (f_cliffcam, f_cam_angvel, f_cam_tvel)
    - Image features (f_imgseq) - optional
    - Scene features (depth+RGB via DINOv2)
    - Text features (via T5)

TODO/Modification points:
1. Adjust num_layers, num_heads for your compute budget
2. Tune scene_text_fusion layers
3. Add/remove condition types as needed
"""

import json

import torch
import torch.nn as nn
from einops import repeat, rearrange
from timm.models.vision_transformer import Mlp

from model.network.pe import PositionalEncoding
from model.network.encoder_rope import (
    DecoderRoPEBlock,
    EncoderRoPEBlock,
)
from model.network.layer import zero_module
from model.utils.net_utils import length_to_mask


class TimestepEmbedder(nn.Module):
    """Embed diffusion timestep

    Args:
        pe_dim: PositionalEncoding 的维度（sinusoidal embedding 维度）
        output_dim: 输出维度（需要和 f_cond 维度匹配以便相加）
        sequence_pos_encoder: PositionalEncoding 实例
    """
    def __init__(self, pe_dim, output_dim, sequence_pos_encoder):
        super().__init__()
        self.sequence_pos_encoder = sequence_pos_encoder

        # PE(pe_dim) -> MLP -> output_dim
        self.time_embed = nn.Sequential(
            nn.Linear(pe_dim, output_dim),
            nn.SiLU(),
            nn.Linear(output_dim, output_dim),
        )

    def forward(self, timesteps):
        # timesteps: (B,) or (B, 1)
        if timesteps.dim() == 2:
            timesteps = timesteps.squeeze(-1)
        return self.time_embed(self.sequence_pos_encoder.pe[timesteps])


def _parse_ca_layer_idx(ca_mode: str, num_layers: int) -> list[int]:
    if ca_mode == "first":
        return [0]
    if ca_mode == "all":
        return list(range(num_layers))
    if ca_mode.startswith("every_"):
        interval = int(ca_mode.split("_")[1])
        return list(range(0, num_layers, interval))
    if ca_mode == "none":
        return []
    raise ValueError(f"Invalid cross-attention mode: {ca_mode}")


def _sanitize_memory_key_padding_mask(
    key_padding_mask: torch.Tensor | None,
) -> torch.Tensor | None:
    if key_padding_mask is None:
        return None

    # If every memory token is masked for a sample, attention logits become all
    # -inf and softmax produces NaNs. Keep zero tokens but disable the mask.
    fully_masked = key_padding_mask.all(dim=1)
    if fully_masked.any():
        key_padding_mask = key_padding_mask.clone()
        key_padding_mask[fully_masked] = False
    return key_padding_mask


def _build_local_attention_mask(
    batch_size: int,
    seq_len: int,
    window_size: int,
    device: torch.device,
) -> torch.Tensor | None:
    if window_size <= 0 or seq_len <= window_size:
        return None

    attn_mask = torch.ones(batch_size, seq_len, seq_len, dtype=torch.bool, device=device)
    effective_window = min(window_size, seq_len)
    half_window = effective_window // 2
    for frame_idx in range(seq_len):
        start = max(0, frame_idx - half_window)
        end = min(seq_len, frame_idx + half_window)
        end = max(effective_window, end)
        start = min(seq_len - effective_window, start)
        attn_mask[:, frame_idx, start:end] = False
    return attn_mask


class HandDenoiser(nn.Module):
    """
    Transformer denoiser for hand motion generation

    Key design (方案1 - Scene-Text Fusion):
        1. Encode scene (depth+RGB) -> scene_tokens
        2. Encode text -> text_tokens
        3. Scene-Text fusion: scene and text attend to each other
        4. Motion tokens attend to fused scene-text context
        5. Self-attention among motion tokens
        6. Decode to MANO parameters
    """

    def __init__(
        self,
        # Motion
        output_dim=230,  # MANO dual-hand dimension
        xt_dim=230,      # Input motion dimension
        max_len=120,     # Max sequence length

        # Conditions
        kp2d_dim=21,     # 21 joints per hand
        cliffcam_dim=3,
        cam_angvel_dim=6,
        cam_tvel_dim=3,
        imgseq_dim=1024,

        # Scene
        scene_token_dim=512,  # From SceneEncoder
        num_scene_tokens=256,  # From DINOv2

        # Text
        encoded_text_dim=1024,  # From T5
        max_text_len=77,

        # Architecture
        latent_dim=512,
        num_layers=12,
        num_heads=8,
        mlp_ratio=4.0,
        dropout=0.1,
        attn_chunk_size=256,
        motion_camera_prope=False,
        motion_camera_prope_mode="split",

        # Scene-Text fusion (方案2: direct concat, no separate fusion layers)
        use_scene_text_fusion=False,  # Set to False for direct concat

        # Text cross-attention config
        text_ca_mode="every_2",  # "first", "all", "every_2", "every_3", etc.
        text_ca_use_self_attn=False,

        # Scene cross-attention config
        scene_ca_mode="every_2",  # "first", "all", "every_2", "every_3", etc.
        scene_ca_use_self_attn=False,
        context_ca_mode="every_2",  # Joint scene-text context cross-attention
        context_ca_strategy="joint",  # "joint" or "split"

        # Pred-cam stats
        pred_cam_dim=6,
        pred_cam_parameterization="stats_affine",
        pred_cam_stats_path=None,
        pred_cam_stats_key="global",
        pred_cam_direct_init_s=10.0,

        # Coordinate token
        coord_token_mode="none",  # "none" or "append_text"
        coord_dim=2,

        # Initial MANO state token
        mano0_token_mode="none",  # "none" or "append_scene"
        mano0_source="cam",
        mano0_dim=109,

        **kwargs,
    ):
        super().__init__()

        self.output_dim = output_dim
        self.max_len = max_len
        self.latent_dim = latent_dim
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.dropout = dropout
        self.attn_chunk_size = attn_chunk_size
        # Bool configs retain the historical split-head implementation.
        # "parallel" opts in through the existing structured config key.
        if isinstance(motion_camera_prope, str):
            if motion_camera_prope not in {"split", "parallel"}:
                raise ValueError(f"Invalid motion_camera_prope: {motion_camera_prope}")
            motion_camera_prope_mode = motion_camera_prope
        self.motion_camera_prope = bool(motion_camera_prope)
        self.motion_camera_prope_mode = motion_camera_prope_mode
        self.context_ca_strategy = context_ca_strategy
        self.coord_token_mode = coord_token_mode
        self.coord_dim = coord_dim
        self.mano0_token_mode = mano0_token_mode
        self.mano0_source = mano0_source
        self.mano0_dim = mano0_dim
        self._attention_recorder = None
        self._attention_branch = "conditional"

        # ===== Input embedders ===== #
        # Motion input: x_t (noisy motion) - will be concatenated with f_cond
        # No separate input_proj needed (following GENMO's approach)

        # 2D keypoints (per hand, 21 joints)
        self.learned_pos_linear = nn.Linear(2, 32)
        self.learned_pos_params = nn.Parameter(
            torch.randn(21, 32), requires_grad=True
        )
        self.embed_kp2d = Mlp(
            21 * 32,
            hidden_features=latent_dim * 2,
            out_features=latent_dim,
            drop=dropout,
        )

        # Camera conditions
        self.cliffcam_embedder = nn.Sequential(
            nn.Linear(cliffcam_dim, latent_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            zero_module(nn.Linear(latent_dim, latent_dim)),
        )

        self.cam_angvel_embedder = nn.Sequential(
            nn.Linear(cam_angvel_dim, latent_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            zero_module(nn.Linear(latent_dim, latent_dim)),
        )

        self.cam_tvel_embedder = nn.Sequential(
            nn.Linear(cam_tvel_dim, latent_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            zero_module(nn.Linear(latent_dim, latent_dim)),
        )

        # Image features (optional)
        self.imgseq_embedder = nn.Sequential(
            nn.LayerNorm(imgseq_dim),
            zero_module(nn.Linear(imgseq_dim, latent_dim)),
        )

        # Timestep embedding
        # Timestep 应该对左右手是相同的，所以使用 latent_dim (512)
        self.sequence_pos_encoder = PositionalEncoding(latent_dim, dropout=0)  # 512
        self.embed_timestep = TimestepEmbedder(
            pe_dim=latent_dim,           # 512 - 单手维度
            output_dim=latent_dim,       # 512 - 输出单手维度
            sequence_pos_encoder=self.sequence_pos_encoder
        )

        transformer_dim = latent_dim * 2  # 512 * 2 = 1024 for dual hands

        # ===== Scene encoder projection ===== #
        # Project scene tokens to transformer_dim (1024)
        self.scene_proj = nn.Linear(scene_token_dim, transformer_dim)

        # ===== Text encoder projection ===== #
        # Project text tokens to transformer_dim (1024)
        self.text_proj = nn.Linear(encoded_text_dim, transformer_dim)

        # Text position encoding (separate from timestep PE, uses transformer_dim)
        self.text_pos_encoder = PositionalEncoding(transformer_dim, dropout=0)  # 1024
        self.context_modality_embed = nn.Embedding(2, transformer_dim)

        # ===== Scene-Text Fusion (方案2: direct concat) ===== #
        # No separate fusion layers - just concat scene and text tokens
        self.use_scene_text_fusion = use_scene_text_fusion

        # ===== Main Transformer Blocks ===== #
        # Work in dual-hand space (latent_dim * 2)
        
        self.transformer_dim = transformer_dim

        self.blocks = nn.ModuleList([
            EncoderRoPEBlock(
                transformer_dim, num_heads * 2,  # 1024 dim, 16 heads
                mlp_ratio=mlp_ratio,
                dropout=dropout,
                attn_chunk_size=attn_chunk_size,
                camera_prope=self.motion_camera_prope,
                camera_prope_mode=self.motion_camera_prope_mode,
            )
            for _ in range(num_layers)
        ])

        if context_ca_strategy not in {"joint", "split"}:
            raise ValueError(f"Invalid context_ca_strategy: {context_ca_strategy}")
        if coord_token_mode not in {"none", "append_text"}:
            raise ValueError(f"Invalid coord_token_mode: {coord_token_mode}")
        if mano0_token_mode not in {"none", "append_scene"}:
            raise ValueError(f"Invalid mano0_token_mode: {mano0_token_mode}")
        if mano0_source != "cam":
            raise ValueError(f"Invalid mano0_source: {mano0_source}")

        if self.coord_token_mode == "append_text":
            self.coord_proj = nn.Sequential(
                nn.Linear(coord_dim, transformer_dim),
                nn.SiLU(),
                nn.Linear(transformer_dim, transformer_dim),
            )
            self.null_coord_token = nn.Parameter(
                torch.randn(1, 1, transformer_dim) * 0.02
            )
            self.coord_modality_embed = nn.Parameter(
                torch.zeros(1, 1, transformer_dim)
            )

        # ===== Joint Scene-Text Context Cross-Attention Layers ===== #
        if self.context_ca_strategy == "joint":
            self.context_ca_layer_idx = _parse_ca_layer_idx(context_ca_mode, num_layers)
        else:
            self.context_ca_layer_idx = []
        self.context_ca_layers = nn.ModuleDict()
        for idx in self.context_ca_layer_idx:
            self.context_ca_layers[f"{idx}"] = DecoderRoPEBlock(
                transformer_dim, num_heads * 2,  # Match transformer_dim
                use_self_attn=False,
                mlp_ratio=mlp_ratio,
                dropout=dropout,
                attn_chunk_size=attn_chunk_size,
            )

        # ===== Split Text / Scene Cross-Attention Layers ===== #
        if self.context_ca_strategy == "split":
            self.text_ca_layer_idx = _parse_ca_layer_idx(text_ca_mode, num_layers)
            self.scene_ca_layer_idx = _parse_ca_layer_idx(scene_ca_mode, num_layers)
        else:
            self.text_ca_layer_idx = []
            self.scene_ca_layer_idx = []

        self.text_ca_layers = nn.ModuleDict()
        for idx in self.text_ca_layer_idx:
            self.text_ca_layers[f"{idx}"] = DecoderRoPEBlock(
                transformer_dim, num_heads * 2,
                use_self_attn=text_ca_use_self_attn,
                mlp_ratio=mlp_ratio,
                dropout=dropout,
                attn_chunk_size=attn_chunk_size,
            )

        self.scene_ca_layers = nn.ModuleDict()
        for idx in self.scene_ca_layer_idx:
            self.scene_ca_layers[f"{idx}"] = DecoderRoPEBlock(
                transformer_dim, num_heads * 2,
                use_self_attn=scene_ca_use_self_attn,
                mlp_ratio=mlp_ratio,
                dropout=dropout,
                attn_chunk_size=attn_chunk_size,
            )

        # ===== Output Head ===== #
        self.final_layer = Mlp(latent_dim*2, out_features=output_dim)

        # ===== Pred Cam Head ===== #
        # Camera parameters prediction head (similar to GENMO)
        self.pred_cam_head = pred_cam_dim > 0
        self.pred_cam_parameterization = str(pred_cam_parameterization)
        if self.pred_cam_parameterization not in {"stats_affine", "direct"}:
            raise ValueError(
                "pred_cam_parameterization must be 'stats_affine' or 'direct', "
                f"got {self.pred_cam_parameterization!r}"
            )
        self.pred_cam_stats_path = (
            str(pred_cam_stats_path) if pred_cam_stats_path is not None else None
        )
        self.pred_cam_stats_key = str(pred_cam_stats_key)
        self.pred_cam_direct_init_s = float(pred_cam_direct_init_s)
        if self.pred_cam_head:
            self.pred_cam_head = Mlp(latent_dim * 2, out_features=pred_cam_dim)
            pred_cam_mean = torch.zeros(pred_cam_dim, dtype=torch.float32)
            pred_cam_std = torch.ones(pred_cam_dim, dtype=torch.float32)
            pred_cam_stat_names = []
            pred_cam_stat_means = []
            pred_cam_stat_stds = []
            pred_cam_stats_index = {}
            default_pred_cam_stats_key = pred_cam_stats_key
            if self.pred_cam_parameterization == "direct":
                if pred_cam_stats_path is not None:
                    raise ValueError(
                        "direct pred_cam_parameterization requires "
                        "pred_cam_stats_path=null"
                    )
                if pred_cam_dim % 3 != 0:
                    raise ValueError(
                        "direct pred_cam initialization requires pred_cam_dim "
                        f"to be divisible by 3, got {pred_cam_dim}"
                    )
                if not torch.isfinite(torch.tensor(self.pred_cam_direct_init_s)):
                    raise ValueError("pred_cam_direct_init_s must be finite")
                if self.pred_cam_direct_init_s <= 0:
                    raise ValueError("pred_cam_direct_init_s must be positive")
                nn.init.zeros_(self.pred_cam_head.fc2.weight)
                nn.init.zeros_(self.pred_cam_head.fc2.bias)
                with torch.no_grad():
                    self.pred_cam_head.fc2.bias[0::3].fill_(
                        self.pred_cam_direct_init_s
                    )
                pred_cam_stats_index[pred_cam_stats_key] = 0
                pred_cam_stat_names = [pred_cam_stats_key]
                pred_cam_stat_means = [pred_cam_mean]
                pred_cam_stat_stds = [pred_cam_std]
            elif pred_cam_stats_path is not None:
                with open(pred_cam_stats_path, "r", encoding="utf-8") as f:
                    stats_payload = json.load(f)
                if pred_cam_stats_key not in stats_payload:
                    raise KeyError(
                        f"pred_cam_stats_key={pred_cam_stats_key!r} not found in {pred_cam_stats_path}"
                    )
                stats_entry = stats_payload[pred_cam_stats_key]
                pred_cam_mean = torch.as_tensor(stats_entry["mean"], dtype=torch.float32)
                pred_cam_std = torch.as_tensor(stats_entry["std"], dtype=torch.float32)
                if pred_cam_mean.shape != (pred_cam_dim,) or pred_cam_std.shape != (pred_cam_dim,):
                    raise ValueError(
                        f"Expected pred_cam stats shape {(pred_cam_dim,)}, "
                        f"got mean={tuple(pred_cam_mean.shape)}, std={tuple(pred_cam_std.shape)}"
                    )
                pred_cam_std = torch.clamp(pred_cam_std, min=1e-6)
                for stats_name, stats_value in stats_payload.items():
                    if not isinstance(stats_value, dict):
                        continue
                    if "mean" not in stats_value or "std" not in stats_value:
                        continue
                    stats_mean = torch.as_tensor(stats_value["mean"], dtype=torch.float32)
                    stats_std = torch.as_tensor(stats_value["std"], dtype=torch.float32)
                    if stats_mean.shape != (pred_cam_dim,) or stats_std.shape != (pred_cam_dim,):
                        continue
                    pred_cam_stats_index[stats_name] = len(pred_cam_stat_names)
                    pred_cam_stat_names.append(stats_name)
                    pred_cam_stat_means.append(stats_mean)
                    pred_cam_stat_stds.append(torch.clamp(stats_std, min=1e-6))
                if not pred_cam_stat_names:
                    pred_cam_stats_index[pred_cam_stats_key] = 0
                    pred_cam_stat_names = [pred_cam_stats_key]
                    pred_cam_stat_means = [pred_cam_mean]
                    pred_cam_stat_stds = [pred_cam_std]
                if default_pred_cam_stats_key not in pred_cam_stats_index:
                    default_pred_cam_stats_key = (
                        "global" if "global" in pred_cam_stats_index else pred_cam_stat_names[0]
                    )
            else:
                pred_cam_stats_index[pred_cam_stats_key] = 0
                pred_cam_stat_names = [pred_cam_stats_key]
                pred_cam_stat_means = [pred_cam_mean]
                pred_cam_stat_stds = [pred_cam_std]
            self.register_buffer(
                "pred_cam_mean",
                pred_cam_mean,
                persistent=False,
            )
            self.register_buffer(
                "pred_cam_std",
                pred_cam_std,
                persistent=False,
            )
            self.register_buffer(
                "pred_cam_mean_table",
                torch.stack(pred_cam_stat_means, dim=0),
                persistent=False,
            )
            self.register_buffer(
                "pred_cam_std_table",
                torch.stack(pred_cam_stat_stds, dim=0),
                persistent=False,
            )
            self.pred_cam_stats_index = pred_cam_stats_index
            self.default_pred_cam_stats_key = default_pred_cam_stats_key
            self.pred_cam_stat_names = tuple(pred_cam_stat_names)

        # Combine x_t and conditions (following GENMO's concat approach)
        # x_t: (B, L, xt_dim=230)
        # f_cond: (B, L, latent_dim*2=1024) - dual hands (512+512)
        # After concat: (B, L, 230+1024=1254)
        # Map to Transformer working dim (latent_dim*2=1024)
        self.add_cond_linear = nn.Linear(xt_dim + latent_dim*2, latent_dim*2)

    def set_attention_branch(self, branch):
        self._attention_branch = str(branch)

    def set_attention_recorder(self, recorder):
        """Attach a runtime recorder to cross-attention modules only."""
        self._attention_recorder = recorder

        def bind_layers(prefix, layers):
            for layer_idx, layer in layers.items():
                cross_attn = layer.cross_attn
                if not hasattr(cross_attn, "set_attention_recorder"):
                    if recorder is not None:
                        raise TypeError(
                            f"{prefix}.layer_{layer_idx} does not use RoPEAttention"
                        )
                    continue
                cross_attn.set_attention_recorder(
                    recorder,
                    name=f"{prefix}.layer_{layer_idx}",
                )

        bind_layers("context", self.context_ca_layers)
        bind_layers("text", self.text_ca_layers)
        bind_layers("scene", self.scene_ca_layers)

    def _resolve_pred_cam_stats(self, inputs, batch_size, device, dtype):
        if not self.pred_cam_head:
            raise RuntimeError("pred_cam stats requested but pred_cam_head is disabled")

        # Always use the config-defined pred_cam_stats_key, regardless of dataset
        default_idx = self.pred_cam_stats_index[self.default_pred_cam_stats_key]
        stat_indices = torch.full(
            (batch_size,),
            default_idx,
            dtype=torch.long,
            device=self.pred_cam_mean_table.device,
        )

        mean = self.pred_cam_mean_table.index_select(0, stat_indices).to(device=device, dtype=dtype)
        std = self.pred_cam_std_table.index_select(0, stat_indices).to(device=device, dtype=dtype)
        return mean[:, None, :], std[:, None, :]

    def forward(
        self,
        x_t,           # (B, L, D) - noisy motion
        timesteps,     # (B,) - diffusion timesteps
        y,             # dict with conditions
        inputs=None,   # additional inputs
        return_aux=False,
        **kwargs
    ):
        """
        Args:
            x_t: (B, L, D) - noisy motion at timestep t
            timesteps: (B,) - diffusion timesteps
            y: dict containing:
                - f_cond: (B, L, latent_dim) - frame-level conditions (already embedded)
                - encoded_text: (B, max_text_len, text_dim) - text features
                - text_frame_mask: optional (B, L) bool mask. True means that
                  the corresponding motion frame may cross-attend to text.
                - scene_tokens: (B, L, N_scene, scene_dim) - scene features
                - mask: (B, L) - valid frame mask
                - length: (B,) - sequence lengths

        Returns:
            dict with:
                - pred_x_start: (B, L, D) - predicted clean motion
        """
        B, L, D = x_t.shape
        device = x_t.device
        if self._attention_recorder is not None:
            self._attention_recorder.set_context(
                branch=self._attention_branch,
                timesteps=timesteps,
            )

        # Get conditions
        f_cond = y.get('f_cond')  # (B, L, latent_dim)
        encoded_text = y.get('encoded_text')  # (B, max_text_len, text_dim)
        text_frame_mask = y.get('text_frame_mask')  # optional (B, L)
        scene_tokens = y.get('scene_tokens')  # (B, L, N_scene, scene_dim)
        has_text_sample = y.get('has_text_sample')  # (B,)
        has_scene_sample = y.get('has_scene_sample')  # (B,)
        coord_ratio = y.get('coord_ratio')  # (B, N, 2)
        coord_mask = y.get('coord_mask')  # (B, N)
        has_coord_sample = y.get('has_coord_sample')  # (B,)
        mano0_tokens = y.get('mano0_tokens')  # (B, 2, transformer_dim)
        mask = y.get('mask')  # (B, L)
        length = y.get('length')  # (B,)

        camera_projection = camera_projection_inv = None
        if self.motion_camera_prope:
            camera_projection = y.get("camera_projection")
            camera_projection_inv = y.get("camera_projection_inv")
            camera_valid = y.get("camera_valid")
            if camera_projection is None or camera_projection_inv is None or camera_valid is None:
                raise ValueError("motion_camera_prope requires camera projections and camera_valid")
            if tuple(camera_valid.shape) != (B, L):
                raise ValueError("camera_valid must have shape (B,T)")
            identity = torch.eye(4, device=device, dtype=torch.float32)
            camera_projection = torch.where(camera_valid[..., None, None], camera_projection, identity)
            camera_projection_inv = torch.where(camera_valid[..., None, None], camera_projection_inv, identity)

        # Embed timestep
        t_emb = self.embed_timestep(timesteps)  # (B, latent_dim=512)
        if t_emb.dim() > 2:
            t_emb = t_emb.reshape(B, -1)

        # Broadcast timestep to dual hands (same timestep for both hands)
        t_emb_dual = torch.cat([t_emb, t_emb], dim=-1)[:, None, :]  # (B, 1, 1024)
        f_cond = f_cond + t_emb_dual  # Both hands get the same timestep info

        # Combine x_t with frame conditions
        x_cond = torch.cat([x_t, f_cond], dim=-1)  # (B, L, D + latent_dim)
        x = self.add_cond_linear(x_cond)  # (B, L, latent_dim)

        # ===== Process Scene Tokens ===== #
        if scene_tokens is not None:
            # scene_tokens: (B, L, N_scene, scene_dim)  但是这里的L是1
            # Average over time or use first frame
            scene_tokens_first = scene_tokens[:, 0]  # (B, N_scene, scene_dim)
            scene_tokens_proj = self.scene_proj(scene_tokens_first)  # (B, N_scene, transformer_dim)
            scene_tokens_proj = scene_tokens_proj + self.context_modality_embed.weight[1].view(1, 1, -1)
            if has_scene_sample is not None:
                has_scene_sample = has_scene_sample.to(device=device, dtype=torch.bool)
                scene_tokens_proj = scene_tokens_proj * has_scene_sample[:, None, None].to(scene_tokens_proj.dtype)
                scene_key_padding_mask = ~has_scene_sample[:, None].expand(-1, scene_tokens_proj.shape[1])
            else:
                scene_key_padding_mask = torch.zeros(
                    B, scene_tokens_proj.shape[1], dtype=torch.bool, device=device
                )
        else:
            scene_tokens_proj = None
            scene_key_padding_mask = None

        # ===== Process Initial MANO Tokens ===== #
        mano0_key_padding_mask = None
        if self.mano0_token_mode != "append_scene":
            mano0_tokens = None
        elif mano0_tokens is not None:
            mano0_tokens = mano0_tokens.to(device=device, dtype=x.dtype)
            if (
                mano0_tokens.ndim != 3
                or mano0_tokens.shape[0] != B
                or mano0_tokens.shape[1] != 2
                or mano0_tokens.shape[2] != self.transformer_dim
            ):
                raise ValueError(
                    f"Expected mano0_tokens shape (B,2,{self.transformer_dim}), got {tuple(mano0_tokens.shape)}"
                )
            mano0_key_padding_mask = torch.zeros(
                B,
                mano0_tokens.shape[1],
                dtype=torch.bool,
                device=device,
            )

        if mano0_tokens is not None:
            if scene_tokens_proj is None:
                scene_tokens_proj = mano0_tokens
                scene_key_padding_mask = mano0_key_padding_mask
            else:
                scene_tokens_proj = torch.cat([scene_tokens_proj, mano0_tokens], dim=1)
                scene_key_padding_mask = torch.cat(
                    [scene_key_padding_mask, mano0_key_padding_mask],
                    dim=1,
                )

        # ===== Process Text Tokens ===== #
        if encoded_text is not None:
            text_tokens = self.text_proj(encoded_text)  # (B, max_text_len, transformer_dim)
            text_tokens = self.text_pos_encoder(text_tokens, batch_first=True)  # Use separate PE
            text_tokens = text_tokens + self.context_modality_embed.weight[0].view(1, 1, -1)
            text_key_padding_mask = encoded_text.abs().sum(dim=-1) == 0
            if has_text_sample is not None:
                has_text_sample = has_text_sample.to(device=device, dtype=torch.bool)
                text_tokens = text_tokens * has_text_sample[:, None, None].to(text_tokens.dtype)
                text_key_padding_mask = text_key_padding_mask | (~has_text_sample[:, None])
            if self.coord_token_mode == "append_text":
                if coord_ratio is not None:
                    coord_ratio = coord_ratio.to(device=device, dtype=text_tokens.dtype)
                    if coord_ratio.dim() == 1:
                        coord_ratio = coord_ratio.view(1, 1, -1).expand(B, -1, -1)
                    elif coord_ratio.dim() == 2:
                        if coord_ratio.shape[0] == B:
                            coord_ratio = coord_ratio[:, None, :]
                        elif B == 1:
                            coord_ratio = coord_ratio[None, :, :]
                        else:
                            raise ValueError(
                                f"Cannot infer coord_ratio batch shape from {tuple(coord_ratio.shape)} and B={B}"
                            )
                    elif coord_ratio.dim() != 3:
                        raise ValueError(f"Expected coord_ratio shape (B,N,{self.coord_dim}), got {tuple(coord_ratio.shape)}")
                    if coord_ratio.shape[0] == 1 and B > 1:
                        coord_ratio = coord_ratio.expand(B, -1, -1)
                    if coord_ratio.shape[0] != B or coord_ratio.shape[-1] != self.coord_dim:
                        raise ValueError(f"Expected coord_ratio shape (B,N,{self.coord_dim}), got {tuple(coord_ratio.shape)}")

                    coord_count = coord_ratio.shape[1]
                    if coord_count == 0:
                        coord_token = self.null_coord_token.expand(B, -1, -1).to(
                            dtype=text_tokens.dtype,
                            device=device,
                        )
                        coord_valid_mask = torch.zeros(B, 1, dtype=torch.bool, device=device)
                    else:
                        coord_token = self.coord_proj(coord_ratio)
                        if coord_mask is None:
                            coord_valid_mask = torch.ones(B, coord_count, dtype=torch.bool, device=device)
                        else:
                            coord_valid_mask = coord_mask.to(device=device, dtype=torch.bool)
                            if coord_valid_mask.dim() == 1:
                                if coord_valid_mask.shape[0] == B:
                                    coord_valid_mask = coord_valid_mask[:, None]
                                elif B == 1:
                                    coord_valid_mask = coord_valid_mask[None, :]
                                else:
                                    raise ValueError(
                                        f"Cannot infer coord_mask batch shape from {tuple(coord_valid_mask.shape)} and B={B}"
                                    )
                            if coord_valid_mask.shape[0] == 1 and B > 1:
                                coord_valid_mask = coord_valid_mask.expand(B, -1)
                            if coord_valid_mask.shape != (B, coord_count):
                                raise ValueError(
                                    f"coord_mask shape must be {(B, coord_count)}, got {tuple(coord_valid_mask.shape)}"
                                )
                else:
                    coord_token = self.null_coord_token.expand(B, -1, -1).to(
                        dtype=text_tokens.dtype,
                        device=device,
                    )
                    coord_valid_mask = torch.zeros(B, 1, dtype=torch.bool, device=device)

                if has_coord_sample is None:
                    has_coord_sample = torch.zeros(B, dtype=torch.bool, device=device)
                else:
                    has_coord_sample = has_coord_sample.to(device=device, dtype=torch.bool)
                coord_valid_mask = coord_valid_mask & has_coord_sample[:, None]
                null_coord_token = self.null_coord_token.expand(
                    B,
                    coord_token.shape[1],
                    -1,
                ).to(dtype=text_tokens.dtype, device=device)
                coord_token = torch.where(
                    coord_valid_mask[:, :, None],
                    coord_token,
                    null_coord_token,
                )
                coord_token = coord_token + self.coord_modality_embed.to(
                    dtype=text_tokens.dtype,
                    device=device,
                )
                coord_key_padding_mask = ~coord_valid_mask
                no_valid_coord = ~coord_valid_mask.any(dim=1)
                if no_valid_coord.any():
                    coord_key_padding_mask = coord_key_padding_mask.clone()
                    coord_key_padding_mask[no_valid_coord, 0] = False
                text_tokens = torch.cat([text_tokens, coord_token], dim=1)
                text_key_padding_mask = torch.cat(
                    [text_key_padding_mask, coord_key_padding_mask],
                    dim=1,
                )
        else:
            text_tokens = None
            text_key_padding_mask = None

        text_memory_attn_mask = None
        if text_frame_mask is not None:
            if text_tokens is None:
                raise ValueError("text_frame_mask requires encoded_text")
            text_frame_mask = torch.as_tensor(
                text_frame_mask,
                device=device,
                dtype=torch.bool,
            )
            if text_frame_mask.ndim == 1 and B == 1:
                text_frame_mask = text_frame_mask.unsqueeze(0)
            if tuple(text_frame_mask.shape) != (B, L):
                raise ValueError(
                    f"Expected text_frame_mask shape {(B, L)}, got "
                    f"{tuple(text_frame_mask.shape)}"
                )
            if has_text_sample is not None:
                text_frame_mask = text_frame_mask & has_text_sample.to(
                    device=device,
                    dtype=torch.bool,
                )[:, None]
            text_memory_attn_mask = (~text_frame_mask)[:, :, None].expand(
                B,
                L,
                text_tokens.shape[1],
            )

        # ===== Build Joint Context Tokens ===== #
        context_tokens = None
        context_key_padding_mask = None
        context_memory_attn_mask = None
        if text_tokens is not None and scene_tokens_proj is not None:
            context_tokens = torch.cat([text_tokens, scene_tokens_proj], dim=1)
            context_key_padding_mask = torch.cat(
                [text_key_padding_mask, scene_key_padding_mask],
                dim=1,
            )
            if text_memory_attn_mask is not None:
                scene_memory_attn_mask = torch.zeros(
                    B,
                    L,
                    scene_tokens_proj.shape[1],
                    dtype=torch.bool,
                    device=device,
                )
                context_memory_attn_mask = torch.cat(
                    [text_memory_attn_mask, scene_memory_attn_mask],
                    dim=-1,
                )
        elif text_tokens is not None:
            context_tokens = text_tokens
            context_key_padding_mask = text_key_padding_mask
            context_memory_attn_mask = text_memory_attn_mask
        elif scene_tokens_proj is not None:
            context_tokens = scene_tokens_proj
            context_key_padding_mask = scene_key_padding_mask

        context_key_padding_mask = _sanitize_memory_key_padding_mask(context_key_padding_mask)
        text_key_padding_mask = _sanitize_memory_key_padding_mask(text_key_padding_mask)
        scene_key_padding_mask = _sanitize_memory_key_padding_mask(scene_key_padding_mask)

        motion_attn_mask = None
        if not self.training and L > self.max_len:
            motion_attn_mask = _build_local_attention_mask(
                batch_size=B,
                seq_len=L,
                window_size=self.max_len,
                device=device,
            )

        # Padding and sliding-window masks are independent. The latter is only
        # needed for long-sequence inference, while padded keys must never be
        # visible to valid motion queries in either training or inference.
        motion_key_padding_mask = None
        if mask is not None:
            motion_valid_mask = torch.as_tensor(
                mask,
                device=device,
                dtype=torch.bool,
            )
            if tuple(motion_valid_mask.shape) != (B, L):
                raise ValueError(
                    f"Expected motion mask shape {(B, L)}, got "
                    f"{tuple(motion_valid_mask.shape)}"
                )
            motion_key_padding_mask = ~motion_valid_mask
        elif length is not None:
            length_tensor = torch.as_tensor(
                length,
                device=device,
                dtype=torch.long,
            ).reshape(-1)
            if length_tensor.numel() == 1:
                length_tensor = length_tensor.expand(B)
            elif length_tensor.numel() != B:
                raise ValueError(
                    "Expected one sequence length per batch item, got "
                    f"{length_tensor.numel()} for B={B}"
                )
            motion_key_padding_mask = ~length_to_mask(length_tensor, L)

        # ===== Main Transformer with Cross-Attention ===== #
        for layer_idx, block in enumerate(self.blocks):
            if self.context_ca_strategy == "joint":
                if layer_idx in self.context_ca_layer_idx and context_tokens is not None:
                    x = self.context_ca_layers[f"{layer_idx}"](
                        x,
                        context_tokens,
                        memory_key_padding_mask=context_key_padding_mask,
                        memory_attn_mask=context_memory_attn_mask,
                    )
            else:
                if layer_idx in self.text_ca_layer_idx and text_tokens is not None:
                    x = self.text_ca_layers[f"{layer_idx}"](
                        x,
                        text_tokens,
                        memory_key_padding_mask=text_key_padding_mask,
                        memory_attn_mask=text_memory_attn_mask,
                    )
                if layer_idx in self.scene_ca_layer_idx and scene_tokens_proj is not None:
                    x = self.scene_ca_layers[f"{layer_idx}"](
                        x,
                        scene_tokens_proj,
                        memory_key_padding_mask=scene_key_padding_mask,
                    )

            x = block(
                x,
                attn_mask=motion_attn_mask,
                tgt_key_padding_mask=motion_key_padding_mask,
                camera_projection=camera_projection,
                camera_projection_inv=camera_projection_inv,
            )

        # ===== Output ===== #
        pred_x_start = self.final_layer(x)  # (B, L, output_dim)

        # Mask invalid frames
        if mask is not None:
            pred_x_start = pred_x_start * mask[:, :, None]

        # Pred Cam output
        pred_cam = None
        if self.pred_cam_head:
            pred_cam = self.pred_cam_head(x)  # (B, L, pred_cam_dim)
            if self.pred_cam_parameterization == "stats_affine":
                pred_cam_mean, pred_cam_std = self._resolve_pred_cam_stats(
                    inputs=inputs,
                    batch_size=B,
                    device=pred_cam.device,
                    dtype=pred_cam.dtype,
                )
                pred_cam = pred_cam * pred_cam_std + pred_cam_mean
            pred_cam = pred_cam.reshape(B, L, -1, 3)

        output = {
            'pred_x_start': pred_x_start,
            'pred_cam': pred_cam,
        }

        if return_aux:
            output['x_intermediate'] = x

        return output


# TODO: Modification points for future improvements
"""
1. Scene-Text Fusion Strategy (line ~200):
   - Current: Bidirectional cross-attention
   - Alternative: Try "scene_to_text" only, or add more fusion layers
   - Location: self.scene_text_fusion_layers

2. Number of Fusion Layers (line ~180):
   - Current: 2 layers
   - Tune: Try 1, 3, or 4 layers
   - Parameter: num_scene_text_fusion_layers

3. Text Cross-Attention Frequency (line ~240):
   - Current: every_2 (every 2 layers)
   - Tune: Try "all", "every_3", or "first"
   - Parameter: text_ca_mode

4. Scene Token Processing (line ~290):
   - Current: Flatten all frames together
   - Alternative: Process each frame separately, or use temporal attention
   - Location: scene_tokens_flat processing

5. Add Hand-Specific Conditions:
   - Add hand_valid_mask to mask out missing hands
   - Add object pose as additional condition
   - Location: After line ~270 (condition processing)
"""
