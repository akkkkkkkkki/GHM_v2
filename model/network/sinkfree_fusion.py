"""Sink-free gated cross-attention, bidirectional Scene-Prompt Grounding Fusion (Route A),
and Tri-Stream MMDiT Joint Attention (Route B) for GHM v2.

Eliminates Attention Sinks structurally via:
1. Context LayerNorm + Head-wise QK-RMSNorm (prevents high-norm tokens like T5 `</s>` or `<TGT>` from dominating dot products).
2. Learnable per-head Zero-Value Sink `exp(beta_h)` in Softmax denominator (allows attention weights on real tokens to sum to `< 1` or `0` when a frame/head needs no update).
3. Per-head Sigmoid Output Gating (`Qwen Gated Attention`) + Decoupled Verb/Target branches (Route A) or Self-inclusive Joint Modality Attention with Timestep AdaLN-Zero (Route B).
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
from timm.models.vision_transformer import Mlp

from model.conditioning.target_extractor import RMSNormLastDim


def build_1d_sincos_pos_embed(length: int, embed_dim: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Return `(1, length, embed_dim)` 1D sinusoidal positional encoding."""
    pos = torch.arange(length, device=device, dtype=torch.float32).unsqueeze(1)
    half = embed_dim // 2
    div = torch.exp(torch.arange(half, device=device, dtype=torch.float32) * (-math.log(10000.0) / float(max(half, 1))))
    pe = torch.zeros((1, length, embed_dim), device=device, dtype=torch.float32)
    pe[0, :, 0::2] = torch.sin(pos * div)
    pe[0, :, 1::2] = torch.cos(pos * div)
    return pe.to(dtype=dtype)


class SinkFreeGatedAttention(nn.Module):
    """Multi-head attention with Context-LN, QK-RMSNorm, Zero-Value Sink, and Per-Head Sigmoid Gate."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dropout: float = 0.1,
        is_cross_attn: bool = True,
        use_zero_value_sink: bool = True,
        use_head_gate: bool = True,
    ):
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(f"embed_dim={embed_dim} must be divisible by num_heads={num_heads}")
        self.embed_dim = int(embed_dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.embed_dim // self.num_heads
        self.is_cross_attn = bool(is_cross_attn)
        self.use_zero_value_sink = bool(use_zero_value_sink)
        self.use_head_gate = bool(use_head_gate)

        self.query_norm = nn.LayerNorm(self.embed_dim, eps=1e-6)
        self.context_norm = nn.LayerNorm(self.embed_dim, eps=1e-6) if self.is_cross_attn else None

        self.q_proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.k_proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.v_proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.q_norm = RMSNormLastDim(self.head_dim)
        self.k_norm = RMSNormLastDim(self.head_dim)

        if self.use_zero_value_sink:
            # Initialized at -2.0 (~0.135 prior mass) so active tokens attend normally at init
            # while unmatched queries can route 100% weight to the zero-value sink.
            self.sink_logit = nn.Parameter(torch.full((self.num_heads,), -2.0))
        else:
            self.register_parameter("sink_logit", None)

        if self.use_head_gate:
            self.head_gate_proj = nn.Linear(self.embed_dim, self.num_heads)
            nn.init.zeros_(self.head_gate_proj.weight)
            nn.init.zeros_(self.head_gate_proj.bias)
        else:
            self.register_module("head_gate_proj", None)

        self.attn_drop = nn.Dropout(dropout)
        self.out_proj = nn.Linear(self.embed_dim, self.embed_dim)

    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor | None = None,
        key_padding_mask: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
        attn_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            x: `(B, L_q, D)`
            context: `(B, L_k, D)` or None (defaults to `x`)
            key_padding_mask: `(B, L_k)` bool (`True` = masked / invalid)
            attn_mask: `(L_q, L_k)` or `(B, L_q, L_k)` bool (`True` = blocked)
            attn_bias: Optional additive float logit bias broadcastable to `(B, H, L_q, L_k)`
        """
        B, L_q, D = x.shape
        x_normed = self.query_norm(x)
        if context is None:
            ctx_normed = x_normed
        else:
            ctx_normed = self.context_norm(context) if self.context_norm is not None else context
        L_k = ctx_normed.shape[1]
        if L_k == 0:
            return torch.zeros_like(x)

        q = self.q_norm(
            self.q_proj(x_normed).reshape(B, L_q, self.num_heads, self.head_dim).transpose(1, 2)
        )
        k = self.k_norm(
            self.k_proj(ctx_normed).reshape(B, L_k, self.num_heads, self.head_dim).transpose(1, 2)
        )
        v = self.v_proj(ctx_normed).reshape(B, L_k, self.num_heads, self.head_dim).transpose(1, 2)

        scale = 1.0 / math.sqrt(self.head_dim)
        scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) * scale  # (B, H, L_q, L_k)
        if attn_bias is not None:
            scores = scores + attn_bias.to(device=scores.device, dtype=scores.dtype)

        blocked = None
        if key_padding_mask is not None:
            blocked = key_padding_mask.to(device=x.device, dtype=torch.bool).reshape(B, 1, 1, L_k)
        if attn_mask is not None:
            am = attn_mask.to(device=x.device, dtype=torch.bool)
            if am.ndim == 2:
                am = am.reshape(1, 1, L_q, L_k)
            elif am.ndim == 3:
                am = am.reshape(B, 1, L_q, L_k)
            blocked = am if blocked is None else (blocked | am)

        if blocked is not None:
            blocked = blocked.expand(B, 1, L_q, L_k)
            query_has_context = ~blocked.all(dim=-1, keepdim=True)  # (B, 1, L_q, 1)
            scores = scores.masked_fill(blocked, float("-inf"))
            scores = torch.where(query_has_context, scores, torch.zeros_like(scores))
        else:
            query_has_context = torch.ones((B, 1, L_q, 1), device=x.device, dtype=torch.bool)

        if self.sink_logit is not None:
            sink = self.sink_logit.float().view(1, self.num_heads, 1, 1).expand(B, -1, L_q, 1)
            aug_scores = torch.cat([scores, sink], dim=-1)
            probs = torch.softmax(aug_scores, dim=-1)[..., :-1]
        else:
            probs = torch.softmax(scores, dim=-1)

        if blocked is not None:
            probs = probs.masked_fill(blocked, 0.0)

        probs = self.attn_drop(probs).to(dtype=v.dtype)
        out = torch.matmul(probs, v)  # (B, H, L_q, d)

        if self.head_gate_proj is not None:
            head_gate = torch.sigmoid(self.head_gate_proj(x_normed)).transpose(1, 2).unsqueeze(-1)
            out = out * head_gate.to(dtype=out.dtype)

        out = out.transpose(1, 2).reshape(B, L_q, D)
        out = self.out_proj(out)
        out = out * query_has_context.squeeze(1).to(dtype=out.dtype)
        return out


class ScenePromptFusionLayer(nn.Module):
    """One layer of bidirectional Scene <-> Prompt grounding + self-refinement."""

    def __init__(
        self,
        dim: int = 1024,
        num_heads: int = 16,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        use_residual_gates: bool = True,
    ):
        super().__init__()
        self.use_residual_gates = bool(use_residual_gates)
        self.prompt_from_scene_ca = SinkFreeGatedAttention(
            dim, num_heads, dropout=dropout, is_cross_attn=True
        )
        self.scene_from_prompt_ca = SinkFreeGatedAttention(
            dim, num_heads, dropout=dropout, is_cross_attn=True
        )
        self.prompt_self_attn = SinkFreeGatedAttention(
            dim, num_heads, dropout=dropout, is_cross_attn=False
        )

        approx_gelu = lambda: nn.GELU(approximate="tanh")
        mlp_hidden = int(dim * mlp_ratio)
        self.prompt_mlp_norm = nn.LayerNorm(dim, eps=1e-6)
        self.prompt_mlp = Mlp(in_features=dim, hidden_features=mlp_hidden, act_layer=approx_gelu, drop=dropout)

        self.scene_mlp_norm = nn.LayerNorm(dim, eps=1e-6)
        self.scene_mlp = Mlp(in_features=dim, hidden_features=mlp_hidden, act_layer=approx_gelu, drop=dropout)

        if self.use_residual_gates:
            # Zero-init residual gates so warm-starting from Step 1 / 380k is an exact identity at step 0
            self.gate_p_ca = nn.Parameter(torch.zeros(1, 1, dim))
            self.gate_s_ca = nn.Parameter(torch.zeros(1, 1, dim))
            self.gate_p_sa = nn.Parameter(torch.zeros(1, 1, dim))
            self.gate_p_mlp = nn.Parameter(torch.zeros(1, 1, dim))
            self.gate_s_mlp = nn.Parameter(torch.zeros(1, 1, dim))
        else:
            self.register_parameter("gate_p_ca", None)
            self.register_parameter("gate_s_ca", None)
            self.register_parameter("gate_p_sa", None)
            self.register_parameter("gate_p_mlp", None)
            self.register_parameter("gate_s_mlp", None)

    def forward(
        self,
        prompt_tokens: torch.Tensor,
        scene_tokens: torch.Tensor,
        prompt_key_padding_mask: torch.Tensor | None = None,
        scene_key_padding_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Bidirectional cross-attention reads pre-update partner states simultaneously
        p_delta = self.prompt_from_scene_ca(
            prompt_tokens,
            context=scene_tokens,
            key_padding_mask=scene_key_padding_mask,
        )
        s_delta = self.scene_from_prompt_ca(
            scene_tokens,
            context=prompt_tokens,
            key_padding_mask=prompt_key_padding_mask,
        )

        if self.use_residual_gates:
            prompt_tokens = prompt_tokens + self.gate_p_ca * p_delta
            scene_tokens = scene_tokens + self.gate_s_ca * s_delta
        else:
            prompt_tokens = prompt_tokens + p_delta
            scene_tokens = scene_tokens + s_delta

        # Propagate grounded 3D target features across verbs inside the prompt
        p_sa = self.prompt_self_attn(
            prompt_tokens,
            context=None,
            key_padding_mask=prompt_key_padding_mask,
        )
        p_mlp_out = self.prompt_mlp(self.prompt_mlp_norm(prompt_tokens))
        s_mlp_out = self.scene_mlp(self.scene_mlp_norm(scene_tokens))
        if self.use_residual_gates:
            prompt_tokens = prompt_tokens + self.gate_p_sa * p_sa
            prompt_tokens = prompt_tokens + self.gate_p_mlp * p_mlp_out
            scene_tokens = scene_tokens + self.gate_s_mlp * s_mlp_out
        else:
            prompt_tokens = prompt_tokens + p_sa
            prompt_tokens = prompt_tokens + p_mlp_out
            scene_tokens = scene_tokens + s_mlp_out

        if prompt_key_padding_mask is not None:
            prompt_tokens = prompt_tokens * (~prompt_key_padding_mask[:, :, None]).to(prompt_tokens.dtype)
        if scene_key_padding_mask is not None:
            scene_tokens = scene_tokens * (~scene_key_padding_mask[:, :, None]).to(scene_tokens.dtype)
        return prompt_tokens, scene_tokens


class ScenePromptGroundingFusion(nn.Module):
    """Stack of `num_layers` bidirectional Scene <-> Prompt grounding blocks."""

    def __init__(
        self,
        dim: int = 1024,
        num_heads: int = 16,
        num_layers: int = 2,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        use_residual_gates: bool = True,
    ):
        super().__init__()
        self.use_residual_gates = bool(use_residual_gates)
        self.layers = nn.ModuleList(
            [
                ScenePromptFusionLayer(
                    dim=dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                    use_residual_gates=self.use_residual_gates,
                )
                for _ in range(int(num_layers))
            ]
        )

    def forward(
        self,
        prompt_tokens: torch.Tensor | None,
        scene_tokens: torch.Tensor | None,
        prompt_key_padding_mask: torch.Tensor | None = None,
        scene_key_padding_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if prompt_tokens is None or scene_tokens is None:
            return prompt_tokens, scene_tokens
        for layer in self.layers:
            prompt_tokens, scene_tokens = layer(
                prompt_tokens=prompt_tokens,
                scene_tokens=scene_tokens,
                prompt_key_padding_mask=prompt_key_padding_mask,
                scene_key_padding_mask=scene_key_padding_mask,
            )
        return prompt_tokens, scene_tokens


class DecoupledSinkFreeDecoderBlock(nn.Module):
    """Route A Denoiser Cross-Attention Block: Sink-free Gated CA + optional decoupled `<TGT_k>` CA."""

    def __init__(
        self,
        hidden_size: int = 1024,
        num_heads: int = 16,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        enable_decoupled_target_ca: bool = True,
        use_residual_gates: bool = True,
    ):
        super().__init__()
        self.cross_attn_type = "sinkfree_gated"
        self.enable_decoupled_target_ca = bool(enable_decoupled_target_ca)
        self.use_residual_gates = bool(use_residual_gates)

        self.cross_attn = SinkFreeGatedAttention(
            hidden_size, num_heads, dropout=dropout, is_cross_attn=True
        )
        if self.use_residual_gates:
            self.gate_cross_attn = nn.Parameter(torch.zeros(1, 1, hidden_size))
        else:
            self.register_parameter("gate_cross_attn", None)

        if self.enable_decoupled_target_ca:
            self.target_cross_attn = SinkFreeGatedAttention(
                hidden_size, num_heads, dropout=dropout, is_cross_attn=True
            )
            if self.use_residual_gates:
                self.gate_target_attn = nn.Parameter(torch.zeros(1, 1, hidden_size))
            else:
                self.register_parameter("gate_target_attn", None)
        else:
            self.register_module("target_cross_attn", None)
            self.register_parameter("gate_target_attn", None)

        approx_gelu = lambda: nn.GELU(approximate="tanh")
        self.norm3 = nn.LayerNorm(hidden_size, eps=1e-6)
        self.mlp = Mlp(
            in_features=hidden_size,
            hidden_features=int(hidden_size * mlp_ratio),
            act_layer=approx_gelu,
            drop=dropout,
        )
        if self.use_residual_gates:
            self.gate_mlp = nn.Parameter(torch.zeros(1, 1, hidden_size))
        else:
            self.register_parameter("gate_mlp", None)

    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor,
        memory_key_padding_mask: torch.Tensor | None = None,
        memory_attn_mask: torch.Tensor | None = None,
        target_tokens: torch.Tensor | None = None,
        target_key_padding_mask: torch.Tensor | None = None,
        memory_attn_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        ca_out = self.cross_attn(
            x,
            context=context,
            key_padding_mask=memory_key_padding_mask,
            attn_mask=memory_attn_mask,
            attn_bias=memory_attn_bias,
        )
        x = x + (self.gate_cross_attn * ca_out if self.use_residual_gates else ca_out)
        if (
            self.target_cross_attn is not None
            and target_tokens is not None
            and target_tokens.shape[1] > 0
        ):
            tgt_out = self.target_cross_attn(
                x,
                context=target_tokens,
                key_padding_mask=target_key_padding_mask,
                attn_mask=None,
            )
            x = x + (self.gate_target_attn * tgt_out if self.use_residual_gates else tgt_out)
        mlp_out = self.mlp(self.norm3(x))
        x = x + (self.gate_mlp * mlp_out if self.use_residual_gates else mlp_out)
        return x


class MMDiTJointBlock(nn.Module):
    """Route B Tri-Stream Joint Attention Block (`[Motion, Prompt_mm, Scene]`).

    Following SD3 / Flux / HunyuanVideo / pi_0:
    - Each modality owns independent Pre-LayerNorm, Q/K/V projections, output projection, and MLP.
    - Motion stream is modulated by diffusion timestep `t_emb` via AdaLN-Zero (`6 * D`).
    - All streams share one Joint Attention pool with Head-wise QK-RMSNorm, Zero-Value Sink,
      and Per-Head Sigmoid Output Gating — allowing Motion tokens to attend naturally to
      themselves whenever a head needs no language/scene input (zero Attention Sink!).
    """

    def __init__(
        self,
        hidden_size: int = 1024,
        num_heads: int = 16,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
    ):
        super().__init__()
        if hidden_size % num_heads != 0:
            raise ValueError(f"hidden_size={hidden_size} not divisible by num_heads={num_heads}")
        self.hidden_size = int(hidden_size)
        self.num_heads = int(num_heads)
        self.head_dim = self.hidden_size // self.num_heads

        # Motion AdaLN-Zero modulation from diffusion timestep embedding (B, hidden_size)
        self.m_norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.m_norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.m_adaLN = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size),
        )
        nn.init.zeros_(self.m_adaLN[-1].weight)
        nn.init.zeros_(self.m_adaLN[-1].bias)
        self.m_temporal_pe_scale = nn.Parameter(torch.tensor(0.2))

        # Prompt & Scene Pre-LayerNorm + Zero-Init residual gates
        self.p_norm1 = nn.LayerNorm(hidden_size, eps=1e-6)
        self.p_norm2 = nn.LayerNorm(hidden_size, eps=1e-6)
        self.s_norm1 = nn.LayerNorm(hidden_size, eps=1e-6)
        self.s_norm2 = nn.LayerNorm(hidden_size, eps=1e-6)

        self.p_gate_attn = nn.Parameter(torch.zeros(1, 1, hidden_size))
        self.p_gate_mlp = nn.Parameter(torch.zeros(1, 1, hidden_size))
        self.s_gate_attn = nn.Parameter(torch.zeros(1, 1, hidden_size))
        self.s_gate_mlp = nn.Parameter(torch.zeros(1, 1, hidden_size))

        # Modality-specific QKV, Head-Gate, Out-Proj, and MLP
        self.m_qkv = nn.Linear(hidden_size, 3 * hidden_size)
        self.p_qkv = nn.Linear(hidden_size, 3 * hidden_size)
        self.s_qkv = nn.Linear(hidden_size, 3 * hidden_size)

        self.m_q_norm = RMSNormLastDim(self.head_dim)
        self.m_k_norm = RMSNormLastDim(self.head_dim)
        self.p_q_norm = RMSNormLastDim(self.head_dim)
        self.p_k_norm = RMSNormLastDim(self.head_dim)
        self.s_q_norm = RMSNormLastDim(self.head_dim)
        self.s_k_norm = RMSNormLastDim(self.head_dim)

        self.sink_logit = nn.Parameter(torch.full((self.num_heads,), -2.0))

        self.m_head_gate = nn.Linear(hidden_size, self.num_heads)
        self.p_head_gate = nn.Linear(hidden_size, self.num_heads)
        self.s_head_gate = nn.Linear(hidden_size, self.num_heads)
        for hg in (self.m_head_gate, self.p_head_gate, self.s_head_gate):
            nn.init.zeros_(hg.weight)
            nn.init.zeros_(hg.bias)

        self.m_out_proj = nn.Linear(hidden_size, hidden_size)
        self.p_out_proj = nn.Linear(hidden_size, hidden_size)
        self.s_out_proj = nn.Linear(hidden_size, hidden_size)
        self.attn_drop = nn.Dropout(dropout)

        approx_gelu = lambda: nn.GELU(approximate="tanh")
        mlp_hidden = int(hidden_size * mlp_ratio)
        self.m_mlp = Mlp(in_features=hidden_size, hidden_features=mlp_hidden, act_layer=approx_gelu, drop=dropout)
        self.p_mlp = Mlp(in_features=hidden_size, hidden_features=mlp_hidden, act_layer=approx_gelu, drop=dropout)
        self.s_mlp = Mlp(in_features=hidden_size, hidden_features=mlp_hidden, act_layer=approx_gelu, drop=dropout)

    def _split_qkv(
        self,
        h: torch.Tensor,
        qkv_layer: nn.Linear,
        q_norm: RMSNormLastDim,
        k_norm: RMSNormLastDim,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, L, D = h.shape
        qkv = qkv_layer(h).reshape(B, L, 3, self.num_heads, self.head_dim)
        q = q_norm(qkv[:, :, 0].transpose(1, 2))
        k = k_norm(qkv[:, :, 1].transpose(1, 2))
        v = qkv[:, :, 2].transpose(1, 2)
        return q, k, v

    def forward(
        self,
        x_motion: torch.Tensor,
        t_emb: torch.Tensor,
        prompt_tokens: torch.Tensor | None,
        scene_tokens: torch.Tensor | None,
        motion_key_padding_mask: torch.Tensor | None = None,
        prompt_key_padding_mask: torch.Tensor | None = None,
        scene_key_padding_mask: torch.Tensor | None = None,
        text_memory_attn_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        B, L_m, D = x_motion.shape
        device = x_motion.device

        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.m_adaLN(t_emb).unsqueeze(1).chunk(6, dim=-1)
        )
        m_pe = build_1d_sincos_pos_embed(L_m, D, device=device, dtype=x_motion.dtype)
        m_in = self.m_norm1(x_motion) * (1.0 + scale_msa) + shift_msa
        m_in = m_in + self.m_temporal_pe_scale.to(dtype=x_motion.dtype) * m_pe

        q_list, k_list, v_list = [], [], []
        mask_list = []

        q_m, k_m, v_m = self._split_qkv(m_in, self.m_qkv, self.m_q_norm, self.m_k_norm)
        q_list.append(q_m)
        k_list.append(k_m)
        v_list.append(v_m)
        if motion_key_padding_mask is not None:
            mask_list.append(motion_key_padding_mask.to(device=device, dtype=torch.bool))
        else:
            mask_list.append(torch.zeros((B, L_m), device=device, dtype=torch.bool))

        has_p = prompt_tokens is not None and prompt_tokens.shape[1] > 0
        L_p = prompt_tokens.shape[1] if has_p else 0
        if has_p:
            p_in = self.p_norm1(prompt_tokens)
            q_p, k_p, v_p = self._split_qkv(p_in, self.p_qkv, self.p_q_norm, self.p_k_norm)
            q_list.append(q_p)
            k_list.append(k_p)
            v_list.append(v_p)
            if prompt_key_padding_mask is not None:
                mask_list.append(prompt_key_padding_mask.to(device=device, dtype=torch.bool))
            else:
                mask_list.append(torch.zeros((B, L_p), device=device, dtype=torch.bool))

        has_s = scene_tokens is not None and scene_tokens.shape[1] > 0
        L_s = scene_tokens.shape[1] if has_s else 0
        if has_s:
            s_in = self.s_norm1(scene_tokens)
            q_s, k_s, v_s = self._split_qkv(s_in, self.s_qkv, self.s_q_norm, self.s_k_norm)
            q_list.append(q_s)
            k_list.append(k_s)
            v_list.append(v_s)
            if scene_key_padding_mask is not None:
                mask_list.append(scene_key_padding_mask.to(device=device, dtype=torch.bool))
            else:
                mask_list.append(torch.zeros((B, L_s), device=device, dtype=torch.bool))

        q_all = torch.cat(q_list, dim=2)  # (B, H, L_tot, d)
        k_all = torch.cat(k_list, dim=2)
        v_all = torch.cat(v_list, dim=2)
        L_tot = q_all.shape[2]

        key_mask = torch.cat(mask_list, dim=1).reshape(B, 1, 1, L_tot).expand(B, 1, L_tot, L_tot)
        if has_p and text_memory_attn_mask is not None:
            tm = text_memory_attn_mask.to(device=device, dtype=torch.bool)
            if tm.shape == (B, L_m, L_p):
                key_mask = key_mask.clone()
                key_mask[:, 0, :L_m, L_m : L_m + L_p] |= tm

        scale = 1.0 / math.sqrt(self.head_dim)
        scores = torch.matmul(q_all.float(), k_all.float().transpose(-1, -2)) * scale
        query_has_ctx = ~key_mask.all(dim=-1, keepdim=True)
        scores = scores.masked_fill(key_mask, float("-inf"))
        scores = torch.where(query_has_ctx, scores, torch.zeros_like(scores))

        sink = self.sink_logit.float().view(1, self.num_heads, 1, 1).expand(B, -1, L_tot, 1)
        probs = torch.softmax(torch.cat([scores, sink], dim=-1), dim=-1)[..., :-1]
        probs = probs.masked_fill(key_mask, 0.0)
        probs = self.attn_drop(probs).to(dtype=v_all.dtype)

        joint_out = torch.matmul(probs, v_all)  # (B, H, L_tot, d)
        joint_out = joint_out * query_has_ctx.to(dtype=joint_out.dtype)

        # Slice back per modality, apply per-head sigmoid gates + modality out_proj + modality MLP
        cursor = 0
        out_m = joint_out[:, :, cursor : cursor + L_m]
        cursor += L_m
        g_m = torch.sigmoid(self.m_head_gate(m_in)).transpose(1, 2).unsqueeze(-1).to(dtype=out_m.dtype)
        out_m = self.m_out_proj((out_m * g_m).transpose(1, 2).reshape(B, L_m, D))
        x_motion = x_motion + gate_msa * out_m
        m_mlp_in = self.m_norm2(x_motion) * (1.0 + scale_mlp) + shift_mlp
        x_motion = x_motion + gate_mlp * self.m_mlp(m_mlp_in)

        if has_p:
            out_p = joint_out[:, :, cursor : cursor + L_p]
            cursor += L_p
            g_p = torch.sigmoid(self.p_head_gate(p_in)).transpose(1, 2).unsqueeze(-1).to(dtype=out_p.dtype)
            out_p = self.p_out_proj((out_p * g_p).transpose(1, 2).reshape(B, L_p, D))
            prompt_tokens = prompt_tokens + self.p_gate_attn * out_p
            prompt_tokens = prompt_tokens + self.p_gate_mlp * self.p_mlp(self.p_norm2(prompt_tokens))
            if prompt_key_padding_mask is not None:
                prompt_tokens = prompt_tokens * (~prompt_key_padding_mask[:, :, None]).to(prompt_tokens.dtype)

        if has_s:
            out_s = joint_out[:, :, cursor : cursor + L_s]
            g_s = torch.sigmoid(self.s_head_gate(s_in)).transpose(1, 2).unsqueeze(-1).to(dtype=out_s.dtype)
            out_s = self.s_out_proj((out_s * g_s).transpose(1, 2).reshape(B, L_s, D))
            scene_tokens = scene_tokens + self.s_gate_attn * out_s
            scene_tokens = scene_tokens + self.s_gate_mlp * self.s_mlp(self.s_norm2(scene_tokens))
            if scene_key_padding_mask is not None:
                scene_tokens = scene_tokens * (~scene_key_padding_mask[:, :, None]).to(scene_tokens.dtype)

        return x_motion, prompt_tokens, scene_tokens
