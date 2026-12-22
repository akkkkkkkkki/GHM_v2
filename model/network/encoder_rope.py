import math
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn as nn
from einops import einsum
from model.utils import numpy_compat  # noqa: F401
from timm.models.vision_transformer import Mlp

from model.network.rotary_embedding import ROPE
from model.network.motion_camera import apply_camera_matrix


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)

        self.pe = nn.Parameter(pe, requires_grad=False)

    def forward(self, x, motion_text_pos_enc=None):
        pe = self.pe.transpose(0, 1)
        if "clamp_" in motion_text_pos_enc:
            clamp_len = int(motion_text_pos_enc.split("_")[-1])
            pe = pe[:, :clamp_len, :]
            pe = torch.cat([pe, pe[:, [-1]].repeat(1, x.size(1) - clamp_len, 1)], dim=1)
        else:
            pe = pe[:, : x.shape[1], :]
        pe = self.dropout(pe)
        x = x + pe
        return x


class RoPEAttention(nn.Module):
    def __init__(self, embed_dim, num_heads, dropout=0.1, attn_chunk_size=None,
                 camera_prope=False, camera_prope_mode="split", use_rope=True):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.attn_chunk_size = attn_chunk_size
        self.use_rope = bool(use_rope)

        self.camera_prope = bool(camera_prope)
        if self.camera_prope and not self.use_rope:
            raise ValueError("Motion camera PRoPE requires use_rope=True")
        if camera_prope_mode not in {"split", "parallel"}:
            raise ValueError(f"Invalid camera_prope_mode: {camera_prope_mode}")
        self.camera_prope_mode = camera_prope_mode
        divisor = 8 if camera_prope_mode == "split" else 4
        if self.camera_prope and self.head_dim % divisor:
            raise ValueError(f"Motion camera PRoPE requires head_dim divisible by {divisor}")
        self.camera_dim = self.head_dim // 2 if self.camera_prope and camera_prope_mode == "split" else 0
        self.rope = ROPE(self.head_dim - self.camera_dim, max_seq_len=4096)

        self.query = nn.Linear(embed_dim, embed_dim)
        self.key = nn.Linear(embed_dim, embed_dim)
        self.value = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)
        self.proj = nn.Linear(embed_dim, embed_dim)
        if self.camera_prope and camera_prope_mode == "parallel":
            # minWM shares pre-RoPE Q/K/V between two attention paths and
            # adds the camera path through a zero-initialized projection.
            self.prope_proj = nn.Linear(embed_dim, embed_dim)
            nn.init.zeros_(self.prope_proj.weight)
            nn.init.zeros_(self.prope_proj.bias)
        self._attention_recorder = None
        self._attention_name = None

    def _parallel_camera_attention(self, q, k, v, P, P_inv,
                                   attn_mask, key_padding_mask, chunk_size):
        """Full-head PRoPE path, following shengshu-ai/minWM's Wan attention.

        P maps the reference camera frame to each frame's normalized image.
        Apply P.T to Q, P^-1 to K/V, then P to the attention output.
        Temporal RoPE belongs to the other path, so inputs here are unrotated.
        """
        batch, _, length, _ = q.shape
        original_dtype = q.dtype
        with torch.autocast(device_type=q.device.type, enabled=False):
            q = apply_camera_matrix(q.float(), P.transpose(-1, -2))
            k = apply_camera_matrix(k.float(), P_inv)
            v = apply_camera_matrix(v.float(), P_inv)
            chunks = []
            for start in range(0, length, chunk_size):
                end = min(start + chunk_size, length)
                scores = (q[:, :, start:end] @ k.transpose(-1, -2)) / math.sqrt(self.head_dim)
                blocked = None if attn_mask is None else attn_mask[:, :, start:end, :]
                if key_padding_mask is not None:
                    blocked = key_padding_mask if blocked is None else blocked | key_padding_mask
                if blocked is not None:
                    scores = scores.masked_fill(blocked, float("-inf"))
                    scores = torch.where(blocked.all(dim=-1, keepdim=True),
                                         torch.zeros_like(scores), scores)
                probabilities = scores.softmax(dim=-1)
                if blocked is not None:
                    probabilities = probabilities.masked_fill(blocked, 0.0)
                chunks.append(self.dropout(probabilities) @ v)
            output = apply_camera_matrix(torch.cat(chunks, dim=2), P)
        output = output.to(original_dtype).transpose(1, 2).reshape(batch, length, -1)
        return self.prope_proj(output)

    def set_attention_recorder(self, recorder, name=None):
        """Attach a runtime-only recorder without changing module outputs/state."""
        self._attention_recorder = recorder
        self._attention_name = None if name is None else str(name)

    def forward(self, x, context=None, attn_mask=None, key_padding_mask=None,
                camera_projection=None, camera_projection_inv=None):
        # x: (B, L, C) query
        # context: (B, L_ctx, C) or None  key/value
        # attn_mask: (L, L_ctx) or (B, L, L_ctx), True means blocked
        # key_padding_mask: (B, L) or (B, L_ctx)
        B, L, _ = x.shape
        if self.camera_prope and context is not None:
            raise ValueError("Motion camera PRoPE is only supported for self-attention")
        if context is None:
            context = x
        L_ctx = context.shape[1]

        xq = self.query(x)
        xk = self.key(context)
        xv = self.value(context)

        xq = xq.reshape(B, L, self.num_heads, -1).transpose(1, 2)
        xk = xk.reshape(B, L_ctx, self.num_heads, -1).transpose(1, 2)
        xv = xv.reshape(B, L_ctx, self.num_heads, -1).transpose(1, 2) # 用多头注意力

        original_dtype = xq.dtype
        raw_qkv = None
        if self.camera_prope:
            expected = (B, L, 4, 4)
            if (camera_projection is None or camera_projection_inv is None
                    or camera_projection.shape != expected or camera_projection_inv.shape != expected):
                raise ValueError("Enabled motion camera PRoPE requires P and P_inv of shape (B,T,4,4)")
            P, P_inv = camera_projection.float(), camera_projection_inv.float()
            if self.camera_prope_mode == "parallel":
                raw_qkv = (xq, xk, xv)
        if self.camera_dim:
            with torch.autocast(device_type=x.device.type, enabled=False):
                d = self.camera_dim
                xq = torch.cat((apply_camera_matrix(xq[..., :d].float(), P.transpose(-1, -2)),
                                self.rope.rotate_queries_or_keys(xq[..., d:].float())), dim=-1)
                xk = torch.cat((apply_camera_matrix(xk[..., :d].float(), P_inv),
                                self.rope.rotate_queries_or_keys(xk[..., d:].float())), dim=-1)
                xv = torch.cat((apply_camera_matrix(xv[..., :d].float(), P_inv), xv[..., d:].float()), dim=-1)
        elif self.use_rope:
            xq = self.rope.rotate_queries_or_keys(xq)  # B, N, L, C
            xk = self.rope.rotate_queries_or_keys(xk)  # B, N, L_ctx, C
        if attn_mask is not None:
            attn_mask = attn_mask.to(device=x.device, dtype=torch.bool)
            if attn_mask.ndim == 2:
                attn_mask = attn_mask.reshape(1, 1, L, L_ctx)
            elif attn_mask.ndim == 3:
                attn_mask = attn_mask.reshape(B, 1, L, L_ctx)
            else:
                raise ValueError(
                    "attn_mask must have shape (L,L_ctx) or (B,L,L_ctx), "
                    f"got {tuple(attn_mask.shape)}"
                )
        if key_padding_mask is not None:
            key_padding_mask = key_padding_mask.to(device=x.device, dtype=torch.bool)
            key_padding_mask = key_padding_mask.reshape(B, 1, 1, L_ctx)

        chunk_size = self.attn_chunk_size
        if chunk_size is None or chunk_size <= 0 or chunk_size >= L:
            chunk_size = L

        output_chunks = []
        query_has_context_chunks = []
        capture_chunks = None
        if (
            self._attention_recorder is not None
            and self._attention_name is not None
            and self._attention_recorder.should_capture(self._attention_name)
        ):
            capture_chunks = []
        scale = 1.0 / math.sqrt(self.head_dim)
        for chunk_start in range(0, L, chunk_size):
            chunk_end = min(chunk_start + chunk_size, L)
            xq_chunk = xq[:, :, chunk_start:chunk_end]
            with (torch.autocast(device_type=x.device.type, enabled=False)
                  if self.camera_dim else nullcontext()):
                attn_score = einsum(
                    xq_chunk,
                    xk,
                    "b n i c, b n j c -> b n i j",
                ) * scale

            blocked = None
            if attn_mask is not None:
                blocked = attn_mask[:, :, chunk_start:chunk_end, :]
            if key_padding_mask is not None:
                blocked = (
                    key_padding_mask
                    if blocked is None
                    else blocked | key_padding_mask
                )
            if blocked is not None:
                blocked = blocked.expand(B, 1, chunk_end - chunk_start, L_ctx)
                query_has_context = ~blocked.all(dim=-1, keepdim=True)
                # A temporally disabled text query has no valid memory keys.
                # Avoid softmax(-inf, ..., -inf) while keeping its eventual
                # cross-attention output exactly zero, including projection bias.
                attn_score = attn_score.masked_fill(blocked, float("-inf"))
                attn_score = torch.where(
                    query_has_context,
                    attn_score,
                    torch.zeros_like(attn_score),
                )
            else:
                query_has_context = torch.ones(
                    B,
                    1,
                    chunk_end - chunk_start,
                    1,
                    dtype=torch.bool,
                    device=x.device,
                )

            attn_prob = torch.softmax(attn_score, dim=-1)
            if blocked is not None:
                attn_prob = attn_prob.masked_fill(blocked, 0.0)
            if capture_chunks is not None:
                capture_chunks.append(
                    attn_prob.detach().float().mean(dim=1).cpu()
                )
            attn_score = self.dropout(attn_prob)
            with (torch.autocast(device_type=x.device.type, enabled=False)
                  if self.camera_dim else nullcontext()):
                output_chunk = einsum(
                    attn_score,
                    xv,
                    "b n i j, b n j c -> b n i c",
                )
            output_chunks.append(output_chunk)
            query_has_context_chunks.append(query_has_context)

        output = torch.cat(output_chunks, dim=2)
        if self.camera_dim:
            with torch.autocast(device_type=x.device.type, enabled=False):
                output = torch.cat((apply_camera_matrix(output[..., :self.camera_dim], P),
                                    output[..., self.camera_dim:]), dim=-1).to(original_dtype)
        output = output.transpose(1, 2).reshape(B, L, -1)  # B, L, C
        output = self.proj(output)  # B, L, C
        if raw_qkv is not None:
            output = output + self._parallel_camera_attention(
                *raw_qkv, P, P_inv, attn_mask, key_padding_mask, chunk_size,
            )
        query_has_context = torch.cat(query_has_context_chunks, dim=2)
        query_has_context = query_has_context.squeeze(1)
        output = output * query_has_context.to(dtype=output.dtype)
        if capture_chunks is not None:
            self._attention_recorder.record(
                self._attention_name,
                torch.cat(capture_chunks, dim=1),
            )
        return output


class EncoderRoPEBlock(nn.Module):
    def __init__(
        self,
        hidden_size,
        num_heads,
        mlp_ratio=4.0,
        dropout=0.1,
        attn_chunk_size=None,
        camera_prope=False,
        camera_prope_mode="split",
        **block_kwargs,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=True, eps=1e-6)
        self.attn = RoPEAttention(
            hidden_size,
            num_heads,
            dropout,
            attn_chunk_size=attn_chunk_size,
            camera_prope=camera_prope,
            camera_prope_mode=camera_prope_mode,
        )
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=True, eps=1e-6)
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        approx_gelu = lambda: nn.GELU(approximate="tanh")
        self.mlp = Mlp(
            in_features=hidden_size,
            hidden_features=mlp_hidden_dim,
            act_layer=approx_gelu,
            drop=dropout,
        )

        self.gate_msa = nn.Parameter(torch.zeros(1, 1, hidden_size))
        self.gate_mlp = nn.Parameter(torch.zeros(1, 1, hidden_size))

        # Zero-out adaLN modulation layers
        nn.init.constant_(self.gate_msa, 0)
        nn.init.constant_(self.gate_mlp, 0)

    def forward(self, x, attn_mask=None, tgt_key_padding_mask=None,
                camera_projection=None, camera_projection_inv=None):
        x = x + self.gate_msa * self._sa_block(
            self.norm1(x), attn_mask=attn_mask, key_padding_mask=tgt_key_padding_mask,
            camera_projection=camera_projection, camera_projection_inv=camera_projection_inv,
        )
        x = x + self.gate_mlp * self.mlp(self.norm2(x))
        return x

    def _sa_block(self, x, attn_mask=None, key_padding_mask=None,
                  camera_projection=None, camera_projection_inv=None):
        # x: (B, L, C)
        x = self.attn(x, attn_mask=attn_mask, key_padding_mask=key_padding_mask,
                      camera_projection=camera_projection, camera_projection_inv=camera_projection_inv)
        return x


class DecoderRoPEBlock(nn.Module):
    def __init__(
        self,
        hidden_size,
        num_heads,
        mlp_ratio=4.0,
        dropout=0.1,
        attn_chunk_size=None,
        use_self_attn=True,
        cross_attn_type="rope",
        cross_attn_use_rope=True,
        pos_enc_dropout=0.0,
        **block_kwargs,
    ):
        super().__init__()
        self.use_self_attn = use_self_attn
        self.cross_attn_use_rope = bool(cross_attn_use_rope)
        if self.use_self_attn:
            self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=True, eps=1e-6)
            self.self_attn = RoPEAttention(
                hidden_size,
                num_heads,
                dropout,
                attn_chunk_size=attn_chunk_size,
            )
            self.gate_msa = nn.Parameter(torch.zeros(1, 1, hidden_size))
            nn.init.constant_(self.gate_msa, 0)
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=True, eps=1e-6)
        self.cross_attn_type = cross_attn_type
        if cross_attn_type == "rope": # 有两种 attention实现方式，但是paper的是rope
            self.cross_attn = RoPEAttention(
                hidden_size,
                num_heads,
                dropout,
                attn_chunk_size=attn_chunk_size,
                use_rope=self.cross_attn_use_rope,
            )
        elif cross_attn_type == "mha":
            self.cross_attn = nn.MultiheadAttention(
                hidden_size, num_heads, dropout=dropout, batch_first=True
            )
        self.norm3 = nn.LayerNorm(hidden_size, elementwise_affine=True, eps=1e-6)
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        approx_gelu = lambda: nn.GELU(approximate="tanh")
        self.mlp = Mlp(
            in_features=hidden_size,
            hidden_features=mlp_hidden_dim,
            act_layer=approx_gelu,
            drop=dropout,
        )

        self.gate_cross_attn = nn.Parameter(torch.zeros(1, 1, hidden_size))
        self.gate_mlp = nn.Parameter(torch.zeros(1, 1, hidden_size))

        self.motion_pos_encoder = PositionalEncoding(hidden_size, pos_enc_dropout)

        # Zero-out adaLN modulation layers
        nn.init.constant_(self.gate_cross_attn, 0)
        nn.init.constant_(self.gate_mlp, 0)

    def forward(
        self,
        x, # condition 和noisy motion
        context, # embed_text
        attn_mask=None,
        tgt_key_padding_mask=None,
        memory_key_padding_mask=None,
        memory_attn_mask=None,
        multi_text_data=None,
        motion_text_pos_enc=None,
    ):
        if self.use_self_attn: # 看起来目前的demo代码里面没有走self-attention
            x = x + self.gate_msa * self._sa_block(
                self.norm1(x),
                attn_mask=attn_mask,
                key_padding_mask=tgt_key_padding_mask,
            )
        x = x + self.gate_cross_attn * self._ca_block( # 还是残差连接
            self.norm2(x),
            context=context,
            key_padding_mask=memory_key_padding_mask,
            attn_mask=memory_attn_mask,
            multi_text_data=multi_text_data,
            motion_text_pos_enc=motion_text_pos_enc,
        )
        x = x + self.gate_mlp * self.mlp(self.norm3(x))
        return x

    def _sa_block(self, x, attn_mask=None, key_padding_mask=None):
        # x: (B, L, C)
        x = self.self_attn(x, attn_mask=attn_mask, key_padding_mask=key_padding_mask)
        return x

    def _ca_block(
        self,
        x,
        context,
        key_padding_mask=None,
        attn_mask=None,
        multi_text_data=None,
        motion_text_pos_enc=None,
    ):
        # x: (B, L, C)
        if self.cross_attn_type == "rope":
            if motion_text_pos_enc is not None:
                x = self.motion_pos_encoder(x, motion_text_pos_enc)
            x = self.cross_attn(
                x,
                context=context,
                attn_mask=attn_mask,
                key_padding_mask=key_padding_mask,
            )
        elif self.cross_attn_type == "mha": # ?text走的这个
            if multi_text_data is not None:
                # TODO: implement positional encoding for MHA
                out = []
                window_start = (
                    (multi_text_data["window_start"] * x.size(1)).round().long()
                )
                window_end = (multi_text_data["window_end"] * x.size(1)).round().long()
                for i in range(len(multi_text_data["text_embed_feats"])):
                    text_embed_i = multi_text_data["text_embed_feats"][i].unsqueeze(0)
                    attn_mask = (
                        torch.ones(x.size(1), text_embed_i.size(1)).to(x.device).bool()
                    )
                    attn_mask[window_start[i] : window_end[i], :] = 0
                    out_i = self.cross_attn(
                        x,
                        text_embed_i,
                        text_embed_i,
                        attn_mask=attn_mask,
                        key_padding_mask=key_padding_mask,
                    )[0]
                    out_i[out_i.isnan()] = 0
                    out.append(out_i)
                x = torch.sum(torch.stack(out), dim=0)  # 也就是把对同一帧的结果加起来，得到时间序列上的结果 >> 这是MHA的,实际不走这个
            else:
                if motion_text_pos_enc is not None:
                    x = self.motion_pos_encoder(x, motion_text_pos_enc)
                mha_attn_mask = attn_mask
                if mha_attn_mask is not None and mha_attn_mask.ndim == 3:
                    mha_attn_mask = mha_attn_mask[:, None].expand(
                        -1, self.cross_attn.num_heads, -1, -1
                    )
                    mha_attn_mask = mha_attn_mask.reshape(
                        -1, mha_attn_mask.shape[-2], mha_attn_mask.shape[-1]
                    )
                x = self.cross_attn(
                    x,
                    context,
                    context,
                    attn_mask=mha_attn_mask,
                    key_padding_mask=key_padding_mask,
                )[0] # 相当于这里的q是（300,1024），kv是（50,1024）
        else:
            raise ValueError(f"Invalid cross_attn_type: {self.cross_attn_type}")
        return x
