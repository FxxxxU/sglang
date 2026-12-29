# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Copyright 2025 The HuggingFace Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted from NVIDIA Isaac-GR00T gr00t/model (Apache-2.0,
# https://github.com/NVIDIA/Isaac-GR00T), its Eagle 2.5 VL wrapper
# (Copyright (c) 2025 NVIDIA, MIT License), and the transformers SigLIP/Qwen3
# and diffusers attention/embedding modules those build on (Apache-2.0).
"""GR00T N1.5 network: Eagle 2.5 backbone (SigLIP + truncated Qwen3) and the
flow-matching action head, written to reproduce the HF reference numerics.

Attention goes through SGLang `LocalAttention`, so the module must run under
`set_forward_context` with global server args set.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable

import msgspec
import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch import nn

from sglang.multimodal_gen.runtime.layers.attention import LocalAttention
from sglang.multimodal_gen.runtime.layers.attention.backends.sdpa import SDPAImpl
from sglang.multimodal_gen.runtime.loader.utils import set_default_torch_dtype
from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum


class GR00TN15ArchConfig(msgspec.Struct, frozen=True, kw_only=True):
    """Architecture constants; defaults are the public GR00T N1.5 3B values."""

    # SigLIP vision tower (Eagle 2.5 vision_config).
    vision_hidden_size: int = 1152
    vision_intermediate_size: int = 4304
    vision_num_layers: int = 27
    vision_num_heads: int = 16
    vision_patch_size: int = 14
    vision_image_size: int = 224
    vision_layer_norm_eps: float = 1e-6
    # Qwen3 language model truncated to `llm_num_layers` (= backbone select_layer).
    llm_hidden_size: int = 2048
    llm_intermediate_size: int = 6144
    llm_num_layers: int = 12
    llm_num_heads: int = 16
    llm_num_kv_heads: int = 8
    llm_head_dim: int = 128
    llm_rope_theta: float = 1_000_000.0
    llm_rms_norm_eps: float = 1e-6
    llm_vocab_size: int = 151680
    image_token_index: int = 151669
    # Flow-matching action head.
    backbone_embedding_dim: int = 2048
    hidden_size: int = 1024
    input_embedding_dim: int = 1536
    action_dim: int = 32
    action_horizon: int = 16
    max_state_dim: int = 64
    max_num_embodiments: int = 32
    num_target_vision_tokens: int = 32
    max_seq_len: int = 1024
    num_timestep_buckets: int = 1000
    num_inference_timesteps: int = 4
    add_pos_embed: bool = True
    use_vlln: bool = True
    vl_sa_num_layers: int = 4
    vl_sa_num_heads: int = 32
    vl_sa_head_dim: int = 64
    dit_num_layers: int = 16
    dit_num_heads: int = 32
    dit_head_dim: int = 48
    dit_output_dim: int = 1024
    dit_cross_attention_dim: int = 2048
    dit_interleave_self_attention: bool = True
    # RLinf critic head: MLP over [mean(vl_embs), state_features].
    value_head_hidden_sizes: tuple[int, ...] = (1024, 512, 256)

    @property
    def num_image_tokens(self) -> int:
        return (self.vision_image_size // self.vision_patch_size) ** 2

    @classmethod
    def from_checkpoint_config(cls, payload: dict) -> GR00TN15ArchConfig:
        """Build from a GR00T N1.5 checkpoint `config.json` payload."""
        head = payload["action_head_cfg"]
        backbone = payload["backbone_cfg"]
        dit = head["diffusion_model_cfg"]
        vl_sa = head["vl_self_attention_cfg"]
        if backbone.get("project_to_dim") is not None:
            raise ValueError("GR00T N1.5 port expects backbone project_to_dim=None")
        if dit.get("norm_type", "ada_norm") != "ada_norm":
            raise ValueError(f"Unsupported DiT norm_type {dit.get('norm_type')}")
        return cls(
            llm_num_layers=int(backbone["select_layer"]),
            backbone_embedding_dim=int(head["backbone_embedding_dim"]),
            hidden_size=int(head["hidden_size"]),
            input_embedding_dim=int(head["input_embedding_dim"]),
            action_dim=int(head["action_dim"]),
            action_horizon=int(head["action_horizon"]),
            max_state_dim=int(head["max_state_dim"]),
            max_num_embodiments=int(head.get("max_num_embodiments", 32)),
            num_target_vision_tokens=int(head["num_target_vision_tokens"]),
            max_seq_len=int(head.get("max_seq_len", 1024)),
            num_timestep_buckets=int(head["num_timestep_buckets"]),
            num_inference_timesteps=int(head["num_inference_timesteps"]),
            add_pos_embed=bool(head["add_pos_embed"]),
            use_vlln=bool(head["use_vlln"]),
            vl_sa_num_layers=int(vl_sa["num_layers"]),
            vl_sa_num_heads=int(vl_sa["num_attention_heads"]),
            vl_sa_head_dim=int(vl_sa["attention_head_dim"]),
            dit_num_layers=int(dit["num_layers"]),
            dit_num_heads=int(dit["num_attention_heads"]),
            dit_head_dim=int(dit["attention_head_dim"]),
            dit_output_dim=int(dit["output_dim"]),
            dit_cross_attention_dim=int(dit["cross_attention_dim"]),
            dit_interleave_self_attention=bool(dit["interleave_self_attention"]),
        )


# ===== Attention kernels =====

# Same set as pi0.5; the platform picks FA where the head size allows, else SDPA.
_ATTENTION_BACKENDS = frozenset(
    {AttentionBackendEnum.FA, AttentionBackendEnum.TORCH_SDPA}
)


class Attention(nn.Module):
    """SGLang `LocalAttention` on [B, S, H, D]; adds the padded-causal varlen path.

    Must run under `set_forward_context`.
    """

    def __init__(
        self,
        *,
        num_heads: int,
        head_size: int,
        num_kv_heads: int | None = None,
        causal: bool,
    ):
        super().__init__()
        self.attn = LocalAttention(
            num_heads=num_heads,
            head_size=head_size,
            num_kv_heads=num_kv_heads,
            softmax_scale=head_size**-0.5,
            causal=causal,
            supported_attention_backends=set(_ATTENTION_BACKENDS),
        )

    @property
    def backend(self) -> AttentionBackendEnum:
        return self.attn.backend

    def forward(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
    ) -> torch.Tensor:
        return self.attn(q, k, v)

    def forward_padded_causal(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        attention_mask: torch.Tensor,
        unpad: UnpadInfo | None,
    ) -> torch.Tensor:
        """Causal attention over valid tokens; padded query rows come out as zeros.

        Matches HF `_flash_attention_forward` with a padding mask (unpad, varlen,
        re-pad with zeros). Pad rows still feed the unmasked action head, so their
        exact value is part of the contract.
        """
        if unpad is None:
            return self.forward(q, k, v)
        # SDPA-family impls only offer a per-segment host loop for varlen.
        if isinstance(self.attn.attn_impl, SDPAImpl):
            return _sdpa_padded_causal(
                q, k, v, scale=self.attn.softmax_scale, attention_mask=attention_mask
            )
        batch, seq_len = q.shape[:2]
        q_u, k_u, v_u = (
            t.reshape(batch * seq_len, *t.shape[2:])[unpad.indices] for t in (q, k, v)
        )
        out_u = self.attn.attn_impl.forward_varlen(
            q_u, k_u, v_u, cu_seqlens=unpad.cu_seqlens, max_seqlen=unpad.max_seqlen
        )
        out = out_u.new_zeros(batch * seq_len, *out_u.shape[1:])
        out[unpad.indices] = out_u
        return out.view(batch, seq_len, *out_u.shape[1:])


class UnpadInfo(msgspec.Struct, frozen=True):
    """Varlen layout of a padded [B, S] mask; valid tokens must be contiguous per row."""

    indices: torch.Tensor
    cu_seqlens: torch.Tensor
    max_seqlen: int


class BackbonePlan(msgspec.Struct, frozen=True, kw_only=True):
    """Host-derived inputs of the backbone, so the forward needs no host sync."""

    # Flat [B * S] positions of the image-context tokens, row-major.
    image_slots: torch.Tensor
    unpad: UnpadInfo | None
    rope_cos: torch.Tensor
    rope_sin: torch.Tensor


def build_unpad_info(attention_mask: torch.Tensor) -> UnpadInfo | None:
    """None when nothing is padded; HF then calls the dense causal kernel."""
    if bool(attention_mask.all()):
        return None
    seqlens = attention_mask.sum(dim=-1, dtype=torch.int32)
    indices = torch.nonzero(attention_mask.flatten(), as_tuple=False).flatten()
    cu_seqlens = F.pad(torch.cumsum(seqlens, dim=0, dtype=torch.int32), (1, 0))
    return UnpadInfo(
        indices=indices, cu_seqlens=cu_seqlens, max_seqlen=int(seqlens.max())
    )


def _sdpa_bshd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    scale: float,
    attn_mask: torch.Tensor | None,
    is_causal: bool,
) -> torch.Tensor:
    groups = q.shape[2] // k.shape[2]
    if groups > 1:
        k = k.repeat_interleave(groups, dim=2)
        v = v.repeat_interleave(groups, dim=2)
    out = F.scaled_dot_product_attention(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        attn_mask=attn_mask,
        is_causal=is_causal,
        scale=scale,
    )
    return out.transpose(1, 2)


def _sdpa_padded_causal(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    scale: float,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    seq_len = q.shape[1]
    valid = attention_mask.bool()
    causal = torch.ones(seq_len, seq_len, dtype=torch.bool, device=q.device).tril()
    mask = causal[None, None] & valid[:, None, None, :]
    # Fully masked (pad) rows would produce NaN in SDPA; give them one key, then zero them.
    mask = mask | ~mask.any(dim=-1, keepdim=True)
    out = _sdpa_bshd(q, k, v, scale=scale, attn_mask=mask, is_causal=False)
    return out * valid[:, :, None, None].to(out.dtype)


# ===== SigLIP vision tower (transformers SiglipVisionTransformer) =====


class _SiglipEmbeddings(nn.Module):
    def __init__(self, cfg: GR00TN15ArchConfig):
        super().__init__()
        self.patch_embedding = nn.Conv2d(
            3,
            cfg.vision_hidden_size,
            kernel_size=cfg.vision_patch_size,
            stride=cfg.vision_patch_size,
        )
        self.position_embedding = nn.Embedding(
            cfg.num_image_tokens, cfg.vision_hidden_size
        )

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        weight = self.patch_embedding.weight
        patches = self.patch_embedding(pixel_values.to(dtype=weight.dtype))
        return patches.flatten(2).transpose(1, 2) + self.position_embedding.weight[None]


class _SiglipAttention(nn.Module):
    def __init__(self, cfg: GR00TN15ArchConfig):
        super().__init__()
        dim = cfg.vision_hidden_size
        self.num_heads = cfg.vision_num_heads
        self.head_dim = dim // self.num_heads
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.attn = Attention(
            num_heads=self.num_heads, head_size=self.head_dim, causal=False
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq_len, dim = x.shape
        shape = (batch, seq_len, self.num_heads, self.head_dim)
        out = self.attn(
            self.q_proj(x).view(shape),
            self.k_proj(x).view(shape),
            self.v_proj(x).view(shape),
        )
        return self.out_proj(out.reshape(batch, seq_len, dim).contiguous())


class _SiglipMLP(nn.Module):
    def __init__(self, cfg: GR00TN15ArchConfig):
        super().__init__()
        self.fc1 = nn.Linear(cfg.vision_hidden_size, cfg.vision_intermediate_size)
        self.fc2 = nn.Linear(cfg.vision_intermediate_size, cfg.vision_hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x), approximate="tanh"))


class _SiglipEncoderLayer(nn.Module):
    def __init__(self, cfg: GR00TN15ArchConfig):
        super().__init__()
        eps = cfg.vision_layer_norm_eps
        self.layer_norm1 = nn.LayerNorm(cfg.vision_hidden_size, eps=eps)
        self.self_attn = _SiglipAttention(cfg)
        self.layer_norm2 = nn.LayerNorm(cfg.vision_hidden_size, eps=eps)
        self.mlp = _SiglipMLP(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.layer_norm1(x))
        return x + self.mlp(self.layer_norm2(x))


class _SiglipEncoder(nn.Module):
    def __init__(self, cfg: GR00TN15ArchConfig):
        super().__init__()
        self.layers = nn.ModuleList(
            _SiglipEncoderLayer(cfg) for _ in range(cfg.vision_num_layers)
        )


class SiglipVisionTower(nn.Module):
    """Returns post-layernorm patch features ([N, 256, 1152]); the pooling head is unused."""

    def __init__(self, cfg: GR00TN15ArchConfig):
        super().__init__()
        self.embeddings = _SiglipEmbeddings(cfg)
        self.encoder = _SiglipEncoder(cfg)
        self.post_layernorm = nn.LayerNorm(
            cfg.vision_hidden_size, eps=cfg.vision_layer_norm_eps
        )

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        x = self.embeddings(pixel_values)
        for layer in self.encoder.layers:
            x = layer(x)
        return self.post_layernorm(x)


# ===== Qwen3 language model (transformers Qwen3Model, first N layers) =====


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    input_dtype = x.dtype
    hidden = x.to(torch.float32)
    variance = hidden.pow(2).mean(-1, keepdim=True)
    hidden = hidden * torch.rsqrt(variance + eps)
    return weight * hidden.to(input_dtype)


def fused_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """One-kernel RMSNorm (the kernels SGLang `RMSNorm.forward_cuda` uses).

    Rounds once instead of twice (HF rounds before the weight multiply), so it
    is not bitwise equal to `rms_norm`.
    """
    from sgl_kernel import rmsnorm

    from sglang.kernels.ops.diffusion import triton_one_pass_rms_norm

    x2d = x.reshape(-1, x.shape[-1])
    if x2d.shape[-1] <= 128:
        out = triton_one_pass_rms_norm(x2d, weight, eps)
    else:
        out = rmsnorm(x2d, weight, eps)
    return out.view(x.shape)


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps
        # Tier-2 switch, set by `configure_fast_kernels`.
        self.fused = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.fused and x.is_cuda and x.dtype != torch.float32:
            return fused_rms_norm(x, self.weight, self.eps)
        return rms_norm(x, self.weight, self.eps)


def rope_cos_sin(
    *,
    seq_len: int,
    head_dim: int,
    theta: float,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """[S, head_dim] cos/sin for positions arange(S), as Qwen3RotaryEmbedding computes them."""
    # inv_freq is built on CPU at HF module init; CPU and CUDA pow may differ by an ulp.
    exponent = (
        torch.arange(0, head_dim, 2, dtype=torch.int64).to(torch.float) / head_dim
    )
    # The HF reference casts the inv_freq buffer with model.to(bf16), so the
    # frequencies are bf16-rounded before the fp32 angle math; kept for parity.
    inv_freq = (1.0 / (theta**exponent)).to(dtype).to(device).float()
    positions = torch.arange(seq_len, device=device, dtype=torch.float32)
    # Equal to HF's [D/2, 1] @ [1, S] fp32 matmul: K=1 is a single rounding.
    freqs = positions[:, None] * inv_freq[None, :]
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, S, H, D]; cos/sin: [S, D].
    cos = cos[None, :, None, :]
    sin = sin[None, :, None, :]
    return (x * cos) + (_rotate_half(x) * sin)


class _Qwen3Attention(nn.Module):
    def __init__(self, cfg: GR00TN15ArchConfig):
        super().__init__()
        self.num_heads = cfg.llm_num_heads
        self.num_kv_heads = cfg.llm_num_kv_heads
        self.head_dim = cfg.llm_head_dim
        hidden = cfg.llm_hidden_size
        self.q_proj = nn.Linear(hidden, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(hidden, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(hidden, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, hidden, bias=False)
        self.q_norm = _RMSNorm(self.head_dim, cfg.llm_rms_norm_eps)
        self.k_norm = _RMSNorm(self.head_dim, cfg.llm_rms_norm_eps)
        self.attn = Attention(
            num_heads=self.num_heads,
            head_size=self.head_dim,
            num_kv_heads=self.num_kv_heads,
            causal=True,
        )

    def forward(
        self,
        x: torch.Tensor,
        *,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attention_mask: torch.Tensor,
        unpad: UnpadInfo | None,
    ) -> torch.Tensor:
        batch, seq_len, _ = x.shape
        q = self.q_norm(self.q_proj(x).view(batch, seq_len, -1, self.head_dim))
        k = self.k_norm(self.k_proj(x).view(batch, seq_len, -1, self.head_dim))
        v = self.v_proj(x).view(batch, seq_len, -1, self.head_dim)
        out = self.attn.forward_padded_causal(
            _apply_rope(q, cos, sin),
            _apply_rope(k, cos, sin),
            v,
            attention_mask=attention_mask,
            unpad=unpad,
        )
        return self.o_proj(out.reshape(batch, seq_len, -1).contiguous())


class _Qwen3MLP(nn.Module):
    def __init__(self, cfg: GR00TN15ArchConfig):
        super().__init__()
        hidden, inter = cfg.llm_hidden_size, cfg.llm_intermediate_size
        self.gate_proj = nn.Linear(hidden, inter, bias=False)
        self.up_proj = nn.Linear(hidden, inter, bias=False)
        self.down_proj = nn.Linear(inter, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _Qwen3DecoderLayer(nn.Module):
    def __init__(self, cfg: GR00TN15ArchConfig):
        super().__init__()
        self.input_layernorm = _RMSNorm(cfg.llm_hidden_size, cfg.llm_rms_norm_eps)
        self.self_attn = _Qwen3Attention(cfg)
        self.post_attention_layernorm = _RMSNorm(
            cfg.llm_hidden_size, cfg.llm_rms_norm_eps
        )
        self.mlp = _Qwen3MLP(cfg)

    def forward(self, x: torch.Tensor, **attn_kwargs) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x), **attn_kwargs)
        return x + self.mlp(self.post_attention_layernorm(x))


class Qwen3TruncatedModel(nn.Module):
    """Returns `norm(h_L)`, i.e. HF `hidden_states[select_layer]` of the truncated model."""

    def __init__(self, cfg: GR00TN15ArchConfig):
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.llm_vocab_size, cfg.llm_hidden_size)
        self.layers = nn.ModuleList(
            _Qwen3DecoderLayer(cfg) for _ in range(cfg.llm_num_layers)
        )
        self.norm = _RMSNorm(cfg.llm_hidden_size, cfg.llm_rms_norm_eps)

    def rope(
        self, *, seq_len: int, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return rope_cos_sin(
            seq_len=seq_len,
            head_dim=self.cfg.llm_head_dim,
            theta=self.cfg.llm_rope_theta,
            device=device,
            dtype=dtype,
        )

    def forward(
        self, inputs_embeds: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        cos, sin = self.rope(
            seq_len=inputs_embeds.shape[1],
            device=inputs_embeds.device,
            dtype=inputs_embeds.dtype,
        )
        return self.forward_planned(
            inputs_embeds,
            attention_mask,
            unpad=build_unpad_info(attention_mask),
            cos=cos,
            sin=sin,
        )

    def forward_planned(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor,
        *,
        unpad: UnpadInfo | None,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        """`forward` with the host-dependent inputs precomputed (no host sync)."""
        x = inputs_embeds
        for layer in self.layers:
            x = layer(x, cos=cos, sin=sin, attention_mask=attention_mask, unpad=unpad)
        return self.norm(x)


# ===== Action head (gr00t FlowmatchingActionHead on diffusers blocks) =====


class _DiffusersAttention(nn.Module):
    """diffusers `Attention` + `AttnProcessor2_0` with no mask, no norms."""

    def __init__(
        self, *, query_dim: int, heads: int, dim_head: int, kv_dim: int | None
    ):
        super().__init__()
        inner = heads * dim_head
        kv_dim = query_dim if kv_dim is None else kv_dim
        self.heads = heads
        self.head_dim = dim_head
        self.to_q = nn.Linear(query_dim, inner)
        self.to_k = nn.Linear(kv_dim, inner)
        self.to_v = nn.Linear(kv_dim, inner)
        self.to_out = nn.ModuleList([nn.Linear(inner, query_dim)])
        self.attn = Attention(num_heads=heads, head_size=dim_head, causal=False)

    def project_kv(self, context: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """[B, S, kv_dim] -> K, V as [B, S, heads, head_dim] views."""
        shape = (context.shape[0], -1, self.heads, self.head_dim)
        return self.to_k(context).view(shape), self.to_v(context).view(shape)

    def forward(
        self,
        x: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
        *,
        kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """`kv` is `project_kv(encoder_hidden_states)` computed by the caller."""
        if kv is None:
            kv = self.project_kv(
                x if encoder_hidden_states is None else encoder_hidden_states
            )
        batch = x.shape[0]
        out = self.attn(self.to_q(x).view(batch, -1, self.heads, self.head_dim), *kv)
        return self.to_out[0](out.reshape(batch, -1, self.heads * self.head_dim))


class _GeluTanhProj(nn.Module):
    def __init__(self, dim_in: int, dim_out: int):
        super().__init__()
        self.proj = nn.Linear(dim_in, dim_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(self.proj(x), approximate="tanh")


class _FeedForward(nn.Module):
    """diffusers FeedForward("gelu-approximate"); Identity slots keep checkpoint indices."""

    def __init__(self, dim: int, mult: int = 4):
        super().__init__()
        inner = dim * mult
        self.net = nn.ModuleList(
            [
                _GeluTanhProj(dim, inner),
                nn.Identity(),
                nn.Linear(inner, dim),
                nn.Identity(),
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for module in self.net:
            x = module(x)
        return x


class _AdaLayerNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.linear = nn.Linear(dim, dim * 2)
        self.dim = dim
        self.eps = eps

    def forward(self, x: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
        scale, shift = self.linear(F.silu(temb)).chunk(2, dim=1)
        normed = F.layer_norm(x, (self.dim,), eps=self.eps)
        return normed * (1 + scale[:, None]) + shift[:, None]


class _BasicTransformerBlock(nn.Module):
    """gr00t BasicTransformerBlock: attn (self or cross) + FF, eval mode."""

    def __init__(
        self,
        *,
        dim: int,
        heads: int,
        dim_head: int,
        cross_attention_dim: int | None,
        ada_norm: bool,
    ):
        super().__init__()
        self.dim = dim
        self.ada_norm = ada_norm
        # DiT blocks use non-affine norms; the VL self-attention blocks use affine ones.
        self.norm1 = _AdaLayerNorm(dim) if ada_norm else nn.LayerNorm(dim, eps=1e-5)
        self.attn1 = _DiffusersAttention(
            query_dim=dim, heads=heads, dim_head=dim_head, kv_dim=cross_attention_dim
        )
        self.norm3 = nn.LayerNorm(dim, eps=1e-5, elementwise_affine=not ada_norm)
        self.ff = _FeedForward(dim)

    def forward(
        self,
        x: torch.Tensor,
        *,
        temb: torch.Tensor | None = None,
        encoder_hidden_states: torch.Tensor | None = None,
        kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        normed = self.norm1(x, temb) if self.ada_norm else self.norm1(x)
        x = self.attn1(normed, encoder_hidden_states, kv=kv) + x
        return self.ff(self.norm3(x)) + x


class _VLSelfAttention(nn.Module):
    def __init__(self, cfg: GR00TN15ArchConfig):
        super().__init__()
        dim = cfg.vl_sa_num_heads * cfg.vl_sa_head_dim
        self.transformer_blocks = nn.ModuleList(
            _BasicTransformerBlock(
                dim=dim,
                heads=cfg.vl_sa_num_heads,
                dim_head=cfg.vl_sa_head_dim,
                cross_attention_dim=None,
                ada_norm=False,
            )
            for _ in range(cfg.vl_sa_num_layers)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        for block in self.transformer_blocks:
            x = block(x)
        return x


def timestep_sinusoid(timesteps: torch.Tensor, dim: int) -> torch.Tensor:
    """diffusers get_timestep_embedding(flip_sin_to_cos=True, downscale_freq_shift=1)."""
    half_dim = dim // 2
    exponent = -math.log(10000) * torch.arange(
        0, half_dim, dtype=torch.float32, device=timesteps.device
    )
    exponent = exponent / (half_dim - 1)
    emb = timesteps[:, None].float() * torch.exp(exponent)[None, :]
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
    return torch.cat([emb[:, half_dim:], emb[:, :half_dim]], dim=-1)


class _TimestepEmbedder(nn.Module):
    def __init__(self, in_channels: int, dim: int):
        super().__init__()
        self.linear_1 = nn.Linear(in_channels, dim)
        self.linear_2 = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear_2(F.silu(self.linear_1(x)))


class _TimestepEncoder(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.timestep_embedder = _TimestepEmbedder(256, dim)

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        dtype = self.timestep_embedder.linear_1.weight.dtype
        return self.timestep_embedder(timestep_sinusoid(timesteps, 256).to(dtype))


class CrossAttentionDiT(nn.Module):
    """gr00t `DiT`: even blocks cross-attend to vl_embs, odd blocks self-attend."""

    def __init__(self, cfg: GR00TN15ArchConfig):
        super().__init__()
        inner = cfg.dit_num_heads * cfg.dit_head_dim
        self.interleave = cfg.dit_interleave_self_attention
        self.timestep_encoder = _TimestepEncoder(inner)
        self.transformer_blocks = nn.ModuleList(
            _BasicTransformerBlock(
                dim=inner,
                heads=cfg.dit_num_heads,
                dim_head=cfg.dit_head_dim,
                cross_attention_dim=(
                    None
                    if (idx % 2 == 1 and self.interleave)
                    else cfg.dit_cross_attention_dim
                ),
                ada_norm=True,
            )
            for idx in range(cfg.dit_num_layers)
        )
        self.inner = inner
        self.proj_out_1 = nn.Linear(inner, 2 * inner)
        self.proj_out_2 = nn.Linear(inner, cfg.dit_output_dim)

    def is_cross_attention(self, idx: int) -> bool:
        return not (idx % 2 == 1 and self.interleave)

    def cross_kv(
        self, encoder_hidden_states: torch.Tensor
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
        """K/V of every cross-attention block; constant across denoise steps."""
        context = encoder_hidden_states.contiguous()
        return tuple(
            block.attn1.project_kv(context)
            for idx, block in enumerate(self.transformer_blocks)
            if self.is_cross_attention(idx)
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        *,
        cross_kv: tuple[tuple[torch.Tensor, torch.Tensor], ...] | None = None,
    ) -> torch.Tensor:
        """`cross_kv` is `self.cross_kv(encoder_hidden_states)`, hoisted by the caller."""
        temb = self.timestep_encoder(timestep)
        x = hidden_states.contiguous()
        context = encoder_hidden_states.contiguous()
        kv_iter = iter(cross_kv) if cross_kv is not None else None
        for idx, block in enumerate(self.transformer_blocks):
            if not self.is_cross_attention(idx):
                x = block(x, temb=temb)
            elif kv_iter is None:
                x = block(x, temb=temb, encoder_hidden_states=context)
            else:
                x = block(x, temb=temb, kv=next(kv_iter))
        shift, scale = self.proj_out_1(F.silu(temb)).chunk(2, dim=1)
        x = (
            F.layer_norm(x, (self.inner,), eps=1e-6) * (1 + scale[:, None])
            + shift[:, None]
        )
        return self.proj_out_2(x)


class CategoryWeights(msgspec.Struct, frozen=True):
    """Weights of one `_CategorySpecificLinear` for a batch of category ids.

    `weight` is [B, in, out] (per-sample gather, bmm) or [in, out] when every
    sample has the same category (one dense GEMM; tier 2, not bitwise equal).
    """

    weight: torch.Tensor
    bias: torch.Tensor


class _CategorySpecificLinear(nn.Module):
    def __init__(self, num_categories: int, input_dim: int, hidden_dim: int):
        super().__init__()
        self.W = nn.Parameter(torch.empty(num_categories, input_dim, hidden_dim))
        self.b = nn.Parameter(torch.empty(num_categories, hidden_dim))

    def gather(
        self, cat_ids: torch.Tensor, *, uniform_category: int | None = None
    ) -> CategoryWeights:
        if uniform_category is not None:
            return CategoryWeights(
                weight=self.W[uniform_category], bias=self.b[uniform_category]
            )
        return CategoryWeights(
            weight=self.W[cat_ids], bias=self.b[cat_ids].unsqueeze(1)
        )

    def forward(
        self,
        x: torch.Tensor,
        cat_ids: torch.Tensor,
        *,
        weights: CategoryWeights | None = None,
    ) -> torch.Tensor:
        """`weights` is `self.gather(cat_ids)` hoisted by the caller."""
        if weights is None:
            weights = self.gather(cat_ids)
        if weights.weight.dim() == 2:
            return torch.matmul(x, weights.weight) + weights.bias
        return torch.bmm(x, weights.weight) + weights.bias


class _CategorySpecificMLP(nn.Module):
    def __init__(self, num_categories: int, input_dim: int, hidden: int, output: int):
        super().__init__()
        self.layer1 = _CategorySpecificLinear(num_categories, input_dim, hidden)
        self.layer2 = _CategorySpecificLinear(num_categories, hidden, output)

    def gather(
        self, cat_ids: torch.Tensor, *, uniform_category: int | None = None
    ) -> tuple[CategoryWeights, CategoryWeights]:
        return tuple(
            layer.gather(cat_ids, uniform_category=uniform_category)
            for layer in (self.layer1, self.layer2)
        )

    def forward(
        self,
        x: torch.Tensor,
        cat_ids: torch.Tensor,
        *,
        weights: tuple[CategoryWeights, CategoryWeights] | None = None,
    ) -> torch.Tensor:
        w1, w2 = weights if weights is not None else (None, None)
        hidden = F.relu(self.layer1(x, cat_ids, weights=w1))
        return self.layer2(hidden, cat_ids, weights=w2)


def action_time_sinusoid(timesteps: torch.Tensor, dim: int) -> torch.Tensor:
    """gr00t SinusoidalPositionalEncoding on [B, T] buckets, fp32 output."""
    timesteps = timesteps.float()
    half_dim = dim // 2
    # Upstream takes log() of a CPU tensor; keep it on CPU so the scale is bit-identical.
    log_scale = torch.log(torch.tensor(10000.0)) / half_dim
    exponent = -torch.arange(half_dim, dtype=torch.float, device=timesteps.device) * (
        log_scale.to(timesteps.device)
    )
    freqs = timesteps.unsqueeze(-1) * exponent.exp()
    return torch.cat([torch.sin(freqs), torch.cos(freqs)], dim=-1)


class _MultiEmbodimentActionEncoder(nn.Module):
    def __init__(self, action_dim: int, hidden: int, num_embodiments: int):
        super().__init__()
        self.hidden = hidden
        self.W1 = _CategorySpecificLinear(num_embodiments, action_dim, hidden)
        self.W2 = _CategorySpecificLinear(num_embodiments, 2 * hidden, hidden)
        self.W3 = _CategorySpecificLinear(num_embodiments, hidden, hidden)

    def time_embedding(
        self, timesteps: torch.Tensor, *, horizon: int, dtype: torch.dtype
    ) -> torch.Tensor:
        """[B] buckets -> [B, horizon, hidden] in `dtype`; depends on t only."""
        tau = action_time_sinusoid(
            timesteps.unsqueeze(1).expand(-1, horizon), self.hidden
        )
        return tau.to(dtype=dtype)

    def gather(
        self, cat_ids: torch.Tensor, *, uniform_category: int | None = None
    ) -> tuple[CategoryWeights, CategoryWeights, CategoryWeights]:
        return tuple(
            layer.gather(cat_ids, uniform_category=uniform_category)
            for layer in (self.W1, self.W2, self.W3)
        )

    def forward(
        self,
        actions: torch.Tensor,
        timesteps: torch.Tensor,
        cat_ids: torch.Tensor,
        *,
        tau: torch.Tensor | None = None,
        weights: tuple[CategoryWeights, ...] | None = None,
    ) -> torch.Tensor:
        """`tau` / `weights` are `time_embedding` / `gather` hoisted by the caller."""
        w1, w2, w3 = weights if weights is not None else (None, None, None)
        a_emb = self.W1(actions, cat_ids, weights=w1)
        if tau is None:
            tau = self.time_embedding(
                timesteps, horizon=actions.shape[1], dtype=a_emb.dtype
            )
        x = torch.cat([a_emb, tau], dim=-1)
        x = self.W2(x, cat_ids, weights=w2)
        return self.W3(x * torch.sigmoid(x), cat_ids, weights=w3)


class _ValueHead(nn.Module):
    """RLinf ValueHead(relu, bias_last=True); Identity slots keep `mlp.N` indices."""

    def __init__(self, input_dim: int, hidden_sizes: tuple[int, ...]):
        super().__init__()
        layers: list[nn.Module] = []
        in_dim = input_dim
        for size in hidden_sizes:
            layers += [nn.Linear(in_dim, size), nn.ReLU()]
            in_dim = size
        layers.append(nn.Linear(in_dim, 1))
        self.mlp = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)


class DenoisePlan(msgspec.Struct, frozen=True, kw_only=True):
    """Per-request, step-invariant tensors of `FlowMatchingActionHead.velocity`."""

    # Per cross-attention block, K/V of vl_embs as [B, S, heads, head_dim].
    cross_kv: tuple[tuple[torch.Tensor, torch.Tensor], ...]
    encoder_weights: tuple[CategoryWeights, ...]
    decoder_weights: tuple[CategoryWeights, ...]


class FlowMatchingActionHead(nn.Module):
    def __init__(self, cfg: GR00TN15ArchConfig, *, with_value_head: bool):
        super().__init__()
        self.cfg = cfg
        n_emb = cfg.max_num_embodiments
        self.model = CrossAttentionDiT(cfg)
        self.state_encoder = _CategorySpecificMLP(
            n_emb, cfg.max_state_dim, cfg.hidden_size, cfg.input_embedding_dim
        )
        self.action_encoder = _MultiEmbodimentActionEncoder(
            cfg.action_dim, cfg.input_embedding_dim, n_emb
        )
        self.action_decoder = _CategorySpecificMLP(
            n_emb, cfg.hidden_size, cfg.hidden_size, cfg.action_dim
        )
        self.future_tokens = nn.Embedding(
            cfg.num_target_vision_tokens, cfg.input_embedding_dim
        )
        self.vlln = (
            nn.LayerNorm(cfg.backbone_embedding_dim) if cfg.use_vlln else nn.Identity()
        )
        self.vl_self_attention = (
            _VLSelfAttention(cfg) if cfg.use_vlln else nn.Identity()
        )
        if cfg.add_pos_embed:
            self.position_embedding = nn.Embedding(
                cfg.max_seq_len, cfg.input_embedding_dim
            )
        self.value_head = (
            _ValueHead(
                cfg.backbone_embedding_dim + cfg.input_embedding_dim,
                cfg.value_head_hidden_sizes,
            )
            if with_value_head
            else None
        )

    def prepare_denoise(
        self,
        vl_embs: torch.Tensor,
        embodiment_id: torch.Tensor,
        *,
        uniform_category: int | None = None,
    ) -> DenoisePlan:
        """Step-invariant inputs of `velocity`, computed once per request with the
        same ops `velocity` would run each step (bitwise equal unless
        `uniform_category` selects the dense-GEMM path)."""
        return DenoisePlan(
            cross_kv=self.model.cross_kv(vl_embs),
            encoder_weights=self.action_encoder.gather(
                embodiment_id, uniform_category=uniform_category
            ),
            decoder_weights=self.action_decoder.gather(
                embodiment_id, uniform_category=uniform_category
            ),
        )

    def velocity(
        self,
        *,
        vl_embs: torch.Tensor,
        state_features: torch.Tensor,
        x_t: torch.Tensor,
        timestep: torch.Tensor,
        embodiment_id: torch.Tensor,
        plan: DenoisePlan | None = None,
        action_tau: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """One DiT evaluation; mirrors RLinf `sample_mean_var_val` up to `v_t`.

        `plan` / `action_tau` are `prepare_denoise` / `action_encoder.time_embedding`
        hoisted out of the denoise loop by the caller.
        """
        action_features = self.action_encoder(
            x_t,
            timestep,
            embodiment_id,
            tau=action_tau,
            weights=None if plan is None else plan.encoder_weights,
        )
        if self.cfg.add_pos_embed:
            horizon = action_features.shape[1]
            action_features = (
                action_features + self.position_embedding.weight[:horizon][None]
            )
        future = self.future_tokens.weight.unsqueeze(0).expand(vl_embs.shape[0], -1, -1)
        sa_embs = torch.cat((state_features, future, action_features), dim=1)
        out = self.model(
            sa_embs,
            vl_embs,
            timestep,
            cross_kv=None if plan is None else plan.cross_kv,
        )
        # RLinf slices before decoding; gr00t get_action decodes all tokens first.
        return self.action_decoder(
            out[:, -self.cfg.action_horizon :],
            embodiment_id,
            weights=None if plan is None else plan.decoder_weights,
        )

    def value(
        self, vl_embs: torch.Tensor, state_features: torch.Tensor
    ) -> torch.Tensor:
        """RLinf `get_value` in mean_token mode: mean over all (incl. padded) tokens."""
        if self.value_head is None:
            raise RuntimeError("GR00T N1.5 value head was not loaded")
        pooled = vl_embs.mean(dim=1)
        features = torch.cat(
            (pooled, state_features.reshape(vl_embs.shape[0], -1)), dim=1
        )
        return self.value_head(features)[:, 0]


class GR00TN15CoreModel(nn.Module):
    """Parameter tree and math of GR00T N1.5; no request or runtime state."""

    def __init__(self, cfg: GR00TN15ArchConfig, *, with_value_head: bool = False):
        super().__init__()
        self.cfg = cfg
        self.vision = SiglipVisionTower(cfg)
        self.mlp1 = nn.Linear(cfg.vision_hidden_size, cfg.llm_hidden_size)
        self.llm = Qwen3TruncatedModel(cfg)
        self.action_head = FlowMatchingActionHead(cfg, with_value_head=with_value_head)

    def encode_images(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """[N_img, 3, 224, 224] -> [N_img, 256, llm_hidden]."""
        return self.mlp1(self.vision(pixel_values))

    def backbone_plan(
        self,
        *,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        device: torch.device,
        dtype: torch.dtype,
    ) -> BackbonePlan:
        """Built from (normally CPU) token ids and mask; only H2D copies, no syncs."""
        slots = torch.nonzero(
            (input_ids == self.cfg.image_token_index).flatten(), as_tuple=False
        ).flatten()
        unpad = build_unpad_info(attention_mask)
        if unpad is not None:
            unpad = UnpadInfo(
                indices=unpad.indices.to(device),
                cu_seqlens=unpad.cu_seqlens.to(device),
                max_seqlen=unpad.max_seqlen,
            )
        cos, sin = self.llm.rope(seq_len=input_ids.shape[1], device=device, dtype=dtype)
        return BackbonePlan(
            image_slots=slots.to(device), unpad=unpad, rope_cos=cos, rope_sin=sin
        )

    def forward_backbone(
        self,
        *,
        pixel_values: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        plan: BackbonePlan | None = None,
    ) -> torch.Tensor:
        """HF EagleBackbone.forward_eagle; images are scattered into IMG_CONTEXT slots
        in row-major order, so pixel_values must be ordered sample-major.

        With `plan` (from `backbone_plan`) the forward has no host syncs; the
        scatter becomes an index_copy of the same rows.
        """
        image_features = self.encode_images(pixel_values)
        embeds = self.llm.embed_tokens(input_ids)
        if plan is None:
            slots = (input_ids == self.cfg.image_token_index).unsqueeze(-1)
            embeds = embeds.masked_scatter(slots, image_features.to(embeds.dtype))
            return self.llm(embeds, attention_mask)
        hidden = embeds.shape[-1]
        embeds = embeds.view(-1, hidden).index_copy(
            0, plan.image_slots, image_features.reshape(-1, hidden).to(embeds.dtype)
        )
        return self.llm.forward_planned(
            embeds.view(input_ids.shape[0], -1, hidden),
            attention_mask,
            unpad=plan.unpad,
            cos=plan.rope_cos,
            sin=plan.rope_sin,
        )

    def process_backbone(self, backbone_features: torch.Tensor) -> torch.Tensor:
        """vlln + vl_self_attention (unmasked: padded tokens take part)."""
        head = self.action_head
        return head.vl_self_attention(head.vlln(backbone_features))

    def encode_state(
        self, state: torch.Tensor, embodiment_id: torch.Tensor
    ) -> torch.Tensor:
        """[B, 1, max_state_dim] -> [B, 1, input_embedding_dim]."""
        return self.action_head.state_encoder(state, embodiment_id)

    def compile_regions(self) -> list[nn.Module]:
        """Per-layer modules for regional torch.compile (tier 2)."""
        head = self.action_head
        regions: list[nn.Module] = [*self.vision.encoder.layers, *self.llm.layers]
        if isinstance(head.vl_self_attention, _VLSelfAttention):
            regions += list(head.vl_self_attention.transformer_blocks)
        regions += list(head.model.transformer_blocks)
        return regions


def configure_fast_kernels(model: GR00TN15CoreModel, *, fused_rms_norm: bool) -> None:
    """Tier-2 kernel switches (bf16 rounding changes); off by default."""
    for module in model.modules():
        if isinstance(module, _RMSNorm):
            module.fused = fused_rms_norm


# ===== Checkpoint loading =====

# Checkpoint prefix -> module prefix; first match wins.
_KEY_PREFIXES: tuple[tuple[str, str | None], ...] = (
    ("backbone.eagle_model.vision_model.vision_model.head.", None),
    ("backbone.eagle_model.vision_model.vision_model.", "vision."),
    ("backbone.eagle_model.mlp1.0.", "mlp1."),
    ("backbone.eagle_model.language_model.lm_head.", None),
    ("backbone.eagle_model.language_model.model.", "llm."),
    ("action_head.", "action_head."),
)


def map_checkpoint_key(key: str) -> str | None:
    """Module parameter name for a GR00T N1.5 checkpoint key; None means skip."""
    for src, dst in _KEY_PREFIXES:
        if key.startswith(src):
            return None if dst is None else dst + key[len(src) :]
    return None


def checkpoint_has_value_head(safetensor_files: Iterable[str | Path]) -> bool:
    for path in safetensor_files:
        with safe_open(str(path), framework="pt") as f:
            if any(k.startswith("action_head.value_head.") for k in f.keys()):
                return True
    return False


def load_core_weights(
    model: GR00TN15CoreModel,
    safetensor_files: Iterable[str | Path],
    *,
    strict: bool = True,
) -> list[str]:
    """Copy checkpoint tensors into `model` (cast to the model dtype); returns unloaded names.

    Truncated LLM layers (index >= llm_num_layers) are skipped.
    """
    params = dict(model.named_parameters())
    loaded: set[str] = set()
    for path in safetensor_files:
        with safe_open(str(path), framework="pt") as f:
            for key in f.keys():
                name = map_checkpoint_key(key)
                if name is None or name not in params:
                    continue
                target = params[name]
                tensor = f.get_tensor(key)
                if tuple(tensor.shape) != tuple(target.shape):
                    raise ValueError(
                        f"Shape mismatch for {key}: checkpoint {tuple(tensor.shape)}, "
                        f"model {tuple(target.shape)}"
                    )
                with torch.no_grad():
                    target.copy_(tensor.to(device=target.device, dtype=target.dtype))
                loaded.add(name)
    missing = sorted(set(params) - loaded)
    if strict and missing:
        raise ValueError(
            f"GR00T N1.5 checkpoint is missing {len(missing)} tensors: {missing[:8]}"
        )
    return missing


def build_core_model(
    cfg: GR00TN15ArchConfig,
    *,
    device: torch.device,
    dtype: torch.dtype,
    with_value_head: bool,
) -> GR00TN15CoreModel:
    """Allocate uninitialized parameters on `device`; weights must be loaded after."""
    # The default dtype is what LocalAttention resolves its backend for.
    with set_default_torch_dtype(dtype), torch.device("meta"):
        model = GR00TN15CoreModel(cfg, with_value_head=with_value_head)
    model = model.to_empty(device=device).to(dtype)
    return model.eval().requires_grad_(False)


__all__ = [
    "BackbonePlan",
    "CategoryWeights",
    "DenoisePlan",
    "GR00TN15ArchConfig",
    "GR00TN15CoreModel",
    "build_core_model",
    "configure_fast_kernels",
    "checkpoint_has_value_head",
    "load_core_weights",
    "map_checkpoint_key",
]
