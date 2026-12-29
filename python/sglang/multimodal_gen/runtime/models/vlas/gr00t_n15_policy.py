# Copyright 2025 The RLinf Authors.
# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Sampling follows RLinf's GR00T N1.5 rollout head
# (rlinf/models/embodiment/gr00t/gr00t_n1d5/gr00t_action_model.py, Apache-2.0)
# on top of Isaac-GR00T's FlowmatchingActionHead (Apache-2.0).
"""GR00T N1.5 policy: prefix encode, per-step velocity, flow-matching loop.

The stage framework drives three calls:
`encode_prefix(obs) -> context`, `denoise_step(context, x_t, timestep) -> v`
(the unit a denoise CUDA graph would capture), and `sample_actions`.
GR00T time runs 0 -> 1 (x_0 is noise), the prefix is backbone features
consumed by DiT cross-attention (no KV cache), and every head is indexed by
an embodiment id.
"""

from __future__ import annotations

import importlib.util
import json
import re
from collections import OrderedDict
from pathlib import Path
from typing import TYPE_CHECKING, Any

import msgspec
import torch
from torch import nn

from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context
from sglang.multimodal_gen.runtime.models.vlas.gr00t_n15_core import (
    _KEY_PREFIXES,
    BackbonePlan,
    GR00TN15ArchConfig,
    GR00TN15CoreModel,
    UnpadInfo,
    build_core_model,
    checkpoint_has_value_head,
    configure_fast_kernels,
    load_core_weights,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.gr00t_n15_preprocess import (
    QWEN3_TOKENIZER_ID,
    GR00TN15Observation,
)
from sglang.multimodal_gen.runtime.utils.torch_compile import build_torch_compile_kwargs
from sglang.multimodal_gen.runtime.vla.gr00t_n15_cuda_graph import VLATensorGraphRunner

if TYPE_CHECKING:
    from sglang.multimodal_gen.configs.pipeline_configs.gr00t_n15 import (
        GR00TN15PipelineConfig,
    )


class GR00TN15PerfConfig(msgspec.Struct, frozen=True, kw_only=True):
    """Inference speedups.

    Tier 1 (on by default) keeps every output bitwise equal to the eager path:
    step invariants hoisted out of the denoise loop, host-built backbone inputs
    (no host syncs), and CUDA graphs per exact input shape (no batch padding).
    Tier 2 (off by default) changes bf16 rounding.
    """

    # Tier 1. The CUDA graphs need the hoisted (sync-free) path.
    hoist_invariants: bool = True
    backbone_cuda_graph: bool = True
    backbone_cuda_graph_max_entries: int = 2
    # Capture a backbone signature (batch, valid-token total, longest prompt) on
    # its Nth sighting; prompt-length mixes that do not repeat stay eager.
    backbone_cuda_graph_min_repeats: int = 2
    action_cuda_graph: bool = True
    # One graph per (batch, SDE step, train/eval): 3 batch sizes x (4 SDE steps + eval).
    # Each holds its static inputs, about 78 MiB at batch 32 (vl_embs dominates).
    action_cuda_graph_max_entries: int = 16
    # Tier 2.
    torch_compile: bool = False
    torch_compile_mode: str = "max-autotune-no-cudagraphs"
    fused_rms_norm: bool = False
    # One dense GEMM instead of per-sample gather + bmm when all embodiment ids match.
    uniform_embodiment_gemm: bool = False

    @classmethod
    def eager(cls) -> GR00TN15PerfConfig:
        """The pre-M4 execution path; the bitwise reference for tier 1."""
        return cls(
            hoist_invariants=False, backbone_cuda_graph=False, action_cuda_graph=False
        )

    def validate(self) -> None:
        if not self.hoist_invariants and (
            self.backbone_cuda_graph or self.action_cuda_graph
        ):
            raise ValueError("GR00T N1.5 CUDA graphs require hoist_invariants=True")
        for name in (
            "backbone_cuda_graph_max_entries",
            "action_cuda_graph_max_entries",
            "backbone_cuda_graph_min_repeats",
        ):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be non-negative")


class GR00TN15Context(msgspec.Struct, kw_only=True):
    """Per-request prefix state consumed by every denoise step."""

    vl_embs: torch.Tensor  # [B, S, backbone_dim] after vlln + VL self-attention
    state_features: torch.Tensor  # [B, 1, input_embedding_dim]
    embodiment_id: torch.Tensor  # [B] int64
    backbone_features: torch.Tensor | None = None  # [B, S, backbone_dim], pre-vlln
    # Shared embodiment id of the batch when the tier-2 dense-GEMM path applies.
    uniform_category: int | None = None


class GR00TN15SdeConfig(msgspec.Struct, frozen=True, kw_only=True):
    """RLinf train-mode exploration noise; steps not listed run the eval ODE update."""

    noise_method: str = "flow_sde"
    noise_level: float = 0.5
    sde_steps: tuple[int, ...] = ()


def _sde_key(sde: GR00TN15SdeConfig | None) -> tuple | None:
    if sde is None:
        return None
    return (sde.noise_method, float(sde.noise_level), tuple(sde.sde_steps))


class GR00TN15ActionResult(msgspec.Struct, kw_only=True):
    actions: torch.Tensor  # [B, T, action_dim] normalized, model dtype
    chains: torch.Tensor  # [B, num_steps + 1, T, action_dim]
    velocities: list[torch.Tensor]
    log_probs: torch.Tensor  # [B, num_steps, T, action_dim]
    value: torch.Tensor | None  # [B]


def timestep_bucket(
    step: int, *, num_steps: int, buckets: int, batch_size: int
) -> torch.Tensor:
    """RLinf `(idx / num_steps * buckets).to(int64)`, computed on CPU as upstream."""
    idx = torch.tensor(step).expand(batch_size)
    return ((idx / float(num_steps)) * buckets).to(torch.int64)


class FlowStepCoefficients(msgspec.Struct, frozen=True, kw_only=True):
    """x_t-independent factors of one RLinf flow step, [B, 1, 1] in the model dtype."""

    t_input: torch.Tensor
    one_minus_t: torch.Tensor
    x0_weight: torch.Tensor
    x1_weight: torch.Tensor
    std: torch.Tensor


def flow_step_coefficients(
    *,
    step: int,
    num_steps: int,
    sde: GR00TN15SdeConfig | None,
    batch: int,
    device: torch.device,
    dtype: torch.dtype,
) -> FlowStepCoefficients:
    """RLinf `sample_mean_var_val` factors; elementwise, so [B, 1, 1] here equals
    RLinf's [B, T, D] expansion bit for bit."""
    idx = torch.tensor(step).expand(batch)
    timesteps = torch.linspace(0, 1, num_steps + 1, device=device, dtype=dtype)
    t_input = timesteps[idx][:, None, None]
    delta = (timesteps[idx + 1] - timesteps[idx])[:, None, None]
    method = "eval" if sde is None or step not in sde.sde_steps else sde.noise_method
    if method == "eval":
        x0_weight = 1 - (t_input + delta)
        x1_weight = t_input + delta
        std = torch.zeros_like(t_input)
    elif method == "flow_sde":
        noise_level = torch.tensor(sde.noise_level).to(device)
        safe_t = torch.where(timesteps == 0, timesteps[1], timesteps)
        sigmas = noise_level * torch.sqrt((1 - timesteps) / safe_t)[:-1]
        sigma_i = sigmas[idx][:, None, None]
        x0_weight = (
            torch.ones_like(t_input)
            - (t_input + delta)
            - sigma_i**2 * delta / (2 * (1 - t_input))
        )
        x1_weight = t_input + delta
        std = torch.sqrt(delta) * sigma_i
    elif method == "flow_cps":
        noise_level = torch.tensor(sde.noise_level).to(device)
        cos_term = torch.cos(torch.pi * noise_level / 2).to(device)
        sin_term = torch.sin(torch.pi * noise_level / 2).to(device)
        x0_weight = (torch.ones_like(t_input) - (t_input + delta)) * cos_term
        x1_weight = t_input + delta
        std = (1 - (t_input + delta)) * sin_term
    else:
        raise ValueError(f"Unsupported GR00T N1.5 noise method {method!r}")
    return FlowStepCoefficients(
        t_input=t_input,
        one_minus_t=1 - t_input,
        x0_weight=x0_weight,
        x1_weight=x1_weight,
        std=std,
    )


def flow_step_mean(
    x_t: torch.Tensor, v_t: torch.Tensor, coeffs: FlowStepCoefficients
) -> torch.Tensor:
    """The eval branch is x0_pred*(1-(t+dt)) + x1_pred*(t+dt), not x_t + v*dt; the
    two differ in bf16 rounding."""
    x0_pred = x_t - v_t * coeffs.t_input
    x1_pred = x_t + v_t * coeffs.one_minus_t
    return x0_pred * coeffs.x0_weight + x1_pred * coeffs.x1_weight


def flow_step_mean_std(
    x_t: torch.Tensor,
    v_t: torch.Tensor,
    *,
    step: int,
    num_steps: int,
    sde: GR00TN15SdeConfig | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """RLinf `sample_mean_var_val` update in the model dtype; std is [B, T, D]."""
    coeffs = flow_step_coefficients(
        step=step,
        num_steps=num_steps,
        sde=sde,
        batch=x_t.shape[0],
        device=x_t.device,
        dtype=x_t.dtype,
    )
    return flow_step_mean(x_t, v_t, coeffs), coeffs.std.expand_as(x_t)


class StepTables(msgspec.Struct, frozen=True, kw_only=True):
    """Weight-independent per-step inputs of the denoise loop, stacked over steps."""

    timesteps: torch.Tensor  # [K, B] int64 buckets
    action_tau: torch.Tensor  # [K, B, T, input_embedding_dim], model dtype
    t_input: torch.Tensor  # [K, B, 1, 1] (and the four below)
    one_minus_t: torch.Tensor
    x0_weight: torch.Tensor
    x1_weight: torch.Tensor
    std: torch.Tensor

    def tensors(self) -> tuple[torch.Tensor, ...]:
        return tuple(getattr(self, name) for name in self.__struct_fields__)

    @classmethod
    def from_tensors(cls, tensors: tuple[torch.Tensor, ...]) -> StepTables:
        return cls(**dict(zip(cls.__struct_fields__, tensors, strict=True)))

    def step(self, k: int) -> tuple[torch.Tensor, torch.Tensor, FlowStepCoefficients]:
        return (
            self.timesteps[k],
            self.action_tau[k],
            FlowStepCoefficients(
                t_input=self.t_input[k],
                one_minus_t=self.one_minus_t[k],
                x0_weight=self.x0_weight[k],
                x1_weight=self.x1_weight[k],
                std=self.std[k],
            ),
        )


def gaussian_log_prob(
    sample: torch.Tensor, mu: torch.Tensor, sigma: torch.Tensor
) -> torch.Tensor:
    """RLinf `get_logprob_norm` (non-safe branch); sigma == 0 gives 0."""
    mask = sigma == 0
    sigma_safe = torch.where(mask, torch.ones_like(sigma), sigma)
    constant = -torch.log(sigma_safe) - 0.5 * torch.log(
        2 * torch.pi * torch.ones_like(sample)
    )
    exponent = -0.5 * torch.pow((sample - mu) / sigma_safe, 2)
    return torch.where(mask, torch.zeros_like(constant), constant + exponent)


def resolve_tokenizer_path(model_path: str | Path, explicit: str | None) -> str:
    """Explicit path or hub id, else a tokenizer copy inside the checkpoint, else
    the installed gr00t package's Eagle dir (located on disk, never imported),
    else the Qwen3 hub tokenizer, which equals Eagle's once its tokens are added."""
    if explicit:
        return explicit
    model_dir = Path(model_path)
    candidates = [model_dir / "eagle2_hg_model", model_dir / "tokenizer"]
    spec = importlib.util.find_spec("gr00t")
    if spec is not None and spec.submodule_search_locations:
        for root in spec.submodule_search_locations:
            candidates.append(Path(root) / "model" / "backbone" / "eagle2_hg_model")
    for path in candidates:
        if (path / "tokenizer_config.json").is_file():
            return str(path)
    return QWEN3_TOKENIZER_ID


VALUE_HEAD_PREFIX = "action_head.value_head."


def checkpoint_param_names_mapping(prefix: str) -> dict[str, str]:
    """Regex map from GR00T checkpoint keys to `prefix` + core parameter names.

    Same table as `map_checkpoint_key`; keys it skips (SigLIP pooling head,
    lm_head) match no pattern.
    """
    skipped = [src for src, dst in _KEY_PREFIXES if dst is None]
    mapping = {}
    for src, dst in _KEY_PREFIXES:
        if dst is None:
            continue
        nested = [re.escape(s[len(src) :]) for s in skipped if s.startswith(src)]
        guard = f"(?!{'|'.join(nested)})" if nested else ""
        mapping[rf"^{re.escape(src)}{guard}(.*)$"] = rf"{prefix}{dst}\1"
    return mapping


class GR00TN15PolicyModel(nn.Module):
    """Runtime wrapper; owns the core network and the sampling loop.

    Live parameters are `core.<name>`. `param_names_mapping` lets SGLang's
    weight-update path take GR00T checkpoint keys (what an RL actor holds).
    """

    param_names_mapping = checkpoint_param_names_mapping("core.")

    def __init__(
        self,
        core: GR00TN15CoreModel,
        *,
        model_path: str,
        device: torch.device,
        perf: GR00TN15PerfConfig | None = None,
    ):
        super().__init__()
        self.core = core
        self.cfg = core.cfg
        self.model_path = model_path
        self.device = device
        self.dtype = core.mlp1.weight.dtype
        self.perf = GR00TN15PerfConfig() if perf is None else perf
        self.perf.validate()
        configure_fast_kernels(core, fused_rms_norm=self.perf.fused_rms_norm)
        if self.perf.torch_compile:
            kwargs = build_torch_compile_kwargs(mode=self.perf.torch_compile_mode)
            for region in core.compile_regions():
                region.compile(**kwargs)
        on_cuda = device.type == "cuda"
        self._backbone_graphs = VLATensorGraphRunner(
            "GR00T N1.5 backbone",
            enabled=on_cuda and self.perf.backbone_cuda_graph,
            max_entries=self.perf.backbone_cuda_graph_max_entries,
        )
        self._action_graphs = VLATensorGraphRunner(
            "GR00T N1.5 action",
            enabled=on_cuda and self.perf.action_cuda_graph,
            max_entries=self.perf.action_cuda_graph_max_entries,
        )
        self._backbone_sightings: dict[Any, int] = {}
        # Weight-independent, so they survive weight updates.
        self._step_tables: OrderedDict[Any, StepTables] = OrderedDict()

    @classmethod
    def load(
        cls,
        local_path: str | Path,
        *,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
        value_head_path: str | Path | None = None,
        with_value_head: bool = False,
        perf: GR00TN15PerfConfig | None = None,
    ) -> GR00TN15PolicyModel:
        """Load from a local checkpoint dir (config.json + *.safetensors).

        The value head comes from `value_head_path` or the checkpoint. With
        `with_value_head` and neither source it is allocated zero-filled, for
        a trainer to push through the weight-update API.
        """
        local_path = Path(local_path)
        with open(local_path / "config.json", encoding="utf-8") as f:
            arch = GR00TN15ArchConfig.from_checkpoint_config(json.load(f))
        files = sorted(local_path.glob("*.safetensors"))
        if not files:
            raise FileNotFoundError(f"No *.safetensors under {local_path}")
        extra = [Path(value_head_path)] if value_head_path is not None else []
        has_value_weights = bool(extra) or checkpoint_has_value_head(files)
        core = build_core_model(
            arch,
            device=device,
            dtype=dtype,
            with_value_head=with_value_head or has_value_weights,
        )
        missing = load_core_weights(core, [*files, *extra], strict=False)
        if not has_value_weights:
            unloaded = [n for n in missing if n.startswith(VALUE_HEAD_PREFIX)]
            with torch.no_grad():
                for name in unloaded:
                    core.get_parameter(name).zero_()
            missing = [n for n in missing if n not in unloaded]
        if missing:
            raise ValueError(
                f"GR00T N1.5 checkpoint is missing {len(missing)} tensors: {missing[:8]}"
            )
        return cls(core, model_path=str(local_path), device=device, perf=perf)

    @classmethod
    def from_pretrained(
        cls, model_path: str, config: GR00TN15PipelineConfig
    ) -> GR00TN15PolicyModel:
        from sglang.multimodal_gen.runtime.platforms import current_platform
        from sglang.multimodal_gen.runtime.utils.hf_diffusers_utils import (
            maybe_download_model,
        )

        local_path = maybe_download_model(
            model_path,
            force_diffusers_model=False,
            allow_patterns=["*.json", "*.safetensors", "experiment_cfg/*"],
        )
        return cls.load(
            local_path,
            device=torch.device(current_platform.device_type),
            dtype=config.torch_dtype(),
            value_head_path=config.value_head_path,
            with_value_head=config.with_value_head,
            perf=config.perf_config(),
        )

    def graph_cache_info(self) -> dict[str, Any]:
        return {
            "backbone": self._backbone_graphs.cache_info(),
            "action": self._action_graphs.cache_info(),
        }

    @torch.no_grad()
    def encode_prefix(
        self, observation: GR00TN15Observation, *, use_cuda_graph: bool = True
    ) -> GR00TN15Context:
        """Backbone + VL self-attention + state encoder; inputs cast as RLinf does (fp32 -> bf16)."""
        ids = observation.input_ids
        if ((ids < 0) | (ids >= self.cfg.llm_vocab_size)).any():
            raise ValueError(f"input_ids must be in [0, {self.cfg.llm_vocab_size})")
        # The backbone scatters flattened image features in sample order.
        expected = observation.num_cameras * self.cfg.num_image_tokens
        if (
            observation.pixel_values.shape[0]
            != observation.batch_size * observation.num_cameras
            or ((ids == self.cfg.image_token_index).sum(dim=1) != expected).any()
        ):
            raise ValueError("GR00T N1.5 image token count does not match pixel_values")
        embodiment_id = observation.embodiment_id.to(self.device)
        inputs = (
            observation.pixel_values.to(self.device, dtype=self.dtype),
            observation.input_ids.to(self.device),
            observation.attention_mask.to(self.device),
            observation.state.to(self.device, dtype=self.dtype),
            embodiment_id,
        )
        if not self.perf.hoist_invariants:
            backbone, vl_embs, state_features = self._encode_prefix_eager(*inputs)
        else:
            backbone, vl_embs, state_features = self._encode_prefix_planned(
                observation, inputs, use_cuda_graph=use_cuda_graph
            )
        return GR00TN15Context(
            vl_embs=vl_embs,
            state_features=state_features,
            embodiment_id=embodiment_id,
            backbone_features=backbone,
            uniform_category=self._uniform_category(observation.embodiment_id),
        )

    def _encode_prefix_eager(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        state: torch.Tensor,
        embodiment_id: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        with set_forward_context(current_timestep=0, attn_metadata=None):
            backbone = self.core.forward_backbone(
                pixel_values=pixel_values,
                input_ids=input_ids,
                attention_mask=attention_mask,
            )
            vl_embs = self.core.process_backbone(backbone)
        return backbone, vl_embs, self.core.encode_state(state, embodiment_id)

    def _encode_prefix_planned(
        self,
        observation: GR00TN15Observation,
        inputs: tuple[torch.Tensor, ...],
        *,
        use_cuda_graph: bool,
    ) -> tuple[torch.Tensor, ...]:
        plan = self.core.backbone_plan(
            input_ids=observation.input_ids,
            attention_mask=observation.attention_mask,
            device=self.device,
            dtype=self.dtype,
        )
        unpad = plan.unpad
        max_seqlen = None if unpad is None else unpad.max_seqlen
        unpad_tensors = () if unpad is None else (unpad.indices, unpad.cu_seqlens)
        graph_inputs = (
            *inputs,
            plan.image_slots,
            plan.rope_cos,
            plan.rope_sin,
            *unpad_tensors,
        )

        def run(
            pixel_values: torch.Tensor,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor,
            state: torch.Tensor,
            embodiment_id: torch.Tensor,
            image_slots: torch.Tensor,
            rope_cos: torch.Tensor,
            rope_sin: torch.Tensor,
            *unpad_args: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            graph_plan = BackbonePlan(
                image_slots=image_slots,
                unpad=(
                    UnpadInfo(
                        indices=unpad_args[0],
                        cu_seqlens=unpad_args[1],
                        max_seqlen=max_seqlen,
                    )
                    if unpad_args
                    else None
                ),
                rope_cos=rope_cos,
                rope_sin=rope_sin,
            )
            with set_forward_context(current_timestep=0, attn_metadata=None):
                backbone = self.core.forward_backbone(
                    pixel_values=pixel_values,
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    plan=graph_plan,
                )
                vl_embs = self.core.process_backbone(backbone)
            return backbone, vl_embs, self.core.encode_state(state, embodiment_id)

        key = ("backbone", max_seqlen)
        if not (use_cuda_graph and self._backbone_graph_ready(key, graph_inputs)):
            return run(*graph_inputs)
        # Static graph outputs are overwritten by the next replay.
        outputs = self._backbone_graphs.run(run, graph_inputs, key=key)
        return tuple(t.clone() for t in outputs)

    def _backbone_graph_ready(self, key: Any, inputs: tuple[torch.Tensor, ...]) -> bool:
        if not self._backbone_graphs.enabled:
            return False
        signature = (key, tuple((tuple(t.shape), t.dtype) for t in inputs))
        if len(self._backbone_sightings) > 4096:
            self._backbone_sightings.clear()
        seen = self._backbone_sightings.get(signature, 0) + 1
        self._backbone_sightings[signature] = seen
        return seen >= self.perf.backbone_cuda_graph_min_repeats

    def _uniform_category(self, embodiment_id: torch.Tensor) -> int | None:
        if not self.perf.uniform_embodiment_gemm:
            return None
        ids = embodiment_id.cpu()
        return int(ids[0]) if bool((ids == ids[0]).all()) else None

    @torch.no_grad()
    def denoise_step(
        self, context: GR00TN15Context, x_t: torch.Tensor, timestep: torch.Tensor
    ) -> torch.Tensor:
        """Velocity at bucketed `timestep` ([B] int64); pure function of its inputs."""
        with set_forward_context(current_timestep=0, attn_metadata=None):
            return self.core.action_head.velocity(
                vl_embs=context.vl_embs,
                state_features=context.state_features,
                x_t=x_t,
                timestep=timestep,
                embodiment_id=context.embodiment_id,
            )

    def sample_noise(
        self, batch_size: int, *, generator: torch.Generator | None = None
    ) -> torch.Tensor:
        return torch.randn(
            batch_size,
            self.cfg.action_horizon,
            self.cfg.action_dim,
            generator=generator,
            device=self.device,
            dtype=self.dtype,
        )

    def step_tables(
        self, *, batch: int, num_steps: int, sde: GR00TN15SdeConfig | None
    ) -> StepTables:
        """Per-step buckets, action time embedding and flow factors, cached by shape."""
        key = (batch, num_steps, _sde_key(sde))
        tables = self._step_tables.get(key)
        if tables is not None:
            self._step_tables.move_to_end(key)
            return tables
        encoder = self.core.action_head.action_encoder
        timesteps, taus, coeffs = [], [], []
        for step in range(num_steps):
            timestep = timestep_bucket(
                step,
                num_steps=num_steps,
                buckets=self.cfg.num_timestep_buckets,
                batch_size=batch,
            ).to(self.device)
            timesteps.append(timestep)
            taus.append(
                encoder.time_embedding(
                    timestep, horizon=self.cfg.action_horizon, dtype=self.dtype
                )
            )
            coeffs.append(
                flow_step_coefficients(
                    step=step,
                    num_steps=num_steps,
                    sde=sde,
                    batch=batch,
                    device=self.device,
                    dtype=self.dtype,
                )
            )
        tables = StepTables(
            timesteps=torch.stack(timesteps),
            action_tau=torch.stack(taus),
            **{
                name: torch.stack([getattr(c, name) for c in coeffs])
                for name in FlowStepCoefficients.__struct_fields__
            },
        )
        self._step_tables[key] = tables
        if len(self._step_tables) > 16:
            self._step_tables.popitem(last=False)
        return tables

    def _sde_noise(
        self,
        *,
        batch: int,
        sde_steps: tuple[int, ...],
        step_noise: torch.Tensor | None,
        generator: torch.Generator | None,
    ) -> torch.Tensor | None:
        """[B, len(sde_steps), T, D]; drawn in step order, as the loop would draw it."""
        if not sde_steps:
            return None
        shape = (batch, self.cfg.action_horizon, self.cfg.action_dim)
        eps = [
            (
                step_noise[:, step].to(self.device, dtype=self.dtype)
                if step_noise is not None
                else torch.randn(
                    shape, generator=generator, device=self.device, dtype=self.dtype
                )
            )
            for step in sde_steps
        ]
        return torch.stack(eps, dim=1)

    @torch.no_grad()
    def sample_actions(
        self,
        context: GR00TN15Context,
        *,
        noise: torch.Tensor | None = None,
        step_noise: torch.Tensor | None = None,
        num_steps: int | None = None,
        sde: GR00TN15SdeConfig | None = None,
        generator: torch.Generator | None = None,
        compute_value: bool = False,
        use_cuda_graph: bool = True,
    ) -> GR00TN15ActionResult:
        """Integrate t: 0 -> 1. `step_noise[:, i]` feeds step i; only SDE steps use it."""
        batch = context.vl_embs.shape[0]
        num_steps = num_steps or self.cfg.num_inference_timesteps
        if noise is None:
            x_0 = self.sample_noise(batch, generator=generator)
        else:
            x_0 = noise.to(self.device, dtype=self.dtype)
        sde_steps = tuple(
            step
            for step in range(num_steps)
            if sde is not None and step in sde.sde_steps
        )
        eps = self._sde_noise(
            batch=batch, sde_steps=sde_steps, step_noise=step_noise, generator=generator
        )
        if compute_value and self.core.action_head.value_head is None:
            raise RuntimeError("GR00T N1.5 value head was not loaded")
        tables = (
            self.step_tables(batch=batch, num_steps=num_steps, sde=sde)
            if self.perf.hoist_invariants
            else None
        )

        def run(
            vl_embs: torch.Tensor,
            state_features: torch.Tensor,
            embodiment_id: torch.Tensor,
            x_t: torch.Tensor,
            *rest: torch.Tensor,
        ) -> tuple[torch.Tensor, ...]:
            step_eps = rest[0] if eps is not None else None
            table_tensors = rest[1:] if eps is not None else rest
            return self._denoise_loop(
                GR00TN15Context(
                    vl_embs=vl_embs,
                    state_features=state_features,
                    embodiment_id=embodiment_id,
                    uniform_category=context.uniform_category,
                ),
                x_t,
                eps=step_eps,
                tables=(
                    StepTables.from_tensors(table_tensors) if table_tensors else None
                ),
                num_steps=num_steps,
                sde=sde,
                sde_steps=sde_steps,
                compute_value=compute_value,
            )

        inputs = (
            context.vl_embs,
            context.state_features,
            context.embodiment_id,
            x_0,
            *(() if eps is None else (eps,)),
            *(() if tables is None else tables.tensors()),
        )
        if use_cuda_graph and tables is not None and self._action_graphs.enabled:
            key = (
                "action",
                num_steps,
                _sde_key(sde),
                compute_value,
                context.uniform_category,
            )
            # Static graph outputs are overwritten by the next replay.
            outputs = tuple(
                t.clone() for t in self._action_graphs.run(run, inputs, key=key)
            )
        else:
            outputs = run(*inputs)
        actions, chains, velocities, log_probs = outputs[:4]
        return GR00TN15ActionResult(
            actions=actions,
            chains=chains,
            velocities=list(velocities.unbind(dim=1)),
            log_probs=log_probs,
            value=outputs[4] if compute_value else None,
        )

    def _denoise_loop(
        self,
        context: GR00TN15Context,
        x_t: torch.Tensor,
        *,
        eps: torch.Tensor | None,
        tables: StepTables | None,
        num_steps: int,
        sde: GR00TN15SdeConfig | None,
        sde_steps: tuple[int, ...],
        compute_value: bool,
    ) -> tuple[torch.Tensor, ...]:
        """Device-only when `tables` is given (CUDA-graph capturable); without it
        every step rebuilds its invariants as the pre-M4 loop did."""
        head = self.core.action_head
        batch = x_t.shape[0]
        chains, velocities, log_probs = [x_t], [], []
        with set_forward_context(current_timestep=0, attn_metadata=None):
            plan = (
                None
                if tables is None
                else head.prepare_denoise(
                    context.vl_embs,
                    context.embodiment_id,
                    uniform_category=context.uniform_category,
                )
            )
            for step in range(num_steps):
                if tables is None:
                    timestep = timestep_bucket(
                        step,
                        num_steps=num_steps,
                        buckets=self.cfg.num_timestep_buckets,
                        batch_size=batch,
                    ).to(self.device)
                    tau = None
                    coeffs = flow_step_coefficients(
                        step=step,
                        num_steps=num_steps,
                        sde=sde,
                        batch=batch,
                        device=x_t.device,
                        dtype=x_t.dtype,
                    )
                else:
                    timestep, tau, coeffs = tables.step(step)
                v_t = head.velocity(
                    vl_embs=context.vl_embs,
                    state_features=context.state_features,
                    x_t=x_t,
                    timestep=timestep,
                    embodiment_id=context.embodiment_id,
                    plan=plan,
                    action_tau=tau,
                )
                mean = flow_step_mean(x_t, v_t, coeffs)
                std = coeffs.std.expand_as(x_t)
                if step in sde_steps:
                    x_t = mean + eps[:, sde_steps.index(step)] * std
                else:
                    # std is exactly zero on ODE steps; RLinf's `mean + eps * 0` equals mean.
                    x_t = mean
                log_probs.append(gaussian_log_prob(x_t, mean, std))
                chains.append(x_t)
                velocities.append(v_t)
        outputs = (
            x_t,
            torch.stack(chains, dim=1),
            torch.stack(velocities, dim=1),
            torch.stack(log_probs, dim=1),
        )
        if compute_value:
            outputs += (head.value(context.vl_embs, context.state_features),)
        return outputs


__all__ = [
    "checkpoint_param_names_mapping",
    "FlowStepCoefficients",
    "GR00TN15ActionResult",
    "GR00TN15Context",
    "GR00TN15PerfConfig",
    "GR00TN15PolicyModel",
    "GR00TN15SdeConfig",
    "StepTables",
    "flow_step_coefficients",
    "flow_step_mean",
    "flow_step_mean_std",
    "resolve_tokenizer_path",
    "timestep_bucket",
]
