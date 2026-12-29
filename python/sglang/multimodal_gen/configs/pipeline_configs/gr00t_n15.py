# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from sglang.multimodal_gen.configs.pipeline_configs.base import (
    ModelTaskType,
    PipelineConfig,
)
from sglang.multimodal_gen.configs.pipeline_configs.model_deployment_config import (
    ModelDeploymentConfig,
)

if TYPE_CHECKING:
    from sglang.multimodal_gen.runtime.models.vlas.gr00t_n15_policy import (
        GR00TN15PerfConfig,
    )
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.gr00t_n15_preprocess import (
        GR00TN15ProcessorConfig,
    )

_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}

# "rlinf": bitwise RLinf HF rollout numerics (pad to max_seq_len, bf16 RoPE
# inv_freq, RLinf Euler form, bf16 state round trip). "official" (Isaac-GR00T
# Gr00tPolicy numerics) is reserved and not implemented yet.
NUMERICS_PROFILES = ("rlinf",)


# Unlike repository names, local directories can be renamed freely. Resolve
# their model_type to the same registered HF ID for CLI and config discovery.
GR00T_N15_HF_IDS = ("nvidia/GR00T-N1.5-3B", "RLinf/RLinf-Gr00t-SFT-Spatial")


def is_local_gr00t_n15(model_path: str) -> bool | None:
    """Return None when no local model type is available for detection."""
    config_path = os.path.join(model_path, "config.json")
    if not os.path.isfile(config_path):
        return None
    try:
        with open(config_path, encoding="utf-8") as f:
            config = json.load(f)
    except (OSError, ValueError):
        return None
    model_type = config.get("model_type") if isinstance(config, dict) else None
    if not isinstance(model_type, str):
        return None
    return model_type == "gr00t_n1_5"


# Dataclass because PipelineConfig is one; new standalone containers use msgspec.
@dataclass
class GR00TN15PipelineConfig(PipelineConfig):
    """NVIDIA GR00T N1.5 (Eagle 2.5 + flow-matching DiT) action policies.

    Batch contract: one request carries the N observations of one env step and
    runs as exactly that batch. Outputs depend on batch composition (batch-level
    left padding, unmasked pad tokens), so requests are never merged.
    """

    task_type: ModelTaskType = ModelTaskType.VLA_ACTION
    should_use_guidance: bool = False
    enable_autocast: bool = False

    policy_family: str = "gr00t_n15"
    numerics_profile: str = "rlinf"
    embodiment_tag: str = "libero_franka"
    # RLinf rl_head_config.padding_value; pad tokens reach the unmasked action head.
    max_seq_len: int = 570
    default_num_inference_steps: int = 4
    # Model output layout ([B, action_horizon, action_dim], normalized, zero padded).
    action_horizon: int = 16
    action_dim: int = 32
    # Eagle 2.5 tokenizer dir; see resolve_tokenizer_path for the fallbacks.
    tokenizer_path: str | None = None
    # RLinf critic head weights when the checkpoint has none.
    value_head_path: str | None = None
    # Allocate the critic head even without weights (zero-filled) so an RL
    # trainer can push it through the weight-update API.
    with_value_head: bool = False
    materialize_dtype: str = "bf16"

    # Run the Eagle image chain on the policy's CUDA device (bitwise equal to
    # the CPU path); False keeps it on CPU.
    enable_gpu_preprocess: bool = True
    # Memoized token ids per distinct prompt (bitwise equal); 0 disables.
    prompt_cache_size: int = 1024

    # Tier-1 speedups, bitwise equal to eager; see GR00TN15PerfConfig.
    hoist_invariants: bool = True
    enable_backbone_cuda_graph: bool = True
    backbone_cuda_graph_max_entries: int = 2
    backbone_cuda_graph_min_repeats: int = 2
    enable_action_cuda_graph: bool = True
    # One graph per (batch, SDE step, train/eval): 3 batch sizes x (4 SDE steps + eval).
    action_cuda_graph_max_entries: int = 16
    # Tier-2 speedups: change bf16 rounding, so off for rollouts that must match
    # an HF actor bit for bit.
    enable_torch_compile: bool = False
    torch_compile_mode: str = "max-autotune-no-cudagraphs"
    enable_fused_rms_norm: bool = False
    enable_uniform_embodiment_gemm: bool = False

    def __post_init__(self) -> None:
        self._validate_gr00t_config()

    def check_pipeline_config(self) -> None:
        super().check_pipeline_config()
        self._validate_gr00t_config()

    def _validate_gr00t_config(self) -> None:
        from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.gr00t_n15_preprocess import (
            EMBODIMENT_LAYOUTS,
        )

        if self.numerics_profile not in NUMERICS_PROFILES:
            raise ValueError(
                f"GR00T N1.5 numerics_profile must be one of {NUMERICS_PROFILES}, "
                f"got {self.numerics_profile!r}"
            )
        if self.embodiment_tag not in EMBODIMENT_LAYOUTS:
            raise ValueError(
                f"No GR00T N1.5 key layout for embodiment {self.embodiment_tag!r}; "
                f"known: {sorted(EMBODIMENT_LAYOUTS)}"
            )
        if self.prompt_cache_size < 0:
            raise ValueError(
                f"prompt_cache_size must be >= 0, got {self.prompt_cache_size}"
            )
        if self.materialize_dtype not in _DTYPES:
            raise ValueError(f"materialize_dtype must be one of {sorted(_DTYPES)}")
        self.perf_config().validate()

    def perf_config(self) -> GR00TN15PerfConfig:
        from sglang.multimodal_gen.runtime.models.vlas.gr00t_n15_policy import (
            GR00TN15PerfConfig,
        )

        return GR00TN15PerfConfig(
            hoist_invariants=self.hoist_invariants,
            backbone_cuda_graph=self.enable_backbone_cuda_graph,
            backbone_cuda_graph_max_entries=self.backbone_cuda_graph_max_entries,
            backbone_cuda_graph_min_repeats=self.backbone_cuda_graph_min_repeats,
            action_cuda_graph=self.enable_action_cuda_graph,
            action_cuda_graph_max_entries=self.action_cuda_graph_max_entries,
            torch_compile=self.enable_torch_compile,
            torch_compile_mode=self.torch_compile_mode,
            fused_rms_norm=self.enable_fused_rms_norm,
            uniform_embodiment_gemm=self.enable_uniform_embodiment_gemm,
        )

    @property
    def image_keys(self) -> tuple[str, ...]:
        from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.gr00t_n15_preprocess import (
            EMBODIMENT_LAYOUTS,
        )

        return EMBODIMENT_LAYOUTS[self.embodiment_tag].video_keys

    def torch_dtype(self) -> torch.dtype:
        return _DTYPES[self.materialize_dtype]

    def processor_config(self) -> GR00TN15ProcessorConfig:
        from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.gr00t_n15_preprocess import (
            GR00TN15ProcessorConfig,
        )

        return GR00TN15ProcessorConfig(
            embodiment_tag=self.embodiment_tag,
            max_seq_len=self.max_seq_len,
            action_horizon=self.action_horizon,
            action_dim=self.action_dim,
            num_inference_steps=self.default_num_inference_steps,
            state_bf16_roundtrip=self.numerics_profile == "rlinf",
            prompt_cache_size=self.prompt_cache_size,
        )

    def supports_dynamic_batching(self) -> bool:
        return False

    def supports_disaggregation(self) -> bool:
        return False

    def estimate_request_cost(self, batch) -> float:
        return float(self.action_horizon * self.action_dim * batch.num_inference_steps)

    def get_model_deployment_config(self) -> ModelDeploymentConfig:
        return ModelDeploymentConfig()
