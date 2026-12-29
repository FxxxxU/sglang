# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import importlib.util

import torch

from sglang.multimodal_gen.configs.pipeline_configs.gr00t_n15 import (
    GR00TN15PipelineConfig,
)
from sglang.multimodal_gen.configs.sample.gr00t_n15 import GR00TN15SamplingParams
from sglang.multimodal_gen.runtime.disaggregation.roles import RoleType
from sglang.multimodal_gen.runtime.models.vlas.gr00t_n15_policy import (
    GR00TN15PolicyModel,
    resolve_tokenizer_path,
)
from sglang.multimodal_gen.runtime.pipelines_core.composed_pipeline_base import (
    ComposedPipelineBase,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.gr00t_n15 import (
    GR00TN15DenoiseStage,
    GR00TN15PostprocessStage,
    GR00TN15PrefixStage,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.gr00t_n15_preprocess import (
    GR00TN15ActionDecoder,
    GR00TN15Preprocessor,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.vla import (
    VLAObservationPreprocessStage,
)
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)


def preprocess_device(
    config: GR00TN15PipelineConfig, policy_device: torch.device
) -> torch.device | None:
    """Policy's CUDA device when GPU preprocessing is on, else None (CPU path)."""
    if not config.enable_gpu_preprocess or policy_device.type != "cuda":
        return None
    if importlib.util.find_spec("triton") is None:
        logger.warning("GR00T N1.5 GPU preprocessing needs Triton; using the CPU path")
        return None
    return policy_device


class GR00TN15Pipeline(ComposedPipelineBase):
    pipeline_name = "GR00TN15Pipeline"
    pipeline_config_cls = GR00TN15PipelineConfig
    sampling_params_cls = GR00TN15SamplingParams
    _required_config_modules: list[str] = []

    def validate_disagg_role(self, role: RoleType) -> None:
        if role != RoleType.MONOLITHIC:
            raise ValueError("GR00TN15Pipeline supports monolithic execution only")

    def load_modules(
        self,
        server_args: ServerArgs,
        loaded_modules: dict[str, torch.nn.Module] | None = None,
    ) -> dict[str, torch.nn.Module]:
        if loaded_modules is not None:
            return loaded_modules
        return {
            "policy_model": GR00TN15PolicyModel.from_pretrained(
                self.model_path, server_args.pipeline_config
            )
        }

    def initialize_pipeline(self, server_args: ServerArgs) -> None:
        config: GR00TN15PipelineConfig = server_args.pipeline_config
        policy_model = self.get_module("policy_model")
        # Local checkpoint dir after download; holds experiment_cfg/metadata.json.
        local_path = policy_model.model_path
        self.preprocessor = GR00TN15Preprocessor(
            config.processor_config(),
            model_path=local_path,
            tokenizer_path=resolve_tokenizer_path(local_path, config.tokenizer_path),
            device=preprocess_device(config, policy_model.device),
        )
        self.decoder = GR00TN15ActionDecoder(self.preprocessor.action_stats)

    def create_pipeline_stages(self, server_args: ServerArgs):
        policy_model = self.get_module("policy_model")
        self.add_stage(
            VLAObservationPreprocessStage(self.preprocessor), "gr00t_n15_preprocess"
        )
        self.add_stage(GR00TN15PrefixStage(policy_model), "gr00t_n15_prefix")
        self.add_stage(GR00TN15DenoiseStage(policy_model), "gr00t_n15_action_denoise")
        self.add_stage(
            GR00TN15PostprocessStage(
                self.decoder, embodiment_tag=server_args.pipeline_config.embodiment_tag
            ),
            "gr00t_n15_postprocess",
        )


EntryClass = GR00TN15Pipeline
