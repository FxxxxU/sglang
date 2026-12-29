# SPDX-License-Identifier: Apache-2.0

import math
from dataclasses import dataclass, field
from typing import Any, ClassVar

from sglang.multimodal_gen.configs.sample.action import ActionSamplingParams

ACTION_SPACES = ("normalized", "raw", "env")
NOISE_METHODS = ("flow_sde", "flow_cps")

# Model-ready inputs; when `input_ids` is present the request skips preprocessing
# and `state` is the normalized [B, 1, max_state_dim] tensor, not the raw state.
PREPROCESSED_FIELDS = (
    "pixel_values",
    "input_ids",
    "attention_mask",
    "state_mask",
    "embodiment_id",
)


def _tensor_field() -> Any:
    return field(default=None, metadata={"batch_sig_exclude": True})


@dataclass
class GR00TN15SamplingParams(ActionSamplingParams):
    """One request = the N observations of one env step, run as one batch.

    Raw path: `images` {camera: uint8 [N, H, W, 3]}, `prompt` (N task strings),
    `state` raw [N, D]. Pre-processed path: PREPROCESSED_FIELDS plus `state`.
    """

    tensor_fields: ClassVar[tuple[str, ...]] = ("step_noise", *PREPROCESSED_FIELDS)
    request_fields: ClassVar[tuple[str, ...]] = (
        *tensor_fields,
        "noise_seed",
        "embodiment_tag",
        "action_space",
        "action_chunk",
        "noise_method",
        "noise_level",
        "sde_steps",
        "return_chains",
        "return_log_probs",
        "return_value",
        "return_model_inputs",
        "return_pixel_values",
    )

    num_inference_steps: int = 4
    action_horizon: int = 16
    action_dim: int = 32
    output_format: str = "list"
    return_timing: bool = True
    # False runs this request eagerly even when the server captures CUDA graphs.
    enable_cuda_graph: bool = True

    # "normalized": model output [N, horizon, action_dim]; "raw": unnormalized
    # robot action [N, horizon, D]; "env": raw plus the embodiment's env conversion.
    action_space: str = "raw"
    # Leading horizon steps to return; None returns the full horizon.
    action_chunk: int | None = None
    # Must match the served embodiment when given; per-request switching is unsupported.
    embodiment_tag: str | None = None

    images: dict[str, Any] | None = _tensor_field()
    state: Any = _tensor_field()
    noise: Any = _tensor_field()  # [N, horizon, action_dim] x_0
    step_noise: Any = _tensor_field()  # [N, num_steps, horizon, action_dim], SDE only
    # Seeds server-side noise when `noise`/`step_noise` are absent; None draws
    # fresh noise from the global RNG on every request.
    noise_seed: int | None = None
    pixel_values: Any = _tensor_field()
    input_ids: Any = _tensor_field()
    attention_mask: Any = _tensor_field()
    state_mask: Any = _tensor_field()
    embodiment_id: Any = _tensor_field()
    observation: dict[str, Any] | None = _tensor_field()

    # RL exploration: listed steps use the SDE update, the rest the ODE update.
    noise_method: str = "flow_sde"
    noise_level: float = 0.5
    sde_steps: list[int] | None = None
    return_chains: bool = False
    return_log_probs: bool = False
    return_value: bool = False
    # Per input, the preprocessed tensors (PREPROCESSED_FIELDS + normalized
    # `state`) the model ran on; posting them back replays the same sample.
    return_model_inputs: bool = False
    # False drops `pixel_values` from the model inputs and returns
    # `pixel_fingerprint` instead, for clients that rebuild the pixels themselves.
    return_pixel_values: bool = True

    def build_request_extra(self) -> dict[str, Any]:
        extra = super().build_request_extra()
        observation = dict(self.observation or {})
        # Keep the caller's noise schedule even when a warmup copy runs fewer steps.
        observation["num_inference_steps"] = self.num_inference_steps
        for name in (
            "images",
            "state",
            "noise",
            "step_noise",
            *PREPROCESSED_FIELDS,
        ):
            value = getattr(self, name)
            if value is not None:
                observation[name] = value
        if self.prompt is not None:
            observation["prompt"] = self.prompt
        extra["vla"] = {
            "observation": observation,
            "options": {
                "output_format": self.output_format,
                "return_timing": self.return_timing,
                "enable_cuda_graph": self.enable_cuda_graph,
                "action_space": self.action_space,
                "action_chunk": self.action_chunk,
                "embodiment_tag": self.embodiment_tag,
                "noise_seed": self.noise_seed,
                "sde": (
                    None
                    if not self.sde_steps
                    else {
                        "noise_method": self.noise_method,
                        "noise_level": float(self.noise_level),
                        "sde_steps": tuple(self.sde_steps),
                    }
                ),
                "return_chains": self.return_chains,
                "return_log_probs": self.return_log_probs,
                "return_value": self.return_value,
                "return_model_inputs": self.return_model_inputs,
                "return_pixel_values": self.return_pixel_values,
            },
        }
        return extra

    def _validate(self):
        super()._validate()
        if self.output_format not in ("list", "numpy"):
            raise ValueError("output_format must be 'list' or 'numpy'")
        if self.action_space not in ACTION_SPACES:
            raise ValueError(f"action_space must be one of {ACTION_SPACES}")
        if self.action_chunk is not None and (
            isinstance(self.action_chunk, bool)
            or not isinstance(self.action_chunk, int)
            or not 0 < self.action_chunk <= self.action_horizon
        ):
            raise ValueError(
                f"action_chunk must be an int in [1, {self.action_horizon}], "
                f"got {self.action_chunk!r}"
            )
        if self.noise_seed is not None and (
            isinstance(self.noise_seed, bool)
            or not isinstance(self.noise_seed, int)
            or self.noise_seed < 0
        ):
            raise ValueError(
                f"noise_seed must be a non-negative int, got {self.noise_seed!r}"
            )
        if self.noise_method not in NOISE_METHODS:
            raise ValueError(f"noise_method must be one of {NOISE_METHODS}")
        if (
            isinstance(self.noise_level, bool)
            or not isinstance(self.noise_level, (float, int))
            or not math.isfinite(self.noise_level)
            or self.noise_level < 0
        ):
            raise ValueError("noise_level must be a finite non-negative number")
        # flow_cps scales the standard deviation by sin(pi * noise_level / 2).
        if self.noise_method == "flow_cps" and self.noise_level >= 2:
            raise ValueError("flow_cps requires noise_level in [0, 2)")
        if self.sde_steps is not None and (
            not isinstance(self.sde_steps, (list, tuple))
            or any(
                isinstance(step, bool)
                or not isinstance(step, int)
                or not 0 <= step < self.num_inference_steps
                for step in self.sde_steps
            )
        ):
            raise ValueError(
                f"sde_steps must be integers in [0, {self.num_inference_steps}), "
                f"got {self.sde_steps!r}"
            )

    def _adjust(self, server_args):
        super()._adjust(server_args)
        self._validate_with_pipeline_config(server_args.pipeline_config)

    def _validate_with_pipeline_config(self, pipeline_config):
        super()._validate_with_pipeline_config(pipeline_config)
        if (self.action_horizon, self.action_dim) != (
            pipeline_config.action_horizon,
            pipeline_config.action_dim,
        ):
            raise ValueError(
                "GR00T N1.5 action_horizon/action_dim are fixed by the checkpoint: "
                f"{pipeline_config.action_horizon}x{pipeline_config.action_dim}"
            )
        if self.embodiment_tag not in (None, pipeline_config.embodiment_tag):
            raise ValueError(
                f"Server is serving embodiment {pipeline_config.embodiment_tag!r}, "
                f"request asked for {self.embodiment_tag!r}"
            )

    def _set_output_file_name(self):
        if self.output_file_name is None:
            self.output_file_name = "gr00t_n15_action"
        super()._set_output_file_name()
