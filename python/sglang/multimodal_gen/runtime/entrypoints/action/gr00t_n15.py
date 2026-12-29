# SPDX-License-Identifier: Apache-2.0
"""GR00T N1.5 request and response fields for the generic action endpoint."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import msgspec
import numpy as np

from sglang.multimodal_gen.configs.sample.gr00t_n15 import (
    ACTION_SPACES,
    PREPROCESSED_FIELDS,
    GR00TN15SamplingParams,
)
from sglang.multimodal_gen.runtime.server_args import ServerArgs


def gr00t_n15_action_metadata(server_args: ServerArgs) -> dict[str, Any]:
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.gr00t_n15 import (
        ENV_ACTION_CONVERTERS,
    )
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.gr00t_n15_preprocess import (
        EMBODIMENT_LAYOUTS,
        EMBODIMENT_TAG_TO_ID,
    )

    config = server_args.pipeline_config
    layout = EMBODIMENT_LAYOUTS[config.embodiment_tag]
    return {
        "object": "action.metadata",
        "model": server_args.served_model_name,
        "model_path": server_args.model_path,
        "policy_family": config.policy_family,
        "input": {
            "image_keys": list(layout.video_keys),
            "image_dtype": "uint8",
            "state_keys": list(layout.state_keys),
            "embodiment_tag": config.embodiment_tag,
            "embodiment_id": EMBODIMENT_TAG_TO_ID[config.embodiment_tag],
            "max_seq_len": config.max_seq_len,
            "preprocessed_fields": ["state", *PREPROCESSED_FIELDS],
        },
        "output": {
            "action_type": "continuous",
            "action_horizon": config.action_horizon,
            "action_dim": config.action_dim,
            "action_keys": list(layout.action_keys),
            "action_spaces": [
                space
                for space in ACTION_SPACES
                if space != "env" or config.embodiment_tag in ENV_ACTION_CONVERTERS
            ],
            "dtype": "float32",
        },
        "runtime": {
            "materialize_dtype": config.materialize_dtype,
            "numerics_profile": config.numerics_profile,
            "perf": msgspec.to_builtins(config.perf_config()),
            "gpu_preprocess": config.enable_gpu_preprocess,
            "prompt_cache_size": config.prompt_cache_size,
            "parallelism": {"num_gpus": server_args.num_gpus},
        },
        "defaults": {
            "num_inference_steps": config.default_num_inference_steps,
            "action_space": "raw",
            "prefix_cache": False,
            "cuda_graph": config.enable_backbone_cuda_graph
            or config.enable_action_cuda_graph,
        },
        "capabilities": {
            # One request = one batch of N observations, never merged with others.
            "batch_inputs": True,
            "cross_request_batching": False,
            "multiple_candidates": False,
            "realtime_websocket": True,
            "openpi_websocket": False,
            "sde_sampling": True,
        },
    }


def request_fields(
    payload: dict[str, Any],
    observation: dict[str, Any],
    decode_tensor: Callable[[dict[str, Any]], Any],
) -> dict[str, Any]:
    """Only decode the selected source of each whitelisted GR00T field."""
    parameters = payload.get("parameters") or {}
    sampling_kwargs = {}
    for name in GR00TN15SamplingParams.request_fields:
        if name in parameters:
            value = parameters[name]
        elif name in GR00TN15SamplingParams.tensor_fields:
            value = (payload.get("input") or {}).get(name, observation.get(name))
            if value is None:
                value = observation.get(f"observation.{name}")
        else:
            value = observation.get(name)
        if value is not None:
            if name in GR00TN15SamplingParams.tensor_fields and isinstance(value, dict):
                value = decode_tensor(value)
            sampling_kwargs[name] = value
    return sampling_kwargs


def _to_builtin(value: Any) -> Any:
    """Recursively convert numpy values (also inside dicts/lists) for JSON."""
    if isinstance(value, (np.ndarray, np.generic)):
        return value.tolist()
    if isinstance(value, dict):
        return {key: _to_builtin(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_builtin(item) for item in value]
    return value


def add_rollout_fields(
    data: list[dict[str, Any]], extras: dict[str, Any], preserve_numpy: bool
) -> None:
    """Attach each observation's PPO tensors to its action in input order."""
    for name, values in extras.items():
        for index, record in enumerate(data):
            value = values[index]
            record[name] = value if preserve_numpy else _to_builtin(value)
