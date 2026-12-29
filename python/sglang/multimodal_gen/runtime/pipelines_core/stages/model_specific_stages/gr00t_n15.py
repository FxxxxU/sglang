# SPDX-License-Identifier: Apache-2.0
"""GR00T N1.5 prefix / denoise / postprocess stages.

Observation preprocessing reuses `VLAObservationPreprocessStage`. The request's
N observations stay one batch end to end; there is no grouping across requests.
"""

from __future__ import annotations

import functools
import time
from typing import Any, Callable

import msgspec
import numpy as np
import torch

from sglang.multimodal_gen.runtime.disaggregation.roles import RoleType
from sglang.multimodal_gen.runtime.models.vlas.gr00t_n15_policy import (
    GR00TN15ActionResult,
    GR00TN15PolicyModel,
    GR00TN15SdeConfig,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import (
    OutputBatch,
    Req,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.base import PipelineStage
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.gr00t_n15_preprocess import (
    GR00TN15ActionDecoder,
    GR00TN15Observation,
    libero_env_action,
    pixel_fingerprint,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.vla import (
    synchronize_vla_action_tensor,
    vla_options,
    vla_state,
    vla_timings,
)
from sglang.multimodal_gen.runtime.server_args import ServerArgs

# Embodiment -> env action conversion applied for action_space="env".
ENV_ACTION_CONVERTERS: dict[str, Callable[..., np.ndarray]] = {
    "libero_franka": libero_env_action,
}


def _cuda_graph_enabled(batch: Req) -> bool:
    return bool(vla_options(batch).get("enable_cuda_graph", True))


@functools.cache
def _copy_stream(device: torch.device) -> torch.cuda.Stream:
    return torch.cuda.Stream(device=device)


class HostCopy(msgspec.Struct, frozen=True):
    """A device -> pinned host copy running on a side stream."""

    tensor: torch.Tensor
    done: torch.cuda.Event

    def wait(self) -> torch.Tensor:
        self.done.synchronize()
        return self.tensor


def start_host_copy(tensor: torch.Tensor) -> HostCopy | torch.Tensor:
    """Start copying a CUDA tensor to pinned memory, overlapped with later work."""
    if tensor.device.type != "cuda":
        return tensor
    host = torch.empty(tensor.shape, dtype=tensor.dtype, pin_memory=True)
    stream = _copy_stream(tensor.device)
    stream.wait_stream(torch.cuda.current_stream(tensor.device))
    with torch.cuda.stream(stream):
        # Keeps the allocator from handing the source to main-stream work early.
        tensor.record_stream(stream)
        host.copy_(tensor, non_blocking=True)
        done = torch.cuda.Event()
        done.record(stream)
    return HostCopy(tensor=host, done=done)


class GR00TN15PrefixStage(PipelineStage):
    def __init__(self, policy_model: GR00TN15PolicyModel):
        super().__init__()
        self.policy_model = policy_model

    @property
    def role_affinity(self) -> RoleType:
        return RoleType.ENCODER

    def forward(self, batch: Req, server_args: ServerArgs) -> Req:
        start = time.perf_counter()
        state = vla_state(batch)
        options = vla_options(batch)
        observation = state["observation_batch"]
        if options.get("return_model_inputs"):
            if options.get("return_pixel_values", True):
                # Device-preprocessed pixels go back to the client; copy them while
                # the model runs instead of in postprocess.
                state["host_pixel_values"] = start_host_copy(observation.pixel_values)
            else:
                state["pixel_fingerprint"] = pixel_fingerprint(
                    observation.pixel_values, observation.batch_size
                )
        state["prefix_context"] = self.policy_model.encode_prefix(
            observation, use_cuda_graph=_cuda_graph_enabled(batch)
        )
        state["cache"] = {"hit": False, "scope": "request", "mode": "disabled"}
        vla_timings(batch)["prefix_ms"] = (time.perf_counter() - start) * 1000
        return batch


class GR00TN15DenoiseStage(PipelineStage):
    # RL rollout contract: SDE steps, chains, per-element log-probs, value and
    # model inputs per request, and an updatable `policy_model` module.
    supports_action_rollout = True

    def __init__(self, policy_model: GR00TN15PolicyModel):
        super().__init__()
        self.policy_model = policy_model

    @property
    def role_affinity(self) -> RoleType:
        return RoleType.DENOISER

    def forward(self, batch: Req, server_args: ServerArgs) -> Req:
        start = time.perf_counter()
        state = vla_state(batch)
        options = vla_options(batch)
        observation = state["observation_batch"]
        sde = options.get("sde")
        compute_value = bool(options.get("return_value"))
        if compute_value and self.policy_model.core.action_head.value_head is None:
            raise ValueError(
                "return_value needs a value head; set value_head_path in the "
                "pipeline config"
            )
        generator = None
        if options.get("noise_seed") is not None:
            generator = torch.Generator(device=self.policy_model.device).manual_seed(
                options["noise_seed"]
            )
        result = self.policy_model.sample_actions(
            state["prefix_context"],
            noise=observation.noise,
            step_noise=observation.step_noise,
            num_steps=batch.num_inference_steps,
            sde=GR00TN15SdeConfig(**sde) if sde else None,
            generator=generator,
            compute_value=compute_value,
            use_cuda_graph=_cuda_graph_enabled(batch),
        )
        synchronize_vla_action_tensor(result.actions)
        state["action_result"] = result
        vla_timings(batch)["action_denoise_ms"] = (time.perf_counter() - start) * 1000
        return batch


def _to_output(array: torch.Tensor | np.ndarray, output_format: str) -> Any:
    if isinstance(array, torch.Tensor):
        array = array.detach().float().cpu().numpy()
    array = np.ascontiguousarray(array, dtype=np.float32)
    return array if output_format == "numpy" else array.tolist()


def model_inputs_per_input(
    observation: GR00TN15Observation,
    output_format: str,
    *,
    host_pixel_values: HostCopy | torch.Tensor | None = None,
    pixel_fingerprint: torch.Tensor | None = None,
) -> list[dict[str, Any]]:
    """Per input, the preprocessed tensors in their dtype; images are [cameras, 3, H, W].

    With `pixel_fingerprint` ([B, 2] int64) it replaces `pixel_values`.
    """
    batch = observation.batch_size
    if pixel_fingerprint is not None:
        fields = {"pixel_fingerprint": pixel_fingerprint}
    else:
        pixels = observation.pixel_values
        if isinstance(host_pixel_values, HostCopy):
            pixels = host_pixel_values.wait()
        elif host_pixel_values is not None:
            pixels = host_pixel_values
        fields = {
            "pixel_values": pixels.reshape(
                batch, observation.num_cameras, *pixels.shape[1:]
            )
        }
    fields |= {
        "input_ids": observation.input_ids,
        "attention_mask": observation.attention_mask,
        "state": observation.state,
        "state_mask": observation.state_mask,
        "embodiment_id": observation.embodiment_id,
    }
    arrays = {
        name: np.ascontiguousarray(value.detach().cpu().numpy())
        for name, value in fields.items()
    }
    return [
        {
            name: (array[i] if output_format == "numpy" else array[i].tolist())
            for name, array in arrays.items()
        }
        for i in range(batch)
    ]


class GR00TN15PostprocessStage(PipelineStage):
    def __init__(self, decoder: GR00TN15ActionDecoder, *, embodiment_tag: str):
        super().__init__()
        self.decoder = decoder
        self.embodiment_tag = embodiment_tag

    @property
    def role_affinity(self) -> RoleType:
        return RoleType.DENOISER

    def decode_actions(
        self, normalized: torch.Tensor, *, action_space: str, chunk: int
    ) -> torch.Tensor | np.ndarray:
        """[N, horizon, action_dim] normalized -> [N, chunk, D] in `action_space`."""
        if action_space == "normalized":
            return normalized[:, :chunk].float()
        raw = self.decoder.concat(self.decoder.decode(normalized))
        if action_space == "raw":
            return raw[:, :chunk]
        converter = ENV_ACTION_CONVERTERS.get(self.embodiment_tag)
        if converter is None:
            raise ValueError(
                f"action_space='env' has no converter for {self.embodiment_tag!r}"
            )
        return converter(raw, chunk_size=chunk)

    def forward(self, batch: Req, server_args: ServerArgs) -> OutputBatch:
        start = time.perf_counter()
        options = vla_options(batch)
        state = vla_state(batch)
        result: GR00TN15ActionResult = state["action_result"]
        output_format = str(options.get("output_format") or "list")
        action_space = str(options.get("action_space") or "raw")
        chunk = options.get("action_chunk") or result.actions.shape[1]
        actions = self.decode_actions(
            result.actions, action_space=action_space, chunk=chunk
        )
        extras = {}
        if options.get("return_chains"):
            extras["chains"] = _to_output(result.chains, output_format)
        if options.get("return_log_probs"):
            extras["log_probs"] = _to_output(result.log_probs, output_format)
        if options.get("return_value"):
            extras["value"] = _to_output(result.value, output_format)
        if options.get("return_model_inputs"):
            extras["model_inputs"] = model_inputs_per_input(
                state["observation_batch"],
                output_format,
                host_pixel_values=state.get("host_pixel_values"),
                pixel_fingerprint=state.get("pixel_fingerprint"),
            )
        payload = {
            "request_id": batch.request_id,
            "actions": _to_output(actions, output_format),
            "parameters": {
                "num_inference_steps": batch.num_inference_steps,
                "action_space": action_space,
                "action_chunk": chunk,
            },
        }
        if extras:
            payload["extras"] = extras
        if options.get("return_timing", True):
            timings = dict(vla_timings(batch))
            timings["postprocess_ms"] = (time.perf_counter() - start) * 1000
            payload["timings"] = timings
        if not batch.is_warmup:
            payload["cache"] = state["cache"]
        return OutputBatch(output=[payload], metrics=batch.metrics)
