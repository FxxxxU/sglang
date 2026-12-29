# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Copyright 2025 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
# Pre/post-processing adapted from NVIDIA Isaac-GR00T (gr00t/model/transforms.py,
# gr00t/data/transform/{video,state_action}.py, Apache-2.0) and RLinf's GR00T
# observation/action conversion (rlinf/models/embodiment/gr00t, Apache-2.0).
"""Server-side GR00T N1.5 observation processing and action decoding.

Raw path: uint8 camera frames, task string and raw state in; Eagle pixels,
chat-template tokens padded to a fixed length, and min-max normalized state
out. Pre-processed path: the request already carries model inputs.

Depends on torch, torchvision, numpy and a transformers tokenizer only.
"""

from __future__ import annotations

import json
from collections import OrderedDict
from pathlib import Path
from typing import Any, Sequence

import msgspec
import numpy as np
import torch
import torchvision.transforms.functional as TVF

from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)

# Eagle 2.5 processor constants (processor_config.json / config.json).
IMG_CONTEXT_TOKEN = "<IMG_CONTEXT>"
IMG_START_TOKEN = "<img>"
IMG_END_TOKEN = "</img>"
SYSTEM_PROMPT = "You are a helpful assistant."
# Eagle 2.5 tokenizer = Qwen3 tokenizer + these tokens at ids 151669..151679, in order.
QWEN3_TOKENIZER_ID = "Qwen/Qwen3-1.7B"
EAGLE_EXTRA_TOKENS = (
    "<IMG_CONTEXT>",
    "<img>",
    "</img>",
    "<box>",
    "</box>",
    "<quad>",
    "</quad>",
    "<ref>",
    "</ref>",
    "<interval>",
    "</interval>",
)
IMG_CONTEXT_TOKEN_ID = 151669
PAD_TOKEN_ID = 151643

# Projector index per embodiment tag, as RLinf N1.5 checkpoints were trained.
EMBODIMENT_TAG_TO_ID: dict[str, int] = {
    "new_embodiment": 31,
    "libero_franka": 31,
    "isaaclab_franka": 31,
    "maniskill_widowx": 30,
    "libero_panda": 2,
    "robocasa_panda_omron": 13,
    "oxe_droid": 17,
    "agibot_genie1": 26,
    "gr1": 24,
}


class EmbodimentLayout(msgspec.Struct, frozen=True):
    """Concat order and normalization of one embodiment's state/action keys.

    Not stored in the checkpoint (metadata.json keys are alphabetical); this is
    the training data config's `state_concat_order` / `action_concat_order`.
    """

    video_keys: tuple[str, ...]
    state_keys: tuple[str, ...]
    action_keys: tuple[str, ...]
    state_modes: tuple[str, ...]
    action_modes: tuple[str, ...]


_FRANKA_STATE = ("x", "y", "z", "roll", "pitch", "yaw", "gripper")
_FRANKA_LAYOUT = EmbodimentLayout(
    video_keys=("image", "wrist_image"),
    state_keys=_FRANKA_STATE,
    action_keys=_FRANKA_STATE,
    state_modes=("min_max",) * 7,
    action_modes=("min_max",) * 7,
)

# RLinf LiberoFrankaDataConfig (default action_norm="min_max").
EMBODIMENT_LAYOUTS: dict[str, EmbodimentLayout] = {
    "libero_franka": _FRANKA_LAYOUT,
    "isaaclab_franka": _FRANKA_LAYOUT,
}


class GR00TN15ProcessorConfig(msgspec.Struct, frozen=True, kw_only=True):
    embodiment_tag: str = "libero_franka"
    # RLinf rl_head_config.padding_value: tokens are right-padded to this length.
    max_seq_len: int = 570
    crop_scale: float = 0.95
    image_size: int = 224
    tokens_per_image: int = 256
    max_state_dim: int = 64
    action_horizon: int = 16
    action_dim: int = 32
    num_inference_steps: int = 4
    # RLinf rounds env state through bf16 before normalizing to match training.
    state_bf16_roundtrip: bool = True
    # Token ids per distinct prompt, LRU; 0 tokenizes every request.
    prompt_cache_size: int = 1024


class GR00TN15Observation(msgspec.Struct, frozen=True, kw_only=True):
    """Model-ready batch. pixel_values are sample-major: [B * num_cameras, 3, H, W]."""

    prompt: list[str]
    pixel_values: torch.Tensor
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    state: torch.Tensor
    state_mask: torch.Tensor
    embodiment_id: torch.Tensor
    noise: torch.Tensor | None
    step_noise: torch.Tensor | None
    batch_size: int
    num_cameras: int


class NormalizationStats(msgspec.Struct, frozen=True):
    """Per-key statistics (float32 tensors) for one modality."""

    keys: tuple[str, ...]
    dims: tuple[int, ...]
    modes: tuple[str, ...]
    stats: dict[str, dict[str, torch.Tensor]]


def _modality_stats(
    metadata: dict, modality: str, keys: Sequence[str], modes: Sequence[str]
) -> NormalizationStats:
    shapes = metadata["modalities"][modality]
    stats = metadata["statistics"][modality]
    return NormalizationStats(
        keys=tuple(keys),
        dims=tuple(int(shapes[key]["shape"][0]) for key in keys),
        modes=tuple(modes),
        stats={
            key: {name: torch.tensor(value) for name, value in stats[key].items()}
            for key in keys
        },
    )


def load_embodiment_stats(
    model_path: str | Path, embodiment_tag: str
) -> tuple[EmbodimentLayout, NormalizationStats, NormalizationStats]:
    """Read `experiment_cfg/metadata.json` for `embodiment_tag`."""
    if embodiment_tag not in EMBODIMENT_LAYOUTS:
        raise ValueError(
            f"No GR00T N1.5 key layout for embodiment {embodiment_tag!r}; "
            f"known: {sorted(EMBODIMENT_LAYOUTS)}"
        )
    path = Path(model_path) / "experiment_cfg" / "metadata.json"
    with open(path, encoding="utf-8") as f:
        payload = json.load(f)
    if embodiment_tag not in payload:
        raise ValueError(f"{path} has no entry for embodiment {embodiment_tag!r}")
    metadata = payload[embodiment_tag]
    layout = EMBODIMENT_LAYOUTS[embodiment_tag]
    return (
        layout,
        _modality_stats(metadata, "state", layout.state_keys, layout.state_modes),
        _modality_stats(metadata, "action", layout.action_keys, layout.action_modes),
    )


def normalize(
    x: torch.Tensor, mode: str, stats: dict[str, torch.Tensor]
) -> torch.Tensor:
    """gr00t `Normalizer.forward`, same op order and dtype handling."""
    if mode == "min_max":
        low, high = stats["min"].to(x.dtype), stats["max"].to(x.dtype)
        mask = low != high
        out = torch.zeros_like(x)
        out[..., mask] = (x[..., mask] - low[..., mask]) / (
            high[..., mask] - low[..., mask]
        )
        out[..., mask] = 2 * out[..., mask] - 1
        return out
    if mode == "q99":
        low, high = stats["q01"].to(x.dtype), stats["q99"].to(x.dtype)
        mask = low != high
        out = torch.zeros_like(x)
        out[..., mask] = (x[..., mask] - low[..., mask]) / (
            high[..., mask] - low[..., mask]
        )
        out[..., mask] = 2 * out[..., mask] - 1
        out[..., ~mask] = x[..., ~mask]
        return torch.clamp(out, -1, 1)
    if mode == "mean_std":
        mean, std = stats["mean"].to(x.dtype), stats["std"].to(x.dtype)
        mask = std != 0
        out = torch.zeros_like(x)
        out[..., mask] = (x[..., mask] - mean[..., mask]) / std[..., mask]
        out[..., ~mask] = x[..., ~mask]
        return out
    if mode == "binary":
        return (x > 0.5).to(x.dtype)
    raise ValueError(f"Unsupported normalization mode {mode!r}")


def unnormalize(
    x: torch.Tensor, mode: str, stats: dict[str, torch.Tensor]
) -> torch.Tensor:
    """gr00t `Normalizer.inverse`."""
    if mode == "min_max":
        low, high = stats["min"].to(x.dtype), stats["max"].to(x.dtype)
        return (x + 1) / 2 * (high - low) + low
    if mode == "q99":
        low, high = stats["q01"].to(x.dtype), stats["q99"].to(x.dtype)
        return (x + 1) / 2 * (high - low) + low
    if mode == "mean_std":
        return x * stats["std"].to(x.dtype) + stats["mean"].to(x.dtype)
    if mode == "binary":
        return (x > 0.5).to(x.dtype)
    raise ValueError(f"Unsupported normalization mode {mode!r}")


def eagle_frames(
    frames: torch.Tensor, *, crop_scale: float, image_size: int
) -> torch.Tensor:
    """[N, 3, H, W] uint8 -> [N, 3, S, S] uint8 via gr00t eval video legs.

    VideoToTensor (/255 fp32), VideoCrop eval (center crop at int(H*scale)),
    VideoResize (bilinear, antialias), VideoToNumpy ((x*255).to(uint8), which
    truncates). This host path is what RLinf rollouts run: its device
    transform is skipped because the composed transform stays in training
    mode. The CUDA resize kernel differs by 1 LSB; `eagle_frames_cuda` in
    `gr00t_n15_preprocess_gpu` is the bitwise device equivalent.
    """
    _, _, height, width = frames.shape
    flat = frames.cpu().to(torch.float32) / 255.0
    if crop_scale < 1.0:
        flat = TVF.center_crop(
            flat, [int(height * crop_scale), int(width * crop_scale)]
        )
    flat = TVF.resize(
        flat,
        [image_size, image_size],
        interpolation=TVF.InterpolationMode.BILINEAR,
        antialias=True,
    )
    return (flat * 255).to(torch.uint8)


def eagle_pixel_values(frames_uint8: torch.Tensor) -> torch.Tensor:
    """Eagle processor's fused rescale+normalize: (x - 127.5) / 127.5 in fp32."""
    return (frames_uint8.to(torch.float32) - 127.5) / 127.5


# Weights i % FINGERPRINT_PERIOD + 1 keep |sum(bits * w)| < 2**63 for up to 2**20
# values per sample. RLinf's GR00T SGLang adapter computes the same function.
FINGERPRINT_PERIOD = 4093
_FINGERPRINT_MAX_VALUES = 1 << 20


def pixel_fingerprint(pixel_values: torch.Tensor, batch_size: int) -> torch.Tensor:
    """Per-sample [sum(bits), sum(bits * w)] of fp32 pixels, int64 [batch_size, 2].

    `bits` is the int32 view of each value and w_i = i % FINGERPRINT_PERIOD + 1 over
    the sample's flattened values. Integer sums are exact, so the result is the
    same on any device; a change of any single value changes the first sum.
    """
    if pixel_values.dtype != torch.float32:
        raise ValueError(f"Fingerprint needs fp32 pixels, got {pixel_values.dtype}")
    bits = pixel_values.reshape(batch_size, -1).view(torch.int32).to(torch.int64)
    count = bits.shape[1]
    if count > _FINGERPRINT_MAX_VALUES:
        raise ValueError(
            f"Fingerprint supports up to {_FINGERPRINT_MAX_VALUES} values per sample, "
            f"got {count}"
        )
    weights = torch.arange(count, device=bits.device) % FINGERPRINT_PERIOD + 1
    return torch.stack([bits.sum(dim=1), (bits * weights).sum(dim=1)], dim=1)


def build_prompt(task: str, *, num_images: int, tokens_per_image: int) -> str:
    """Eagle qwen3-chat template with `<image-k>` expanded by the Eagle processor."""
    images = "".join(
        f"<image {idx + 1}>{IMG_START_TOKEN}{IMG_CONTEXT_TOKEN * tokens_per_image}{IMG_END_TOKEN}"
        for idx in range(num_images)
    )
    return (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{images}{task}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def load_eagle_tokenizer(path_or_id: str | Path):
    """Eagle 2.5 tokenizer from an Eagle dir or a plain Qwen3 tokenizer (tokens added)."""
    from transformers import AutoTokenizer

    # A stock Qwen2Tokenizer; the Eagle dir's auto_map remote code is never needed.
    tokenizer = AutoTokenizer.from_pretrained(str(path_or_id), trust_remote_code=False)
    vocab = tokenizer.get_vocab()
    missing = [tok for tok in EAGLE_EXTRA_TOKENS if tok not in vocab]
    if missing:
        tokenizer.add_tokens(missing, special_tokens=True)
    ids = tokenizer.convert_tokens_to_ids(list(EAGLE_EXTRA_TOKENS))
    expected = list(
        range(IMG_CONTEXT_TOKEN_ID, IMG_CONTEXT_TOKEN_ID + len(EAGLE_EXTRA_TOKENS))
    )
    if ids != expected or tokenizer.pad_token_id != PAD_TOKEN_ID:
        raise ValueError(
            f"{path_or_id} is not an Eagle 2.5 / Qwen3 tokenizer: extra token ids {ids}, "
            f"pad id {tokenizer.pad_token_id}"
        )
    tokenizer.padding_side = "left"
    return tokenizer


def _as_frames(value: Any, batch_size: int) -> torch.Tensor:
    """Camera frames as contiguous [B, 3, H, W] uint8; accepts HWC/CHW, batched or not."""
    return _frames_view(value, batch_size).contiguous()


def _frames_view(value: Any, batch_size: int) -> torch.Tensor:
    """Camera frames as a [B, 3, H, W] uint8 view of the request array (no copy)."""
    tensor = torch.as_tensor(
        np.asarray(value) if not isinstance(value, torch.Tensor) else value
    )
    if tensor.dtype != torch.uint8:
        raise ValueError(f"GR00T N1.5 expects uint8 frames, got {tensor.dtype}")
    if tensor.ndim == 3:
        tensor = tensor.unsqueeze(0)
    if tensor.ndim != 4 or tensor.shape[0] != batch_size:
        raise ValueError(
            f"Expected {batch_size} frames per camera, got shape {tuple(tensor.shape)}"
        )
    if tensor.shape[-1] == 3:
        tensor = tensor.permute(0, 3, 1, 2)
    elif tensor.shape[1] != 3:
        raise ValueError(f"Could not infer RGB channel axis from {tuple(tensor.shape)}")
    return tensor.contiguous()


def _as_batch(
    value: Any, *, dtype: torch.dtype | None = None, ndim: int
) -> torch.Tensor:
    tensor = torch.as_tensor(value, dtype=dtype)
    while tensor.ndim < ndim:
        tensor = tensor.unsqueeze(0)
    return tensor


class GR00TN15Preprocessor:
    """Turns one request observation (possibly batched) into a `GR00TN15Observation`."""

    def __init__(
        self,
        config: GR00TN15ProcessorConfig,
        *,
        model_path: str | Path,
        tokenizer_path: str | Path = QWEN3_TOKENIZER_ID,
        device: torch.device | None = None,
    ):
        """`device` set to a CUDA device runs the image chain there (CPU-bitwise)."""
        self.config = config
        self.layout, self.state_stats, self.action_stats = load_embodiment_stats(
            model_path, config.embodiment_tag
        )
        self.embodiment_id = EMBODIMENT_TAG_TO_ID[config.embodiment_tag]
        self.tokenizer = load_eagle_tokenizer(tokenizer_path)
        if device is not None and torch.device(device).type != "cuda":
            raise ValueError(
                f"GR00T N1.5 device preprocessing needs CUDA, got {device}"
            )
        self.image_device = None if device is None else torch.device(device)
        self._image_tables: dict[tuple[int, int], Any] = {}
        self._prompt_ids: OrderedDict[str, list[int]] = OrderedDict()

    def __call__(self, raw: dict[str, Any]) -> GR00TN15Observation:
        if raw.get("input_ids") is not None:
            return self._from_preprocessed(raw)
        prompts = raw.get("prompt", "")
        prompts = (
            [str(p) for p in prompts] if isinstance(prompts, list) else [str(prompts)]
        )
        batch_size = len(prompts)
        pixel_values = self._pixels(raw["images"], batch_size)
        input_ids, attention_mask = self._tokenize(prompts)
        state, state_mask = self._state(raw.get("state"), batch_size)
        return GR00TN15Observation(
            prompt=prompts,
            pixel_values=pixel_values,
            input_ids=input_ids,
            attention_mask=attention_mask,
            state=state,
            state_mask=state_mask,
            embodiment_id=torch.full(
                (batch_size,), self.embodiment_id, dtype=torch.long
            ),
            noise=self._noise(raw.get("noise"), batch_size),
            step_noise=self._step_noise(raw, batch_size),
            batch_size=batch_size,
            num_cameras=len(self.layout.video_keys),
        )

    def _pixels(self, images: dict[str, Any], batch_size: int) -> torch.Tensor:
        missing = [key for key in self.layout.video_keys if key not in images]
        if missing:
            raise ValueError(f"GR00T N1.5 request is missing cameras {missing}")
        views = [
            _frames_view(images[key], batch_size) for key in self.layout.video_keys
        ]
        tables = self._device_tables(*views[0].shape[-2:])
        if tables is not None:
            return self._pixels_on_device(views, tables)
        # [B, V, 3, H, W] -> sample-major [B * V, 3, H, W].
        frames = torch.stack([view.contiguous() for view in views], dim=1)
        frames = eagle_frames(
            frames.flatten(0, 1),
            crop_scale=self.config.crop_scale,
            image_size=self.config.image_size,
        )
        return eagle_pixel_values(frames)

    def _device_tables(self, height: int, width: int) -> Any:
        """Device tables for this frame size, or None to stay on CPU."""
        if self.image_device is None:
            return None
        from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.gr00t_n15_preprocess_gpu import (
            build_eagle_tables,
        )

        key = (height, width)
        if key not in self._image_tables:
            tables = build_eagle_tables(
                height,
                width,
                crop_scale=self.config.crop_scale,
                image_size=self.config.image_size,
                device=self.image_device,
            )
            if tables is None:
                logger.warning(
                    "GR00T N1.5 device preprocessing does not reproduce this host's "
                    "CPU resize for %dx%d frames; keeping them on CPU",
                    height,
                    width,
                )
            self._image_tables[key] = tables
        return self._image_tables[key]

    def _pixels_on_device(self, views: list[torch.Tensor], tables: Any) -> torch.Tensor:
        """Same pixels as the CPU path; uint8 frames cross PCIe in request layout."""
        from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.gr00t_n15_preprocess_gpu import (
            eagle_pixel_values_cuda,
        )

        # NHWC request arrays are copied as-is; the kernel reads through strides.
        on_device = [
            (
                view.permute(0, 2, 3, 1)
                .contiguous()
                .to(self.image_device)
                .permute(0, 3, 1, 2)
                if view.stride(1) == 1
                else view.contiguous().to(self.image_device)
            )
            for view in views
        ]
        frames = torch.stack(on_device, dim=1).flatten(0, 1)
        return eagle_pixel_values_cuda(
            frames, tables, image_size=self.config.image_size
        )

    def _tokenize(self, prompts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        texts = [
            build_prompt(
                prompt,
                num_images=len(self.layout.video_keys),
                tokens_per_image=self.config.tokens_per_image,
            )
            for prompt in prompts
        ]
        if self.config.prompt_cache_size > 0:
            input_ids, attention_mask = self._left_padded_ids(texts)
        else:
            encoded = self.tokenizer(texts, return_tensors="pt", padding=True)
            input_ids, attention_mask = encoded["input_ids"], encoded["attention_mask"]
        pad = self.config.max_seq_len - input_ids.shape[1]
        # RLinf F.pad with a negative width would silently drop the prompt tail.
        if pad < 0:
            raise ValueError(
                f"GR00T N1.5 prompt has {input_ids.shape[1]} tokens, "
                f"more than max_seq_len={self.config.max_seq_len}"
            )
        input_ids = torch.nn.functional.pad(input_ids, (0, pad), value=0)
        attention_mask = torch.nn.functional.pad(attention_mask, (0, pad), value=0)
        return input_ids, attention_mask

    def _left_padded_ids(self, texts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        """`tokenizer(texts, padding=True)` (left padding) with per-text ids memoized."""
        cache = self._prompt_ids
        missing = [text for text in dict.fromkeys(texts) if text not in cache]
        if missing:
            for text, ids in zip(missing, self.tokenizer(missing)["input_ids"]):
                cache[text] = ids
        rows = []
        for text in texts:
            cache.move_to_end(text)
            rows.append(cache[text])
        while len(cache) > self.config.prompt_cache_size:
            cache.popitem(last=False)
        width = max(len(ids) for ids in rows)
        input_ids = torch.full(
            (len(rows), width), self.tokenizer.pad_token_id, dtype=torch.long
        )
        attention_mask = torch.zeros(len(rows), width, dtype=torch.long)
        for row, ids in enumerate(rows):
            input_ids[row, width - len(ids) :] = torch.tensor(ids, dtype=torch.long)
            attention_mask[row, width - len(ids) :] = 1
        return input_ids, attention_mask

    def normalize_state(self, raw_state: torch.Tensor) -> torch.Tensor:
        """[B, D_raw] raw state (keys concatenated in layout order) -> [B, D_raw] normalized."""
        state = raw_state.to(torch.float32)
        if self.config.state_bf16_roundtrip:
            state = state.to(torch.bfloat16).float()
        expected = sum(self.state_stats.dims)
        if state.shape[-1] != expected:
            raise ValueError(
                f"GR00T N1.5 state must have {expected} dims, got {state.shape[-1]}"
            )
        parts, offset = [], 0
        for key, dim, mode in zip(
            self.state_stats.keys, self.state_stats.dims, self.state_stats.modes
        ):
            parts.append(
                normalize(
                    state[..., offset : offset + dim], mode, self.state_stats.stats[key]
                )
            )
            offset += dim
        return torch.cat(parts, dim=-1)

    def _state(
        self, raw_state: Any, batch_size: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        max_dim = self.config.max_state_dim
        if raw_state is None:
            return (
                torch.zeros(batch_size, 1, max_dim),
                torch.zeros(batch_size, 1, max_dim, dtype=torch.bool),
            )
        state = self.normalize_state(_as_batch(raw_state, dtype=torch.float32, ndim=2))
        if state.shape[0] != batch_size:
            raise ValueError(f"Expected {batch_size} states, got {state.shape[0]}")
        dims = state.shape[-1]
        padded = torch.nn.functional.pad(state, (0, max_dim - dims)).unsqueeze(1)
        mask = torch.zeros(batch_size, 1, max_dim, dtype=torch.bool)
        mask[..., :dims] = True
        return padded, mask

    def _noise(self, noise: Any, batch_size: int) -> torch.Tensor | None:
        if noise is None:
            return None
        tensor = _as_batch(noise, dtype=torch.float32, ndim=3)
        expected = (batch_size, self.config.action_horizon, self.config.action_dim)
        if tuple(tensor.shape) != expected:
            raise ValueError(
                f"GR00T N1.5 noise must be {expected}, got {tuple(tensor.shape)}"
            )
        return tensor

    def _step_noise(self, raw: dict[str, Any], batch_size: int) -> torch.Tensor | None:
        step_noise = raw.get("step_noise")
        if step_noise is None:
            return None
        tensor = _as_batch(step_noise, dtype=torch.float32, ndim=4)
        expected = (
            batch_size,
            raw.get("num_inference_steps", self.config.num_inference_steps),
            self.config.action_horizon,
            self.config.action_dim,
        )
        if tuple(tensor.shape) != expected:
            raise ValueError(
                f"GR00T N1.5 step_noise must be {expected}, got {tuple(tensor.shape)}"
            )
        return tensor

    def _from_preprocessed(self, raw: dict[str, Any]) -> GR00TN15Observation:
        """Bypass: input_ids/attention_mask/pixel_values/state are model inputs already."""
        input_ids = _as_batch(raw["input_ids"], ndim=2)
        if (
            input_ids.ndim != 2
            or not input_ids.numel()
            or input_ids.is_floating_point()
        ):
            raise ValueError("input_ids must be a nonempty matrix of integer token IDs")
        batch_size = input_ids.shape[0]
        attention_mask = _as_batch(raw["attention_mask"], ndim=2)
        if (
            attention_mask.shape != input_ids.shape
            or not ((attention_mask == 0) | (attention_mask == 1)).all()
        ):
            raise ValueError("attention_mask must be binary and match input_ids")
        embodiment_id = torch.full((batch_size,), self.embodiment_id, dtype=torch.long)
        if raw.get("embodiment_id") is not None and not torch.equal(
            _as_batch(raw["embodiment_id"], ndim=1), embodiment_id
        ):
            raise ValueError(
                f"Expected embodiment_id {self.embodiment_id} for all {batch_size} samples"
            )
        pixel_values = torch.as_tensor(raw["pixel_values"])
        if pixel_values.ndim == 5:
            if pixel_values.shape[0] != batch_size:
                raise ValueError("pixel_values batch size must match input_ids")
            pixel_values = pixel_values.flatten(0, 1)
        if (
            pixel_values.ndim != 4
            or not pixel_values.shape[0]
            or pixel_values.shape[0] % batch_size
        ):
            raise ValueError(
                "pixel_values must provide the same number of cameras per sample"
            )
        state = _as_batch(raw["state"], dtype=torch.float32, ndim=3)
        expected = (batch_size, 1, self.config.max_state_dim)
        if state.shape != expected:
            raise ValueError(
                f"state must have shape {expected}, got {tuple(state.shape)}"
            )
        state_mask = raw.get("state_mask")
        if state_mask is None:
            state_mask = torch.ones_like(state, dtype=torch.bool)
        else:
            state_mask = _as_batch(state_mask, dtype=torch.bool, ndim=3)
            if state_mask.shape != expected:
                raise ValueError(
                    f"state_mask must have shape {expected}, got {tuple(state_mask.shape)}"
                )
        prompts = raw.get("prompt") or [""] * batch_size
        return GR00TN15Observation(
            prompt=(
                [str(p) for p in prompts]
                if isinstance(prompts, list)
                else [str(prompts)]
            ),
            pixel_values=pixel_values,
            input_ids=input_ids.long(),
            attention_mask=attention_mask.long(),
            state=state,
            state_mask=state_mask,
            embodiment_id=embodiment_id,
            noise=self._noise(raw.get("noise"), batch_size),
            step_noise=self._step_noise(raw, batch_size),
            batch_size=batch_size,
            num_cameras=pixel_values.shape[0] // batch_size,
        )


class GR00TN15ActionDecoder:
    """Normalized [B, T, action_dim] model output -> per-key and concatenated raw actions."""

    def __init__(self, action_stats: NormalizationStats):
        self.stats = action_stats

    @property
    def valid_action_dim(self) -> int:
        return sum(self.stats.dims)

    def decode(self, normalized: torch.Tensor) -> dict[str, torch.Tensor]:
        """gr00t ConcatTransform.unapply + StateActionTransform.unapply, in fp32 on CPU."""
        action = normalized.detach().float().cpu()
        out, offset = {}, 0
        for key, dim, mode in zip(self.stats.keys, self.stats.dims, self.stats.modes):
            out[key] = unnormalize(
                action[..., offset : offset + dim], mode, self.stats.stats[key]
            )
            offset += dim
        return out

    def concat(self, decoded: dict[str, torch.Tensor]) -> torch.Tensor:
        return torch.cat([decoded[key] for key in self.stats.keys], dim=-1)


def libero_env_action(raw_action: torch.Tensor, *, chunk_size: int) -> np.ndarray:
    """RLinf `convert_to_libero_action_n1d5`: gripper [0, 1] -> sign(1 - 2g)."""
    action = raw_action[:, :chunk_size].numpy().copy()
    action[..., -1] = 1 - 2 * (action[..., -1] - 0.0) / (1.0 - 0.0)
    action[..., -1] = np.sign(action[..., -1])
    return action


__all__ = [
    "EMBODIMENT_LAYOUTS",
    "EMBODIMENT_TAG_TO_ID",
    "EmbodimentLayout",
    "GR00TN15ActionDecoder",
    "GR00TN15Observation",
    "GR00TN15Preprocessor",
    "GR00TN15ProcessorConfig",
    "build_prompt",
    "eagle_frames",
    "eagle_pixel_values",
    "libero_env_action",
    "load_eagle_tokenizer",
    "load_embodiment_stats",
    "pixel_fingerprint",
]
