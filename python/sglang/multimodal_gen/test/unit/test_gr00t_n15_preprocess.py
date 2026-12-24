# SPDX-License-Identifier: Apache-2.0
"""GR00T N1.5 server-side preprocessing: device image chain and prompt id cache.

Both are bitwise replacements for the CPU path; every case compares against it.
"""

import json

import numpy as np
import pytest
import torch

from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages import (
    gr00t_n15_preprocess as pre_mod,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.gr00t_n15_preprocess import (
    EMBODIMENT_LAYOUTS,
    GR00TN15Preprocessor,
    GR00TN15ProcessorConfig,
    eagle_frames,
    eagle_pixel_values,
    pixel_fingerprint,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.gr00t_n15_preprocess_gpu import (
    AccumulateMode,
    build_eagle_tables,
    cpu_antialias_taps,
    eagle_frames_cuda,
    eagle_pixel_values_cuda,
    eagle_tables,
)

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _frames(kind: str, n: int, height: int, width: int) -> torch.Tensor:
    """[n, 3, H, W] uint8 test frames; flat regions are where truncation bites."""
    gen = torch.Generator().manual_seed(0)
    if kind == "noise":
        return torch.randint(
            0, 256, (n, 3, height, width), dtype=torch.uint8, generator=gen
        )
    if kind == "flat":
        levels = torch.arange(n * 3, dtype=torch.int64) * 97 % 256
        return (
            levels.to(torch.uint8)
            .reshape(n, 3, 1, 1)
            .expand(n, 3, height, width)
            .contiguous()
        )
    if kind == "blocks":
        cells = torch.randint(
            0,
            256,
            (n, 3, -(-height // 16), -(-width // 16)),
            dtype=torch.uint8,
            generator=gen,
        )
        return (
            cells.repeat_interleave(16, 2)
            .repeat_interleave(16, 3)[..., :height, :width]
            .contiguous()
        )
    raise ValueError(kind)


def _fma(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    # fp32 FMA via fp64: the product is exact, one rounding in the add, one to fp32.
    return (a.double() * b.double() + c.double()).float()


def _accumulate(gather, taps, mode: AccumulateMode, *, axis: int) -> torch.Tensor:
    """torch's CPU `acc = t0*w0; acc += t_k*w_k` with the build's rounding."""
    shape = [-1] + [1] * axis
    weight = taps.weight.reshape(-1, taps.weight.shape[1], *[1] * axis)
    count = taps.count.long().reshape(shape)
    acc = gather(0) * weight[:, 0]
    for k in range(1, taps.index.shape[1]):
        value, w = gather(k), weight[:, k]
        unfused = acc + value * w
        if mode == AccumulateMode.UNROLLED_FMA:
            unfused = torch.where(
                k <= (count - 1) // 4 * 4, unfused, _fma(value, w, acc)
            )
        acc = torch.where(k < count, unfused, acc)
    return acc


def _tap_resize_reference(
    frames: torch.Tensor, *, crop_scale: float, size: int, mode: AccumulateMode
) -> torch.Tensor:
    """The arithmetic the CUDA kernel replays, in plain torch on CPU."""
    _, _, height, width = frames.shape
    tables = eagle_tables(
        height,
        width,
        crop_scale=crop_scale,
        image_size=size,
        device=torch.device("cpu"),
        mode=mode,
    )
    crop_h, crop_w = (
        (int(height * crop_scale), int(width * crop_scale))
        if crop_scale < 1.0
        else (height, width)
    )
    x = tables.unit_lut[frames.long()][
        ..., tables.top : tables.top + crop_h, tables.left : tables.left + crop_w
    ]
    cols, rows = tables.cols, tables.rows
    h = _accumulate(lambda k: x[..., cols.index[:, k].long()], cols, mode, axis=0)
    v = _accumulate(lambda k: h[..., rows.index[:, k].long(), :], rows, mode, axis=1)
    return (v * 255).to(torch.uint8)


_HOST_MODE = {
    "AVX2": AccumulateMode.UNROLLED_FMA,
    "AVX512": AccumulateMode.UNROLLED_FMA,
    "DEFAULT": AccumulateMode.UNFUSED,
}.get(torch.backends.cpu.get_cpu_capability())
# (crop height, crop width) after crop_scale -> 224: 3, 6 and 22 taps per output.
_SHAPES = [((256, 256), 0.95, 224), ((480, 640), 0.95, 224), ((100, 300), 1.0, 28)]


@pytest.mark.skipif(_HOST_MODE is None, reason="untested CPU build")
@pytest.mark.parametrize("kind", ["noise", "flat", "blocks"])
@pytest.mark.parametrize("shape,crop_scale,size", _SHAPES)
def test_cpu_resize_matches_the_replayed_accumulation(kind, shape, crop_scale, size):
    """The CPU antialias resize is reproduced exactly by the kernel's tap arithmetic.

    Taps beyond the first four accumulations use FMA on AVX2/AVX512 builds; any
    other rounding moves flat regions by 1 LSB after the truncation to uint8.
    """
    frames = _frames(kind, 4, *shape)
    ref = eagle_frames(frames, crop_scale=crop_scale, image_size=size)
    out = _tap_resize_reference(
        frames, crop_scale=crop_scale, size=size, mode=_HOST_MODE
    )
    assert torch.equal(out, ref)


def test_antialias_taps_follow_the_cpu_index_ranges():
    taps = cpu_antialias_taps(243, 224)
    assert taps.index.shape == (224, 3)
    assert float((taps.weight.sum(dim=1) - 1).abs().max()) < 1e-6
    wide = cpu_antialias_taps(608, 224)
    assert int(wide.count.max()) == wide.index.shape[1] == 6
    assert bool((wide.index[:, 1:] >= wide.index[:, :1]).all())


@needs_cuda
@pytest.mark.parametrize("kind", ["noise", "flat", "blocks"])
@pytest.mark.parametrize(
    "shape,crop_scale,size", [*_SHAPES, ((224, 224), 0.95, 224), ((64, 48), 1.0, 28)]
)
def test_cuda_eagle_frames_are_cpu_bitwise(kind, shape, crop_scale, size):
    """Regression: the CUDA resize + /255 left ~1e5 pixels 1 LSB off the CPU path."""
    frames = _frames(kind, 5, *shape)
    ref = eagle_frames(frames, crop_scale=crop_scale, image_size=size)
    device = torch.device("cuda")
    tables = build_eagle_tables(
        *shape, crop_scale=crop_scale, image_size=size, device=device
    )
    assert tables is not None
    # Request layout is NHWC; the kernel must read through the strides.
    nhwc = frames.permute(0, 2, 3, 1).contiguous().to(device).permute(0, 3, 1, 2)
    out = eagle_frames_cuda(nhwc, tables, image_size=size)
    assert torch.equal(out.cpu(), ref)
    pixels = eagle_pixel_values_cuda(nhwc, tables, image_size=size)
    assert torch.equal(pixels.cpu(), eagle_pixel_values(ref))


@needs_cuda
@pytest.mark.skipif(_HOST_MODE is None, reason="untested CPU build")
def test_wrong_accumulate_mode_is_rejected():
    """The host check must catch a mismatched rounding, or a CPU change goes silent."""
    shape, crop_scale, size = _SHAPES[1]
    wrong = next(mode for mode in AccumulateMode if mode != _HOST_MODE)
    frames = _frames("flat", 4, *shape)
    tables = eagle_tables(
        *shape,
        crop_scale=crop_scale,
        image_size=size,
        device=torch.device("cuda"),
        mode=wrong,
    )
    out = eagle_frames_cuda(frames.cuda(), tables, image_size=size)
    assert not torch.equal(
        out.cpu(), eagle_frames(frames, crop_scale=crop_scale, image_size=size)
    )
    picked = build_eagle_tables(
        *shape, crop_scale=crop_scale, image_size=size, device=torch.device("cuda")
    )
    assert picked is not None and picked.mode == _HOST_MODE


# --- Preprocessor (real constructor, tiny tokenizer, synthetic metadata) ---


def _tiny_tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    words = "pick up the black bowl place it on plate <img> </img> <IMG_CONTEXT> <|im_start|> <|im_end|>"
    vocab = {"<pad>": 0, "<unk>": 1, **{w: i + 2 for i, w in enumerate(words.split())}}
    backend = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="<pad>", unk_token="<unk>"
    )
    tokenizer.padding_side = "left"
    return tokenizer


def _preprocessor(tmp_path, monkeypatch, **kwargs) -> GR00TN15Preprocessor:
    layout = EMBODIMENT_LAYOUTS["libero_franka"]
    stats = {key: {"min": [-1.0], "max": [2.0]} for key in layout.state_keys}
    shapes = {key: {"shape": [1]} for key in layout.state_keys}
    meta = {
        "libero_franka": {
            "modalities": {"state": shapes, "action": shapes},
            "statistics": {"state": stats, "action": stats},
        }
    }
    (tmp_path / "experiment_cfg").mkdir(exist_ok=True)
    (tmp_path / "experiment_cfg" / "metadata.json").write_text(json.dumps(meta))
    monkeypatch.setattr(pre_mod, "load_eagle_tokenizer", lambda path: _tiny_tokenizer())
    config = GR00TN15ProcessorConfig(
        tokens_per_image=4, max_seq_len=64, prompt_cache_size=kwargs.pop("cache", 1024)
    )
    return GR00TN15Preprocessor(config, model_path=tmp_path, **kwargs)


def _raw(batch: int, tasks: list[str]) -> dict:
    gen = np.random.default_rng(0)
    return {
        "prompt": [tasks[i % len(tasks)] for i in range(batch)],
        "images": {
            "image": gen.integers(0, 256, (batch, 256, 256, 3), dtype=np.uint8),
            "wrist_image": gen.integers(0, 256, (batch, 256, 256, 3), dtype=np.uint8),
        },
        "state": gen.standard_normal((batch, 7)).astype(np.float32),
    }


def test_raw_step_noise_follows_requested_steps(tmp_path, monkeypatch):
    processor = _preprocessor(tmp_path, monkeypatch)
    raw = _raw(2, ["pick up the bowl"])
    cfg = processor.config
    noise = torch.randn(2, 3, cfg.action_horizon, cfg.action_dim)
    raw.update(step_noise=noise, num_inference_steps=3)
    torch.testing.assert_close(processor(raw).step_noise, noise)
    del raw["num_inference_steps"]
    with pytest.raises(ValueError, match="step_noise"):
        processor(raw)


def test_prompt_cache_matches_batch_tokenization(tmp_path, monkeypatch):
    """Memoized ids reproduce `tokenizer(texts, padding=True)` incl. left padding."""
    cached = _preprocessor(tmp_path, monkeypatch, cache=2)
    plain = _preprocessor(tmp_path, monkeypatch, cache=0)
    batches = [
        ["pick up the bowl", "place it on the black plate now", "pick up the bowl"],
        ["place it", "pick up the black bowl"],
        ["pick up the bowl", "a b c d e f g"],  # evicts, then re-tokenizes
    ]
    for prompts in batches:
        ids, mask = cached._tokenize(prompts)
        ref_ids, ref_mask = plain._tokenize(prompts)
        assert torch.equal(ids, ref_ids) and torch.equal(mask, ref_mask)
        assert ids.dtype == ref_ids.dtype == torch.long
    assert len(cached._prompt_ids) == 2


@needs_cuda
def test_device_preprocessor_matches_cpu_path(tmp_path, monkeypatch):
    cpu = _preprocessor(tmp_path, monkeypatch, cache=0)
    gpu = _preprocessor(tmp_path, monkeypatch, device=torch.device("cuda"))
    raw = _raw(3, ["pick up the bowl", "place it on the plate"])
    a, b = cpu(raw), gpu(raw)
    assert b.pixel_values.device.type == "cuda"
    for name in (
        "pixel_values",
        "input_ids",
        "attention_mask",
        "state",
        "state_mask",
        "embodiment_id",
    ):
        x, y = getattr(a, name), getattr(b, name).cpu()
        assert x.dtype == y.dtype and torch.equal(x, y), name


@needs_cuda
def test_model_inputs_from_the_overlapped_copy_are_the_device_pixels(
    tmp_path, monkeypatch
):
    """RL replays from returned model inputs; they must equal what the model consumed."""
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.gr00t_n15 import (
        model_inputs_per_input,
        start_host_copy,
    )

    gpu = _preprocessor(tmp_path, monkeypatch, device=torch.device("cuda"))
    obs = gpu(_raw(4, ["pick up the bowl", "place it on the plate"]))
    pending = start_host_copy(obs.pixel_values)
    torch.cuda._sleep(1_000_000)  # keep the main stream busy past the copy launch
    records = model_inputs_per_input(obs, "numpy", host_pixel_values=pending)
    returned = torch.from_numpy(np.stack([r["pixel_values"] for r in records]))
    assert returned.dtype == torch.float32
    assert torch.equal(returned.flatten(0, 1), obs.pixel_values.cpu())


def test_device_preprocessor_rejects_non_cuda_device(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="needs CUDA"):
        _preprocessor(tmp_path, monkeypatch, device=torch.device("cpu"))


def test_gpu_preprocess_is_default_and_falls_back_off_cuda():
    from sglang.multimodal_gen.configs.pipeline_configs.gr00t_n15 import (
        GR00TN15PipelineConfig,
    )
    from sglang.multimodal_gen.runtime.pipelines.gr00t_n15 import preprocess_device

    config = GR00TN15PipelineConfig()
    assert config.enable_gpu_preprocess is True
    assert preprocess_device(config, torch.device("cpu")) is None
    cuda = torch.device("cuda", 0)
    assert (
        preprocess_device(GR00TN15PipelineConfig(enable_gpu_preprocess=False), cuda)
        is None
    )
    assert preprocess_device(config, cuda) == cuda


# ===== Pixel fingerprint: RL clients that rebuild the pixels check them with it =====


def _fingerprint_pixels() -> torch.Tensor:
    """Two samples x two cameras; RLinf's GR00T SGLang adapter test uses the same frames."""
    count = 2 * 2 * 3 * 224 * 224
    frames = ((torch.arange(count) * 7) % 251).to(torch.uint8)
    return eagle_pixel_values(frames.reshape(4, 3, 224, 224))


def test_pixel_fingerprint_values_are_shared_with_rlinf():
    fingerprint = pixel_fingerprint(_fingerprint_pixels(), 2)
    assert fingerprint.dtype == torch.int64
    assert fingerprint.tolist() == [
        [-12804788565650, -26141431530674901],
        [-12800459780748, -26136164565561758],
    ]


@pytest.mark.parametrize("index", [0, 150_000, 301_055, 301_056, 602_111])
def test_pixel_fingerprint_catches_one_ulp_in_one_value(index):
    pixels = _fingerprint_pixels()
    base = pixel_fingerprint(pixels, 2)
    bumped = pixels.clone().flatten()
    bumped[index] = torch.nextafter(bumped[index], torch.tensor(2.0))
    changed = pixel_fingerprint(bumped.reshape(pixels.shape), 2)
    sample = index // 301_056
    assert not torch.equal(changed[sample], base[sample])
    assert torch.equal(changed[1 - sample], base[1 - sample])


def test_pixel_fingerprint_catches_two_swapped_values():
    pixels = _fingerprint_pixels().flatten()
    assert pixels[10] != pixels[20]
    swapped = pixels.clone()
    swapped[10], swapped[20] = pixels[20], pixels[10]
    base = pixel_fingerprint(pixels.reshape(4, 3, 224, 224), 2)
    changed = pixel_fingerprint(swapped.reshape(4, 3, 224, 224), 2)
    assert changed[0, 0] == base[0, 0] and changed[0, 1] != base[0, 1]


@needs_cuda
def test_pixel_fingerprint_is_device_independent():
    pixels = _fingerprint_pixels()
    assert torch.equal(
        pixel_fingerprint(pixels.cuda(), 2).cpu(), pixel_fingerprint(pixels, 2)
    )
