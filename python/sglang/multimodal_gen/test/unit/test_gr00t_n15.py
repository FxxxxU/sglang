# SPDX-License-Identifier: Apache-2.0
"""CPU contract tests for the GR00T N1.5 port (tiny config, random weights).

Numerical parity with the HF reference is checked offline by
`manual/gr00t_n15_parity.py`.
"""

import json
import random
from collections import OrderedDict
from types import SimpleNamespace

import msgspec
import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from sglang.multimodal_gen.runtime.layers.attention import selector
from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context
from sglang.multimodal_gen.runtime.models.vlas import gr00t_n15_core as core_mod
from sglang.multimodal_gen.runtime.models.vlas.gr00t_n15_core import (
    Attention,
    GR00TN15ArchConfig,
    build_core_model,
    load_core_weights,
    map_checkpoint_key,
)
from sglang.multimodal_gen.runtime.models.vlas.gr00t_n15_policy import (
    GR00TN15PerfConfig,
    GR00TN15PolicyModel,
    GR00TN15SdeConfig,
    flow_step_mean_std,
    timestep_bucket,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.gr00t_n15_preprocess import (
    GR00TN15Observation,
    build_prompt,
    eagle_frames,
    eagle_pixel_values,
    normalize,
    unnormalize,
)
from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum
from sglang.multimodal_gen.runtime.vla.gr00t_n15_cuda_graph import VLATensorGraphRunner

TINY = GR00TN15ArchConfig(
    vision_hidden_size=32,
    vision_intermediate_size=64,
    vision_num_layers=2,
    vision_num_heads=2,
    vision_image_size=28,
    llm_hidden_size=32,
    llm_intermediate_size=64,
    llm_num_layers=2,
    llm_num_heads=4,
    llm_num_kv_heads=2,
    llm_head_dim=8,
    llm_vocab_size=64,
    image_token_index=60,
    backbone_embedding_dim=32,
    hidden_size=16,
    input_embedding_dim=24,
    action_dim=6,
    action_horizon=4,
    max_state_dim=8,
    max_num_embodiments=3,
    num_target_vision_tokens=2,
    max_seq_len=16,
    vl_sa_num_layers=1,
    vl_sa_num_heads=2,
    vl_sa_head_dim=16,
    dit_num_layers=2,
    dit_num_heads=2,
    dit_head_dim=12,
    dit_output_dim=16,
    dit_cross_attention_dim=32,
    value_head_hidden_sizes=(8,),
)

# Module prefix -> checkpoint prefix, the inverse of the loader's mapping.
_TO_CKPT = (
    ("vision.", "backbone.eagle_model.vision_model.vision_model."),
    ("mlp1.", "backbone.eagle_model.mlp1.0."),
    ("llm.", "backbone.eagle_model.language_model.model."),
    ("action_head.", "action_head."),
)


def _random_model(seed: int = 0):
    model = build_core_model(
        TINY, device=torch.device("cpu"), dtype=torch.float32, with_value_head=True
    )
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for param in model.parameters():
            param.copy_(torch.randn(param.shape, generator=gen) * 0.1)
    return model


def _to_checkpoint(model) -> dict[str, torch.Tensor]:
    out = {}
    for name, tensor in model.state_dict().items():
        for src, dst in _TO_CKPT:
            if name.startswith(src):
                out[dst + name[len(src) :]] = tensor.clone()
                break
    return out


def test_checkpoint_key_mapping_skips_unused_heads():
    assert (
        map_checkpoint_key("backbone.eagle_model.language_model.lm_head.weight") is None
    )
    assert (
        map_checkpoint_key("backbone.eagle_model.vision_model.vision_model.head.probe")
        is None
    )
    assert (
        map_checkpoint_key(
            "backbone.eagle_model.language_model.model.layers.3.mlp.up_proj.weight"
        )
        == "llm.layers.3.mlp.up_proj.weight"
    )
    assert map_checkpoint_key("backbone.eagle_model.mlp1.0.bias") == "mlp1.bias"
    assert map_checkpoint_key("action_head.vlln.weight") == "action_head.vlln.weight"


def test_load_core_weights_round_trip_skips_truncated_layers(tmp_path):
    source = _random_model(seed=1)
    ckpt = _to_checkpoint(source)
    # A full-depth checkpoint carries layers past select_layer; they must be ignored.
    ckpt["backbone.eagle_model.language_model.model.layers.7.mlp.up_proj.weight"] = (
        torch.zeros(64, 32)
    )
    ckpt["backbone.eagle_model.language_model.lm_head.weight"] = torch.zeros(64, 32)
    path = tmp_path / "model.safetensors"
    save_file(ckpt, str(path))
    target = _random_model(seed=2)
    assert load_core_weights(target, [path]) == []
    for (name, a), (_, b) in zip(
        source.state_dict().items(), target.state_dict().items()
    ):
        assert torch.equal(a, b), name


def test_load_core_weights_reports_missing_tensors(tmp_path):
    ckpt = _to_checkpoint(_random_model())
    ckpt.pop("action_head.vlln.weight")
    path = tmp_path / "model.safetensors"
    save_file(ckpt, str(path))
    with pytest.raises(ValueError, match="missing"):
        load_core_weights(_random_model(), [path])


@pytest.fixture(autouse=True)
def _cpu_attention(monkeypatch):
    """No server args outside `sglang serve`; pin SDPA so CPU tensors work on GPU hosts."""
    monkeypatch.setattr(
        selector,
        "get_global_server_args",
        lambda: SimpleNamespace(attention_backend=None),
    )
    monkeypatch.setattr(
        core_mod, "_ATTENTION_BACKENDS", frozenset({AttentionBackendEnum.TORCH_SDPA})
    )
    with set_forward_context(current_timestep=0, attn_metadata=None):
        yield


def _padded_causal(attn: Attention, q, k, v, mask) -> torch.Tensor:
    return attn.forward_padded_causal(
        q, k, v, attention_mask=mask, unpad=core_mod.build_unpad_info(mask)
    )


def _check_trimmed_segments(out, q, k, v, mask, *, atol=None, rtol=None) -> None:
    for b in range(mask.shape[0]):
        idx = mask[b].nonzero().flatten()
        groups = q.shape[2] // k.shape[2]
        ref = F.scaled_dot_product_attention(
            q[b, idx].float().transpose(0, 1),
            k[b, idx].float().repeat_interleave(groups, dim=1).transpose(0, 1),
            v[b, idx].float().repeat_interleave(groups, dim=1).transpose(0, 1),
            is_causal=True,
            scale=q.shape[-1] ** -0.5,
        ).transpose(0, 1)
        torch.testing.assert_close(out[b, idx].float(), ref, atol=atol, rtol=rtol)
        assert torch.equal(out[b, mask[b] == 0], torch.zeros_like(out[b, mask[b] == 0]))


def test_padded_causal_attention_matches_trimmed_segments():
    """HF FA2 unpad contract: valid rows attend causally within their own
    contiguous segment, padded rows come out as exact zeros."""
    gen = torch.Generator().manual_seed(0)
    q, k, v = (torch.randn(2, 8, 4, 8, generator=gen) for _ in range(3))
    k, v = k[:, :, :2], v[:, :, :2]  # GQA: 4 query heads, 2 kv heads
    mask = torch.tensor([[0, 0, 1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1, 1, 0]])
    attn = Attention(num_heads=4, head_size=8, num_kv_heads=2, causal=True)
    assert attn.backend == AttentionBackendEnum.TORCH_SDPA
    out = _padded_causal(attn, q, k, v, mask)
    _check_trimmed_segments(out, q, k, v, mask)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_padded_causal_attention_fa_varlen_matches_trimmed_segments(monkeypatch):
    """Same contract on the FlashAttention varlen path (GQA, bf16)."""
    monkeypatch.setattr(
        core_mod,
        "_ATTENTION_BACKENDS",
        frozenset({AttentionBackendEnum.FA, AttentionBackendEnum.TORCH_SDPA}),
    )
    with torch.device("cuda"):
        gen = torch.Generator("cuda").manual_seed(0)
        q, k, v = (
            torch.randn(2, 40, 4, 64, generator=gen, dtype=torch.bfloat16)
            for _ in range(3)
        )
        k, v = k[:, :, :2], v[:, :, :2]
        mask = torch.ones(2, 40, dtype=torch.long)
        mask[0, :7] = 0
        mask[1, -3:] = 0
        with core_mod.set_default_torch_dtype(torch.bfloat16):
            attn = Attention(num_heads=4, head_size=64, num_kv_heads=2, causal=True)
    if attn.backend != AttentionBackendEnum.FA:
        pytest.skip(f"platform picked {attn.backend.name}")
    out = _padded_causal(attn, q, k, v, mask)
    _check_trimmed_segments(out, q, k, v, mask, atol=2e-2, rtol=2e-2)


def _observation(batch: int, *, seq_len: int = 14) -> GR00TN15Observation:
    image_tokens = TINY.num_image_tokens
    ids = torch.randint(
        0, 50, (batch, seq_len), generator=torch.Generator().manual_seed(3)
    )
    ids[:, 2 : 2 + image_tokens] = TINY.image_token_index
    mask = torch.ones(batch, seq_len, dtype=torch.long)
    mask[:, -2:] = 0
    return GR00TN15Observation(
        prompt=[""] * batch,
        pixel_values=torch.rand(batch, 3, 28, 28) * 2 - 1,
        input_ids=ids,
        attention_mask=mask,
        state=torch.rand(batch, 1, TINY.max_state_dim),
        state_mask=torch.ones(batch, 1, TINY.max_state_dim, dtype=torch.bool),
        embodiment_id=torch.tensor([2] * batch),
        noise=torch.randn(batch, TINY.action_horizon, TINY.action_dim),
        step_noise=None,
        batch_size=batch,
        num_cameras=1,
    )


def test_policy_sample_actions_contract():
    policy = GR00TN15PolicyModel(
        _random_model(), model_path="", device=torch.device("cpu")
    )
    obs = _observation(batch=2)
    context = policy.encode_prefix(obs)
    assert context.vl_embs.shape == (2, 14, TINY.backbone_embedding_dim)
    assert context.state_features.shape == (2, 1, TINY.input_embedding_dim)
    result = policy.sample_actions(context, noise=obs.noise, compute_value=True)
    assert result.chains.shape == (2, 5, TINY.action_horizon, TINY.action_dim)
    assert torch.equal(result.chains[:, 0], obs.noise)
    assert torch.equal(result.chains[:, -1], result.actions)
    assert torch.equal(result.log_probs, torch.zeros_like(result.log_probs))
    assert result.value.shape == (2,)
    again = policy.sample_actions(policy.encode_prefix(obs), noise=obs.noise)
    assert torch.equal(again.actions, result.actions)


def test_encode_prefix_rejects_image_token_mismatch():
    policy = GR00TN15PolicyModel(
        _random_model(), model_path="", device=torch.device("cpu")
    )
    obs = _observation(batch=1)
    bad = GR00TN15Observation(
        **{
            **{f: getattr(obs, f) for f in obs.__struct_fields__},
            "pixel_values": obs.pixel_values.repeat(2, 1, 1, 1),
        }
    )
    with pytest.raises(ValueError, match="image token count"):
        policy.encode_prefix(bad)


def test_timestep_buckets_and_eval_step_are_euler():
    assert [
        int(timestep_bucket(i, num_steps=4, buckets=1000, batch_size=1))
        for i in range(4)
    ] == [0, 250, 500, 750]
    x, v = torch.randn(2, 4, 6, dtype=torch.float64), torch.randn(
        2, 4, 6, dtype=torch.float64
    )
    for step in range(4):
        mean, std = flow_step_mean_std(x, v, step=step, num_steps=4, sde=None)
        torch.testing.assert_close(mean, x + v / 4)
        assert torch.equal(std, torch.zeros_like(std))


@pytest.mark.parametrize("method", ["flow_sde", "flow_cps"])
def test_sde_noise_only_on_listed_steps(method):
    x, v = torch.randn(2, 4, 6), torch.randn(2, 4, 6)
    sde = GR00TN15SdeConfig(noise_method=method, noise_level=0.5, sde_steps=(1,))
    stds = [flow_step_mean_std(x, v, step=i, num_steps=4, sde=sde)[1] for i in range(4)]
    assert all(bool((s == 0).all()) for i, s in enumerate(stds) if i != 1)
    assert bool((stds[1] > 0).all())


def test_min_max_normalization_round_trip_and_degenerate_dims():
    stats = {"min": torch.tensor([0.0, 1.0]), "max": torch.tensor([2.0, 1.0])}
    x = torch.tensor([[0.5, 7.0]])
    normed = normalize(x, "min_max", stats)
    assert torch.equal(normed, torch.tensor([[-0.5, 0.0]]))
    assert torch.allclose(unnormalize(normed, "min_max", stats)[..., 0], x[..., 0])


def test_prompt_layout_and_pixels():
    prompt = build_prompt("pick up the bowl", num_images=2, tokens_per_image=3)
    assert prompt.count("<IMG_CONTEXT>") == 6
    assert (
        prompt.index("<image 1><img>")
        < prompt.index("<image 2><img>")
        < prompt.index("pick up")
    )
    assert prompt.endswith("<|im_start|>assistant\n")
    frames = torch.randint(0, 256, (3, 3, 256, 256), dtype=torch.uint8)
    out = eagle_frames(frames, crop_scale=0.95, image_size=224)
    assert out.shape == (3, 3, 224, 224) and out.dtype == torch.uint8
    pixels = eagle_pixel_values(out)
    assert float(pixels.min()) >= -1.0 and float(pixels.max()) <= 1.0


# ===== Pipeline / HTTP contract (M2) =====

from types import SimpleNamespace  # noqa: E402

import numpy as np  # noqa: E402

from sglang.multimodal_gen.configs.pipeline_configs.gr00t_n15 import (  # noqa: E402
    GR00TN15PipelineConfig,
)
from sglang.multimodal_gen.configs.sample.gr00t_n15 import (  # noqa: E402
    GR00TN15SamplingParams,
)
from sglang.multimodal_gen.registry import (  # noqa: E402
    _get_config_info,
    get_non_diffusers_pipeline_name,
    is_registered_diffusion_model_path,
)
from sglang.multimodal_gen.runtime.entrypoints.action.protocol import (  # noqa: E402
    action_generation_response,
    action_metadata,
    build_action_sampling_params,
    pack_msgpack,
    unpack_msgpack,
)
from sglang.multimodal_gen.runtime.entrypoints.utils import (  # noqa: E402
    prepare_request,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.gr00t_n15 import (  # noqa: E402
    GR00TN15DenoiseStage,
    GR00TN15PostprocessStage,
    GR00TN15PrefixStage,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.gr00t_n15_preprocess import (  # noqa: E402
    GR00TN15ActionDecoder,
    GR00TN15Preprocessor,
    GR00TN15ProcessorConfig,
    NormalizationStats,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.vla import (  # noqa: E402
    VLAObservationPreprocessStage,
)


def _tiny_pipeline_config(**kwargs) -> GR00TN15PipelineConfig:
    return GR00TN15PipelineConfig(
        action_horizon=TINY.action_horizon, action_dim=TINY.action_dim, **kwargs
    )


def _server_args(config: GR00TN15PipelineConfig | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        model_id=None,
        model_path="nvidia/GR00T-N1.5-3B",
        served_model_name="gr00t-n15",
        output_path=None,
        comfyui_mode=False,
        num_gpus=1,
        enable_trace=False,
        attention_backend_config=SimpleNamespace(VSA_sparsity=0.0),
        pipeline_config=config or _tiny_pipeline_config(),
    )


def _json_tensor(array: np.ndarray) -> dict:
    return {
        "values": array.reshape(-1).tolist(),
        "dtype": str(array.dtype),
        "shape": list(array.shape),
    }


def _raw_payload(batch: int, *, encode) -> dict:
    gen = np.random.default_rng(0)
    frames = lambda: gen.integers(
        0, 256, (batch, 8, 8, 3), dtype=np.uint8
    )  # noqa: E731
    return {
        "request_id": "req-1",
        "input": {
            "task": [f"task {i}" for i in range(batch)],
            "observation": {
                "images": {"image": encode(frames()), "wrist_image": encode(frames())},
                "state": encode(gen.standard_normal((batch, 7)).astype(np.float32)),
                "step_noise": encode(
                    gen.standard_normal(
                        (batch, 4, TINY.action_horizon, TINY.action_dim)
                    ).astype(np.float32)
                ),
            },
            "noise": encode(
                gen.standard_normal(
                    (batch, TINY.action_horizon, TINY.action_dim)
                ).astype(np.float32)
            ),
        },
        "parameters": {"action_space": "env", "action_chunk": 2, "sde_steps": [1]},
    }


@pytest.mark.parametrize("transport", ["json", "msgpack"])
def test_request_parsing_decodes_tensors_and_model_fields(transport):
    if transport == "json":
        payload = _raw_payload(3, encode=_json_tensor)
    else:
        payload = unpack_msgpack(pack_msgpack(_raw_payload(3, encode=lambda a: a)))
    sp = build_action_sampling_params(payload, _server_args())
    assert isinstance(sp, GR00TN15SamplingParams)
    assert sp.prompt == ["task 0", "task 1", "task 2"]
    assert sp.images["image"].shape == (3, 8, 8, 3)
    assert sp.images["image"].dtype == np.uint8
    assert sp.step_noise.shape == (3, 4, TINY.action_horizon, TINY.action_dim)
    assert (sp.action_space, sp.action_chunk, sp.sde_steps) == ("env", 2, [1])
    extra = sp.build_request_extra()["vla"]
    assert set(extra["observation"]) >= {"images", "state", "noise", "step_noise"}
    assert extra["options"]["sde"] == {
        "noise_method": "flow_sde",
        "noise_level": 0.5,
        "sde_steps": (1,),
    }


def test_request_fields_are_a_whitelist():
    payload = {
        "input": {"task": "t", "observation": {"images": {}}},
        "parameters": {"output_path": "/tmp/x", "save_output": True, "seed": 7},
    }
    sp = build_action_sampling_params(payload, _server_args())
    assert sp.output_path is None and sp.save_output is False and sp.seed == 42


@pytest.mark.parametrize("prefix", ["", "observation."])
def test_preprocessed_tensors_decode_from_json(prefix):
    ids = np.arange(12, dtype=np.int64).reshape(2, 6)
    payload = {
        "input": {
            "observation": {
                "pixel_values": _json_tensor(np.zeros((4, 3, 2, 2), np.float32)),
                "input_ids": _json_tensor(ids),
                "attention_mask": _json_tensor(np.ones_like(ids)),
                "state": _json_tensor(np.zeros((2, 1, 8), np.float32)),
                "state_mask": _json_tensor(np.ones((2, 1, 8), np.bool_)),
                "embodiment_id": _json_tensor(np.array([2, 2], np.int64)),
            }
        }
    }
    fields = payload["input"]["observation"]
    noise = np.ones((2, 4, TINY.action_horizon, TINY.action_dim), np.float32)
    fields["step_noise"] = _json_tensor(noise)
    payload["input"]["observation"] = {prefix + k: v for k, v in fields.items()}
    sp = build_action_sampling_params(payload, _server_args())
    assert np.array_equal(sp.step_noise, noise)
    assert np.array_equal(sp.input_ids, ids)
    assert sp.state_mask.dtype == np.bool_ and sp.embodiment_id.tolist() == [2, 2]
    observation = sp.build_request_extra()["vla"]["observation"]
    assert observation["pixel_values"].shape == (4, 3, 2, 2)


@pytest.mark.parametrize(
    "parameters, message",
    [
        ({"action_space": "joint"}, "action_space"),
        ({"action_chunk": 99}, "action_chunk"),
        ({"embodiment_tag": "gr1"}, "embodiment"),
        ({"action_horizon": 50}, "fixed by the checkpoint"),
        ({"sde_steps": [4]}, "sde_steps"),
        ({"sde_steps": [1.5]}, "sde_steps"),
        ({"sde_steps": [True]}, "sde_steps"),
        ({"sde_steps": 1}, "sde_steps"),
        ({"sde_steps": [0], "noise_level": -0.5}, "noise_level"),
        ({"sde_steps": [0], "noise_level": float("nan")}, "noise_level"),
        ({"sde_steps": [0], "noise_level": float("inf")}, "noise_level"),
        (
            {"sde_steps": [0], "noise_method": "flow_cps", "noise_level": 2.5},
            "noise_level",
        ),
    ],
)
def test_request_validation(parameters, message):
    payload = {"input": {"task": "t"}, "parameters": parameters}
    with pytest.raises(ValueError, match=message):
        build_action_sampling_params(payload, _server_args())


def test_pipeline_config_contract():
    config = GR00TN15PipelineConfig()
    assert config.supports_dynamic_batching() is False
    assert config.supports_native_grouped_requests() is False
    assert config.image_keys == ("image", "wrist_image")
    assert config.processor_config().state_bf16_roundtrip is True
    with pytest.raises(ValueError, match="numerics_profile"):
        GR00TN15PipelineConfig(numerics_profile="official")


def test_gr00t_does_not_claim_unrelated_models_in_a_parent_directory():
    parent = "/models/gr00t-n1.5-experiment/"
    for model in ("Cosmos3-Edge", "Qwen3-1.7B", "pi05_base"):
        assert get_non_diffusers_pipeline_name(
            parent + model
        ) == get_non_diffusers_pipeline_name(model)


def test_gr00t_request_decodes_only_the_selected_step_noise():
    noise = np.ones((2, 4, TINY.action_horizon, TINY.action_dim), np.float32)
    payload = {
        "input": {"observation": {"step_noise": {"values": [0], "shape": [2]}}},
        "parameters": {"step_noise": _json_tensor(noise)},
    }
    sp = build_action_sampling_params(payload, _server_args())
    assert np.array_equal(sp.step_noise, noise)


def test_registry_patterns_do_not_collide():
    assert get_non_diffusers_pipeline_name("nvidia/GR00T-N1.5-3B") == "GR00TN15Pipeline"
    assert (
        get_non_diffusers_pipeline_name(
            "/hub/models--RLinf--RLinf-Gr00t-SFT-Spatial/snapshots/abc"
        )
        == "GR00TN15Pipeline"
    )
    assert get_non_diffusers_pipeline_name("lerobot/pi05_base") == "Pi05Pipeline"
    assert get_non_diffusers_pipeline_name("/ckpt/gr00t_n16_gr1") is None


def test_local_checkpoints_are_identified_by_config_model_type(tmp_path):
    # RLinf names its N1.5, N1.6 and N1.7 checkpoints alike; only config.json
    # tells them apart.
    def checkpoint(name, model_type):
        path = tmp_path / name
        path.mkdir()
        (path / "config.json").write_text(json.dumps({"model_type": model_type}))
        return str(path)

    pi05 = checkpoint("pi05-gr00t-comparison", "pi05")
    n16_alias = checkpoint("GR00T-N1.5-3B", "Gr00tN1d6")
    assert get_non_diffusers_pipeline_name(n16_alias) is None
    assert not is_registered_diffusion_model_path(n16_alias)
    assert get_non_diffusers_pipeline_name(pi05) == "Pi05Pipeline"
    n15 = checkpoint("my-finetune", "gr00t_n1_5")
    n16 = checkpoint("RLinf-Gr00t-N1d6-Spatial", "Gr00tN1d6")

    assert get_non_diffusers_pipeline_name(n15) == "GR00TN15Pipeline"
    _get_config_info.cache_clear()
    assert _get_config_info(n15).pipeline_config_cls is GR00TN15PipelineConfig
    assert get_non_diffusers_pipeline_name(n16) is None
    _get_config_info.cache_clear()


def test_metadata_is_model_specific():
    meta = action_metadata(_server_args(GR00TN15PipelineConfig()))
    assert meta["policy_family"] == "gr00t_n15"
    assert meta["input"]["image_keys"] == ["image", "wrist_image"]
    assert meta["output"]["action_horizon"] == 16
    assert meta["output"]["action_spaces"] == ["normalized", "raw", "env"]
    assert meta["runtime"]["numerics_profile"] == "rlinf"
    assert meta["capabilities"]["cross_request_batching"] is False


# --- Stage chain on the tiny CPU model ---


def _tiny_preprocessor() -> GR00TN15Preprocessor:
    # Pre-processed bypass only; raw preprocessing needs the real tokenizer.
    pre = GR00TN15Preprocessor.__new__(GR00TN15Preprocessor)
    pre.config = GR00TN15ProcessorConfig(
        action_horizon=TINY.action_horizon,
        action_dim=TINY.action_dim,
        max_state_dim=TINY.max_state_dim,
    )
    pre.embodiment_id = 2
    return pre


def _tiny_decoder() -> GR00TN15ActionDecoder:
    # Three raw action dims (last one is the gripper), min-max to [0, 2].
    return GR00TN15ActionDecoder(
        NormalizationStats(
            keys=("arm", "gripper"),
            dims=(2, 1),
            modes=("min_max", "min_max"),
            stats={
                "arm": {"min": torch.zeros(2), "max": torch.full((2,), 2.0)},
                "gripper": {"min": torch.zeros(1), "max": torch.ones(1)},
            },
        )
    )


def _run_stages(
    policy, observation: GR00TN15Observation, *, runtime=None, **parameters
) -> dict:
    tensors = {
        name: getattr(observation, name).numpy()
        for name in (
            "pixel_values",
            "input_ids",
            "attention_mask",
            "state",
            "state_mask",
            "embodiment_id",
        )
    }
    if observation.noise is not None:
        tensors["noise"] = observation.noise.numpy()
    if observation.step_noise is not None:
        tensors["step_noise"] = observation.step_noise.numpy()
    payload = {
        "request_id": "r",
        "input": {"observation": tensors},
        "parameters": parameters,
        "runtime": {"output_format": "numpy", **(runtime or {})},
    }
    server_args = _server_args()
    req = prepare_request(
        server_args, build_action_sampling_params(payload, server_args)
    )
    stages = [
        VLAObservationPreprocessStage(_tiny_preprocessor()),
        GR00TN15PrefixStage(policy),
        GR00TN15DenoiseStage(policy),
        GR00TN15PostprocessStage(_tiny_decoder(), embodiment_tag="libero_franka"),
    ]
    for stage in stages:
        req = stage.forward(req, server_args)
    return req.output[0]


def _tiny_policy() -> GR00TN15PolicyModel:
    return GR00TN15PolicyModel(
        _random_model(), model_path="", device=torch.device("cpu")
    )


def test_step_noise_uses_requested_denoising_steps():
    policy = _tiny_policy()
    obs = _observation(batch=2)
    noise = torch.randn(2, 2, TINY.action_horizon, TINY.action_dim)
    obs = msgspec.structs.replace(obs, step_noise=noise)
    got = _run_stages(
        policy, obs, num_inference_steps=2, sde_steps=[1], action_space="normalized"
    )
    expected = policy.sample_actions(
        policy.encode_prefix(obs),
        noise=obs.noise,
        step_noise=noise,
        num_steps=2,
        sde=GR00TN15SdeConfig(noise_method="flow_sde", noise_level=0.5, sde_steps=(1,)),
    )
    assert np.array_equal(got["actions"], expected.actions.numpy())
    with pytest.raises(ValueError, match="step_noise"):
        _run_stages(policy, obs, num_inference_steps=3, sde_steps=[2])


@pytest.mark.parametrize(
    "field, value",
    [("embodiment_id", 1), ("attention_mask", 2), ("input_ids", -1)],
)
def test_preprocessed_request_rejects_invalid_indices(field, value):
    obs = _observation(batch=2)
    getattr(obs, field).flatten()[0] = value
    with pytest.raises(ValueError, match=field):
        _run_stages(_tiny_policy(), obs)


@pytest.mark.parametrize(
    "field, shape",
    [
        ("state", (2, 2, TINY.max_state_dim)),
        ("state", (1, 1, TINY.max_state_dim)),
        ("state", (2, 1, TINY.max_state_dim - 1)),
        ("state_mask", (2, 2, TINY.max_state_dim)),
    ],
)
def test_preprocessed_state_contract(field, shape):
    obs = _observation(batch=2)
    inputs = {
        key: getattr(obs, key)
        for key in (
            "input_ids",
            "attention_mask",
            "pixel_values",
            "state",
            "state_mask",
        )
    }
    inputs[field] = torch.ones(shape, dtype=inputs[field].dtype)
    with pytest.raises(ValueError, match=field):
        _tiny_preprocessor()(inputs)


def test_image_token_counts_must_match_each_sample():
    obs = _observation(batch=2)
    obs.input_ids[0, 2] = 0
    obs.input_ids[1, 0] = TINY.image_token_index
    with pytest.raises(ValueError, match="image token count"):
        _run_stages(_tiny_policy(), obs)


def test_stage_chain_matches_policy_and_keeps_input_order():
    policy = _tiny_policy()
    obs = _observation(batch=3)
    output = _run_stages(policy, obs, action_space="normalized")
    expected = policy.sample_actions(policy.encode_prefix(obs), noise=obs.noise).actions
    assert output["actions"].shape == (3, TINY.action_horizon, TINY.action_dim)
    assert np.array_equal(output["actions"], expected.numpy())
    response = action_generation_response(output, _server_args(), preserve_numpy=True)
    assert [d["input_index"] for d in response["data"]] == [0, 1, 2]
    for i, record in enumerate(response["data"]):
        assert np.array_equal(record["action"]["values"], expected[i].numpy())
    assert response["usage"]["batch_size"] == 3
    assert response["cache"]["hit"] is False
    assert "postprocess_ms" in response["timings"]
    assert "extras" not in output


def test_action_spaces_chunk_and_extras():
    policy = _tiny_policy()
    obs = _observation(batch=2)
    normalized = _run_stages(policy, obs, action_space="normalized")["actions"]
    raw = _run_stages(policy, obs, action_space="raw", action_chunk=3)["actions"]
    torch.testing.assert_close(
        torch.from_numpy(raw),
        (torch.from_numpy(normalized[:, :3, :3]) + 1) * torch.tensor([1.0, 1.0, 0.5]),
    )
    env = _run_stages(
        policy,
        obs,
        action_space="env",
        action_chunk=2,
        return_chains=True,
        return_log_probs=True,
        return_value=True,
    )
    assert env["actions"].shape == (2, 2, 3)
    assert set(np.unique(env["actions"][..., -1])) <= {-1.0, 0.0, 1.0}
    assert env["extras"]["chains"].shape == (2, 5, TINY.action_horizon, TINY.action_dim)
    assert env["extras"]["value"].shape == (2,)
    response = action_generation_response(env, _server_args())
    assert len(response["data"][1]["chains"]) == 5
    assert isinstance(response["data"][1]["value"], float)


def test_noise_seed_controls_server_side_noise():
    policy = _tiny_policy()
    obs = GR00TN15Observation(
        **{
            **{
                f: getattr(_observation(batch=2), f)
                for f in GR00TN15Observation.__struct_fields__
            },
            "noise": None,
        }
    )
    run = lambda **kw: _run_stages(
        policy, obs, action_space="normalized", **kw
    )[  # noqa: E731
        "actions"
    ]
    assert np.array_equal(run(noise_seed=3), run(noise_seed=3))
    assert not np.array_equal(run(noise_seed=3), run(noise_seed=4))
    assert not np.array_equal(run(), run())


# ===== RL rollout: weight updates, value head allocation, model inputs =====


def test_param_names_mapping_routes_checkpoint_keys_to_live_parameters():
    from sglang.multimodal_gen.runtime.loader.utils import get_param_names_mapping

    policy = _tiny_policy()
    live = dict(policy.named_parameters())
    mapper = get_param_names_mapping(policy.param_names_mapping)
    mapped = {mapper(key)[0] for key in _to_checkpoint(policy.core)}
    assert mapped == set(live)
    for skipped in (
        "backbone.eagle_model.vision_model.vision_model.head.probe",
        "backbone.eagle_model.language_model.lm_head.weight",
    ):
        assert mapper(skipped)[0] not in live


def test_weights_updater_takes_checkpoint_names():
    from sglang.multimodal_gen.runtime.post_training.weights_updater import (
        WeightsUpdater,
    )

    policy = _tiny_policy()
    source = _random_model(seed=5)
    pipeline = SimpleNamespace(modules={"policy_model": policy})
    ok, message = WeightsUpdater(pipeline).update_weights_from_tensor(
        list(_to_checkpoint(source).items()), target_modules=["policy_model"]
    )
    assert ok, message
    for name, tensor in source.state_dict().items():
        assert torch.equal(policy.core.state_dict()[name], tensor), name


def test_value_head_is_zero_allocated_only_on_request(tmp_path, monkeypatch):
    from sglang.multimodal_gen.runtime.models.vlas import gr00t_n15_policy

    ckpt = {
        k: v
        for k, v in _to_checkpoint(_random_model()).items()
        if not k.startswith("action_head.value_head.")
    }
    save_file(ckpt, str(tmp_path / "model.safetensors"))
    (tmp_path / "config.json").write_text("{}")
    monkeypatch.setattr(
        gr00t_n15_policy.GR00TN15ArchConfig,
        "from_checkpoint_config",
        classmethod(lambda cls, payload: TINY),
    )
    load = lambda **kw: GR00TN15PolicyModel.load(  # noqa: E731
        tmp_path, device=torch.device("cpu"), dtype=torch.float32, **kw
    )
    assert load().core.action_head.value_head is None
    head = load(with_value_head=True).core.action_head.value_head
    assert all(torch.count_nonzero(p) == 0 for p in head.parameters())
    del ckpt["action_head.vlln.weight"]
    save_file(ckpt, str(tmp_path / "model.safetensors"))
    with pytest.raises(ValueError, match="missing"):
        load(with_value_head=True)


def test_model_inputs_replay_the_sample():
    policy = _tiny_policy()
    obs = _observation(batch=3)
    first = _run_stages(
        policy,
        obs,
        action_space="normalized",
        sde_steps=[1],
        return_chains=True,
        return_log_probs=True,
        return_value=True,
        return_model_inputs=True,
    )
    inputs = first["extras"]["model_inputs"]
    assert len(inputs) == 3
    assert inputs[1]["pixel_values"].shape == (1, 3, 28, 28)
    assert inputs[1]["state_mask"].dtype == np.bool_
    stacked = {name: np.stack([item[name] for item in inputs]) for name in inputs[0]}
    stacked["pixel_values"] = stacked["pixel_values"].reshape(-1, 3, 28, 28)
    for name, value in stacked.items():
        assert np.array_equal(value, getattr(obs, name).numpy()), name
    replay = GR00TN15Observation(
        **{
            **{f: getattr(obs, f) for f in GR00TN15Observation.__struct_fields__},
            **{name: torch.from_numpy(value) for name, value in stacked.items()},
        }
    )
    again = _run_stages(policy, replay, action_space="normalized")
    assert np.array_equal(
        again["actions"],
        _run_stages(policy, obs, action_space="normalized")["actions"],
    )
    response = action_generation_response(first, _server_args())
    record = response["data"][2]["model_inputs"]
    assert record["input_ids"] == obs.input_ids[2].tolist()
    assert record["state_mask"][0][0] is True
    packed = unpack_msgpack(
        pack_msgpack(
            action_generation_response(first, _server_args(), preserve_numpy=True)
        )
    )
    assert np.array_equal(
        packed["data"][0]["model_inputs"]["pixel_values"],
        inputs[0]["pixel_values"],
    )


def test_model_inputs_without_pixels_carry_their_fingerprint():
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.gr00t_n15_preprocess import (
        pixel_fingerprint,
    )

    policy = _tiny_policy()
    obs = _observation(batch=3)
    rollout = dict(
        action_space="normalized",
        sde_steps=[1],
        noise_seed=5,
        return_chains=True,
        return_log_probs=True,
        return_model_inputs=True,
    )
    full = _run_stages(policy, obs, **rollout)
    lean = _run_stages(policy, obs, **rollout, return_pixel_values=False)
    assert np.array_equal(full["actions"], lean["actions"])
    for key in ("chains", "log_probs"):
        assert np.array_equal(full["extras"][key], lean["extras"][key])
    expected = pixel_fingerprint(obs.pixel_values, 3).numpy()
    for i, (with_pixels, without) in enumerate(
        zip(full["extras"]["model_inputs"], lean["extras"]["model_inputs"])
    ):
        assert set(without) == set(with_pixels) - {"pixel_values"} | {
            "pixel_fingerprint"
        }
        assert np.array_equal(without["pixel_fingerprint"], expected[i])
        for name in set(without) - {"pixel_fingerprint"}:
            assert np.array_equal(without[name], with_pixels[name]), name
    record = action_generation_response(lean, _server_args())["data"][1]
    assert record["model_inputs"]["pixel_fingerprint"] == expected[1].tolist()


def test_denoise_stage_advertises_action_rollout():
    assert GR00TN15DenoiseStage.supports_action_rollout is True


# ===== M4 inference speedups: tier 1 is bitwise equal to the eager path =====


def _rlinf_flow_step(x_t, v_t, *, step, num_steps, sde):
    """Verbatim pre-M4 `flow_step_mean_std` (RLinf `sample_mean_var_val`)."""
    batch = x_t.shape[0]
    device = x_t.device
    idx = torch.tensor(step).expand(batch)
    timesteps = torch.linspace(0, 1, num_steps + 1, device=device, dtype=x_t.dtype)
    t_input = timesteps[idx][:, None, None].expand_as(x_t)
    delta = (timesteps[idx + 1] - timesteps[idx])[:, None, None].expand_as(x_t)
    x0_pred = x_t - v_t * t_input
    x1_pred = x_t + v_t * (1 - t_input)
    method = "eval" if sde is None or step not in sde.sde_steps else sde.noise_method
    if method == "eval":
        x0_weight = 1 - (t_input + delta)
        x1_weight = t_input + delta
        std = torch.zeros_like(t_input)
    elif method == "flow_sde":
        noise_level = torch.tensor(sde.noise_level).to(device)
        safe_t = torch.where(timesteps == 0, timesteps[1], timesteps)
        sigmas = noise_level * torch.sqrt((1 - timesteps) / safe_t)[:-1]
        sigma_i = sigmas[idx][:, None, None].expand_as(x_t)
        x0_weight = (
            torch.ones_like(t_input)
            - (t_input + delta)
            - sigma_i**2 * delta / (2 * (1 - t_input))
        )
        x1_weight = t_input + delta
        std = torch.sqrt(delta) * sigma_i
    else:
        noise_level = torch.tensor(sde.noise_level).to(device)
        cos_term = torch.cos(torch.pi * noise_level / 2).to(device)
        sin_term = torch.sin(torch.pi * noise_level / 2).to(device)
        x0_weight = (torch.ones_like(t_input) - (t_input + delta)) * cos_term
        x1_weight = t_input + delta
        std = (1 - (t_input + delta)) * sin_term
    return x0_pred * x0_weight + x1_pred * x1_weight, std


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("method", [None, "flow_sde", "flow_cps"])
def test_flow_step_factors_match_rlinf_bitwise(dtype, method):
    gen = torch.Generator().manual_seed(5)
    x, v = (torch.randn(3, 4, 6, generator=gen).to(dtype) for _ in range(2))
    sde = (
        None
        if method is None
        else GR00TN15SdeConfig(
            noise_method=method, noise_level=0.7, sde_steps=(0, 2, 3)
        )
    )
    for step in range(4):
        mean, std = flow_step_mean_std(x, v, step=step, num_steps=4, sde=sde)
        ref_mean, ref_std = _rlinf_flow_step(x, v, step=step, num_steps=4, sde=sde)
        assert torch.equal(mean, ref_mean) and torch.equal(std, ref_std)


def _padded_observation(
    batch: int, *, seq_len: int = 14, embodiment: list[int] | None = None, seed: int = 0
) -> GR00TN15Observation:
    """Left-padded rows of different lengths (the batch-longest prompt has no pad)."""
    gen = torch.Generator().manual_seed(seed)
    image_tokens = TINY.num_image_tokens
    ids = torch.randint(0, 50, (batch, seq_len), generator=gen)
    mask = torch.ones(batch, seq_len, dtype=torch.long)
    for b in range(batch):
        pad = b % 3
        mask[b, :pad] = 0
        ids[b, pad + 1 : pad + 1 + image_tokens] = TINY.image_token_index
    return GR00TN15Observation(
        prompt=[""] * batch,
        pixel_values=torch.rand(batch, 3, 28, 28, generator=gen) * 2 - 1,
        input_ids=ids,
        attention_mask=mask,
        state=torch.rand(batch, 1, TINY.max_state_dim, generator=gen),
        state_mask=torch.ones(batch, 1, TINY.max_state_dim, dtype=torch.bool),
        embodiment_id=torch.tensor(embodiment or [2] * batch),
        noise=torch.randn(batch, TINY.action_horizon, TINY.action_dim, generator=gen),
        step_noise=torch.randn(
            batch, 4, TINY.action_horizon, TINY.action_dim, generator=gen
        ),
        batch_size=batch,
        num_cameras=1,
    )


def _policy(dtype=torch.float32, perf: GR00TN15PerfConfig | None = None):
    core = _random_model().to(dtype)
    return GR00TN15PolicyModel(
        core, model_path="", device=torch.device("cpu"), perf=perf
    )


def _run_policy(policy, obs, *, sde, use_step_noise: bool, seed: int = 11):
    context = policy.encode_prefix(obs)
    generator = torch.Generator().manual_seed(seed)
    result = policy.sample_actions(
        context,
        noise=obs.noise,
        step_noise=obs.step_noise if use_step_noise else None,
        sde=sde,
        generator=generator,
        compute_value=True,
    )
    return {
        "vl_embs": context.vl_embs,
        "state_features": context.state_features,
        "backbone": context.backbone_features,
        "actions": result.actions,
        "chains": result.chains,
        "velocities": torch.stack(result.velocities, 1),
        "log_probs": result.log_probs,
        "value": result.value,
    }


_MODES = {
    "eval": (None, False),
    "rl_flow_sde_step_noise": (
        GR00TN15SdeConfig(
            noise_method="flow_sde", noise_level=0.5, sde_steps=(0, 1, 2, 3)
        ),
        True,
    ),
    "rl_flow_cps_generator": (
        GR00TN15SdeConfig(noise_method="flow_cps", noise_level=0.5, sde_steps=(1, 3)),
        False,
    ),
}


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("mode", sorted(_MODES))
@pytest.mark.parametrize("batch", [1, 4])
def test_tier1_outputs_are_bitwise_equal_to_eager(dtype, mode, batch):
    sde, use_step_noise = _MODES[mode]
    obs = _padded_observation(batch)
    eager = _run_policy(
        _policy(dtype, GR00TN15PerfConfig.eager()),
        obs,
        sde=sde,
        use_step_noise=use_step_noise,
    )
    fast = _run_policy(_policy(dtype), obs, sde=sde, use_step_noise=use_step_noise)
    for name, ref in eager.items():
        assert torch.equal(fast[name], ref), name


def test_backbone_plan_and_hoisted_velocity_match_per_call_paths():
    policy = _policy()
    core = policy.core
    obs = _padded_observation(3)
    backbone = core.forward_backbone(
        pixel_values=obs.pixel_values,
        input_ids=obs.input_ids,
        attention_mask=obs.attention_mask,
    )
    planned = core.forward_backbone(
        pixel_values=obs.pixel_values,
        input_ids=obs.input_ids,
        attention_mask=obs.attention_mask,
        plan=core.backbone_plan(
            input_ids=obs.input_ids,
            attention_mask=obs.attention_mask,
            device=torch.device("cpu"),
            dtype=torch.float32,
        ),
    )
    assert torch.equal(planned, backbone)
    head = core.action_head
    vl_embs = core.process_backbone(backbone)
    state_features = core.encode_state(obs.state, obs.embodiment_id)
    timestep = torch.full((3,), 500)
    kwargs = dict(
        vl_embs=vl_embs,
        state_features=state_features,
        x_t=obs.noise,
        timestep=timestep,
        embodiment_id=obs.embodiment_id,
    )
    hoisted = head.velocity(
        **kwargs,
        plan=head.prepare_denoise(vl_embs, obs.embodiment_id),
        action_tau=head.action_encoder.time_embedding(
            timestep, horizon=TINY.action_horizon, dtype=torch.float32
        ),
    )
    assert torch.equal(hoisted, head.velocity(**kwargs))


def test_step_tables_are_cached_per_shape_and_sde():
    policy = _policy()
    sde = GR00TN15SdeConfig(noise_method="flow_sde", sde_steps=(0,))
    a = policy.step_tables(batch=2, num_steps=4, sde=sde)
    assert policy.step_tables(batch=2, num_steps=4, sde=sde) is a
    assert policy.step_tables(batch=2, num_steps=4, sde=None) is not a
    assert a.timesteps.tolist() == [[0, 0], [250, 250], [500, 500], [750, 750]]
    assert a.action_tau.shape == (4, 2, TINY.action_horizon, TINY.input_embedding_dim)


class _ReplayingGraphRunner:
    """CPU stand-in for VLATensorGraphRunner: keeps the first `fn` per signature
    and replays it on later inputs, so request state baked into the closure
    (instead of read from the arguments) shows up as a mismatch."""

    def __init__(self):
        self.enabled = True
        self.entries = {}
        self.replays = 0

    def run(self, fn, inputs, *, key=None):
        signature = (key, tuple((tuple(t.shape), t.dtype) for t in inputs))
        if signature in self.entries:
            self.replays += 1
        captured = self.entries.setdefault(signature, fn)
        return tuple(captured(*(t.clone() for t in inputs)))


def test_graph_closures_read_only_their_arguments():
    sde, _ = _MODES["rl_flow_sde_step_noise"]
    reference = _policy(perf=GR00TN15PerfConfig.eager())
    policy = _policy(perf=GR00TN15PerfConfig(backbone_cuda_graph_min_repeats=1))
    policy._backbone_graphs = _ReplayingGraphRunner()
    policy._action_graphs = _ReplayingGraphRunner()
    for seed in (0, 1, 2):
        obs = _padded_observation(3, seed=seed)
        got = _run_policy(policy, obs, sde=sde, use_step_noise=True)
        want = _run_policy(reference, obs, sde=sde, use_step_noise=True)
        for name, ref in want.items():
            assert torch.equal(got[name], ref), (seed, name)
    assert policy._backbone_graphs.replays == 2
    assert policy._action_graphs.replays == 2


def test_backbone_graph_waits_for_repeated_signature_and_honors_request_flag():
    policy = _policy(perf=GR00TN15PerfConfig(backbone_cuda_graph_min_repeats=2))
    policy._backbone_graphs = _ReplayingGraphRunner()
    policy._action_graphs = _ReplayingGraphRunner()
    obs = _padded_observation(2)
    policy.encode_prefix(obs)
    assert not policy._backbone_graphs.entries
    policy.encode_prefix(obs)
    assert len(policy._backbone_graphs.entries) == 1
    policy.sample_actions(
        policy.encode_prefix(obs, use_cuda_graph=False),
        noise=obs.noise,
        use_cuda_graph=False,
    )
    assert policy._backbone_graphs.replays == 0
    assert not policy._action_graphs.entries


def test_cuda_graphs_are_off_on_cpu_and_require_hoisting():
    assert not _policy()._backbone_graphs.enabled
    assert not _policy()._action_graphs.enabled
    with pytest.raises(ValueError, match="require hoist_invariants"):
        GR00TN15PerfConfig(hoist_invariants=False).validate()
    with pytest.raises(ValueError, match="require hoist_invariants"):
        _tiny_pipeline_config(hoist_invariants=False)
    perf = _tiny_pipeline_config(
        enable_action_cuda_graph=False, enable_uniform_embodiment_gemm=True
    ).perf_config()
    assert not perf.action_cuda_graph and perf.backbone_cuda_graph
    assert perf.uniform_embodiment_gemm and not perf.torch_compile


# Public N1.5 widths with one layer per stack: GEMMs and buffers are the real sizes.
_GPU_ARCH = GR00TN15ArchConfig(
    vision_num_layers=1,
    llm_num_layers=1,
    vl_sa_num_layers=1,
    dit_num_layers=2,
    llm_vocab_size=1024,
    image_token_index=1000,
)


def _gpu_observation(batch: int, *, seq_len: int = 570) -> GR00TN15Observation:
    cfg = _GPU_ARCH
    gen = torch.Generator().manual_seed(batch)
    ids = torch.randint(0, 900, (batch, seq_len), generator=gen)
    mask = torch.ones(batch, seq_len, dtype=torch.long)
    for b in range(batch):
        pad = (b * 7) % 11
        mask[b, :pad] = 0
        ids[b, pad + 10 : pad + 10 + 2 * cfg.num_image_tokens] = cfg.image_token_index
    return GR00TN15Observation(
        prompt=[""] * batch,
        pixel_values=torch.rand(batch * 2, 3, 224, 224, generator=gen) * 2 - 1,
        input_ids=ids,
        attention_mask=mask,
        state=torch.rand(batch, 1, cfg.max_state_dim, generator=gen),
        state_mask=torch.ones(batch, 1, cfg.max_state_dim, dtype=torch.bool),
        embodiment_id=torch.full((batch,), 31),
        noise=torch.randn(batch, cfg.action_horizon, cfg.action_dim, generator=gen),
        step_noise=torch.randn(
            batch, 4, cfg.action_horizon, cfg.action_dim, generator=gen
        ),
        batch_size=batch,
        num_cameras=2,
    )


def _lru_counts(keys: list, capacity: int, min_repeats: int = 1) -> dict[str, int]:
    """Reference LRU over `keys`; a key is admitted on its `min_repeats`-th sighting."""
    entries, sightings = OrderedDict(), {}
    counts = {"captures": 0, "evictions": 0, "hits": 0, "hits_after_eviction": 0}
    captured_after_eviction = set()
    for key in keys:
        sightings[key] = sightings.get(key, 0) + 1
        if key in entries:
            entries.move_to_end(key)
            counts["hits"] += 1
            counts["hits_after_eviction"] += key in captured_after_eviction
            continue
        if sightings[key] < min_repeats:
            continue
        if len(entries) == capacity:
            entries.popitem(last=False)
            counts["evictions"] += 1
            captured_after_eviction.add(key)
        entries[key] = None
        counts["captures"] += 1
    return counts


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_graph_cache_eviction_keeps_every_replay_bitwise_equal_to_eager(monkeypatch):
    """Cycling more (SDE step, batch) signatures than the graph caches hold must not
    fault, and every replay, also of graphs captured after an eviction, stays bitwise
    equal to the eager path."""
    monkeypatch.setattr(
        core_mod,
        "_ATTENTION_BACKENDS",
        frozenset({AttentionBackendEnum.FA, AttentionBackendEnum.TORCH_SDPA}),
    )
    device = torch.device("cuda")
    core = build_core_model(
        _GPU_ARCH, device=device, dtype=torch.bfloat16, with_value_head=True
    )
    gen = torch.Generator(device=device).manual_seed(0)
    with torch.no_grad():
        for param in core.parameters():
            param.copy_(torch.randn(param.shape, generator=gen, device=device) * 0.02)
    perf = GR00TN15PerfConfig(
        action_cuda_graph_max_entries=4, backbone_cuda_graph_max_entries=2
    )
    fast = GR00TN15PolicyModel(core, model_path="", device=device, perf=perf)
    eager = GR00TN15PolicyModel(
        core, model_path="", device=device, perf=GR00TN15PerfConfig.eager()
    )
    rng = random.Random(0)
    # RLinf draws one SDE step per request; batch sizes change between phases.
    requests = [(batch, rng.randrange(4)) for batch in (1, 8, 32) for _ in range(25)]
    observations = {batch: _gpu_observation(batch) for batch, _ in requests}
    for batch, step in requests:
        sde = GR00TN15SdeConfig(noise_method="flow_sde", sde_steps=(step,))
        got = _run_policy(fast, observations[batch], sde=sde, use_step_noise=True)
        ref = _run_policy(eager, observations[batch], sde=sde, use_step_noise=True)
        torch.cuda.synchronize()
        for name, value in ref.items():
            assert torch.equal(got[name], value), (batch, step, name)

    action = _lru_counts(requests, capacity=4)
    backbone = _lru_counts([batch for batch, _ in requests], capacity=2, min_repeats=2)
    assert action["evictions"] > 0 and action["hits_after_eviction"] > 0
    assert backbone["evictions"] > 0 and backbone["hits_after_eviction"] > 0
    for name, expected in (("action", action), ("backbone", backbone)):
        info = fast.graph_cache_info()[name]
        assert (info.captures, info.evictions, info.hits, info.failures) == (
            expected["captures"],
            expected["evictions"],
            expected["hits"],
            0,
        ), name


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_tensor_graph_survives_the_cublas_workspace_release_of_an_eviction():
    """Evicting a graph resets it, and CUDAGraph.reset() frees torch's cached cuBLAS
    workspace of the capture stream; the graphs still cached must not be using it."""
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(0)
    weight = (torch.randn(1536, 1536, generator=gen, device=device) / 40).bfloat16()
    bias = torch.randn(1536, generator=gen, device=device).bfloat16()

    def fn(x: torch.Tensor) -> tuple[torch.Tensor]:
        for _ in range(4):
            x = F.linear(x, weight, bias).relu() + x
        return (x,)

    runner = VLATensorGraphRunner("test", enabled=True, max_entries=2)
    inputs = (torch.randn(128, 1536, generator=gen, device=device).bfloat16(),)
    runner.run(fn, inputs)
    # What an eviction's reset() and the next capture's empty_cache() do.
    torch._C._cuda_clearCublasWorkspaces()
    torch.cuda.empty_cache()
    for _ in range(3):
        inputs = (torch.randn(128, 1536, generator=gen, device=device).bfloat16(),)
        (got,) = runner.run(fn, inputs)
        torch.cuda.synchronize()
        assert torch.equal(got, fn(*inputs)[0])
    assert runner.cache_info().captures == 1


def test_tier2_uniform_embodiment_gemm_is_close_and_only_for_uniform_batches():
    obs = _padded_observation(3)
    eager = _run_policy(
        _policy(perf=GR00TN15PerfConfig.eager()), obs, sde=None, use_step_noise=False
    )
    tier2 = _policy(perf=GR00TN15PerfConfig(uniform_embodiment_gemm=True))
    assert tier2.encode_prefix(obs).uniform_category == 2
    fast = _run_policy(tier2, obs, sde=None, use_step_noise=False)
    for name, ref in eager.items():
        torch.testing.assert_close(fast[name], ref, rtol=1e-5, atol=1e-5)
    mixed = _padded_observation(3, embodiment=[2, 1, 2])
    assert tier2.encode_prefix(mixed).uniform_category is None


def test_stage_forwards_the_request_cuda_graph_flag(monkeypatch):
    policy = _tiny_policy()
    seen = []
    encode, sample = policy.encode_prefix, policy.sample_actions
    monkeypatch.setattr(
        policy,
        "encode_prefix",
        lambda obs, **kw: (seen.append(("prefix", kw)), encode(obs, **kw))[1],
    )
    monkeypatch.setattr(
        policy,
        "sample_actions",
        lambda ctx, **kw: (
            seen.append(("denoise", kw["use_cuda_graph"])),
            sample(ctx, **kw),
        )[1],
    )
    _run_stages(policy, _observation(batch=1), runtime={"cuda_graph": False})
    assert seen == [("prefix", {"use_cuda_graph": False}), ("denoise", False)]
    seen.clear()
    _run_stages(policy, _observation(batch=1))
    assert seen == [("prefix", {"use_cuda_graph": True}), ("denoise", True)]
