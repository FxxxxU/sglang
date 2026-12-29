# SPDX-License-Identifier: Apache-2.0
"""GR00T N1.5 offline parity against RLinf/HF reference dumps.

Compares this port with `ref_bf16` (RLinf HF rollout, bf16, flash-attn 2) and
`ref_fp32` (same model in fp32), and the two references with each other.

Dump layout (one directory):
  obs.safetensors        main_images/wrist_images uint8 [B,H,W,3], states fp32 [B,8]
  obs_meta.json          {"task_descriptions": [...]}
  ref_{bf16,fp32}.safetensors        model inputs, intermediates, outputs
  ref_{bf16,fp32}_extra.safetensors  optional taps (vision_out, mlp1_out, vlln_out, ...)

Starts:
  raw           obs -> server preprocessor -> model (full path)
  preprocessed  dumped pixel_values/input_ids/attention_mask/state -> model
  isolated      every stage fed the reference's own inputs (per-op error)

Usage:
  python gr00t_n15_parity.py --ckpt <dir> --dumps <dir> \
      [--value-head value_head.safetensors] [--tokenizer <eagle dir>] [--out report.json]

Needs the SGLang diffusion runtime importable (attention goes through
`LocalAttention`); on ImportError of the GR00T modules alone they are loaded
from this source tree by path.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file

_ROOT = Path(__file__).resolve().parents[3]  # .../sglang/multimodal_gen
_MODULES = (
    ("runtime.models.vlas.gr00t_n15_core", "runtime/models/vlas/gr00t_n15_core.py"),
    (
        "runtime.pipelines_core.stages.model_specific_stages.gr00t_n15_preprocess",
        "runtime/pipelines_core/stages/model_specific_stages/gr00t_n15_preprocess.py",
    ),
    ("runtime.models.vlas.gr00t_n15_policy", "runtime/models/vlas/gr00t_n15_policy.py"),
)


def _import_gr00t():
    prefix = "sglang.multimodal_gen."
    try:
        return tuple(importlib.import_module(prefix + name) for name, _ in _MODULES)
    except ImportError:
        pass
    loaded = []
    for name, rel in _MODULES:
        spec = importlib.util.spec_from_file_location(prefix + name, _ROOT / rel)
        module = importlib.util.module_from_spec(spec)
        sys.modules[prefix + name] = module
        spec.loader.exec_module(module)
        loaded.append(module)
    return tuple(loaded)


core_mod, prep_mod, policy_mod = _import_gr00t()

from sglang.multimodal_gen.runtime.managers.forward_context import (  # noqa: E402
    set_forward_context,
)
from sglang.multimodal_gen.runtime.server_args import (  # noqa: E402
    ServerArgs,
    set_global_server_args,
)


def compare(ours: torch.Tensor, ref: torch.Tensor) -> dict:
    a = ours.detach().cpu()
    b = ref.detach().cpu()
    if a.shape != b.shape:
        return {"error": f"shape {tuple(a.shape)} vs {tuple(b.shape)}"}
    diff = (a.double() - b.double()).abs()
    ref_max = float(b.double().abs().max())
    same_dtype = a.to(b.dtype) if a.is_floating_point() == b.is_floating_point() else a
    return {
        "max_abs": float(diff.max()),
        "max_rel": float(diff.max()) / ref_max if ref_max > 0 else float(diff.max()),
        "mismatch_frac": float((diff > 0).double().mean()),
        "bit_exact": bool(torch.equal(same_dtype, b)),
    }


def _raw_request(dumps: Path, ref: dict) -> dict:
    obs = load_file(str(dumps / "obs.safetensors"))
    meta = json.loads((dumps / "obs_meta.json").read_text())
    return {
        "prompt": list(meta["task_descriptions"]),
        "images": {"image": obs["main_images"], "wrist_image": obs["wrist_images"]},
        "state": obs["states"],
        "noise": ref["noise_init"].float(),
        "step_noise": torch.stack(
            [ref[f"noise_step_{i}"] for i in range(4)], 1
        ).float(),
    }


def _preprocessed_request(ref: dict) -> dict:
    keys = (
        "pixel_values",
        "input_ids",
        "attention_mask",
        "state",
        "state_mask",
        "embodiment_id",
    )
    request = {k: ref[k] for k in keys}
    request["noise"] = ref["noise_init"].float()
    request["step_noise"] = torch.stack(
        [ref[f"noise_step_{i}"] for i in range(4)], 1
    ).float()
    return request


def run_model(
    policy, decoder, observation, *, chunk_size: int, with_value: bool
) -> dict:
    context = policy.encode_prefix(observation)
    result = policy.sample_actions(
        context,
        noise=observation.noise,
        step_noise=observation.step_noise,
        compute_value=with_value,
    )
    core = policy.core
    pixels = observation.pixel_values.to(policy.device, dtype=policy.dtype)
    out = {
        "pixel_values": observation.pixel_values.to(torch.bfloat16),
        "input_ids": observation.input_ids,
        "attention_mask": observation.attention_mask,
        "state": observation.state.to(torch.bfloat16),
        "state_mask": observation.state_mask,
        "embodiment_id": observation.embodiment_id,
        "backbone_hidden": context.backbone_features,
        "vl_embs": context.vl_embs,
        "state_features": context.state_features,
        "action_norm": result.actions.float(),
        "extra:vision_out": core.vision(pixels),
        "extra:mlp1_out": core.encode_images(pixels),
        "extra:vlln_out": core.action_head.vlln(context.backbone_features),
    }
    for i in range(result.chains.shape[1]):
        out[f"x_t_{i}"] = result.chains[:, i]
    for i, v in enumerate(result.velocities):
        out[f"v_t_{i}"] = v
    decoded = decoder.decode(result.actions.float())
    for key, value in decoded.items():
        out[f"extra:unnorm.action.{key}"] = value
    out["action_env"] = torch.from_numpy(
        prep_mod.libero_env_action(decoder.concat(decoded), chunk_size=chunk_size)
    )
    if result.value is not None:
        out["value"] = result.value[:, None]
    return out


@torch.no_grad()
def run_isolated(
    policy, decoder, ref: dict, *, chunk_size: int, with_value: bool
) -> dict:
    """Each stage consumes the reference's input to that stage."""
    core, dev, dt = policy.core, policy.device, policy.dtype
    emb = ref["embodiment_id"].to(dev)
    vl_embs = ref["vl_embs"].to(dev)
    state_features = ref["state_features"].to(dev)
    context = policy_mod.GR00TN15Context(
        vl_embs=vl_embs, state_features=state_features, embodiment_id=emb
    )
    pixels = ref["pixel_values"].to(dev)
    out = {
        "extra:vision_out": core.vision(pixels),
        "extra:mlp1_out": core.encode_images(pixels),
        "backbone_hidden": core.forward_backbone(
            pixel_values=pixels,
            input_ids=ref["input_ids"].to(dev),
            attention_mask=ref["attention_mask"].to(dev),
        ),
        "vl_embs": core.process_backbone(ref["backbone_hidden"].to(dev)),
        "state_features": core.encode_state(ref["state"].to(dev), emb),
    }
    batch = vl_embs.shape[0]
    for i in range(4):
        timestep = policy_mod.timestep_bucket(
            i, num_steps=4, buckets=core.cfg.num_timestep_buckets, batch_size=batch
        ).to(dev)
        x_t = ref[f"x_t_{i}"].to(dev, dtype=dt)
        v_t = policy.denoise_step(context, x_t, timestep)
        out[f"v_t_{i}"] = v_t
        out[f"x_t_{i + 1}"], _ = policy_mod.flow_step_mean_std(
            x_t, ref[f"v_t_{i}"].to(dev, dtype=dt), step=i, num_steps=4, sde=None
        )
    decoded = decoder.decode(ref["action_norm"])
    for key, value in decoded.items():
        out[f"extra:unnorm.action.{key}"] = value
    out["action_env"] = torch.from_numpy(
        prep_mod.libero_env_action(decoder.concat(decoded), chunk_size=chunk_size)
    )
    if with_value:
        out["value"] = core.action_head.value(vl_embs, state_features)[:, None]
    return out


def _lookup(name: str, ref: dict, extra: dict) -> torch.Tensor | None:
    if name.startswith("extra:"):
        return extra.get(name[len("extra:") :])
    return ref.get(name)


def _table(ours: dict, refs: dict[str, tuple[dict, dict]]) -> dict:
    rows = {}
    for name, tensor in ours.items():
        row = {}
        for tag, (ref, extra) in refs.items():
            target = _lookup(name, ref, extra)
            if target is not None:
                row[f"vs_{tag}"] = compare(tensor, target)
        rows[name] = row
    return rows


def _ref_vs_ref(names, bf16, fp32) -> dict:
    rows = {}
    for name in names:
        a, b = _lookup(name, *bf16), _lookup(name, *fp32)
        if a is not None and b is not None:
            rows[name] = compare(a, b)
    return rows


def _print(title: str, rows: dict, ref_rows: dict) -> None:
    print(f"\n== {title} ==")
    print(
        f"{'tensor':30s} {'ours-bf16 max_abs':>18s} {'rel':>9s} {'exact':>5s} "
        f"{'ours-fp32 max_abs':>18s} {'rel':>9s} {'bf16-fp32 max_abs':>18s} {'rel':>9s}"
    )
    for name, row in rows.items():
        b = row.get("vs_ref_bf16", {})
        f = row.get("vs_ref_fp32", {})
        r = ref_rows.get(name, {})

        def fmt(d, key, width):
            v = d.get(key)
            return f"{v:{width}.3e}" if isinstance(v, float) else f"{'-':>{width}s}"

        print(
            f"{name:30s} {fmt(b, 'max_abs', 18)} {fmt(b, 'max_rel', 9)} "
            f"{str(b.get('bit_exact', '-')):>5s} {fmt(f, 'max_abs', 18)} {fmt(f, 'max_rel', 9)} "
            f"{fmt(r, 'max_abs', 18)} {fmt(r, 'max_rel', 9)}"
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--dumps", required=True)
    ap.add_argument(
        "--value-head", default=None, help="value head safetensors (RLinf key names)"
    )
    ap.add_argument("--tokenizer", default=None, help="Eagle 2.5 tokenizer dir")
    ap.add_argument("--starts", default="raw,preprocessed,isolated")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    dumps = Path(args.dumps)
    # LocalAttention resolves its backend from the global server args.
    set_global_server_args(ServerArgs(model_path=args.ckpt))
    load = lambda name: (
        load_file(str(dumps / name)) if (dumps / name).exists() else {}
    )  # noqa: E731
    refs = {
        "ref_bf16": (load("ref_bf16.safetensors"), load("ref_bf16_extra.safetensors")),
        "ref_fp32": (load("ref_fp32.safetensors"), load("ref_fp32_extra.safetensors")),
    }
    ref = refs["ref_bf16"][0]
    device = torch.device(args.device)
    policy = policy_mod.GR00TN15PolicyModel.load(
        args.ckpt, device=device, value_head_path=args.value_head
    )
    with_value = policy.core.action_head.value_head is not None
    proc_cfg = prep_mod.GR00TN15ProcessorConfig()
    preprocessor = prep_mod.GR00TN15Preprocessor(
        proc_cfg,
        model_path=args.ckpt,
        tokenizer_path=policy_mod.resolve_tokenizer_path(args.ckpt, args.tokenizer),
    )
    decoder = prep_mod.GR00TN15ActionDecoder(preprocessor.action_stats)
    chunk = ref["action_env"].shape[1]

    report = {}
    with set_forward_context(current_timestep=0, attn_metadata=None):
        _run_starts(
            args, policy, preprocessor, decoder, refs, dumps, chunk, with_value, report
        )
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2))
        print(f"\nwrote {args.out}")


def _run_starts(
    args, policy, preprocessor, decoder, refs, dumps, chunk, with_value, report
):
    ref = refs["ref_bf16"][0]
    for start in args.starts.split(","):
        if start == "isolated":
            ours = run_isolated(
                policy, decoder, ref, chunk_size=chunk, with_value=with_value
            )
        else:
            request = (
                _raw_request(dumps, ref)
                if start == "raw"
                else _preprocessed_request(ref)
            )
            observation = preprocessor(request)
            ours = run_model(
                policy, decoder, observation, chunk_size=chunk, with_value=with_value
            )
        rows = _table(ours, refs)
        ref_rows = _ref_vs_ref(ours.keys(), refs["ref_bf16"], refs["ref_fp32"])
        # value heads are re-initialized per dtype in RLinf, so fp32 value is not comparable.
        for row in (rows.get("value", {}),):
            row.pop("vs_ref_fp32", None)
        ref_rows.pop("value", None)
        _print(start, rows, ref_rows)
        report[start] = {"ours": rows, "ref_bf16_vs_ref_fp32": ref_rows}


if __name__ == "__main__":
    main()
