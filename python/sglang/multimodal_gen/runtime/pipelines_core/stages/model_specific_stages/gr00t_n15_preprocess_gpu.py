# SPDX-License-Identifier: Apache-2.0
"""GR00T N1.5 Eagle eval image chain on CUDA, bitwise equal to the CPU path.

The CPU reference is `gr00t_n15_preprocess.eagle_frames` followed by
`eagle_pixel_values`: uint8 -> /255 fp32 -> center crop -> torchvision
bilinear antialias resize -> (x*255) truncated to uint8 -> (x-127.5)/127.5.

The truncation turns any 1-ulp difference in the resize into a 1-LSB pixel
difference, because flat regions land on exact integers. So the device path
does not call the CUDA resize kernel; it replays the arithmetic of torch's CPU
kernel (`_upsample_bilinear2d_aa`, fp32):
- separable, horizontal pass first, fp32 intermediate, then vertical;
- per output, taps `xmin .. xmin+n-1` (the CPU's own index ranges), weights
  read back from the CPU kernel with one-hot probes;
- `acc = t0*w0`, then `acc += t_k*w_k` in ascending order. How that line is
  rounded depends on the CPU build: the AVX2/AVX512 kernels unroll it by four
  (the unrolled iterations round the product and the sum separately, the
  remainder iterations are FMAs); the non-vectorized build never fuses.
  `AccumulateMode` names both; `build_eagle_tables` checks the chosen one
  against the host CPU before it is used.
Both uint8 -> fp32 maps (/255 and the Eagle normalize) are 256-entry tables
computed with the CPU expressions; CUDA lowers a division by a scalar to a
multiply by the reciprocal, which differs for 126 of the 256 values.
"""

from __future__ import annotations

import enum
import functools

import msgspec
import numpy as np
import torch
import torch.nn.functional as F

_TABLE_SIZE = 256
# Unroll factor of `acc += t * w` in torch's AVX2/AVX512 CPU AA kernel (measured).
_CPU_UNROLL = 4


class AccumulateMode(enum.IntEnum):
    """Rounding of the CPU kernel's `acc += t * w`, per tap after the first."""

    UNROLLED_FMA = 0  # AVX2/AVX512 build: unrolled-by-4 iterations unfused, rest FMA
    UNFUSED = 1  # non-vectorized build: every iteration rounds product and sum


class AntialiasTaps(msgspec.Struct, frozen=True):
    """Source taps of one resized axis, as torch's CPU AA kernel iterates them."""

    index: torch.Tensor  # [out, K] int32, xmin + k (clamped past `count`)
    weight: torch.Tensor  # [out, K] fp32, zero past `count`
    count: torch.Tensor  # [out] int32, the kernel's xsize


class EagleImageTables(msgspec.Struct, frozen=True):
    """Device tables for one (input H, W) -> (S, S) Eagle image chain."""

    top: int
    left: int
    rows: AntialiasTaps
    cols: AntialiasTaps
    unit_lut: torch.Tensor  # [256] fp32, u / 255.0 as computed on CPU
    pixel_lut: torch.Tensor  # [256] fp32, (u - 127.5) / 127.5 as computed on CPU
    mode: AccumulateMode


def _cpu_tap_ranges(in_size: int, out_size: int) -> tuple[np.ndarray, np.ndarray]:
    """xmin / xsize of `_compute_indices_min_size_weights_aa` for fp32 input."""
    f32 = np.float32
    scale = f32(f32(in_size) / f32(out_size))
    support = scale if scale >= 1.0 else f32(1.0)
    max_size = int(np.ceil(float(support))) * 2 + 1
    xmin = np.zeros(out_size, np.int64)
    xsize = np.zeros(out_size, np.int64)
    for i in range(out_size):
        center = f32(float(scale) * (i + 0.5))
        xmin[i] = max(int(float(f32(center - support)) + 0.5), 0)
        hi = min(int(float(f32(center + support)) + 0.5), in_size)
        xsize[i] = min(max(hi - xmin[i], 0), max_size)
    return xmin, xsize


@functools.lru_cache(maxsize=16)
def cpu_antialias_taps(in_size: int, out_size: int) -> AntialiasTaps:
    """Taps of torch's CPU bilinear antialias resize along one axis (CPU tensors)."""
    eye = torch.eye(in_size, dtype=torch.float32)
    # The other axis keeps size 2: size-1 axes are ambiguous memory formats.
    probes = eye[:, None, None, :].expand(in_size, 1, 2, in_size).contiguous()
    dense = F.interpolate(
        probes, size=(2, out_size), mode="bilinear", align_corners=False, antialias=True
    )[:, 0, 0, :].T
    xmin, xsize = _cpu_tap_ranges(in_size, out_size)
    num_taps = int(xsize.max())
    index = torch.zeros(out_size, num_taps, dtype=torch.int32)
    weight = torch.zeros(out_size, num_taps, dtype=torch.float32)
    for row in range(out_size):
        cols = torch.arange(int(xmin[row]), int(xmin[row] + xsize[row]))
        outside = dense[row].clone()
        outside[cols] = 0
        if bool(outside.any()):
            raise ValueError(
                f"CPU AA weights of row {row} ({in_size}->{out_size}) fall outside "
                f"the derived range [{xmin[row]}, {xmin[row] + xsize[row]})"
            )
        index[row, : len(cols)] = cols.to(torch.int32)
        index[row, len(cols) :] = int(cols[-1])
        weight[row, : len(cols)] = dense[row, cols]
    return AntialiasTaps(
        index=index, weight=weight, count=torch.from_numpy(xsize).to(torch.int32)
    )


def cpu_unit_lut() -> torch.Tensor:
    return torch.arange(_TABLE_SIZE, dtype=torch.uint8).to(torch.float32) / 255.0


def cpu_pixel_lut() -> torch.Tensor:
    return (
        torch.arange(_TABLE_SIZE, dtype=torch.uint8).to(torch.float32) - 127.5
    ) / 127.5


def _to(taps: AntialiasTaps, device: torch.device) -> AntialiasTaps:
    return AntialiasTaps(
        index=taps.index.to(device),
        weight=taps.weight.to(device),
        count=taps.count.to(device),
    )


def eagle_tables(
    height: int,
    width: int,
    *,
    crop_scale: float,
    image_size: int,
    device: torch.device,
    mode: AccumulateMode,
) -> EagleImageTables:
    """Tables for one input size and accumulate mode, without the host check."""
    crop_h, crop_w = height, width
    if crop_scale < 1.0:
        crop_h, crop_w = int(height * crop_scale), int(width * crop_scale)
    return EagleImageTables(
        # torchvision center_crop offsets.
        top=int(round((height - crop_h) / 2.0)),
        left=int(round((width - crop_w) / 2.0)),
        rows=_to(cpu_antialias_taps(crop_h, image_size), device),
        cols=_to(cpu_antialias_taps(crop_w, image_size), device),
        unit_lut=cpu_unit_lut().to(device),
        pixel_lut=cpu_pixel_lut().to(device),
        mode=mode,
    )


def _check_frames(height: int, width: int) -> torch.Tensor:
    """Noise plus flat levels: flat regions are where a wrong rounding shows."""
    gen = torch.Generator().manual_seed(0)
    noise = torch.randint(
        0, 256, (2, 3, height, width), dtype=torch.uint8, generator=gen
    )
    levels = (torch.arange(24) * 11 % 256).to(torch.uint8).reshape(8, 3, 1, 1)
    return torch.cat([noise, levels.expand(8, 3, height, width)])


def build_eagle_tables(
    height: int,
    width: int,
    *,
    crop_scale: float,
    image_size: int,
    device: torch.device,
) -> EagleImageTables | None:
    """Tables whose output matches this host's CPU path on check frames, else None."""
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.gr00t_n15_preprocess import (
        eagle_frames,
    )

    frames = _check_frames(height, width)
    expected = eagle_frames(frames, crop_scale=crop_scale, image_size=image_size)
    for mode in AccumulateMode:
        try:
            tables = eagle_tables(
                height,
                width,
                crop_scale=crop_scale,
                image_size=image_size,
                device=device,
                mode=mode,
            )
        except ValueError:
            return None
        out = eagle_frames_cuda(frames.to(device), tables, image_size=image_size)
        if torch.equal(out.cpu(), expected):
            return tables
    return None


@functools.cache
def _eagle_frames_kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def accumulate(acc, value, weight, tap, count, MODE: tl.constexpr):
        # Needs enable_fp_fusion=False, or `acc + value * weight` becomes an FMA.
        if MODE == 0:
            # The unrolled-by-4 part of the CPU loop: taps 1 .. 4*((count-1)//4).
            unfused = tap <= ((count - 1) // 4) * 4
            stepped = tl.where(
                unfused, acc + value * weight, tl.fma(value, weight, acc)
            )
        else:
            stepped = acc + value * weight
        return tl.where(tap < count, stepped, acc)

    @triton.jit
    def kernel(
        src_ptr,
        out_ptr,
        unit_lut_ptr,
        pixel_lut_ptr,
        row_idx_ptr,
        row_w_ptr,
        row_count_ptr,
        col_idx_ptr,
        col_w_ptr,
        col_count_ptr,
        stride_n,
        stride_c,
        stride_h,
        stride_w,
        top,
        left,
        num_channels,
        out_size,
        ROW_TAPS: tl.constexpr,
        COL_TAPS: tl.constexpr,
        MODE: tl.constexpr,
        PIXELS: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        plane = tl.program_id(0).to(tl.int64)
        frame = plane // num_channels
        channel = plane % num_channels
        offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < out_size * out_size
        out_row = offs // out_size
        out_col = offs % out_size
        row_count = tl.load(row_count_ptr + out_row, mask=mask, other=1)
        col_count = tl.load(col_count_ptr + out_col, mask=mask, other=1)
        base = src_ptr + frame * stride_n + channel * stride_c
        for kr in tl.static_range(ROW_TAPS):
            src_row = tl.load(row_idx_ptr + out_row * ROW_TAPS + kr, mask=mask, other=0)
            w_row = tl.load(row_w_ptr + out_row * ROW_TAPS + kr, mask=mask, other=0.0)
            row_base = base + (top + src_row).to(tl.int64) * stride_h
            for kc in tl.static_range(COL_TAPS):
                src_col = tl.load(
                    col_idx_ptr + out_col * COL_TAPS + kc, mask=mask, other=0
                )
                w_col = tl.load(
                    col_w_ptr + out_col * COL_TAPS + kc, mask=mask, other=0.0
                )
                byte = tl.load(
                    row_base + (left + src_col).to(tl.int64) * stride_w,
                    mask=mask,
                    other=0,
                )
                unit = tl.load(unit_lut_ptr + byte.to(tl.int32), mask=mask, other=0.0)
                if kc == 0:
                    horizontal = unit * w_col
                else:
                    horizontal = accumulate(
                        horizontal, unit, w_col, kc, col_count, MODE
                    )
            if kr == 0:
                vertical = horizontal * w_row
            else:
                vertical = accumulate(vertical, horizontal, w_row, kr, row_count, MODE)
        # (x * 255).to(uint8) truncates toward zero, like the CPU cast.
        pixel = (vertical * 255.0).to(tl.uint8)
        if PIXELS:
            value = tl.load(pixel_lut_ptr + pixel.to(tl.int32), mask=mask, other=0.0)
            tl.store(out_ptr + plane * out_size * out_size + offs, value, mask=mask)
        else:
            tl.store(out_ptr + plane * out_size * out_size + offs, pixel, mask=mask)

    return kernel


def _run_eagle_kernel(
    frames: torch.Tensor,
    tables: EagleImageTables,
    *,
    image_size: int,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    if frames.dtype != torch.uint8 or frames.device.type != "cuda":
        raise ValueError(
            f"GR00T N1.5 device preprocessing expects CUDA uint8 frames, got "
            f"{frames.dtype} on {frames.device}"
        )
    num_frames, num_channels = frames.shape[:2]
    out = torch.empty(
        num_frames,
        num_channels,
        image_size,
        image_size,
        dtype=out_dtype,
        device=frames.device,
    )
    if num_frames == 0:
        return out
    block = 1024
    grid = (num_frames * num_channels, -(-image_size * image_size // block))
    _eagle_frames_kernel()[grid](
        frames,
        out,
        tables.unit_lut,
        tables.pixel_lut,
        tables.rows.index,
        tables.rows.weight,
        tables.rows.count,
        tables.cols.index,
        tables.cols.weight,
        tables.cols.count,
        *frames.stride(),
        tables.top,
        tables.left,
        num_channels,
        image_size,
        ROW_TAPS=tables.rows.index.shape[1],
        COL_TAPS=tables.cols.index.shape[1],
        MODE=int(tables.mode),
        PIXELS=out_dtype == torch.float32,
        BLOCK=block,
        enable_fp_fusion=False,
    )
    return out


def eagle_frames_cuda(
    frames: torch.Tensor, tables: EagleImageTables, *, image_size: int
) -> torch.Tensor:
    """[N, C, H, W] uint8 on CUDA (any strides) -> [N, C, S, S] uint8 frames."""
    return _run_eagle_kernel(
        frames, tables, image_size=image_size, out_dtype=torch.uint8
    )


def eagle_pixel_values_cuda(
    frames: torch.Tensor, tables: EagleImageTables, *, image_size: int
) -> torch.Tensor:
    """[N, C, H, W] uint8 on CUDA -> [N, C, S, S] fp32 Eagle pixels, in one pass."""
    return _run_eagle_kernel(
        frames, tables, image_size=image_size, out_dtype=torch.float32
    )


__all__ = [
    "AccumulateMode",
    "AntialiasTaps",
    "EagleImageTables",
    "build_eagle_tables",
    "cpu_antialias_taps",
    "cpu_pixel_lut",
    "cpu_unit_lut",
    "eagle_frames_cuda",
    "eagle_pixel_values_cuda",
    "eagle_tables",
]
