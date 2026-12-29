# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Callable, Iterator

import msgspec
import torch

from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang.multimodal_gen.runtime.vla.cuda_graph import (
    VLAGraphCacheInfo,
    _BoundedCaptureCache,
)
from sglang.srt.distributed.device_communicators.pynccl_allocator import (
    set_graph_pool_id,
)
from sglang.srt.model_executor.runner_utils.pool import (
    get_or_create_global_graph_memory_pool,
)

logger = init_logger(__name__)


@contextmanager
def _graph_pool_cublas_workspace() -> Iterator[None]:
    """Make a capture allocate its cuBLAS workspace in the graph pool.

    torch caches one cuBLAS workspace per (handle, stream) and a captured GEMM bakes
    its address in. ``CUDAGraph.reset()`` frees the cached workspace of its capture
    stream, so evicting one graph would free the workspace the other graphs captured
    on that stream still use; the next capture's ``empty_cache`` then unmaps it.
    Clearing the cache around the capture is what
    ``torch._inductor.cudagraph_trees.clear_cublas_manager`` does.
    """
    torch._C._cuda_clearCublasWorkspaces()
    try:
        yield
    finally:
        torch._C._cuda_clearCublasWorkspaces()


class _CapturedTensorGraph(msgspec.Struct):
    graph: torch.cuda.CUDAGraph
    static_inputs: tuple[torch.Tensor, ...]
    static_outputs: tuple[torch.Tensor, ...]


class VLATensorGraphRunner:
    """CUDA graphs of a function of tensors, keyed by the input shapes and ``key``.

    Every call copies ``inputs`` into the graph's static buffers, so ``fn`` must
    read its tensors only from its arguments (anything else is baked in by
    address). The returned tensors are overwritten by the next replay.
    """

    def __init__(self, name: str, *, enabled: bool, max_entries: int):
        self.name = name
        self.enabled = enabled and max_entries > 0
        self._cache = _BoundedCaptureCache(name, max_entries, evict_on_miss=True)
        self._disabled_signatures: set[Any] = set()
        self._capture_stream: torch.cuda.Stream | None = None
        self._graph_pool: Any = None

    def cache_info(self) -> VLAGraphCacheInfo:
        return self._cache.info()

    def clear(self) -> None:
        self._cache.clear()
        self._disabled_signatures.clear()

    def _capture(
        self,
        fn: Callable[..., tuple[torch.Tensor, ...]],
        inputs: tuple[torch.Tensor, ...],
    ) -> _CapturedTensorGraph:
        device = inputs[0].device
        device_module = torch.get_device_module(device)
        if self._capture_stream is None:
            self._capture_stream = device_module.Stream(device=device)
        if self._graph_pool is None:
            self._graph_pool = get_or_create_global_graph_memory_pool(device_module)
            set_graph_pool_id(self._graph_pool)
        static_inputs = tuple(t.detach().clone() for t in inputs)
        # Warm up lazy kernels, workspaces and first-sight fusion checks.
        device_module.synchronize()
        with device_module.stream(self._capture_stream):
            fn(*static_inputs)
        self._capture_stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with (
            _graph_pool_cublas_workspace(),
            device_module.graph(
                cuda_graph=graph, pool=self._graph_pool, stream=self._capture_stream
            ),
        ):
            static_outputs = tuple(fn(*static_inputs))
        self._capture_stream.synchronize()
        logger.info(
            "Captured VLA %s CUDA graph for %s",
            self.name,
            [tuple(t.shape) for t in inputs],
        )
        return _CapturedTensorGraph(
            graph=graph, static_inputs=static_inputs, static_outputs=static_outputs
        )

    def run(
        self,
        fn: Callable[..., tuple[torch.Tensor, ...]],
        inputs: tuple[torch.Tensor, ...],
        *,
        key: Any = None,
    ) -> tuple[torch.Tensor, ...]:
        if not self.enabled or not inputs or inputs[0].device.type != "cuda":
            return tuple(fn(*inputs))
        signature = (key, tuple((tuple(t.shape), t.dtype) for t in inputs))
        if signature in self._disabled_signatures:
            return tuple(fn(*inputs))
        try:
            captured = self._cache.get(signature)
            if captured is None:
                self._cache.prepare_admission(signature)
                captured = self._capture(fn, inputs)
                self._cache.put(signature, captured)
            for static, value in zip(captured.static_inputs, inputs, strict=True):
                static.copy_(value)
            captured.graph.replay()
            return captured.static_outputs
        except Exception:
            self._disabled_signatures.add(signature)
            self._cache.discard(signature)
            self._cache.mark_failure()
            logger.warning(
                "VLA %s CUDA graph disabled for signature %s",
                self.name,
                signature,
                exc_info=True,
            )
            return tuple(fn(*inputs))
