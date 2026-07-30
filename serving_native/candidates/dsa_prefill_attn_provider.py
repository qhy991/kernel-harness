"""API-v1 infini_kernel provider for GLM-5.2 dsa_prefill_attn (flashmla_kv).

Selected only for the exact production prefill ABI at the three measured
buckets (M1024, M2048, M4096) under CUDA-graph capture.

The selected variant is b3_b5_native_exact, NOT the decode-accepted
p1_consumer_scale. A paired three-arm ablation showed p1 = b3_b5 + consumer
scale gather is 1.6-2.0% SLOWER than b3_b5 alone at every prefill bucket, and
at M1024 that difference is what separates 1.046 from a sub-floor 1.029.

Point SGLang at this file:

    export SGLANG_GLM52_OPT=1
    export SGLANG_GLM52_OPT_PROFILE=hotspot_candidates
    export SGLANG_GLM52_OPT_OPS=dsa_prefill_attn
    export SGLANG_GLM52_OPT_M_BUCKETS='dsa_prefill_attn:1024|2048|4096'
    export SGLANG_GLM52_HOTSPOT_MODULE=<abs path to this file>
    # serve with --dsa-prefill-backend flashmla_kv

Compilation happens at import time and every output buffer is allocated in
initialize(), so neither ever lands inside a captured graph or a timed region.
"""

from __future__ import annotations

import os
from pathlib import Path

import torch

INFINI_KERNEL_API_VERSION = 1

_VARIANT = os.environ.get("GLM52_DSA_PREFILL_VARIANT", "b3_b5_native_exact").strip()
_SUPPORTED_M = (1024, 2048, 4096)
_NUM_HEADS = 64
_HEAD_DIM_V = 512
_NUM_SM_PARTS = 148

_HARNESS_ROOT = Path(__file__).resolve().parents[2]
if str(_HARNESS_ROOT) not in os.sys.path:
    os.sys.path.insert(0, str(_HARNESS_ROOT))

from serving_native.build_dsa_prefill_attn import build_module  # noqa: E402

_EXTENSION, PROVIDER_INFO = build_module(_VARIANT, verbose=False)
PROVIDER_INFO = dict(PROVIDER_INFO)
PROVIDER_INFO.update(
    {
        "api_version": INFINI_KERNEL_API_VERSION,
        "op": "dsa_prefill_attn",
        "supported_m": list(_SUPPORTED_M),
        "graph_only": True,
    }
)

_BUFFERS: dict[tuple[int, int], dict[str, torch.Tensor]] = {}


def initialize(gpu_id: int | None = None) -> None:
    """API-v1 hook: allocate every output buffer before any capture.

    This must not be left to the first call. The spec is ``graph_only``, so an
    eager warmup forward *declines* before reaching the provider -- the callback
    is first entered during capture, where allocating would bind the buffer to
    that graph's private memory pool. Allocating all supported buckets here is
    the only point at which the device is owned and capture is not active.
    """
    device = torch.device(
        "cuda", gpu_id if gpu_id is not None else torch.cuda.current_device()
    )
    for m in _SUPPORTED_M:
        _allocate(m, device)
    return None


def _allocate(m: int, device: torch.device) -> dict[str, torch.Tensor]:
    key = (m, device.index if device.index is not None else 0)
    cached = _BUFFERS.get(key)
    if cached is not None:
        return cached
    total_splits = m + _NUM_SM_PARTS
    cached = {
        "out": torch.empty(
            (m, 1, _NUM_HEADS, _HEAD_DIM_V), device=device, dtype=torch.bfloat16
        ),
        "lse": torch.empty((m, 1, _NUM_HEADS), device=device, dtype=torch.float32),
        "lse_accum": torch.empty(
            (total_splits, 1, _NUM_HEADS), device=device, dtype=torch.float32
        ),
        "o_accum": torch.empty(
            (total_splits, 1, _NUM_HEADS, _HEAD_DIM_V),
            device=device,
            dtype=torch.float32,
        ),
    }
    _BUFFERS[key] = cached
    return cached


def _buffers(m: int, device: torch.device) -> dict[str, torch.Tensor]:
    key = (m, device.index if device.index is not None else 0)
    cached = _BUFFERS.get(key)
    if cached is not None:
        return cached
    if torch.cuda.is_current_stream_capturing():
        # Binding a fresh buffer to the capturing graph's private pool would tie
        # its lifetime to that graph. initialize() is the contract; a miss here
        # means it never ran for this device.
        raise RuntimeError(
            f"dsa_prefill_attn provider reached capture without warm buffers for M={m}"
        )
    return _allocate(m, device)


def flashmla_sparse_prefill(
    *,
    q: torch.Tensor,
    k_cache: torch.Tensor,
    cache_seqlens: torch.Tensor,
    head_dim_v: int,
    tile_scheduler_metadata: torch.Tensor,
    num_splits: torch.Tensor,
    softmax_scale: float,
    indices: torch.Tensor,
    block_table: torch.Tensor,
    is_fp8_kvcache: bool,
):
    """Production-signature callback: returns the stock ``(out, lse)`` pair.

    ``cache_seqlens`` and ``block_table`` are part of the frozen signature but
    unused by the sparse path, exactly as in stock: the scheduler metadata
    already encodes the per-token top-k extent.
    """
    del cache_seqlens, block_table, is_fp8_kvcache, head_dim_v, softmax_scale
    m = int(q.shape[0])
    buffers = _buffers(m, q.device)
    _EXTENSION.launch(
        q,
        k_cache,
        indices,
        tile_scheduler_metadata,
        num_splits,
        buffers["out"],
        buffers["lse"],
        buffers["lse_accum"],
        buffers["o_accum"],
    )
    return buffers["out"], buffers["lse"]
