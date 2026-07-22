"""Guarded isolated FlashMLA V32 page-64 candidate."""

from __future__ import annotations

import ctypes
import hashlib
import os
from pathlib import Path

import torch

# Load the production FlashMLA DSO first, then register the experiment with
# RTLD_LOCAL.  torch.ops.load_library uses RTLD_GLOBAL and would allow the
# experiment's weak FlashMLA symbols to interpose on the stock reference.
import sgl_kernel.flash_mla as _stock_flash_mla  # noqa: F401


HERE = Path(__file__).resolve().parent
LIBRARY = HERE / "artifacts" / "flashmla_goal04_page64_ops.so"
FLASHMLA_BASE = "05e26647fe840b8baedae486c2d86d5ce4efeb7c"
FLASHMLA_COMMIT = "5fa2b1f63aa74a72f2db0e3797ee0ffa867d38cd"
OPERATOR_NAMESPACE = "sgl_kernel_goal04_page64"

if not LIBRARY.is_file():
    raise FileNotFoundError(f"isolated FlashMLA extension is missing: {LIBRARY}")
_candidate_handle = ctypes.CDLL(
    str(LIBRARY), mode=os.RTLD_NOW | os.RTLD_LOCAL
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_supported(inputs, runtime) -> bool:
    """Static, graph-safe oracle for the only source-specialized ABI."""
    q = inputs["q"]
    kv = inputs["kv_cache"]
    cache_seqlens = inputs["cache_seqlens"]
    indices = inputs["indices"]
    block_table = inputs["block_table"]
    metadata = inputs["tile_scheduler_metadata"]
    splits = inputs["num_splits"]
    m = q.shape[0]
    target_m = {
        "dsa_flashmla_kv_decode_m16": 16,
        "dsa_flashmla_kv_decode_m32": 32,
    }.get(runtime.workload.name)
    return (
        target_m == m
        and q.device.type == "cuda"
        and tuple(q.shape) == (m, 1, 64, 576)
        and tuple(q.stride()) == (36864, 36864, 576, 1)
        and q.dtype == torch.bfloat16
        and tuple(kv.shape[1:]) == (64, 1, 656)
        and tuple(kv.stride()) == (41984, 656, 656, 1)
        and kv.dtype == torch.float8_e4m3fn
        and kv.device == q.device
        and tuple(cache_seqlens.shape) == (m,)
        and tuple(cache_seqlens.stride()) == (1,)
        and cache_seqlens.dtype == torch.int32
        and cache_seqlens.device == q.device
        and tuple(indices.shape) == (m, 1, 2048)
        and tuple(indices.stride()) == (2048, 2048, 1)
        and indices.dtype == torch.int32
        and indices.device == q.device
        and tuple(block_table.shape) == (m, 0)
        and tuple(block_table.stride()) == (1, 1)
        and block_table.dtype == torch.int32
        and block_table.device == q.device
        and tuple(metadata.shape) == (148, 8)
        and tuple(metadata.stride()) == (8, 1)
        and metadata.dtype == torch.int32
        and metadata.device == q.device
        and tuple(splits.shape) == (m + 1,)
        and tuple(splits.stride()) == (1,)
        and splits.dtype == torch.int32
        and splits.device == q.device
        and inputs["head_dim_v"] == 512
        and inputs["softmax_scale"] == 0.0625
    )


def run(inputs, runtime):
    if not _is_supported(inputs, runtime):
        return runtime.reference(inputs)
    out, _ = torch.ops.sgl_kernel_goal04_page64.fwd_kvcache_mla.default(
        inputs["q"],
        inputs["kv_cache"],
        inputs["head_dim_v"],
        inputs["cache_seqlens"],
        inputs["block_table"],
        inputs["softmax_scale"],
        False,
        inputs["tile_scheduler_metadata"],
        inputs["num_splits"],
        True,
        inputs["indices"],
        None,
        None,
        None,
        None,
        None,
    )
    return out


def candidate_evidence() -> dict[str, object]:
    return {
        "name": "FlashMLA V32 original-cache page64 direct-coordinate experiment",
        "operator_namespace": OPERATOR_NAMESPACE,
        "library": str(LIBRARY),
        "library_sha256": _sha256(LIBRARY),
        "flashmla_base": FLASHMLA_BASE,
        "flashmla_commit": FLASHMLA_COMMIT,
        "static_oracle": {
            "workloads": [
                "dsa_flashmla_kv_decode_m16",
                "dsa_flashmla_kv_decode_m32",
            ],
            "q": "BF16 [M,1,64,576], exact contiguous stride",
            "kv": "FP8 [pages,64,1,656], strides [41984,656,656,1]",
            "indices": "int32 [M,1,2048], physical-token indices",
            "scheduler": "int32 [148,8] with int32 [M+1] split prefix",
            "fallback": "runtime.reference for every unsupported ABI",
            "dispatch_sync": "none; Python shape/dtype/stride predicates only",
        },
    }
