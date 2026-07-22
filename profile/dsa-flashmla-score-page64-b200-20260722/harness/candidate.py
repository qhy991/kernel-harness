"""Production-ABI V32 page64 FlashMLA candidate in an isolated namespace."""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
LIBRARY = ROOT / "artifacts" / "flashmla_goal04_page64_ops.so"
if not LIBRARY.is_file():
    raise FileNotFoundError(f"candidate extension is missing: {LIBRARY}")
torch.ops.load_library(str(LIBRARY))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run(inputs, runtime):
    # This candidate is intentionally fail-closed. The two named workloads are
    # the only promotion candidates; any ABI/layout outside the proven V32
    # page64 lane remains on the exact stock callable.
    p = runtime.workload.params
    supported = (
        runtime.workload.family == "dsa_flashmla_kv"
        and p["q_head_dim"] == 576
        and p["v_head_dim"] == 512
        and p["kv_cache_dim"] == 656
        and p["page_size"] == 64
        and p["sparse_topk"] == 2048
        and inputs["q"].dtype == torch.bfloat16
        and inputs["kv_cache"].dtype == torch.float8_e4m3fn
        and tuple(inputs["kv_cache"].shape[-2:]) == (1, 656)
        and inputs["indices"].dtype == torch.int32
        and inputs["indices"].shape[-1] == 2048
    )
    if not supported:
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


def candidate_evidence():
    return {
        "source_commit": "5fa2b1f63aa74a72f2db0e3797ee0ffa867d38cd",
        "operator_namespace": "sgl_kernel_goal04_page64",
        "extension": str(LIBRARY),
        "extension_sha256": sha256(LIBRARY),
        "optimization": "V32 original page_size=64 flattened coordinate/scale offset",
        "fallback": "runtime.reference for unsupported family, dimensions, dtype, page, or top-k",
    }
