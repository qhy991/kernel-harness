"""Isolated FlashMLA scheduler-bounded combine candidate.

The custom extension registers under ``sgl_kernel_goal01`` so it can coexist
with the installed stock ``sgl_kernel`` extension in one paired A/B process.
Compilation and loading happen outside the measured ``run`` call.
"""

from pathlib import Path

import torch


_LIBRARY = Path(__file__).resolve().parent / "artifacts" / "flashmla_goal01_ops.so"
if not _LIBRARY.is_file():
    raise FileNotFoundError(f"isolated FlashMLA extension is missing: {_LIBRARY}")
torch.ops.load_library(str(_LIBRARY))


def run(inputs, runtime):
    del runtime
    out, _ = torch.ops.sgl_kernel_goal01.fwd_kvcache_mla.default(
        inputs["query"],
        inputs["k_cache"],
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
