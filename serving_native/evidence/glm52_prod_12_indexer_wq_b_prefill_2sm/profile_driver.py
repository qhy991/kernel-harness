#!/usr/bin/env python3
"""Launch exact Task 12 kernels/regions for NCU and Nsys evidence."""

from __future__ import annotations

import argparse
import importlib
import os
import sys
from pathlib import Path
from typing import Any, Callable

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

MODULES = {
    "nk": "serving_native.candidates.indexer_wq_b_prefill_deepgemm_nk",
    "mnk": "serving_native.candidates.indexer_wq_b_prefill_deepgemm_mnk",
    "direct256": (
        "serving_native.candidates."
        "indexer_wq_b_prefill_cutlass_direct256"
    ),
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("ncu", "nsys"), required=True)
    parser.add_argument(
        "--variant",
        choices=("stock", "nk", "mnk", "direct256"),
        default="stock",
    )
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeat", type=int, default=8)
    args = parser.parse_args()

    os.environ["SGLANG_GLM52_OPT"] = "0"

    import torch

    from serving_native.runner import Runtime
    from serving_native.task10_region import Task10ProductionRegion
    from serving_native.workloads import get_workload

    runtime = Runtime(get_workload("linear_indexer_wq_b_prefill_m4096"))
    inputs = runtime.build_inputs()
    modules = {
        name: importlib.import_module(module)
        for name, module in MODULES.items()
    }

    def stock() -> Any:
        return runtime.reference(inputs).observed

    leaves: dict[str, Callable[[], Any]] = {
        "stock": stock,
        **{
            name: (lambda module=module: module.run(inputs, runtime))
            for name, module in modules.items()
        },
    }

    try:
        if args.mode == "ncu":
            call = leaves[args.variant]
            for _ in range(args.warmup):
                call()
            torch.cuda.synchronize()
            torch.cuda.nvtx.range_push(f"task12_ncu_{args.variant}")
            for _ in range(args.repeat):
                call()
            torch.cuda.synchronize()
            torch.cuda.nvtx.range_pop()
            return 0

        region = Task10ProductionRegion(4096, allow_prefill=True)
        for call in leaves.values():
            call()
        region.reset_outputs()
        region.run_stock("prepare_normal")
        region.reset_outputs()
        region.run_stock("full_normal")
        torch.cuda.synchronize()

        torch.cuda.nvtx.range_push("task12_nsys_critical_path")
        for name in ("stock", "nk", "mnk", "direct256"):
            torch.cuda.nvtx.range_push(f"leaf_{name}")
            leaves[name]()
            torch.cuda.nvtx.range_pop()
        torch.cuda.nvtx.range_push("prepare_normal_stock")
        region.reset_outputs()
        region.run_stock("prepare_normal")
        torch.cuda.nvtx.range_pop()
        torch.cuda.nvtx.range_push("score_topk_stock")
        region.reset_outputs()
        region.run_stock("full_normal")
        torch.cuda.nvtx.range_pop()
        torch.cuda.synchronize()
        torch.cuda.nvtx.range_pop()
        return 0
    finally:
        runtime.close()


if __name__ == "__main__":
    raise SystemExit(main())
