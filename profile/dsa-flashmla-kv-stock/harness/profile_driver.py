#!/usr/bin/env python3
"""Trace one exact serving-native flashmla_kv decode workload."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path

from serving_native.runner import Runtime
from serving_native.workloads import get_workload


def _tensor_abi(tensor):
    return {
        "device": str(tensor.device),
        "dtype": str(tensor.dtype),
        "shape": list(tensor.shape),
        "stride": list(tensor.stride()),
    }


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=("dsa_flashmla_kv_decode_m16", "dsa_flashmla_kv_decode_m32"))
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=1)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    workload = get_workload(args.task)
    runtime = Runtime(workload)
    inputs = runtime.build_inputs()

    import sgl_kernel
    import sgl_kernel.flash_mla as flash_mla
    import torch

    extension_path = str(Path(sgl_kernel.flashmla_ops.__file__).resolve())
    observed = {}
    original = flash_mla.flash_mla_with_kvcache

    def traced(*positional, **keyword):
        nonlocal observed
        if not observed:
            names = (
                "q",
                "k_cache",
                "block_table",
                "cache_seqlens",
                "head_dim_v",
                "tile_scheduler_metadata",
                "num_splits",
            )
            call = dict(zip(names, positional))
            call.update(keyword)
            observed = {
                "tensors": {
                    key: _tensor_abi(call[key])
                    for key in (
                        "q",
                        "k_cache",
                        "block_table",
                        "cache_seqlens",
                        "tile_scheduler_metadata",
                        "num_splits",
                        "indices",
                    )
                },
                "head_dim_v": int(call["head_dim_v"]),
                "softmax_scale": float(call["softmax_scale"]),
                "is_fp8_kvcache": bool(call["is_fp8_kvcache"]),
            }
        return original(*positional, **keyword)

    flash_mla.flash_mla_with_kvcache = traced
    try:
        for _ in range(args.warmup):
            runtime.reference(inputs)
        torch.cuda.synchronize(runtime.device)
        torch.cuda.profiler.start()
        with torch.cuda.nvtx.range(f"dsa_flashmla_kv_stock/{args.task}"):
            output = None
            for _ in range(args.iterations):
                output = runtime.reference(inputs).observed
        torch.cuda.profiler.stop()
        torch.cuda.synchronize(runtime.device)
        assert output is not None
    finally:
        flash_mla.flash_mla_with_kvcache = original
        runtime.close()

    result = {
        "task": args.task,
        "launch_contract": (
            "explicit --dsa-prefill-backend flashmla_sparse "
            "--dsa-decode-backend flashmla_kv --kv-cache-dtype fp8_e4m3"
        ),
        # This driver calls the reached operator directly to freeze the exact
        # production ABI.  It is not itself a full backend-method hit trace.
        "trace_scope": "direct serving-native production-symbol call",
        "source_entry": "DeepseekSparseAttnBackend._forward_flashmla_kv",
        "plan_entry_label": "DSAAttentionBackend._forward_flashmla_kv",
        "reached_symbol": "sgl_kernel.flash_mla.flash_mla_with_kvcache",
        "execution_mode": "eager, current PyTorch CUDA stream",
        "cuda_graph_mode": False,
        "world_size": 1,
        "visible_device": torch.cuda.get_device_name(0),
        "sglang_kernel": {
            "distribution": importlib.metadata.version("sglang-kernel"),
            "module_path": str(Path(flash_mla.__file__).resolve()),
            "extension_path": extension_path,
            "extension_sha256": _sha256(extension_path),
        },
        "observed_call": observed,
        "metadata_values": {
            "cache_seqlens_unique": sorted(
                set(int(value) for value in inputs["cache_seqlens"].cpu().tolist())
            ),
            "num_splits": [
                int(value) for value in inputs["num_splits"].cpu().tolist()
            ],
        },
        "output": _tensor_abi(output),
        "environment": {
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "SGLANG_ROOT": os.environ.get("SGLANG_ROOT"),
            "SGLANG_GLM52_OPT": os.environ.get("SGLANG_GLM52_OPT"),
        },
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
