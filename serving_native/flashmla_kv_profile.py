#!/usr/bin/env python3
"""Expose one exact FlashMLA-KV call to Nsight Systems or Nsight Compute."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from serving_native.runner import Runtime, _candidate_result, _load_candidate
from serving_native.workloads import get_workload


TASKS = ("dsa_flashmla_kv_decode_m16", "dsa_flashmla_kv_decode_m32")


def _tensor_abi(tensor):
    return {
        "device": str(tensor.device),
        "dtype": str(tensor.dtype),
        "shape": list(tensor.shape),
        "stride": list(tensor.stride()),
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=1)
    parser.add_argument("--candidate")
    parser.add_argument("--label", default="stock")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    runtime = Runtime(get_workload(args.task))
    inputs = runtime.build_inputs()
    candidate_module = _load_candidate(args.candidate)
    import sgl_kernel
    import sgl_kernel.flash_mla as flash_mla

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
        invoke = (
            (lambda: runtime.reference(inputs))
            if candidate_module is None
            else (lambda: _candidate_result(candidate_module, inputs, runtime))
        )
        for _ in range(args.warmup):
            invoke()
        torch.cuda.synchronize(runtime.device)
        torch.cuda.profiler.start()
        with torch.cuda.nvtx.range(f"dsa_flashmla_kv_{args.label}/{args.task}"):
            output = None
            for _ in range(args.iterations):
                output = invoke().observed
        torch.cuda.profiler.stop()
        torch.cuda.synchronize(runtime.device)
        assert output is not None
    finally:
        flash_mla.flash_mla_with_kvcache = original
        runtime.close()

    extension = Path(sgl_kernel.flashmla_ops.__file__).resolve()
    result = {
        "schema_version": 1,
        "task": args.task,
        "label": args.label,
        "candidate": None if args.candidate is None else str(Path(args.candidate).resolve()),
        "launch_contract": (
            "explicit --dsa-prefill-backend flashmla_sparse "
            "--dsa-decode-backend flashmla_kv --kv-cache-dtype fp8_e4m3"
        ),
        "source_entry": "DeepseekSparseAttnBackend._forward_flashmla_kv",
        "reachability_scope": (
            "model-free production-ABI invocation of the actual unbound backend method; "
            "not a distributed server trace"
        ),
        "reached_symbol": "sgl_kernel.flash_mla.flash_mla_with_kvcache",
        "native_op": "torch.ops.sgl_kernel.fwd_kvcache_mla",
        "execution_mode": "eager, current PyTorch CUDA stream",
        "world_size": 1,
        "observed_call": observed,
        "metadata_values": {
            "cache_seqlens_unique": sorted(
                {int(value) for value in inputs["cache_seqlens"].cpu().tolist()}
            ),
            "num_splits": [int(value) for value in inputs["num_splits"].cpu().tolist()],
        },
        "output": _tensor_abi(output),
        "identity": {
            "sgl_kernel_distribution": importlib.metadata.version("sglang-kernel"),
            "flash_mla_module": str(Path(flash_mla.__file__).resolve()),
            "extension": str(extension),
            "extension_sha256": _sha256(extension),
            "device": torch.cuda.get_device_name(0),
            "sm_count": torch.cuda.get_device_properties(0).multi_processor_count,
        },
        "environment": {
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "SGLANG_ROOT": os.environ.get("SGLANG_ROOT"),
            "SGLANG_GLM52_OPT": os.environ.get("SGLANG_GLM52_OPT"),
        },
    }
    if candidate_module is not None:
        candidate_evidence = getattr(candidate_module, "candidate_evidence", None)
        if callable(candidate_evidence):
            result["candidate_evidence"] = candidate_evidence()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(result, indent=2, sort_keys=True)
    args.output.write_text(rendered + "\n")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
