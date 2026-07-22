"""Profile one exact serving-native DSA TRT-LLM decode invocation.

This is evidence-only instrumentation.  Warmup happens before the CUDA profiler
range, and the measured call still goes through ``Runtime.reference`` so its ABI
and selected FlashInfer entry point stay identical to ``serving_native/run.sh``.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path

import torch

from serving_native.runner import Runtime
from serving_native.workloads import get_workload


def _tensor_metadata(value):
    if not torch.is_tensor(value):
        return value
    return {
        "device": str(value.device),
        "dtype": str(value.dtype),
        "shape": list(value.shape),
        "stride": list(value.stride()),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "task", choices=("dsa_trtllm_decode_m16", "dsa_trtllm_decode_m32")
    )
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=1)
    parser.add_argument("--trace-output", type=Path)
    args = parser.parse_args()

    workload = get_workload(args.task)
    runtime = Runtime(workload)
    try:
        inputs = runtime.build_inputs()

        import flashinfer
        import flashinfer.decode

        original = flashinfer.decode.trtllm_batch_decode_with_kv_cache_mla
        observed_calls = []

        def traced(*call_args, **kwargs):
            observed_calls.append(
                {
                    "backend": kwargs.get("backend"),
                    "bmm1_scale": kwargs.get("bmm1_scale"),
                    "kv_lora_rank": kwargs.get("kv_lora_rank"),
                    "max_seq_len": kwargs.get("max_seq_len"),
                    "qk_nope_head_dim": kwargs.get("qk_nope_head_dim"),
                    "qk_rope_head_dim": kwargs.get("qk_rope_head_dim"),
                    "sparse_mla_top_k": kwargs.get("sparse_mla_top_k"),
                    "tensors": {
                        key: _tensor_metadata(kwargs[key])
                        for key in ("query", "kv_cache", "workspace_buffer", "block_tables", "seq_lens")
                    },
                }
            )
            return original(*call_args, **kwargs)

        flashinfer.decode.trtllm_batch_decode_with_kv_cache_mla = traced
        try:
            for _ in range(args.warmup):
                runtime.reference(inputs)
            torch.cuda.synchronize(runtime.device)

            torch.cuda.profiler.start()
            torch.cuda.nvtx.range_push(f"dsa_trtllm_stock/{args.task}")
            result = None
            for _ in range(args.iterations):
                result = runtime.reference(inputs)
            torch.cuda.nvtx.range_pop()
            torch.cuda.synchronize(runtime.device)
            torch.cuda.profiler.stop()
        finally:
            flashinfer.decode.trtllm_batch_decode_with_kv_cache_mla = original

        assert result is not None
        trace = {
            "cuda_graph_mode": False,
            "execution_mode": "eager, current PyTorch CUDA stream",
            "flashinfer": {
                "module_path": str(Path(flashinfer.__file__).resolve()),
                "python_distribution": importlib.metadata.version("flashinfer-python"),
                "cubin_distribution": importlib.metadata.version("flashinfer-cubin"),
            },
            "observed_call_count": len(observed_calls),
            "observed_calls": observed_calls,
            "output": _tensor_metadata(result.observed),
            "task": args.task,
            "visible_device": torch.cuda.get_device_name(runtime.device),
        }
        rendered = json.dumps(trace, indent=2, sort_keys=True)
        print(rendered, flush=True)
        if args.trace_output is not None:
            args.trace_output.parent.mkdir(parents=True, exist_ok=True)
            args.trace_output.write_text(rendered + "\n")
        return 0
    finally:
        runtime.close()


if __name__ == "__main__":
    raise SystemExit(main())
