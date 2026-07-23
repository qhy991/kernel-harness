#!/usr/bin/env python3
"""Measure the production Fp8LinearMethod.apply O-projection region.

The region includes dynamic per-token-group FP8 quantization, packed int32
UE8M0 activation-scale production, output allocation, and the packed
DeepGEMM leaf.  It is the largest exact containing region available without
loading the unavailable full GLM-5.2 FP8 checkpoint.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
from pathlib import Path
from types import SimpleNamespace


def _summary(samples: list[float]) -> dict[str, float]:
    ordered = sorted(samples)
    p10 = ordered[max(0, int(0.10 * (len(ordered) - 1)))]
    p90 = ordered[min(len(ordered) - 1, int(0.90 * (len(ordered) - 1)))]
    return {
        "median_ms": statistics.median(samples),
        "min_ms": min(samples),
        "p10_ms": p10,
        "p90_ms": p90,
        "max_ms": max(samples),
    }


def _measure(torch, fn, warmup: int, repeat: int) -> list[float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples: list[float] = []
    for _ in range(repeat):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        samples.append(float(start.elapsed_time(end)))
    return samples


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeat", type=int, default=30)
    parser.add_argument("--series", type=int, default=3)
    args = parser.parse_args()

    os.environ["SGLANG_GLM52_OPT"] = "0"
    os.environ["SGLANG_GLM52_OPT_PROFILE"] = "serving_safe"

    import deep_gemm
    import torch

    from serving_native.runner import Runtime
    from serving_native.workloads import get_workload
    from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8LinearMethod

    workload = get_workload("linear_attn_o_prefill_m4096")
    runtime = Runtime(workload)
    try:
        deep_gemm.set_num_sms(
            torch.cuda.get_device_properties(runtime.device).multi_processor_count
        )
        deep_gemm.set_pdl(True)
        packed = runtime.build_inputs()
        p = workload.params
        x_bf16 = torch.randn(
            (p["m"], p["k"]),
            device=runtime.device,
            dtype=torch.bfloat16,
            generator=runtime._generator(301),
        )
        layer = SimpleNamespace(
            weight=packed["weight_fp8"],
            weight_scale_inv=packed["weight_scale"],
            prefix="model.layers.0.self_attn.o_proj",
        )
        method = Fp8LinearMethod(
            Fp8Config(
                is_checkpoint_fp8_serialized=True,
                activation_scheme="dynamic",
                weight_block_size=[128, 128],
            )
        )

        def apply():
            return method.apply(layer, x_bf16)

        check = apply()
        torch.cuda.synchronize(runtime.device)
        if check.shape != (p["m"], p["n"]) or check.dtype != torch.bfloat16:
            raise RuntimeError(
                f"unexpected output: shape={tuple(check.shape)} dtype={check.dtype}"
            )

        series = []
        for index in range(args.series):
            samples = _measure(torch, apply, args.warmup, args.repeat)
            series.append(
                {
                    "series": index + 1,
                    "samples_ms": samples,
                    "summary": _summary(samples),
                }
            )

        result = {
            "schema_version": 1,
            "measurement": "Fp8LinearMethod.apply",
            "included": [
                "BF16 activation input",
                "per-token-group FP8 quantization",
                "packed int32 UE8M0 activation scales",
                "packed DeepGEMM O projection",
                "BF16 output allocation",
            ],
            "excluded": (
                "The rest of the attention layer and the complete SGLang request; "
                "the full FP8 checkpoint is not present on this host."
            ),
            "workload": {
                "name": workload.name,
                "shape": [p["m"], p["n"], p["k"]],
                "world_size": runtime.world_size,
            },
            "runtime": {
                "device": str(runtime.device),
                "pdl": bool(deep_gemm.get_pdl()),
                "num_sms": int(deep_gemm.get_num_sms()),
                "graph_capture_active": bool(torch.cuda.is_current_stream_capturing()),
                "SGLANG_GLM52_OPT": os.environ["SGLANG_GLM52_OPT"],
            },
            "output": {
                "shape": list(check.shape),
                "dtype": str(check.dtype),
            },
            "warmup": args.warmup,
            "repeat": args.repeat,
            "series": series,
        }
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    finally:
        runtime.close()


if __name__ == "__main__":
    raise SystemExit(main())
