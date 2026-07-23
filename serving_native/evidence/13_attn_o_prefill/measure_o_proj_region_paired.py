#!/usr/bin/env python3
"""Pair stock and the exact GLM-5.2 dispatcher across Fp8LinearMethod.apply."""

from __future__ import annotations

import argparse
import json
import os
import statistics
from pathlib import Path
from types import SimpleNamespace
from typing import Callable


def _percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(fraction * (len(ordered) - 1)))]


def _summary(values: list[float]) -> dict[str, float]:
    return {
        "median": statistics.median(values),
        "min": min(values),
        "p10": _percentile(values, 0.10),
        "p90": _percentile(values, 0.90),
        "max": max(values),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeat", type=int, default=30)
    parser.add_argument("--series", type=int, default=3)
    args = parser.parse_args()

    os.environ["SGLANG_GLM52_OPT"] = "0"
    os.environ["SGLANG_GLM52_OPT_PROFILE"] = "full"
    os.environ["SGLANG_GLM52_OPT_OPS"] = "o_proj"
    os.environ["SGLANG_GLM52_OPT_M_BUCKETS"] = "o_proj:4096"

    import deep_gemm
    import torch

    from serving_native.runner import Runtime
    from serving_native.workloads import get_workload
    from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8LinearMethod

    workload = get_workload("linear_attn_o_prefill_m4096")
    runtime = Runtime(workload)
    try:
        deep_gemm.set_num_sms(148)
        deep_gemm.set_pdl(True)
        packed = runtime.build_inputs()
        p = workload.params
        x_bf16 = torch.randn(
            (p["m"], p["k"]),
            device=runtime.device,
            dtype=torch.bfloat16,
            generator=runtime._generator(401),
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

        def set_stock() -> None:
            os.environ["SGLANG_GLM52_OPT"] = "0"
            deep_gemm.set_num_sms(148)
            deep_gemm.set_pdl(True)

        def set_candidate() -> None:
            os.environ["SGLANG_GLM52_OPT"] = "1"
            deep_gemm.set_num_sms(148)
            deep_gemm.set_pdl(True)

        def apply():
            return method.apply(layer, x_bf16)

        set_stock()
        reference_check = apply().clone()
        set_candidate()
        candidate_check = apply()
        torch.cuda.synchronize(runtime.device)
        if not torch.allclose(
            reference_check.float(),
            candidate_check.float(),
            rtol=2e-2,
            atol=2e-2,
        ):
            diff = (reference_check.float() - candidate_check.float()).abs().max()
            raise RuntimeError(f"candidate correctness failure max_abs={diff.item()}")

        def timed(prepare: Callable[[], None]) -> float:
            prepare()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            apply()
            end.record()
            end.synchronize()
            return float(start.elapsed_time(end))

        series_rows = []
        for series_index in range(args.series):
            for index in range(args.warmup):
                prepares = (
                    (set_stock, set_candidate)
                    if index % 2 == 0
                    else (set_candidate, set_stock)
                )
                for prepare in prepares:
                    prepare()
                    apply()
                    torch.cuda.synchronize(runtime.device)

            ref_ms: list[float] = []
            cand_ms: list[float] = []
            ratios: list[float] = []
            for index in range(args.repeat):
                if index % 2 == 0:
                    ref = timed(set_stock)
                    cand = timed(set_candidate)
                else:
                    cand = timed(set_candidate)
                    ref = timed(set_stock)
                ref_ms.append(ref)
                cand_ms.append(cand)
                ratios.append(ref / cand)
            series_rows.append(
                {
                    "series": series_index + 1,
                    "reference_ms": ref_ms,
                    "candidate_ms": cand_ms,
                    "paired_ratios": ratios,
                    "reference_summary_ms": _summary(ref_ms),
                    "candidate_summary_ms": _summary(cand_ms),
                    "paired_speedup_summary": _summary(ratios),
                }
            )

        set_stock()
        result = {
            "schema_version": 1,
            "measurement": "Fp8LinearMethod.apply paired containing region",
            "candidate": (
                "existing SGLang try_dispatch_fp8_gemm -> native_packed -> "
                "deep_gemm.fp8_gemm_nt(compiled_dims='nk')"
            ),
            "policy": {
                "SGLANG_GLM52_OPT": 1,
                "SGLANG_GLM52_OPT_PROFILE": "full",
                "SGLANG_GLM52_OPT_OPS": "o_proj",
                "SGLANG_GLM52_OPT_M_BUCKETS": "o_proj:4096",
            },
            "workload": {
                "name": workload.name,
                "shape": [p["m"], p["n"], p["k"]],
                "world_size": runtime.world_size,
            },
            "correct": True,
            "warmup": args.warmup,
            "repeat": args.repeat,
            "series": series_rows,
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
