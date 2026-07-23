#!/usr/bin/env python3
"""Compare stock and five-stage DeepGEMM at the exact packed leaf ABI."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from pathlib import Path
from typing import Callable


EXPECTED_COMMIT = "68e047c9a9a19f70ff10e62457ca642863f84d53"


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

    sglang_root = Path(os.environ["SGLANG_ROOT"]).resolve()
    if str(sglang_root) not in sys.path:
        sys.path.insert(0, str(sglang_root))

    from third_party.deepgemm_glm52.loader import load_dual

    from serving_native.runner import Runtime
    from serving_native.workloads import get_workload

    stock, fork = load_dual(
        sglang_root / "third_party/deepgemm_glm52/manifest.json"
    )
    manifest = fork.__dg_glm52_manifest__
    if manifest["active_commit"] != EXPECTED_COMMIT:
        raise RuntimeError(f"unexpected overlay commit: {manifest['active_commit']}")

    workload = get_workload("linear_attn_o_prefill_m4096")
    runtime = Runtime(workload)
    try:
        for module in (stock, fork):
            module.set_num_sms(148)
            module.set_pdl(True)
        inputs = runtime.build_inputs()
        m = inputs["x_fp8"].shape[0]
        n = inputs["weight_fp8"].shape[0]

        def invoke(module):
            out = runtime.torch.empty(
                (m, n), device=runtime.device, dtype=runtime.torch.bfloat16
            )
            module.fp8_gemm_nt(
                (inputs["x_fp8"], inputs["x_scale"]),
                (inputs["weight_fp8"], inputs["weight_scale"]),
                out,
            )
            return out

        stock_check = invoke(stock).clone()
        fork_check = invoke(fork)
        runtime.torch.cuda.synchronize(runtime.device)
        if not runtime.torch.allclose(
            stock_check.float(), fork_check.float(), rtol=2e-2, atol=2e-2
        ):
            diff = (stock_check.float() - fork_check.float()).abs().max().item()
            raise RuntimeError(f"five-stage correctness failure max_abs={diff}")

        def timed(fn: Callable[[], object]) -> float:
            start = runtime.torch.cuda.Event(enable_timing=True)
            end = runtime.torch.cuda.Event(enable_timing=True)
            start.record()
            fn()
            end.record()
            end.synchronize()
            return float(start.elapsed_time(end))

        rows = []
        for series_index in range(args.series):
            for index in range(args.warmup):
                arms = (
                    (lambda: invoke(stock), lambda: invoke(fork))
                    if index % 2 == 0
                    else (lambda: invoke(fork), lambda: invoke(stock))
                )
                for arm in arms:
                    arm()
                    runtime.torch.cuda.synchronize(runtime.device)

            stock_ms: list[float] = []
            fork_ms: list[float] = []
            ratios: list[float] = []
            for index in range(args.repeat):
                if index % 2 == 0:
                    ref = timed(lambda: invoke(stock))
                    cand = timed(lambda: invoke(fork))
                else:
                    cand = timed(lambda: invoke(fork))
                    ref = timed(lambda: invoke(stock))
                stock_ms.append(ref)
                fork_ms.append(cand)
                ratios.append(ref / cand)
            rows.append(
                {
                    "series": series_index + 1,
                    "stock_ms": stock_ms,
                    "five_stage_ms": fork_ms,
                    "paired_ratios": ratios,
                    "stock_summary_ms": _summary(stock_ms),
                    "five_stage_summary_ms": _summary(fork_ms),
                    "paired_speedup_summary": _summary(ratios),
                }
            )

        result = {
            "schema_version": 1,
            "measurement": "exact packed DeepGEMM leaf, alternating stock/five-stage",
            "workload": {
                "name": workload.name,
                "shape": [4096, 6144, 16384],
                "activation_scale": {
                    "dtype": str(inputs["x_scale"].dtype),
                    "shape": list(inputs["x_scale"].shape),
                    "stride": list(inputs["x_scale"].stride()),
                },
                "weight_scale": {
                    "dtype": str(inputs["weight_scale"].dtype),
                    "shape": list(inputs["weight_scale"].shape),
                    "stride": list(inputs["weight_scale"].stride()),
                },
            },
            "source_experiment": {
                "commit": EXPECTED_COMMIT,
                "change": "exact-shape pipeline stages 6 -> 5",
                "stock_untouched": True,
            },
            "correct": True,
            "warmup": args.warmup,
            "repeat": args.repeat,
            "series": rows,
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
