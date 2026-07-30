#!/usr/bin/env python3
"""Round-2 screening probe for the two W13 decode identities.

Round-2 Nsight Compute on the round-1 BM16 two-SM survivor reported 815.19 MB
of DRAM reads against an irreducible 814.75 MB, at 83.92% of peak sustained
read.  Traffic is spent; the only leaf lever left is read *efficiency*.  Both
identities move memory-level parallelism, in opposite directions.

I1 -- per-call SM budget (fewer in-flight requests)
---------------------------------------------------
The survivor runs a persistent grid of exactly `num_sms` CTAs.  Each CTA owns
one [BLOCK_N=128 rows x K] FP8 weight band and walks it 128 bytes per row per
k-block with a 12-stage lookahead, so the device sees ~32 MB of reads in
flight -- about 7x what Little's law needs to cover HBM latency at the measured
6.436 TB/s.  If achieved read bandwidth is limited by interference between too
many concurrent DRAM streams rather than by the interface itself, a smaller
budget should raise `dram__bytes_read.pct_of_peak_sustained_elapsed` while
moving exactly the same bytes.

I2 -- TMA data prefetch (more in-flight requests)
--------------------------------------------------
The producer cannot issue the TMA for stage s until the consumer releases it,
capping run-ahead at kNumStages k-blocks, and 12 stages already occupy 230188
of the device's 232448 bytes of shared memory.  `cp.async.bulk.prefetch.tensor`
extends the memory pipeline into L2 without occupying a stage, without joining
the producer/consumer handshake, and without any way to change numerics.
Upstream precedent: CUTLASS PR 2881, up to 1.12x on DRAM-latency-bound cases.

Falsification
-------------
If the kernel degrades whether parallelism is reduced *or* increased, it is at
its memory-interface limit rather than at a latency or scheduling limit.  That
is a measured close, not an opinion.

Contract
--------
Every arm is one `w13_config` value inside a single DeepGEMM module, so there
is no cross-DSO JIT-context question and no build asymmetry.  `w13_config=None`
is the same-module stock denominator.  Both knobs at zero reproduce the round-1
identity byte for byte.  Both identities are schedule-only or prefetch-only, so
each arm must be *bit-identical* to the survivor, not merely close.

This is a screening probe, not the gate: it runs at reduced pair counts and
reports the same four estimators the V2 contract requires, so a survivor can be
promoted to the full 3x50 leaf+region matrix.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
from pathlib import Path
from typing import Any, Callable

# The production decode masks, copied from serving_native/runner.py so the
# probe measures the same deterministic expert occupancy as the gate.
DECODE_MASK_COUNTS = {
    16: (
        2, 3, 6, 3, 1, 5, 3, 7,
        5, 6, 8, 5, 4, 3, 2, 1,
        2, 4, 7, 5, 5, 1, 3, 9,
        5, 5, 4, 2, 2, 4, 4, 2,
    ),
    32: (
        4, 5, 9, 7, 5, 9, 11, 9,
        8, 11, 14, 6, 9, 5, 8, 5,
        6, 9, 13, 7, 7, 5, 8, 14,
        11, 7, 8, 7, 7, 9, 8, 5,
    ),
}
EXPERTS = 32
SLAB = 1024
HIDDEN = 6144       # K
GATE_UP = 4096      # N, fused gate+up: there is no separate gate launch
BASELINE_VARIANT = "bm16_2sm"
# (block_m, block_n, block_k, num_stages, cluster_n, sm_budget, prefetch_distance)
I1_VARIANTS: dict[str, tuple[int, ...]] = {
    "bm16_2sm_sm128": (16, 128, 128, 12, 2, 128, 0),
    "bm16_2sm_sm112": (16, 128, 128, 12, 2, 112, 0),
    "bm16_2sm_sm96": (16, 128, 128, 12, 2, 96, 0),
    "bm16_2sm_sm74": (16, 128, 128, 12, 2, 74, 0),
}
I2_VARIANTS: dict[str, tuple[int, ...]] = {
    "bm16_2sm_pf12": (16, 128, 128, 12, 2, 0, 12),
    "bm16_2sm_pf16": (16, 128, 128, 12, 2, 0, 16),
    "bm16_2sm_pf24": (16, 128, 128, 12, 2, 0, 24),
    "bm16_2sm_pf32": (16, 128, 128, 12, 2, 0, 32),
}
BASE_VARIANTS: dict[str, tuple[int, ...] | None] = {
    "stock": None,
    "bm16_2sm": (16, 128, 128, 12, 2, 0, 0),
}
VARIANT_SETS = {"i1": I1_VARIANTS, "i2": I2_VARIANTS}
VARIANT_CONFIGS: dict[str, tuple[int, ...] | None] = {}


def load_deep_gemm(manifest_path: Path):
    manifest = json.loads(manifest_path.read_text())
    package_root = Path(manifest["package_root"]).resolve()
    sys.path.insert(0, str(package_root))
    import deep_gemm  # noqa: E402

    resolved = Path(deep_gemm.__file__).resolve()
    if package_root not in resolved.parents:
        raise RuntimeError(
            f"deep_gemm resolved outside the task-local module: {resolved}"
        )
    return deep_gemm, manifest


def build_inputs(torch, deep_gemm, device, decode_m: int) -> dict[str, Any]:
    counts = DECODE_MASK_COUNTS[decode_m]
    assert len(counts) == EXPERTS

    def generator(offset: int):
        g = torch.Generator(device=device)
        g.manual_seed(20260722 + offset)
        return g

    activation_bf16 = torch.randn(
        (EXPERTS, SLAB, HIDDEN),
        device=device,
        dtype=torch.bfloat16,
        generator=generator(5),
    )
    weight_bf16 = torch.randn(
        (EXPERTS, GATE_UP, HIDDEN),
        device=device,
        dtype=torch.bfloat16,
        generator=generator(6),
    ) * (HIDDEN**-0.5)

    activation_pairs = [
        deep_gemm.utils.math.per_token_cast_to_fp8(activation_bf16[e], use_ue8m0=True)
        for e in range(EXPERTS)
    ]
    weight_pairs = [
        deep_gemm.utils.math.per_block_cast_to_fp8(weight_bf16[e], use_ue8m0=True)
        for e in range(EXPERTS)
    ]
    activation_fp8 = torch.stack([pair[0] for pair in activation_pairs])
    weight_fp8 = torch.stack([pair[0] for pair in weight_pairs])
    activation_scale = deep_gemm.transform_sf_into_required_layout(
        torch.stack([pair[1] for pair in activation_pairs]),
        mn=SLAB, k=HIDDEN, recipe=(1, 128, 128), num_groups=EXPERTS, is_sfa=True,
    )
    weight_scale = deep_gemm.transform_sf_into_required_layout(
        torch.stack([pair[1] for pair in weight_pairs]),
        mn=GATE_UP, k=HIDDEN, recipe=(1, 128, 128), num_groups=EXPERTS, is_sfa=False,
    )
    weight_scale.format_ue8m0 = True
    for scale in (activation_scale, weight_scale):
        if scale.dtype != torch.int32:
            raise RuntimeError("production W13 requires packed int32 UE8M0 scales")
    del activation_bf16, weight_bf16, activation_pairs, weight_pairs
    return {
        "activation_fp8": activation_fp8,
        "activation_scale": activation_scale,
        "weight_fp8": weight_fp8,
        "weight_scale": weight_scale,
        "masked_m": torch.tensor(counts, device=device, dtype=torch.int32),
        "masked_counts": counts,
    }


def describe_abi(torch, inputs) -> dict[str, Any]:
    def tensor_facts(name, tensor):
        return {
            f"{name}_shape": list(tensor.shape),
            f"{name}_stride": list(tensor.stride()),
            f"{name}_dtype": str(tensor.dtype),
            f"{name}_storage_offset": int(tensor.storage_offset()),
            f"{name}_contiguous": bool(tensor.is_contiguous()),
        }

    facts: dict[str, Any] = {}
    for name in ("activation_fp8", "activation_scale", "weight_fp8", "weight_scale"):
        facts.update(tensor_facts(name, inputs[name]))
    return facts


def make_launcher(deep_gemm, inputs, out, expected_m: int, config):
    lhs = (inputs["activation_fp8"], inputs["activation_scale"])
    rhs = (inputs["weight_fp8"], inputs["weight_scale"])
    masked_m = inputs["masked_m"]

    def launch() -> None:
        returned = deep_gemm.fp8_m_grouped_gemm_nt_masked(
            lhs, rhs, out, masked_m, expected_m,
            compiled_dims="nk",
            disable_ue8m0_cast=True,
            w13_config=config,
        )
        if returned is not None:
            raise RuntimeError("masked W13 must return None")

    return launch


def flip(order: str) -> str:
    return "BA" if order == "AB" else "AB"


def order_names(order: str) -> tuple[str, str]:
    return ("reference", "candidate") if order == "AB" else ("candidate", "reference")


def estimates(raw: list[dict[str, Any]]) -> dict[str, Any]:
    """The V2 contract's four estimators, recomputed from ordered pairs."""
    reference_values: list[float] = []
    candidate_values: list[float] = []
    by_order: dict[str, list[float]] = {"AB": [], "BA": []}
    for offset in range(0, len(raw), 2):
        pair = raw[offset : offset + 2]
        order = pair[0]["order"]
        values = {item["implementation"]: item["latency_ms"] for item in pair}
        if set(values) != {"reference", "candidate"} or pair[1]["order"] != order:
            raise RuntimeError("probe pair is malformed")
        reference_values.append(values["reference"])
        candidate_values.append(values["candidate"])
        by_order[order].append(values["reference"] / values["candidate"])
    ab = statistics.median(by_order["AB"])
    ba = statistics.median(by_order["BA"])
    result = {
        "pair_count": len(raw) // 2,
        "pooled_speedup": statistics.median(reference_values)
        / statistics.median(candidate_values),
        "order_balanced_speedup": math.sqrt(ab * ba),
        "ab_median_speedup": ab,
        "ba_median_speedup": ba,
        "reference_p50_ms": statistics.median(reference_values),
        "candidate_p50_ms": statistics.median(candidate_values),
    }
    if not all(
        math.isfinite(value) and value > 0.0
        for key, value in result.items()
        if key != "pair_count"
    ):
        raise RuntimeError("probe estimator is non-finite")
    return result


def timed_series(
    torch,
    reference_fn: Callable[[], None],
    candidate_fn: Callable[[], None],
    *,
    series_index: int,
    warmup: int,
    pairs: int,
) -> dict[str, Any]:
    start_order = "AB" if series_index % 2 == 0 else "BA"
    functions = {"reference": reference_fn, "candidate": candidate_fn}
    for index in range(warmup):
        order = start_order if index % 2 == 0 else flip(start_order)
        for name in order_names(order):
            functions[name]()
    torch.cuda.synchronize()

    raw: list[dict[str, Any]] = []
    for index in range(pairs):
        order = start_order if index % 2 == 0 else flip(start_order)
        for name in order_names(order):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            functions[name]()
            end.record()
            end.synchronize()
            raw.append(
                {
                    "order": order,
                    "implementation": name,
                    "latency_ms": float(start.elapsed_time(end)),
                }
            )
    return {
        "series_index": series_index,
        "start_order": start_order,
        "performance_estimates": estimates(raw),
    }


def capture(torch, device, launch: Callable[[], None]):
    """Capture one launch into its own graph after side-stream warmup."""
    stream = torch.cuda.Stream(device=device)
    current = torch.cuda.current_stream(device)
    stream.wait_stream(current)
    with torch.cuda.stream(stream):
        for _ in range(3):
            launch()
    stream.synchronize()
    current.wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        with torch.cuda.graph(graph, stream=stream):
            launch()
    stream.synchronize()
    current.wait_stream(stream)
    return graph


def run(args: argparse.Namespace) -> dict[str, Any]:
    VARIANT_CONFIGS.clear()
    VARIANT_CONFIGS.update(BASE_VARIANTS)
    VARIANT_CONFIGS.update(VARIANT_SETS[args.identity])
    deep_gemm, manifest = load_deep_gemm(Path(args.manifest))
    import torch

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    # Match the production provider's device-runtime contract exactly.
    deep_gemm.set_num_sms(148)
    deep_gemm.set_tc_util(100)
    deep_gemm.set_pdl(True)
    if deep_gemm.get_num_sms() != 148:
        raise RuntimeError("probe requires the full 148-SM device runtime default")

    properties = torch.cuda.get_device_properties(device)
    evidence: dict[str, Any] = {
        "contract": "glm52-moe-w13-decode-r2-sm-budget-probe-v1",
        "identity": args.identity,
        "hypothesis": {
            "i1": "I1 concurrent-DRAM-stream reduction via a per-call SM budget",
            "i2": "I2 TMA data prefetch past the shared-memory stage cap into L2",
        }[args.identity],
        "build_manifest": manifest,
        "hardware": {
            "name": properties.name,
            "multi_processor_count": properties.multi_processor_count,
            "l2_cache_size": getattr(properties, "L2_cache_size", None),
            "physical_gpu": os.environ.get("GLM52_PHYSICAL_GPU"),
            "physical_gpu_uuid": os.environ.get("GLM52_PHYSICAL_GPU_UUID"),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        },
        "decode_m": args.decode_m,
        "expected_m": args.expected_m,
        "variants": {name: cfg for name, cfg in VARIANT_CONFIGS.items()},
        "baseline_variant": BASELINE_VARIANT,
    }

    inputs = build_inputs(torch, deep_gemm, device, args.decode_m)
    evidence["abi"] = describe_abi(torch, inputs)

    names = list(VARIANT_CONFIGS)
    outs = {
        name: torch.empty(
            (EXPERTS, SLAB, GATE_UP), device=device, dtype=torch.bfloat16
        )
        for name in names
    }
    launchers = {
        name: make_launcher(
            deep_gemm, inputs, outs[name], args.expected_m, VARIANT_CONFIGS[name]
        )
        for name in names
    }

    # Warm JIT and exact-shape specialization outside every timed window.
    for name in names:
        outs[name].fill_(float("nan"))
        launchers[name]()
    torch.cuda.synchronize()

    # Correctness: every BM16 arm computes each output tile with the same CTA
    # doing the same k-loop in the same order, so a schedule change must be
    # bit-identical to the round-1 survivor, not merely close.
    counts = inputs["masked_counts"]
    baseline_out = outs[BASELINE_VARIANT]
    correctness: dict[str, Any] = {}
    for name in names:
        rows_equal = all(
            bool(torch.equal(outs[name][e, :c], baseline_out[e, :c]))
            for e, c in enumerate(counts)
            if c > 0
        )
        masked_diff = max(
            (
                float(
                    (outs[name][e, :c].float() - baseline_out[e, :c].float())
                    .abs()
                    .max()
                    .item()
                )
                for e, c in enumerate(counts)
                if c > 0
            ),
            default=0.0,
        )
        masked_rows_finite = all(
            bool(torch.isfinite(outs[name][e, :c]).all()) for e, c in enumerate(counts)
        )
        correctness[name] = {
            "masked_rows_bit_identical_to_baseline": rows_equal,
            "max_abs_error_over_masked_rows": masked_diff,
            "masked_rows_finite": masked_rows_finite,
        }
    evidence["correctness_vs_baseline"] = correctness

    # Eager and graph lanes, each budget against the round-1 survivor.
    lanes: dict[str, Any] = {}
    graphs = {name: capture(torch, device, launchers[name]) for name in names}
    for mode in ("eager", "graph"):
        callables = (
            launchers if mode == "eager" else {n: graphs[n].replay for n in names}
        )
        for name in names:
            if name == BASELINE_VARIANT:
                continue
            # Reference is always the round-1 survivor; a ratio above 1 means
            # the SM budget beat it.  `stock` is reported with the reference and
            # candidate swapped so it reads as stock-vs-survivor.
            reference_name = BASELINE_VARIANT if name != "stock" else "stock"
            candidate_name = name if name != "stock" else BASELINE_VARIANT
            lanes[f"{mode}:{candidate_name}_vs_{reference_name}"] = [
                timed_series(
                    torch,
                    callables[reference_name],
                    callables[candidate_name],
                    series_index=index,
                    warmup=args.warmup,
                    pairs=args.pairs,
                )
                for index in range(args.series)
            ]
    evidence["lanes"] = lanes
    return evidence


def summarize(evidence: dict[str, Any]) -> dict[str, Any]:
    fields = (
        "pooled_speedup",
        "order_balanced_speedup",
        "ab_median_speedup",
        "ba_median_speedup",
    )
    summary = {}
    for lane, series in evidence["lanes"].items():
        weakest = min(
            item["performance_estimates"][field] for item in series for field in fields
        )
        summary[lane] = {
            "weakest_estimator": weakest,
            "clears_1p03": weakest >= 1.03,
            "reference_p50_ms": series[0]["performance_estimates"]["reference_p50_ms"],
            "candidate_p50_ms": series[0]["performance_estimates"]["candidate_p50_ms"],
        }
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--identity", required=True, choices=("i1", "i2"))
    parser.add_argument("--decode-m", type=int, default=16, choices=(16, 32))
    parser.add_argument("--expected-m", type=int, default=4, choices=(4, 5, 8, 9))
    parser.add_argument("--series", type=int, default=3)
    parser.add_argument("--pairs", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    evidence = run(args)
    evidence["summary"] = summarize(evidence)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "correctness": evidence["correctness_vs_baseline"],
                "summary": evidence["summary"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
