"""Region-headroom ceiling probe for the GLM-5.2 MoE SwiGLU+packed-quant decode node.

Round-2 of this goal is a *region rescue*: Goal-25 already produced an
activation/quant leaf that wins the CUDA-graph leaf lane by 1.51-1.64x, yet the
mandatory ``stock W13 -> act/quant -> stock W2`` containing region stalled at
about 1.017-1.020x and failed the 1.03 gate on all ten candidate lanes.

Before spending a lease on another activation kernel this probe measures the
**Amdahl ceiling of the region itself** on the current checkout, with W13 and W2
frozen stock exactly as the plan requires:

    reference arm  = W13 -> stock act/quant -> W2      (3 kernel nodes)
    ceiling arm    = W13 ->        (none)   -> W2      (2 kernel nodes)

The ceiling arm is a **control, never a candidate**: it feeds W2 a frozen
``down_input``/``down_input_scale`` pair produced by one real stock activation
call before capture, so its numerics are stale by construction and it can never
be promoted. It exists only to answer one question honestly:

    if the activation/quant node cost *zero*, would the region clear 1.03?

Every activation-only identity -- Triton, CUDA, PDL/epilogue repacking, any
launch geometry -- is bounded above by this number. If the ceiling's weakest
required estimator is below 1.03 then the region gate is unreachable under
"keep W13/W2 stock", and that is a structural result rather than another failed
attempt.

The probe also records, from independently captured single-node graphs, the
device cost of each region component (W13, activation, W2) so the ceiling can be
cross-checked against ``act / region``.

Lanes
-----
C1. graph topology: reference arm has exactly 3 kernel nodes, ceiling arm 2, and
    the two differ only by the activation node;
C2. region CEILING, three independent alternating series, four estimators;
C3. region identity control (two separately captured reference graphs), which
    must sit near 1.0 and bounds the noise floor of C2;
C4. component decomposition from single-node graphs.

Run through ``with_hotspot_gpu.sh`` only.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

# Reuse the CPU-tested alternating-series estimator used by every graph-only
# contract in this campaign; the ceiling must be computed the same way the gate
# would compute a candidate.
from serving_native.moe_w2_graph_only_gpu_contract import (  # noqa: E402
    _estimates,
    _time_alternating_series,
)

# Plan gate: every required estimator of every series must reach this.
REGION_WIN_FLOOR = 1.03
# The identity control must stay this close to unity or the ceiling number is
# not trustworthy.
IDENTITY_TOLERANCE = 0.01

REGION_WORKLOADS = {
    4: "moe_w2_hotspot_region_decode_em4",
    5: "moe_w2_hotspot_region_decode_em5",
    8: "moe_w2_hotspot_region_decode_em8",
    9: "moe_w2_hotspot_region_decode_em9",
}

# The frozen GLM-5.2 activation semantic mode this goal supports (Goal-25
# reachability capture): ordinary silu, no swiglu_limit, no gemm1_alpha, no
# clamp, JIT EP activation on, fast-act off, DeepGEMM PDL on.
FROZEN_ACT_ENV = {
    "SGLANG_MASKED_GEMM_FAST_ACT": "0",
    "SGLANG_OPT_USE_JIT_EP_ACTIVATION": "1",
    "SGLANG_DEEPGEMM_PDL": "1",
}


def _gpu_uuid(torch) -> str:
    env = os.environ.get("GLM52_PHYSICAL_GPU_UUID", "").strip()
    if env:
        return env
    try:
        return str(torch.cuda.get_device_properties(0).uuid)
    except Exception:
        return "unknown"


def _git_head(path: Path) -> str:
    try:
        return subprocess.run(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except Exception:
        return "unknown"


def _kernel_nodes(inspected: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "kernel": node.get("kernel"),
            "grid": node.get("grid"),
            "block": node.get("block"),
            "shared_memory_bytes": node.get("shared_memory_bytes"),
        }
        for node in inspected["nodes"]
        if "KERNEL" in str(node.get("type", ""))
    ]


def _capture(torch, device, fn) -> dict[str, Any]:
    """Warm on a side stream, then capture one graph; return graph + topology."""
    from serving_native.contract_v2 import inspect_cuda_graph

    stream = torch.cuda.Stream(device=device)
    current = torch.cuda.current_stream(device)
    stream.wait_stream(current)
    with torch.cuda.stream(stream):
        for _ in range(3):
            fn()
    stream.synchronize()
    current.wait_stream(stream)

    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.stream(stream):
        with torch.cuda.graph(graph, stream=stream):
            fn()
    stream.synchronize()
    current.wait_stream(stream)
    inspected = inspect_cuda_graph(int(graph.raw_cuda_graph()))
    inspected["graph"] = graph
    return inspected


def _median_graph_ms(torch, graph, *, warmup: int, repeat: int) -> float:
    import statistics

    for _ in range(warmup):
        graph.replay()
    torch.cuda.synchronize()
    samples: list[float] = []
    for _ in range(repeat):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        samples.append(float(start.elapsed_time(end)))
    return statistics.median(samples)


def _build(expected_m: int):
    from serving_native.runner import Runtime
    from serving_native.workloads import get_workload

    workload = get_workload(REGION_WORKLOADS[expected_m])
    runtime = Runtime(workload)
    inputs = runtime._build_moe_compute_region()
    return runtime, workload, inputs


def run(args: argparse.Namespace) -> dict[str, Any]:
    for name, value in FROZEN_ACT_ENV.items():
        os.environ[name] = value
    # Never let DeepGEMM JIT-compile inside a capture.
    os.environ.setdefault("SGLANG_JIT_DEEPGEMM_PRECOMPILE", "0")

    runtime, workload, inputs = _build(args.expected_m)
    torch = runtime.torch
    device = runtime.device

    from sglang.srt.layers.deep_gemm_wrapper import compile_utils

    compile_utils._ENABLE_JIT_DEEPGEMM_PRECOMPILE = False

    from sglang.srt.layers.deep_gemm_wrapper.entrypoint import (
        grouped_gemm_nt_f8f8bf16_masked,
    )
    from sglang.srt.layers.glm52_opt.context import op_context
    from sglang.srt.layers.moe.moe_runner.deep_gemm import (
        _varlen_deep_gemm_silu_mul_quant,
    )

    experts, slab, _hidden_in = inputs["activation_fp8"].shape
    gate_up = inputs["w13_weight_fp8"].shape[1]
    masked_m = inputs["masked_m"]
    expected_m = inputs["expected_m"]
    group_size = inputs["group_size"]
    topk = inputs["topk"]

    # One shared gate/up buffer so both arms run byte-identical W13 work.
    gateup = torch.empty(
        (experts, slab, gate_up), device=device, dtype=torch.bfloat16
    )

    def w13() -> None:
        with op_context("moe_gate_proj"):
            grouped_gemm_nt_f8f8bf16_masked(
                (inputs["activation_fp8"], inputs["activation_scale"]),
                (inputs["w13_weight_fp8"], inputs["w13_weight_scale"]),
                gateup,
                masked_m,
                expected_m,
            )

    def act():
        return _varlen_deep_gemm_silu_mul_quant(
            gateup, masked_m, group_size=group_size, topk=topk
        )

    def w2(down_input, down_input_scale) -> None:
        with op_context("moe_down_proj"):
            result = grouped_gemm_nt_f8f8bf16_masked(
                (down_input, down_input_scale),
                (inputs["w2_weight_fp8"], inputs["w2_weight_scale"]),
                inputs["out"],
                masked_m,
                expected_m,
            )
        if result is not None:
            raise RuntimeError("stock W2 must return None")

    # Produce the frozen activation output the ceiling arm reuses. Its values
    # come from a genuine stock activation call, so W2 consumes the exact
    # production ABI; only its freshness differs, and FP8 GEMM latency does not
    # depend on operand values.
    w13()
    frozen_down_input, frozen_down_scale = act()
    torch.cuda.synchronize()
    frozen_abi = {
        "down_input": {
            "shape": list(frozen_down_input.shape),
            "stride": list(frozen_down_input.stride()),
            "dtype": str(frozen_down_input.dtype),
        },
        "down_input_scale": {
            "shape": list(frozen_down_scale.shape),
            "stride": list(frozen_down_scale.stride()),
            "dtype": str(frozen_down_scale.dtype),
        },
    }

    def region_reference() -> None:
        w13()
        down_input, down_scale = act()
        w2(down_input, down_scale)

    def region_ceiling() -> None:
        w13()
        w2(frozen_down_input, frozen_down_scale)

    # ---- C1: topology -------------------------------------------------------
    # Capture order is itself a systematic effect: a first probe measured the
    # third capture of the same callable running ~0.7% slower than the first.
    # Mirror the harness runner's balanced plan -- R, C, C, R -- and round-robin
    # each pool so neither arm inherits a capture-order advantage.
    captures = [
        _capture(torch, device, region_reference),
        _capture(torch, device, region_ceiling),
        _capture(torch, device, region_ceiling),
        _capture(torch, device, region_reference),
    ]
    if len({int(item["graph"].raw_cuda_graph()) for item in captures}) != 4:
        raise RuntimeError("balanced capture plan reused a graph handle")
    reference_graph, ceiling_graph = captures[0], captures[1]
    reference_pool = (captures[0], captures[3])
    ceiling_pool = (captures[1], captures[2])
    # The identity lane replays the two reference captures against each other,
    # so it carries the same capture-order balance as the ceiling lane.

    reference_nodes = _kernel_nodes(captures[0])
    ceiling_nodes = _kernel_nodes(captures[1])
    identity_nodes = _kernel_nodes(captures[3])

    topology = {
        "reference_kernel_nodes": reference_nodes,
        "ceiling_kernel_nodes": ceiling_nodes,
        "identity_kernel_nodes": identity_nodes,
        "reference_node_count": len(reference_nodes),
        "ceiling_node_count": len(ceiling_nodes),
        "reference_total_nodes": len(reference_graph["nodes"]),
        "ceiling_total_nodes": len(ceiling_graph["nodes"]),
    }
    activation_kernels = [
        node["kernel"]
        for node in reference_nodes
        if node["kernel"] not in {n["kernel"] for n in ceiling_nodes}
    ]
    topology["activation_kernel_names"] = activation_kernels
    topology["gemm_nodes_match"] = [
        node["kernel"] for node in reference_nodes if node in ceiling_nodes
    ]

    # ---- C4: component decomposition ---------------------------------------
    w13_graph = _capture(torch, device, w13)
    act_graph = _capture(torch, device, lambda: act())
    w2_graph = _capture(
        torch, device, lambda: w2(frozen_down_input, frozen_down_scale)
    )
    components = {
        "w13_ms": _median_graph_ms(
            torch, w13_graph["graph"], warmup=args.warmup, repeat=args.pairs
        ),
        "activation_ms": _median_graph_ms(
            torch, act_graph["graph"], warmup=args.warmup, repeat=args.pairs
        ),
        "w2_ms": _median_graph_ms(
            torch, w2_graph["graph"], warmup=args.warmup, repeat=args.pairs
        ),
        "region_ms": _median_graph_ms(
            torch,
            reference_graph["graph"],
            warmup=args.warmup,
            repeat=args.pairs,
        ),
        "activation_kernel_nodes": _kernel_nodes(act_graph),
    }
    region_ms = components["region_ms"]
    act_ms = components["activation_ms"]
    components["activation_share_of_region"] = act_ms / region_ms
    components["amdahl_ceiling_from_components"] = (
        region_ms / (region_ms - act_ms) if region_ms > act_ms else float("inf")
    )

    # ---- C2/C3: measured ceiling and identity control -----------------------
    def _round_robin(pool):
        """Alternate between the two captures of one arm on every call."""
        state = {"index": 0}
        graphs = [item["graph"] for item in pool]

        def replay() -> None:
            graphs[state["index"] % len(graphs)].replay()
            state["index"] += 1

        return replay

    def _series(reference_pool_obj, candidate_pool_obj) -> list[dict[str, Any]]:
        return [
            _time_alternating_series(
                torch,
                _round_robin(reference_pool_obj),
                _round_robin(candidate_pool_obj),
                series_index=index,
                warmup=args.warmup,
                pairs=args.pairs,
            )
            for index in range(args.series)
        ]

    ceiling_series = _series(reference_pool, ceiling_pool)
    # Identity control: the two reference captures against each other, so a
    # residual bias here is pure capture/replay noise, not activation work.
    identity_series = _series((captures[0],), (captures[3],))

    def _worst(series: list[dict[str, Any]]) -> float:
        return min(
            series_item["performance_estimates"][field]
            for series_item in series
            for field in (
                "pooled_speedup",
                "order_balanced_speedup",
                "ab_median_speedup",
                "ba_median_speedup",
            )
        )

    def _best(series: list[dict[str, Any]]) -> float:
        return max(
            series_item["performance_estimates"][field]
            for series_item in series
            for field in (
                "pooled_speedup",
                "order_balanced_speedup",
                "ab_median_speedup",
                "ba_median_speedup",
            )
        )

    ceiling_worst = _worst(ceiling_series)
    ceiling_best = _best(ceiling_series)
    identity_worst = _worst(identity_series)
    identity_best = _best(identity_series)

    return {
        "contract": "glm52-moe-swiglu-region-ceiling-probe-v1",
        "role": "diagnostic_ceiling_control",
        "not_a_candidate": True,
        "why": (
            "the ceiling arm skips the activation node and feeds W2 a frozen "
            "down_input/down_input_scale pair; its numerics are stale by "
            "construction and it can never be promoted"
        ),
        "workload": workload.name,
        "expected_m": expected_m,
        "decode_m": workload.params["decode_m"],
        "region_win_floor": REGION_WIN_FLOOR,
        "graph_capture_policy": "balanced_R-C_then_C-R_round_robin",
        "frozen_activation_env": FROZEN_ACT_ENV,
        "frozen_w2_input_abi": frozen_abi,
        "topology": topology,
        "components": components,
        "ceiling_series": ceiling_series,
        "identity_series": identity_series,
        "summary": {
            "ceiling_worst_estimator": ceiling_worst,
            "ceiling_best_estimator": ceiling_best,
            "identity_worst_estimator": identity_worst,
            "identity_best_estimator": identity_best,
            "identity_control_centered": (
                abs(identity_worst - 1.0) <= IDENTITY_TOLERANCE
                and abs(identity_best - 1.0) <= IDENTITY_TOLERANCE
            ),
            "region_gate_reachable": ceiling_worst >= REGION_WIN_FLOOR,
        },
        "provenance": {
            "gpu_uuid": _gpu_uuid(torch),
            "physical_gpu": os.environ.get("GLM52_PHYSICAL_GPU"),
            "device_name": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
            "python": platform.python_version(),
            "kernel_harness_head": _git_head(HERE.parent),
            "sglang_root": os.environ.get("SGLANG_ROOT"),
            "sglang_head": _git_head(
                Path(os.environ.get("SGLANG_ROOT", HERE.parent))
            ),
            "series": args.series,
            "pairs": args.pairs,
            "warmup": args.warmup,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--expected-m", type=int, choices=sorted(REGION_WORKLOADS), required=True
    )
    parser.add_argument("--series", type=int, default=3)
    parser.add_argument("--pairs", type=int, default=40)
    parser.add_argument("--warmup", type=int, default=6)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    document = run(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n")

    summary = document["summary"]
    components = document["components"]
    print(f"workload                 {document['workload']}")
    print(f"region p50 (ms)          {components['region_ms']:.6f}")
    print(f"activation p50 (ms)      {components['activation_ms']:.6f}")
    print(f"w13 p50 (ms)             {components['w13_ms']:.6f}")
    print(f"w2  p50 (ms)             {components['w2_ms']:.6f}")
    print(
        "activation share         "
        f"{components['activation_share_of_region'] * 100:.3f}%"
    )
    print(
        "component amdahl ceiling "
        f"{components['amdahl_ceiling_from_components']:.6f}x"
    )
    print(f"measured ceiling worst   {summary['ceiling_worst_estimator']:.6f}x")
    print(f"measured ceiling best    {summary['ceiling_best_estimator']:.6f}x")
    print(
        "identity control         "
        f"[{summary['identity_worst_estimator']:.6f}, "
        f"{summary['identity_best_estimator']:.6f}]"
    )
    print(f"region gate reachable    {summary['region_gate_reachable']}")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
