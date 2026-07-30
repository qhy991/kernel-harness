"""Device screen: how decode o_proj scales with tile count and weight traffic.

This is a **screen, not an acceptance contract**. It spends no candidate budget:
every arm is the same stock ``deep_gemm.fp8_gemm_nt`` family the round-1
candidate already uses, differing only in the launch-SM count handed to
DeepGEMM's layout heuristic.

What it settles
---------------
Round 2's hypothesis is that the decode o_proj GEMM is limited by
*per-SM* memory bandwidth times the number of occupied SMs, and that the
round-1 layout leaves the machine two-thirds idle (48 tiles on 148 SMs at
M=16).  That predicts a large win from a 96-tile layout -- which is NOT
reachable through any legal ``num_sms`` (DeepGEMM asserts ``num_sms % 2 == 0``,
so a 2-CTA cluster can never be disqualified, and the clustered layout always
wins the comparator).  Reaching it would require forking DeepGEMM's heuristic.

Before paying for that, this screen measures the curve the hypothesis predicts,
using the layouts that *are* reachable:

* **M=16** -- every reachable layout reads the weight matrix exactly once
  (100.7 MB), but with 48 / 39 / 32 / 28 tiles.  Traffic is held constant and
  only tile count moves, so the time-vs-tiles slope is measured directly and can
  be extrapolated to 96 tiles.  A flat curve falsifies the hypothesis outright.
* **M=32** -- ``num_sms <= 94`` trades 96 tiles / two weight sweeps for
  48 tiles / one sweep, which is the only traffic reduction the legal knob
  offers anywhere.

Correctness is checked on every arm (bit-exact vs stock) because a layout that
changed results would invalidate the timing rather than merely be slow.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from serving_native.o_proj_sm100_layout_model import (  # noqa: E402
    decode_sm100_gemm_symbol,
    layout_matches_symbol,
    o_proj_layout,
    validate_num_sms,
    weight_sweeps,
)

N = 6144
K = 16384
BLOCK = [128, 128]
WEIGHT_BYTES = N * K  # fp8 e4m3, one byte per element
R1_NUM_SMS = 148

# Legal (even) num_sms values that select the distinct reachable layouts.
SCREEN_NUM_SMS = {
    16: (148, 46, 38, 30),
    32: (148, 94, 46, 38, 30),
}


def _gpu_uuid(torch) -> str:
    env = os.environ.get("GLM52_PHYSICAL_GPU_UUID", "").strip()
    if env:
        return env
    try:
        return str(torch.cuda.get_device_properties(0).uuid)
    except Exception:
        return "unknown"


def _inputs(torch, device, m: int):
    torch.manual_seed(0)
    x = torch.randn((m, K), device=device, dtype=torch.bfloat16)
    weight = torch.randn((N, K), device=device, dtype=torch.bfloat16).to(
        torch.float8_e4m3fn
    )
    weight_scale = torch.full(
        (K // 128 // 4, N), 0x7F7F7F7F, device=device, dtype=torch.int32
    ).T
    return x, weight, weight_scale


def _quantize(torch, x):
    from sglang.kernels.ops.quantization.fp8_kernel import (
        sglang_per_token_group_quant_fp8,
    )
    from sglang.srt.layers import deep_gemm_wrapper

    return sglang_per_token_group_quant_fp8(
        x,
        BLOCK[1],
        column_major_scales=True,
        scale_tma_aligned=True,
        scale_ue8m0=deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0,
    )


def _capture(torch, device, fn):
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


def _time_graph(torch, graph, *, reps: int, series: int) -> float:
    """Median-of-series median replay latency, in microseconds."""
    medians = []
    for _ in range(series):
        for _ in range(5):
            graph.replay()
        torch.cuda.synchronize()
        samples = []
        for _ in range(reps):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            graph.replay()
            end.record()
            end.synchronize()
            samples.append(start.elapsed_time(end) * 1000.0)
        medians.append(statistics.median(samples))
    return statistics.median(medians)


def run(args) -> dict[str, Any]:
    import deep_gemm
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("layout screen requires a CUDA device")
    device = torch.device("cuda:0")
    os.environ.setdefault("SGLANG_JIT_DEEPGEMM_PRECOMPILE", "0")
    from sglang.srt.layers.deep_gemm_wrapper import compile_utils

    compile_utils._ENABLE_JIT_DEEPGEMM_PRECOMPILE = False

    from sglang.kernels.ops.quantization.fp8_kernel import (
        w8a8_block_fp8_matmul_deepgemm,
    )
    from sglang.srt.layers.glm52_opt.fp8_gemm import _run_packed_fp8_gemm

    default_num_sms = int(deep_gemm.get_num_sms())
    out: dict[str, Any] = {
        "screen": "glm52-o-proj-decode-r2-layout-screen-v1",
        "gpu_uuid": _gpu_uuid(torch),
        "physical_gpu": os.environ.get("GLM52_PHYSICAL_GPU", ""),
        "deepgemm_default_num_sms": default_num_sms,
        "device_sm_count": int(
            torch.cuda.get_device_properties(0).multi_processor_count
        ),
        "weight_bytes": WEIGHT_BYTES,
        "by_m": {},
    }

    for m, sms_values in SCREEN_NUM_SMS.items():
        x, weight, weight_scale = _inputs(torch, device, m)
        q, s = _quantize(torch, x)
        reference = w8a8_block_fp8_matmul_deepgemm(
            q, weight, s, weight_scale, BLOCK, torch.bfloat16
        ).clone()

        arms: dict[str, Any] = {}
        for num_sms in sms_values:
            validate_num_sms(num_sms, out["device_sm_count"])
            dest = torch.empty((m, N), device=device, dtype=torch.bfloat16)

            def call(dest=dest, num_sms=num_sms):
                _run_packed_fp8_gemm(
                    q, weight, s, weight_scale, dest,
                    compiled_dims="nk", num_sms=num_sms,
                )

            # JIT-compile outside capture (compiling inside capture is illegal).
            for _ in range(3):
                call()
            torch.cuda.synchronize()
            max_abs_err = float((dest - reference).abs().max().item())

            cap = _capture(torch, device, call)
            kernels = [
                node.get("kernel")
                for node in cap["nodes"]
                if "KERNEL" in str(node.get("type", ""))
            ]
            entry: dict[str, Any] = {
                "num_sms": num_sms,
                "max_abs_err_vs_stock": max_abs_err,
                "kernel_node_count": len(kernels),
                "forbidden_nodes": cap["forbidden_nodes"],
            }
            try:
                decoded = decode_sm100_gemm_symbol(kernels[0])
                predicted = o_proj_layout(m, num_sms, enforce_validity=True)
                entry["mismatches"] = layout_matches_symbol(predicted, decoded)
                entry["block_m"] = decoded["block_m"]
                entry["block_n"] = decoded["block_n"]
                entry["num_stages"] = decoded["num_stages"]
                entry["cluster_size"] = decoded["cluster_size"]
                entry["swap_ab"] = decoded["swap_ab"]
                entry["tiles"] = predicted.num_blocks
                entry["weight_sweeps"] = weight_sweeps(predicted, m)
            except Exception as exc:
                entry["error"] = f"{type(exc).__name__}: {exc}"

            entry["latency_us"] = round(
                _time_graph(torch, cap["graph"], reps=args.reps, series=args.series), 3
            )
            sweeps = entry.get("weight_sweeps", 1)
            entry["weight_bytes_fetched"] = WEIGHT_BYTES * sweeps
            entry["effective_tb_s"] = round(
                WEIGHT_BYTES * sweeps / entry["latency_us"] / 1e6, 3
            )
            entry["per_tile_gb_s"] = (
                round(
                    WEIGHT_BYTES * sweeps / entry["latency_us"] / 1e3 / entry["tiles"], 2
                )
                if entry.get("tiles")
                else None
            )
            arms[str(num_sms)] = entry
            cap.pop("graph", None)
            del dest
            gc.collect()
            torch.cuda.empty_cache()

        out["by_m"][str(m)] = arms
        del x, weight, weight_scale, q, s, reference
        gc.collect()
        torch.cuda.empty_cache()

    out["deepgemm_num_sms_after"] = int(deep_gemm.get_num_sms())
    return out


def analyse(ev: dict[str, Any]) -> dict[str, Any]:
    """Does the measured curve support the per-SM-bandwidth hypothesis?"""
    notes: dict[str, Any] = {}
    for m_key, arms in ev["by_m"].items():
        base = arms[str(R1_NUM_SMS)]
        rows = sorted(arms.values(), key=lambda a: a.get("tiles", 0))
        # Constant-traffic subset: only arms with the same weight-sweep count as
        # the round-1 arm can be read as a pure tiles-vs-time curve.
        const = [r for r in rows if r.get("weight_sweeps") == base.get("weight_sweeps")]
        per_tile = [r.get("per_tile_gb_s") for r in const if r.get("per_tile_gb_s")]
        notes[f"M{m_key}"] = {
            "round1": {
                "tiles": base.get("tiles"),
                "latency_us": base.get("latency_us"),
                "effective_tb_s": base.get("effective_tb_s"),
                "weight_sweeps": base.get("weight_sweeps"),
            },
            "curve": [
                {
                    "num_sms": r["num_sms"],
                    "tiles": r.get("tiles"),
                    "sweeps": r.get("weight_sweeps"),
                    "latency_us": r.get("latency_us"),
                    "effective_tb_s": r.get("effective_tb_s"),
                    "per_tile_gb_s": r.get("per_tile_gb_s"),
                    "speedup_vs_round1": (
                        round(base["latency_us"] / r["latency_us"], 4)
                        if r.get("latency_us")
                        else None
                    ),
                }
                for r in rows
            ],
            "per_tile_gb_s_spread": (
                {"min": min(per_tile), "max": max(per_tile)} if per_tile else None
            ),
        }
    return notes


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reps", type=int, default=60)
    parser.add_argument("--series", type=int, default=3)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    ev = run(args)
    failures: list[str] = []
    if ev["deepgemm_num_sms_after"] != ev["deepgemm_default_num_sms"]:
        failures.append("deep_gemm num_sms was not restored")
    for m_key, arms in ev["by_m"].items():
        for key, arm in arms.items():
            if arm["max_abs_err_vs_stock"] not in (0.0, 0):
                failures.append(f"M{m_key}/{key}: not bit-exact vs stock")
            if arm.get("mismatches"):
                failures.append(f"M{m_key}/{key}: layout != model: {arm['mismatches']}")
            if arm["kernel_node_count"] != 1 or arm["forbidden_nodes"]:
                failures.append(f"M{m_key}/{key}: not one clean GEMM node")
    ev["failures"] = failures
    ev["analysis"] = analyse(ev)
    ev["status"] = "pass" if not failures else "fail"

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(ev, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "status": ev["status"],
                "gpu_uuid": ev["gpu_uuid"],
                "analysis": ev["analysis"],
                "failures": failures,
            },
            indent=2,
        )
    )
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
