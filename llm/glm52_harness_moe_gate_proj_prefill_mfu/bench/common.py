"""Shared exploration/measurement helpers for the MoE gate projection prefill campaign.

NOT the authoritative gate. The gate is the task's ./run.sh. This module REUSES
the harness's own CUPTI device-kernel timing primitive (testbench/harness/timing
.time_runnable) with the same per-iteration input clone and L2 flush the gate
uses, so exploration numbers track the gate's methodology. Every promising
variant is still confirmed with ./run.sh three-run medians on an idle GPU.

All measurements assume GPU 3 is pinned via CUDA_VISIBLE_DEVICES (cuda:0 == GPU 3).
"""
from __future__ import annotations

import os
import statistics
import sys

import torch

# Import the frozen harness oracle + timing primitive so exploration uses the
# exact same inputs, reference, cost, reward and timer the gate uses. Never
# edited; only imported.
HARNESS_ROOT = os.environ.get("KDA_HARNESS_ROOT", "/home/qinhaiyan/Kernel-Harness")
_HARNESS_HARNESS = os.path.join(HARNESS_ROOT, "testbench", "harness")
sys.path.insert(0, _HARNESS_HARNESS)
import glm52_ops as ops  # noqa: E402
import timing as tb_timing  # noqa: E402

OP, PHASE = "moe_gate", "prefill"
SHAPES = (1024, 2048, 4096)
S = ops.DEFAULT_S
SEED = ops.DEFAULT_SEED
PEAK_FP8 = ops.PEAK_FLOPS["fp8"]  # 4.5e15
HAVE_CUPTI = tb_timing._HAVE_CUPTI


def build(M: int, device="cuda:0") -> dict:
    """The exact frozen input dict the gate builds (seed=0)."""
    return ops.build_inputs(OP, PHASE, M, S, torch.device(device), SEED)


def clone_inputs(d: dict) -> dict:
    return {k: (v.clone() if torch.is_tensor(v) else v) for k, v in d.items()}


def flops(M: int) -> float:
    f, _, _ = ops.cost(OP, PHASE, M, S)
    return f


def mfu(latency_us: float, M: int) -> float:
    """compute_util == MFU for this compute-bound op: (flops/latency)/peak."""
    return (flops(M) / (latency_us * 1e-6)) / PEAK_FP8


def target_mfu(M: int) -> float:
    return 0.60 if M == 1024 else 0.67


def target_latency_us(M: int) -> float:
    return {1024: 76.355, 2048: 136.755, 4096: 273.510}[M]


def time_run_us(run_fn, inputs: dict, repeat: int = 3, warmup: int = 3, iters: int = 30) -> dict:
    """Gate-faithful device-kernel latency (us) for run_fn(inputs).

    Mirrors evaluate_task.py: `repeat` blocks, each block = median of `iters`
    CUPTI device-kernel times with inputs cloned per iter and L2 flushed. Returns
    median-of-blocks (== gate's c_med) plus p10/p90 across blocks and the block list.
    """
    setup = lambda: clone_inputs(inputs)  # noqa: E731 — cost not timed
    blocks_ms = []
    for _ in range(repeat):
        blocks_ms.append(tb_timing.time_runnable(run_fn, setup=setup, warmup=warmup,
                                                 rep=iters, device="cuda"))
    blocks_us = sorted(b * 1e3 for b in blocks_ms)
    n = len(blocks_us)
    return {
        "p50": statistics.median(blocks_us),
        "p10": blocks_us[max(0, int(0.10 * (n - 1)))],
        "p90": blocks_us[min(n - 1, int(round(0.90 * (n - 1))))],
        "min": blocks_us[0],
        "max": blocks_us[-1],
        "blocks_us": blocks_us,
        "repeat": repeat,
    }


def measure(run_fn, M: int, repeat: int = 3, warmup: int = 3, iters: int = 30) -> dict:
    """time_run_us + MFU, for one shape."""
    inputs = build(M)
    t = time_run_us(run_fn, inputs, repeat=repeat, warmup=warmup, iters=iters)
    t["M"] = M
    t["mfu_p50"] = mfu(t["p50"], M)
    t["target_mfu"] = target_mfu(M)
    t["meets"] = t["mfu_p50"] >= t["target_mfu"]
    return t


def reference_run(inputs: dict):
    """The seed candidate / oracle call, as a run(inputs)->out closure."""
    return ops.reference(OP, PHASE, inputs)


def check_correct(run_fn, M: int, catch: bool = False):
    """Full harness correctness check for run_fn(inputs) at shape M.

    Builds the frozen inputs, clones the reference answer, poisons the shared
    output buffer, runs the candidate, and compares (anomaly positions + abs/rel
    + calc_diff, masked-grouped). Returns (pass: bool, calc_diff, reason).

    With catch=False (default) a run_fn exception propagates (callers that want to
    label it distinctly, e.g. the knob sweep's "ERR", rely on this). With
    catch=True the exception is reported as (False, None, "EXC: ...").
    """
    inputs = build(M)
    ref_out = ops.reference(OP, PHASE, inputs).clone()
    ops.poison(inputs)
    if catch:
        try:
            cand = run_fn(inputs)
        except Exception as e:  # noqa: BLE001 — surfaced to the caller as a reason
            return False, None, f"EXC: {str(e)[:120]}"
    else:
        cand = run_fn(inputs)
    r = ops.compare(ref_out, cand, OP, PHASE, inputs)
    return r["pass"], r.get("calc_diff"), r.get("reason")


def workload_inventory(M: int, block_m_candidates=(128, 256)) -> dict:
    """Per-shape structure: expected_m, masked_m, valid vs capacity rows, padding.

    Separates the two waste sources the plan cares about:
      - capacity padding: E*expected_m - total_m  (full-slab over-allocation)
      - tile padding at BLOCK_M: work if the kernel walks ceil(masked_m/BLOCK_M)
        valid tiles vs ceil(expected_m/BLOCK_M) full-slab tiles.
    """
    ins = build(M)
    masked_m = ins["masked_m"].tolist()
    expected_m = int(ins["expected_m"])
    E = int(ins["E"])
    total_m = M * ops.EXPERTS_PER_TOK
    assert sum(masked_m) == total_m, (sum(masked_m), total_m)
    capacity_rows = E * expected_m
    inv = {
        "M": M, "E": E, "expected_m": expected_m, "masked_m": masked_m,
        "min_masked": min(masked_m), "max_masked": max(masked_m),
        "total_valid_rows": total_m, "capacity_rows": capacity_rows,
        "capacity_padding_rows": capacity_rows - total_m,
        "capacity_padding_ratio": (capacity_rows - total_m) / capacity_rows,
        "tiles": {},
    }
    for bm in block_m_candidates:
        valid_tiles = sum((mm + bm - 1) // bm for mm in masked_m)
        full_tiles = E * ((expected_m + bm - 1) // bm)
        inv["tiles"][bm] = {
            "valid_tiles_ceil_masked": valid_tiles,
            "full_slab_tiles_ceil_expected": full_tiles,
            "tile_pad_vs_valid": full_tiles - valid_tiles,
            "tile_waste_ratio_if_full_slab": (full_tiles - valid_tiles) / full_tiles,
        }
    return inv
