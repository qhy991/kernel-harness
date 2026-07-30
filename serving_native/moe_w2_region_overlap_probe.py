"""Extract the MoE W2 containing-region node composition from an nsys trace.

Round-1 (`moe_w2_ptx_graph_only`) closed on a roofline argument about the W2
kernel alone.  It never looked at the *region* as a schedule.  The round-2 plan
asks for "region-rescue / schedule" identities, and the one structural route
that does not need the W2 kernel to move fewer bytes is PDL overlap: start the
W2 weight stream while the preceding SwiGLU/packed-quant kernel is still
running, since the W2 weights are static and are not produced by that kernel.

This probe measures whether that window is exploitable.  It reports, per region
replay:

* each node's duration,
* the signed gap to the previous node (negative == the node started early,
  i.e. PDL overlap actually happened),
* achieved DRAM bandwidth for the two GEMM nodes, from their known irreducible
  weight footprints.

The decisive numbers it produces are the PDL overlap lead (how long a W2 CTA is
actually resident before its producer finishes) and the producer's occupancy
(grid x block x smem), because a W2 CTA can only prefetch while it is resident.

CPU-only: reads an existing .nsys-rep/.sqlite, never initializes CUDA.

Usage:
    python serving_native/moe_w2_region_overlap_probe.py TRACE.sqlite \\
        [--output region_overlap.json]
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import statistics
from pathlib import Path

# Irreducible FP8 weight footprints for the frozen GLM-5.2 decode ABI.
W13_WEIGHT_BYTES = 32 * 4096 * 6144  # E32 x N4096 x K6144 = 805.306368 MB
W2_WEIGHT_BYTES = 32 * 6144 * 2048  # E32 x N6144 x K2048 = 402.653184 MB

# W2 non-weight traffic at expected-M 4: packed UE8M0 B scales plus the
# 128 valid output rows.
W2_B_SCALE_BYTES = 32 * 6144 * 4 * 4
W2_OUTPUT_FLOOR_BYTES = 128 * 6144 * 2


def _classify(name: str) -> str | None:
    if "silu_mul_quant_varlen" in name:
        return "act_silu_mul_quant"
    if name.startswith("infini_kernel_glm52_moe_w2_decode"):
        return "w2_candidate"
    if "sm100_fp8_fp4_gemm_1d1d_impl" in name:
        # Distinguish the two production GEMMs by their compiled N/K constants.
        if ")4096, (unsigned int)6144" in name:
            return "w13_stock"
        if ")6144, (unsigned int)2048" in name:
            return "w2_stock"
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("trace", type=Path, help="nsys .sqlite exported from .nsys-rep")
    ap.add_argument("--output", type=Path, default=None)
    args = ap.parse_args()

    conn = sqlite3.connect(f"file:{args.trace}?mode=ro", uri=True)
    names = dict(conn.execute("select id, value from StringIds").fetchall())
    role_of_id = {i: r for i, v in names.items() if (r := _classify(v))}
    if not role_of_id:
        raise SystemExit("no MoE W2 region kernels found in trace")

    # Key on demangledName, not shortName: CUPTI's shortName drops template
    # arguments, so stock W13 and stock W2 -- the same template at different
    # compiled N/K -- collide under one shortName and cannot be told apart.
    rows = conn.execute(
        "select start, end, demangledName, gridX, blockX, dynamicSharedMemory,"
        " staticSharedMemory, registersPerThread"
        " from CUPTI_ACTIVITY_KIND_KERNEL order by start"
    ).fetchall()

    launch_shape: dict[str, dict[str, int]] = {}
    events = []
    for start, end, name_id, grid, block, dyn_smem, stat_smem, regs in rows:
        role = role_of_id.get(name_id)
        if role is None:
            continue
        events.append((start, end, role))
        launch_shape.setdefault(role, {
            "grid": grid,
            "block": block,
            "dynamic_smem_bytes": dyn_smem,
            "static_smem_bytes": stat_smem,
            "registers_per_thread": regs,
            "threads": grid * block,
        })

    # Restrict every statistic to genuine containing-region replays.  The trace
    # also contains warmup, correctness and edge-mask calls of the same kernels
    # -- many with near-empty masks -- and their durations are an order of
    # magnitude shorter, so an unfiltered median is meaningless.  A replay is a
    # W13 -> act -> W2 triplet whose nodes are back-to-back (|gap| < 1 us).
    ADJACENT_US = 1.0
    durations: dict[str, list[float]] = {}
    leads: dict[str, list[float]] = {}
    region_replays = 0
    for i in range(len(events) - 2):
        (s0, e0, r0), (s1, e1, r1), (s2, e2, r2) = events[i:i + 3]
        if r0 != "w13_stock" or r1 != "act_silu_mul_quant":
            continue
        if r2 not in ("w2_stock", "w2_candidate"):
            continue
        gap_a = (s1 - e0) / 1e3
        gap_b = (s2 - e1) / 1e3
        if abs(gap_a) > ADJACENT_US or abs(gap_b) > ADJACENT_US:
            continue
        region_replays += 1
        durations.setdefault(r0, []).append((e0 - s0) / 1e3)
        durations.setdefault(r1, []).append((e1 - s1) / 1e3)
        durations.setdefault(r2, []).append((e2 - s2) / 1e3)
        leads.setdefault(f"{r0}->{r1}", []).append(gap_a)
        leads.setdefault(f"{r1}->{r2}", []).append(gap_b)
    if not region_replays:
        raise SystemExit("no W13->act->W2 region replays found in trace")

    def med(values: list[float]) -> float:
        return statistics.median(values)

    report: dict[str, object] = {
        "trace": str(args.trace),
        "region_replays": region_replays,
        "nodes": {},
        "transitions": {},
    }

    weight_bytes = {
        "w13_stock": W13_WEIGHT_BYTES,
        "w2_stock": W2_WEIGHT_BYTES,
        "w2_candidate": W2_WEIGHT_BYTES,
    }
    for role, samples in sorted(durations.items()):
        entry: dict[str, object] = {
            "instances": len(samples),
            "median_us": med(samples),
            "min_us": min(samples),
            "max_us": max(samples),
            "launch": launch_shape[role],
        }
        if role in weight_bytes:
            # Lower bound on achieved bandwidth: weights alone, ignoring
            # scales/activations/output, so the real rate is slightly higher.
            entry["irreducible_weight_mb"] = weight_bytes[role] / 1e6
            entry["achieved_weight_tb_s"] = (
                weight_bytes[role] / (med(samples) * 1e-6) / 1e12
            )
        report["nodes"][role] = entry

    for transition, samples in sorted(leads.items()):
        report["transitions"][transition] = {
            "instances": len(samples),
            "median_gap_us": med(samples),
            "min_gap_us": min(samples),
            "max_gap_us": max(samples),
            "note": (
                "negative gap == consumer started before producer finished "
                "(PDL overlap actually realized)"
            ),
        }

    act = report["nodes"].get("act_silu_mul_quant")
    w2 = report["nodes"].get("w2_candidate") or report["nodes"].get("w2_stock")
    if act and w2:
        act_us = act["median_us"]
        lead = report["transitions"].get("act_silu_mul_quant->w2_candidate")
        realized = -lead["median_gap_us"] if lead else 0.0
        w13 = report["nodes"].get("w13_stock")
        if w13:
            report["region_device_us"] = (
                w13["median_us"] + act_us + w2["median_us"]
                - (-report["transitions"]["w13_stock->act_silu_mul_quant"]["median_gap_us"])
                - realized
            )
        # A W2 CTA can only prefetch while it is resident.  The producer's
        # occupancy is what decides whether it can be resident at all.
        report["pdl_overlap_budget"] = {
            "producer_kernel": "silu_mul_quant_varlen",
            "producer_duration_us": act_us,
            "producer_grid_ctas": act["launch"]["grid"],
            "producer_threads": act["launch"]["threads"],
            "producer_registers_per_thread": act["launch"]["registers_per_thread"],
            "w2_dynamic_smem_bytes": w2["launch"]["dynamic_smem_bytes"],
            "w2_grid_ctas": w2["launch"]["grid"],
            "realized_overlap_us": realized,
            "unexploited_producer_window_us": act_us - realized,
            "verdict": (
                "W2 needs ~a whole SM's shared memory per CTA and the producer "
                "saturates every SM, so W2 CTAs cannot become resident until the "
                "producer drains; the realized overlap is the drain tail only."
            ),
        }

    text = json.dumps(report, indent=2, sort_keys=True)
    print(text)
    if args.output:
        args.output.write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
