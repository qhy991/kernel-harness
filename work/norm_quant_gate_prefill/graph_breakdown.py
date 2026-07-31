"""Per-kernel device breakdown of the region under CUDA-graph replay.

Answers the only question that matters before writing a kernel: how much of the
graph-replay region is (a) the norm kernel, (b) the quant kernel, (c) the GEMM,
and (d) node/scheduling overhead that no kernel accounts for.  (d) is
replay_wall - sum(kernel durations) and is the part a fusion removes by
collapsing nodes rather than by moving bytes.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile

_REPO = Path(__file__).resolve().parents[2]
_HARNESS = _REPO / "testbench" / "harness"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


ops = _load("_tb_glm52_ops", _HARNESS / "glm52_ops.py")
bench = _load("_grb", Path(__file__).resolve().parent / "graph_region_bench.py")


def breakdown(M, cand_path, device, reps=40, S=65536):
    inputs = ops.build_inputs("norm_quant_gate", "prefill", M, S, device, 0)
    h0, r0 = inputs["_hidden0"], inputs["_residual0"]

    def reset():
        inputs["hidden"].copy_(h0)
        inputs["residual"].copy_(r0)
        torch.cuda.synchronize()

    fn = (bench.make_stock(inputs) if cand_path is None
          else bench.make_candidate(cand_path, inputs))
    pool = torch.cuda.graph_pool_handle()
    reset()
    g = bench.capture(fn, pool)
    reset()

    flush = bench.Flusher(device)
    ev0, ev1 = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    wall = []
    for _ in range(reps):
        wall.append(bench._one(g, flush, ev0, ev1))
    reset()

    with profile(activities=[ProfilerActivity.CUDA], record_shapes=False) as prof:
        for _ in range(reps):
            flush()
            g.replay()
        torch.cuda.synchronize()
    reset()

    per = defaultdict(lambda: [0.0, 0])
    for e in prof.key_averages():
        if e.device_type.name != "CUDA" and e.self_device_time_total == 0:
            continue
        if e.self_device_time_total <= 0:
            continue
        per[e.key][0] += e.self_device_time_total
        per[e.key][1] += e.count

    rows = []
    for k, (tot, cnt) in sorted(per.items(), key=lambda kv: -kv[1][0]):
        rows.append({"kernel": k, "us_per_replay": tot / reps, "launches": cnt / reps})
    # the L2 flusher runs inside the profiled loop; drop it from the region sum
    kern = [r for r in rows if "vectorized_elementwise" not in r["kernel"]
            and "fill" not in r["kernel"].lower() and "zero" not in r["kernel"].lower()]
    flush_rows = [r for r in rows if r not in kern]
    dev_sum = sum(r["us_per_replay"] for r in kern)
    w = statistics.median(wall)
    return {
        "M": M,
        "replay_wall_us_median": w,
        "device_kernel_sum_us": dev_sum,
        "unaccounted_us": w - dev_sum,
        "unaccounted_frac": (w - dev_sum) / w,
        "kernels": kern,
        "excluded_as_l2_flush": flush_rows,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", default=None)
    ap.add_argument("--M", type=int, nargs="*", default=[1024, 2048, 4096])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    torch.cuda.set_device(torch.device(args.device))
    doc = {"candidate": args.candidate or "STOCK",
           "per_shape": [breakdown(M, args.candidate, torch.device(args.device))
                         for M in args.M]}
    print(json.dumps(doc, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(doc, indent=2))


if __name__ == "__main__":
    main()
