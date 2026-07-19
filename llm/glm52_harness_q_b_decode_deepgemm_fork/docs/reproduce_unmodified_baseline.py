#!/usr/bin/env python3
"""Reproduce unmodified-fork vs stock parity on q_b decode shapes."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

_LOADER = Path("/home/qinhaiyan/KDA-Pilot-Exp/llm/scripts/deepgemm_glm52")
sys.path.insert(0, str(_LOADER))
sys.path.insert(0, "/home/qinhaiyan/Kernel-Harness/testbench")

from loader import load_dual  # noqa: E402
from harness import glm52_ops as ops  # noqa: E402


def calc_diff(x, y):
    return float(ops.calc_diff(x, y))


def time_us(fn, warmup=5, repeat=20):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(repeat):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1e6 / repeat


def main():
    stock, fork = load_dual()
    rows = []
    for m in (16, 32):
        inputs = ops.build_inputs("q_b", "decode", m)
        out_s = torch.empty_like(inputs["out"])
        out_f = torch.empty_like(inputs["out"])

        def run_stock():
            out_s.zero_()
            stock.fp8_gemm_nt(
                (inputs["x_fp8"], inputs["x_scale"]),
                (inputs["w_fp8"], inputs["w_scale"]),
                out_s,
            )

        def run_fork():
            out_f.zero_()
            fork.fp8_gemm_nt(
                (inputs["x_fp8"], inputs["x_scale"]),
                (inputs["w_fp8"], inputs["w_scale"]),
                out_f,
            )

        run_stock()
        run_fork()
        torch.cuda.synchronize()
        diff = calc_diff(out_s, out_f)
        equal = bool(torch.equal(out_s, out_f))
        # Host-side wall times are only a coarse baseline signal; CUPTI gate is authoritative.
        ts = time_us(run_stock)
        tf = time_us(run_fork)
        row = {
            "M": m,
            "N": 16384,
            "K": 2048,
            "calc_diff": diff,
            "bitwise_equal": equal,
            "stock_host_us": ts,
            "fork_host_us": tf,
            "pass": diff <= 5e-6,
        }
        rows.append(row)
        print(row)

    out_path = Path(
        "/home/qinhaiyan/KDA-Pilot-Exp/llm/glm52_harness_q_b_decode_deepgemm_fork/docs/unmodified_fork_baseline.json"
    )
    out_path.write_text(json.dumps({"rows": rows, "fork_file": fork.__file__, "stock_file": stock.__file__}, indent=2) + "\n")
    print("wrote", out_path)
    if not all(r["pass"] for r in rows):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
