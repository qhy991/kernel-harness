#!/usr/bin/env python3
"""Decompose the q_b candidate span and measure the cold-L2 pure-read ceiling.

Uses the harness's EXACT timing function (CUPTI cold-L2 device-kernel span) so
numbers are directly comparable to the authoritative gate.

Outputs, per M in {16,32}:
  - pack_only    : the UE8M0 scale-pack kernel span
  - gemm_only    : fork fp8_gemm_nt span (scales pre-packed)
  - full         : pack + gemm (== candidate run() span)
  - pure_read_*  : tuned triton read of exactly the 32 MiB weight (physical BW ceiling)

BW% = bytes / (span_s * 8e12). Target campaign bar: >35% on full.
"""
from __future__ import annotations
import json, os, sys, statistics
from pathlib import Path

import torch
import triton
import triton.language as tl

sys.path.insert(0, "/home/qinhaiyan/KDA-Pilot-Exp/llm/scripts/deepgemm_glm52")
sys.path.insert(0, "/home/qinhaiyan/Kernel-Harness/testbench")

from harness import glm52_ops as ops           # noqa: E402
from harness import timing as tb_timing          # noqa: E402
from loader import load_deep_gemm_experimental   # noqa: E402

HERE = Path(__file__).resolve().parent
CAND = HERE.parent / "candidate"
sys.path.insert(0, str(CAND))

fork = load_deep_gemm_experimental()

# Build the exact fused UE8M0 pack extension the candidate uses.
from torch.utils.cpp_extension import load as _load_ext
_ext = _load_ext(name="glm52_qb_decode_fork_scale_pack",
                 sources=[str(CAND / "scale_pack.cu")], verbose=False)
pack_scales = _ext.pack_scales

HBM = 8.0e12
WARMUP = 20
REP = 120


def bw_pct(bytes_, span_us):
    # span is microseconds (med_us returns us); us -> s is 1e-6.
    return bytes_ / (span_us * 1e-6) / HBM


def med_us(fn, setup=None):
    ts = tb_timing.bench_gpu_time_with_cupti(
        fn, warmup=WARMUP, rep=REP, setup=setup, cold_l2_cache=True, device="cuda")
    ts = sorted(ts)
    return statistics.median(ts) * 1e3, ts[len(ts)//10] * 1e3, ts[-(len(ts)//10)-1] * 1e3


@triton.jit
def _read_kernel(w_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    # grid-stride over int16 chunks (view weight as int16 for wide loads)
    acc = tl.zeros((BLOCK,), dtype=tl.int32)
    stride = nprog * BLOCK
    start = pid * BLOCK
    while start < n:
        offs = start + tl.arange(0, BLOCK)
        m = offs < n
        v = tl.load(w_ptr + offs, mask=m, other=0)
        acc += v.to(tl.int32)
        start += stride
    s = tl.sum(acc)
    tl.store(out_ptr + pid, s)


def make_pure_read(w_fp8, grid_n, BLOCK):
    # view as int16 to get 2-byte elements -> half the element count, wide loads
    w16 = w_fp8.view(torch.int16).reshape(-1)
    n = w16.numel()
    scratch = torch.zeros(grid_n, dtype=torch.int32, device=w_fp8.device)

    def fn():
        _read_kernel[(grid_n,)](w16, scratch, n, BLOCK=BLOCK)
    return fn


def main():
    dev = "cuda"
    torch.cuda.set_device(0)
    print("GPU:", torch.cuda.get_device_name(0),
          "L2=", torch.cuda.get_device_properties(0).L2_cache_size // (1024*1024), "MiB")
    results = {}
    for M in (16, 32):
        inp = ops.build_inputs("q_b", "decode", M)
        x_fp8, w_fp8 = inp["x_fp8"], inp["w_fp8"]
        x_scale, w_scale = inp["x_scale"], inp["w_scale"]
        out = inp["out"]
        flops, byts, _ = ops.cost("q_b", "decode", M)
        w_bytes = w_fp8.numel() * w_fp8.element_size()  # 32 MiB

        xp, wp = pack_scales(x_scale, w_scale)

        def full():
            xp2, wp2 = pack_scales(x_scale, w_scale)
            fork.fp8_gemm_nt((x_fp8, xp2), (w_fp8, wp2), out)

        def gemm_only():
            fork.fp8_gemm_nt((x_fp8, xp), (w_fp8, wp), out)

        def pack_only():
            pack_scales(x_scale, w_scale)

        r = {"M": M, "bytes": byts, "w_bytes": w_bytes}
        for name, fn in (("pack_only", pack_only), ("gemm_only", gemm_only), ("full", full)):
            md, p10, p90 = med_us(fn)
            # pack_only moves only the f32 scales; gemm/full move the full byte model.
            b = byts if name != "pack_only" else (x_scale.numel()+w_scale.numel())*4
            r[name] = {"us": round(md, 3), "p10": round(p10,3), "p90": round(p90,3),
                       "bw": round(bw_pct(b, md), 4)}
        # pure read ceiling: sweep grid/block, keep best (lowest us)
        best = None
        for grid_n in (132, 148, 264, 296, 512, 1024):
            for BLOCK in (1024, 2048, 4096):
                fn = make_pure_read(w_fp8, grid_n, BLOCK)
                try:
                    md, p10, p90 = med_us(fn)
                except Exception as e:
                    continue
                cand = {"grid": grid_n, "BLOCK": BLOCK, "us": round(md,3),
                        "bw": round(bw_pct(w_bytes, md), 4)}
                if best is None or md < best["us"]:
                    best = cand
        r["pure_read_best"] = best
        r["pure_read_bw_on_full_bytes"] = round(bw_pct(byts, best["us"]), 4) if best else None
        # also: implied ceiling BW% if the GEMM read all `byts` at the pure-read rate
        if best:
            span_for_full = best["us"] * (byts / w_bytes)  # scale time to full bytes
            r["ceiling_bw_full"] = round(bw_pct(byts, span_for_full), 4)
            r["ceiling_us_full"] = round(span_for_full, 3)
        results[str(M)] = r
        print(json.dumps(r, indent=2))

    outp = HERE / "decompose.json"
    outp.write_text(json.dumps(results, indent=2) + "\n")
    print("wrote", outp)


if __name__ == "__main__":
    main()
