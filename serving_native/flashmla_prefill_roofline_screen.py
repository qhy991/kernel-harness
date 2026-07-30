"""Roofline screen for the GLM-5.2 ``flashmla_kv`` PREFILL leaf.

Answers one question before any candidate identity is spent: **how much
headroom does stock ``flash_mla_with_kvcache`` have at the production prefill
call shape?**

The prefill call reaches the *same* device kernel as decode --
``sm100::decode::head64::flash_fwd_splitkv_mla_fp8_sparse_kernel`` -- but with
batch = local extend tokens (1024/2048/4096) instead of 16/32.  That kernel
dequantizes the FP8 KV page to BF16 and issues **BF16** ``tcgen05`` UMMA for
both ``QK^T`` and ``P@V``, so its ceiling is the BF16 tensor roof, not the FP8
one.  This script measures:

* stock leaf latency (CUDA-graph replay p50, plus eager p50) at the locked
  prefill ABI;
* the *machine-measured* BF16 dense tensor peak on the same leased B200 in the
  same process (a large ``torch.matmul``), so the denominator is not a spec
  sheet number;
* achieved BF16 TFLOP/s and its fraction of that measured peak;
* the main/combine split from ``torch.profiler`` kernel names, which also
  proves which kernel identity actually ran.

Decode M16/M32 run in the same lease as a calibration point against the
recorded ~25.9 / ~30.9 us production spans.

Index layout is production-shaped, not uniform-random: an incremental-prefill
indexer picks a *trailing causal* window plus a strided long-range set, so
adjacent query tokens share nearly all of their selected KV.  ``--index-mode
random`` is available as a locality-destroying control to bracket the result.

Run only through ``with_hotspot_gpu.sh``.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from pathlib import Path
from typing import Any

HEADS = 64
D_QK = 576
D_V = 512
D_NOPE = 512
D_ROPE = 64
KV_DIM = 656  # 512 fp8 nope + 4*fp32 scales (16B) + 64 bf16 rope (128B)
PAGE = 64
TOPK = 2048
SOFTMAX_SCALE = 0.0625
DUMMY_PAGES = 1  # SGLang keeps a leading dummy page in the KV pool


def _gpu_uuid(torch) -> str:
    env = os.environ.get("GLM52_PHYSICAL_GPU_UUID", "").strip()
    if env:
        return env
    try:
        return str(torch.cuda.get_device_properties(0).uuid)
    except Exception:
        return "unknown"


def _build_indices(torch, device, m: int, ctx: int, mode: str) -> torch.Tensor:
    """(m, 1, TOPK) int32 physical KV indices, production-shaped by default.

    ``causal_local``: for query token t (absolute position ``prefix + t``) take
    the trailing ``TOPK // 2`` positions plus a strided sweep of the earlier
    context.  Adjacent t share every strided entry and all but one trailing
    entry, which is what a real indexer's top-k does and what gives the leaf its
    ~94% L2 hit rate.  ``random`` destroys that locality on purpose.
    """
    prefix = ctx - m
    assert prefix >= TOPK, f"need prefix >= {TOPK} to fill top-k, got {prefix}"
    pos = torch.arange(m, device=device, dtype=torch.int64) + prefix  # last valid idx
    trail = TOPK // 2
    if mode == "causal_local":
        # trailing window: pos - trail + 1 ... pos
        tail = pos.view(m, 1) - torch.arange(
            trail - 1, -1, -1, device=device, dtype=torch.int64
        ).view(1, trail)
        # strided long-range sweep over [0, pos - trail]
        head_len = (pos - trail + 1).clamp(min=1)
        frac = torch.arange(trail, device=device, dtype=torch.int64).view(1, trail)
        head = (frac * head_len.view(m, 1)) // trail
        idx = torch.cat([head, tail], dim=1)
    elif mode == "random":
        g = torch.Generator(device=device)
        g.manual_seed(1234)
        r = torch.rand((m, TOPK), device=device, generator=g)
        idx = (r * (pos + 1).view(m, 1).to(r.dtype)).to(torch.int64)
    else:
        raise ValueError(f"unknown index mode {mode}")
    idx = idx.clamp_(0, ctx - 1)
    # logical token -> physical slot: SGLang reserves a leading dummy page
    idx = idx + DUMMY_PAGES * PAGE
    return idx.to(torch.int32).view(m, 1, TOPK).contiguous()


def _build_inputs(torch, device, m: int, ctx: int, mode: str) -> dict[str, Any]:
    g = torch.Generator(device=device)
    g.manual_seed(20260730 + m)
    q = torch.randn(
        (m, 1, HEADS, D_QK), device=device, dtype=torch.bfloat16, generator=g
    )
    num_pages = (ctx + PAGE - 1) // PAGE + DUMMY_PAGES
    kv = torch.empty((num_pages, PAGE, 1, KV_DIM), device=device, dtype=torch.uint8)
    # nope: fp8 e4m3 payload; scales: 4 x fp32; rope: 64 x bf16
    nope = (
        torch.randn(
            (num_pages, PAGE, 1, D_NOPE), device=device, dtype=torch.float32, generator=g
        )
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
    )
    kv[..., :D_NOPE] = nope
    scales = (
        torch.rand(
            (num_pages, PAGE, 1, 4), device=device, dtype=torch.float32, generator=g
        )
        * 0.05
        + 0.01
    )
    kv[..., D_NOPE : D_NOPE + 16] = scales.view(torch.uint8).view(
        num_pages, PAGE, 1, 16
    )
    rope = torch.randn(
        (num_pages, PAGE, 1, D_ROPE), device=device, dtype=torch.bfloat16, generator=g
    )
    kv[..., D_NOPE + 16 :] = rope.view(torch.uint8).view(num_pages, PAGE, 1, 128)
    k_cache = kv.view(torch.float8_e4m3fn).contiguous()

    indices = _build_indices(torch, device, m, ctx, mode)
    cache_seqlens = torch.full((m,), TOPK, device=device, dtype=torch.int32)
    block_table = torch.empty((m, 0), device=device, dtype=torch.int32)

    from sgl_kernel.flash_mla import get_mla_metadata

    meta, num_splits = get_mla_metadata(
        cache_seqlens=cache_seqlens,
        num_q_tokens_per_head_k=1 * HEADS // 1,
        num_heads_k=1,
        num_heads_q=HEADS,
        is_fp8_kvcache=True,
        topk=TOPK,
    )
    return {
        "q": q,
        "k_cache": k_cache,
        "cache_seqlens": cache_seqlens,
        "indices": indices,
        "block_table": block_table,
        "tile_scheduler_metadata": meta,
        "num_splits": num_splits,
    }


def _call(inp: dict[str, Any]):
    from sgl_kernel.flash_mla import flash_mla_with_kvcache

    return flash_mla_with_kvcache(
        q=inp["q"],
        k_cache=inp["k_cache"],
        block_table=inp["block_table"],
        cache_seqlens=inp["cache_seqlens"],
        head_dim_v=D_V,
        tile_scheduler_metadata=inp["tile_scheduler_metadata"],
        num_splits=inp["num_splits"],
        softmax_scale=SOFTMAX_SCALE,
        causal=False,
        is_fp8_kvcache=True,
        indices=inp["indices"],
    )


def _time_graph(torch, inp: dict[str, Any], reps: int) -> list[float]:
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(5):
            _call(inp)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _call(inp)
    for _ in range(3):
        graph.replay()
    torch.cuda.synchronize()
    start = [torch.cuda.Event(enable_timing=True) for _ in range(reps)]
    end = [torch.cuda.Event(enable_timing=True) for _ in range(reps)]
    for i in range(reps):
        start[i].record()
        graph.replay()
        end[i].record()
    torch.cuda.synchronize()
    return [start[i].elapsed_time(end[i]) * 1e3 for i in range(reps)]  # us


def _time_eager(torch, inp: dict[str, Any], reps: int) -> list[float]:
    for _ in range(5):
        _call(inp)
    torch.cuda.synchronize()
    start = [torch.cuda.Event(enable_timing=True) for _ in range(reps)]
    end = [torch.cuda.Event(enable_timing=True) for _ in range(reps)]
    for i in range(reps):
        start[i].record()
        _call(inp)
        end[i].record()
    torch.cuda.synchronize()
    return [start[i].elapsed_time(end[i]) * 1e3 for i in range(reps)]


def _measure_bf16_peak(torch, device) -> float:
    """Machine-measured dense BF16 tensor peak (TFLOP/s) on this same GPU."""
    n = 8192
    a = torch.randn((n, n), device=device, dtype=torch.bfloat16)
    b = torch.randn((n, n), device=device, dtype=torch.bfloat16)
    c = torch.empty((n, n), device=device, dtype=torch.bfloat16)
    for _ in range(5):
        torch.matmul(a, b, out=c)
    torch.cuda.synchronize()
    reps = 50
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(reps):
        torch.matmul(a, b, out=c)
    e.record()
    torch.cuda.synchronize()
    sec = s.elapsed_time(e) * 1e-3 / reps
    return (2.0 * n * n * n) / sec / 1e12


def _kernel_split(torch, inp: dict[str, Any], call=None) -> dict[str, float]:
    """Per-kernel us from torch.profiler; proves which kernel identity ran."""
    from torch.profiler import ProfilerActivity, profile

    fn = call if call is not None else (lambda: _call(inp))
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA], record_shapes=False) as prof:
        for _ in range(10):
            fn()
        torch.cuda.synchronize()
    out: dict[str, float] = {}
    for evt in prof.key_averages():
        dur = getattr(evt, "self_device_time_total", 0.0) or 0.0
        if dur > 0 and evt.key:
            out[evt.key] = dur / 10.0
    return dict(sorted(out.items(), key=lambda kv: -kv[1])[:8])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefill-m", type=int, nargs="*", default=[1024, 2048, 4096])
    ap.add_argument("--decode-m", type=int, nargs="*", default=[16, 32])
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--decode-ctx", type=int, default=8192)
    ap.add_argument("--reps", type=int, default=60)
    ap.add_argument("--index-mode", default="causal_local", choices=["causal_local", "random"])
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    import torch

    if not torch.cuda.is_available():
        print("no CUDA device visible", file=sys.stderr)
        return 3
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    props = torch.cuda.get_device_properties(0)

    record: dict[str, Any] = {
        "gpu": props.name,
        "gpu_uuid": _gpu_uuid(torch),
        "sm_count": props.multi_processor_count,
        "torch": torch.__version__,
        "index_mode": args.index_mode,
        "ctx_prefill": args.ctx,
        "ctx_decode": args.decode_ctx,
        "reps": args.reps,
        "rows": [],
    }
    bf16_peak = _measure_bf16_peak(torch, device)
    record["bf16_dense_peak_tflops_measured"] = round(bf16_peak, 1)
    print(f"# measured dense BF16 tensor peak: {bf16_peak:.1f} TFLOP/s", flush=True)

    for phase, ms, ctx in (("prefill", args.prefill_m, args.ctx), ("decode", args.decode_m, args.decode_ctx)):
        for m in ms:
            inp = _build_inputs(torch, device, m, ctx, args.index_mode)
            out, lse = _call(inp)
            torch.cuda.synchronize()
            assert tuple(out.shape) == (m, 1, HEADS, D_V), out.shape
            g_us = _time_graph(torch, inp, args.reps)
            e_us = _time_eager(torch, inp, args.reps)
            split = _kernel_split(torch, inp)
            # BF16 MMA work actually issued by this kernel: QK^T over D_QK and
            # P@V over D_V, for every (token, head, selected-kv) triple.
            flops = 2.0 * m * HEADS * TOPK * (D_QK + D_V)
            p50 = statistics.median(g_us)
            tflops = flops / (p50 * 1e-6) / 1e12
            kv_bytes = float(m) * TOPK * KV_DIM
            row = {
                "phase": phase,
                "m": m,
                "graph_p50_us": round(p50, 3),
                "graph_p10_us": round(statistics.quantiles(g_us, n=10)[0], 3),
                "graph_p90_us": round(statistics.quantiles(g_us, n=10)[-1], 3),
                "eager_p50_us": round(statistics.median(e_us), 3),
                "bf16_mma_gflop": round(flops / 1e9, 2),
                "achieved_bf16_tflops": round(tflops, 1),
                "frac_of_measured_bf16_peak": round(tflops / bf16_peak, 4),
                "kv_gather_gb": round(kv_bytes / 1e9, 4),
                "kv_gather_gbps_if_no_reuse": round(kv_bytes / (p50 * 1e-6) / 1e9, 1),
                "kernels_us": {k: round(v, 2) for k, v in split.items()},
            }
            record["rows"].append(row)
            print(
                f"{phase} M={m:<5} graph_p50={row['graph_p50_us']:>10.3f}us "
                f"eager_p50={row['eager_p50_us']:>10.3f}us "
                f"bf16={row['achieved_bf16_tflops']:>7.1f} TF/s "
                f"({100*row['frac_of_measured_bf16_peak']:.1f}% of peak)",
                flush=True,
            )
            for k, v in row["kernels_us"].items():
                print(f"    {v:>10.2f}us  {k[:110]}", flush=True)
            del inp, out, lse
            torch.cuda.empty_cache()

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(record, indent=2) + "\n")
        print(f"wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
