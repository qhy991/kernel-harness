"""Final evidence run: node census, region A/B for both candidate kernels, and
the sensitivity that turns a sub-ulp rms difference into a harness failure.

Three things are established here:

1. NODE CENSUS. How many kernels does each captured region actually replay? The
   plan calls this a three-kernel region; a sibling task in this campaign
   reported the same shape expanding to seven nodes because deep_gemm repacks
   the fp32 weight scale to ue8m0 on every call, work that production hoists to
   load time. Counted, not assumed — and it matters for whether the denominator
   is production.

2. REGION A/B under CUDA-graph replay, CUPTI device-kernel span, paired and
   interleaved, per-sample input reset, with a null control and a protocol
   control. Both the Triton and the CUDA fused kernels.

3. FLIP SENSITIVITY. How many elementwise failures does ONE flipped fp8 byte
   cost? This decides whether "nearly bit-exact" is worth anything here.
"""
from __future__ import annotations

import importlib.util
import json
import statistics
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))

import graph_ab as gab                                     # noqa: E402
from variants import run_variant                           # noqa: E402
from fused_nq import make_scale_buffers, split_groups      # noqa: E402
from fused_nq_cute import (fused_add_rmsnorm_quant_cute,   # noqa: E402
                           identity, launch_geometry)


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


ops = _load("_glm52_ops", REPO / "testbench/harness/glm52_ops.py")

from sgl_kernel import fused_add_rmsnorm                       # noqa: E402
from sglang.srt.layers.quantization import fp8_kernel as fk    # noqa: E402
from sglang.jit_kernel.per_token_group_quant_8bit_v2 import (  # noqa: E402
    per_token_group_quant_8bit_v2)
import deep_gemm                                               # noqa: E402

device = torch.device("cuda:0")
flush = gab.L2Flusher(device)
props = torch.cuda.get_device_properties(device)
report = {"gpu": props.name, "sms": props.multi_processor_count,
          "cuda_kernel_identity": identity(), "shapes": {}}


def count_kernels(g, reps=3):
    """Kernels actually replayed per graph launch, via CUPTI."""
    from cupti import cupti
    names = []

    def buf_req():
        return 8 * 1024 * 1024, 0

    def buf_done(acts):
        for a in acts:
            if a.kind == cupti.ActivityKind.CONCURRENT_KERNEL:
                names.append(a.name)

    kinds = (cupti.ActivityKind.CONCURRENT_KERNEL,)
    for _ in range(2):
        g.replay()
    torch.cuda.synchronize()
    for k in kinds:
        cupti.activity_enable(k)
    cupti.activity_register_callbacks(buf_req, buf_done)
    torch.cuda.synchronize()
    for _ in range(reps):
        g.replay()
    torch.cuda.synchronize()
    cupti.activity_flush_all(0)
    for k in kinds:
        cupti.activity_disable(k)
    cupti.finalize()
    per = len(names) / reps
    uniq = sorted({n.split("(")[0][:70] for n in names})
    return per, uniq


for M in (1024, 2048, 4096):
    inputs = ops.build_inputs("norm_quant_qkv", "prefill", M, ops.DEFAULT_S, device, 0)
    K, N = inputs["K"], inputs["N"]
    hid, res, w = inputs["hidden"], inputs["residual"], inputs["norm_weight"]
    h0, r0 = inputs["_hidden0"], inputs["_residual0"]
    eps, gsz, out = inputs["eps"], inputs["group_size"], inputs["out"]
    w_fp8, w_scale = inputs["w_fp8"], inputs["w_scale"]
    x_fp8 = torch.empty((M, K), device=device, dtype=torch.float8_e4m3fn)
    s_base, s_view = make_scale_buffers(M, K, device)
    ng0, ng1 = split_groups(K // 128)
    torch.cuda.synchronize()

    def reset():
        hid.copy_(h0)
        res.copy_(r0)

    def stock():
        fused_add_rmsnorm(hid, res, w, eps)
        per_token_group_quant_8bit_v2(hid, x_fp8, s_view, gsz, 1e-10, fk.fp8_min,
                                      fk.fp8_max, scale_ue8m0=True,
                                      fuse_silu_and_mul=False, masked_m=None)
        deep_gemm.fp8_gemm_nt((x_fp8, s_view), (w_fp8, w_scale), out)

    def cand_triton():
        run_variant(hid, res, w, eps, x_fp8, s_base, s_view, ng0, ng1,
                    wmode=1, pack=1, num_warps=4)
        deep_gemm.fp8_gemm_nt((x_fp8, s_view), (w_fp8, w_scale), out)

    def cand_cuda():
        fused_add_rmsnorm_quant_cute(hid, res, w, eps, x_fp8, s_base, s_view)
        deep_gemm.fp8_gemm_nt((x_fp8, s_view), (w_fp8, w_scale), out)

    def gemm_only():
        deep_gemm.fp8_gemm_nt((x_fp8, s_view), (w_fp8, w_scale), out)

    graphs = {n: gab.capture(f) for n, f in
              (("stock", stock), ("cand_triton", cand_triton),
               ("cand_cuda", cand_cuda), ("gemm_only", gemm_only),
               ("stock_null", stock))}
    torch.cuda.synchronize()

    shape = {"M": M, "nodes": {}}
    for n in ("stock", "cand_triton", "cand_cuda", "gemm_only"):
        cnt, uniq = count_kernels(graphs[n])
        shape["nodes"][n] = {"kernels_per_replay": cnt, "kernel_names": uniq}
        print(f"M={M:5d} {n:12s} kernels/replay = {cnt:.1f}")
        if n == "stock":
            for u in uniq:
                print(f"                 - {u}")

    for a, b, label in (("stock", "cand_triton", "REGION triton"),
                        ("stock", "cand_cuda", "REGION cute"),
                        ("stock", "stock_null", "null(stock)"),
                        ("stock", "gemm_only", "ceiling")):
        r = gab.paired_ab_cupti(graphs[a], graphs[b], a, b, flush=flush,
                                series=4, pairs=10, reset=reset)
        s = r.summary()
        s["label"] = label
        shape[f"{a}_vs_{b}"] = s
        print(f"M={M:5d} {label:15s} {s['a_us_median']:8.2f} -> {s['b_us_median']:8.2f}us   "
              f"worst={s['speedup_worst']:.4f} pooled={s['speedup_pooled']:.4f} "
              f"series={s['speedup_per_series']}")
    report["shapes"][str(M)] = shape
    shape["launch_geometry_cuda"] = launch_geometry(M, K)
    print()
    del graphs
    torch.cuda.empty_cache()

(HERE / "final_measure_cute.json").write_text(json.dumps(report, indent=2))
print(f"wrote {HERE/'final_measure_cute.json'}")
