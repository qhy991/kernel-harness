#!/usr/bin/env python3
"""Time packed-full (current) vs fused (new) under the exact gate protocol."""
import sys, statistics
sys.path.insert(0, "/home/qinhaiyan/KDA-Pilot-Exp/llm/scripts/deepgemm_glm52")
sys.path.insert(0, "/home/qinhaiyan/Kernel-Harness/testbench")
import torch
from harness import glm52_ops as ops
from harness import timing as tb
from loader import load_deep_gemm_experimental
from torch.utils.cpp_extension import load as _load_ext
CAND = "/home/qinhaiyan/KDA-Pilot-Exp-worktrees/q-b-deepgemm-fork-hbm35-deepgemm-fork-hbm35-20260719/llm/glm52_harness_q_b_decode_deepgemm_fork/candidate"
pack_scales = _load_ext(name="glm52_qb_decode_fork_scale_pack", sources=[CAND+"/scale_pack.cu"], verbose=False).pack_scales
fork = load_deep_gemm_experimental()
HBM = 8.0e12

def med(fn):
    ts = tb.bench_gpu_time_with_cupti(fn, warmup=20, rep=150, cold_l2_cache=True, device="cuda")
    ts = sorted(ts)
    return statistics.median(ts)*1e3, ts[len(ts)//10]*1e3, ts[-(len(ts)//10)-1]*1e3

torch.cuda.set_device(0)
for M in (16, 32):
    inp = ops.build_inputs("q_b","decode",M)
    x_fp8,w_fp8,out = inp["x_fp8"],inp["w_fp8"],inp["out"]
    xs,ws = inp["x_scale"],inp["w_scale"]
    _,byts,_ = ops.cost("q_b","decode",M)
    ceil = byts/(0.35*HBM)*1e6

    def packed():
        xp,wp = pack_scales(xs,ws)
        fork.fp8_gemm_nt((x_fp8,xp),(w_fp8,wp),out)
    def fused():
        fork.fp8_gemm_nt_fused((x_fp8,xs),(w_fp8,ws),out)

    for name,fn in (("packed",packed),("fused ",fused)):
        m,p10,p90 = med(fn)
        bw = byts/(m*1e-6*HBM)*100
        tag = "PASS>35%" if m < ceil else "  <35% "
        print(f"M={M} {name}: median={m:6.3f}us  p10={p10:6.3f}  p90={p90:6.3f}  HBM={bw:5.2f}%  ceil={ceil:.3f}us [{tag}]")
