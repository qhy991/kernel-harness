"""Infra sanity: stock deep_gemm (reference) vs fork deep_gemm_experimental
(candidate) in ONE process. With an UNMODIFIED kernel copy, calc_diff must be ~0
and the two modules must be distinct objects with distinct files.
"""
import os, sys
HARNESS = os.environ.get("KDA_HARNESS_ROOT", "/home/qinhaiyan/Kernel-Harness")
sys.path.insert(0, os.path.join(HARNESS, "testbench"))

import torch
import deep_gemm
from harness import glm52_ops

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "candidate")))
import candidate as cand

def check(M):
    S = glm52_ops.DEFAULT_S
    dev = torch.device("cuda:0")
    inp = glm52_ops.build_inputs("index_score", "prefill", M, S, dev, seed=0)
    ref = deep_gemm.fp8_mqa_logits(inp["q_fp8"], (inp["k_fp8"], inp["k_scale"]),
                                   inp["weights"], inp["ks"], inp["ke"], clean_logits=False)
    out = cand.run(inp)
    cd = glm52_ops.calc_diff(ref, out)
    mad = (ref.float() - out.float()).abs().max().item()
    print(f"M={M}: ref{tuple(ref.shape)}/{ref.dtype} cand{tuple(out.shape)}/{out.dtype} "
          f"calc_diff={cd:.3e} max_abs_diff={mad:.3e}", flush=True)
    return cd

print("stock deep_gemm :", deep_gemm.__file__)
print("fork  experimental:", cand._dg.__file__)
print("distinct module :", deep_gemm is not cand._dg)
print("fork jit cache  :", getattr(cand._dg, "__dg_jit_cache__", "?"))
worst = max(check(M) for M in (1024, 2048, 4096))
print("WORST_CALC_DIFF=%.3e" % worst)
print("INFRA_OK" if worst <= 5e-6 else "INFRA_FAIL")
