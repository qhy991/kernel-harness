"""NCU profiling driver for the masked FP8 grouped GEMM.

Builds the frozen inputs for one shape (seed=0, via harness build_inputs) and
issues the masked grouped GEMM under the SAME lossless knobs the candidate uses
for that shape, in a short loop. NCU profiles a single steady-state launch of the
sm100 grouped-GEMM body; warmup launches are skipped via --launch-skip.

Usage: python ncu_driver.py <M>
"""
import os, sys
sys.path.insert(0, os.path.join(os.environ["KDA_HARNESS_ROOT"], "testbench", "harness"))
import torch, glm52_ops as ops, deep_gemm

M = int(sys.argv[1])
# per-shape knobs matching candidate/candidate.py
KNOBS = {1024: (True, "nk"), 2048: (False, "mnk"), 4096: (False, "mnk")}
pdl, cdims = KNOBS[M]

inp = ops.build_inputs("moe_down", "prefill", M, device="cuda:0")
a = (inp["x_fp8"], inp["x_scale"]); b = (inp["w_fp8"], inp["w_scale"])
out = inp["out"]; mm = inp["masked_m"]; em = inp["expected_m"]

def fn():
    deep_gemm.set_pdl(pdl)
    deep_gemm.fp8_m_grouped_gemm_nt_masked(a, b, out, mm, em, compiled_dims=cdims)
    deep_gemm.set_pdl(False)

# Warmup (JIT compile + a few launches) so NCU profiles a compiled, steady kernel.
for _ in range(8):
    fn()
torch.cuda.synchronize()
# Launches NCU will attach to (it skips the warmup above via --launch-skip).
for _ in range(4):
    fn()
torch.cuda.synchronize()
