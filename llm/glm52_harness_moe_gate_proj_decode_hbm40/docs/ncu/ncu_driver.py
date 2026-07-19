"""NCU profiling driver: profile the candidate's pack + masked-GEMM kernels in one
post-warmup call, wrapped in an NVTX range so ncu captures exactly that iteration.
Usage (under ncu): CUDA_VISIBLE_DEVICES=2 ncu --nvtx --nvtx-include "prof/" ... python ncu_driver.py <M>
"""
import sys, importlib.util
sys.path.insert(0, "/home/qinhaiyan/Kernel-Harness/testbench/harness")
import torch
import deep_gemm
import glm52_ops as ops

M = int(sys.argv[1]) if len(sys.argv) > 1 else 16
DEV = "cuda:0"; S = 65536
CAND = "/home/qinhaiyan/KDA-Pilot-Exp-worktrees/moe-gate-decode-hbm40-moe-gate-decode-hbm40-20260719/llm/glm52_harness_moe_gate_proj_decode_hbm40/candidate/candidate.py"
spec = importlib.util.spec_from_file_location("cand", CAND)
cand = importlib.util.module_from_spec(spec); spec.loader.exec_module(cand)

inp = ops.build_inputs("moe_gate", "decode", M, S, DEV, 0)
# warmup (compile/jit + allocator warm) OUTSIDE the profiled range
for _ in range(15):
    cand.run(inp)
torch.cuda.synchronize()

# profiled iteration
torch.cuda.nvtx.range_push("prof")
cand.run(inp)
torch.cuda.nvtx.range_pop()
torch.cuda.synchronize()
print(f"done M={M}")
