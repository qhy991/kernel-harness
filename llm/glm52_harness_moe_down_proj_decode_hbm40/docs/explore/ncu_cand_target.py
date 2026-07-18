"""NCU target: run the ADOPTED candidate's run() so NCU profiles its pack+GEMM.
  MOE_M=16 CUDA_VISIBLE_DEVICES=0 ncu --profile-from-start off python docs/explore/ncu_cand_target.py
"""
from __future__ import annotations
import importlib.util, sys, os
from pathlib import Path
H = Path("/home/qinhaiyan/Kernel-Harness/testbench/harness")
def L(n):
    s=importlib.util.spec_from_file_location(f"_x_{n}",H/f"{n}.py");m=importlib.util.module_from_spec(s)
    sys.modules[f"_x_{n}"]=m;s.loader.exec_module(m);return m
import torch
ops = L("glm52_ops")
spec = importlib.util.spec_from_file_location("cand", "candidate/candidate.py")
cand = importlib.util.module_from_spec(spec); spec.loader.exec_module(cand)
DEV = torch.device("cuda:0")
M = int(os.environ.get("MOE_M", "16"))
inp = ops.build_inputs("moe_down", "decode", M, ops.DEFAULT_S, DEV, 0)
for _ in range(10):
    cand.run(inp)
torch.cuda.synchronize()
torch.cuda.cudart().cudaProfilerStart()
for _ in range(3):
    cand.run(inp)
torch.cuda.synchronize()
torch.cuda.cudart().cudaProfilerStop()
print(f"done M={M}")
