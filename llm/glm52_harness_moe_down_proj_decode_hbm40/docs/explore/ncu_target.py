"""NCU profiling target (NOT the candidate). Runs the reference masked grouped
GEMM for one shape so NCU can profile its device kernels.
  MOE_M=16 CUDA_VISIBLE_DEVICES=0 ncu ... python docs/explore/ncu_target.py
"""
from __future__ import annotations
import importlib.util, sys, os
from pathlib import Path
HARNESS = Path("/home/qinhaiyan/Kernel-Harness/testbench/harness")
def _load(name):
    spec = importlib.util.spec_from_file_location(f"_x_{name}", HARNESS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec); sys.modules[f"_x_{name}"] = mod
    spec.loader.exec_module(mod); return mod
import torch
ops = _load("glm52_ops")
import deep_gemm
DEV = torch.device("cuda:0")
M = int(os.environ.get("MOE_M", "16"))
WARMUP = int(os.environ.get("MOE_WARMUP", "10"))
MEASURE = int(os.environ.get("MOE_MEASURE", "3"))

inp = ops.build_inputs("moe_down", "decode", M, ops.DEFAULT_S, DEV, 0)
a = (inp["x_fp8"], inp["x_scale"]); b = (inp["w_fp8"], inp["w_scale"])
out = inp["out"]; mm = inp["masked_m"]; em = inp["expected_m"]

def call():
    deep_gemm.fp8_m_grouped_gemm_nt_masked(a, b, out, mm, em)

for _ in range(WARMUP):
    call()
torch.cuda.synchronize()
torch.cuda.cudart().cudaProfilerStart()
for _ in range(MEASURE):
    call()
torch.cuda.synchronize()
torch.cuda.cudart().cudaProfilerStop()
print(f"done M={M}")
