#!/usr/bin/env python3
"""Minimal NCU driver: materialize real task inputs and run the fused leader kernel a
few times so Nsight Compute can capture the fused_splitk_reduce_kernel. Non-gating —
the cold-L2 gate already promoted the leader; this only characterizes the residual floor.
"""
import importlib.util
import os
import sys

import torch

TASK = "/home/qinhaiyan/KDA-Exp/worktrees/glm52-index_k_proj_decode/testbench/tasks/glm52/index_k_proj_decode"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

# make sglang/deep_gemm importable for reference.get_inputs
ref = _load("_ref", os.path.join(TASK, "reference.py"))
sol = _load("_sol", os.path.join(TASK, "solution.py"))

dev = torch.device("cuda:0")
M = int(os.environ.get("NCU_M", "32"))
inp = ref.get_inputs({"M": M, "K": 6144, "N": 128}, dev)
# warmup (JIT compile) outside the profiled region
for _ in range(3):
    out = sol.run(**inp)
torch.cuda.synchronize()
# profiled region: a few clean launches
for _ in range(int(os.environ.get("NCU_ITERS", "5"))):
    out = sol.run(**inp)
torch.cuda.synchronize()
print("done M=", M, "out", tuple(out.shape), out.dtype)
