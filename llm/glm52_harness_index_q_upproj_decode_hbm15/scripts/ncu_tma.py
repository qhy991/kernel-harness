"""NCU driver for the TMA split-K kernel (proto_tma). Usage: ncu ... python scripts/ncu_tma.py M BN SK warps stages ldg"""
from __future__ import annotations
import importlib.util, sys
from pathlib import Path
import torch, triton
H = Path("/home/qinhaiyan/Kernel-Harness/testbench/harness")
def load(n, p):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s)
    sys.modules[n] = m; s.loader.exec_module(m); return m
ops = load("_o", H / "glm52_ops.py")
sys.path.insert(0, "scripts")
import proto_tma as P
triton.set_allocator(lambda size, align, stream: torch.empty(size, dtype=torch.int8, device="cuda"))

a = sys.argv
M = int(a[1]) if len(a) > 1 else 32
BN, SK, warps, stages, ldg = (int(a[2]) if len(a) > 2 else 32,
                              int(a[3]) if len(a) > 3 else 2,
                              int(a[4]) if len(a) > 4 else 2,
                              int(a[5]) if len(a) > 5 else 4,
                              int(a[6]) if len(a) > 6 else 4)
dev = torch.device("cuda:0")
inp = ops.build_inputs("index_q_upproj", "decode", M, device=dev, seed=0)
for _ in range(3):
    P.run(inp, BN, SK, warps, stages, ldg)
torch.cuda.synchronize()
P.run(inp, BN, SK, warps, stages, ldg)
torch.cuda.synchronize()
