"""Minimal single-call driver so NCU/nsys profiles exactly the candidate kernel on
real frozen inputs. Usage:  ncu --set basic python scripts/ncu_driver.py [M]
"""
from __future__ import annotations
import importlib.util, sys
from pathlib import Path
import torch

H = Path("/home/qinhaiyan/Kernel-Harness/testbench/harness")
CAND = Path(__file__).resolve().parent.parent / "candidate"
def load(n, p):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s)
    sys.modules[n] = m; s.loader.exec_module(m); return m
ops = load("_o", H / "glm52_ops.py")
sys.path.insert(0, str(CAND))
import candidate as C

M = int(sys.argv[1]) if len(sys.argv) > 1 else 32
dev = torch.device("cuda:0")
inp = ops.build_inputs("index_q_upproj", "decode", M, device=dev, seed=0)
# warmup (compile) outside the profiled region is impossible with ncu replay, but a
# couple of calls prime the Triton cache; ncu profiles each launch anyway.
for _ in range(3):
    C.run({k: (v.clone() if torch.is_tensor(v) else v) for k, v in inp.items()})
torch.cuda.synchronize()
C.run({k: (v.clone() if torch.is_tensor(v) else v) for k, v in inp.items()})
torch.cuda.synchronize()
