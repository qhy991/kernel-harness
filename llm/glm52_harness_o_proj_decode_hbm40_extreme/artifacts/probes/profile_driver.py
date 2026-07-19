"""NCU/nsys profile driver — runs the vendored candidate a bounded number of times on one
shape so a profiler can capture the fused pack kernel and the DeepGEMM kernel. Read-only wrt
the harness tree. Usage: profile_driver.py --M 16 [--iters 3]
"""
from __future__ import annotations
import sys, os, argparse, importlib.util

HARNESS = "/home/qinhaiyan/Kernel-Harness/testbench/harness"
sys.path[:] = [p for p in sys.path if p and os.path.realpath(p) != os.path.realpath(HARNESS)]
sys.path.append(HARNESS)

import torch  # noqa: E402
import glm52_ops as ops  # noqa: E402

CAND_DIR = os.path.normpath(os.path.dirname(os.path.abspath(__file__)) + "/../../candidate")
spec = importlib.util.spec_from_file_location("campaign_candidate", os.path.join(CAND_DIR, "candidate.py"))
cand = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cand)
run = cand.run

ap = argparse.ArgumentParser()
ap.add_argument("--M", type=int, required=True)
ap.add_argument("--iters", type=int, default=3)
ap.add_argument("--warmup", type=int, default=2)
args = ap.parse_args()

inputs = ops.build_inputs("o_proj", "decode", args.M, 65536, "cuda", 0)
for _ in range(args.warmup):
    run({k: (v.clone() if torch.is_tensor(v) else v) for k, v in inputs.items()})
torch.cuda.synchronize()
for _ in range(args.iters):
    run({k: (v.clone() if torch.is_tensor(v) else v) for k, v in inputs.items()})
torch.cuda.synchronize()
print(f"profile_driver done: M={args.M} iters={args.iters}")
