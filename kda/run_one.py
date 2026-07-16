"""Run the shipped run() once for a single M (env SWEEP_M), for NCU profiling.

CUDA_VISIBLE_DEVICES=3 SWEEP_M=1024 ncu ... <python> kda/run_one.py
"""
import importlib.util
import json
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "testbench"))
from harness.inputs import resolve_axes  # noqa: E402

TASK = ROOT / "testbench/tasks/glm52/moe_gate_proj_prefill"
spec = importlib.util.spec_from_file_location("_sol", TASK / "solution.py")
sol = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sol)

defn = json.loads((TASK / "definition.json").read_text())
ns = {"__name__": "<ref>", "__file__": "reference.py"}
exec(compile(defn["reference"], "<ref>", "exec"), ns)
get_inputs = ns["get_inputs"]
order = list(defn["inputs"].keys())
DEV = torch.device("cuda")

M = int(os.environ.get("SWEEP_M", "1024"))
d = get_inputs(dict(resolve_axes(defn, {"M": M})), DEV)
args = [d[k] for k in order]

# warmup (compile) outside the profiled region
sol.run(*[a.clone() if isinstance(a, torch.Tensor) else a for a in args])
torch.cuda.synchronize()

# one profiled launch
sol.run(*[a.clone() if isinstance(a, torch.Tensor) else a for a in args])
torch.cuda.synchronize()
print(f"ran M={M}")
