"""Run the D4 persistent kernel once for M=4096 (env NUM_PROG), for NCU profiling."""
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
d4 = importlib.util.spec_from_file_location("_d4", ROOT / "kda/d4_persistent.py")
mod = importlib.util.module_from_spec(d4)
d4.loader.exec_module(mod)

defn = json.loads((TASK / "definition.json").read_text())
ns = {"__name__": "<ref>", "__file__": "reference.py"}
exec(compile(defn["reference"], "<ref>", "exec"), ns)
get_inputs = ns["get_inputs"]
DEV = torch.device("cuda")

M = int(os.environ.get("SWEEP_M", "4096"))
NP = int(os.environ.get("NUM_PROG", "384"))
inp = get_inputs(dict(resolve_axes(defn, {"M": M})), DEV)
mod.launch_persistent(inp, inp["out"].clone(), NP)  # warmup/compile
torch.cuda.synchronize()
mod.launch_persistent(inp, inp["out"].clone(), NP)  # profiled
torch.cuda.synchronize()
print(f"ran D4 persistent M={M} NUM_PROG={NP}")
