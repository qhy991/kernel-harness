"""NCU profiling driver. Profiles ONE steady-state run() of a chosen candidate on a
chosen shape, scoped via cudaProfilerStart/Stop (run under `ncu --profile-from-start off`).

Env:
  PROF_CAND = path to candidate module (candidate.py) OR 'reference'
  PROF_M    = 16 or 32
"""
import importlib.util, os, sys
from pathlib import Path
import torch

H = Path("/home/qinhaiyan/Kernel-Harness/testbench/harness")
def load_m(n, path=None):
    p = path or (H / f"{n}.py")
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s); sys.modules[s.name] = m; s.loader.exec_module(m); return m
sys.path[:] = [p for p in sys.path if p and Path(p).resolve() != H]
ops = load_m("glm52_ops")

M = int(os.environ.get("PROF_M", "16"))
CAND = os.environ["PROF_CAND"]
dev = torch.device("cuda:0")
inputs = ops.build_inputs("o_proj", "decode", M, ops.DEFAULT_S, dev, 0)
def clone(d): return {k: (v.clone() if torch.is_tensor(v) else v) for k, v in d.items()}

if CAND == "reference":
    def run(ins): return ops.reference("o_proj", "decode", ins)
else:
    cm = load_m("_cand_mod", Path(CAND))
    run = cm.run

# warmup: compile ext / autotune / cache JIT, all before the profiled region
for _ in range(30):
    run(clone(inputs))
torch.cuda.synchronize()

torch.cuda.cudart().cudaProfilerStart()
run(clone(inputs))
torch.cuda.synchronize()
torch.cuda.cudart().cudaProfilerStop()
