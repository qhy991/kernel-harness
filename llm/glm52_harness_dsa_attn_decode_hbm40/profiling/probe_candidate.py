#!/usr/bin/env python3
"""Quick correctness + timing probe for the candidate, using the harness's own
compare() (three-layer calc_diff gate) and timing module. Not the authoritative
gate (that is run.sh with repeat=10), but a fast signal before committing.

  python probe_candidate.py [--M 16] [--S-report]
"""
from __future__ import annotations
import argparse, importlib.util, os, sys

HARNESS = os.environ.get("KDA_HARNESS_ROOT", "/home/qinhaiyan/Kernel-Harness")
sys.path.insert(0, os.path.join(HARNESS, "testbench", "harness"))
import torch
import glm52_ops
import timing as tb_timing

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location(
    "cand", os.path.join(HERE, "candidate", "candidate.py"))
cand = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cand)


def probe(M):
    dev = torch.device("cuda:0")
    inp = glm52_ops.build_inputs("dsa_attn", "decode", M, glm52_ops.DEFAULT_S, dev,
                                 glm52_ops.DEFAULT_SEED)
    ref = glm52_ops.reference("dsa_attn", "decode", inp)
    out = cand.run(inp)
    r = glm52_ops.compare(ref, out, "dsa_attn", "decode", inp)
    bytes_hbm = glm52_ops.cost("dsa_attn", "decode", M, glm52_ops.DEFAULT_S)[1]

    # rebuild inputs fresh for timing (setup returns args per iter, cost untimed)
    def setup():
        i = glm52_ops.build_inputs("dsa_attn", "decode", M, glm52_ops.DEFAULT_S, dev,
                                   glm52_ops.DEFAULT_SEED)
        return [i]

    cand_ms = tb_timing.time_runnable(lambda a: cand.run(a[0]), setup=setup,
                                      warmup=10, rep=50, device="cuda")
    ref_ms = tb_timing.time_runnable(
        lambda a: glm52_ops.reference("dsa_attn", "decode", a[0]), setup=setup,
        warmup=10, rep=50, device="cuda")
    cand_us, ref_us = cand_ms * 1e3, ref_ms * 1e3
    util = bytes_hbm / (cand_us * 1e-6) / 8.0e12
    ceil = {16: 12.533760, 32: 25.067520}[M]
    print(f"[M={M}] S={cand._split_factor(M)}  "
          f"pass={r.get('pass_')}  calc_diff={r.get('calc_diff'):.3e} "
          f"(tol 5e-6)  cosine={r.get('cosine')}")
    print(f"        cand={cand_us:.3f}us  ref={ref_us:.3f}us  "
          f"HBM_util={util*100:.2f}%  ceiling<{ceil}us  "
          f"{'WIN' if cand_us < ceil else 'miss'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--M", type=int, default=0)
    a = ap.parse_args()
    Ms = [a.M] if a.M else [16, 32]
    for M in Ms:
        probe(M)
