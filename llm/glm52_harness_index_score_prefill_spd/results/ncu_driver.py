"""Standalone NCU driver: isolates the dense sm100_mqa_logits kernel.

Builds the EXACT frozen inputs via glm52_ops.build_inputs (same dict the gate
uses) and calls deep_gemm.fp8_mqa_logits. No re-quantize / re-seed. Runs a few
warmup calls (skipped by ncu -s) then the profiled call(s).

Usage:
  python ncu_driver.py <M> <n_warmup> <n_prof>
"""
import os, sys

HARNESS = os.environ.get("KDA_HARNESS_ROOT", "/home/qinhaiyan/Kernel-Harness")
sys.path.insert(0, os.path.join(HARNESS, "testbench"))

import torch
import deep_gemm
from harness import glm52_ops

def main():
    M = int(sys.argv[1]) if len(sys.argv) > 1 else 1024
    n_warmup = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    n_prof = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    S = glm52_ops.DEFAULT_S
    dev = torch.device("cuda:0")
    inp = glm52_ops.build_inputs("index_score", "prefill", M, S, dev, seed=0)

    def call():
        return deep_gemm.fp8_mqa_logits(
            inp["q_fp8"], (inp["k_fp8"], inp["k_scale"]), inp["weights"],
            inp["ks"], inp["ke"], clean_logits=False)

    for _ in range(n_warmup):
        call()
    torch.cuda.synchronize()
    for _ in range(n_prof):
        out = call()
    torch.cuda.synchronize()
    print(f"M={M} out.shape={tuple(out.shape)} dtype={out.dtype} "
          f"sum={out.float().sum().item():.4e}", flush=True)

if __name__ == "__main__":
    main()
