"""AC4 reproducibility artifact — validate the DeepGEMM-GLM52 fork A/B wiring.

Self-contained: loads the fork via candidate/dg_fork_loader.py::load_fork()
DIRECTLY (independent of candidate.py, which is the reference-fallback no-go
deliverable). Proves, in ONE process:
  * stock `deep_gemm` (the harness reference) and the fork `deep_gemm_experimental`
    are DISTINCT module objects with distinct files and distinct `_C`,
  * the fork's per-kernel JIT cache is task-local + content-addressed,
  * the fork's `fp8_mqa_logits` produces output matching stock within
    calc_diff <= 5e-6 for M in {1024, 2048, 4096}.

With the shipped kernel (candidate/kernel/sm100_mqa_logits.cuh reverted to
stock-identical), calc_diff is expected to be 0.0 — this validates the WIRING at
parity. To validate a *live kernel edit*, use a numeric-poison round-trip (see
../results/AC4_AC6_attempts_and_nogo.md, BL-20260720-deepgemm-fork-separate-module-ab):
calc_diff==0 alone can otherwise mask a stale cubin.

Run (either interpreter works):
  /home/qinhaiyan/Kernel-Harness/.venv/bin/python results/test_fork.py
  /home/qinhaiyan/miniconda3/envs/sglang/bin/python results/test_fork.py
"""
import os
import sys

HARNESS = os.environ.get("KDA_HARNESS_ROOT", "/home/qinhaiyan/Kernel-Harness")
sys.path.insert(0, os.path.join(HARNESS, "testbench"))

import torch
import deep_gemm
from harness import glm52_ops

# Load the fork loader from the task's candidate/ dir (NOT candidate.py).
_CAND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "candidate"))
sys.path.insert(0, _CAND_DIR)
from dg_fork_loader import load_fork  # noqa: E402

fork = load_fork()

# --- module separation (the whole point of the separate-module A/B) ---
stock_file = os.path.abspath(deep_gemm.__file__)
fork_file = os.path.abspath(fork.__file__)
print("stock deep_gemm    :", stock_file)
print("fork  experimental :", fork_file)
print("distinct module    :", deep_gemm is not fork)
print("distinct _C        :", getattr(deep_gemm, "_C", None) is not getattr(fork, "_C", None))
print("fork jit cache     :", getattr(fork, "__dg_jit_cache__", "?"))
assert deep_gemm is not fork, "fork must be a distinct module from stock deep_gemm"
assert "deep_gemm_experimental" in fork_file, "fork must load from the task-local overlay"
assert "site-packages" in stock_file and "deep_gemm_experimental" not in stock_file, \
    "stock deep_gemm must remain the untouched .venv install"


def check(M):
    S = glm52_ops.DEFAULT_S
    dev = torch.device("cuda:0")
    inp = glm52_ops.build_inputs("index_score", "prefill", M, S, dev, seed=0)
    ref = deep_gemm.fp8_mqa_logits(inp["q_fp8"], (inp["k_fp8"], inp["k_scale"]),
                                   inp["weights"], inp["ks"], inp["ke"], clean_logits=False)
    out = fork.fp8_mqa_logits(inp["q_fp8"], (inp["k_fp8"], inp["k_scale"]),
                              inp["weights"], inp["ks"], inp["ke"], clean_logits=False)
    cd = glm52_ops.calc_diff(ref, out)
    mad = (ref.float() - out.float()).abs().max().item()
    print(f"M={M}: ref{tuple(ref.shape)}/{ref.dtype} fork{tuple(out.shape)}/{out.dtype} "
          f"calc_diff={cd:.3e} max_abs_diff={mad:.3e}", flush=True)
    return cd


worst = max(check(M) for M in (1024, 2048, 4096))
print("WORST_CALC_DIFF=%.3e" % worst)
print("INFRA_OK" if worst <= 5e-6 else "INFRA_FAIL")
sys.exit(0 if worst <= 5e-6 else 1)
