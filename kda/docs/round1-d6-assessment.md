# Round 1 — D6 (hand-written CuTe-DSL/CUDA single-launch kernel) assessment (task9)

> Routing note: task9 is tagged `analyze` (Codex). The Codex `analyze` path is blocked in
> this environment by the bwrap sandbox (BL-20260715-codex-review-bwrap-stall), so this is
> Claude's self-authored assessment. The RLCR Codex *review* is available this session and
> re-evaluates this artifact; the empirical cold-L2 gate remains the authority.

## Question

D6 asks whether a hand-written CuTe-DSL / CUDA single-launch kernel is warranted to clear
`min_speedup_conservative ≥ 1.25×`. Per the plan (Path Boundaries), D6 is pursued **only if
Triton plateaus below 1.25× and NCU confirms Triton launch overhead is the wall.**

## Evidence

1. **Triton already clears the target with margin.** Final `evaluate.py --repeat 5`
   (CUPTI cold-L2, GPU 3) on the promoted fused kernel: `min_speedup_conservative = 1.406`
   (M=16 8.38 µs / 1.606, M=32 9.65 µs / 1.403), 5/5 correct, deterministic. This clears
   both the 1.25× target and the 1.30× stretch. The gating precondition for D6 ("Triton
   plateaus below 1.25×") is therefore **not met**.

2. **NCU floor** (`kda/profile/round0-ncu-floor-analysis.md`,
   `ncu_fused_M32.csv`): the fused leader touches ~1 % of both the memory and compute
   rooflines (Memory 1.23 %, DRAM 1.14 %, Compute(SM) 0.82 %), runs 16 blocks on 148 SMs
   (Waves/SM 0.05, ~12 % occupancy, 126 reg/thread). The residual latency is
   launch/scheduling/dependency-chain, not a recoverable memory or compute stall.

## Tradeoff analysis

A raw sm_100 CUDA/CuTe kernel could, in principle, shave a little more of the fixed launch
overhead by avoiding Triton's launch machinery and using TMA/`cp.async` weight streaming and
a warp-level reduction. Its ceiling over the current Triton leader is small:

- The op is only ~10 µs and ~1 % of both rooflines; the recoverable headroom is the residual
  launch/scheduler latency, already minimized by (a) collapsing to one launch and (b)
  removing the per-call memset. A hand-written kernel cannot beat "one launch" and cannot
  make the arithmetic cheaper (it is already trivial).
- The cost is high: a CuTe-DSL/CUDA kernel must re-implement the ue8m0 scale decode, FP8
  MMA, split-K partial store, and a correct/deterministic cross-CTA reduction with its own
  barrier — reproducing every correctness property (AC-1) that the Triton kernel already
  has, at much greater implementation and review risk, and it must stay independent
  (no DeepGEMM/SGLang GEMM) and inside the harness `exec`-load constraint.

## Decision

**D6 is NOT warranted.** Its gating precondition is unmet (Triton cleared 1.25× and 1.30×),
its ceiling over the current leader is small (the op is launch-bound and already at one
launch), and its cost/risk is high. It stays deferred as a future lever only if a later
round regresses the Triton path below target or a materially tighter target is set. This
closes task9 as an assessment (not an implementation), consistent with its `analyze` intent.
