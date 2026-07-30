# Task 13: persistent indexer WK/weights prefill

This directory contains the bounded SM100 experiment portfolio for the exact
rank-local GLM-5.2 projection:

```text
M=4096, N=160, K=6144, BF16 x BF16 -> BF16
```

The promotional leaf workload is
`serving_native/indexer_wk_weights_prefill_m4096`. The fair containing boundary
is
`serving_native/indexer_fused_prepare_store_prefill_m4096_eager_dual_stream`,
which invokes the current
`Indexer._fused_q_prepare_and_store` implementation and replaces only
`wk_weights_proj`.

The frozen TP8/DP8/EP8 deployment uses DP attention and DeepEP. Current
`ServerArgs` automatically disables both breakable and piecewise prefill CUDA
graphs for that configuration, so eager leaf and eager complete-region latency
are promotional. Independent leaf and single-stream split-op graph captures
remain mandatory semantic liveness checks.

No candidate may be compiled or timed until Task 11 reaches a terminal
disposition and this task has reviewed its final binary and attempt ledger.
That review is frozen in `TASK11_DEPENDENCY_REVIEW.json`: Task 11 ended at
commit `b14aac5a88d7204819dcb0f85f50757c81e20e54` with no correct collective,
so its failed weight-first route is not rebuilt. The only material candidate
is the distinct activation-first persistent/CLC route.
Every CUDA invocation must be wrapped by:

```bash
/home/qinhaiyan/glm52-goal-runs/with_flexible_gpu.sh -- <command>
```

One wrapper invocation must contain an entire alternating AB/BA series and its
profiler capture so both arms use the same physical B200.
