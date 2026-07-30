# Task 11 final fallback policy

No GLM-5.2 DSA `Indexer.wk_weights_proj` replacement is enabled for M16, M32,
or any other bucket.

- The SGLang worktree remains source-identical to base
  `c7565dba14221c900df749af18a74052aee91158`. There is no Task-11 registry
  entry, flag, dispatch branch, ABI adapter, transformed weight, or alternate
  production kernel.
- Eager execution therefore retains the stock replicated BF16 projection, its
  two cuBLASLt launches, K128/gate32 split, fused cache/gate consumers, current
  dual-stream event/wait schedule, score kernel, and top-k kernel.
- PCG/BCG capture retains its existing split single-stream
  `enable_dual_stream=False` route. It is not redirected through the
  experimental eager path.
- `C4Indexer`, attention projections, FP8/FP4 paths, prefill, bias, LoRA,
  other M values, other topologies, and other graph modes remain stock.
- The CUTLASS wrapper is a measurement artifact only. Explicit selection is
  fail-closed: unsupported metadata aborts before extension launch; once a
  candidate invocation begins, an error propagates and stock is never retried.
  Its declared fallback is false.
- The candidate shared objects are never imported by SGLang and cannot be
  selected accidentally by a production server.

This is a terminal `no-replacement`, not a default-off acceptance candidate.
A future successor must begin from stock and independently satisfy exact BF16
projection, immediate K/cache/gate consumer, dual-stream max-path,
independently captured graph, four-estimator containing-region, and
checkpoint-backed TP8/DP8/EP8 gates.
