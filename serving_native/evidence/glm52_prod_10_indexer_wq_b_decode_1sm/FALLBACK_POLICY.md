# Task 10 final fallback policy

No GLM-5.2 `C4Indexer.indexer.wq_b` replacement is enabled for M16, M32,
or any other bucket.

- The SGLang worktree remains source-identical to base
  `0a723222cf653758dcf5ad677453b226f1981444`. There is no Task-10 registry
  entry, environment flag, dispatch branch, ABI adapter, transformed weight,
  or alternate kernel in production.
- Eager and CUDA-Graph execution therefore retain the stock quantizer,
  packed-int32 UE8M0 DeepGEMM call, caller-owned BF16 output, current stream,
  multi-stream event/wait dependencies, fused RoPE/Hadamard/FP8 consumer,
  score kernel, and top-k transform.
- Attention `q_b_proj`, indexer `wk`/`weights_proj`, fused preparation, FP4,
  prefill, other M values, and unsupported graph/topology modes are
  untouched and remain stock.
- The experimental CUTLASS wrapper is a measurement artifact only. When
  selected explicitly, it is fail-closed: an unsupported case aborts before
  extension launch; after candidate invocation begins, an error propagates
  and stock is never retried.
- The candidate DSO is never imported by SGLang and cannot be selected
  accidentally by a production server.

This is a terminal `no-replacement`, not a default-off acceptance candidate.
A future session starts from stock and must independently satisfy the
unchanged immediate-consumer, ordered sparse top-k, eager/graph four-estimator,
containing-region, and external checkpoint-backed TP8/DP8/EP8 gates.
