# Task 12 final fallback policy

No GLM-5.2 `C4Indexer.indexer.wq_b` replacement is enabled at local prefill
M4096 or at any other shape.

- The SGLang worktree remains source-identical to base
  `c7565dba14221c900df749af18a74052aee91158`. There is no Task-12 registry
  entry, environment flag, dispatch branch, ABI adapter, transformed weight,
  or alternate production kernel.
- Every production shape and execution mode therefore retains the stock
  `Fp8LinearMethod.apply` quantizer, packed-int32 UE8M0 DeepGEMM call,
  caller-owned BF16 output, current stream, fused RoPE/Hadamard/FP8 consumer,
  score kernel, and top-k transform.
- Attention `q_b_proj`, indexer `wk`/`weights_proj`, decode, FP4/BF16
  checkpoints, non-M4096 shapes, and graph modes are untouched.
- The experimental wrappers are exact-target evidence artifacts only. When
  selected explicitly they assert M4096/N4096/K2048, the packed K128 ABI,
  dtypes, strides, output ownership, and stream contract. Unsupported inputs
  fail closed; there is no candidate-to-stock retry or hidden fallback.
- The DeepGEMM and CUTLASS candidate modules are never imported by SGLang.
  Their archived DSO cannot be selected by a production server.

This is a terminal `no-replacement`, not a default-off acceptance candidate.
A future session starts from stock and must independently meet the same
reachability, correctness, four-estimator, containing-region, and
checkpoint-backed TP8/DP-attention acceptance gates.
