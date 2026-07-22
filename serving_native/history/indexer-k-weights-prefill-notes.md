# Indexer K/weights prefill prior-art note

This note records the history consulted before choosing the GLM-5.2 M4096
experiment. It is not benchmark evidence.

## SGLang PR history consulted

- PR #13459 (`7291c72e5`): moved the historical independent indexer
  `weights_proj` toward FP32 precision. It predates the current CUDA fused
  parameter and cannot be copied as a current dispatch recipe.
- PR #16637 (`20abaee26`): overlapped indexer weights projection in the older
  dual-stream decode path. It establishes stream scheduling as a first-class
  part of the contract.
- PR #19041 (`eddf19329`): avoided FP32 precision loss in GLM/DSv3.2 gate
  projection. It motivates checking the FP32 gate output, not merely K.
- PR #22850 (`03828f420`): AMD fused indexer `wk`, `weights_proj`, and cache
  store. It is architectural prior art, not a CUDA implementation to transplant.
- PR #27705 (`073de1505`): introduced the current CUDA fused Q/K indexer
  preparation and its two-stage overlap.
- PR #29613 (`b6fceaa78`): switched the fused path to the model's
  `cos_sin_cache`, relevant to exact RoPE correctness.
- PR #30025 (`6ce02b95a`): reordered dual-stream operations to avoid CUDA-graph
  stream explosion; any scheduling trial must preserve the graph fallback.
- PR #30117 (`e85ef5487`): added SGLang's SM100 CuTe-DSL TGV BF16 GEMM. Its
  production policy rejects N<1024, so this goal evaluates the exact N=160 shape
  directly before considering a guard change.

The model-family history document `sglang/glm5-glm51/README.en.md` was queried
before selecting source paths. Its PR #22850 loader/cache-fusion discussion and
PR #27053 graph-prefill discussion were used as risk checks; the newer local
June/July CUDA commits above are authoritative for the reached implementation.

## KernelWiki prior art consulted

- FlashInfer PR #1668: TGV BF16 GEMM targets low-latency/small-shape SM100
  workloads.
- FlashInfer PR #2070: CUTLASS SM100 BF16 GEMM backend and tactic selection.
- Epilogue-fusion guidance: eliminate materialized intermediates only when the
  downstream layout and stream contract remain exact.

These references justified testing direct SGLang TGV plus FlashInfer TGV,
CUTLASS, cuBLASLt, cuDNN, and auto backends against stock `F.linear`. They do
not imply that a narrow projection hidden under the larger `wq_b` critical path
will improve the fused prepare/store subregion.
