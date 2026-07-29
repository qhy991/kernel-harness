# Task 10 one-SM CUTLASS experiment

This directory contains the bounded experimental implementation for GLM-5.2
`C4Indexer.indexer.wq_b` decode at M16 and M32, K2048, N4096.

The implementation is not production-integrated. Its final disposition is
`no-replacement`; see
`serving_native/evidence/glm52_prod_10_indexer_wq_b_decode_1sm/FINAL_REPORT.md`.

The candidate:

- uses the transpose-equivalent `D^T=W@X^T` formulation;
- consumes production FP8 E4M3 operands and packed-int32 UE8M0 K128 scales;
- writes caller-owned BF16 output directly;
- launches one cluster-1 CTA per output tile with no workspace or adapter;
- is fail-closed when selected explicitly outside the exact experimental ABI.

`candidates/cutlass_packed/` holds source preparation, the isolated CUTLASS
patch, build script, CUDA source, and binding. `harness/` holds the bounded
portfolio, correctness/fault, timing-audit, and final-binary topology tools.
All measured manifests and binaries are retained under the Task-10
serving-native evidence tree, not generated at import time inside `run()`.
