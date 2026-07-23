# KernelWiki prior-art note

The required warm-start query is preserved in `kernelwiki_query.txt`. The
relevant local pages were:

- `wiki/kernels/deepgemm.md`: SM100 DeepGEMM uses tcgen05/TMEM with native
  packed UE8M0 block scaling and shape-specialized JIT kernels.
- `wiki/patterns/memory-bound.md`: small-batch decode/GEMV-like regimes should
  be profiled as streaming workloads before compute rewrites are attempted.

This prior art constrained the experiment to the smallest native-library
configuration change: preserve the packed int32 UE8M0 ABI and DeepGEMM
algorithm, while specializing fixed N/K. It also ruled out starting with a
Triton reimplementation or a timed scale adapter. The measured NCU byte volume
and SASS delta later confirmed that this was the relevant direction.
