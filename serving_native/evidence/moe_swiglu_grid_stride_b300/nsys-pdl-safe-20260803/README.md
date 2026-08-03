# B300 candidate SwiGLU containing-region nsys

- commit: 1571b72db014603ebfaad6d59cbbde1740b23b3e
- workload: S=32768, global BS=128, local M=16, output=48
- cache target: only the last 64 prompt tokens uncached (99.8% hit)
- topology: TP8/DP8/EP8; CUDA graph max BS=16
- capture: cuda,nvtx; cudaProfilerApi; 30s
- shared-expert SwiGLU+quant fusion: 0
- router padded-ID mask fusion: 0
- router DeepEP int64-ID fusion: 0
- post-MoE shared-add+RMSNorm+quant fusion: 0
- q_a RMSNorm+packed-quant producer fusion: 0
- V-apply BMM + packed quant before o_proj: 0
- FlashMLA decode stack: p1_c2
- SwiGLU: cuda_grid_stride; graph-static CTA pool drains sum(masked_m)
