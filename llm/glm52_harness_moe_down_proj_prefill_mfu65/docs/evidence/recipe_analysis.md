# DeepGEMM Recipe + Wave Analysis (Round 0)

Captured via DG_PRINT_CONFIGS=1 on GPU 1. Recipe is IDENTICAL for all three shapes:

```
swap_ab=1  block_m=128  block_n=128  block_k=128  cluster_m=1  cluster_n=2
num_stages=8  smem_size=213804 (~208.8 KB, near SM100 227KB limit)
num_sms=148  num_sms_per_cluster=2  num_threads=256  mma_kind=1 (tcgen05 UMMA)
load_block_m=64 load_block_n=128  store_block_m=16 store_block_n=128
swizzle a/b/cd = 128/128/128   compiled_dims=nk   ensure_zero_padding=1
```

## Per-shape wave / tail (LayoutInfo)
| M | expected_m | num_waves | last_wave_util | tail-idle est. |
|---|---|---|---|---|
| 1024 | 1152 | 24 | 52% | ~2.0% |
| 2048 | 2176 | 45 | 16% | ~1.9% |
| 4096 | 4224 | 86 | 92% | ~0.09% |

## Current caller-knob state (deep_gemm 0.1.4, SGLang fork)
- get_num_sms() = 148 (all B200 SMs; siblings regressed at lower counts)
- get_pdl() = False  <-- the only knob not yet at its likely-optimal value
- get_tc_util() = 100 (max; lowering only helps under power/thermal throttle, N/A on idle GPU)
- compiled_dims = 'nk' (default; already selected)
- expected_m: frozen per-shape input (1152/2176/4224); passing a smaller value risks under-scheduling

## Recoverable-waste summary (the ceiling for any scheduling-side optimization)
| M | baseline MFU | tile-round waste | tail waste | MFU if BOTH removed | 65% gap |
|---|---|---|---|---|---|
| 1024 | 47.85% | 6.25% | ~2.0% | ~50.8-51.9% | need 1.36x |
| 2048 | 55.98% | 3.91% | ~1.9% | ~58.2-59.3% | need 1.16x |
| 4096 | 57.41% | 1.56% | ~0.09% | ~58.3% | need 1.14x |

Even removing 100% of recoverable scheduling waste leaves every shape well below 65%.
The residual deficit is intrinsic tensor-core throughput of DeepGEMM's masked FP8
body at this geometry (block_m=128, K=2048 -> 16 K-steps, bf16 epilogue, per-block
dequant), which NCU must confirm as near tensor-pipe speed-of-light.
