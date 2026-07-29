# Task 29 bounded Triton 3.6 portfolio

This directory preserves the exact three plan-required single-launch
specializations. Each kernel reads the retained row map and endpoint on device,
skips aligned gaps, applies precise libdevice `expf` and division, materializes
the observable BF16 round trip, reduces 128-value groups, emits FP8 E4M3
directly, and writes packed `int32` UE8M0 words without an adapter launch.

| Variant | Grid | Block width | Warps | Registers | Shared | Stack/local |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `endpoint512_w4` | `(35200, 4)` | 512 | 4 | 32 | 1024 B | 0 |
| `endpoint1024_w8` | `(35200, 2)` | 1024 | 8 | 32 | 1024 B | 0 |
| `endpoint2048_w8` | `(35200, 1)` | 2048 | 8 | 44 | 1024 B | 0 |

Generated PTX retains calls to `__nv_expf` and `__nv_fdiv_rn`, vector global
loads/stores, shuffle/shared reduction traffic, direct FP8 conversion, and
direct packed-scale stores. The 512/1024 mappings use vector-two PTX loads;
the 2048 mapping uses vector-four loads. No specialization spills.

Each subdirectory contains the exact CUBIN, Triton metadata and group
metadata, compressed source/TTIR/TTGIR/LLVM IR/PTX/SASS, and resource text.
`hashes.sha256` covers every retained artifact. Formal clean-source
correctness and AB/BA evidence is recorded with the Task 29 terminal evidence;
these kernels are intentionally retained even though they are slower than
stock.

