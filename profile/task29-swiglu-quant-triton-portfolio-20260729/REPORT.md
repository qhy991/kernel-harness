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

## Formal leaf outcome

Every variant is exact, but every estimator in every three-series AB/BA run is
below stock:

| Variant | Series | Pooled | Balanced | AB | BA |
| --- | ---: | ---: | ---: | ---: | ---: |
| `endpoint512_w4` | 1 | 0.737641x | 0.734892x | 0.714407x | 0.755965x |
|  | 2 | 0.737234x | 0.736428x | 0.717091x | 0.756287x |
|  | 3 | 0.746032x | 0.738832x | 0.721558x | 0.756519x |
| `endpoint1024_w8` | 1 | 0.776401x | 0.778062x | 0.763362x | 0.793046x |
|  | 2 | 0.769958x | 0.772702x | 0.759475x | 0.786160x |
|  | 3 | 0.779016x | 0.775654x | 0.759491x | 0.792161x |
| `endpoint2048_w8` | 1 | 0.885300x | 0.886633x | 0.869300x | 0.904311x |
|  | 2 | 0.886260x | 0.888730x | 0.870054x | 0.907806x |
|  | 3 | 0.893594x | 0.890276x | 0.870285x | 0.910726x |

The bounded precise-CUDA fallback was therefore eligible. No Triton variant
is selected automatically or promoted.
