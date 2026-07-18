# Prior Knowledge — moe_down decode extreme

The hbm40 campaign is the required seed:

| M | latency | HBM | 43% ceiling | 44% stretch ceiling |
|---:|---:|---:|---:|---:|
| 16 | 31.31 us | 40.93% | 29.806 us | 29.128 us |
| 32 | 31.39 us | 41.56% | 30.342 us | 29.652 us |

Its fused Triton pack costs about 2.8 us; packed-scale GEMM-only is about
28.3 us. Therefore 43% is plausible only if pack+gaps fall to roughly
1.5–2.0 us, while 44% needs about 0.8–1.3 us.

Required BitLessons:

- `BL-20260718-deepgemm-ue8m0-prepack`
- `BL-20260718-fused-repack-single-launch`

Do not repeat slow paths already rejected: library per-call transform (~19 us),
three-kernel packing (~11 us), or naive custom GEMM. Use CUDA/CuTe/CuTile for a
single exact layout writer first. Relevant KernelWiki page:
`kernel-grouped-gemm` (source-reported) for SM100 TMA/CLC/group scheduling;
performance numbers from other dtypes/shapes are hypotheses only.
