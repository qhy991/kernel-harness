# Task 34 M4096 router TopK: T3 versus stock

## Result

T3 does not justify a persistent T4 implementation. It is 18.18% slower in
the isolated NCU launch and fails the fair eager leaf benchmark at 0.9985x
pooled speedup. The stock kernel remains the production choice.

| Metric | Stock | T3 | Interpretation |
|---|---:|---:|---|
| NCU duration | 10.208 us | 12.064 us | T3 is 18.18% slower |
| Grid / block | 4096 / 32 | 1024 / 128 | four rows/CTA reduces grid |
| Waves per SM | 1.3838 | 0.8649 | T3 is already below one resource wave |
| Achieved occupancy | 23.33% | 36.63% | occupancy rises but does not translate to latency |
| Shared instructions | 16,384 | 479,232 | 29.25x cross-warp/shared overhead |
| Short-scoreboard samples | 28/445 | 188/542 | 6.3% becomes 34.7% |
| Barrier samples | 3/445 | 49/542 | 0.7% becomes 9.0% |
| DRAM throughput | 5.40% | 4.57% | neither kernel is DRAM-bound |

## Diagnosis

The stock partial-wave warning is real, but the tested ways to reduce CTA
count do not win. T1 and T2 use one warp with two/four row vectors and achieve
only 0.9867x and 0.9850x pooled eager speedup. T3 uses four warps and reaches
0.9985x pooled, but its inter-warp reduction path introduces short-scoreboard
and barrier stalls. A T4 persistent loop based on T3 would launch even fewer
CTAs while retaining those stalls, so the evidence gate in the Task 34 plan
rejects it before implementation.

Future work on this operator should target the selection algorithm itself,
not persistence:

1. A native warp-owned TopK that keeps all row reductions in registers and
   avoids Triton's cross-warp shared-memory lowering.
2. A lower-instruction warp-select network that preserves exact low-ID tie
   order and bit-exact sigmoid/normalization.
3. Only after either kernel beats the leaf should it be tested in CUDA Graph
   and stock-GEMM-containing regions.

The first two are a different mechanism and belong in a separately named task;
they are not evidence for promoting Task 34.

## Evidence

- Stock raw full/source hashes:
  `730d2cb17d12dbf27a2d027080f97a7ba1b976777f5b778f3b8971acb03cb361`,
  `6db1f95241057031eed91aa88052ef9e528e1c2781a36779dc5c3b1590911df8`.
- T3 raw full/source hashes:
  `17a7c6bd08aa802b3e936cdcc7410611b6c4a2751ed4b396853145da782d2b23`,
  `9fef60fadb52c94d3b988fbfd326acc997767616872d52468486687dd32ff678`.
- The side-by-side metric table is
  `analysis/compare_stock_vs_t3.txt`.
