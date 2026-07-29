# Task 29 precise-CUDA profiler report

## Profiler question

NCU was used only to answer two concrete questions after exact correctness:

1. Would doubling the block to 256 threads improve occupancy enough to reduce
   latency?
2. For the faster 128-thread mapping, would distributing each 64-value half
   contiguously across the eight lanes remove the excessive load-sector demand
   identified by NCU?

The answers are **no** and **yes, but without a material latency gain**.
Profiler replay is diagnostic and does not replace the unprofiled AB/BA gate.

## Exact selected image

The final extension is content-addressed by CUDA source plus compiler flags:

- build fingerprint: `31f18c54da65a2e9`
- CUDA source SHA-256:
  `030d084acb00d767003fed014ca0774d6b3c8515dc9d73e4962f231b1b7d40d1`
- DSO SHA-256:
  `033d52cf4102beb72b52972927b6eba93f702a9fc9c5ad44c15b58856da1f088`
- `build.ninja` SHA-256:
  `530696e2e936e00e31f6123e09185b46ec153e6c18618275cb1f2f93c9e9b1be`
- flags: `-O3 -std=c++20 -lineinfo --expt-relaxed-constexpr`
- target: B200 / `sm_100`, CUDA launch grid `35200`, current stream,
  programmatic dependent launch enabled

The exact build file, compressed SASS/PTX extraction, ELF listing, resource
text, and hashes are under `analysis/`. The selected
`cuda_s8_v16_b128_cgld` kernel has 40 registers/thread and zero static shared,
local, or stack bytes according to `cuobjdump`. NCU reports the expected
1024-byte driver shared-memory allocation, not kernel-declared shared storage.

## NCU result

| Metric | 128-thread original | 256-thread | 128-thread coalesced-load |
| --- | ---: | ---: | ---: |
| NCU duration | 85.792 us | 91.872 us | 85.632 us |
| Registers/thread | 40 | 32 | 40 |
| Achieved active warps | 68.22% | 90.28% | 68.16% |
| SM throughput | 75.70% | 78.41% | 76.33% |
| DRAM bytes read | 270,348,032 | 270,342,400 | 270,348,544 |
| L1 global-load sectors | 17,168,384 | 9,006,592 | 8,724,992 |
| L1 global-load miss sectors | 8,479,186 | 8,479,161 | 8,479,179 |
| Long-scoreboard ratio | 3.636 | 5.864 | 3.559 |
| Barrier ratio | 0.000 | 0.502 | 0.000 |

The 256-thread mapping paid for more instructions, shared scale packing, a
barrier, and worse long-scoreboard pressure despite higher occupancy.

The coalesced-load mapping nearly halved L1 load-sector demand while leaving
the miss-sector count and DRAM bytes unchanged to measurement granularity
(less than 0.002%). NCU reports 31.1 useful bytes per 32-byte missed load
sector. Its SASS keeps four `LDG.E.128` operations,
changing the second-half offsets from `0x10/0x1010` to `0x80/0x1080`; output
becomes two `STG.E.64` operations. The remap removed redundant L1 transactions,
not the DRAM or precise-exp compute path, so its NCU duration is statistically
flat and the containing-region gate did not improve.

## Retained reports

- `full_cuda_s8_v16_b128.ncu-rep`:
  `d57a8fa931a6f81a5efcc846e024e026361e537d651a02bef9c133f89f63cf15`
- `full_cuda_s16_v8_b256.ncu-rep`:
  `beaf56da4c518c752a99748877af8fa5a44852864afb8ca4b7ee7c7e2144fb2d`
- `full_cuda_s8_v16_b128_cgld.ncu-rep`:
  `61eb2d3f56f64d23050dc836ce0984bb762530ad3699c4a3f5273b169592d8e2`

The `analysis/metrics_*`, comparisons, and source-correlated stall tables were
generated with the NCU report skill helpers. Every report collection and every
cited CUDA binary extraction ran through the task scheduler wrapper.

## Formal gate outcome

The selected `cuda_s8_v16_b128_cgld` image passed all four standalone
estimators in all three clean-source AB/BA series:

| Series | Pooled | Balanced | AB | BA |
| --- | ---: | ---: | ---: | ---: |
| 1 | 1.333442x | 1.337971x | 1.322748x | 1.353369x |
| 2 | 1.319310x | 1.329746x | 1.297513x | 1.362780x |
| 3 | 1.334627x | 1.342228x | 1.322703x | 1.362041x |

The exact stock-W13-to-stock-W2 containing region then failed its mandatory
per-series gate. Series 1 measured 1.024882x pooled, 1.024672x balanced,
1.022874x AB, and 1.026474x BA, all below 1.03. This is the terminal
`no-replacement` result; NCU diagnostics do not override it.
