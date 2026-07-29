# Task 01 A1 v3 result

Date: 2026-07-29 UTC

## Decision

`a1-compiled-nk-v3` completed with terminal state `no-replacement`. Neither
`M=16` nor `M=32` satisfies every required production boundary, so the
compiled-N/K candidate is not promoted. Production remains default-off and no
external TP8/DP8/EP8 acceptance run is warranted for this variant.

The result is bound to Kernel-Harness commit
`a33756e70de9c1ecb9b5ac7cb327b8e8ddfdba35`, SGLang commit
`57ea0e8dd98b90d9cf33098b11316ba7f5628bdf`, and READY contract
`aa37f9b3b3424af7fafcb8a154cfa2c6cf06d36abadaac9da91714a7597b6f55`.

## GPU preflight

The preflight passed all six unique workload boundaries:

- bitwise equality for `M={16,32}`;
- exact target-only eager and independent CUDA Graph substitution;
- leaf, SGLang FP8-linear apply, and projection/split/two-RMSNorm boundaries;
- no candidate fallback or reference delegation across 36 candidate hits;
- exact grid `[148,1,1]`, block `[256,1,1]`, and dynamic shared memory
  `226092` for stock and candidate;
- stock compiled dimensions `(0,0,0)` and candidate `(0,2624,6144)`;
- exact `BM=32, BN=32, BK=128`, 24-stage, one-SM, 148-SM source
  configuration;
- `tcgen05` one-CTA metadata, no two-CTA metadata, and TMEM-load,
  TMA-store, and TMA-prefetch instructions.

All 12 stock-vs-stock identity controls were valid and correctly rejected a
performance win.

## Candidate measurements

Every executed lane used three warmups, 50 alternating AB/BA pairs, and three
independent series.

| Bucket and boundary | Result | Pooled speedup | AB / BA median | Series median speedups |
|---|---:|---:|---:|---:|
| M16 leaf eager | pass | 1.0405x | 1.0431x / 1.0386x | 1.0386x, 1.0395x, 1.0468x |
| M16 leaf graph | pass | 1.3162x | 1.3066x / 1.3609x | 1.3673x, 1.2971x, 1.3255x |
| M16 FP8-linear apply eager | fail | 0.9762x | 0.9681x / 0.9939x | 0.9658x, 0.9842x, 0.9915x |
| M32 leaf eager | fail | 1.0335x | 1.0328x / 1.0363x | 1.0095x, 1.0434x, 1.0418x |

The M16 bucket stopped at its first containing SGLang boundary failure. The
leaf specialization is faster in isolation, particularly under graph replay,
but its benefit does not survive the quantization-plus-GEMM apply boundary.

The M32 pooled estimate is above 3%, but one independent series is only
`1.0095x`; therefore the required all-series stability gate rejects it. The
bucket stopped before later boundaries.

All pre-timing, post-timing, fresh-input, dtype/shape, and graph correctness
checks passed bitwise for every executed candidate lane.

## Sealed evidence

- Bundle:
  `/home/qinhaiyan/glm52-v2-goal-runs/cache/01-attn_fused_qkv_a_decode/a1-compiled-nk-v3/evidence/20260729T002622Z-a33756e70de9`
- Summary SHA256:
  `833bc771fa9227b548e32ad585c2d3769eabc7211cdbf99315dbe345610ef2a2`
- Preflight SHA256:
  `3f7bf73204e23693ac7eaa56859102682df9d5df78bf8092bfc3947610fbf36c`
- Cache manifest SHA256:
  `3b0d168ed78760e6509958dafd5cecd26d74a2d5bb7b383bb4bc1c999634e4e5`
- Complete marker SHA256:
  `6a0d1fec4124be35f9d149fd3b4e023b437e151a108f749a8933f1e969cb3e75`

The bundle and attempt are read-only. All 16 identity/candidate result and
audit hashes match the summary. The sealed cache has exactly seven manifested
files and 236,145 bytes; all paths, sizes, and content hashes match, every file
is mode `0444`, and every directory is mode `0555`.

The original cache verifier compared pre-seal and post-seal modes directly.
Post-run audit commit `11ce51be371a9f9a4083ef0212114ecea9a59e63`
adds a distinct sealed-cache verification contract and a fault-injection test.
The post-run full verifier passes 13 Task 01 tests plus all general harness
gates; its JSON SHA256 is
`c6718a6413313de31170b348f4aad2329dce54065b91abd59926190fc241c555`.

## Follow-up

Do not promote this candidate. Future work should target the FP8 quantization
plus GEMM apply boundary as a unit, or pursue a different fixed-shape kernel
whose launch benefit remains visible at the containing-region level.
