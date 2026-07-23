# Four-rank W13 diagnostic

## Scope

This lane is an eager, lower-level EP4 diagnostic. It uses four B200s, 64
local experts, a 512-row expert slab, and `expected_m=3/5` for local decode
M16/M32. It does not reproduce the production EP8 geometry, CUDA graph replay,
or active DeepEP/MoE overlap, and it has no bucket-promotion authority.

The timing campaign ran from clean Kernel-Harness commit
`68226fb81950d6c8b6dacc485fe9c0b75a4f2906` and clean SGLang commit
`f93f8867b4bc124c9809c9110ec7361ed11b6b4a`. All 30 records use the pinned
stock DeepEP extension
`3e857a1c88023e3a459d4848d20008f93a7766e86934b349420b836070abedb0`,
maximum latency across four ranks, alternating A/B order, three trials, and
ten raw pairs per trial.

## Paired timing

The communication-only identity arms are a baseline and a noise control, not
candidate wins:

| Region | M16 reference p50 | M16 identity paired p50 | M32 reference p50 | M32 identity paired p50 |
|---|---:|---:|---:|---:|
| Low-latency dispatch | 0.060320 ms | 1.069652x | 0.047616 ms | 0.869214x |
| Low-latency combine | 0.045408 ms | 0.986330x | 0.043472 ms | 0.957018x |
| Full eager region | 0.574704 ms | 0.992547x | 0.636560 ms | 1.008019x |

The dispatch/combine identity tails span well beyond the 3% decision threshold.
The full-region candidate results therefore retain their paired p10 and trial
medians:

| Arm | Bucket | Reference p50 | Candidate p50 | Paired p50 | Paired p10 | Trial medians | Decision |
|---|---:|---:|---:|---:|---:|---|---|
| Direct wrapper bypass | M16 | 0.602144 ms | 0.570592 ms | 1.035463x | 0.947457x | 1.042905x, 1.032681x, 1.032820x | Non-promotable floor; losing tail and no production contracts. |
| Direct wrapper bypass | M32 | 0.599808 ms | 0.580848 ms | 1.024553x | 0.964487x | 1.024995x, 1.018940x, 1.029203x | Below 3% even in the direct floor. |
| Serving-safe registry | M16 | 0.604192 ms | 0.640096 ms | 0.908235x | 0.102873x | 0.886375x, 0.932132x, 0.908235x | Reject. |
| Serving-safe registry | M32 | 0.621936 ms | 0.658224 ms | 0.925301x | 0.068731x | 0.925301x, 0.904248x, 0.961465x | Reject. |

The registry's tenth-hit synchronous statistics flush creates one 7--13 ms
candidate stall per trial and explains its extreme p10. Removing those three
ratios still leaves paired medians of only `0.925484x` at M16 and `0.932457x`
at M32. The periodic file write worsens the tail, but it does not cause the
median no-win.

The direct arm deliberately omits the SGLang execution hook, registry policy,
recipe forwarding, and overlap return contract. Its M16 pooled median is not a
deployable win, and neither bucket can be promoted from EP4.

## Correctness and ABI audit

- 30/30 manifest rows passed.
- All 30 initial comparisons and all 30 different-input post-timing
  comparisons passed.
- All records contain four distinct rank identities and the required DeepEP
  binary hash.
- All 18 full-region records received packed `torch.int32` W13 weight scales
  with shape `[64, 4096, 12]`; no float32 adapter was introduced.
- All 18 full-region records applied PDL before input setup and resolved it
  true. The 12 dispatch/combine-only records correctly mark DeepGEMM PDL
  inapplicable.
- All six registry logs contain the exact M16/M32
  `moe_masked:moe_gate_proj:decode` hit.

The original reducer treated PDL as applicable to communication-only cases and
stopped after timing. The raw JSON was preserved; commit
`2bdf28f0fee2cc2faf73f7a4c62a4297b25f21e8` corrected only that reducer
contract. The recovered reduction has ten expected groups, zero errors, and
`passed=true`. Details are in
`raw/ep4_20260723a/reduction_recovery.md`.

## Full-region timeline

The profile-only recovery ran from Kernel-Harness
`b78bc43785dad71fb140fba40503172cd10b739b` and the same clean SGLang
commit. One interleaved stock/direct Nsys report per bucket contains all four
ranks. The strict reducer passed 16/16 rank-windows with zero errors.

The host NVTX range includes the rank barrier before the CUDA start event and
the rank-max reduction after the CUDA end event. It must not be treated as the
paired event latency. The device-region span below starts at the first DeepEP
dispatch kernel and ends at the last DeepEP combine kernel:

| Bucket | Arm | Host NVTX us, rank range | Device region us, rank range | Dispatch-to-W13 gap us | W13 us | W2 us | W2-to-combine gap us |
|---|---|---:|---:|---:|---:|---:|---:|
| M16 | reference | 1106.742--1133.730 | 481.118--529.630 | -0.384--70.815 | 227.487--242.144 | 121.088--128.767 | 2.432--3.168 |
| M16 | direct | 1054.170--1075.306 | 493.566--520.317 | 29.376--71.264 | 227.359--242.175 | 122.879--128.288 | 1.376--3.232 |
| M32 | reference | 1551.633--1560.155 | 562.589--598.461 | 54.304--89.887 | 259.743--264.255 | 138.304--141.215 | 1.440--2.784 |
| M32 | direct | 1217.499--1256.966 | 564.765--575.167 | 72.160--100.447 | 259.327--265.279 | 136.800--142.271 | 1.408--3.008 |

Every rank and arm has the exact seven-kernel region:

```text
DeepEP dispatch x2
  -> W13
  -> fused SwiGLU+quant
  -> W2
  -> DeepEP combine x2
```

W13 and W2 symbols are byte-identical across ranks, arms, and buckets. Each
window performs ten tensor-map encodes for W13 plus W2 and has zero scale-path
kernels, CUDA allocation/free calls, or SM-reconfiguration calls. Adjacent
region kernels have no material overlap in this eager harness; the sole
negative boundary is `-0.384 us`, below the reducer's one-microsecond timestamp
tolerance. The direct arm does not consistently shorten dispatch-to-W13, and
its W13/W2 device durations are unchanged.

The reducer output is
`raw/ep4_20260723a/profiles/ep4_profile_summary.md`. The M16/M32 Nsys report
SHA-256 values are
`2fc6e9f8da6bdd23dd3bf8c7962e7387eeb48b8bb7e3f68740cdfbf83b208969`
and
`84a1e4ffa7e6e875dddd1879e1ad7b2d04c134015fa7e9f61fe8b1ac410e7e39`.
These single reports are sequence/gap evidence only.

## Decision contribution

The EP4 timing does not rescue the candidate. M32 misses the 3% threshold even
under the contract-dropping direct ceiling; M16 has a losing paired tail and
large identity noise; and the only serving-safe arm regresses both buckets.
These results are consistent with the single-GPU component ceiling and cannot
substitute for the still-required EP8 graph/overlap and server gates.
