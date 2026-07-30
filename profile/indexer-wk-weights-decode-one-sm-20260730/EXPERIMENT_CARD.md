# Task 11 experiment card

Target: the GLM-5.2 DSA `Indexer.wk_weights_proj` BF16 projection at the
production decode buckets M16 and M32.

- Input: contiguous BF16 `x[M,6144]`.
- Weight: contiguous BF16 fused `wk_weights_proj.weight[160,6144]`; rows
  `[0:128]` are K and rows `[128:160]` are head gates.
- Output: caller-owned contiguous BF16 `kw[M,160]`.
- Mathematical route: `kw.T = weight @ x.T`.
- Baseline: SGLang `UnquantizedLinearMethod.apply` to
  `torch.nn.functional.linear`; no C4/FP8 substitution.
- Initial candidates: one-SM SM100 CUTLASS `128x16x128` for M16 and
  `128x32x128` for M32, cluster `1x1x1`, FP32 accumulation, BF16 store.
- Required codegen proof: exact measured cubin, `tcgen05.mma.cta_group::1`,
  TMEM use, no `UTCQMMA.2CTA`, cluster `1x1x1`, and no local-memory spills.
- Correctness: bitwise BF16 equality for projection, split K/gates, prepared
  K/cache and gates, and score/top-k outputs where available. The serving-native
  runner's looser `rtol=atol=0.02` diagnostic is not the Task-11 gate.
- Promotion: three same-process alternating AB/BA series of at least 50 pairs;
  pooled, order-balanced, AB-median, and BA-median speedups must each be at
  least 1.03 independently at both M values and at all required eager/graph
  containing-region boundaries.
- Default: off until every local lane passes; checkpoint/TP8 acceptance remains
  external on this host.

## Executed portfolio

Only two material binaries were built:

| Bucket | Tile | SO SHA256 | Cubin SHA256 | Topology |
| --- | --- | --- | --- | --- |
| M16 | `128x16x128` | `d4155c539bce360c599e1f3145e807762191e17dd8ea801072d08c68aa996753` | `dac5cb8d779e65c4a80293fd2b376bb1c3523773d5b5608d2229419e75ccb4d1` | pass |
| M32 | `128x32x128` | `ec84d56d4d47a4155f1cf22c17d3ae3d48012070d0f5634ada5495111b0faeb5` | `0026a0434161bac9a044a5ba39b7916940295ef6b148c06a1d0b20fb9a3fb381` | pass |

Both final cubins execute one kernel node, cluster `1x1x1`, eight
`tcgen05.mma.cta_group::1` operations in PTX, eight `UTCHMMA` operations in
SASS, TMEM/TMA operations, no `cta_group::2`/`UTCQMMA.2CTA`, and no local
memory or spills. PTX records compiler intent; the retained cubin disassembly
is the executed-code truth.

## Gate outcome

Both binaries fail exact BF16 projection equality on the random, ramp,
first/last-row, K-only, and gate-only cases. M16 mismatch counts are
`6,2,7,8,2`; M32 mismatch counts are `14,4,17,15,1`. All poison,
immutability, segment-isolation, and unsupported-case fail-closed checks pass.

Because exact correctness is a prerequisite, neither bucket is eligible for
the authoritative candidate-versus-stock three-series promotion gate. The
retained repeat-two timing files are diagnostics only. Their profiler captures
also point in the wrong direction: candidate device kernels are 12.128 us and
12.479 us, versus 6.688 us and 6.656 us for the two stock projection kernels
combined at M16 and M32, respectively. These single profiler observations are
not fair latency claims.

B2 consumer fusion is ineligible because no B1 collective is exact. A third
tile was not justified after both numerical failure and the negative
device-kernel direction. Terminal disposition: `no-replacement`; SGLang is
unchanged and production remains stock.
