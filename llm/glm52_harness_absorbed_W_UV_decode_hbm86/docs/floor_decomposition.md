# Floor Decomposition — is strictly >86% HBM reachable? (AC-3 / AC-6)

Cite: `BL-20260719-single-kernel-span-floor`. All numbers measured round 0 on
idle B200 @ boost under the frozen CUPTI cold-L2 gate protocol.

## The target restated in physical terms

Reward is memory-bound (AI ≈ 28 ≪ ridge 562), so reward ≡ HBM util =
`bytes_hbm / (span · 8e12)`. Strictly >86% requires:

| M | bytes_hbm | span ceiling | required effective BW |
|---:|---:|---:|---:|
| 16 | 9,437,184 | < 1.371684 µs | > 6880 GB/s (86% of 8 TB/s) |
| 32 | 10,485,760 | < 1.524093 µs | > 6880 GB/s (86% of 8 TB/s) |

## Three independent walls, each already above the ceiling

**Wall 1 — single-kernel launch/span floor.** Even a `noop<<<1,1>>>` measures
1.28–1.98 µs under the gate protocol at boost (min observed 1.28 µs on the
steadiest-boost GPU, 1.65 µs on the cleanest-idle GPU). A legal candidate must
launch ≥1 device kernel that does strictly more than a noop, and the CUPTI span
only grows with more kernels. So candidate span ≳ 1.3 µs at the very best.
- M16 ceiling 1.372 µs ≈ the *best-case noop floor* → essentially no budget left
  for the mandatory 9.44 MB of data movement.
- M32 ceiling 1.524 µs is only ~0.2 µs above the best-case noop floor.

**Wall 2 — small cold working-set bandwidth wall.** Moving exactly bytes_hbm
cold-L2 in one kernel (pure read, no compute) measures 4.64 µs (M16, 25.4%) /
5.06 µs (M32, 25.9%). The 9.44–10.49 MB working set is far too small to fill the
HBM pipeline: the asymptotic streaming rate of the same kernel is only ~63% at
256 MB, and even a perfect B200 kernel (~85–87% on huge transfers) cannot reach
86% on a ~10 MB cold transfer because fill/drain is a large fraction of so short
a transfer. Required 6880 GB/s for this size is ~3.4× the best measured
(2034 GB/s) and above the large-transfer asymptote.

**Wall 3 — the reference is already near the streaming floor.** Stock
`nvjet_sm100` FP8 GEMM: 5.28 µs / 22.3% (M16 gate). A pure read of the same bytes
is 4.64 µs / 25.4%. So the production kernel is within ~13% of a
no-compute streaming read — there is very little bandwidth headroom to recover,
even though the kernel is occupancy-bound.

## The occupancy-headroom counter-argument, and why it does not rescue 86%

NCU shows the reference at 0.86 waves/SM, 128<148 blocks, 16% DRAM — occupancy/
latency-bound, not BW-bound. So a better-scheduled kernel (more blocks, persistent
64-head, swap-AB) *can* beat 5.28 µs. But the ceiling it could approach is Wall 2
(the achievable BW for a 9.44 MB cold read), not 8 TB/s. Converting 16% → even an
optimistic ~40–63% for this size gives 1.9–2.9 µs, still 1.4–2.1× above the
ceilings, and Wall 1 (≳1.3 µs launch floor) sits underneath all of it. To hit
86% you need BOTH (a) sub-1.4 µs span despite a ~1.3–2 µs noop floor AND (b) ~86%
BW on a ~10 MB cold transfer that streams at ≤63% even asymptotically. Both are
outside what this GPU+protocol delivers.

## Best-case arithmetic (most generous assumptions)

Grant the steadiest-boost noop floor (1.28 µs) AND a perfect kernel achieving the
256 MB asymptote (63%) on the 9.44 MB set:
- data movement at 63%: 9.44e6 / (0.63·8e12) = 1.87 µs.
- span ≈ max(1.28 launch, 1.87 move) ≈ 1.87 µs = **63% HBM**, still < 86% and
  above the 1.372 µs ceiling.
Even assuming an impossible 87% asymptote fully overlapping the launch floor:
9.44e6/(0.87·8e12)=1.36 µs — only *equals* the M16 ceiling (86% is exclusive, so
equality is a miss) and requires a 10 MB cold read to hit 87%, which nothing here
demonstrates.

## Verdict (task3 + task8 Codex independent review: NO-GO-CONFIRMED)

Strictly >86% HBM on both shapes is **unreachable for this frozen row-major
layout, cold-L2 CUPTI-span timing protocol, idle boosted B200, exact byte
accounting, and the single-op FP8-BMM implementation space tested** (cuBLAS
nvjet, cuDNN, and SM100 CUTLASS TMA warp-specialized swap-AB). The binding
constraints are W1 (the ~1.3–2 µs single-kernel CUPTI span floor — decisive:
M16's 1.372 µs ceiling sits inside it) and W2 (the ~25–63% achievable BW for a
~10 MB cold-L2 working set). The reference is occupancy-bound (16% DRAM, 0.86
waves), but the task5 falsification test proved that headroom does not convert
to bandwidth: the swap-AB CUTLASS kernel raised occupancy to 1.73 waves/SM yet
DRAM *fell* to ~14% and latency did not improve (see attempt_dag.md). Best
correct GEMM across all backends remains ~5.1–5.3 µs, 3.7× above the ceiling;
the isolated read-only lower bound (4.64/5.06 µs) is already ~3.3–3.4× the
ceiling. Per AC-6 this is a first-class, evidence-backed no-go. (Note: the
isolated CUTLASS GEMM kernel measures 8–9 µs under NCU replay; separately, that
kernel needs a column-major B, so on the frozen row-major layout it also incurs
a transpose that inflates the end-to-end gate span to ~40 µs — a layout
incompatibility distinct from the kernel's own performance.)
