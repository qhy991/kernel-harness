# GLM-5.2 decode `moe_gate_proj` (fused W13) round-2 — final report

## Disposition: **no-replacement**

Two identities were predeclared, built and measured against the round-1 BM16
two-SM external-acceptance candidate. Both were falsified. No new candidate is
proposed, nothing is enabled, and the production W13 path continues to run
stock DeepGEMM.

The round-1 BM16 two-SM candidate is **unchanged and still standing** as an
external-acceptance candidate, default off, pending checkpoint-backed
TP8/DP8/EP8 acceptance that has never been run for it.

## What was measured

Workload: the exact production fused gate+up masked GroupGEMM — E32, slab 1024,
K6144, N4096, packed int32 UE8M0 scales, `compiled_dims="nk"`, decode M16/M32
at expected-M 4 and 8, 148 SMs, `tc_util` 100, PDL on. Production issues one
such call; there is no separate gate launch, so `moe_gate_proj` and
`moe_up_proj` name the same kernel.

Denominator: the round-1 survivor `w13_config=(16,128,128,12,2)`, ported onto
this branch and re-verified. Stock (`w13_config=None`, DeepGEMM's own
`get_best_config`) is reported alongside.

Protocol per lane: 3 independent series, 20 alternating AB/BA pairs each, all
four V2 estimators (pooled, order-balanced, AB-median, BA-median) recomputed
from the raw ordered pairs; the number quoted is the **weakest of the twelve**.
Correctness runs before timing.

### Baseline reproduces

| Lane | em4 | em8 |
|---|---:|---:|
| survivor vs stock, graph | 1.0537 – 1.0564 | 1.0581 – 1.0582 |
| survivor vs stock, eager | 1.0158 – 1.0260 | 1.0264 – 1.0385 |

Graph leaf p50: stock 137.9–139.4 us, survivor 129.6–131.0 us. These bracket
round 2's NCU-measured 135.744 / 126.656 us for the same two kernels, which is
the intended cross-check. The eager figures are below round 1's SGLang-dispatched
1.042 and are **not** offered as a re-run of round 1's gate: this probe times
the raw DeepGEMM call at 20 pairs with no dispatch layer.

### Identity I1 — per-call SM budget (falsified)

Hypothesis: 148 persistent CTAs each streaming a 128-row weight band with a
12-stage lookahead put ~32 MB of reads in flight, ~7x what Little's law needs
at the measured 6.436 TB/s. If achieved bandwidth were limited by interference
between too many concurrent DRAM streams, a smaller budget would raise it while
moving identical bytes.

Weakest estimator vs the survivor (eager / graph):

| Budget | em4 | em8 |
|---|---|---|
| 128 SMs | 0.994 / 1.008 | 0.997 / 1.013 |
| 112 SMs | 0.977 / 1.000 | 0.989 / 0.997 |
| 96 SMs | 0.993 / 1.003 | 0.996 / 1.004 |
| 74 SMs | 0.942 / 0.962 | 0.946 / 0.962 |

Nothing reaches 1.03. The three mild budgets sit within ±1.3% of unity in both
directions; halving the budget costs 4–6%. **The kernel is not stream-count
limited.**

### Identity I2 — TMA data prefetch past the shared-memory cap (falsified)

Hypothesis, motivated by I1's own result: the producer cannot issue the TMA for
stage `s` until the consumer releases it, capping run-ahead at 12 k-blocks, and
12 stages already occupy 230,188 of the device's 232,448 B of shared memory.
`cp.async.bulk.prefetch.tensor` extends the memory pipeline into L2 without
occupying a stage or joining the producer/consumer handshake. Upstream
precedent: CUTLASS PR 2881, which added exactly this to the Blackwell
persistent GEMM examples for DRAM-latency-bound cases, up to 1.12x.

Weakest estimator vs the survivor (eager / graph):

| Distance | em4 | em8 |
|---|---|---|
| 12 k-blocks | 0.922 / 0.927 | 0.927 / 0.929 |
| 16 k-blocks | 0.900 / 0.903 | 0.906 / 0.905 |
| 24 k-blocks | 0.861 / 0.857 | 0.862 / 0.853 |
| 32 k-blocks | 0.853 / 0.847 | 0.854 / 0.849 |

Every distance is slower, monotonically, by 7–15%. A prefetched line evicted
before its real load becomes a second DRAM read; 805 MB of weights stream
through a 126 MB L2, so the farther ahead the prefetch, the more likely the
eviction. **Adding requests to a bandwidth-saturated stream adds traffic.**

## Why this is a real close, not a shortfall

I1 and I2 move memory-level parallelism in opposite directions and both lose:

- fewer in-flight requests → −4 to −6%
- more in-flight requests → −7 to −15%, monotone in distance

A kernel that degrades when MLP is either reduced or increased is sitting at
its memory-interface limit. That confirms round 2's NCU reading — 815.19 MB
moved against an irreducible 814.75 MB at 83.92% of peak sustained DRAM read,
tensor pipe at 4.57%, 88.6% of stall samples on memory arrival — from runtime
measurement rather than a profiler counter, and by a different method.

The arithmetic ceiling remains what round 2 computed: at 100% of peak sustained
DRAM the kernel would take 106.3 us instead of 126.7, i.e. at most 1.19x, and
no real kernel reaches perfect memory efficiency. Clearing 1.03 on the *leaf*
requires 86.4% of peak sustained; clearing 1.03 on the *region* requires about
4.6% off W13 alone, because SwiGLU+quant (6.5–6.9 us) and W2 (~73 us) stay
stock.

## Correctness

Both identities are schedule-only or prefetch-only, so they must be
bit-identical to the survivor rather than merely close — and every arm was, on
every masked row of all 32 experts, for both decode masks, at both expected-M.
`cp.async.bulk.prefetch.tensor` has no shared-memory destination and no
mbarrier, so unlike round 2's SF-relay bypass it cannot perturb the
producer/consumer handshake; a CPU test pins that the prefetch block references
no barrier, arrive, wait or shared-memory symbol.

## Routes deliberately not taken

- **Fusing SwiGLU+quant into the W13 epilogue** breaks this round's gate by
  construction — the gate requires the *leaf* to improve and a fused leaf does
  strictly more work — and round-1 Nsys bounds the prize at 6.5–6.9 us of a
  ~223 us region.
- **Weight reuse across more than one m-block per expert** is arithmetically
  unavailable: `masked_m` maxes at 9/14 against `BLOCK_M = 16`, so every expert
  already has exactly one m-block, and `BLOCK_M` cannot go below 16.
- **`BLOCK_K > 128`** is an SF-path change, and the sibling
  `moe_up_proj_decode_r2` plan claims the SF path as its lane. Left there so
  the two tracks do not thrash the same identity file. This round's data gives
  it a measured headwind: at fixed shared memory it halves the stage count from
  12 to 6, and the kernel showed no tolerance for reduced pipeline depth.

## Deliverables

| Item | Path |
|---|---|
| CPU audit (env, build identity, ABI, closed routes, disk deviation) | `serving_native/evidence/hotspot_moe_gate_proj_r2/cpu_audit.md` |
| Attempt ledger | `serving_native/evidence/hotspot_moe_gate_proj_r2/attempt_ledger.md` |
| I1 raw results | `.../i1_probe_m{16,32}_em{4,8}.json` |
| I2 raw results | `.../i2_probe_m{16,32}_em{4,8}.json` |
| Clocks at capture | `.../clocks_probe.csv` |
| Probe | `serving_native/w13_r2_identity_probe.py` |
| Lease driver | `serving_native/run_w13_r2_probe.sh` |
| CPU contracts (27 tests) | `serving_native/test_w13_r2_identities.py` |
| Module builder | `sglang/third_party/deepgemm_w13/build_w13_module.py` |
| Source | DeepGEMM `dc7bed9`, `29e1baa`, `8910fce` (round-1 port), `e0942a7` (I1), `f1ab9ab` (I2) |

## Rollback

Nothing to roll back. Both `w13_config` knobs default to 0; at 0 neither a
budget override nor a prefetch is emitted and the round-1 identity and symbol
are reproduced exactly. No provider, dispatch path, registry entry or harness
workload was modified, so the production W13 call continues to reach stock
DeepGEMM with `SGLANG_GLM52_OPT` unset.

**Production default remains stock; the round-1 candidate remains default off.**
