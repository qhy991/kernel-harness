# GLM-5.2 decode `moe_gate_proj` round-2 — attempt ledger

## Frozen scope

Decode `moe_gate_proj` is the **fused W13 gate+up** masked GroupGEMM: E32,
expert slab 1024, K6144, N4096, packed int32 UE8M0 scales, decode M16/M32,
expected-M 4/5/8/9. Production issues **one** such call; there is no separate
gate launch.

The denominator this round must beat is the round-1 **BM16 two-SM** external
acceptance candidate `(16,128,128,12,2)`, not stock. Stock is reported
alongside. Budget: **at most two identities**.

Prior evidence, build identity, ABI re-derivation, the disk deviation, and the
full closed-route audit are in [`cpu_audit.md`](cpu_audit.md).

## Attempts and decisions

| Attempt | Hypothesis and exact delta | Evidence | Decision and why |
|---|---|---|---|
| **R2G-A0 baseline port and control** | The round-1 BM16 identity lives on a divergent lineage. Cherry-pick its three DeepGEMM commits onto this branch, hand-merging against the MoE-W2 BM16 work that touches the same files, and confirm the ported baseline still behaves like round 1. | Ported as `dc7bed9`/`29e1baa`/`8910fce`. The normalized build plan hash `2f658765…` is **byte-identical to the `moe_w13_ptx_r2` round's**. Measured against the same-module stock denominator on two different physical B200s: graph **1.0537 / 1.0582** (GPU-30b619de) and **1.0564 / 1.0581** (GPU-5b9be10b) weakest-of-twelve estimators at em4 / em8. Bit-identical output on every masked row. | Retained. The baseline reproduces; the round has a valid denominator. Disclosed: the *eager* lane of this probe reads 1.016–1.038, below round 1's SGLang-dispatched 1.042, because the probe times the raw DeepGEMM call at 20 pairs without the dispatch layer. It is a screening measurement and is not offered as a re-run of round 1's gate. |
| **R2G-I1 per-call SM budget** (identity 1 of 2) | The survivor runs a persistent grid of exactly `num_sms` CTAs, each streaming its own 128-row FP8 weight band with a 12-stage lookahead — ~32 MB of reads in flight against the ~4.5 MB Little's law needs at 6.436 TB/s, i.e. ~7x oversubscribed. If achieved read bandwidth is limited by interference between too many concurrent DRAM streams rather than by the interface, a smaller budget should raise `dram__bytes_read.pct_of_peak_sustained` while moving identical bytes. Delta: a 6th `w13_config` element setting `desc.num_sms` per call (never a process-global `set_num_sms`), allowlisted to {128, 112, 96, 74}, each its own `_sm{N}` symbol. | 3 series x 20 alternating AB/BA pairs, eager and graph, em4 and em8, one lease, GPU-5b9be10b. Weakest of the four estimators per lane, candidate vs the survivor: **sm128 0.994/1.008 (em4) and 0.997/1.013 (em8); sm112 0.977/1.000 and 0.989/0.997; sm96 0.993/1.003 and 0.996/1.004; sm74 0.942/0.962 and 0.946/0.962** (eager/graph). All arms bit-identical to the baseline on every masked row, as a schedule-only change must be. | **Rejected — falsified.** Nothing reaches 1.03; the three mild budgets sit inside +-1.3% of unity in both directions, and halving the budget costs 4–6%. The kernel is not stream-count limited. `serving_native/evidence/hotspot_moe_gate_proj_r2/i1_*.json`. |
| **R2G-I2 TMA data prefetch** (identity 2 of 2) | I1's own result says the kernel is on the side of the curve where *removing* in-flight requests hurts, and 88.6% of its stall samples are memory-arrival waits — so try adding depth instead. The producer cannot issue the TMA for stage `s` until the consumer releases it, capping run-ahead at `kNumStages`, and 12 stages already occupy 230,188 of the device's 232,448 B of shared memory, so the cap cannot be raised with stages. `cp.async.bulk.prefetch.tensor` extends the memory pipeline into L2 **without** occupying a stage, joining the handshake, or being able to change numerics. Upstream precedent: CUTLASS PR 2881 added exactly this to the Blackwell persistent GEMM examples and reports up to 1.12x on DRAM-latency-bound cases. Delta: a 7th `w13_config` element, allowlisted to {12, 16, 24, 32}, prefetching **B only** (98% of traffic; A and both scale factors are already L2 resident across an expert's 32 n-tiles), emitted only for the named W13 entry, each distance its own `_pf{D}` symbol. | Same protocol, one lease, GPU-30b619de. Weakest estimator, candidate vs the survivor, eager/graph: **pf12 0.922/0.927 (em4), 0.927/0.929 (em8); pf16 0.900/0.903, 0.906/0.905; pf24 0.861/0.857, 0.862/0.853; pf32 0.853/0.847, 0.854/0.849.** All arms bit-identical to the baseline, as a prefetch must be. | **Rejected — falsified, with a clean dose-response.** Every distance is *slower*, monotonically in distance, 7–15%. A prefetched line that is evicted before its real load turns into a second DRAM read, so adding prefetch to a bandwidth-saturated stream adds traffic. The farther ahead, the more likely the eviction — which is exactly the monotone curve observed. `serving_native/evidence/hotspot_moe_gate_proj_r2/i2_*.json`. |
| Fusion of SwiGLU+quant into the W13 epilogue | Round 2 of the PTX task named it as a remaining route. | Breaks this round's gate by construction: the gate requires the *leaf* to improve, and a fused leaf does strictly more work. Round-1 Nsys also bounds the prize at 6.5–6.9 us of a ~223 us region. | Not attempted, and not counted as an identity. Ruled out on the gate definition, before spending anything. |
| Weight reuse across more than one m-block per expert | The second route round 2 named. | Arithmetically unavailable: `masked_m` maxes at 9 (M16) and 14 (M32) against `BLOCK_M = 16`, so every expert already has exactly one m-block, and `BLOCK_M` cannot go below 16 (`DG_STATIC_ASSERT(BLOCK_M % UMMA_STEP_N == 0)`). | Not attempted. Closed by arithmetic. |
| `BLOCK_K > 128` | The third route round 2 named — a longer contiguous run per weight row. | At `gran_k = 128` a wider k-block spans several scale groups and rewrites the UTCCP transposer indexing, i.e. it is an **SF-path** change. The sibling `moe_up_proj_decode_r2` plan claims "N-half / epilogue / SF path" as its lane and this plan says to coordinate via distinct identities. | Deliberately **not** taken here, so the two tracks do not thrash the same identity file. Left to the up track with the mechanism note below. |

## What the two measurements establish together

I1 and I2 move the same dial in opposite directions and both lose:

- **fewer in-flight requests (I1, sm74): −4 to −6%**
- **more in-flight requests (I2, pf12…pf32): −7 to −15%, monotone in distance**

A kernel that degrades when memory-level parallelism is either reduced *or*
increased is at its interface limit, not at a latency or scheduling limit. That
is an independent confirmation of round 2's NCU reading (815.19 MB moved
against an irreducible 814.75 MB at 83.92% of peak sustained DRAM read) from
runtime measurement rather than from a profiler counter.

For the up track: the same result argues against BLOCK_K>128 as well. Its
mechanism is request size, but at fixed shared memory it also halves the stage
count from 12 to 6, and this round measured that the kernel has no tolerance
for reduced pipeline depth. It is still a *different* mechanism and remains
formally open — it just now carries a measured headwind.

## Artifact note

The I1 JSONs were written before the correctness reporter was tightened and
carry `max_abs_error_over_full_slab: NaN`. That is NaN **by construction**, not
a failure: the caller-owned output slab is NaN-poisoned before every arm and
the padding rows beyond each expert's `masked_m` are never written, so a
full-slab diff always contains NaN - NaN. The field that carries the verdict is
`masked_rows_bit_identical_to_baseline`, which is `true` for every arm in every
file. The I2 JSONs report the corrected
`max_abs_error_over_masked_rows`, which is exactly `0` everywhere.

## Measurement hygiene

Every CUDA command ran through `with_hotspot_gpu.sh`; the wrapper admitted one
GPU per invocation and each complete comparison set — warmup, JIT, correctness
and all three series of every arm — stayed inside a single lease on a single
physical device. This matters on this host: the same baseline-vs-stock
comparison read 1.0564/1.0581 on GPU-5b9be10b and 1.0537/1.0582 on
GPU-30b619de, so cross-GPU arms are never compared.

Correctness is checked before the timed window in every run, against the
round-1 survivor rather than against a tolerance: both identities are
schedule-only or prefetch-only and therefore **must** be bit-identical, and
every arm was, on every masked row of all 32 experts, for both decode masks.

The full 3x50 leaf+region eager/graph matrix at em 4/5/8/9 was **not** run.
Neither identity survived screening, so there was nothing to promote; running
the gate on a losing candidate would be checklist-filling. This mirrors round
2's own refusal to spend an identity on H2a once its precondition was unmet.

## Rollback

Nothing is enabled. Both knobs default to 0, and 0 emits neither a budget
override nor a prefetch, reproducing the round-1 identity and symbol. No
provider, dispatch path, registry entry or harness workload was changed, so the
production W13 path is untouched and continues to run stock DeepGEMM. The
round-1 BM16 two-SM candidate remains an external-acceptance candidate,
default off, still pending checkpoint-backed TP8/DP8/EP8 acceptance.
