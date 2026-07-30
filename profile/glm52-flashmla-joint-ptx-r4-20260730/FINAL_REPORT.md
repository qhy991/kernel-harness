# Final report: no-replacement

## Outcome

No FlashMLA replacement beyond the frozen **P1 + combine_c2** stack is added. The
round built **one** material candidate — `combine_c3_head_split`, targeting
hypothesis 2 (combine-on-stack) — identity-gated it on CPU, proved it bitwise
exact, and measured it. On the deciding instrument (the paired CUDA-graph gate
against the frozen stack) it is **indistinguishable from `combine_c2`** at both
buckets: every estimator sits inside the same-binary null. It is therefore
promotable on the letter of the "≥1.03 vs installed stock" gate (its base, C2,
already clears that) but **not selected**, because it adds a source delta against
the frozen combine for no measurable chain gain.

Hypothesis 1 (main-on-stack) was **not attempted**: every main mechanism is
closed by the three prior campaigns' evidence, and this plan forbids reopening
P2/P3/2-SM or the R3-A coordinate path. One material identity of the two the
round permits was therefore spent; the second was deliberately not spent because
the measured result closes hypothesis 2 at the mechanism level.

The frozen stack — `p1_consumer_scale` main plus `combine_c2_bucket_stages`
(combine-r1's external-acceptance-candidate) — remains the best local result.
**Production default stays off.** The registration ceiling is unchanged and no
`production-win` is claimed; checkpoint-backed TP8/DP8/EP8 acceptance is not
runnable on this four-GPU host.

Target: SGLang API-v1 `flashmla_kv` FP8 sparse decode at bases kernel-harness
`bde5be2`, SGLang `2ba196205` (graph-only dispatch `d7fe89a71` preserved),
FlashMLA `a168813` — prefixed V32 `p1_consumer_scale` main plus a prefixed
combine variant, M16 Q `[16,1,64,576]` BF16 with KV `[2049,64,1,656]` FP8 E4M3FN,
M32 Q `[32,1,64,576]` with KV `[4097,64,1,656]`, sparse top-k 2048, page size 64,
V dim 512, scale 0.0625.

## 1. What the round inherited, reproduced from committed source

The frozen stack's three combine build ids recompute **exactly** from the
committed FlashMLA `a168813` tree, with no CUDA initialization
([`evidence/cpu_audit.json`](evidence/cpu_audit.json)):

| Variant | Build id (short) | ptxas registers | spill |
|---|---|---:|---:|
| `combine_identity` (= stock combine) | `264037f2c6872c7f` | 48 | 0 |
| `combine_c1_stage8` | `430fa79702e17a68` | — | 0 |
| `combine_c2_bucket_stages` | `ea8c72aac9631a91` | 112 / 186 | 0 |

The `p1_consumer_scale` main links at the recorded 168 registers / 16 barriers /
0 spill in every build. The FlashMLA worktree is byte-unchanged apart from this
round's two new files (§4); the SGLang worktree's graph-only FlashMLA dispatch
(`d7fe89a71`) remains an ancestor of its HEAD, so the integration contract is
intact.

**The instrument is faithful this round.** The paired provider-versus-provider
harness reproduces combine-r1's headline number — C2 over the P1+stock-combine
denominator — on this GPU, both buckets
([`evidence/c2_vs_identity_m16.json`](evidence/c2_vs_identity_m16.json),
[`…_m32.json`](evidence/c2_vs_identity_m32.json)):

| Bucket | Graph containing (min–max of 12 estimators) | Graph leaf |
|---|---:|---:|
| M16 | **1.1818–1.2176** | 1.1828–1.2104 |
| M32 | **1.0682–1.0719** | 1.0665–1.0717 |

These match combine-r1 (M16 1.1819–1.2155, M32 1.0698–1.0715), so a null result
against this instrument is trustworthy rather than an artifact of a dead harness.

## 2. Hypothesis 1 (main-on-stack): not attempted, and why

The `p1_consumer_scale` main is at its mechanism floor and every lever is closed
by prior evidence, which this plan forbids reopening:

- **P2 bank-conflict / dequant remap** — shared-memory stalls are 10.7% against
  56.3% for long-scoreboard plus barrier; round-1's B2 already lost to its own
  address arithmetic.
- **P3 PTX scheduling** — round-2's ablation bounds any further scale-chain
  shortening at ~1.00, and registers/barriers/stack/local/spill are already
  168/16/0/0/0, leaving no live-range headroom.
- **Two-SM rewrite** — one CTA already fills all 148 SMs in a single wave, DRAM
  is 13.7% of peak, and 816 free shared bytes cannot stage a third KV buffer.
- **R3-A coordinate prefetch** — delivered the predeclared SASS motion but
  measured 1.00 within the null (a ~30-cycle shared load hidden behind a barrier,
  versus P1's ~600-cycle global round trip). Present but guard-disabled in
  `kernel.cuh` behind `GLM52_COORD_PREFETCH_ACROSS_BUF_WAIT`, which this round
  never defines.
- **Tail / partition imbalance** — `tile_scheduler_metadata` and `num_splits`
  are frozen caller inputs; the kernel only reads the schedule.

There is no un-closed main lever, so no identity was spent there.

## 3. Hypothesis 2: the measured limiter refutes the "bandwidth floor"

combine-r1 read the combine's convergence to 7.97 µs at both buckets as a
bandwidth floor ("16.8 MB in 7.97 µs is 2.1 TB/s"). One NCU capture of the frozen
`combine_c2` kernel — the concrete survivor question this round is permitted —
shows that reading is wrong
([`evidence/ncu_limiter_m16.json`](evidence/ncu_limiter_m16.json),
[`…_m32.json`](evidence/ncu_limiter_m32.json)):

| Metric | M16 | M32 | Meaning |
|---|---:|---:|---|
| DRAM bytes read | 512 B | 512 B | o_accum served from L2, not HBM |
| L2 sector hit rate | 95.1% | 95.3% | L2-resident |
| L2 throughput (% peak) | **12.0%** | 11.6% | not L2-bandwidth-bound |
| DRAM read (% peak) | 0.001% | 0.001% | not DRAM-bound |
| Achieved occupancy | **12.0%** | 20.3% | of theoretical 12.5% / 25% |
| Occupancy limiter | registers → 1 CTA/SM | registers → 2 CTA/SM | 186 / 112 regs |
| Eligible warps / scheduler | **0.34** | 0.63 | scheduler starved (<1) |
| Dominant stalls | long+short scoreboard | long+short scoreboard | memory latency, not drain |

The combine is **latency-bound at low, register-capped occupancy**, not
bandwidth-bound: the data is in L2, but with only 8 warps/SM (M16) or 16 (M32)
the scheduler averages well under one eligible warp and stalls on scoreboard
waits. That is a real, un-closed lever — and it is the one combine-r1 set aside
("splitting head_dim_v across more warps") without disproving.

## 4. The candidate: `combine_c3_head_split`

The mechanism follows directly from §3: split each head's 512-dim output across
`WARPS_PER_HEAD = 2` warps, so the same grid (one CTA per (batch, head-octet))
runs **16 warps/CTA** instead of 8, and each warp stages only half the o_accum.
The new kernel lives in its own header
([`combine_head_split.cuh`](../../../flashmla/csrc/glm52_hotspot/combine_head_split.cuh),
[`v32_combine_c3_head_split.cu`](../../../flashmla/csrc/glm52_hotspot/v32_combine_c3_head_split.cu)),
so the frozen `combine.cuh` is byte-unchanged and the identity/c1/c2 build ids
above still reproduce; only the c3 build hashes the new header.

Identity gate delivered exactly the predeclared machine-code delta
([`evidence/build_c3.json`](evidence/build_c3.json)):

| | c2 (frozen) | c3 (head-split) | occupancy |
|---|---|---|---|
| M16 depth-8 | 256 thr, 186 reg → 8 warps/SM (12.5%) | 512 thr, **116 reg** → 16 warps/SM (**25%**) | 2× |
| M32 depth-4 | 256 thr, 112 reg → 16 warps/SM (25%) | 512 thr, **64 reg** → 32 warps/SM (**50%**) | 2× |

Zero spill, zero local, prefixed symbol
(`infini_kernel_glm52_flashmla_sparse_decode_combine_c3_head_split`), 24-byte
stack unchanged. At M32 the 64-register instantiation hits exactly two resident
CTAs per SM under `__launch_bounds__(512, 2)`.

**Correctness: bitwise exact.** The adversarial matrix passes all 17 cases per
bucket against installed stock, `max_abs = 0.0`
([`evidence/c3_correctness_m16.json`](evidence/c3_correctness_m16.json),
[`…_m32.json`](evidence/c3_correctness_m16.json)), covering random, zero, signed
ramp, extreme-finite and exponent-boundary values and duplicate / interleaved /
sorted / boundary-page / `-1` / beyond-valid-length indices, with poison
overwritten and Q/indices immutable. c3 is a legitimate candidate rejected on
merit, not a broken kernel. Each output element is still summed over ascending
split index in FP32; only the thread→element and warp→(head,half) mappings move.

## 5. Result: the occupancy win does not reach the chain

The deciding instrument is the directly paired CUDA-graph comparison against the
frozen combine (c2 in the A arm, c3 in the B arm; ratio a/b, so ≥1.03 means c3 is
faster), three alternating series of 100 pairs at K=20, both graph lanes, each
cell the min–max over all 12 estimators
([`evidence/c3_vs_c2_graph_gate_m16.json`](evidence/c3_vs_c2_graph_gate_m16.json),
[`…_m32.json`](evidence/c3_vs_c2_graph_gate_m32.json),
recomputed in [`evidence/gate_minmax_summary.json`](evidence/gate_minmax_summary.json)):

| Lane | M16 | M32 | same-binary null (worst of c2-c2, c3-c3) |
|---|---:|---:|---:|
| Graph containing | 0.9984–1.0018 | 0.9999–1.0073 | M16 ±0.1%, M32 up to 1.006 |
| Graph leaf | 0.9983–1.0008 | 0.9987–1.0195 | M16 ±0.1%, **M32 leaf up to 1.018** |

Every estimator is below 1.03. At M16, where the null is tight (±0.1%), c3 is
flatly indistinguishable from c2. At M32 the largest reading is a single leaf
series at 1.0195, but the **same-binary** M32-leaf null itself reached 1.0176
(c2-versus-c2) and 1.0114 (c3-versus-c3), so that value is instrument noise, not
a win — the same ±1.4% M32-leaf looseness combine-r1 disclosed. **No additive
graph win.**

## 6. Why the delivered occupancy does not move the chain

This is not a case of a mechanism that failed to fire. Nsys per-kernel graph-lane
durations, captured for c2 and c3 in the **same lease on the same GPU**, show the
head_dim split did make the combine kernel faster in isolation
([`evidence/nsys_chain_isolation.txt`](evidence/nsys_chain_isolation.txt); one
prefixed main then one prefixed combine per replay, zero other device kernels):

| Bucket | main | combine c2 | combine c3 | combine c2/c3 |
|---|---:|---:|---:|---:|
| M16 | 16.23 µs | 8.13 µs | **7.84 µs** | **1.037** |
| M32 | 23.04 µs | 7.97 µs | **7.71 µs** | **1.033** |

The occupancy hypothesis was correct at the kernel level: doubling resident warps
buys ~3.3–3.7% on the combine. But the combine is a small, partly-hidden fraction
of the chain. combine-r1's C2 already collected the large combine win (the split
staging, ~12.2 → 8.1 µs at M16); the residual latency the extra warps recover is
~0.26–0.29 µs, which is ~1% of the ~20–27 µs main+combine chain — below the 1.03
gate, and at M16 not even resolvable above the ±0.1% null. The bigger 512-thread
CTA also carries more launch and scheduling cost than c2's 256-thread CTA, which
offsets part of the steady-state saving. A combine kernel that is ~8 µs against a
16–23 µs main, with a PDL prologue overlap, cannot move the chain ≥3% no matter
how well its occupancy is tuned. This is the round-3 R3-A outcome exactly: the
mechanism was delivered and is simply not worth anything on the deciding lane.

That result closes hypothesis 2 by measurement, so the round's **second identity
was not spent**: any further combine occupancy or depth tweak is bounded by the
same chain arithmetic, and the shared contract forbids spending an identity on a
mechanism the evidence rejects.

## 7. Instrument

Every conclusion is a ratio against 1.03 or a claim of no-difference, so the
same-binary null bounds what may be concluded. Two provider-pair nulls were
measured this round with identical binaries in both arms
([`evidence/null_c2_c2_m*.json`](evidence/null_c2_c2_m16.json),
[`evidence/null_c3_c3_m*.json`](evidence/null_c3_c3_m16.json)):

| Null | M16 containing / leaf | M32 containing / leaf |
|---|---:|---:|
| c2 vs c2 | 0.9997–1.0013 / 0.9996–1.0005 | 0.9997–1.0061 / 0.9998–1.0176 |
| c3 vs c3 | 0.9990–1.0010 / 0.9998–1.0011 | 1.0000–1.0021 / 0.9996–1.0114 |

M16 resolves a 1.03 gate with wide margin; the M32 leaf lane is loose (up to
1.4%), so no M32-leaf reading near the null was treated as signal. The K=20
instrument and the 1.03 gate are unchanged from round 2.

## 8. Repository validation

All FlashMLA and SGLang worktrees are clean apart from this round's additive
files. `git diff --check` is clean in all three worktrees, all campaign Python
compiles, and every retained JSON artifact parses. The SGLang worktree is
unmodified by this campaign. The two broader base checks that rounds 1–3
disclosed remain nonzero for inherited contracts outside this campaign
(`serving_native/selftest.py` expects a marker in a mandated, unmodified SGLang
base file, and `testbench/bin/verify_harness.py` reports pre-existing stale
generated projections); neither touches the provider, dispatch guard, FlashMLA
source, generated binary, correctness harness or measurements, and this goal
forbids regenerating them.

## 9. Provenance and limitations

Bases: kernel-harness `bde5be2`, SGLang `2ba196205`, FlashMLA `a168813`, CUTLASS
`147f5673`, nvcc 13.2 V13.2.78, torch 2.11.0+cu130, NVIDIA B200 sm_100. Build
ids: `combine_identity` `264037f2c6872c7f`, `combine_c2_bucket_stages`
`ea8c72aac9631a91`, `combine_c3_head_split` `e43e7dfcd999fdf1` (so sha256
`1f381d945d5a2338…`). All variants JIT-built from frozen source with
`GLM52_FLASHMLA_USE_PREBUILT` unset, so c2 and c3 were compiled identically for
a fair comparison.

The kernel-harness and SGLang branch tips advanced during the session (a parallel
goal vendored the P1+combine_c2 winners and a prebuilt-first combine loader); the
frozen contract was re-verified to hold (FlashMLA byte-unchanged, graph-only
dispatch preserved) and the frozen build ids re-reproduced afterward. Free space
on the shared root volume stayed above the 8 GiB floor throughout (10.6–10.8 GiB).

This host has four B200s, so checkpoint-backed TP8/DP8/EP8 acceptance is not
locally runnable — but that does not gate this disposition, because no local lane
produced an additive win to accept. The two physical B200s are not
interchangeable, so every ratio here was regenerated inside a single lease on
`GPU-30b619de-87f2-1862-0d07-a595da8fe417`. No remote state was modified.
Production default remains off and the frozen P1+combine_c2 stack remains the
fallback for every bucket.
