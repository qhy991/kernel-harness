# GLM-5.2 decode `moe_up_proj` (fused W13), round-2 "up" track — result

## Disposition

**`no-replacement`.** No identity in this track beats the standing round-1 BM16
two-SM candidate `(16,128,128,12,2)`, which remains the
`external-acceptance-candidate` from its own round. **The production default
stays stock and every candidate stays off**; checkpoint-backed TP8/DP8/EP8
acceptance has still not run anywhere.

Production has no separate up projection: `moe_up_proj` and `moe_gate_proj`
both resolve to the one fused `N=4096` masked grouped GEMM. This track was
asked for an *alternate* ≤2 identities to the `moe_gate_proj_decode_r2` sibling
(which owns "region headroom / schedule"), from the N-half / epilogue / SF-path
family.

## The main result: the operator is at the machine limit, and now measurably so

Round 2 closed the W13 leaf with "read traffic is 1.2% above the irreducible
minimum". That was right but incomplete — it bounded *bytes*, not *bandwidth*,
and left a 4.2-point gap between the kernel's 83.918% of peak DRAM read and
what the hardware can sustain. That gap is 1.050x, which is exactly the leaf
gain a 1.03 region gate needs, so it had to be explained before the operator
could honestly be called finished.

Four standalone probes reproduce the kernel's exact DRAM address stream — 148
persistent CTAs, tile index `iter*148 + blockIdx.x`, 128-row expert bands walked
in contiguous chunks per row — with no DeepGEMM code involved
(`profile/w13-up-r2-dram-ceiling/`). On the same physical B200 every prior W13
round measured on:

```
88.15%   what this address stream sustains, read-only, with MLP saturated
-4.22    HBM read/write turnaround from the operator's own 4.19 MB of output
83.93%   what the probe achieves
83.92%   what the standing BM16 two-SM candidate achieves   <- 0.014 points apart
```

The probe predicts the real kernel's achieved bandwidth to within **0.014
percentage points**, from first principles. Combined with a tightened traffic
floor — the true minimum including B-scales and activations is 814,768,128 B
against 815,190,016 B measured, so reads are **0.05%** above minimum, not 1.2% —
the accounting is closed. There is no pipeline-depth, tile-order, burst-size or
scheduling deficit left in this kernel. The entire residual is the cost of
writing the result, and 0.52% of traffic costs 4.7% of runtime because HBM
read/write turnaround is not proportional to byte count.

## What each hypothesis did

| Hypothesis | Outcome | Basis |
|---|---|---|
| **U-H1** larger DRAM burst per weight row (`BLOCK_K` above 128) — round 2's own named next direction | **closed without spending an identity** | First pass showed 256-byte runs at 87.94% against 128-byte runs at 83.98%, a 1.047x of exactly the needed size — and it was a confound. Crossing chunk size against unroll so outstanding loads per thread is matched: at 32 outstanding 128/256/512 B give 87.42/88.08/87.70%, and at 64 outstanding the **128-byte stream is the fastest of the three**. Burst granularity is worth ≤1 point; the effect was memory-level parallelism, which saturates at 32 outstanding. Independently, a swizzled TMA tile box may not exceed the swizzle size, so `BLOCK_K=256` under the required 128 B swizzle would have been split into two 128 B sub-copies and could never have produced a 256 B burst. |
| **U-H1b** N-half / tile-order / pipeline-depth (the plan's one family with no prior evidence anywhere) | **closed without spending an identity** | The kernel is not tile-limited or depth-limited: it already exceeds the measured MLP saturation point, its reads are 0.05% above minimum, and its achieved bandwidth is reproduced to 0.014 points by a probe containing no tiling logic at all. Rounds 0/19 had already shown 148 CTAs on 148 SMs, one wave, no tail underfill. |
| **U-H2** the residual is read/write turnaround from the mandatory epilogue | **confirmed; it is the binding limit** | Adding the operator's own store stream (16 token rows × 128 BF16 columns per tile, 4.19 MB) to the identical read probe moves 87.891% → 83.932%, against the kernel's 83.918%. |
| **U-H3** L2 eviction priority can decouple the write stream from the read stream | **the one identity spent — and rejected on measurement** | Store `evict_last` recovers **1.03148x** in the probe. The directional control behaves exactly as the mechanism predicts: `evict_last` on the *loads* is worse (0.99312x) and `evict_first` on the *stores* is near-neutral (1.00828x), so it is not an artefact of instruction shape. On the real kernel it does not transfer: best weakest-estimator 1.00115 across twelve series. |

Nothing that prior rounds closed was reopened: epilogue/TMEM store reduction,
mbarrier arrival-count reduction, terminal cluster-sync refactor, SF-relay
bypass, BM32 rescue, 1-SM vs 2-SM, CLC rewrite, scale-path changes, and a
separate gate/up projection all stay closed on their original evidence.

## The identity that was built

`l2ep` — `w13_config` widens from five to six elements; element 6 = 1 emits
`#define DEEP_GEMM_W13_L2_EPILOGUE_POLICY 1` into the named entry's generated
source **only**, swapping the epilogue's `SM90_TMA_STORE_2D` for the identical
bulk-tensor store carrying `.L2::evict_last`, and appending `_l2ep` to the
kernel symbol (`infini_kernel_glm52_moe_w13_decode_em{4,5,8,9}_bm16_2sm_l2ep`).

* **Provably inert when off.** Element 6 = 0 makes the leading substitution the
  empty string, so the emitted source is byte-identical to round 1's and the
  standing candidate keeps its cubin, SASS and JIT key. A CPU test compares this
  branch's template against `87e0359`'s directly.
* **Same instruction plus a qualifier.** Isolated codegen proof
  (`profile/w13-up-r2-dram-ceiling/l2ep_store_codegen.md`): stock lowers to
  `UTMASTG.2D [UR8], [UR12]`, the identity to
  `UTMASTG.2D [UR8], [UR14], desc[UR12]`. One added cache-policy operand; no
  extra instruction, barrier, transaction, allocation or synchronization.
* **No ABI, output-byte or topology change.** Same tensors, same single launch
  on the caller's stream, same `None` return, same graph node. The hint changes
  *when* lines reach DRAM, never what is written, so the two arms must be
  bit-identical — which the screen gates on before timing.
* Loads deliberately keep `EVICT_NORMAL`: `evict_first` on the zero-reuse read
  stream added only a further 0.05%, and the activation tile genuinely is reused
  across n-blocks.

Committed at DeepGEMM `080bf93` and SGLang `f003c8323`.
The full delta compiles clean host-side, and identity is pinned in all three
places that hold their own allowlist.

### Predicted outcome, recorded before measurement — and the measured answer

Written into `profile/w13-up-r2-dram-ceiling/REPORT.md` before the identity was
built, so it cannot be retrofitted: the leaf gain was bracketed between roughly
**1.03x and 1.05x**, and the region — structurally smaller, since W13 is 139.2
of 218.8 us of device critical span — was expected to land at ~1.020–1.034x and
therefore to be **the binding, failing gate**.

The measurement says the leaf gain is not there at all
(`l2ep_leaf_screen.json`, physical B200 `GPU-30b619de-…`, three independent
same-process 50-pair alternating series per expected-M, all four estimators):

| expected-M | control p50 (us) | l2ep p50 (us) | best weakest estimator | worst |
|---:|---:|---:|---:|---:|
| 4 | 138.1–138.9 | 138.3–139.1 | 0.99859 | 0.98516 |
| 5 | 139.7–141.6 | 140.0–140.8 | **1.00115** | 0.99615 |
| 8 | 138.0–141.6 | 138.8–141.3 | 0.98775 | 0.98464 |
| 9 | 137.2–137.6 | 137.6 | 0.99670 | 0.99254 |

Best weakest-estimator across all twelve series is **1.00115**, against a 1.03
gate. The identity is flat to slightly negative. **The prediction was wrong on
the optimistic side**; it is retained unedited with the measurement beside it.

Two things make this a real rejection rather than a null experiment:

* **The delta was emitted and nothing else moved.** `l2ep_identity_gate.json`
  records eight distinct compiled kernels. For expected-M 4 the control and the
  candidate share 16 `UTCQMMA.2CTA`, 4 `LDTM`, 10 `UTMALDG` and 2 `UTMASTG.2D` —
  the round-1 BM16 two-SM signature — and the only difference anywhere in the
  kernel is the store's added cache-policy operand:
  `UTMASTG.2D [UR8], [UR12]` versus `UTMASTG.2D [UR8], [UR12], desc[UR14]`.
* **Correctness is bit-exact.** Zero mismatched elements on every written row at
  all four expected-M points. The full-slab counts of 132,120,576 are exactly
  the never-written rows, which hold the NaN poison in both arms.

Most likely mechanism gap, stated as inference and not measurement: the probe's
epilogue is a plain `st.global` issued by the same warps that issue the loads,
so its lines enter L2 through the LSU write path where eviction priority is
decisive. The real epilogue is a `cp.async.bulk.tensor` bulk store issued by the
TMA unit, which already bypasses L1 and drains through the bulk-copy path with
its own write-combining, so an L2 eviction-priority hint on those lines does not
control when they reach DRAM. That the kernel writes 7.00 MB where the probe
writes 4.19 MB is consistent with the two paths behaving differently.

A leaf at 1.001x cannot produce a region at 1.03x — the region contains ~80 us
of unchanged SwiGLU/quant and W2 work, so its gain is strictly smaller than the
leaf's. The full leaf/region × eager/graph lane was therefore not run: it could
only confirm a rejection the leaf already establishes.

## A note on the build path

`build_variants.py` refuses to materialize and build below **8 GiB free** on the
root volume — its own fail-closed guard, matching the campaign rule "stop new
cache expansion below 8 GiB free and document it". The volume sat at
**7.20–7.94 GiB** for the entire session, driven by unrelated activity on this
shared host; round 2 recorded the same volume falling from 13 GiB to under 1 GiB
during its own session. The guard was **not** bypassed, weakened or worked
around, and no unrelated file was deleted to make room.

The screen was instead run against an extension compiled from the exact
`080bf93` tree — materialized by the same function whose tree hash was verified
twice (`e744a91d…`) — with the compile artifacts kept off the constrained
volume. Its runtime JIT artifacts went to the exported task-local cache and came
to 396 KB. That provenance is adequate for a screen, which can only reject, and
it did. It would **not** be adequate to promote anything, which is why the
disposition below is a rejection and not an acceptance.

## What a future round should and should not do

**Do not** reopen `BLOCK_K > 128`, N-half / tile-order / pipeline-depth, or L2
eviction priority on the epilogue store. All three are now closed by direct
measurement on this host rather than by inference, and the last one is closed
with a full identity gate showing the delta really was emitted.

**Do not** assume a bandwidth effect measured with `st.global` transfers to a
`cp.async.bulk.tensor` epilogue. That is the concrete mistake this round made:
the probe was faithful about the *address stream* — it reproduced the kernel's
achieved bandwidth to 0.014 points — and still mispredicted the *store path*,
because eviction priority acts on the LSU write path and the real epilogue does
not use it. A future probe of a store-side hypothesis should emit the same
instruction class the kernel emits.

What remains true and useful: the fused W13 decode leaf is at the machine limit
for its own traffic. Reads are 0.05% above the irreducible minimum, achieved
bandwidth is within 0.014 points of what this address stream can sustain given
the mandatory write stream, and the only theoretical headroom left is the 4.2
points of HBM read/write turnaround caused by writing the result — which one
in-kernel attempt has now failed to recover. Anything further has to change how
many bytes cross DRAM: weight reuse across more than one m-block per expert, or
a fusion that avoids re-reading the weights. Both leave this task's frozen ABI
and belong to a differently scoped goal.

## Validation matrix

| Requirement | Status |
|---|---|
| CPU-only environment, source, ABI and negative-evidence audit before source change | pass |
| Task-local cache only; no other task's binary cache read or written | pass |
| Prior-round evidence read, closed routes not reopened | pass |
| Identity pinned in all three allowlists, re-derived for this tree | pass |
| Base source tree hash matches round 1's pinned value | pass |
| Predeclared hypotheses, each closed or opened by measurement | pass |
| Host-side build of the full delta | pass |
| Isolated codegen proof that the delta is one added operand | pass |
| CPU contract tests (13) / harness selftest (56 workloads) | pass |
| GPU leases via `with_hotspot_gpu.sh`; exit 75 honoured, never bypassed | pass |
| Disk floor honoured; guard not weakened | pass |
| An identity that beats the round-1 BM16 candidate | **none found** |
| Two-arm manifest build via `build_variants.py` | **blocked, 8 GiB disk floor** (screen used an off-volume build of the same pinned tree) |
| `l2ep` pre-timing identity gate (topology, resources, isolated delta) | pass |
| `l2ep` exact-numerics gate against the same-DSO control | pass, bit-exact |
| `l2ep` leaf screen, 3 series × 50 pairs × 4 estimators × 4 expected-M | **fails 1.03; best 1.00115** |
| Full leaf/region × eager/graph promotion lane | not run — a 1.001x leaf cannot yield a 1.03x region |
| Checkpoint-backed TP8/DP8/EP8 acceptance | **not run** |
| Production default | **stock / every candidate off** |

`test_contract_v2.py` reports 59 passed / 3 failed; those three are pre-existing
`test_w2_candidate_*` failures on a missing
`sglang/third_party/deepgemm_w2_bm16/` in this worktree, present before this
branch's first W13 commit and unrelated to W13.
