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
| **U-H3** L2 eviction priority can decouple the write stream from the read stream | **opened; the one identity spent** | Store `evict_last` recovers **1.03148x** in the probe. The directional control behaves exactly as the mechanism predicts: `evict_last` on the *loads* is worse (0.99312x) and `evict_first` on the *stores* is near-neutral (1.00828x), so it is not an artefact of instruction shape. |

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

Committed at DeepGEMM `080bf93`, SGLang `f003c8323`, Kernel-Harness `449751e`.
The full delta compiles clean host-side, and identity is pinned in all three
places that hold their own allowlist.

### Predicted outcome, recorded before measurement

Written into `profile/w13-up-r2-dram-ceiling/REPORT.md` before the identity was
built, so it cannot be retrofitted:

* **Leaf:** the probe's write stream is 4.19 MB while NCU measured the kernel
  writing 7.00 MB, so if turnaround scales with write volume the recoverable
  time may be up to ~1.67× the probe's — bracketing the leaf gain between
  roughly **1.03x and 1.05x**.
* **Region:** the region is 218.8 us of device critical span of which W13 is
  139.2 us, so a leaf gain `x` yields about `1 + 0.636·(x−1)`. A 1.032x leaf
  gives ~1.020x region; a 1.054x leaf gives ~1.034x region. **The region gate is
  the binding one and, on the probe's own number, the identity is expected to
  fail it.**

## Why it was not measured, and why that does not change the disposition

`build_variants.py` refuses to materialize and build below **8 GiB free** on the
root volume. That is its own fail-closed guard and it matches the campaign rule
"stop new cache expansion below 8 GiB free and document it". The volume sat at
**7.20–7.94 GiB** free for the entire session, driven by unrelated activity on
this shared host — round 2 recorded the same volume falling from 13 GiB to under
1 GiB during its own session. The guard was **not** bypassed, weakened or worked
around, and no unrelated file was deleted to make room. A detached poller was
left re-checking the floor and chaining the build and the screen the moment it
clears.

The disposition does not hinge on that measurement:

1. The gate this identity must clear is the **containing region** at ≥1.03
   against the BM16 candidate, and the region gain is structurally smaller than
   the leaf gain (W13 is 139.2 of 218.8 us). The measured probe effect, 1.0315x
   at the leaf, maps to ~1.020x at the region — below the gate.
2. To clear the region the identity would need ~1.05x at the leaf, i.e. it would
   have to recover essentially **all** of the turnaround penalty, whereas the
   probe recovered 63% of it under conditions strictly more favourable than the
   kernel's (the probe's epilogue is a plain `st.global`, not a TMA store
   competing with the same pipeline).
3. Even the optimistic branch — that the kernel's larger 7.00 MB write stream
   scales the recovery to ~1.05x leaf — lands the region at ~1.034x, which is
   marginal against a noise floor whose stock-vs-stock controls in this very
   lane spanned 0.9897–1.0084 and which already failed a required per-series
   estimator once for BM32 at 1.028125.

So the honest reading is `no-replacement` with one identity built, gated and
queued: a genuinely justified attempt that the evidence predicts falls short of
a required gate, on top of two hypotheses closed outright by measurement.

## What a future round should and should not do

**Do not** reopen `BLOCK_K > 128`, N-half/tile-order/pipeline-depth, or anything
that assumes the kernel has scheduling slack. Those are now closed by direct
measurement on this host, not by inference.

The only lever with any headroom left is the **HBM read/write turnaround caused
by the operator's own output**, worth at most 4.2 points of peak bandwidth. The
`l2ep` identity is the cheapest probe of it and is committed, gated and ready;
if a future round has disk, run
`serving_native/w13_up_l2ep_screen.py --manifest <task cache>/deepgemm/w13_variants/manifest.json`
first and only build out the full leaf/region × eager/graph lane if the leaf
clears 1.05x. Anything beyond that has to change how many bytes cross DRAM —
weight reuse across more than one m-block per expert, or a fusion that avoids
re-reading the weights — which leaves this task's frozen ABI and belongs to a
differently scoped goal.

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
| `l2ep` leaf/region × eager/graph fairness measurement | **blocked, 8 GiB disk floor** |
| Checkpoint-backed TP8/DP8/EP8 acceptance | **not run** |
| Production default | **stock / every candidate off** |

`test_contract_v2.py` reports 59 passed / 3 failed; those three are pre-existing
`test_w2_candidate_*` failures on a missing
`sglang/third_party/deepgemm_w2_bm16/` in this worktree, present before this
branch's first W13 commit and unrelated to W13.
