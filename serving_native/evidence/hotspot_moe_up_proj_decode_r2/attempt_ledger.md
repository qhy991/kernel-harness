# `moe_up_proj_decode_r2` attempt ledger

Frozen scope: the exact fused W13 masked grouped GEMM reached by GLM-5.2 decode
(E32, slab 1024, K6144, N4096, packed int32 UE8M0, expected-M 4/5/8/9, current
SGLang API-v1 `infini_kernel` provider). The denominator this track must beat is
the **round-1 BM16 two-SM candidate** `(16,128,128,12,2)`; stock is reported
alongside. The plan allows at most two identities and asks for an *alternate*
family to the `moe_gate_proj_decode_r2` track.

| # | Attempt | Hypothesis and exact delta | Evidence | Decision |
|---|---|---|---|---|
| U-A0 | Port and re-pin | This branch carries the scoped MoE W2 BM16 candidate, not the round-1 W13 lineage, so the round-1 named-entry commits had to be cherry-picked and hand-merged, and every identity pin re-derived. | Cherry-pick of `153628a`/`c8a842d`/`87e0359` with both mechanisms coexisting and mutually exclusive by shape. Materialization reproduced twice, byte-identical. `stock_source_tree_sha256` = `917592ab…`, **identical to round 1's pinned value**, so base tree and both submodules are provably unchanged. New candidate identity: commit `080bf93`, diff `9f14a97…` (137,200 B), tree `e744a91…`. | Retained. The rejected round-2 SF-relay-bypass commit `e29df03` was deliberately **not** taken. |
| U-A1 | Encoding hygiene | Round 2 used the sixth `w13_config` element for its SF-relay bypass. This branch reuses that slot for a different mechanism. | Three `r2_*` variants removed from `w13_runtime.py` and `audit_result.py`; their provider modules were never copied; `test_w13_up_l2ep_contract.py` asserts exactly one variant sets the bit and no `sfbypass`/`r2_*`/`e29df03` reference survives. | Retained. One encoding, one meaning. |
| **U-H1** | **Larger DRAM burst per weight row** (`BLOCK_K` above 128) — round 2's own named next direction. | First pass was encouraging: the exact W13 tile stream at 256-byte contiguous runs reached 87.94% of peak against 83.98% for the 128-byte runs TMA emits today, a 1.047x that would have been exactly the required size. | **Confounded and closed.** `dram_burst_sweep.cu` crosses chunk size against unroll so outstanding loads per thread is matched: at 32 outstanding 128/256/512 B give 87.42/88.08/87.70%, and at 64 outstanding 88.10/88.01/87.99% — the 128-byte stream is the *fastest* of the three. Burst granularity is worth ≤1 point; the whole first-pass effect was memory-level parallelism, which saturates at 32 outstanding. Independently, a swizzled TMA tile box may not exceed the swizzle size, so `BLOCK_K=256` under the required 128 B swizzle would have been split into two 128 B sub-copies and could never have produced a 256 B burst. | **Rejected without spending an identity.** Closes round 2's suggested direction by measurement. |
| U-H1b | N-half / tile-order / pipeline-depth family (the plan's named family with no prior evidence anywhere). | If the kernel were tile-limited, an N-side scheduling or depth change could pay. | Closed by the same sweep plus the accounting below: the kernel is not tile-limited or depth-limited. It already exceeds the measured MLP saturation point, its read traffic is 0.05% above the irreducible minimum, and its achieved bandwidth is reproduced to 0.014 points by a probe that contains no tiling logic at all. Round 0/19 had already shown 148 CTAs on 148 SMs with one wave and no tail underfill. | **Rejected without spending an identity.** |
| **U-H2** | **The residual gap is HBM read/write turnaround from the operator's own output.** | With MLP saturated the read stream sustains 88.15% of peak; the standing candidate achieves 83.918%, a 1.050x gap that is exactly the leaf gain a 1.03 region gate needs, so it had to be explained. `dram_rw_turnaround.cu` adds the operator's own epilogue write stream (per tile 16 token rows × 128 BF16 columns = 16 segments of 256 B at 8192 B stride, 4.19 MB total) to the identical read probe. | **Confirmed.** Read-only 87.891% → read+write **83.932%** at 32 outstanding, against the real kernel's **83.918%** — a 0.014-point match from first principles with no DeepGEMM code involved. 0.52% of traffic costs 4.7% of runtime, characteristic HBM turnaround rather than byte count. | Retained as the binding limit. It also sharpens round 2's conclusion: round 2 argued reads were near the floor; the floor is in fact reads *and* achieved bandwidth, with the whole residual attributable to writing the result. |
| **U-H3** | **L2 eviction priority can decouple the write stream from the read stream.** The 805 MB weight stream has zero reuse and evicts the epilogue's dirty `D` lines immediately, so 4.19 MB of stores drain finely interleaved instead of in bursts. Tag the store `.L2::evict_last`. | `dram_l2_policy.cu`, every arm the same `.v8.b32` instruction shape at 32 outstanding, differing only in the eviction modifier: store `evict_last` **1.03148x**, store+load `evict_first` 1.03203x, load `evict_first` alone 0.99668x, load `evict_last` (directional control, should be worse) **0.99312x**, store `evict_first` 1.00828x. The mechanism behaves exactly as predicted in both directions, so it is not an artefact of instruction shape. | **Opened — the one identity this track spends.** |
| U-H3-impl | Identity `l2ep`: `w13_config` widens to six elements; element 6 = 1 emits `#define DEEP_GEMM_W13_L2_EPILOGUE_POLICY 1` into the named entry's generated source only, swapping the epilogue's `SM90_TMA_STORE_2D` for the identical bulk-tensor store carrying `.L2::evict_last`, and appending `_l2ep` to the kernel symbol. Element 6 = 0 reproduces the round-1 identity byte-for-byte and keeps a same-DSO control. | Built and committed (DeepGEMM `080bf93`, SGLang `f003c8323`, harness `1ac54c3`). No ABI, output-byte, graph-topology, extra-kernel, allocation, barrier or synchronization change: one qualifier and one operand on an instruction the epilogue already issues. Loads deliberately keep `EVICT_NORMAL` — `evict_first` on the read stream added only 0.05% and the activation tile genuinely is reused across n-blocks. 12/12 CPU contract tests pass. | **Rejected on measurement.** Best weakest-estimator across twelve series 1.00115, worst 0.98464 — flat to slightly negative against a 1.03 gate. Bit-exact on every written row. |

## Predicted outcome, stated before measuring

Recorded in `profile/w13-up-r2-dram-ceiling/REPORT.md` before the identity was
built, so it cannot be retrofitted:

* **Leaf.** The probe's write stream is 4.19 MB; NCU measured the real kernel
  writing 7.00 MB. If the turnaround penalty scales with write volume, the real
  recoverable time may be up to ~1.67× the probe's, bracketing the leaf gain
  between roughly **1.03x and 1.05x**.
* **Region.** The region is 218.8 us of device critical span of which W13 is
  139.2 us, so a leaf gain `x` yields a region gain of about `1 + 0.636·(x−1)`.
  A 1.032x leaf gives ~1.020x region; a 1.054x leaf gives ~1.034x region.
  **The region gate is the binding one and, on the probe's own number, this
  identity is expected to fail it.**

It was built and queued for measurement anyway because the 4.19-vs-7.00 MB gap
makes the real kernel's response genuinely uncertain in both directions, and
because the change is cheap, bit-exact and ABI-preserving.

## Measurement status

**Measured and rejected.** `l2ep_leaf_screen.json`, physical B200
`GPU-30b619de-87f2-1862-0d07-a595da8fe417`, three independent same-process
50-pair alternating series per expected-M, all four estimators recomputed from
the raw ordered pairs. Best weakest-estimator across all twelve series is
**1.00115**; worst is 0.98464. Correctness is bit-exact on every written row at
all four expected-M points.

`l2ep_identity_gate.json` proves the delta was emitted and isolated: eight
distinct compiled kernels, and for expected-M 4 the control and candidate share
16 `UTCQMMA.2CTA`, 4 `LDTM`, 10 `UTMALDG`, 2 `UTMASTG.2D`, with the only
difference in the whole kernel being the store's added `desc[]` cache-policy
operand.

The full leaf/region × eager/graph lane was not run: the region contains ~80 us
of unchanged SwiGLU/quant and W2 work, so its gain is strictly smaller than the
leaf's, and a leaf at 1.001x cannot produce a region at 1.03x.

### Build path and the disk floor

`build_variants.py` refuses to build below **8 GiB free** on the root volume —
its own fail-closed guard, matching the campaign rule. The volume sat at
**7.20–7.94 GiB** for the entire session because of unrelated activity on this
shared host. The guard was **not** bypassed, weakened or worked around, and no
unrelated file was deleted. The screen instead used an extension compiled from
the exact `080bf93` tree with artifacts kept off the constrained volume; its
runtime JIT artifacts went to the exported task-local cache and came to 396 KB.
Adequate to reject, not adequate to promote.

## Measurement hygiene

Every CUDA command ran through `with_hotspot_gpu.sh`; exit 75 was honoured by
continuing CPU work and retrying, never bypassed. Each probe sweep is one
process inside one lease, so all rows of a table share one physical GPU, and the
lease line and clocks are retained with each result. The four probes are
bandwidth instruments only: never a timing denominator, never a candidate, and
no probe number is reported as an operator speedup. This task's own footprint is
a 152 MB CUTLASS submodule checkout, ~5 MB of probe binaries (gitignored), and
no built cache.
