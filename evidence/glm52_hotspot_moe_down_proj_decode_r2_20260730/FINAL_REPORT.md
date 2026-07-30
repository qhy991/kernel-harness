# GLM-5.2 decode `moe_down_proj` (MoE W2) round-2 region rescue: terminal report

## Disposition

**No replacement.** The graph **leaf** gate passes for all four expected-M hints
(12/12 series, worst estimator 1.07089). The graph **containing-region** gate
fails for all four hints (8/12 series; every hint drops at least one series,
worst estimators 1.02746–1.02998 against a required 1.03).

Round-2 was allowed at most two region-rescue / schedule identities. **Zero were
built.** Both candidate rescue mechanisms were closed by measurement before
implementation, and the total remaining physical headroom in the whole W2 kernel
is **0.631 us** — against a region gate that needs roughly 3 us to pass with any
margin.

Production default stays off. Stock SGLang/DeepGEMM remains active and is the
rollback. No checkpoint-backed TP8/DP8/EP8 acceptance was run, and there is no
valid candidate command to hand to that lane.

## What round-2 adds over round-1

Round-1 (`moe_w2_ptx_graph_only`) reached the same disposition, but its central
argument was **circular**: it declared the candidate to be at "99.26% of its
achievable DRAM floor" where that floor was computed from *the candidate's own*
measured 6.043 TB/s. Such an argument can only ever conclude "the kernel is
bandwidth-bound"; it cannot be falsified, and it says nothing about whether the
bandwidth itself could be higher. Round-1 also never examined the containing
region as a *schedule*, which is exactly what "region rescue" asks about.

Round-2 replaced both gaps with measurements:

| Round-1 claim | Round-2 evidence |
| --- | --- |
| 6.05 TB/s is the "achievable" rate (from the candidate itself) | Independent: stock W13 in the same region sustains **6.022 TB/s**; the best generic streaming read on this B200 is **5.776 TB/s**. The candidate's **6.134 TB/s** is the *highest* rate measured anywhere on this GPU. |
| region overlap never examined | nsys over 431 genuine region replays: PDL is on and working, but realizes only **0.192 us** of overlap out of a **7.040 us** producer window, and the reason is a hard occupancy conflict. |

So the candidate is not merely bandwidth-bound — it is already running *faster
than anything else measured on this device*, which is a falsifiable statement
and turned out to hold.

## Bases and environment

| Repository | Commit |
| --- | --- |
| Kernel-Harness | `a7d1f2662b55eca0ecfb98a06ee4011b74ac745d` |
| SGLang | `a68cc538acb98ce02d812f974d3745f7fe78cb47` |
| DeepGEMM (`0.1.4.post1` base `edcf77b2`, BM16 candidate `2afbc0d`) | `257d7141b10e5ce341291e02d002aba42610db1b` |

Audited CPU-only before any GPU work (`environment_audit.json`,
`cuda_initialized=false`): four NVIDIA B200 (sm100, driver 610.43.02),
CUDA 13.2.78, PyTorch 2.11.0+cu130, Triton 3.6.0, CUTLASS `f3fde583` (v4.2.1),
fmt `553ec11e`. All CUDA work ran through `with_hotspot_gpu.sh`; every lease
landed on physical GPU 1 (`GPU-5b9be10b-5bfc-b658-9b31-f7ae8516dc54`).

Note this is a **different** B200 from round-1, which ran entirely on GPU 0.
The four B200s on this host are not interchangeable, so the whole eight-lane
comparison set was kept inside one lease. The region gate failing on a second,
independent device is stronger evidence than a single-device repeat.

Frozen candidate identity re-verified from the JIT'd source and cubin before
timing: symbol `infini_kernel_glm52_moe_w2_decode_bm16_auto`, JIT key
`e8a6deeb7f7a319bbe485bfc6c351cae`, BM/BN/BK 16/128/128, 12 stages, 32 groups,
N6144/K2048, swap-AB, 2-CTA multicast, 148 SMs — `matches_frozen_abi: true`.
PDL survives into the binary (one `ACQBULK`, SM100's lowering of
`cudaGridDependencySynchronize()`; DeepGEMM calls the CUDA intrinsic directly,
not the macro-gated CUTLASS wrapper, so it is not silently compiled out).

## Measured gates

Eight lanes, each 3 independent same-process alternating series x 50 AB/BA
pairs, alternating start order, independently captured graphs, all four
estimators required >= 1.03 in every series. Graph lanes timed with
`SGLANG_GLM52_W2_GRAPH_ONLY=0`, which round-1's GPU contract property D proved
replays a byte-identical graph to production graph-only.

### Graph leaf W2 — passes

| expected-M | series passing | worst estimator |
| ---: | :---: | ---: |
| 4 | 3/3 | 1.07089 |
| 5 | 3/3 | 1.09075 |
| 8 | 3/3 | 1.08701 |
| 9 | 3/3 | 1.08054 |

### Graph containing region (stock W13 -> stock SwiGLU/packed quant -> W2) — fails

| expected-M | series passing | worst estimator |
| ---: | :---: | ---: |
| 4 | 2/3 | 1.02967 |
| 5 | 2/3 | 1.02998 |
| 8 | 2/3 | 1.02789 |
| 9 | 2/3 | 1.02746 |

## Why the region cannot be rescued

nsys, restricted to the 431 back-to-back `W13 -> act -> W2` replays (the trace
also contains warmup/correctness calls of the same kernels with near-empty
masks, an order of magnitude shorter, which would otherwise poison every
median):

| Node | Median | Notes |
| --- | ---: | --- |
| stock W13 | 133.728 us | 805.31 MB weights → **6.022 TB/s** |
| stock SwiGLU + packed quant | 7.040 us | grid **8192** CTAs x 256 threads, 30 regs |
| stock W2 | 73.376 us | |
| candidate W2 | 67.088 us | 411.51 MB → **6.134 TB/s** |
| region device total | 207.376 us | W2 delta **6.288 us** |

The region is a DRAM-streaming pipeline end to end: W2 is only 32% of it, and
both GEMMs already run at the machine's practical streaming rate.

### Mechanism 1 — more DRAM bandwidth: **none available**

The candidate's 6.134 TB/s is the highest rate measured on this GPU: higher than
the stock W13 GEMM beside it in the same graph (6.022 TB/s) and higher than the
best generic streaming read (5.776 TB/s over a 1.6 GB buffer; 4.707 TB/s at the
403 MB working-set size). There is no efficiency gap to recover.

### Mechanism 2 — start the weight stream during the producer: **structurally blocked**

This was the genuinely new route. W2's B operand and B scales are static model
weights that are *not* produced by the preceding SwiGLU/quant kernel, so a TMA
L2 prefetch (`cp.async.bulk.prefetch.tensor...L2.global`) issued before
`cudaGridDependencySynchronize()` would be safe by construction — that
instruction has no destination and no mbarrier, so it cannot corrupt state. The
producer window is 7.040 us during which DRAM moves only ~1.3 MB, i.e. it is
~97% idle. On paper that hides ~40 MB of the 403 MB weight stream, worth ~6.6 us
— far more than the ~3 us needed.

It cannot be collected, because **a CTA must be resident to issue a prefetch**:

- the producer launches **8192 CTAs x 256 threads** (2.1M threads at 30 regs),
  saturating all 148 SMs for its entire duration;
- a W2 CTA requires **230,188 B of dynamic shared memory** — essentially a whole
  SM's shared memory — so it cannot be co-resident with the producer's CTAs, and
  the producer also leaves no register/thread budget.

Measured consequence: W2 starts **0.192 us** before the producer ends — the
drain tail, not an exploitable window. A prefetch placed before the dependency
wait would therefore have 0.192 us to run (~1.2 MB, ~0.2 us of hidden time).
The same 0.288 us tail appears at the W13 -> act boundary, confirming this is
the machine's PDL behaviour when both neighbours saturate it, not a missing
launch attribute.

Round-2 could not fix this within its mandate: the region gate requires the
stock W13 and stock activation/quant nodes to be preserved exactly, so the
producer's launch geometry is not ours to change.

### The arithmetic that closes it

| Quantity | Value |
| --- | ---: |
| candidate bytes moved | 411.506 MB |
| irreducible bytes (weights + B scales + A + 128-row output floor) | 407.634 MB |
| floor duration at the best rate observed on this GPU (6.134 TB/s) | 66.457 us |
| measured candidate | 67.088 us |
| **total remaining headroom in the entire kernel** | **0.631 us** |

Handing the candidate all 0.631 us for free scales every region estimator by
1.00305. All 12 region series then nominally clear 1.03 — but by a **minimum
margin of 0.0006**, while the observed run-to-run spread of the per-series worst
estimator *within a single lane* is up to **0.0067**, eleven times larger. A
candidate sitting exactly at a physically unreachable ceiling would still drop
series run to run. `ceiling_margin_exceeds_noise: false`.

That is the honest closure: the gap is not "one identity away", it is inside the
measurement noise of a ceiling no implementation can reach.

## Why zero identities were built

The only lever with any headroom at all is the epilogue write surplus (4.60 MB
against a 1.573 MB floor = 3.03 MB = 0.50 us of the 0.631 us total). Round-1
already rejected exactly this hypothesis on the same arithmetic, and round-2's
measurements make the bound tighter, not looser. Building it would have consumed
a GPU lease and disk — while free disk was already at/below the plan's 8 GiB
floor — to confirm arithmetic that three independent measurements agree on. The
plan permits this outcome explicitly: "If region still impossible → honest
`no-replacement`."

## Correctness and routing

Every lane ran the runner's full pre-timing, post-timing, fresh-input and W2
edge-mask suites in CUDA graph mode, and every result self-audits as valid
(`self_audit.valid: true` on all 8). Selection stays fail-closed: unsupported
operator, phase, M bucket, expected-M, ABI, recipe, topology or execution mode
declines *before* candidate invocation, and after selection a decline is fatal —
stock is never executed behind a selected candidate. The graph-only eager
decline is a pre-selection decline, not a post-selection fallback.

## Deliverables

Committed in this task's branch (`goal/glm52-hotspot-moe-down-decode-r2`):

- `serving_native/run_moe_w2_r2_region_rescue_lanes.sh` — eight lanes, one lease.
- `serving_native/moe_w2_region_overlap_probe.py` — region composition, achieved
  bandwidth and the PDL overlap budget from an nsys trace (CPU-only).
- `serving_native/summarize_moe_w2_r2_region_rescue.py` — gate reduction plus the
  non-circular physical-ceiling verdict (CPU-only).
- `serving_native/audit_moe_w2_r2_environment.py` — CPU-only environment /
  source / ABI / template-identity audit that refuses to run with CUDA visible.
- `serving_native/test_moe_w2_r2_region_rescue.py` — 10 CPU-only contracts.

Evidence: `environment_audit.json`, `region_overlap_em4.json`,
`dram_ceiling_probe.json`, `campaign_summary.json`, and raw per-lane results
under `cache/moe_down_proj_decode_r2/results/`.

## Enable and fallback policy

The optimized path stays opt-in and exact-descriptor fail-closed. For this
terminal disposition, omit the hotspot environment variables and use stock
SGLang. The candidate is not eligible for external acceptance, and production
default remains `false`.

## Operational note

Free root disk was 8.6 GiB at goal start and 7.4–7.5 GiB at the end, i.e. at or
below the plan's 8 GiB floor. This task's own footprint is ~10 MB of evidence and
results; the filesystem is 99% full from work outside this goal, which was left
untouched. The DeepGEMM submodule checkouts needed to *build* an identity were
initialized offline, then de-initialized once the no-identity decision was made,
restoring that worktree to exactly its as-found state.
