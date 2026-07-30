# W13 decode round-2 "up" track — machine-limit audit and predeclared hypotheses

Task `moe_up_proj_decode_r2`. Production has **no separate up GEMM**: `moe_up_proj`
and `moe_gate_proj` both map to the one fused W13 masked grouped GEMM
(E32, slab 1024, K6144, N4096, packed int32 UE8M0, expected-M 4/5/8/9).
This track must find an **alternate** ≤2 identities to the `moe_gate_proj_decode_r2`
track, which owns "region headroom / schedule". This track owns the
**N-half / epilogue / SF path** family.

Every hypothesis below was written down **before** any DeepGEMM source change,
and each is closed or opened by a measurement, not by opinion.

## Inherited state

| Round | Disposition | Identity |
|---|---|---|
| v2 Task 24 (BM32) | `no-replacement` | `(32,128,128,11,2)`, region-graph BA estimator 1.028125 |
| hotspot `moe_w13_decode` (BM16) | **external-acceptance-candidate**, default off | `(16,128,128,12,2)` two-SM |
| hotspot `moe_w13_ptx_r2` | `no-replacement` | SF-relay bypass built and rejected (synccheck missing-wait) |

Closed by prior rounds and **not reopened here**: epilogue/TMEM store reduction
(H1, writes are 0.85% of traffic and the store path is at its instruction floor),
mbarrier arrival-count reduction (H2c, already one warp-aggregate SASS
instruction), terminal cluster-sync refactor (H2a, 3 `UCGABAR` pairs per launch),
SF-relay bypass (H2b, load-bearing cross-CTA handshake), BM32 rescue (H3),
1-SM vs 2-SM (settled twice), CLC rewrite, separate gate/up projection.

Round 2's forward-looking note named the only untried directions as **BLOCK_K
above 128**, weight reuse across more than one m-block per expert, or a fusion
that avoids re-reading the weights. The second and third leave the frozen ABI.
The first is tested and closed below.

## What is actually left, quantified

Round 2's NCU capture of the standing candidate (expected-M 4, `masked_m`=4 on
all 32 experts, PDL on, 148 SMs):

| | BM16 two-SM survivor |
|---|---:|
| `gpu__time_duration.sum` | 126.656 us |
| `dram__bytes_read.sum` | 815,190,016 B |
| `dram__bytes_write.sum` | 6,996,992 B |
| DRAM read % of peak sustained | 83.918% |
| `sm__pipe_tensor_cycles_active` | 4.573% of peak |

Read traffic is at the irreducible floor, and more tightly than round 2 stated.
The true minimum is not just the weights:

```
weights   32 * 4096 * 6144            = 805,306,368 B
B scales  32 * 4096 * 12 * 4          =   6,291,456 B
A         32 *   16 * 6144            =   3,145,728 B
A scales  32 *   16 * 12 * 4          =      24,576 B
                                total = 814,768,128 B   (measured 815,190,016)
```

The kernel reads **0.05%** more than the theoretical minimum. Bytes are done.
Compute is irrelevant at 4.6% of tensor-pipe peak. Therefore the **only**
remaining leaf lever is *achieved DRAM bandwidth*, and the whole question is
what that number can be for this operator's own address stream.

## Probes (this task, this host, `with_hotspot_gpu.sh` leases)

Three standalone probes reproduce the operator's exact DRAM address stream —
148 persistent CTAs, tile index `iter*148 + blockIdx.x`, each tile a 128-row
band of one expert's `[4096, 6144]` FP8 weight matrix walked in contiguous
chunks per row — and read the full 805,306,368 B. Theoretical peak from the
device's own memory clock and 7680-bit bus is **7.6723 TB/s**, which matches the
peak NCU's `pct_of_peak_sustained` is normalised against (6.436 / 0.83918 =
7.669 TB/s). Sources: `dram_ceiling_probe.cu`, `dram_burst_sweep.cu`,
`dram_rw_turnaround.cu`, `dram_l2_policy.cu`.

### U-H1 — "a larger DRAM burst per weight row would raise bandwidth". **CLOSED, no identity spent.**

First pass looked promising: the same tile stream read in 256-byte runs hit
6.747 TB/s (87.94%) against 6.443 TB/s (83.98%) for the 128-byte runs the TMA
emits today — a 1.047x that would have been exactly the needed size. That
comparison was confounded: at a fixed source unroll, the 256-byte variant also
had twice the loads in flight.

`dram_burst_sweep.cu` crosses chunk size against unroll so that
*outstanding loads per thread* is matched (`burst_sweep.json`):

| outstanding | 128 B | 256 B | 512 B |
|---:|---:|---:|---:|
| 16 | 82.998% | 83.740% | 84.126% |
| 32 | 87.422% | **88.079%** | 87.703% |
| 64 | **88.103%** | 88.009% | 87.985% |
| 128 | 87.329% | 87.961% | 86.959% |

At matched memory-level parallelism the burst granularity is worth **≤1 point,
and at 64 outstanding the 128-byte stream is the fastest of the three**. The
entire first-pass effect was MLP, not burst size. Memory-level parallelism
saturates at 32 outstanding and is flat to 128.

This closes **BLOCK_K above 128** — round 2's own suggested direction — by
measurement, before touching the kernel. It also independently agrees with the
architectural constraint: a swizzled TMA tile descriptor may not have an inner
box larger than the swizzle size, so `BLOCK_K=256` under the required 128 B
swizzle would have had to be split into two 128 B TMA sub-copies and could not
have produced a 256 B DRAM burst in the first place.

### The ceiling, and where the standing candidate sits

With MLP saturated, the operator's own read address stream sustains
**88.15% of peak (6.763 TB/s, 119.07 us for 805 MB)**. The kernel achieves
83.918%. That is a **4.2-point, 1.050x** gap — precisely the leaf improvement a
region gate of 1.03 would require. So the gap had to be explained before this
track could honestly claim the operator was closed.

### U-H2 — "the residual gap is read/write turnaround from the mandatory epilogue". **CONFIRMED.**

`dram_rw_turnaround.cu` adds the operator's own store stream to the identical
read probe: per tile, 16 token rows × 128 BF16 columns = 16 segments of 256 B at
8192 B stride in `D[32,1024,4096]`, i.e. 4,194,304 B total (`rw_turnaround.json`):

| outstanding | read only | + epilogue stores |
|---:|---:|---:|
| 16 | 83.505% | 80.870% |
| 32 | 87.891% | **83.932%** |
| 64 | 88.151% | 83.740% |
| 128 | 87.726% | 83.420% |

**The read+write probe lands at 83.932%. The real kernel measures 83.918%.**
The probe reproduces the operator's achieved bandwidth to within 0.014
percentage points, from first principles, with no DeepGEMM code involved.

So the accounting is complete and closed:

```
88.15%  what this address stream can sustain, read-only, MLP saturated
-4.22   HBM read/write turnaround from the operator's own 4.19 MB output
83.93%  what the probe achieves
83.92%  what the standing BM16 two-SM candidate achieves
```

The standing candidate is **at the machine limit for its own traffic**. There is
no pipeline-depth, tile-order, burst-size or scheduling deficit left to
recover — the entire residual is the cost of writing the result.

Note the disproportion: 4.19 MB of stores are 0.52% of traffic but cost 5.63 us
of 125.06 us (4.7%). That is characteristic HBM turnaround, not byte count, and
it is why round 2's "writes are only 0.85% of traffic" argument understated the
epilogue's true cost while still reaching the right conclusion.

### U-H3 — "L2 cache policy can decouple the write stream from the read stream". Open; the one identity this track will spend.

The turnaround cost is not obviously irreducible. The 805 MB weight stream has
**zero reuse**, while the epilogue's 4.19 MB of dirty `D` lines would comfortably
fit in B200's L2. If the streaming reads evict `D` immediately, those stores
drain to DRAM finely interleaved with the read stream instead of in bursts.
Marking the zero-reuse read stream `evict_first` (and/or the store stream
`evict_last`) should let `D` age out in larger, less frequent write bursts and
recover part of the 5.63 us.

This is directly implementable in the real kernel with **no ABI, output-byte,
graph-topology or extra-kernel change**: both `cp.async.bulk.tensor` loads and
stores accept an `.L2::cache_hint` policy operand, so the change is confined to
the named W13 entry's TMA descriptors/instructions.

`dram_l2_policy.cu` decides it before any DeepGEMM edit, with `evict_last` on
the loads as a directional control (it should be *worse* if the mechanism is
real). ptxas on sm_100 accepts `.L2::evict_*` only on 32-byte accesses, so every
arm uses the identical `.v8.b32` instruction shape and differs only in the
modifier.

**CONFIRMED** (`l2_policy.json`, physical B200
`GPU-30b619de-87f2-1862-0d07-a595da8fe417` — the same GPU every prior W13 round
measured on). Every arm is the same `.v8.b32` instruction shape at 32
outstanding loads per thread; only the eviction-priority modifier differs:

| arm | us | % peak | vs baseline |
|---|---:|---:|---:|
| read-only ceiling (u16) | 118.752 | 88.388 | 1.05066 |
| baseline read+write | 124.768 | 84.126 | 1.00000 |
| load `evict_first` | 125.184 | 83.847 | 0.99668 |
| load `evict_last` (directional control) | 125.632 | 83.548 | 0.99312 |
| **store `evict_last`** | **120.960** | **86.775** | **1.03148** |
| **load `evict_first` + store `evict_last`** | **120.896** | **86.821** | **1.03203** |
| load `evict_last` + store `evict_last` | 126.176 | 83.187 | 0.98884 |
| store `evict_first` | 123.744 | 84.822 | 1.00828 |

Tagging only the store stream `evict_last` recovers **1.0315x**, closing 3.81 us
of the 6.02 us turnaround penalty (63%). The directional control behaves as the
mechanism predicts: `evict_last` on the *loads*, which should keep the
zero-reuse weight stream resident and evict `D` harder, is *worse* (0.9931x),
and `evict_first` on the *stores* is nearly neutral (1.0083x). Adding
`evict_first` on the loads contributes only a further 0.05%, and the real
kernel's activation tile genuinely is reused across n-blocks, so the identity
applies the hint to the **store only**.

### The identity, and an honest prediction before measuring it

Built as `w13_config` element 6 = 1, symbol suffix `_l2ep`, DeepGEMM commit
`080bf93`. The delta is one qualifier and one operand on the bulk-tensor store
the epilogue already issues.

Predicted at the leaf: the probe's write stream is 4.19 MB, while NCU measured
the real kernel writing 7.00 MB, so the real turnaround penalty — and the
recoverable part — may be up to ~1.67x larger. That brackets the leaf gain
between roughly 1.03x and 1.05x.

Predicted at the region: the region is 218.8 us of device critical span of
which W13 is 139.2 us, so a leaf gain of `x` yields a region gain of about
`1 + 0.636*(x-1)`. A 1.032x leaf gives ~1.020x region; a 1.054x leaf gives
~1.034x region. **The region gate is therefore the binding one, and on the
probe's own number this identity is expected to fail it.** It is built and
measured anyway because the 4.19 vs 7.00 MB gap makes the real kernel's
response genuinely uncertain in both directions, and because the change is
cheap, bit-exact and ABI-preserving.

### Measured outcome: the probe effect does not transfer. **U-H3 rejected.**

`serving_native/evidence/hotspot_moe_up_proj_decode_r2/l2ep_leaf_screen.json`,
physical B200 `GPU-30b619de-87f2-1862-0d07-a595da8fe417`, three independent
same-process 50-pair alternating series per expected-M, all four estimators:

| expected-M | control p50 (us) | l2ep p50 (us) | best weakest estimator | worst |
|---:|---:|---:|---:|---:|
| 4 | 138.1–138.9 | 138.3–139.1 | 0.99859 | 0.98516 |
| 5 | 139.7–141.6 | 140.0–140.8 | **1.00115** | 0.99615 |
| 8 | 138.0–141.6 | 138.8–141.3 | 0.98775 | 0.98464 |
| 9 | 137.2–137.6 | 137.6 | 0.99670 | 0.99254 |

Best weakest-estimator across all twelve series is **1.00115**; the identity is
flat to slightly negative on the real kernel, against a predicted 1.03–1.05.
**The prediction above was wrong on the optimistic side.** It is left in place
rather than edited, with the measured outcome recorded beside it.

The most likely mechanism gap, stated as inference and not measurement: the
probe's epilogue is a plain `st.global` issued by the same warps that issue the
loads, so its lines enter L2 through the LSU write path where eviction priority
is decisive. The real kernel's epilogue is a `cp.async.bulk.tensor` bulk store
issued by the TMA unit (`UTMASTG.2D`), which already bypasses L1 and drains
through the bulk-copy path with its own write-combining, so an L2
eviction-priority hint on those lines does not control when they reach DRAM.
That the kernel writes 7.00 MB where the probe writes 4.19 MB is consistent
with the two paths behaving differently.

The delta really was emitted and nothing else moved. `l2ep_identity_gate.json`
records eight distinct compiled kernels; for expected-M 4 the control and the
candidate share 16 `UTCQMMA.2CTA`, 4 `LDTM`, 10 `UTMALDG` and 2 `UTMASTG.2D` —
the round-1 BM16 two-SM signature — and the only difference anywhere in the
kernel is the store's added cache-policy operand:

```
control  UTMASTG.2D [UR8], [UR12]
l2ep     UTMASTG.2D [UR8], [UR12], desc[UR14]
```

Correctness is bit-exact: zero mismatched elements on every written row at all
four expected-M points. The full-slab counts of 132,120,576 are exactly the
never-written rows, which hold the NaN poison in both arms.

## Measurement hygiene

Every CUDA command ran through `with_hotspot_gpu.sh`; a complete sweep is one
process inside one lease so all rows in a table share one physical GPU. The
probes are read/write bandwidth instruments only: they are never a timing
denominator, never a candidate, and no probe number is reported as an operator
speedup. Physical GPU and clocks are recorded with each run.
