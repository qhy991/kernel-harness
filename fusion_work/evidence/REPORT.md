# `norm_quant_qkv_decode` — terminal report

**Disposition: `no-replacement`, closed by a measured floor — plus a denominator
defect that invalidates plan.md §0's central premise.**

B200 (GPU 0, 148 SMs, 126.5 MiB L2), branch `fusion/glm52-norm_quant_qkv_decode`.
All timings are CUDA-graph replay, CUPTI cold-L2 device span (the same primitive
the harness uses), paired interleaved A/B, ratio formed per index, 3 series x 50
indices, reported as the **worst** of {pooled, order-balanced, AB-median,
BA-median}.

---

## 1. The headline, in one table

| | M=16 | M=32 | gate |
|---|---:|---:|---|
| Harness eager gate (`./run.sh`) | — | — | exit 0, **COMPLETE_WIN**, geomean **1.786x / 1.863x** (two runs), min-conservative 1.579 / 1.664, `calc_diff = 0.0`, 2 won / 0 regressed |
| Graph region **vs harness reference** | **1.102x** | **1.124x** | §2.3 needs 1.15x — **NOT MET** |
| Graph region **vs production-faithful reference** | **1.178x** | **1.184x** | clears 1.15x |
| Measured ceiling for this identity vs harness reference | **1.1404x** | 1.1513x | binding shape is *below* the gate |

The candidate is **bit-exact**: `residual`, `x_fp8` and the packed `x_scale` are
all bitwise identical to the two stock kernels, and the harness comparator
reports `calc_diff = 0.0` at both shapes.

The eager/graph pair (1.786x -> 1.102x) is a textbook instance of the trap
plan.md §1.2 warned about, reproduced here on a *different* mechanism from the
one in the prior evidence: 90% of the eager win is reclaimed host-submission gap.

---

## 2. The region is not three kernels. It is seven.

`evidence/00_region_audit.json`, `07_launch_geometry.json`. M=16, graph replay:

| # | kernel | CTAs | thr | dur (us) | belongs to |
|---|---|---:|---:|---:|---|
| 1 | flashinfer `FusedAddRMSNormKernel` | 8 | 128 | 3.75 | norm |
| 2 | `per_token_group_quant_8bit_v2_kernel` | 48 | 128 | 1.63 | quant |
| 3 | `elementwise_kernel` (RangeFactories = `arange`) | 41 | 64 | 1.28 | **weight scale** |
| 4 | `vectorized_elementwise_kernel<BUnaryFunctor<long>>` (`// 128`) | 3 | 128 | 2.82 | **weight scale** |
| 5 | `vectorized_gather_kernel<16, long>` (row expand) | 2624 | 32 | 2.43 | **weight scale** |
| 6 | `deep_gemm::transpose_and_pack_fp32_into_ue8m0` | 55 | 512 | 2.56 | **weight scale** |
| 7 | `deep_gemm::sm100_fp8_fp4_gemm_1d1d_impl` | 148 | 256 | 13.63 | GEMM |

Kernels 3-6 are **9.09 us** — 31% of the region — spent turning a 21x48 fp32
tensor into a 2624x12 packed int32 one. They are `deep_gemm.fp8_gemm_nt`
deriving the packed UE8M0 MN-major weight-scale layout, **on every call**.

Also measured: per-graph-node replay overhead is **~0** here (graph
`kern_sum` 28.29 us vs `span` 27.58 us — the nodes abut). plan.md §1.3's
"roughly 5 us/node" does not hold on this box; the marginal cost of an added
node is the kernel's own launch cost (~1.4-1.6 us), not a graph tax.

---

## 3. The denominator defect — plan.md §0 is wrong on this task

> plan.md §0: "**`BASELINE_CAVEAT`'s ~1.6x null line DOES NOT APPLY to this
> task.** ... Here the reference *is* production. **Any speedup on this task is a
> speedup over production.**"

That is true of the *activation* path and false of the *weight* path.
SGLang packs the weight scale **once at model load**:

```
fp8.py:618        requant_block_scale_ue8m0_for_deepgemm(...)
fp8_utils.py:1386   -> requant_weight_ue8m0_inplace
fp8_utils.py:1412   -> out_s = transform_scale_ue8m0(out_s, mn=out_w.shape[-2])
fp8_utils.py:1457   -> sf.index_select(-2, arange(mn) // 128)
fp8_utils.py:1458   -> get_mn_major_tma_aligned_packed_ue8m0_tensor(sf)
```

`glm52_ops._build_fusion` hands `fp8_gemm_nt` the *pre-transform* fp32
`w_scale (21,48)`, so kernels 3-6 above run on every timed iteration. Measured
directly (`01_stage_floors.json`), with `fp8_gemm_nt` verified to accept the
packed tensor at `calc_diff = 0.0`:

| | M=16 | M=32 |
|---|---:|---:|
| region, harness reference (7 nodes) | 29.471 us | 30.990 us |
| region, production-faithful (3 nodes) | 20.382 us | 20.960 us |
| **harness reference is slower by** | **1.446x** | **1.479x** |

This is exactly the ~1.6x null line `problem.json`'s `baseline.caveat`
describes. **It does apply here.** Two consequences:

1. Any candidate that collapses kernels 3-6 scores a large "win" having improved
   nothing in production. I did not build one, and no reported number here comes
   from that path.
2. Because those 9.09 us sit in *both* numerator and denominator, they **dilute**
   a genuine fusion win. The same bit-exact kernel is worth **1.178x** on the
   production path and only **1.102x** by the harness's definition. §2.3's gate
   is stated against the harness definition, so the gate is applied to the
   diluted number.

---

## 4. Identity 1 — fused `add_rmsnorm` + FP8 ue8m0 group quant (one kernel)

`fusion_work/cand_fused/fused_norm_quant.cu`. 7 nodes -> 6. Written to reproduce
the stock arithmetic exactly rather than to a tolerance: same fp32 accumulation
of `x = hidden + residual`, same butterfly `shfl_xor` reduction order, same
`rsqrt.approx.ftz.f32`, bf16 round from the fp32 `x` (not from the rounded
residual), `fast_log2_ceil(amax * (1/448))`, quantization with the *rounded*
power-of-two scale, `__nv_cvt_float2_to_fp8x2(SATFINITE, E4M3)`, and the packed
int32 MN-major scale byte. The one divergence is storage: the row lives in
registers instead of the stock kernel's 48 KiB of shared memory.

Identity (`08_artifact_identity.json`):

```
glm52_fused_norm_quant.so  sha256 e5f80cda7102e91258e4b2c52a562e7b6aad5d354fde8665891d7b48a26947cd
SASS                       sha256 f7a3f9194cea2ffcb019e07c2bebc872fc7e70bd46c4fd5cc3034deba8cc3b8d
arch sm_100 · REG 34 · SHARED 1120 B · STACK 0 · LOCAL 0
launch  grid [16,1,1] / [32,1,1] · block [32,24,1] = 768 thr · dsmem 0
SASS    ACQBULK 4 · ENDCOLLECTIVE 15 (= griddepcontrol wait / launch_dependents)
        LDG.E.128 10 · STG.E.128 6 · STG.E.64 1 · MUFU.RSQ 3 · SHFL 49 · BAR.SYNC 6
```

Leaf, graph replay: stock pair **5.824 us** -> fused **3.136 us** (M=16),
6.112 -> 3.296 (M=32). In-region the kernel measures 2.66 / 2.62 us against the
stock pair's 5.38 / 5.44 us.

---

## 5. The floor that closes the gap

Same kernel, same grid, same block, same uint4 access pattern, work removed in
stages (`06_own_kernel_floor.json`). Modes 1-3 are numerically wrong by
construction and unreachable from `run()`.

| arm (M=16) | us | delta | what it adds |
|---|---:|---:|---|
| launch floor (do-nothing kernel) | 1.408 | — | — |
| **MEM** | 2.336 | +0.928 | read hidden+residual, write residual — **mandatory traffic** |
| **RED** | 2.624 | +0.288 | RMS row reduction (2 barriers, 24-warp butterfly) |
| **NORM** | 2.944 | +0.320 | norm-weight read, normed bf16 |
| **FULL** | 3.136 | +0.192 | quantization, amax sub-warp reduce, packed scale |

**The entire norm+quant computation costs 0.800 us.** 74% of the fused kernel is
traffic no correct candidate can avoid, and 60% of *that* is the bare launch.

Region ceilings, paired against the stock region (`03`, `06`):

| ceiling arm | vs harness ref (M=16 / M=32) | vs production |
|---|---:|---:|
| **MEM + GEMM** — attainable ceiling for any 3->2 fusion | **1.1404x** / 1.1513x | 1.2139x / 1.2561x |
| nop + GEMM — unattainable (reads nothing) | 1.1725x / 1.2125x | 1.3220x / 1.3165x |
| GEMM alone — ceiling for a perfect 3->1 fold | 1.2353x / 1.2950x | 1.4548x / 1.4650x |
| **candidate (real, bit-exact)** | **1.102x** / 1.124x | **1.178x** / 1.184x |

At the binding shape M=16 the attainable ceiling is **1.1404x < 1.15x**. A
candidate that did no arithmetic at all would still miss the gate. The residual
headroom in the whole identity is 0.800 us of a 29.2 us region — **2.7%**.
`sum(measured_floors) > ceiling`; per plan.md §3 the search is over.

---

## 6. Identity 2 — PDL: no gain (`04_pdl_probe.json`)

`deep_gemm.get_pdl()` is `False` by default in this build.
`sm100_fp8_fp4_gemm_1d1d` places `cudaGridDependencySynchronize()` *after*
barrier init and TMEM allocation but *before* the TMA load warp, so PDL can
overlap only its prologue, never the weight prefetch.

| | M=16 harness / production | M=32 harness / production |
|---|---:|---:|
| pdl=False | 1.1053x / 1.1883x | 1.1376x / 1.1724x |
| pdl=True | 1.1090x / 1.1830x | 1.1117x / 1.1405x |

Neutral to negative, no consistent sign: PDL speeds *both* arms, so the ratio
does not move. The process global was saved on entry and restored in a
`finally`; the run verified `False -> False`.

The mechanism is also structurally dead: the GEMM launches **grid [148,1,1] with
226 092 B dynamic shared memory**, i.e. one CTA per SM on all 148 SMs. Nothing
can be co-resident with it (memory: "PDL overlap needs CTA residency").

---

## 7. Why the 3->1 fold is not the answer either

The GEMM's 1.2353x/1.2950x ceiling *would* clear the gate, but folding norm+quant
into its prologue is structurally blocked, by measurement:

* The RMS scale is a reduction over the **whole** K=6144 row. It must complete
  before any element can be normalized or quantized.
* The GEMM is a persistent grid of **148 CTAs** with no grid-wide barrier, so
  every CTA would have to recompute that reduction itself.
* That means 148 x (M x K x 2 B x 2 tensors) = **58 MB** of extra reads at M=16,
  against the 16.1 MB weight stream the GEMM issues today — a 3.6x increase in
  the traffic of the kernel that already dominates the region, to save 3.1 us.

The same 226 KB smem figure means there is no room to run a producer alongside
it either. This is the structural reason the "collapse to one kernel" framing
does not reach this region, independent of the denominator question.

---

## 8. Gate-by-gate

| gate | result |
|---|---|
| §2.1 correctness | **PASS** — `calc_diff = 0.0` both shapes, post-timing recheck passes, `(out, residual)` returned, bit-exact on residual / x_fp8 / x_scale |
| §2.2 harness eager, geomean >= 1.25, no regression | **PASS** — geomean 1.786x and 1.863x on two independent runs, 2 won / 0 regressed, exit 0. (The harness flagged `timing_unstable` on both shapes in run 1 and on M=16 in run 2 — another reason the eager gate cannot decide this task.) |
| §2.3 graph containing-region >= 1.15x on binding shape | **FAIL** — 1.102x (M=16). Attainable ceiling for the identity is 1.1404x, so the gate is unreachable, not merely unmet |
| §2.4 two physical GPUs | **not attempted** — this run was constrained to GPU 0 exclusively. Moot given §2.3 |
| §2.5 identity before timing | **PASS** — .so / SASS SHA-256, arch, register and smem usage, launch geometry, and SASS instruction fingerprint recorded before every timed run (§4 above) |
| §2.6 no global-state leak | **PASS** — `deep_gemm.set_pdl` is the only process global touched; saved and restored in a `finally`, verified |

`speedup_vs_production`, stated plainly: **1.178x (M=16) / 1.184x (M=32)** on the
production-faithful region; **1.102x / 1.124x** against the harness reference as
§2.3 defines it.

---

## 9. What the campaign should take from this

1. **The harness's fusion-family denominator is defective and should be fixed.**
   `_build_fusion` should hand `fp8_gemm_nt` the packed int32 UE8M0 weight scale,
   as `deepgemm_w8a8_block_fp8_linear_with_fallback` does after
   `process_weights_after_loading`. Until it is, this task family (a) inflates
   any candidate that touches the weight-scale path by ~1.45x and (b) dilutes
   every genuine activation-side win by the same factor. The sibling tasks
   `norm_quant_qkv_prefill`, `norm_quant_gate_decode`, `norm_quant_gate_prefill`
   are built by the same code path and are presumed to share the defect.
2. **The kernel is worth keeping** even though it fails the gate as written: it
   is bit-exact, it is 1.86x on the norm+quant leaf, and it is 1.18x on the
   production region at both decode shapes. Under a corrected denominator it
   clears 1.15x. It is default-off and lives only in this worktree.
3. **plan.md §1.3's cost model was wrong in both directions.** Per-node graph
   overhead is ~0, not 5 us; but the norm+quant leaf is 5.8 us against a 1.4 us
   launch floor *and* a 2.3 us mandatory-traffic floor, so the "3 -> 2 is worth
   one node, 3 -> 1 is worth two" arithmetic overestimated the prize by ~2x.

---

## Files

| file | what |
|---|---|
| `00_region_audit.json` | 7-kernel enumeration, eager vs graph, first ceiling controls |
| `01_stage_floors.json` | per-stage graph-replay floors; harness-vs-production denominator |
| `02_leaf_floors.json` | fused leaf vs stock pair vs launch floor |
| `03_ceiling_control.json` | zero / nop-floor / candidate region ceilings, both denominators |
| `04_pdl_probe.json` | PDL A/B, both denominators, global restored |
| `05_physical_floor.json` | first (Triton) mandatory-traffic floor |
| `06_own_kernel_floor.json` | **airtight floor** — same kernel, work removed in stages |
| `07_launch_geometry.json` | grid/block/regs/smem for every kernel in both arms |
| `08_artifact_identity.json` | .so / SASS SHA-256, res-usage, SASS instruction fingerprint |
| `harness_gate_v1_fused.json` | full `./run.sh --candidate` output |
| `graph_region_v1_fused.json` | first paired-interleaved region A/B |
