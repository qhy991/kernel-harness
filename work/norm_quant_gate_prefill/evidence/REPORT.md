# norm_quant_gate / prefill — round 1 disposition

**`external-acceptance-candidate`** · branch `fusion/glm52-norm_quant_gate_prefill` ·
B200 GPU 3 · 2026-07-31

One bit-exact fused CUDA kernel replaces the region's first two stock kernels and
clears the CUDA-graph containing-region gate on **every** shape. The only unmet gate
is §2.4 (two physical GPUs), which the lease for this run forbids — see §6.

| gate | requirement | result |
|---|---|---|
| §2.1 correctness | `run.sh` exit 0/1, `correct: true`, post-timing recheck | **PASS** — exit 0, `calc_diff = 0.00e+00` on all 3 shapes |
| §2.2 harness eager | `geomean_speedup >= 1.12`, no regressed shape | **PASS** — 1.755x, 3/3 WIN, 0 regress (but see §5: this gate is not trustworthy) |
| §2.3 graph region | `>= 1.08x` on the binding shape, paired interleaved, >=3 series, worst-of-four | **PASS** — **1.0992x** at the binding shape M=1024 |
| §2.4 two physical GPUs | reproduce on a second B200 | **NOT PERFORMED** — lease restricts this run to GPU 3 |
| §2.5 identity | cubin/PTX/SASS hashes + launch geometry before timing | **PASS** — `identity_gate_v1_fusednq.json` |
| §2.6 no global-state leak | save/restore any process-global touched | **PASS** — vacuous; the candidate touches none (§6) |

---

## 1. The candidate

`work/norm_quant_gate_prefill/variants/gate_v1_fusednq/` — `candidate.py` +
`fused_norm_quant.cu`. Reproduce with:

```
cd testbench/tasks/glm52/norm_quant_gate_prefill
CUDA_VISIBLE_DEVICES=3 ./run.sh --candidate <repo>/work/norm_quant_gate_prefill/variants/gate_v1_fusednq
```

One CUDA kernel replaces `sgl_kernel.fused_add_rmsnorm` +
`sglang_per_token_group_quant_fp8(ue8m0)`, then hands the *same*
`(x_fp8, packed-UE8M0 x_scale)` pair to the *same* `deep_gemm.fp8_gemm_nt` the
reference calls. No FP8 GEMM is hand-rolled; nothing is cached across calls.

The mechanism is HBM traffic, not launch count: the stock pair spills the
normalized `[M,K]` bf16 activation and reads it straight back, but nothing outside
the region consumes it — the contract gates only `(out, residual)`. Fusing removes
`4*M*K` bytes (100.7 MB at M=4096) and one graph node.

## 2. Graph containing-region gate — the promotion gate

Both arms captured into **one shared graph pool** over **one shared input set**;
cold-L2 flush before every replay; paired interleaved A/B with the ratio formed per
index; 4 series alternating AB/BA order; statistic reported is the **worst** of
{pooled, order-balanced, AB-median, BA-median}.

| M | stock us | candidate us | pooled | order-bal | AB | BA | **worst** |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1024 | 45.06 | 40.96 | 1.1000 | 1.1000 | 1.1001 | 1.1000 | **1.1000** |
| 2048 | 61.44 | 55.33 | 1.1109 | 1.1109 | 1.1105 | 1.1113 | **1.1105** |
| 4096 | 96.29 | 83.97 | 1.1464 | 1.1464 | 1.1464 | 1.1463 | **1.1463** |

Independent repeat, fresh process, 6 series x 20 iters:
**1.0992 / 1.1105 / 1.1466** — agreement better than 0.1%.

**Null control (stock vs stock, identical code path through the identical rig):**
0.9993–1.0007x on the first run, 1.0000x on the re-check. The measured effect is
~140x the null band.

**Arm-position bias.** A sibling track on this harness recorded a ~1% arm-position
bias in paired graph A/B (stock-vs-stock nulls of 1.010–1.012). This rig does not
show it: the null here is 0.9993–1.0007 / 1.0000 on the *same* arm structure and the
same shared pool, and the reported statistic already takes the minimum over the
AB-ordered and BA-ordered medians, which is the conservative reading under such a
bias. Even if that track's worst observed bias (1.2%) were present and entirely
adverse, the binding shape would be 1.0992/1.012 = **1.086**, still above the 1.08
gate. The margin at M=1024 is genuine but it is not large — that shape is the one to
re-check first on a second GPU.

`graph_null_stock_vs_stock.json`, `graph_null_recheck.json`,
`graph_gate_v1_fusednq.json`, `graph_gate_v1_fusednq_repeat.json`.

## 3. Where the time goes (per-kernel, under graph replay)

| | M=1024 | M=2048 | M=4096 |
|---|---:|---:|---:|
| stock: norm | 11.90 | 19.58 | 33.81 |
| stock: quant | 4.80 | 7.86 | 14.44 |
| **candidate: fused norm+quant** | **11.41** | **20.38** | **35.16** |
| GEMM (both arms) | 15.6–15.9 | 21.7–22.3 | 35.4–35.9 |
| weight-scale repack, 4 nodes (both arms) | 8.4–9.1 | 8.4–9.0 | 8.5–9.2 |
| graph nodes | 7 -> 6 | 7 -> 6 | 7 -> 6 |

Leaf-only (profiler device time, cold L2): stock pair 16.82 / 27.70 / 48.75 us
-> fused **11.94 / 20.86 / 35.00** us = **1.41x / 1.33x / 1.39x**.

## 4. Bit-exactness — mandatory here, not a nicety

The harness gates elementwise on `abs_err < abs_tol OR rel_err < rel_tol`. A single
flipped fp8 code perturbs all 2048 outputs of its row, and the near-zero ones among
those fail *both* tolerances. Measured: an earlier build differing in **4 fp8 bytes
out of 6,291,456** was rejected with 147 failing elements at M=1024 (worst
`rel = 1.184`) even though its `calc_diff` was 4.75e-09, three orders inside the
5e-06 tolerance. **Tolerance-based agreement is not available on this task.**

The shipped kernel reproduces the stock pair byte-for-byte on `residual`, `x_fp8`
and the packed `x_scale`, at all three shapes (`bitexact_gate_v1_fusednq.json`),
and the harness independently reports `calc_diff = 0.00e+00`.

Getting there required identifying the reference reduction, which is **not** what
the obvious source reading suggests — see §7.

## 5. Honest accounting of the denominator

**The eager gate is not a promotion signal, and this run demonstrates why.** The
*same* reference, same harness, same GPU, measured **151.60 us** at M=1024 in the
null run and **96.25 us** in the candidate run — a 1.57x swing in the denominator
alone. The candidate's headline eager number (1.755x geomean; 2.235x at M=1024) is
mostly reclaimed host-submission gap. The graph numbers in §2 are the real ones.
This is direct in-run confirmation of plan §1.2.

**The region is 7 graph nodes, not 3.** Four of them are `deep_gemm`'s per-call
f32 -> packed-UE8M0 repack of the **weight** scale, a fixed **8.4–9.2 us**
independent of M (18.8% of the whole region at M=1024). Production hoists this to
load time; the harness reference re-derives it every call. It is present
identically in both arms, so it *dilutes* rather than inflates the result. Removing
that common fixed cost from both sides gives a production-like estimate of
**1.127x / 1.129x / 1.163x** — i.e. the reported 1.100x is **conservative**.

I did not remove it, and it is not removable within scope: `fp8_gemm_nt` rejects a
pre-packed `b_sf` (`sf.size(-2) == ceil_div(mn, gran_mn)` assertion, measured), and
both mn-major f32 spellings still trigger the repack and are *slower*
(26.3 us vs 24.7 us). Eliminating it needs a change inside the installed package,
which plan §3 puts out of scope. It is also a denominator artifact rather than a
production win, so spending identity budget on it would have bought a larger number
and no engineering value.

## 6. Gates not met, stated plainly

* **§2.4 two physical GPUs — not performed.** The run instruction for this goal is
  "You own GPU 3 exclusively via CUDA_VISIBLE_DEVICES; do not touch other GPUs".
  GPUs 0–2 were idle but out of bounds, so cross-device reproduction was not
  attempted. In its place: an independent repeat in a fresh process on GPU 3 agrees
  to <0.1%, and the null control is 1.0000x. **This is the single gate that caps
  the disposition at `external-acceptance-candidate` rather than `production-win`,
  and it is cheap to close** — re-run `graph_region_bench.py` on a second B200.
* **§2.6** is vacuous rather than satisfied by construction: the candidate reads no
  `deep_gemm` process-global and calls neither `set_pdl` nor `set_num_sms`, so
  there is nothing to save or restore. It allocates its quant outputs fresh inside
  `run()` on every call and caches nothing.

## 7. Reusable findings

1. **`sgl_kernel.fused_add_rmsnorm` does not run flashinfer's C++ `norm.cuh`
   kernel.** It forwards to `flashinfer.norm.fused_add_rmsnorm`, and with
   `FLASHINFER_USE_CUDA_NORM` unset (the default) that lands on the **CuTe-DSL**
   `FusedAddRMSNormKernel`, whose thread/value layout and reduction shape are
   entirely different. Reading `norm.cuh` and matching it exactly gets you a kernel
   that is wrong in ~1 row in 15.
2. **The CuTe-DSL reduction for H=6144 / bf16 / sm100**, recovered and confirmed
   915/915 on informative rows against 26 candidate spellings
   (`tests/search_tree.py`, `tests/solve_rms.py`):
   * cluster_n=1, threads_per_row=64, num_threads=128, rows_per_block=2,
     vec_size=8, num_vec_blocks=12; TV layout `((64,2),(8,12)):((16,1),(2,1024))`
     -> thread `tid` owns row `tid/64`, columns `(tid%64)*8 + j + 512*b`
   * per-thread accumulation is **sequential over flat order `v = j + 8*b`** and
     **contracted to FMA**. The same order *without* the contraction scores 912/915
     and leaves a wrong fp8 byte at M=4096; a pairwise tree scores 868/915.
   * then a warp butterfly with **ascending** offsets 1,2,4,8,16 (flashinfer's C++
     kernel goes 16..1 — a different sum), then lane0-per-warp -> smem ->
     a second 32-wide butterfly, which yields exactly `a + b`.
   * `mean = sum_sq / 6144.0f` (IEEE div.rn); `rstd = rsqrt.approx.ftz.f32(mean+eps)`;
     `y = (h * rstd) * (weight_bias + w)` rounded to bf16, from the **unrounded fp32**
     `h`, not the bf16 residual just stored.
   The method that found it is more reusable than the answer: solve the reference's
   own `rstd` out of its bf16 output, then score candidate spellings only on rows
   where they disagree.
3. **Register pressure, not launch count, was the binding constraint** on the fused
   kernel. Carrying `h` as 96 fp32 registers costs 128–148 registers, and the
   variant that stages through smem with `cp.async` instead (32 registers) is
   *faster at M=1024 and slower everywhere else*. Measured leaf, both bit-exact:

   | config | M=1024 | M=2048 | M=4096 |
   |---|---:|---:|---:|
   | registers, 2 rows/blk (**shipped**) | **11.94** | **20.86** | **35.00** |
   | registers, 1 row/blk | 13.85 | 22.03 | 36.78 |
   | registers, 4 rows/blk | 14.86 | 26.64 | 47.02 |
   | cp.async smem, 1 row/blk | 13.32 | 25.10 | 40.17 |
   | cp.async smem, 2 rows/blk | 13.50 | 24.86 | 41.02 |

4. **Remaining headroom is small.** An independently written streaming kernel with
   the *same* footprint and access shape but no reduction, no barrier and no second
   pass (`tests/bw_probe.py`) runs in 13.32 / 18.53 / 31.49 us. The shipped kernel
   **beats it at M=1024** (11.94) and is within 13% / 11% at M=2048 / M=4096 — so
   that probe is a reference point, not a proven floor, and the leaf is close to
   what this address stream sustains. With the GEMM frozen (plan §3) and the
   weight-scale repack out of scope (§5), the addressable remainder at the binding
   shape is ~1.5 us of leaf, i.e. at most ~1.14x region rather than 1.10x.

## 8. Files

| file | what |
|---|---|
| `graph_null_stock_vs_stock.json`, `graph_null_recheck.json` | null controls |
| `graph_gate_v1_fusednq.json`, `graph_gate_v1_fusednq_repeat.json` | the promotion gate + repeat |
| `graph_breakdown_stock.json`, `graph_breakdown_gate_v1_fusednq.json` | per-kernel, per-node |
| `bitexact_gate_v1_fusednq.json` | byte-level agreement on residual / x_fp8 / x_scale |
| `identity_gate_v1_fusednq.json` | source / .so / SASS / PTX SHA-256, launch geometry, per-instantiation registers |
| `bw_probe.json` | independent same-footprint streaming reference |
| `harness_gate_v1_fusednq.log`, `null_stock_run.log` | harness runs |
