# norm_quant_gate_decode — terminal disposition: `no-replacement` (measured floor)

GLM-5.2 fusion campaign · round 1 · branch `fusion/glm52-norm_quant_gate_decode`
B200 sm_100, GPU 1 (exclusive), 2026-07-31. All numbers below are mine, measured
under the protocol in §2; nothing is inherited from the plan.

---

## 0. Verdict in one paragraph

A bit-exact fused add-RMSNorm + per-token-group FP8(ue8m0) quant kernel
(`nqg_v1`) collapses the region from 7 graph nodes to 6 and wins the harness's
eager gate outright (**COMPLETE_WIN, geomean 1.352x / 1.4065x on two runs, both
shapes `calc_diff = 0.0`**). Under CUDA-graph replay — the mode production decode
actually runs in — the same kernel is worth **1.0678x (M16) / 1.0756x (M32)**
against a **1.15x** gate. It cannot be fixed by a better kernel: the fused node's
entire budget to reach 1.15x is **1.95–2.04 µs**, and an empty extra graph node
(0.80 µs) plus the memory traffic any correct kernel must move (1.18–1.23 µs)
already spends **2.00–2.03 µs** of it, leaving ≈0 µs for the RMS reduction, the
per-group amax, the exponent math and the FP8 conversion — which measure
**+1.55–1.63 µs**. The gap is closed by a measured floor. Disposition:
**`no-replacement`**. Production default unchanged.

---

## 1. The region is not 3 kernels — it is 7 graph nodes

`./run.sh --describe` and plan.md §0 both describe the reference as three stock
kernels. The driver's own node list for the captured region says otherwise
(`evidence/identity.json`, `cuGraphGetNodes` on the captured graph):

| # | grid | block | what it is |
|---|---|---|---|
| 1 | [8,1,1] | [128] | `fused_add_rmsnorm` (flashinfer CuTe; 8 CTAs = M/2 at M=16) |
| 2 | [48,1,1] | [128] | `per_token_group_quant_8bit_v2` |
| 3 | [32,1,1] | [64] | ┐ |
| 4 | [2,1,1] | [128] | │ **fp32 → ue8m0 WEIGHT-scale repack**, run on *every call* |
| 5 | [2048,1,1] | [32] | │ (arange → index math → gather → transpose_and_pack) |
| 6 | [43,1,1] | [512] | ┘ |
| 7 | [148,1,1] | [256] | `deep_gemm::sm100_fp8_fp4_gemm_1d1d_impl` — the GEMM |

Nodes 3–6 exist because `build_inputs` hands `deep_gemm.fp8_gemm_nt` a **float32**
`w_scale` of shape [16,48], so deep_gemm re-derives the packed int32 UE8M0 weight
scale on every single call. SGLang production
(`deepgemm_w8a8_block_fp8_linear_with_fallback`) packs the weight scale **once at
model load** and passes the int32 tensor.

**Measured cost of that artifact** (lane `prod`: identical region, weight scale
pre-packed): the region drops 27.65 → 19.33 µs at M16 and 27.94 → 19.82 µs at
M32, i.e. **1.4164x / 1.3990x**. Roughly **30% of the reference region's device
time is a benchmark artifact that production does not pay.**

> **Correction to plan.md §0.** It states "BASELINE_CAVEAT's ~1.6x null line DOES
> NOT APPLY to this task… the reference *is* production… any speedup on this task
> is a speedup over production." That is true for the activation path (the
> ue8m0 activation quant genuinely is production's) but **false for the weight
> path**. `problem.json`'s own `baseline.caveat` — which plan.md tells you to
> ignore — is the accurate description here. I did **not** exploit this: hoisting
> the pack is "caching across calls" (out of scope, plan.md §3) and recomputing
> it cheaply per call would be optimising the harness, not production. It is
> reported as characterisation only and is **excluded from every promotion claim
> below**.

---

## 2. Measurement protocol (and two instrument defects found)

`tools/graph_region_ab.py`. Per series: four graphs captured in the balanced
order **R, C, C, R**; reference owns {R-first, R-after-C}, candidate owns
{C-after-R, C-first}, drawn round-robin so capture-order warmth cannot favour
either arm. One region capture per graph (= one decoder-layer step). Input
restore and L2 flush happen outside the timed window. Order flips every pair and
each series' start order flips. Four estimators — pooled, AB-median, BA-median,
order-balanced `sqrt(AB·BA)` — reported as the **worst**, over **3 series × 30
pairs**. Every raw sample is persisted in the evidence JSON.

Two defects had to be fixed before any number was trustworthy:

1. **Graph-private memory pools broke the A/A null.** With each capture getting
   its own pool, the tensors the region allocates internally land at different
   addresses per arm; the *stock-vs-stock* null lane read as low as **0.9385x**
   (6% asymmetry) — larger than any margin worth reporting. Sharing one
   `graph_pool_handle()` across all four captures fixed it. Null lane after the
   fix: **0.9873x / 0.9874x** (±1.3%).
2. **CUDA events quantise to ~1.024 µs on this box.** Every event-timed sample
   landed on a multiple of 1024 ns (32.768 / 30.720 / 28.672 / 26.624 µs — exact
   2.048 µs steps), which cannot separate 1.14x from 1.15x and produced spurious
   bimodality. The verdict-bearing lanes were re-measured with a **CUPTI
   device-span** backend (ns resolution, same `max(end)-min(start)` metric the
   harness uses). Event-based results are retained in
   `gate_round2.json` as a cross-check; CUPTI results in `gate_cupti_final.json`
   are primary.

---

## 3. Results — CUDA-graph containing region, worst of 4 estimators, 3 series

| lane | what it is | M16 ref→cand (µs) | M16 | M32 ref→cand (µs) | M32 |
|---|---|---|---|---|---|
| `null` | stock vs stock | 27.584 → 27.648 | 0.9873 | 27.919 → 27.968 | 0.9874 |
| `ceiling` | **norm+quant deleted entirely** | 27.648 → 22.032 | **1.2504** | 27.951 → 22.240 | **1.2532** |
| `floor_empty` | empty extra node + GEMM | 27.744 → 22.848 | 1.2012 | 27.968 → 23.040 | 1.2081 |
| `floor_traffic` | required bytes, no math, 1 CTA/row | 27.808 → 24.496 | 1.1258 | 27.968 → 24.912 | 1.1114 |
| `floor_traffic_split` | required bytes, no math, 3 CTA/row | 27.712 → 24.032 | **1.1427** | 27.904 → 24.272 | **1.1438** |
| **`nqg_v1`** | **bit-exact fused norm+quant** | 27.712 → 25.664 | **1.0678** | 28.016 → 25.824 | **1.0756** |
| `nqg_v2` | `nqg_v1` + PDL | 27.713 → 25.728 | 1.0724 | 27.936 → 25.888 | 1.0748 |
| `stock_pdl` | PDL attribution control | 27.712 → 27.855 | 0.9852 | 27.888 → 27.952 | 0.9920 |
| `prod` | pre-packed w_scale (diagnostic) | 27.648 → 19.328 | 1.4164 | 27.936 → 19.824 | 1.3990 |
| | **GATE** | | **1.15** | | **1.15** |

### 3.1 The floor, in absolute microseconds

```
M=16   stock 27.584 µs      1.15x needs <= 23.986 µs   -> node budget 1.954 µs
       GEMM call alone                22.032 µs   (ceiling; 80% of the region)
       + empty graph node             22.848 µs   node       +0.816
       + required bytes, no math      24.032 µs   traffic    +1.184   = 2.000 µs  ← already over budget
       + reduction/amax/quant math    25.664 µs   math       +1.632            (nqg_v1, bit-exact)
       stock norm+quant (2 kernels)   27.584 µs   stock pair +5.552

M=32   stock 27.919 µs      1.15x needs <= 24.277 µs   -> node budget 2.037 µs
       GEMM call alone                22.240 µs
       + empty graph node             23.040 µs   node       +0.800
       + required bytes, no math      24.272 µs   traffic    +1.232   = 2.032 µs  ← at the line
       + reduction/amax/quant math    25.824 µs   math       +1.552            (nqg_v1, bit-exact)
       stock norm+quant (2 kernels)   27.919 µs   stock pair +5.679
```

`floor_traffic_split` reads `hidden` + `residual` + `norm_weight` and writes
`residual` + `x_fp8` + `x_scale` — exactly the traffic a correct fused kernel
must move — with the row split across 3 CTAs for maximum parallelism, **no row
reduction, no per-group amax, and no correctness**. A correct kernel cannot be
cheaper. It lands at 1.1427 / 1.1438, i.e. at or just under the gate *before
computing anything*, and the arithmetic it omits measures +1.55–1.63 µs.

**Therefore no correct fused norm+quant kernel can reach 1.15x on this region.**
The only design that could — folding norm+quant into the GEMM's own prologue so
the node disappears entirely (worth up to the 1.2504/1.2532 ceiling) — requires
editing `deep_gemm`'s kernel, which is explicitly out of scope (plan.md §3), and
hand-rolling the FP8 GEMM is prohibited by prior measured evidence (0.20–0.25x).

**Honesty about what kind of floor this is.** `floor_traffic_split` is an
*achieved* floor from my own Triton coding, not a proven lower bound — a
hand-written CUDA kernel might move the same bytes somewhat faster. The claim
does not rest on it. The *structural* bound is `floor_empty`: an extra graph node
costs 0.816 µs (M16) / 0.800 µs (M32) no matter what is in it, which leaves
**1.14 µs (M16) / 1.24 µs (M32)** for all traffic plus all arithmetic. `nqg_v1`
spends **2.82 µs / 2.78 µs** there. Clearing the gate therefore requires a kernel
**~2.5x faster than `nqg_v1`** at moving those bytes and computing a full-row
reduction, a per-group amax, the ue8m0 exponent math and the FP8 conversion —
while `nqg_v1`'s node is already 1.53x cheaper than the two stock kernels it
replaces, one of which is flashinfer's hand-tuned CuTe-DSL RMSNorm.

---

## 4. The central trap, demonstrated

| | M16 | M32 |
|---|---|---|
| harness eager `sp_med` (run 2) | 1.428x (WIN) | 1.385x (neutral) |
| harness `geomean_speedup` | **1.352x** (run 1) · **1.4065x** (run 2) | |
| harness terminal state | **COMPLETE_WIN, exit 0**, both runs | |
| **CUDA-graph containing region** | **1.0678x** | **1.0756x** |

Stock region: ~97 µs eager span vs **27.6 µs** graph device span — **~72% of the
eager number is host-submission gap**, matching the plan's 71–75%. The harness
also flagged `timing samples spread 1.97x … sp_cons unreliable` on both runs, and
the geomean moved 1.352 → 1.4065 between two identical runs. **The eager gate is
not evidence here.** This candidate would have been promoted on it.

---

## 5. Identities spent (2 of 3)

**Identity 1 — `nqg_v1`, fused add-RMSNorm + ue8m0 quant** (`variants/nqg_v1_fused_norm_quant.py`).
One Triton kernel replaces nodes 1+2 and never spills the normalized activation
to HBM. **Bit-exact**: `residual`, `x_fp8` and `x_scale` are byte-identical to
the stock pair at both shapes (0/98304 and 0/196608 mismatched FP8 bytes, 0/192
and 0/384 mismatched scale words), so `calc_diff = 0.0` exactly. Result: node
cost 3.63 µs vs the stock pair's 5.55 µs — a real 1.53x on the fused portion,
but only 1.068x on the region, because the GEMM call is 80% of it.

*Sub-finding worth keeping:* flashinfer's `fused_add_rmsnorm` normalises the
**unrounded fp32** `residual+hidden`, not the bf16-rounded residual it stores.
Using the rounded value moves 19561/98304 output elements and fails the
`calc_diff <= 5e-6` gate at 6.4e-5. Established empirically
(`tools/probe_rmsnorm_formula.py`) and confirmed against the CuTe-DSL source.

**Identity 2 — `nqg_v2`, PDL overlap** (`variants/nqg_v2_pdl.py`).
`deep_gemm.get_pdl()` is **False** by default in this environment, so programmatic
dependent launch looked like free headroom: the producer uses 16–32 of 148 SMs,
so the GEMM's 148 CTAs could be resident and prefetching the 12.6 MB weight
stream during it. **Refuted.** `stock_pdl` (attribution control, PDL on, nothing
else changed) measures 0.9852 / 0.9920 — slightly negative — and `nqg_v2`
(1.0724 / 1.0748) is inside noise of `nqg_v1` (1.0678 / 1.0756). deep_gemm's
`gdc_wait` is evidently placed before its weight prefetch, so there is nothing to
overlap. The `deep_gemm.set_pdl` global is saved and restored in a `finally`.

**Identity 3 — not spent.** The floor in §3.1 closes the gap, and plan.md §3 says
to stop there. The one remaining lever with enough headroom is the weight-scale
repack artifact (§1), which is out of scope and would not be a production win.

---

## 6. Gate-by-gate

| plan.md §2 gate | status |
|---|---|
| 1. Correctness, `(out, residual)`, post-timing recheck | **PASS** — exit 0, `calc_diff = 0.0` both shapes, bit-exact |
| 2. Harness eager gate ≥ 1.25 geomean, no regression | **PASS** — 1.352x / 1.4065x, 0 regressed *(but see §4: not evidence)* |
| 3. **CUDA-graph containing region ≥ 1.15x** | **FAIL** — 1.0678x / 1.0756x, worst of 4 estimators × 3 series |
| 4. Two physical GPUs | **N/A** — nothing cleared gate 3; the goal also restricted this run to GPU 1 |
| 5. Identity before timing | **PASS** — `evidence/identity.json`: source SHA-256, per-kernel cubin/PTX SHA-256, launch geometry, driver node lists |
| 6. No global-state leak | **PASS** — `deep_gemm.set_pdl` saved/restored in `finally`; only `nqg_v2` touches it |

---

## 7. Corrections to the plan's stated premises

1. **"per-graph-node replay overhead ~5 µs/node"** (plan.md §1.3) — **wrong by
   ~6x**. Measured directly (`floor_empty` minus `ceiling`): an extra empty
   kernel node costs **0.80–0.82 µs**. The plan's derived conclusion — "collapsing
   3 nodes → 2 is worth roughly one node" (~5 µs) — inflates the available prize
   by more than the entire gate margin. What costs here is the *work in the
   kernel*, not the node.
2. **"the reference IS production"** (plan.md §0) — **false for the weight-scale
   path**; see §1. Worth 1.40–1.42x, ~30% of the region.
3. **Stock region under graph replay "~26.73 µs, identical at M16 and M32"**
   (plan.md §1.1) — I measure the *full* region at 27.58/27.92 µs (CUPTI device
   span) and 32.7 µs (event, incl. graph launch). The plan's 26.73 µs coincides
   almost exactly with my `ceiling` lane (the GEMM call alone, 26.62–26.80 µs by
   the event timer), which suggests the plan's figure measured the GEMM call
   rather than the region.

---

## 8. Artifacts

| path | what |
|---|---|
| `tools/graph_region_ab.py` | reusable paired-interleaved R,C,C,R graph A/B harness + 4 estimators + driver node introspection + CUPTI backend |
| `tools/run_gate.py` | lane driver (null / ceiling / floors / candidates / attribution) |
| `tools/floor_kernels.py` | empty-node and traffic-only floor probes |
| `tools/recon_region.py` | eager per-kernel breakdown + node-deletion controls |
| `tools/probe_rmsnorm_formula.py` | identifies the exact flashinfer RMSNorm expression |
| `tools/check_fused.py` | bit-exactness check vs the stock pair |
| `tools/record_identity.py` | gate-5 identity capture |
| `variants/nqg_v1_fused_norm_quant.py` | identity 1 (bit-exact; **negative result**, kept) |
| `variants/nqg_v2_pdl.py` | identity 2 (PDL; **negative result**, kept) |
| `evidence/gate_cupti_final.json` | primary dataset, all lanes, raw samples |
| `evidence/gate_round2.json` | event-timer cross-check |
| `evidence/recon_region.json`, `identity.json`, `harness_eager_*` | supporting |

Namespace: every symbol is prefixed `nqg_` / `_nqg_`, disjoint from the
`norm_quant_qkv` track.

**`candidate.py` is left as the stock reference.** Nothing is promoted.

---

## 9. What would have to change for this region to be winnable

- **Fold norm+quant into deep_gemm's GEMM prologue** (removes the node entirely;
  headroom up to 1.25x). Needs an upstream deep_gemm change — out of scope here,
  but this is the only design with enough room, and the ceiling lane says exactly
  how much it is worth.
- **Fix the benchmark's weight-scale path** so the region measures production
  (pre-packed int32 UE8M0 `w_scale`). That removes 4 of 7 nodes and ~30% of the
  region's device time. It does not by itself create a win — with the artifact
  removed the fused node is a larger share of a smaller region, so `nqg_v1` would
  be worth roughly **1.11x** (derived, M16: 19.328 / (19.328 − 5.552 + 3.632)),
  still short of 1.15x — but it would make this task measure the thing it claims
  to measure, and it would move the ceiling from 1.25x to ~1.40x.
