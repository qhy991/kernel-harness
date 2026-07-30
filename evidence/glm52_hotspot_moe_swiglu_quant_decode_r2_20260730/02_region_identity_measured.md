# Region identity #1: valid-CTA launch packing with stock PDL placement

Measured on leased B200s through `with_hotspot_gpu.sh`
(`GPU-5b9be10b…`, `GPU-df8b1d78…`, final matrix on one lease).

## What was built

The plan's bounded hypothesis (1) is *region-tax reduction: launch/grid/epilogue
packing so act+quant overlaps or shrinks the gap*. Both halves are implemented in
one identity:

**Launch packing.** Stock launches
`silu_mul_quant_varlen_kernel<1,1,0,1,0>` over the padded expert slab —
`grid = num_tokens * topk = 8192` CTAs, of which only `M * topk` (128 at M16,
256 at M32) own a live row. The other ~98% each load `masked_m`, run a
two-`__syncthreads` scan, and return. The candidate launches the host-known
routed row count.

**Overlap.** The candidate keeps stock's PDL structure exactly: the `masked_m`
scan and all pointer math run before `gdc_wait()` (that metadata comes from the
DeepEP dispatcher, not from W13, so reading it early is safe), and
`gdc_launch_dependents()` fires before the FP8 and packed-scale stores.

Delivered as a fourth SGLang API-v1 `infini_kernel` hotspot op, `moe_act_quant`,
dispatched at the real production call site (`_varlen_deep_gemm_silu_mul_quant`,
JIT-EP-activation branch), `graph_only=True`, default off. The Triton entry point
is named `infini_kernel_glm52_moe_swiglu_quant_decode_validcta`, so the cubin's
`__global__` symbol carries the campaign prefix — confirmed in the captured graph
node below.

Numerics are ported step-for-step from the Goal-25 `row2048_w8` variant. Two
deviations from a naive port, both forced by defects found on the first lease:

- the kernel is a **strided persistent loop with the first iteration peeled**,
  not one row per program. A fixed `M * topk` grid silently drops rows whenever
  a mask carries more live rows than the host hint, and the host cannot detect
  that without a device read. Peeling keeps the frozen one-row case
  straight-line; a bare loop measured ~2x slower than the ported kernel;
- the correctness comparator compares live rows for the production-helper path
  and full tensors for identically poisoned buffers. Comparing whole
  `torch.empty` outputs fails on uninitialized inactive rows — the same trap
  Goal-25's ledger records.

## Graph topology (lane E, em4; identical in all buckets)

| Arm | node 0 | node 1 | node 2 |
| --- | --- | --- | --- |
| stock | `deep_gemm::sm100_fp8_fp4_gemm_1d1d_impl` grid `[148,1,1]` | `silu_mul_quant_varlen_kernel<1,1,0,1,0>` grid **`[8192,1,1]`** | `deep_gemm::sm100_fp8_fp4_gemm_1d1d_impl` grid `[148,1,1]` |
| candidate | *same* | **`infini_kernel_glm52_moe_swiglu_quant_decode_validcta`** grid **`[128,1,1]`** | *same* |

Three kernel nodes and three total nodes in both arms: no copy, memset, adapter,
pack, or extra launch. `same_ordered_non_target_kernels = True` — the region
differs only at the activation node.

## Correctness (lane D) — bit-exact, 8/8

| Case | live rows | FP8 bytes | packed scale words | inactive poison |
| --- | ---: | --- | --- | --- |
| frozen decode mask (production helper, live rows) | 128 | identical | identical | n/a |
| frozen decode mask (poisoned buffers, full tensor) | 128 | identical | identical | preserved |
| zero_all_experts | 0 | identical | identical | preserved |
| single_expert_one_row | 1 | identical | identical | preserved |
| boundary_group_widths | 385 | identical | identical | preserved |
| deterministic_ramp | 496 | identical | identical | preserved |
| skewed_single_expert_over_grid | 600 | identical | identical | preserved |
| dense_tail_over_grid | 640 | identical | identical | preserved |

The last two carry more live rows than the M32 grid (256) and so exercise the
strided tail. No scale adapter, transpose, second pack kernel, zero-fill, or
host count read.

## Dispatch behaviour (lanes A–C)

- A: eager with `SGLANG_GLM52_MOE_ACT_QUANT_GRAPH_ONLY=1` (production) declines
  before any provider launch — hit delta 0, caller keeps stock;
- B: eager with `=0` (diagnostic) selects — hit delta 1;
- C: under capture the leaf is exactly one kernel node carrying the
  `infini_kernel_` prefix, distinct from stock's.

## Performance — the decisive gate fails

Three independent alternating series per lane, 40 AB/BA pairs each, balanced
R,C,C,R capture with per-arm round robin, all four estimators recomputed from
raw ordered pairs. `worst` is the minimum over every estimator of every series,
which is exactly what the gate tests.

| Bucket | M | leaf pooled | leaf worst | **region pooled** | **region worst** | region best | identity control |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| em4 | 16 | 1.3210 | 1.2135 | 1.0203 | **1.0179** | 1.0242 | [1.0030, 1.0066] |
| em5 | 16 | 1.1682 | 1.1451 | 1.0198 | **1.0156** | 1.0221 | [0.9997, 1.0078] |
| em8 | 32 | 1.1818 | 1.1599 | 1.0203 | **1.0182** | 1.0252 | [1.0004, 1.0060] |
| em9 | 32 | 1.2220 | 1.2000 | 1.0172 | **1.0100** | 1.0271 | [0.9983, 1.0089] |

- **Graph leaf (lane F): passes ≥1.03 in all four buckets.** The leaf node goes
  from 11.3–11.9 us to 8.5–9.1 us of replayed graph time at em4.
- **Graph containing region (lane G): fails ≥1.03 in all four buckets.** Region
  p50 goes from 223.4–225.2 us to 219.3–220.5 us — about 4.1 us saved.
- Identity control is tight, [0.998, 1.009], so the region failure is not noise.

## Why this is the end of hypothesis (1), not a tuning problem

The independently measured ceiling (`01_region_headroom_ceiling.md`) removed the
activation node from the region entirely and reached only 1.0247–1.0301 on the
weakest required estimator — below the floor in three of four buckets. The
activation contributes ~7 us to a ~221 us region; this identity recovers ~4.1 us
of it, and recovering *all* of it still would not clear the gate.

That bound covers overlap too: a PDL/epilogue-repacking variant still occupies a
node in the same serial `W13 → act → W2` chain, so its region time cannot fall
below the arm that runs no activation work at all.

The plan gates hypothesis (2) on hypothesis (1) showing "clear region headroom".
It shows none, so no second identity was built — that is the plan's own stopping
rule, not an abandoned search.

## Artifacts

- `evidence/graph_only_contract/contract_em{4,5,8,9}.json` — all lanes, raw
  ordered samples, per-series estimators, graph node identities, provider
  runtime contract, provenance.
- `evidence/run_graph_only_contract.sh` — exact invocation.
- Source: `serving_native/providers/moe_swiglu_quant_decode_validcta.py`,
  `serving_native/moe_swiglu_graph_only_gpu_contract.py`,
  `serving_native/test_moe_swiglu_graph_only.py`, and the SGLang
  `moe_act_quant` dispatch commit.
