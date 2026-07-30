# flashmla_prefill_ptx_r1 — measured results

Selected candidate: **`b3_b5_native_exact`**, graph-only, default off.

All lanes below come from **one lease on one physical B200**
(`GPU-5b9be10b-5bfc-b658-9b31-f7ae8516dc54`), because paired B200 ratios are not
portable across devices on this host. Each entry is the min–max over **all four
estimators × three independent alternating series × 50 CUDA-graph AB/BA pairs**,
alternating start order, identical bytes / stream / metadata / clocks.

## Required graph gates (floor 1.03)

| M | graph LEAF vs stock | graph REGION vs stock | verdict |
|---:|---|---|---|
| 1024 | **1.0450 – 1.0492** | **1.0481 – 1.0516** | pass |
| 2048 | **1.0712 – 1.0725** | **1.0710 – 1.0741** | pass |
| 4096 | **1.0892 – 1.0975** | **1.0947 – 1.0976** | pass |

Region tracks leaf at every M, so the containing region is not diluting the
device win — the SGLang wrapper adds no measurable tax under graph replay.

## Controls that make those numbers meaningful

| M | same-binary null | identity control / stock | candidate / identity control |
|---:|---|---|---|
| 1024 | 0.9991 – 1.0015 | 0.9870 – 0.9914 | 1.0564 – 1.0583 |
| 2048 | 1.0000 – 1.0012 | 0.9786 – 0.9827 | 1.0912 – 1.0946 |
| 4096 | 0.9992 – 1.0007 | 0.9825 – 0.9852 | 1.1133 – 1.1150 |

* **Null ±0.15%** — the instrument resolves a 3% gate with two orders of margin.
* **Identity control is *slower* than stock** (0.979–0.991): the provider's
  preallocated-workspace path costs 1–2%, so the reported candidate/stock ratios
  understate the kernel effect. Against the same-path denominator the candidate
  is 1.056–1.115.
* Nothing here relabels stock as a candidate: the arms load different `.so`
  builds with different sha256, and the profiler records different kernel names.

## Device chain (torch profiler, M=4096, per call)

| arm | main kernel | main µs | combine µs |
|---|---|---:|---:|
| stock | `sm100::decode::head64::flash_fwd_splitkv_mla_fp8_sparse_kernel` | 1725.33 | 34.69 |
| identity (control) | `…::infini_kernel_glm52_flashmla_sparse_prefill_identity_main` | 1747.72 | 34.82 |
| **selected** | `…::infini_kernel_glm52_flashmla_sparse_prefill_b3_b5_native_exact_main` | **1564.47** | 34.99 |
| P1 (not selected) | `…::infini_kernel_glm52_flashmla_sparse_prefill_p1_consumer_scale_main` | 1598.34 | 35.06 |

Main-only device ratio vs stock: **1.1028**. Combine is unchanged stock in every
arm and is 2.0% of the chain. Every compiled candidate global carries the
required `infini_kernel_glm52_flashmla_sparse_prefill` prefix.

## Mechanism ablation (four arms, one lease)

| M | p1 / stock | **b3_b5 / stock** | p1 / b3_b5 | null |
|---:|---|---|---|---|
| 1024 | 1.0247 – 1.0308 | **1.0455 – 1.0519** | 0.9786 – 0.9819 | 0.9993 – 1.0014 |
| 2048 | 1.0520 – 1.0538 | **1.0738 – 1.0757** | 0.9794 – 0.9805 | 0.9983 – 1.0015 |
| 4096 | 1.0759 – 1.0779 | **1.0986 – 1.1016** | 0.9783 – 0.9802 | 0.9988 – 1.0008 |

The accepted decode mechanism is a consistent ~2% regression at prefill. This
is why the selection is `b3_b5_native_exact` and not the decode survivor.

## Correctness and graph semantics

Per M ∈ {1024, 2048, 4096}, all **True**:

* `out` and `lse` **bit-exact** vs stock, eager, over 8 adversarial index
  patterns: `causal_local`, `random`, `duplicated`, `sorted_desc`,
  `neg_one_sentinels`, `all_invalid`, `pool_tail_slots`, `boundary_page`;
* `out` and `lse` bit-exact vs stock under CUDA-graph replay;
* the identity control is also bit-exact (so the host API and workspaces are
  not changing numerics);
* inputs (`q`, `k_cache`, `indices`) immutable;
* post-capture input mutation changes the replayed result — no frozen answer;
* the captured region replays bit-exactly against a separately captured stock
  region.

## Dispatch policy

* Production eager (`SGLANG_GLM52_FLASHMLA_PREFILL_GRAPH_ONLY=1`, the default)
  **declines before any provider launch** at every M — zero hits recorded.
* Diagnostic eager (`=0`) selects and stays bit-exact.
* CUDA-graph capture selects under the production setting: exactly 2 hits per M
  (one per captured arm), zero misses, zero fallbacks after selection.
* Fail-closed: a decode-shaped M16 call is rejected (`RuntimeError`) before any
  launch; CPU contracts additionally pin phase, bucket, dtype, stride and
  geometry rejection.
* Eager containing-identity lane (informational, plan-permitted below 1.0):
  0.9681–0.9965 — both arms run the stock kernel, so this is purely the
  declining guard's host cost, ~1–3% of an eager prefill call. It is *not* a
  kernel regression and does not gate.

## Reproduction

```bash
/home/qinhaiyan/glm52-hotspot-goal-runs/with_hotspot_gpu.sh -- \
  bash serving_native/run_flashmla_prefill_campaign.sh
```

## Reproduction across leases

The gate set was run three times, twice on `GPU-5b9be10b` and once on
`GPU-df8b1d78`, each time entirely inside one lease. Independent repeats of the
selected candidate's graph leaf / region min-estimators:

| M | run 1 | run 2 (raw pairs retained) |
|---:|---|---|
| 1024 | 1.0450 / 1.0481 | 1.0434 / 1.0470 |
| 2048 | 1.0712 / 1.0710 | 1.0711 / 1.0708 |
| 4096 | 1.0892 / 1.0947 | 1.0948 / 1.0912 |

`leaf_all_buckets.json` and `region_all_buckets.json` are from the second run
and retain every raw ordered AB/BA sample alongside the four-estimator audit.

## Harness verifier provenance

`testbench/bin/verify_harness.py` exits 1 on this tree, on
`sync_glm52_tasks.py --check` for `testbench/tasks/glm52/index_score_prefill`
and `index_score_decode` generated metadata, plus a missing `runs/index.jsonl`
pointer. Both **predate this goal** — the last commit touching that metadata or
the `glm52_ops.py` oracle is `abc851d`, and this goal's harness commit touches
only `serving_native/` and `evidence/`. Neither was repaired here: generated
task metadata is forbidden to edit and belongs to another task's scope.
`serving_native/selftest.py` passes (56 fixed workloads).
