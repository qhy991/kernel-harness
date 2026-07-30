# GLM-5.2 decode index-score (DeepGEMM paged MQA) PTX round-1

Date: 2026-07-30 · Task `index_score_decode_ptx_r1` · Branch
`goal/glm52-hotspot-index-score-decode`

## Outcome

**No replacement.** Production keeps stock `deep_gemm.fp8_paged_mqa_logits` for
both reachable decode buckets, M16 and M32. Nothing is wired into SGLang; the
SGLang and DeepGEMM worktrees have an empty net diff and no installed package
was modified.

Two bounded identities were built, proven **bit-exact**, and measured on two
different B200s. Neither clears the required `1.03x` floor on any lane:

| Run (physical GPU) | best leaf (min of 3 series) | best region (min of 3 series) |
|---|---:|---:|
| GPU 1 `GPU-5b9be10b` | 1.0037x | 1.0143x |
| GPU 0 `GPU-30b619de` | 0.9966x | 1.0085x |

The decisive fact is not the identity results but **why** they cannot help: at
the locked decode buckets this kernel is *launch/prologue-floor bound*, and the
budget the containing region needs is larger than the entire pipeline body.

## Reached production path and frozen ABI

```text
Indexer._get_topk_paged
  -> deep_gemm.get_paged_mqa_logits_metadata(ctx_lens_2d, 64, sm_count)
  -> deepgemm_paged_mqa_logits_split(deep_gemm.fp8_paged_mqa_logits,
                                     clean_logits=False)
  -> _mask_init_and_local_tokens  (no-op at the configured zero masks)
  -> topk_transform_512_v2
```

Q FP8 E4M3 `[M,32,128]`; fused uint8 index-K cache `[M*128,64,1,132]`; FP32
weights `[M,32]`; compact int32 page table `[M,128]`; context/page 8192/64;
schedule metadata int32 `[sm_count+1,2]`; FP32 logits `[M,8192]`; top-k 2048
physical slots. `next_n = 1`, so decode takes the split wrapper, not the native
target-verification path. Identical to the 2026-07-23 campaign, so the two
rounds' numbers are directly comparable.

The generated kernel is
`sm100_paged_mqa_logits<false, 1, 32, 128, 64, true, false, 3, 5, 256, 16, 128,
256, float, float>`: 148 CTAs x 384 threads, 215.5 KiB dynamic shared memory
(1 CTA/SM by construction — the grid is exactly `num_sms`), PDL enabled.

## What the region actually needs

Stock, CUDA-graph, physical GPU 0 (`evidence/screen_stock_baseline.json`):

| bucket | score leaf | top-k | score+top-k region | leaf ratio needed for region >= 1.03 |
|---|---:|---:|---:|---:|
| M16 | 6.168 us | 8.304 us | 14.365 us | **1.0728x** |
| M32 | 8.220 us | 8.212 us | 16.400 us | **1.0617x** |

Top-k is more than half the region and is untouched by this plan, so a 1.03x
region needs ~0.41 us (M16) / ~0.46 us (M32) removed from the score leaf.

## Why no bounded identity can find 0.41 us

All four measurements below are on the real stock kernel or on an empty kernel
reproducing its exact launch geometry.

**1. The leaf is fixed-cost dominated.** Sweeping M at the locked context gives
`T ~= 3.83 us + 0.081 us per request` — and the max-units staircase predicted by
the metadata scheduler (M16 gets max 4 vs mean 3.46 units per SM, a 15.6% tail)
**does not appear**: time tracks total M smoothly across M=5..33 with no step at
max-unit boundaries. There is no load-imbalance tail to claim, so a finer
`SPLIT_KV` buys nothing.

**2. The body is only a third of the kernel.** Holding the launch geometry fixed
and shrinking the context to 64 leaves the kernel still costing **3.72 us**:

| bucket | floor (ctx 64) | at ctx 8192 | pipeline body |
|---|---:|---:|---:|
| M16 | 3.723 us | 5.387 us | **1.664 us** |
| M32 | 3.849 us | 6.158 us | **2.310 us** |

Clearing the region would mean deleting **24.5% (M16) / 20.1% (M32) of the whole
pipeline body** — which already streams 16.5 / 33.0 MiB in 1.66 / 2.31 us, i.e.
~10.4 / ~15.0 TB/s. That is L2-resident and at the roof; there is no idle body
time to reclaim.

**3. The floor is launch-shaped, not smem-shaped.** An empty kernel at the stock
geometry costs **0.775 us**, and that is **flat across 0 to 215.5 KiB of dynamic
shared memory** (0.774-0.785 us over the whole sweep). Dropping KV pipeline stages (33 KB each) — the one bounded,
bit-exact way to shrink the footprint — cannot buy launch time, and would cost
prefetch depth. Dead lever.

**4. Prologue attribution.** Adding stock prologue elements back one at a time:

| step | cost | delta |
|---|---:|---:|
| launch + CTA setup | 0.775 us | — |
| + `cudaGridDependencySynchronize` (PDL) | 0.774 us | +0.000 |
| + 22 mbarrier inits + init fence | 0.904 us | +0.129 |
| + TMEM allocate/deallocate + `__syncthreads` | 1.419 us | **+0.515** |
| + 5 TMA descriptor prefetches | 1.420 us | +0.001 |

TMEM alloc/dealloc is the largest single prologue item, but it is **flat at
0.515 us from 32 to 512 columns** — a fixed hardware handshake, not a function of
the 512 columns the stock spec requests. So `kNumTmemStages` 3 -> 2 buys nothing
either. Dead lever.

The ~2.3 us between this 1.42 us prologue and the 3.72 us measured floor is the
first-unit dependent-load chain (`schedule_meta` -> `context_lens` ->
`block_table` -> KV TMA). Shortening it is a scheduler restructure, not a
PTX/SASS identity, and it is out of this plan's bounds.

## Prior art check (KernelWiki, cutoff 2026-04-27)

The stock kernel already applies the documented SM100 prior art for every item
the ladder attributes cost to, so there is no known technique left to apply:

- `wiki/hardware/tmem.md` (`hw-tmem`) gives the canonical persistent-kernel TMEM
  lifecycle as **allocate once at entry, deallocate once before exit** — exactly
  what `sm100_mqa_logits_core_impl` does — and warns that skipping the dealloc
  hangs persistent kernels, so the 0.515 us is mandatory. It documents no way to
  make `tcgen05.alloc` / `tcgen05.dealloc` cheaper, and this round measured the
  cost flat in column count anyway.
- `wiki/hardware/pdl-gdc.md` (`hw-pdl-gdc`) is the documented technique for
  hiding launch latency; DeepGEMM already launches PDL-on
  (`csrc/jit/handle.hpp` sets `programmaticStreamSerializationAllowed = 1`), and
  the ladder measures its grid-dependency sync at +0.000 us — already free.
- There is no `launch-overhead` symptom page in the KB, and no entry proposes
  reducing mbarrier-init or TMA-descriptor-prefetch cost; the ladder measures
  those at 0.129 us and 0.001 us respectively.

## The two identities (both bit-exact, both measured)

Built by mechanically forking the *installed* DeepGEMM header
(`sm100_mqa_logits.cuh`, sha256 `240625ff…45a1ec`) with an explicit anchor-checked
edit list, so the candidate provably differs from production stock by exactly
these changes. Symbol: `infini_kernel_glm52_index_score_decode`.

- **Identity 1 — fixed strides.** `logits_stride` (8192) and
  `block_table_stride` (128) become compile-time constants: the direct analogue
  of the `compiled_dims="nk"` compile-spec that cleared o_proj / fused_qkv_a /
  index_q_upproj. SASS: removes **two constant-bank loads out of 920
  instructions**; every other diff line is branch-target motion. The compile-spec
  playbook simply has nothing to attack in this kernel.
- **Identity 2 — fused TMEM load.** One 32x TMEM load and one fence replace two
  16x loads and two fences in the epilogue. SASS: **TMEM loads 2 -> 1, LDL+STL =
  0** (no spill, the risk I had flagged). Real, but it lands inside a body that is
  already at the bandwidth roof.

A fourth arm, `control_stock_device_code`, runs stock device code through the
candidate host path. It is the honesty control: it separates "the identity did
something" from "my host path differs".

## Results

Two independent B200s x 2 buckets x 4 variants x 3 alternating AB/BA series.
**Every variant is bit-exact against stock, eager and under CUDA-graph replay,
with matching output shape, dtype and stride** (16 variant x bucket checks
across the two runs, each verified both eager and graphed: 32 of 32 pass).

Order-balanced speedups, worst series per lane:

| variant | M16 leaf | M16 region | M32 leaf | M32 region |
|---|---:|---:|---:|---:|
| control (stock device code) | 0.976 / 0.980 | 1.003 / 0.989 | 0.998 / 1.023 | 0.966 / 0.959 |
| identity 1 | 0.972 / 0.985 | 0.999 / 0.993 | 0.989 / 0.949 | 0.979 / 0.949 |
| identity 2 | 0.987 / 0.988 | 0.969 / 0.943 | 1.004 / 0.914 | 1.014 / 1.009 |
| identity 1 + 2 | 1.003 / 0.997 | 0.978 / 0.978 | 0.971 / 0.986 | 0.978 / 1.003 |

(each cell: GPU 1 / GPU 0)

**No lane clears 1.03 in either run.** Two further honesty notes:

- The stock-vs-stock **control lane itself spans 0.959 to 1.058** across the two
  runs. At this operator's ~6 us leaf and ~14 us region in a single-node graph,
  the paired estimator's noise is *comparable to or wider than the 1.03 gate*, so
  even a marginal-looking win here could not be certified. This is a property of
  the operator's size, not of the estimator.
- The single-node graph lane also carries 1.3-2.5 us of graph-replay overhead
  (fitted from `graph_ms = c + K * kernel`), which dilutes any true kernel ratio
  by ~1.5x at M16. Both arms carry it identically, so it is conservative, but it
  is disclosed rather than divided out.

## Relation to the inherited negative

This supersedes nothing and relabels nothing. The 2026-07-23 CuTe-DSL rewrite
(`glm52-goal-runs/16-indexer_score_decode/.../FINAL_REPORT.md`) remains
**no-replacement**; it is inherited as negative evidence and was not reopened as
a primary candidate, per the plan. That round found the CuTe-DSL score leaf 3.6-3.9%
faster and still short of the gate. This round explains the ceiling it hit: the
leaf is ~2/3 launch and prologue, and its body is at the memory roof.

## Validation and artefact state

- CPU contracts: `serving_native/test_index_score_decode.py`, **13 passed**
  (frozen ABI, mechanical-fork regeneration + stock digest, anchor uniqueness,
  <=2 identities plus a neutral control, `infini_kernel` symbol prefix,
  fail-closed ABI, leaf+region floor, diagnostics never labelled candidates).
- SGLang net diff: **empty** (`a68cc538a`). DeepGEMM net diff: **empty**
  (`257d7141b`). No installed package patched. Candidate compilation happens at
  import time, outside every timed window.
- Pre-existing, not caused by this round: `testbench/bin/verify_harness.py`
  fails its `sync_glm52_tasks.py --check` step at pristine HEAD (generated
  `problem.json` / `README.md` under `testbench/tasks/glm52` are stale from
  commit `fcfc3a9`). `git status testbench/` is empty for this round, so those
  files were not touched here and were deliberately not "fixed" — they belong to
  other tasks' evidence.
- Free disk stayed above the 8 GiB threshold; this task's caches total ~150 KiB.

## Deliverables

| artefact | path |
|---|---|
| frozen fixture | `serving_native/index_score_decode_fixture.py` |
| stock baseline + noise floor | `serving_native/index_score_decode_screen.py`, `evidence/screen_stock_baseline.json` |
| overhead fit / staircase / context sweep | `serving_native/index_score_decode_probe.py`, `evidence/probe_overhead_staircase.json` |
| launch floor + prologue ladder + TMEM sweep | `serving_native/index_score_launch_floor.{cu,py}`, `evidence/launch_floor_vs_smem.json` |
| mechanical fork generator | `serving_native/index_score_fork_kernel.py` |
| forked kernel | `serving_native/infini_kernel_glm52_index_score_kernel.cuh` |
| candidate host path | `serving_native/index_score_candidate.cu` |
| identity contract | `serving_native/index_score_graph_only_gpu_contract.py`, `evidence/identity_contract{,_run2}.json` |
| generated-binary evidence | `evidence/sass_identity_diff.txt` |
| CPU contracts | `serving_native/test_index_score_decode.py` |

## Disposition

**no-replacement.** AUTO continues to select stock DeepGEMM for M16, M32, every
graph/eager mode and every topology. There is no candidate allowlist and no
production default to turn on, so the "default off without checkpoint-backed TP8
acceptance" requirement is satisfied vacuously. No branch was pushed and no
remote state was modified.

Future rounds should not re-attempt body-level or compile-spec identities on this
operator. Only a change that removes a *launch* — fusing score into top-k, or
hoisting the dependent-load chain into the metadata kernel — can move it, and
neither is a bounded PTX/SASS identity.
