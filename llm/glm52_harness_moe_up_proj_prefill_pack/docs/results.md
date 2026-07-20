# Prefill moe_up pack+PDL — dual-protocol results (Round 0)

Ported the proven decode candidate `best/moe_up_proj_decode_hbm40` (fused CUDA UE8M0
pack + PDL) to prefill. The fused pack kernel is shape-agnostic, so the port is the seed
itself — only the loaded extension name changes (`_decode` → `_prefill`). Measured on
B200 (GPU 2, verified idle), M ∈ {1024, 2048, 4096}, model GLM-5.2-FP8.

## Dual-protocol numbers (reproduced on a clean GPU)

| Shape  | CUPTI cold-L2 (harness gate) | CUDA Graph drop-in (median, %≥1.0 of 30) | correctness |
|--------|------------------------------|------------------------------------------|-------------|
| M=1024 | **1.183×**                   | **1.165×** (100%)                        | calc_diff 0 |
| M=2048 | **1.105×**                   | **1.085×** (97%)                         | calc_diff 0 |
| M=4096 | **1.058×**                   | **1.049×** (97%)                         | calc_diff 0 |

Harness CUPTI gate: `3/3 shapes WIN, 0 regressed`, geomean 1.114×, exit 0.
Graph protocol = the exact `bench_dropin` CUDA-graph protocol (warmup=5, runs=20), stock =
f32-scale `fp8_m_grouped_gemm_nt_masked`, interleaved stock/candidate per trial to null out
GPU clock drift.

## Verdict vs acceptance

- **AC1 correct on all shapes** — ✅ calc_diff 0.0 (exponent-only UE8M0 pack is lossless;
  the harness re-checks correctness after timing).
- **AC2 CUPTI ≥1.10×** — ✅ M=1024/2048; ❌ M=4096 (1.058×). At M=4096 the op is compute-
  bound at ~66% of FP8 peak (2977 TFLOPS); the pack only removes scale-handling overhead,
  which is negligible against the large-M GEMM, so 1.058× is near the intrinsic packed-vs-
  f32 ceiling. Reaching 1.10× at M=4096 would require an MFU/GEMM chase — **Forbidden**.
- **AC3 Graph M4096 ≥1.00× (critical)** — ✅ **1.049× median, 97% of trials ≥1.00×.** The
  moe_gate prefill pack regressed here (~0.95×); **moe_up does not.** This is the headline
  differentiator and the reason moe_up (unlike moe_gate) is Graph-safe.
- **AC4 diagnose if Graph regresses** — Graph did **not** regress, but the M=4096 margin is
  thin, so the cost was decomposed anyway: the per-iteration pack kernel's compute roughly
  cancels the packed-dispatch GEMM savings at large-M/warm-L2. A persistent-scratch-buffer
  variant was built and measured — it does **not** help (persist/cur = 0.99×), because the
  per-call `torch.empty` lands in graph *capture*, not *replay*. No low-risk fix exists; no
  DeepGEMM fork is warranted. PDL's own effect on the identical GEMM is ~1% (`stk_pdl%`).
- **AC5 three gates or keep-best + document** — moe_up clears the harness gate (win on all
  three, exit 0) and is Graph-safe; the campaign's stricter 1.10× CUPTI bar is met on 2/3.
  Keep the correct, Graph-safe candidate in `best/`. See swap policy below.

## Layer-table swap policy (not a default-swap)

`PREFILL_SWAPS['moe_up_proj']` currently points at the flat PDL-only `moe_up_proj_prefill.py`.
This pack candidate is **Graph-safe** (AC3 pass), so — unlike moe_gate — it is *eligible* for
the layer table. But per the "do not Graph-blind promote / do not default-swap on CUPTI alone"
rule and the thin M=4096 Graph margin, Round 0 does **not** flip the default swap. The
candidate is archived and its dual-protocol status documented; promotion to the layer table is
a separate, deliberate decision for the layer-table owner, now unblocked by a passing Graph
result.

## Reproduce

```bash
# CUPTI gate (authoritative)
CUDA_VISIBLE_DEVICES=2 "$KDA_HARNESS_ROOT"/testbench/tasks/glm52/moe_up_proj_prefill/run.sh \
  --candidate "$PWD/candidate"

# Graph drop-in (interleaved distribution) + rigor decomposition + persistent-buffer probe
CUDA_VISIBLE_DEVICES=2 .venv/bin/python .humanize/rlcr/<ts>/evidence/graph_robust.py --trials 30
CUDA_VISIBLE_DEVICES=2 .venv/bin/python .humanize/rlcr/<ts>/evidence/graph_rigor.py
CUDA_VISIBLE_DEVICES=2 .venv/bin/python .humanize/rlcr/<ts>/evidence/graph_persist_probe.py
```
Evidence logs: `.humanize/rlcr/2026-07-20_06-13-14/evidence/`.
