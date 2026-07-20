# Prefill moe_up pack+PDL — dual-protocol results (Rounds 0–1)

Ported the proven decode candidate `best/moe_up_proj_decode_hbm40` (fused CUDA UE8M0
pack + PDL) to prefill. The fused pack kernel is shape-agnostic, so the port is the seed
itself — only the loaded extension name changes (`_decode` → `_prefill`). Measured on
B200 (GPU 2, verified idle), M ∈ {1024, 2048, 4096}, model GLM-5.2-FP8.

## Dual-protocol numbers (reproduced on a clean GPU)

| Shape  | CUPTI cold-L2 (harness gate) | CUDA Graph drop-in (median, %≥1.0 of 30) | correctness |
|--------|------------------------------|------------------------------------------|-------------|
| M=1024 | **1.184×**                   | **1.165×** (100%)                        | calc_diff 0 |
| M=2048 | **1.105×**                   | **1.085×** (97%)                         | calc_diff 0 |
| M=4096 | **1.058×**                   | **1.049×** (97%)                         | calc_diff 0 |

Harness CUPTI gate: `3/3 shapes WIN, 0 regressed`, geomean 1.115×, exit 0 (Round-1 canonical
run, reproduced across Round 0 and Round 1). Graph protocol = the exact `bench_dropin`
CUDA-graph protocol (warmup=5, runs=20), stock = f32-scale `fp8_m_grouped_gemm_nt_masked`,
interleaved stock/candidate per trial to null out GPU clock drift.

## AC2 M=4096 is a physical wall — packed-GEMM-only floor decomposition (Round 1)

Codex's Round-0 review correctly flagged that AC2 requires ≥1.10× on **all** shapes and
M=4096 is 1.058×. Round 1 profiled the pack/GEMM boundary with the harness's **own CUPTI
timer** (`testbench/harness/timing.py::time_runnable`, the exact gate protocol) on the frozen
harness inputs, to decide whether 1.10× is reachable with an **allowed** lever (pack
launch/composition + PDL) or requires a **Forbidden** GEMM change.

Decompose the candidate's timed window (idle GPU 2, authoritative CUPTI, `floor_cupti.py`):

| Shape  | ref (f32 GEMM) | floor (packed-GEMM only, pack FREE) | **ref/floor = ceiling** | gate ref/cand |
|--------|----------------|-------------------------------------|-------------------------|---------------|
| M=1024 | 97.5 µs        | 79.1 µs                             | **1.233×**              | 1.184×        |
| M=2048 | 159.4 µs       | 140.9 µs                            | **1.131×**              | 1.105×        |
| M=4096 | 298.9 µs       | 280.5 µs                            | **1.066×**              | 1.058×        |

- `floor` = the packed masked GEMM (`disable_ue8m0_cast=True` + PDL) with the scales
  **pre-packed outside the timed window** — i.e. the latency the candidate would have if the
  pack were completely free. It is the absolute best any pack-based approach can achieve.
- At **M=4096, ref/floor = 1.066× < 1.10×.** Even a *free pack* cannot reach 1.10×: to pass,
  the candidate would need ≤ 298.9/1.10 = 271.7 µs, but the floor is 280.5 µs — 8.8 µs short.
  The only remaining gap is the DeepGEMM masked-GEMM kernel itself (the reference's ~18 µs
  internal f32→UE8M0 scale cast is the *entire* addressable saving, ~6% at M=4096, shrinking
  with M). Beating it means a faster grouped GEMM = **hand-roll / overwrite / fork DeepGEMM
  for speed / chase past 66% MFU — all Forbidden.**
- Both **allowed** levers were exhausted and measured, not asserted:
  - **PDL composition** — ran the real gate at M=4096 with PDL `on` / `off` / `auto`
    (`variants/pdl_probe`): 1.059× / 1.055× — no material effect (PDL only overlaps the pack
    *tail*; at M=4096 the pack is a small fraction of the span).
  - **Pack cost** — the floor already assumes pack = 0 µs, so no pack optimization can beat
    1.066×. Optimizing the pack is provably insufficient for AC2 at M=4096.
- M=4096 is compute-bound at **66% of FP8 peak** (`compute_util` 0.663), consistent with the
  ceiling being GEMM-bound, not overhead-bound.

**Conclusion:** AC2's ≥1.10× at M=4096 is unreachable within the plan's Forbidden constraints.
M=1024 (1.184×) and M=2048 (1.105×) meet AC2; M=4096 (1.058×) is at its allowed-lever ceiling.

## Verdict vs acceptance

- **AC1 correct on all shapes** — ✅ calc_diff 0.0 (exponent-only UE8M0 pack is lossless;
  the harness re-checks correctness after timing).
- **AC2 CUPTI ≥1.10×** — ⚠️ **2/3 met** (M=1024/2048). M=4096 = 1.058× is a **physical wall**
  under the allowed lever set (floor = 1.066×; see above). The harness performance gate still
  passes (3/3 win, exit 0) because its bar is ≥1 win + 0 regressions; the campaign's stricter
  per-shape 1.10× is met on two shapes. Escalated to the plan owner via a Goal Tracker Update
  Request (Round-1 summary) — closing it needs a Forbidden GEMM change.
- **AC3 Graph M4096 ≥1.00× (critical)** — ✅ **1.049× median, 97% of trials ≥1.00×.** The
  moe_gate prefill pack regressed here (~0.95×); **moe_up does not.** Headline differentiator.
- **AC4 diagnose if Graph regresses** — Graph did **not** regress. The thin M=4096 margin was
  diagnosed anyway: the per-iteration pack ≈ the packed-dispatch GEMM savings at large M. A
  persistent-scratch-buffer variant does **not** help (persist/cur = 0.99×): the per-call
  `torch.empty` lands in graph *capture*, not *replay*. No DeepGEMM fork warranted.
- **AC5 three gates or keep-best + document** — three CUPTI gates are not all ≥1.10× (M=4096
  wall), so AC5's **second branch** applies: keep the correct, Graph-safe candidate and
  document status honestly (this doc). The candidate is **not yet archived** and **not**
  default-swapped (see below).

## Archive & layer-table status (honest)

- **Not archived yet.** No `best/moe_up_proj_prefill*` directory exists under
  `/home/qinhaiyan/Kernel-Harness/archive/0720-Best-GLM-52/best/`. Archiving is deferred
  pending the plan owner's AC2 reconciliation (per Codex: do not create/claim the archive
  until the AC2 gap is resolved).
- **Not default-swapped.** `PREFILL_SWAPS['moe_up_proj']` still points at the flat PDL-only
  `moe_up_proj_prefill.py`. This pack candidate is Graph-safe (AC3), so it is *eligible*, but
  per "no Graph-blind / CUPTI-only promotion" the swap is left unchanged; promotion is the
  layer-table owner's deliberate decision.

## Reproduce

```bash
# CUPTI gate (authoritative)
CUDA_VISIBLE_DEVICES=2 "$KDA_HARNESS_ROOT"/testbench/tasks/glm52/moe_up_proj_prefill/run.sh \
  --candidate "$PWD/candidate"

# AC2 authoritative floor decomposition (harness CUPTI timer): ref/floor per shape
CUDA_VISIBLE_DEVICES=2 .venv/bin/python .humanize/rlcr/<ts>/evidence/floor_cupti.py --repeat 9

# PDL-composition probe through the real gate (on/off/auto), M=4096
CUDA_VISIBLE_DEVICES=2 MOE_UP_PDL=off "$KDA_HARNESS_ROOT"/.../moe_up_proj_prefill/run.sh \
  --candidate .humanize/rlcr/<ts>/evidence/variants/pdl_probe --M 4096

# Graph drop-in (interleaved distribution)
CUDA_VISIBLE_DEVICES=2 .venv/bin/python .humanize/rlcr/<ts>/evidence/graph_robust.py --trials 30
```
Evidence logs: `.humanize/rlcr/2026-07-20_06-13-14/evidence/`.
