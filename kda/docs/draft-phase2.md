# Draft — GLM-5.2 `index_k_proj_decode` (Phase 2: raise the WIN margin)

Kernel-Harness task: `testbench/tasks/glm52/index_k_proj_decode/`.
Target machine: NVIDIA **B200** (sm_100, cap 10.0), CUDA 13.0, torch 2.11.0, triton 3.6.0.
Deployment context: DP1/TP1/EP32 (informational).

Goal of this draft: define the **ranked performance directions** for Phase 2, which
must **raise the conservative WIN margin** on both decode shapes to a target of
**≥1.25× min across shapes** (stretch toward **1.3×+**) while keeping correctness,
determinism, and independence intact. Phase 1 already delivered a WIN; Phase 2 does
**not** re-open correctness, and must not regress it.

---

## 1. Starting point (Phase-1 WIN, re-verified 2026-07-16)

`run()` defaults to `block_fp8_gemm_triton_splitk(..., split_k=16)`: a split-K FP8
block-scaled GEMM (16 CTAs, each streams a disjoint slab of the 48 K-groups, FP8
`tl.dot`, in-kernel ue8m0 scale reconstruction, FP32 accumulate, **fp16** partials
into a `[16, M, 128]` scratch) followed by a **second** single-CTA Triton kernel that
reduces the partials in FP32 and casts to bf16. Two launches, deterministic, no
atomics.

Fresh authoritative gate (`evaluate.py --repeat 5`, CUPTI cold-L2, GPU 3):

| Shape | sol_us | base_us | sp_med | sp_cons | max_rel_err | bound |
|-------|--------|---------|--------|---------|-------------|-------|
| M=16  | 11.39  | 13.60   | 1.194  | **1.188** | 7.8e-03 | memory-bound (0.99% HBM) |
| M=32  | 11.98  | 13.66   | 1.140  | **1.130** | 9.8e-03 | memory-bound (1.04% HBM) |

`WIN: geomean_speedup=1.1667 min_speedup=1.1402 min_speedup_conservative=1.1301`.
Integration contract: drop-in, `integrate=pass`.

**Phase-2 gap.** The binding constraint is `min_speedup_conservative = 1.130` at
M=32. To clear **1.25×** we need M=32 ≤ `13.66/1.25 = 10.93 µs` and M=16 ≤
`13.60/1.25 = 10.88 µs` — i.e. shave ~1.0 µs at M=32 and ~0.5 µs at M=16. To clear
**1.30×** we need ≈10.5 µs on both.

---

## 2. Where the time goes (measured, this session)

- Roofline says **memory-bound at ~1% of HBM**: `bytes_moved ≈ 0.9 MB`, which streams
  in ~0.11 µs at 8 TB/s. So the op is **not** bandwidth- or FLOP-bound in practice —
  it is **fixed launch/scheduling overhead bound**, exactly as Phase 1 diagnosed.
- Torch-profiler device self-time for **both** kernels is sub-µs (the compute — a
  768 KiB FP8 weight stream and a 16-way sum of `[M,128]` tiles — is trivial). The
  entire ~11.4 µs CUPTI cold-L2 span is therefore **per-launch fixed cost + the
  inter-launch gap**, split across **two** launches.
- Warm host timings (relative only): `gemm-only ≈ 16 µs`, `reduce-only ≈ 12 µs`,
  `full run() ≈ 37 µs` — the reduce launch is almost pure overhead (it does a trivial
  sum yet costs nearly as much as the GEMM launch).

**Implication.** The single largest recoverable cost is the **second launch**.
Collapsing the split-K GEMM + reduction into **one launch** removes an entire
launch's fixed overhead and the inter-kernel gap — the dominant Phase-2 lever.
Everything else (tile/warp/stage tuning, scale-load micro-opts) is second-order in a
launch-bound regime, but cheap to sweep and worth a few tenths of a µs.

---

## 3. Ranked candidate directions

### D1 — Single-launch split-K with in-kernel cross-CTA reduction *(primary lever)*
Eliminate the separate `reduce_partials_kernel` launch. Each split-K CTA writes its
**deterministic** partial (fixed per-CTA slab, FP32-accumulated) to the `[split_k,
M, N]` scratch, then a **CUTLASS-style semaphore** coordinates the epilogue: an
atomic-increment on a small counter, and the CTA that observes the final increment
reads all `split_k` partials **in fixed index order**, FP32-reduces, casts to bf16,
and stores the single `[M,128]` output tile. One launch, still deterministic (the
reduction order is fixed by index, not by finish order — this is *not* an
order-dependent atomic-add into the accumulator), still no lossy atomics on the
result.

- **Why it should work:** removes one full launch's fixed overhead + the inter-launch
  gap, which is the bulk of the recoverable ~11.4 µs. Plausibly lands in the 6–9 µs
  range → **1.4×–1.9×** if the launch-overhead model holds; conservatively ≥1.25×.
- **Risks / sub-tasks:**
  - The semaphore counter needs a **zero-initialized** 1-element scratch. A
    `torch.zeros(1, int32)` memset is itself a launch, but a bare memset is far
    cheaper than a full compute-kernel launch; **measure** whether (GEMM + memset) <
    (GEMM + reduce-kernel). If the memset overhead erases the gain, fall back to D1b.
  - Guard determinism: the epilogue must sum partials in a **fixed** order (loop over
    the split index), never rely on atomic-add accumulation of the result. Keep the
    per-CTA FP32 accumulate; fp16 partials are fine (Phase-1 max_rel_err ~1e-2 ≪ 0.05
    rtol) but re-check matched-ratio.
  - Memory-fence/visibility: ensure the last CTA's loads of sibling partials happen
    after their stores (release/acquire via the atomic + a `tl.debug_barrier`/fence
    equivalent, or `red`/`atomic` ordering primitives available in Triton 3.6).
  - No global/persistent state in `run()` (reward-hack guard): allocate scratch +
    counter inside the timed call.

### D1b — Single-launch via deterministic **grid-collaborative** reduce *(fallback for D1)*
If the semaphore epilogue is unreliable in Triton 3.6, try a single launch of
`split_k` CTAs where **every** CTA redundantly reads all partials and the designated
CTA (e.g. `pid==0`, gated by a spin on the counter) writes the output; or fold the
reduction into a `split_k`-wide first dimension that the last program handles. Same
determinism guard. Accept D1b only if it is both correct and faster than the
current 2-launch design.

### D2 — Re-sweep `split_k` under the single-launch regime *(cheap, high-value)*
With the reduce launch gone, the optimal `split_k` shifts: the 2-launch design chose
16 to balance GEMM parallelism against a growing reduction cost; a fused epilogue
changes that tradeoff. Re-sweep `split_k ∈ {8, 12, 16, 24}` × the tile knobs below on
both shapes, cold-L2, keep the fastest correct. `split_k` must divide 48.

### D3 — `num_warps` / `num_stages` autotune under cold-L2 *(cheap)*
The split-K GEMM currently uses `num_warps=4, num_stages=3`; the reduce uses
`num_warps=4`. The single-CTA C1 preferred `num_warps=16`. Sweep
`num_warps ∈ {2,4,8,16}` and `num_stages ∈ {1,2,3,4}` for the (fused) GEMM under the
authoritative cold-L2 gate — warm/advisory numbers must **not** decide this. Small
but free tenths-of-µs.

### D4 — Scale-load & FP8-load micro-optimization *(second-order)*
In the launch-bound regime the in-kernel work barely registers, but tightening it
removes instruction overhead and register pressure that can gate occupancy:
- Hoist/vectorize the ue8m0 exponent decode (load the packed int32 words once per CTA
  slab instead of re-deriving `word_col`/`byte_shift` every group; the weight scale
  `sw` is a single scalar shared across all N — decode the whole `[groups]` vector
  once).
- Vectorize FP8 weight/activation loads (128-wide contiguous) and confirm `tl.dot`
  FP8 path is taken on sm_100 for `BLOCK_M ∈ {16,32}`.
Keep only changes that move the cold-L2 gate.

### D5 — NCU-guided confirmation of the launch-overhead floor *(diagnostic gate)*
Profile the best single-launch variant with `ncu-report-skill` (report under
`kda/profile/`) to confirm the residual span is irreducible launch/scheduler overhead
rather than a recoverable stall or a serialized weight stream. This decides whether
D6 is worth the cost.

### D6 — Stretch: hand-written CuTe-DSL / CUDA single-launch kernel *(high-cost, only if Triton plateaus)*
If Triton's own launch machinery floors the latency above the 1.25× target, a raw
sm_100 kernel with minimal launch overhead (no Triton wrapper, TMA/`cp.async` weight
stream, warp-level FP32 reduction, one launch) directly attacks the fixed-overhead
floor toward 1.3×+. Consult KernelWiki (tcgen05/TMA, split-K semaphore reduction
patterns). Deferred: only pursued if D1–D3 land correct but short of 1.25×, and D5
shows Triton launch overhead is the wall.

### Rejected / out-of-scope
- **Order-dependent atomic-add of the result into a shared FP32 accumulator** — FP32
  add is non-associative, so finish-order variation makes the result
  nondeterministic and risks matched-ratio flakiness (Phase-1 AC-8 explicitly warns).
  Only the **fixed-order** epilogue reduction (D1) is allowed.
- **CUDA-graph capture inside `run()`** — incompatible with the harness per-iteration
  `clone_args`.
- **Any re-export of `w8a8_block_fp8_matmul_deepgemm`** or import of a DeepGEMM/SGLang
  GEMM kernel — violates independence.
- **Warm-L2 / `harness.profile` numbers as a WIN claim** — advisory only.

---

## 4. Concrete sequence

1. **D1 spike:** implement the single-launch semaphore-reduced split-K kernel behind a
   flag; verify correctness (matched-ratio ≥0.999, deterministic across repeats) and
   measure cold-L2 vs the current 2-launch leader. Decide D1 vs D1b.
2. **D2/D3 sweep:** with the winning single-launch design, sweep `split_k` ×
   `num_warps` × `num_stages` on both shapes, cold-L2; keep the fastest correct.
3. **D4:** apply scale/FP8-load micro-opts only if they move the gate.
4. **D5:** NCU-profile the leader; log under `kda/profile/`. If ≥1.25× conservative on
   both shapes is met, stop and promote. Else consider **D6**.
5. Record every measured variant in `kda/benchmark.csv` and `kda/candidates.jsonl`;
   promote only on a fresh `evaluate.py` WIN (exit 0) with the conservative margin.

---

## 5. Acceptance / promotion rules

- **Promote** a variant iff `evaluate.py` (full sweep, `--repeat 5`) reports
  `correct=true` on **both** M=16 and M=32, matched-ratio ≥0.999, no NaN/Inf, and it
  is **faster than the current Phase-1 leader** on the cold-L2 gate. A variant meeting
  **`min_speedup_conservative ≥ 1.25`** on both shapes satisfies the Phase-2 objective.
- **Revise** (keep iterating) a correct-but-not-faster variant, or one that fails only
  at the numeric edge (tighten: strict FP32 accumulate, fixed reduction order, avoid
  premature bf16 rounding).
- **Reject** `INCORRECT` / `REWARD_HACK` / `RUNTIME_ERROR`, any nondeterministic
  reduction, and any dependency on a DeepGEMM/SGLang GEMM kernel.
- **Trust only `evaluate.py`** (CUPTI cold-L2) for verdicts. Prefer `--repeat 5` and
  `CUDA_VISIBLE_DEVICES=3`; the shared B200 can flake a single run under a noisy
  neighbor (Phase-1 saw one such flake) — the median across repeats is the signal.
- **Do not** re-export the baseline, edit `reference.py`/`workload.jsonl`/tolerances/
  harness, and edit **only** `solution.py`. Keep `block_fp8_gemm_torch` as the
  correctness fallback.

---

## 6. Exact validation commands

```bash
cd /home/qinhaiyan/KDA-Exp/worktrees/glm52-index_k_proj_decode
PY=/home/qinhaiyan/Kernel-Harness/.venv/bin/python

# Authoritative gate — correctness + cold-L2 WIN margin (the only verdict):
CUDA_VISIBLE_DEVICES=3 $PY testbench/bin/evaluate.py \
  testbench/tasks/glm52/index_k_proj_decode --max-workloads 1     # fast correctness
CUDA_VISIBLE_DEVICES=3 $PY testbench/bin/evaluate.py \
  testbench/tasks/glm52/index_k_proj_decode --repeat 5            # full sweep + margin
# exit 0 = WIN (faster on every shape); target min_speedup_conservative >= 1.25.
```

---

## 7. Risks & unknowns

1. **Semaphore-reduce reliability in Triton 3.6 (highest).** Cross-CTA visibility /
   ordering and the counter zero-init cost. Mitigation: fixed-order epilogue,
   explicit fence, measure memset cost vs a saved launch; D1b/2-launch fallback if it
   doesn't beat the current leader.
2. **Launch-overhead floor.** Triton's own per-launch cost may sit above the 1.25×
   target even at one launch; D5 confirms, D6 (CUDA/CuTe) is the escape hatch.
3. **Determinism under repeats.** Any reduction reorg must hold matched-ratio ≥0.999
   across `--repeat 5`; keep FP32 accumulate and fixed summation order.
4. **Shared-GPU contention.** Prefer GPU 3 and `--repeat 5`; treat single-run flakes
   as external noise, trust the median.
5. **Reward-hack guards.** Allocate/zero all scratch (partials, semaphore) inside the
   timed `run()`; no global caching, no lazy/stateful output.
```
