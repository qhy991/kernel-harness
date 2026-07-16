# Plan — GLM-5.2 `index_k_proj_decode` Phase 2: Raise the WIN Margin to ≥1.25×

> **Cross-review note:** Codex first-pass analysis (`ask-codex.sh`) was **unavailable** in
> this environment (blocked by the data-exfiltration policy on the external endpoint).
> Per the gen-plan Codex-availability fallback, this plan was produced with **Claude-only
> planning**; the first-pass critique below was authored by Claude in Codex's stead, so
> cross-review confidence is reduced. Human review remains available before the RLCR loop.

## Goal Description

Phase 1 shipped a **WIN** for `testbench/tasks/glm52/index_k_proj_decode/solution.py`:
an independent split-K FP8 block-scaled GEMM (`split_k=16`, fp16 partials into a
`[16,M,128]` scratch) followed by a **second** single-CTA Triton reduction kernel
(FP32 accumulate, bf16 cast). Two launches, deterministic, no atomics. Fresh
authoritative gate (`evaluate.py --repeat 5`, CUPTI cold-L2, GPU 3):

| Shape | sol_us | base_us | speedup | conservative | max_rel_err |
|-------|--------|---------|---------|--------------|-------------|
| M=16  | 11.39  | 13.60   | 1.194   | 1.188        | 7.8e-03     |
| M=32  | 11.98  | 13.66   | 1.140   | **1.130**    | 9.8e-03     |

`min_speedup_conservative = 1.130` (binding at M=32).

Phase 2 must **raise the conservative WIN margin to a target of ≥1.25× on both
shapes** (stretch toward 1.30×+) while **preserving** correctness, determinism, and
independence. The op is empirically **launch/scheduling-overhead bound**: roofline
shows ~1% HBM utilization, both kernels' device self-time is sub-µs, and the entire
~11.4 µs CUPTI span is per-launch fixed cost plus the inter-launch gap **split across
two launches**. The dominant lever is therefore **collapsing the two launches into
one**. To clear 1.25× we must shave ≈1.0 µs at M=32 (≤10.93 µs) and ≈0.5 µs at M=16
(≤10.88 µs); for 1.30× both must reach ≈10.5 µs.

The existing WIN is the floor: no candidate may regress correctness or fall back below
exit-0 (`speedup > 1.0` on every shape). Only `solution.py` is edited.

## Acceptance Criteria

Following TDD philosophy, each criterion lists positive tests (expected to PASS when
the criterion is met) and negative tests (expected to be rejected when the
implementation is correct). "Gate" = `PY=/home/qinhaiyan/Kernel-Harness/.venv/bin/python;
CUDA_VISIBLE_DEVICES=3 $PY testbench/bin/evaluate.py testbench/tasks/glm52/index_k_proj_decode`.

- AC-1: **Correctness and determinism are never regressed.**
  - Positive Tests:
    - Every promoted candidate reports `correct=true`, matched-ratio ≥ 0.999, no
      NaN/Inf, output dtype `bfloat16` shape `[M,128]` on CUDA, on **both** M=16 and
      M=32 under `Gate --repeat 5`.
    - Results are deterministic across the 5 repeats (no matched-ratio variance from
      reduction reordering); the reduction sums partials in a **fixed index order** with
      FP32 accumulation.
  - Negative Tests:
    - A variant using order-dependent atomic-add of the result into a shared FP32
      accumulator (finish-order-dependent, non-associative → nondeterministic) is
      rejected even if a single run passes.
    - Any variant returning `INCORRECT`, `REWARD_HACK`, or `RUNTIME_ERROR` is rejected.
    - A variant that reads sibling split-K partials before they are guaranteed visible
      (missing cross-CTA fence/ordering) and intermittently mismatches is rejected.

- AC-2: **The existing WIN is preserved as the floor.**
  - Positive Tests:
    - The shipped `run()` at all times routes to a variant that passes the Gate at exit
      0 (`speedup > 1.0` on both shapes); the Phase-1 two-launch split-K=16 path remains
      available (e.g. behind an env flag or as a retained function) as a correctness/perf
      fallback.
  - Negative Tests:
    - Promoting a variant that is slower than the current Phase-1 leader on the cold-L2
      Gate, or that drops below exit 0, is rejected.

- AC-3: **Single-launch fusion removes the second (reduction) launch and is measurably faster.**
  - Positive Tests:
    - A single-launch split-K variant (in-kernel cross-CTA reduction) passes the Gate on
      both shapes and is **faster than the Phase-1 two-launch leader** on cold-L2
      (`--repeat 5` median), with the counter/scratch allocated **inside** the timed
      `run()`.
    - The launch count observed for `run()` in a profiler drops from 2 to 1 (plus at
      most one lightweight memset for a semaphore counter, if unavoidable).
  - Negative Tests:
    - A single-launch design whose semaphore counter zero-init (memset launch) erases
      the saved-launch gain — i.e. it is **not faster** than the two-launch leader — is
      not promoted (kept only as evidence; the two-launch leader stays).
    - A single-launch design that is faster but intermittently incorrect (stale-partial
      read) is rejected until the ordering is fixed.

- AC-4: **Bounded tuning is measured on the authoritative cold-L2 gate, never warm-L2.**
  - Positive Tests:
    - `split_k ∈ {8,12,16,24}` (divisors of 48) × `num_warps ∈ {2,4,8,16}` ×
      `num_stages ∈ {1,2,3,4}` are swept for the winning launch structure; the fastest
      **correct** configuration is kept, with all measurements from `evaluate.py`
      (CUPTI cold-L2), logged in `kda/benchmark.csv` and `kda/candidates.jsonl`.
    - Scale-load / FP8-load micro-optimizations (D4) are kept only if they move the
      cold-L2 Gate.
  - Negative Tests:
    - A configuration selected on `harness.profile` (warm-L2) advisory numbers, or a
      WIN margin quoted from warm-L2, is rejected.
    - A `split_k` value that does not divide 48 is rejected.

- AC-5: **Phase-2 target margin (directional).**
  - Positive Tests:
    - The promoted leader reports `min_speedup_conservative ≥ 1.25` on both shapes under
      `Gate --repeat 5` (exit 0). Reaching ≥1.30× is a stretch bonus.
    - If 1.25× is not reached after the bounded Triton exploration, the fastest correct
      variant that still beats the Phase-1 leader is promoted, and an NCU-backed
      explanation (D5) of the launch-overhead floor is recorded to justify whether the
      stretch CUDA/CuTe path (D6) is warranted.
  - Negative Tests:
    - Declaring the Phase-2 objective met without a fresh `evaluate.py --repeat 5`
      per-shape conservative margin ≥ 1.25 is rejected.
    - Claiming a margin from a single flaky run (shared-GPU contention) rather than the
      repeat median is rejected.

- AC-6: **Process hygiene and edit boundaries.**
  - Positive Tests:
    - Only `testbench/tasks/glm52/index_k_proj_decode/solution.py` is edited; NCU
      artifacts live under `kda/profile/`; each candidate logged in
      `kda/candidates.jsonl`, each measured run in `kda/benchmark.csv`.
    - `run()` keeps the exact signature `run(x_fp8, x_scale, w_fp8, w_scale)` and returns
      a `bfloat16 [M,128]` CUDA tensor; `grep` shows no DeepGEMM/SGLang GEMM kernel call.
  - Negative Tests:
    - Edits to `reference.py`, `workload.jsonl`, tolerances, or `testbench/harness/*` are
      rejected.
    - Re-exporting `w8a8_block_fp8_matmul_deepgemm` (or any DeepGEMM/SGLang GEMM) as the
      body of `run()` is rejected.
    - CUDA-graph capture inside `run()` (incompatible with per-iteration `clone_args`) is
      rejected.

## Path Boundaries

The numeric contract (I/O layout, dtypes, tolerance, oracle) is **fixed** by the task;
only the internal kernel structure is a free choice. The Phase-1 WIN is the immovable
floor.

### Upper Bound (Maximum Acceptable Scope)
A single-launch split-K FP8 GEMM with deterministic in-kernel cross-CTA reduction
(CUTLASS-style semaphore, fixed-order epilogue) becomes the kernel of record, tuned
over `split_k`/`num_warps`/`num_stages` and light scale/FP8-load micro-opts, reaching
`min_speedup_conservative ≥ 1.25` on both shapes, all measured via `evaluate.py` and
logged; an NCU report characterizes the residual launch-overhead floor. A hand-written
CuTe-DSL/CUDA single-launch kernel (D6) is explored **only** if Triton plateaus below
1.25× and NCU confirms Triton launch overhead is the wall.

### Lower Bound (Minimum Acceptable Scope)
The Phase-1 two-launch split-K=16 WIN is retained and not regressed; at minimum a
correct single-launch variant that beats the Phase-1 leader on cold-L2 is promoted,
improving the margin even if it lands short of 1.25×, with the shortfall explained by
an NCU-backed launch-overhead analysis.

### Allowed Choices
- Can use: Triton (native FP8 `tl.dot` on sm_100); a single-launch split-K with a
  deterministic fixed-order cross-CTA reduction coordinated by an atomic semaphore
  counter + proper release/acquire fence; FP32 accumulation; fp16 partials; retained
  Phase-1 two-launch path as fallback; the pure-torch `block_fp8_gemm_torch` as a
  correctness fallback; `ncu-report-skill` for profiling; a hand-written CuTe-DSL/CUDA
  kernel **only** as the deferred stretch (D6).
- Cannot use: calling `w8a8_block_fp8_matmul_deepgemm` or any DeepGEMM/SGLang GEMM
  kernel as the body of `run()`; editing `reference.py`, `workload.jsonl`, tolerances,
  or the harness; order-dependent atomic-add of the result (nondeterministic);
  CUDA-graph capture inside `run()`; global/persistent output or scratch caching (a
  reward-hack); warm-L2 numbers as a WIN verdict.

## Feasibility Hints and Suggestions

> Reference only — conceptual, not prescriptive.

### Conceptual Approach

Single-launch split-K with a semaphore-coordinated epilogue (D1), the primary lever:
```
grid = (split_k,)                              # one CTA per K-slab, one launch
each CTA sid:
    acc = 0 (fp32)
    for each of its GROUPS_PER_SPLIT K-groups:
        dot = tl.dot(x_fp8_tile, w_fp8_tile)   # FP8 tensor core
        acc += dot * (sx_group * sw_group)     # in-kernel ue8m0 reconstruct, fp32
    store acc -> partial[sid]  (fp16 or fp32), then a release fence
    last = atomic_add(counter, 1, sem="release") + 1   # counter alloc'd in run()
    if last == split_k:                        # last arriver does the reduce
        acquire fence
        out_acc = 0 (fp32)
        for s in range(split_k):               # FIXED order -> deterministic
            out_acc += load(partial[s])
        store out_acc.to(bf16) -> out
```
Key correctness points: the reduction order is fixed by index (not finish order), so
the result is deterministic; the semaphore only decides *which* CTA runs the epilogue,
not the *order* of summation. Cross-CTA visibility must be guaranteed by a
release-on-store / acquire-before-reduce fence. The counter must be allocated and
zeroed **inside** `run()` (no global state); measure whether the tiny memset cost is
below the saved reduction-launch cost — if not, fall back to D1b or keep the two-launch
leader.

Fallback if the semaphore is unreliable in Triton 3.6 (D1b): a single launch where the
designated CTA spins on the counter until all partials are written, then reduces;
accept only if correct and faster than the two-launch design.

Retain the Phase-1 two-launch split-K=16 path (behind `KDA_INDEX_K_SPLIT_K` or an
analogous flag) and the pure-torch `block_fp8_gemm_torch` as fallbacks throughout.

### Relevant References
- `testbench/tasks/glm52/index_k_proj_decode/solution.py` — the shipped split-K kernel
  source string (`block_fp8_gemm_splitk_kernel`, `reduce_partials_kernel`), the in-kernel
  ue8m0 reconstruction (`e << 23` bitcast to fp32), and the `_load_kernel_module` shim
  that materializes the Triton source into a real importable module.
- `testbench/tasks/glm52/index_k_proj_decode/reference.py` — oracle + input layout
  (`get_inputs` pads M to `get_tma_aligned_size(M,4)`; column-major ue8m0 scales).
- `testbench/harness/driver.py`, `timing.py`, `reward_hack.py` — CUPTI cold-L2 span,
  `clone_args`, and lazy/stateful/monkey-patch rejection.
- KernelWiki (via Skill) — Blackwell split-K semaphore reduction, tcgen05/TMA patterns,
  Triton cross-CTA atomics/fences on sm_100.
- `ncu-report-skill` — B200/sm_100 kernel profiling for D5.

## Dependencies and Sequence

### Milestones
1. Baseline confirmation and floor characterization (AC-1, AC-2).
   - Phase A: re-verify the Phase-1 WIN via `evaluate.py --repeat 5` (done this session:
     min conservative 1.130); record fresh numbers.
   - Phase B: measure the single-launch overhead floor (e.g. a trivial one-launch kernel)
     to bound the achievable target and confirm 1.25× is plausibly reachable at 1 launch.
2. Single-launch fusion (AC-3).
   - Step 1: implement the semaphore-coordinated single-launch split-K kernel (D1) behind
     a flag; prove correctness + determinism across repeats and cross-CTA ordering.
   - Step 2: Gate it; compare cold-L2 vs the two-launch leader; decide D1 vs D1b; keep the
     faster correct design; measure the semaphore-counter memset cost.
3. Bounded tuning (AC-4).
   - Step 1: sweep `split_k` × `num_warps` × `num_stages` for the winning structure on
     both shapes (cold-L2); keep the fastest correct.
   - Step 2: apply D4 scale/FP8-load micro-opts only if they move the Gate.
4. Target check and stretch decision (AC-5).
   - Step 1: NCU-profile the leader (D5); log under `kda/profile/`.
   - Step 2: if `min_speedup_conservative ≥ 1.25` on both shapes, promote and stop; else
     promote the fastest correct variant that beats the Phase-1 leader and decide whether
     the CuTe/CUDA stretch (D6) is warranted from the NCU floor evidence.

Dependencies: M2 depends on M1's floor characterization; M3 depends on a correct M2
structure; M4 depends on M3. The Phase-1 two-launch WIN and the pure-torch path remain
correctness fallbacks throughout.

## Task Breakdown

Each task carries exactly one routing tag (`coding` = Claude implements; `analyze` =
Codex via `/humanize:ask-codex`).

| Task ID | Description | Target AC | Tag | Depends On |
|---------|-------------|-----------|-----|------------|
| task1 | Re-verify Phase-1 WIN (`evaluate.py --repeat 5`); record fresh per-shape conservative margins | AC-1, AC-2 | coding | - |
| task2 | Measure the single-launch overhead floor (trivial one-launch kernel) to bound the achievable target and confirm 1.25× feasibility | AC-3, AC-5 | coding | task1 |
| task3 | Analyze Triton 3.6 cross-CTA atomic/fence semantics on sm_100 (release/acquire visibility) and the CUTLASS-style semaphore split-K reduction pattern; confirm determinism strategy | AC-1, AC-3 | analyze | task2 |
| task4 | Implement the single-launch semaphore-coordinated split-K kernel (D1) behind a flag; fixed-order fp32 reduce; counter allocated in `run()` | AC-1, AC-3 | coding | task3 |
| task5 | Gate D1 on both shapes; compare cold-L2 vs two-launch leader; measure semaphore memset cost; decide D1 vs D1b vs keep-two-launch | AC-2, AC-3, AC-4 | coding | task4 |
| task6 | Sweep `split_k` × `num_warps` × `num_stages` for the winning structure (cold-L2); keep fastest correct; log evidence | AC-4 | coding | task5 |
| task7 | Apply D4 scale/FP8-load micro-opts; keep only Gate-moving changes | AC-4 | coding | task6 |
| task8 | NCU-profile the leader (D5); record floor analysis under `kda/profile/`; decide on D6 stretch | AC-5 | coding | task7 |
| task9 | Assess whether a hand-written CuTe-DSL/CUDA single-launch kernel (D6) can clear 1.25× if Triton plateaus; scope tradeoffs | AC-5 | analyze | task8 |

## Claude-Codex Deliberation

### Agreements
- (Claude-only; Codex first-pass unavailable in this environment.) The op is
  launch/scheduling-overhead bound, not FLOP/BW bound; collapsing two launches into one
  is the dominant lever.
- Correctness/determinism and the existing WIN are non-negotiable floors; the reduction
  must sum partials in a fixed index order with FP32 accumulation.
- Verdicts come only from `evaluate.py` (CUPTI cold-L2); warm-L2 is advisory.

### Resolved Disagreements
- None recorded through iterative convergence: `--direct` mode skips the second-Codex
  convergence loop, and the first-pass Codex call was unavailable (data-exfiltration
  policy). The self-critique surfaced the semaphore-visibility and counter-memset risks,
  which are captured as AC-1/AC-3 negative tests and as Pending User Decisions rather
  than as resolved disagreements.

### Convergence Status
- Final Status: `partially_converged` (direct mode; Codex cross-review unavailable).
  Human review remains available before the RLCR loop.

## Pending User Decisions

- DEC-1: Is the **1.25× conservative margin** a hard requirement or a directional target?
  - Claude Position: Treat ≥1.25× as a **directional target** (per the Phase-2 prompt
    wording "target ≥1.25×", "explore headroom toward 1.3×+"); the **hard** requirement is
    not regressing the existing WIN (correct, exit 0, ≥ Phase-1 leader latency). If 1.25×
    is not reached after bounded Triton work, promote the fastest correct improvement and
    justify the floor with NCU evidence.
  - Codex Position: N/A - open question (Codex first-pass unavailable).
  - Tradeoff Summary: Treating 1.25× as hard risks discarding a real improvement that
    lands at, say, 1.20×; treating it as directional risks stopping short of the goal.
    Autonomously proceeding with "directional target, do-not-regress-WIN hard floor".
  - Decision Status: PENDING (override to make 1.25× a hard gate if desired).
- DEC-2: Is the hand-written **CuTe-DSL/CUDA single-launch kernel (D6)** in scope for
  Phase 2, or should Phase 2 stay Triton-only?
  - Claude Position: Keep D6 **deferred/stretch** — pursue only if D1–D3 land correct but
    short of 1.25× and NCU (D5) shows Triton launch overhead is the wall.
  - Codex Position: N/A - open question (Codex first-pass unavailable).
  - Tradeoff Summary: D6 has the highest headroom (bypasses Triton's launch machinery)
    but the highest implementation/correctness cost; Triton-only is lower-risk but may
    plateau above target. Autonomously proceeding with D6 deferred.
  - Decision Status: PENDING (override to admit or forbid D6 explicitly).
- DEC-3: The semaphore-coordinated single-launch design (D1) depends on Triton 3.6
  providing reliable cross-CTA release/acquire visibility. If it does not, D1b (spin) or
  keeping the two-launch design are the fallbacks.
  - Claude Position: Attempt D1; fall back to D1b, then to the retained two-launch leader,
    accepting whichever is correct and fastest on the cold-L2 Gate.
  - Codex Position: N/A - open question (Codex first-pass unavailable).
  - Tradeoff Summary: A single launch is the biggest lever but the cross-CTA fence is the
    top correctness risk; the fallback chain guarantees no regression.
  - Decision Status: PENDING (informational; resolved automatically by the Gate).

## Implementation Notes

### Code Style Requirements
- Implementation code and comments must NOT contain plan-specific terminology such as
  "AC-", "Milestone", "Step", "Phase", "D1", "task", or similar workflow markers.
- These terms are for plan documentation only, not for the resulting codebase.
- Use descriptive, domain-appropriate naming in code (e.g. `fused_splitk_reduce_kernel`,
  `semaphore_counter`, `reconstruct_ue8m0_scale`).

### Additional Notes
- Only `run(x_fp8, x_scale, w_fp8, w_scale)` is imported and timed; keep that exact
  signature and return a `bfloat16 [M,128]` CUDA tensor. The candidate's own `get_inputs`
  is never called.
- Guard the reward-hack checks: allocate/zero any output, partial, or semaphore buffer
  inside the timed `run()`; never cache globally or go lazy under timing (the driver
  re-verifies against the oracle after timing).
- The harness `exec`-s this file's source, so Triton kernels must be materialized into a
  real importable module (the existing `_load_kernel_module` shim) — extend that source
  string, do not add a second edited task file.
- Prefer `CUDA_VISIBLE_DEVICES=3` and `--repeat 5`; the shared B200 can flake a single
  run under a noisy neighbor — trust the repeat median.
- DeepGEMM JIT warmup adds a one-time cost on the first `evaluate.py`; ignore warmup,
  trust the median.

--- Original Design Draft Start ---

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

--- Original Design Draft End ---
