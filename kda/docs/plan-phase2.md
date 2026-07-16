# <Plan Title>

## Goal Description
<Clear, direct description of what needs to be accomplished>

## Acceptance Criteria

Following TDD philosophy, each criterion includes positive and negative tests for deterministic verification.

- AC-1: <First criterion>
  - Positive Tests (expected to PASS):
    - <Test case that should succeed when criterion is met>
    - <Another success case>
  - Negative Tests (expected to FAIL):
    - <Test case that should fail/be rejected when working correctly>
    - <Another failure/rejection case>
  - AC-1.1: <Sub-criterion if needed>
    - Positive: <...>
    - Negative: <...>
- AC-2: <Second criterion>
  - Positive Tests: <...>
  - Negative Tests: <...>
...

## Path Boundaries

Path boundaries define the acceptable range of implementation quality and choices.

### Upper Bound (Maximum Acceptable Scope)
<Affirmative description of the most comprehensive acceptable implementation>
<This represents completing the goal without over-engineering>
Example: "The implementation includes X, Y, and Z features with full test coverage"

### Lower Bound (Minimum Acceptable Scope)
<Affirmative description of the minimum viable implementation>
<This represents the least effort that still satisfies all acceptance criteria>
Example: "The implementation includes core feature X with basic validation"

### Allowed Choices
<Options that are acceptable for implementation decisions>
- Can use: <technologies, approaches, patterns that are allowed>
- Cannot use: <technologies, approaches, patterns that are prohibited>

> **Note on Deterministic Designs**: If the draft specifies a highly deterministic design with no choices (e.g., "must use JSON format", "must use algorithm X"), then the path boundaries should reflect this narrow constraint. In such cases, upper and lower bounds may converge to the same point, and "Allowed Choices" should explicitly state that the choice is fixed per the draft specification.

## Feasibility Hints and Suggestions

> **Note**: This section is for reference and understanding only. These are conceptual suggestions, not prescriptive requirements.

### Conceptual Approach
<Text description, pseudocode, or diagrams showing ONE possible implementation path>

### Relevant References
<Code paths and concepts that might be useful>
- <path/to/relevant/component> - <brief description>

## Dependencies and Sequence

### Milestones
1. <Milestone 1>: <Description>
   - Phase A: <...>
   - Phase B: <...>
2. <Milestone 2>: <Description>
   - Step 1: <...>
   - Step 2: <...>

<Describe relative dependencies between components, not time estimates>

## Task Breakdown

Each task must include exactly one routing tag:
- `coding`: implemented by Claude
- `analyze`: executed via Codex (`/humanize:ask-codex`)

| Task ID | Description | Target AC | Tag (`coding`/`analyze`) | Depends On |
|---------|-------------|-----------|----------------------------|------------|
| task1 | <...> | AC-1 | coding | - |
| task2 | <...> | AC-2 | analyze | task1 |

## Claude-Codex Deliberation

### Agreements
- <Point both sides agree on>

### Resolved Disagreements
- <Topic>: Claude vs Codex summary, chosen resolution, and rationale

### Convergence Status
- Final Status: `converged` or `partially_converged`

## Pending User Decisions

- DEC-1: <Decision topic>
  - Claude Position: <...>
  - Codex Position: <...>
  - Tradeoff Summary: <...>
  - Decision Status: `PENDING` or `<User's final decision>`

## Implementation Notes

### Code Style Requirements
- Implementation code and comments must NOT contain plan-specific terminology such as "AC-", "Milestone", "Step", "Phase", or similar workflow markers
- These terms are for plan documentation only, not for the resulting codebase
- Use descriptive, domain-appropriate naming in code instead

## Output File Convention

This template is used to produce the main output file (e.g., `plan.md`).

### Translated Language Variant

When `alternative_plan_language` resolves to a supported language name through merged config loading, a translated variant of the output file is also written after the main file. Humanize loads config from merged layers in this order: default config, optional user config, then optional project config; `alternative_plan_language` may be set at any of those layers. The variant filename is constructed by inserting `_<code>` (the ISO 639-1 code from the built-in mapping table) immediately before the file extension:

- `plan.md` becomes `plan_<code>.md` (e.g. `plan_zh.md` for Chinese, `plan_ko.md` for Korean)
- `docs/my-plan.md` becomes `docs/my-plan_<code>.md`
- `output` (no extension) becomes `output_<code>`

The translated variant file contains a full translation of the main plan file's current content in the configured language. All identifiers (`AC-*`, task IDs, file paths, API names, command flags) remain unchanged, as they are language-neutral.

When `alternative_plan_language` is empty, absent, set to `"English"`, or set to an unsupported language, no translated variant is written. Humanize does not auto-create `.humanize/config.json` when no project config file is present.

--- Original Design Draft Start ---

# KDA Phase-2 Draft — `glm52/moe_gate_proj_prefill` (Occupancy & M=4096 Margin)

**Target:** NVIDIA B200 (sm_100), DP1/TP1/EP32. **Goal of Phase 2:** *increase the
WIN margin on every sweep shape* — especially the weakest, M=4096 — without
regressing correctness or independence. Phase 1 already shipped a correct,
independent, single-launch Triton kernel that beats the DeepGEMM baseline
(geomean ~1.59×). Phase 2 is a pure performance campaign on that kernel.

All numbers below were measured in this worktree on device 3 against the live
`reference.py` oracle (`testbench/bin/evaluate.py ... --repeat 3`) and Nsight
Compute reports under `kda/profile/`.

Only `testbench/tasks/glm52/moe_gate_proj_prefill/solution.py` may be edited.
`reference.py`, `definition.json`, `workload.jsonl`, tolerances, and the harness
must not be modified.

---

## 1. Current shipped state (measured, grounded)

The shipped `solution.py` is a single Triton launch that decodes the packed
UE8M0 scales in-kernel (four exponent bytes per int32, `2^(byte-127)` via a
bit-shift/bitcast), accumulates FP8×FP8 in FP32 with per-128-K block scaling,
consumes `masked_m` on-device to honor the 128-row block-granular write pattern,
and stores BF16 into the provided `out`. Config: `BLOCK_M=64`, `BLOCK_N=128`,
`BLOCK_K=128`, `num_warps=4`, `num_stages=4`.

Authoritative `evaluate.py --repeat 3` (device 3, cold-L2 CUPTI):

| M    | sol_us | base_us | speedup | sp_conservative | useful_tflops | useful/padded util |
|------|--------|---------|---------|-----------------|---------------|--------------------|
| 1024 | 45.86  | 83.01   | 1.810   | 1.789           | 136.1         | 0.242              |
| 2048 | 45.86  | 82.77   | 1.805   | 1.801           | 288.3         | 0.513              |
| 4096 | 73.89  | 90.91   | 1.230   | 1.208           | 351.9         | 0.500              |

**geomean 1.590, min-conservative 1.208.** Correct on all shapes
(`max_abs_err=0.015625`, `matched_ratio=1.0`). This is the baseline Phase 2 must
beat; do not regress below it.

### Shape structure that drives the perf story

- `E=8` local experts, `K=6144` (48 K-blocks of 128), `N=2048`, `layout=1` (masked).
- `Mp = align(max(masked_m),128)`: **M=1024→Mp=128, M=2048→Mp=128, M=4096→Mp=256.**
- Write rows per expert = `ceil(masked_m[e]/128)*128` clamped to `Mp`. At M=4096
  (`masked_m∈[121,138]`) experts write either 128 or 256 rows; blocks with no
  valid token are skipped and left byte-identical to the incoming buffer.
- Baseline latency is nearly flat across a 4× work increase (83→83→91µs) →
  the DeepGEMM baseline is launch/overhead-bound. Our kernel scales with real
  work (46→46→74µs), so **M=4096 is where actual GEMM compute dominates our
  time** and where the low-occupancy penalty bites hardest. M=1024/2048 share
  the same `Mp=128` and land at an identical ~45.9µs — for those two shapes we
  are launch/occupancy-bound, not compute-bound.

---

## 2. Bottleneck diagnosis (NCU, `kda/profile/c1_fused_M1024.ncu-rep`)

| Metric                        | Value   |
|-------------------------------|---------|
| Duration                      | 42.11 µs |
| Registers Per Thread          | **244**  |
| Dynamic Shared Mem Per Block  | **98.83 KB** |
| Block Limit (Registers)       | **2**    |
| Block Limit (Shared Mem)      | **2**    |
| Theoretical Occupancy         | 12.5 %   |
| Achieved Occupancy            | 10.56 %  |
| Waves Per SM                  | 0.86     |
| DRAM Throughput               | 34.6 %   |
| Compute (SM) Throughput       | 33.6 %   |

Device (B200): **148 SMs, 65536 regs/SM, 233 KB shared/SM.**

**Root cause — occupancy is register- and shared-memory-bound, both capped at 2
resident blocks per SM:**

- Registers: `244 regs/thread × 128 threads = 31232 regs/block`;
  `65536 / 31232 = 2.09` → **2 blocks/SM**. To reach 3 blocks needs ≤170
  regs/thread; 4 blocks needs ≤128 regs/thread.
- Shared memory: `2 × 98.83 KB = 198 KB < 233 KB` (fits 2), but `3 × 98.83 =
  296 KB > 233 KB` → **2 blocks/SM**. num_stages=3 (~74 KB) fits 3; num_stages=2
  (~49 KB) fits 4.
- 2 blocks × 4 warps = 8 warps = 12.5 % of the 64-warp SM ceiling. Neither DRAM
  nor SM pipes are saturated (~34 %), so there is not enough concurrency to hide
  memory/MMA latency. **This is a latency-hiding problem, not a compute or
  bandwidth ceiling.**

**Where the registers/smem go:** the FP32 accumulator is `BLOCK_M×BLOCK_N = 64×128
= 8192` floats over 128 threads = **64 fp32 registers/thread for the accumulator
alone**; `num_stages=4` deep-pipelines the FP8 A/B tiles into ~99 KB of shared
memory and inflates live registers. Both are the levers.

---

## 3. Constraints preserved from Phase 1 (non-negotiable)

These must hold for every Phase-2 candidate (they are the AC-1..AC-4 contract
from `kda/docs/plan.md`; Phase 2 keeps them, adds only a performance bar):

- **Correctness:** `evaluate.py` `correct=true` on M∈{1024,2048,4096}
  (matched_ratio ≥ 0.999, atol=0.1/rtol=0.05, no NaN/Inf).
- **Independence (AC-2):** no `deep_gemm.fp8_m_grouped_gemm_nt_masked` /
  `m_grouped_fp8_fp4_gemm_nt_masked` in the `run()` path. `unpack_ue8m0_from_int`
  (data-layout helper, dev-only oracle) remains allowed; the timed kernel decodes
  scales itself.
- **Block-granular write (AC-1.1):** overwrite exactly rows
  `[0, ceil(masked_m[e]/128)*128)` per expert; leave skipped blocks untouched.
  `masked_m` read on-device — no `.item()/.cpu()/.tolist()` of tensor *values* in
  the timed path (AC-4).
- **No result caching across calls** (driver post-timing recheck / `REWARD_HACK`).
- **Single launch is strongly preferred** (Phase-1 win came from collapsing to
  one launch). A candidate may relax this only if it demonstrably wins and stays
  independent + correct (e.g. split-K with a tiny reduction) — this is a
  documented, gated exception, not the default.

---

## 4. Ranked directions (each bounded to ≤5 iterations, NCU + correctness gated)

Every candidate is gated by: (a) `evaluate.py --repeat 3` `correct=true` on all
three shapes, (b) an NCU re-profile recording regs/thread, block-limits, achieved
occupancy, DRAM/SM throughput into `kda/profile/`, and (c) a `kda/benchmark.csv`
row + `kda/candidates.jsonl` entry. **Promote only on a measured, reproduced
speedup improvement over the shipped 1.590 geomean / 1.208 min-conservative** with
no correctness regression. A candidate that lowers occupancy or regresses any
shape is rejected. The FP8 tensor-core codegen must be preserved (see §5).

### D1 — Pipeline / warp sweep (primary, highest confidence)

Sweep `num_stages ∈ {2, 3, 4}` × `num_warps ∈ {4, 8}` with `BLOCK_M=64`,
`BLOCK_N=128` fixed. `num_stages` is the twin lever that lowers **both** shared
memory and live registers simultaneously:

- `num_stages=3` → ~74 KB/block → 3 blocks by smem; check if regs also drop ≤170.
- `num_stages=2` → ~49 KB/block → 4 blocks by smem; check if regs drop ≤128.

On a launch/occupancy-bound small GEMM, a shallower pipeline that raises resident
blocks from 2→3/4 is expected to beat a deep pipeline that stalls at 12.5 %
occupancy. `num_warps=8` spreads the FP32 accumulator over 256 threads (32 acc
regs/thread) — evaluate whether the per-thread register drop offsets the
larger block footprint. Rationale: phase2.md direction 1 + 5.

### D2 — Accumulator-shrink tile sweep (primary)

Attack the 64-register accumulator floor directly: sweep
`BLOCK_N ∈ {64, 128}` × `BLOCK_M ∈ {32, 64, 128}`. `BLOCK_N=64` halves both the
accumulator (32 regs/thread) and the B-tile shared memory, plausibly reaching
3–4 resident blocks. `BLOCK_M=32` similarly shrinks the accumulator and the
A-tile. The interplay with the on-device write mask is already decoupled
(`ROW_ROUND=128` is independent of `BLOCK_M`), so tiles smaller than 128 are safe
for the write pattern. **Hard gate:** re-verify FP8 tensor-core codegen survives
the smaller tile (§5); the Phase-1 note recorded that very small `BLOCK_N` (=32)
lowered `tl.dot` to an f16-upcast `mma.sync` path — acceptable only if it still
wins, but the native `tcgen05` FP8 path at `BLOCK_N∈{64,128}` is preferred.

### D3 — Per-Mp specialized dispatch (primary for M=4096)

M=1024/2048 (`Mp=128`) and M=4096 (`Mp=256`) have different optimal configs: the
first two are launch/occupancy-bound at ~45.9µs, the third is compute-bound at
~74µs. Choose the best `(BLOCK_M, BLOCK_N, num_warps, num_stages)` per `Mp` and
dispatch on `out.shape[1]` (a host read of *shape metadata*, not tensor values —
AC-4 compliant). This lets the M=4096 path pick a higher-occupancy / larger-tile
config tuned for its heavier compute without penalizing the small shapes. Cheap
to implement, directly targets the 1.23× shape. Keep the guarded-recompile
pattern so repeated calls do not re-JIT.

### D4 — Persistent / grouped scheduling for M=4096 (secondary)

At M=4096 the grid is `8 experts × 4 m-blocks × 16 n-blocks = 512` tiles; at 2
blocks/SM × 148 SMs that is ~1.7 waves with a tail, and experts writing only 128
rows launch dead m-blocks that early-return (wasted grid slots). A persistent
kernel with a fixed grid (`k × 148` CTAs) that computes its live `(e, m_block,
n_block)` tiles on-device from `masked_m` — skipping dead blocks entirely rather
than launching-then-returning — can amortize launch overhead and flatten the
wave tail. Medium effort; pursue if D1–D3 leave M=4096 short of 1.4×. Rationale:
phase2.md direction 2.

### D5 — Stretch (only if Triton plateaus)

- **Split-K over K=6144:** small-M under-fills the machine; splitting the 48
  K-blocks across more CTAs raises occupancy. Requires an FP32 scratch +
  reduction (second small launch) — relaxes single-launch, so gated behind a
  demonstrated win and unchanged independence/correctness.
- **CUTLASS 4.5 / CuTe-DSL grouped FP8 with native block scaling + tcgen05/TMEM**
  (phase2.md direction 3–4): highest ceiling, highest effort, requires converting
  DeepGEMM's SF layout to CUTLASS SFA/SFB atoms. Explore only after the Triton
  levers are exhausted. Consult KernelWiki (`kernel-grouped-gemm`,
  `kernel-deepgemm`, `kernel-fused-moe`) and ncu-report-skill first.

**Recommended order:** D1 → D2 → D3 (compose the winners of D1/D2 per-Mp) → D4 →
D5. D1–D3 are cheap Triton config changes with an NCU occupancy signal; D4/D5 are
structural and only justified if the config sweep plateaus.

---

## 5. Feasibility gates (must pass before promoting any candidate)

1. **FP8 tensor-core codegen preserved.** The Phase-1 win depends on Triton
   emitting Blackwell FP8 MMA (`tcgen05.mma.kind::f8f6f4`) for `BLOCK_N∈{64,128}`.
   After any tile/warp change, confirm the compiled kernel still uses FP8 tensor
   cores (inspect PTX/SASS via `TRITON_CACHE_DIR` artifacts or an NCU instruction
   mix / latency signature). If a config silently drops to an f16-upcast
   `mma.sync` path, keep it only if it still wins net; otherwise reject.
2. **Occupancy actually improved.** NCU must show block-limit ≥3 (or a measured
   latency win) for a candidate claiming an occupancy improvement — do not promote
   a config on a latency blip without the occupancy delta to explain it.
3. **Correctness + independence unchanged** (§3), reproduced across ≥2 evaluate
   runs.
4. **No new host-device syncs / no re-JIT per call / no result caching.**

---

## 6. Validation commands

```bash
cd /home/qinhaiyan/KDA-Exp/worktrees/glm52-moe_gate_proj_prefill
PY=/home/qinhaiyan/Kernel-Harness/.venv/bin/python

# Authoritative gate (cold-L2 CUPTI + correctness). Exit: 0=WIN, 1=correct-not-faster, 2=incorrect
CUDA_VISIBLE_DEVICES=3 $PY testbench/bin/evaluate.py testbench/tasks/glm52/moe_gate_proj_prefill --repeat 3

# Drop-in integration check
CUDA_VISIBLE_DEVICES=3 $PY testbench/bin/integrate.py testbench/tasks/glm52/moe_gate_proj_prefill

# Per-shape NCU re-profile (write under kda/profile/)
CUDA_VISIBLE_DEVICES=3 ncu --set full -o kda/profile/<candidate>_M<shape> \
  $PY testbench/bin/evaluate.py testbench/tasks/glm52/moe_gate_proj_prefill --max-workloads 1
```

Fixed device: **`CUDA_VISIBLE_DEVICES=3`.**

---

## 7. Acceptance targets (Phase 2)

- **Must not regress:** every candidate promoted must keep `correct=true` on all
  shapes and land at ≥ the shipped 1.590 geomean / 1.208 min-conservative.
- **Primary target:** geomean **≥1.8×** and **M=4096 ≥1.4×** (from phase2.md).
- **Stretch:** raise NCU achieved occupancy from 10.56 % toward ≥25 % (≥4
  resident blocks) with DRAM or SM throughput climbing accordingly.
- Each promoted candidate: `kda/benchmark.csv` row + `kda/candidates.jsonl`
  entry + NCU report in `kda/profile/`.

---

## 8. Risks & unknowns

1. **Codegen regression on smaller tiles (medium).** Shrinking `BLOCK_N` may drop
   the native FP8 tcgen05 path to a slower f16-upcast MMA. *Mitigation:* the §5
   codegen gate; prefer `BLOCK_N∈{64,128}`; keep the shipped config as fallback.
2. **Occupancy up but latency flat (medium).** More resident blocks help only if
   latency-hiding was the true limiter; if the kernel is actually MMA-issue bound
   at these sizes, occupancy gains may not convert to speedup. *Mitigation:* NCU
   throughput deltas decide promotion, not occupancy alone.
3. **Per-Mp dispatch re-JIT (low).** Two configs = two compiled kernels; ensure
   both are compiled once and cached by config, never per call, and never cache
   *results*. AC-4 host read is shape metadata only.
4. **M=4096 stays compute-heavy (medium).** If D1–D3 plateau below 1.4×, the win
   requires D4/D5 (persistent scheduling / split-K / CUTLASS), which are higher
   effort and relax single-launch — gated behind a demonstrated net win.
5. **Reward-hack tripwires (low, hard-fail).** No caching, real `torch.Tensor`,
   never patch the timer; driver re-checks post-timing.
6. **Padded-row NaN/Inf (low).** Skipped blocks must stay equal to the finite
   incoming buffer; never write non-finite into padding.

--- Original Design Draft End ---
