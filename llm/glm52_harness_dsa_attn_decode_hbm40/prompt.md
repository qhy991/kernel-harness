# KDA-Pilot-Exp: GLM-5.2 dsa_attn_decode — strictly >40% HBM

Run a fresh KDA-Pilot + Humanize RLCR campaign on one idle NVIDIA B200 using
the frozen Kernel-Harness `glm52/dsa_attn_decode` contract and API billing.

## Target

- Math: BF16 sparse MLA: `q[M,64,576]` attends top-2048 rows of
  `kv[65536,1,576]` and returns `out[M,64,512]`.
- Baseline/oracle: `sgl_kernel.flash_mla.flash_mla_sparse_fwd`.
- Frozen shapes: M in {16, 32}; S=65536.
- Hard target: **strictly greater than 40% B200 HBM utilization on both shapes**.
- Stretch target: >=45% on both; denominator 8.0 TB/s.

| M | bytes_hbm | strict 40% ceiling | 45% stretch |
|---:|---:|---:|---:|
| 16 | 40,108,032 | `<12.533760 us` | `<11.141120 us` |
| 32 | 80,216,064 | `<25.067520 us` | `<22.282240 us` |

Equality with 40% misses. A normal Harness WIN is insufficient.

## Measured baseline

Measured 2026-07-19 on idle B200 GPU 3, Kernel-Harness `7d79e5e`:

| M | candidate | reference | HBM utilization | correctness |
|---:|---:|---:|---:|---|
| 16 | 45.488 us | 45.607 us | 11.02% | PASS, calc_diff 0 |
| 32 | 46.952 us | 46.992 us | 21.36% | PASS, calc_diff 0 |

Seed SHA-256:
`9960b32616270535c916a2e110f5f57c0ee1dd05f0f5aa4e4be986be031533c4`.

## Required strategy

Apply `BL-20260716-mla-occupancy-wall`,
`BL-20260719-single-kernel-span-floor`, and
`BL-20260716-retarget-overwrites-solution`.

1. Copy/hash seed and reproduce baseline on the selected idle GPU.
2. Measure single-kernel/main-kernel floor and NCU profile the frozen
   `flash_mla_sparse_fwd`: indexed gather traffic, waves/SM, occupancy,
   tcgen05/TMEM utilization, softmax pipeline and epilogue.
3. Treat source optimization as a first-class option whenever profiler/floor
   shows headroom:
   - Task-local CUDA C++ / CuTe-DSL sparse MLA in `candidate/`, using tcgen05,
     TMEM, indexed/cp.async gather, single-gather fusion, warp specialization,
     persistent scheduling, tile/pipeline/epilogue changes.
   - Optional isolated FlashMLA / `sgl-kernel` fork loaded only by candidate.
     Never replace Kernel-Harness `.venv` stock packages; oracle stays frozen.
   - One source mechanism per attempt, with build provenance and rollback.
4. Do not repeat pure Triton occupancy-wall directions unless new profiler
   evidence specifically overturns them. Avoid multi-kernel designs that
   duplicate KV gather.
5. Keep attempt DAG and preserve fastest correct candidate.

## Hard rules

- Never edit shared Kernel-Harness; task-local source and isolated backend forks
  are allowed.
- Preserve q/kv/indices, topk, shapes, byte model, peaks, oracle, BF16 output,
  timing protocol and tolerances.
- Stateless per call; no cached gathered KV/results, input mutation, precomputed
  output, timer manipulation, host exploit, or fallback as target proof.
- Protect independent solution: retarget/build steps must not overwrite the
  candidate implementation (`BL-20260716-retarget-overwrites-solution`).
- TARGET MET requires three complete authoritative idle-GPU gates and
  per-shape medians strictly above 40%.
- If unreachable, produce independently reviewed no-go with measured floors,
  NCU evidence, best correct candidate and attempt DAG.

## Required artifacts

- `candidate/`, `docs/run_log.md`, `docs/results.md`, `docs/attempt_dag.md`.
- Raw NCU/nsys, source patches/fork commits/build provenance, three-gate
  confirmation, and layer-swap acceptance when applicable.

## Humanize commands

```text
/humanize:start-rlcr-loop .humanize/kernel-agent/refined-plan.md \
  --skip-quiz --claude-answer-codex --max 12 \
  --codex-model gpt-5.5:xhigh --codex-timeout 5400
```

Use the exact `--base-branch` printed by the launcher.
