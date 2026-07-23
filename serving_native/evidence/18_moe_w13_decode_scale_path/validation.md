# Final validation

Validated on 2026-07-23 from Kernel-Harness
`e1cca52fd85ef84930fd91192b985b6cb5f7a8f4` and clean SGLang
`f93f8867b4bc124c9809c9110ec7361ed11b6b4a`.

## CPU and artifact checks

- `serving_native/selftest.py`: 53 fixed workloads, pass.
- `testbench/bin/selftest.py`: 24 tasks, zero problems.
- Python compilation: runner, workloads, selftest, graph check, profiler
  helpers, and all goal-18 reducers, pass.
- Shell syntax: component, profiler, EP4, profile-recovery, and external EP8
  scripts, pass.
- SGLang registered-kernel no-GPU tests: 9/9 pass.
- Knowledge lint: 13 entries, zero problems.
- Knowledge index: zero stale.
- Knowledge distillation: up to date.
- Strict persisted summaries: 30 component groups, 10 EP4 timing groups, 16
  EP4 Nsys rank-windows, and 10 component Nsys reports, all `passed=true` with
  zero errors.
- SHA validation: 336 component files, 144 Nsys/NCU files, and 123 EP4 files,
  all pass `sha256sum -c`.
- `git diff --check`: pass.
- Kernel-Harness and SGLang worktrees: clean before the final verifier.
- Stock policy audit: `SGLANG_GLM52_OPT` and
  `SGLANG_GLM52_ENV_FILE` unset; default and repository runtime env files
  absent.

## Locked harness verifier

The first final-verifier request exited 75 without launching work because an
external CUDA process owned the lane. The retry ran only through
`with_all_gpus_lock.sh`, acquired physical GPUs 0--3, and exited 0:

```text
24 task dirs are in sync with glm52_ops
audit sweep: audited=0 invalid=0 official=0 provisional=0
pointer audit: index_rows=0 latest_files=0 stale_index=0 stale_latest=0 malformed=1 mismatched=0
pointer audit first problem: runs/index.jsonl is missing
```

The pointer finding is the verifier's normal advisory lane. This goal
intentionally did not run the unrelated frozen `moe_gate_proj_decode` task,
cites no frozen `result.json`, and therefore has no run pointer or
`audit_result.py` record to claim. It does not weaken the persisted
serving-native or profiler evidence.

## External acceptance

TP8/DP8/EP8 graph/overlap and exact FP8 SGLang server validation remain
externally blocked by the four-GPU host and absent FP8 checkpoint. They were
not relabeled or weakened; stock fallback remains active.
