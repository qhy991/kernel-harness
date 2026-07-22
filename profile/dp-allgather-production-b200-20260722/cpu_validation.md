# CPU validation

Validated on 2026-07-22 from the isolated worktrees.

## Passed

- `serving_native/selftest.py`: 41 fixed workloads.
- All eight relevant `--describe` contracts: TP8/TP4 decode M16/M32,
  default SUM_LEN prefill, and MAX_LEN prefill alternate.
- Launcher `--dry-run` before and after the task name; neither form launches
  ranks.
- Candidate/helper unit tests: seven tests covering caller-output c10d, native
  PyNCCL, grouped broadcasts, unavailable-communicator and wrong-family stock
  fallback, plus nearest-rank distribution labels.
- `testbench/bin/selftest.py`: 24 tasks, zero problems.
- Python compilation, shell syntax, JSON validation, summary-program schema-2
  and three-session-oracle smoke tests, and `git diff --check`.
- Campaign scripts pin the isolated venv, production engine NCCL/CUDA defaults,
  non-symmetric storage, and default-prefill gatherv-off policy; candidate
  applicability/fallback and expected-versus-observed backends remain separate.
- SGLang worktree remained clean at
  `f93f8867b4bc124c9809c9110ec7361ed11b6b4a`.

## Repository-wide verifier caveat

The CPU-only `testbench/bin/verify_harness.py` run reached its configured-venv
mirror check, where `sync_glm52_tasks.py --check` reported all 48 generated
`problem.json`/`README.md` mirrors stale because CUDA was unavailable and tensor
tables were omitted. Those files predate this goal, were clean at the starting
revision, are forbidden for this task, and were not edited. The normal pointer
audit also reported the absent ignored `runs/index.jsonl` corpus. The verifier
must be rerun under the required GPU lock before final evidence is committed;
no GPU visibility was bypassed to make this CPU run pass.
