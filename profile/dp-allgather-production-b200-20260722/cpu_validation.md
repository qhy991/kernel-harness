# CPU validation

Validated on 2026-07-22 from Kernel-Harness source/oracle revision `522a3b8`
plus atomic-launcher hardening revision
`05d058547495be9c3c4e431fbf86b4415678cf29`, and the isolated clean SGLang
worktree at `f93f8867b4bc124c9809c9110ec7361ed11b6b4a`.

## Passed

- `serving_native/selftest.py`: 41 fixed workloads.
- All eight relevant `--describe` contracts: TP8/TP4 decode M16/M32,
  default SUM_LEN prefill, and MAX_LEN prefill alternate.
- Launcher `--dry-run` before and after the task name; neither form launches
  ranks.
- Twenty-one focused unit tests: eight candidate/helper contracts (including
  graph-mode c10d fail-closed behavior), ten fail-closed
  oracle/raw-pair/provenance tests, two Nsight interpretation/process-correlation
  tests, and one atomic-intent lock inheritance test covering both TP4 launchers.
- `testbench/bin/selftest.py`: 24 tasks, zero problems.
- Python compilation, shell syntax, JSON validation, raw-pair recomputation and
  three-session-oracle tests, and `git diff --check`.
- Campaign scripts pin the isolated venv, production engine NCCL/CUDA defaults,
  non-symmetric storage, and default-prefill gatherv-off policy; candidate
  applicability/fallback and expected-versus-observed backends remain separate.
- TP4 and external TP8 launchers export hashed topology and GPU snapshot paths;
  the oracle rejects missing/mismatched B200 ranks, frozen environment, NCCL
  version, import paths, clean session-start status, or topology identity.
- SGLang worktree remained clean at
  `f93f8867b4bc124c9809c9110ec7361ed11b6b4a`.

## Repository-wide verifier caveat

The final CPU-only `testbench/bin/verify_harness.py` run reached its configured-venv
mirror check, where `sync_glm52_tasks.py --check` reported all 48 generated
`problem.json`/`README.md` mirrors stale because CUDA was unavailable and tensor
tables were omitted. Those files predate this goal, were clean at the starting
revision, are forbidden for this task, and were not edited. The normal pointer
audit also reported the absent ignored `runs/index.jsonl` corpus. The
CUDA-visible verifier was included after the planned combined diagnostic but
never started: repeated attempts in a bounded required-wrapper retry loop returned
busy exit 75 and no run directory was created. This local validation gap is
recorded in `manifest.json` and `paired_summary.md`; no GPU visibility was
bypassed and the untouched generated mirrors were not modified. The final
standalone attempt is preserved in `scheduler/final-locked-retry.log` and
likewise exited 75 before any diagnostic or CUDA-visible verifier could start.
