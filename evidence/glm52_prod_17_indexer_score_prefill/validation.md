# Validation log

## CPU-only structural gates

- `python3 testbench/bin/selftest.py`: PASS, 24 tasks and zero problems.
- `SGLANG_ROOT=<isolated-sglang> .venv/bin/python serving_native/selftest.py`:
  PASS, 52 fixed workloads after adding the mixed containing-region scopes.
- `python3 -m py_compile` for the new workload, candidate, and evidence
  drivers: PASS.
- `bash -n` for the single-GPU, mixed-confirmation, and four-GPU scripts:
  PASS.
- `git diff --check`: PASS.
- First campaign status: 72 recorded commands, all exit 0.
- First campaign and profiler SHA-256 manifests: PASS after verification.

## Repository-wide verifier

`python3 testbench/bin/verify_harness.py` exits 1 at the pre-existing generated
task projection check. Its independent checks pass:

- harness Python compilation;
- 24-task structural selftest;
- knowledge lint (12 existing entries at the time);
- knowledge index freshness;
- knowledge distillation freshness;
- scoped `git diff --check`;
- result audit sweep (zero invalid).

The failure is `sync_glm52_tasks.py --check`: without CUDA it omits generated
tensor tables and reports all 24 forbidden generated `problem.json`/README
pairs stale (48 files). The pointer audit also reports the pre-existing
missing `runs/index.jsonl`. This goal did not edit or regenerate any forbidden
task metadata, oracle, timing, or pointer file.

## Result-audit applicability

No frozen synthetic `result.json` is used or cited by this production goal.
The measurements are serving-native paired JSON files with their own raw
sample arrays, runtime metadata, source snapshots, and checksum manifests;
`audit_result.py` is therefore not applicable to them. The frozen
`index_score_prefill` task remains untouched.

## GPU gates

The initial exact baseline/source-attempt campaign and all profilers completed
under one flexible-GPU lease. The mixed-context confirmation and the
independent four-rank diagnostic are recorded below when their scheduled
wrapper invocations complete.
