# Validation log

Date: 2026-07-22. Commands were run from the isolated Kernel-Harness or SGLang
worktree. GPU commands set `CUDA_VISIBLE_DEVICES=3`; no delegated task ran GPU
work.

| Check | Result |
|---|---|
| `python3 testbench/bin/brief.py dsa_prefill_attn` | completed before kernel work; no prior reproducible run/recipe |
| `.venv/bin/python testbench/bin/check_env.py` | passed; B200 SM100, one visible device, required packages imported |
| `python3 testbench/bin/selftest.py` | passed: 24 tasks, 0 problems |
| `.venv/bin/python serving_native/selftest.py` | passed: 42 fixed workloads |
| `python3 testbench/bin/verify_harness.py` | passed structural, task-sync, knowledge, and audit checks; missing historical `runs/index.jsonl` reported as advisory pointer drift |
| Python compilation of modified serving files | passed |
| SGLang source-trial `git diff --check` and Python compilation | passed |
| Direct execution of `test_glm52_opt_registry.py` test functions | passed: 11/11; `pytest` was not installed in the isolated venv |
| Three authoritative stock-vs-stock paired runs | completed, 60 pairs total |
| Three authoritative source-trial paired runs | correctness passed, 90 pairs total, 3% gate failed |
| Three distribution comparisons | correctness passed; 3% gates failed |
| Final exact and fallback replay at stock SGLang HEAD | correctness passed |
| Stock and PDL-off Nsight Systems collection | reports reopen/extract successfully |
| Stock and PDL-off full/source Nsight Compute collection | reports reopen through `ncu_report`; SASS exports retained |
| Offline profile comparison regeneration | passed; normalized SASS sequences equal |
| `python3 testbench/bin/knowledge.py lint` | passed: 13 entries, 0 problems |
| knowledge index/distill `--check` | passed: no stale generated view |

The serving runner validates output before starting timing and only then writes
the JSON artifact. Its result schema is distinct from the frozen-task
`result.json` schema, so `testbench/bin/audit_result.py` is not applicable to
these serving-native JSON files. No synthetic gate result is cited.
