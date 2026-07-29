# Task 04 validation

## Structural and review gates

- `.venv/bin/python -m unittest serving_native.test_task04_prefill
  serving_native.test_contract_v2`: 32 tests, pass.
- `python3 serving_native/selftest.py`: 43 fixed workloads, pass.
- `python3 testbench/bin/selftest.py`: 24 tasks, zero problems.
- `.venv/bin/python testbench/bin/verify_harness.py --json`, run through the
  flexible-GPU wrapper with Task 04 caches: exit 0. The generated task
  projection, compilation, both selftests, 29 contract tests, knowledge lint,
  knowledge indexes/distillation, whitespace, audit sweep, and advisory
  pointer audit complete.
- Python compilation for Task 04 sources and scripts: pass.
- Bash syntax for every Task 04 capture/run script: pass.
- Scoped `git diff --check` over authored source, scripts, Markdown, JSON, and
  CUDA source: pass. Raw logs, captured source excerpts, PTX, and disassembly
  preserve tool-emitted whitespace byte-for-byte and are bound by
  `SHA256SUMS`; they are not reformatted.

An initial CPU-only broad-verifier invocation reported all generated README
tensor tables stale because its projection intentionally omits those tables
when CUDA is unavailable. It made no file changes. The authoritative rerun
used the required scheduler wrapper and passed. The missing
`runs/index.jsonl` pointer remains an advisory finding in this run-free
worktree, exactly as documented by the harness.

Reflective `ARTIFACT_PATHS` imports in measured candidate modules are
intentionally exported for runner provenance. They are reported as unused by a
standalone Ruff invocation; those already-hashed candidate files were not
mechanically rewritten after measurement. All newly added terminal audit,
manifest, dispatch, and result-audit scripts pass targeted Ruff checks.

## Result and evidence audits

- `RESULT_AUDIT.json`: 18 schema-v2 timing artifacts found; 17 citable results
  validate, one early pre-finalization A0 result is explicitly superseded and
  excluded.
- `a1_deepgemm_20260729/terminal_audit.json`: pass; direct specialization
  controls fail to reach 1.03, eager apply/region pass, all production graph
  boundaries fail.
- `b1_cutlass_20260729/terminal_audit.json`: pass; correctness/topology/graph
  pass, every performance series fails, B2/NCU entry false.
- `b1_cutlass_20260729/topology_audit.json`: all three symbols prove PTX
  cta-group-2 MMA, SASS `UTCQMMA.2CTA`, zero `UTCQMMA.1CTA`, and actual
  `2x1x1` cluster geometry.
- `b1_cutlass_20260729/correctness.json`: all three candidates are bitwise
  equal to stock across four fresh adversarial packed-scale cases; inputs and
  scales remain immutable.
- `b1_cutlass_20260729/graph_geometry.json`: one kernel node per variant,
  no helper/copy node, non-default stream, mutation and poison replay pass.
- `dispatch_contract.json`: default-off, exact-armed, unsupported fallback,
  explicit-selection abort, post-selection failure propagation, and raw graph
  substitution pass.
- `FINAL_MANIFEST.json`: exact bases, B200 CC10.0, installed package, CUTLASS,
  source/binary/cache identities, disk threshold, and missing TP8/checkpoint
  lane pass.
- Knowledge lint: 14 entries, zero problems; generated query indexes and
  distillation are current.

No NCU report exists because no route met the profile-gated entry condition
and no concrete profiler question was identified.
