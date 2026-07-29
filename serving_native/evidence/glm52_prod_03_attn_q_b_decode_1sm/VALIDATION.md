# Task 03 validation record

Date: 2026-07-29

## Evidence closure

- Replaying `audit_identity_estimators.py` from both raw result JSON files is
  byte-for-byte identical to
  `a0_leaf_identity_20260729a/identity_four_estimator_audit.json`.
- `serving_native/audit_result.py` reports `VALID_NON_WIN` for both explicit
  eager identity controls.
- `audit_stock_reproducibility.py` records same-source reproducibility,
  unchanged registry state, exact within-process eager/graph equality,
  cross-process output hashes, and the triggered stock-topology stop.
- `jq empty` passes for the disposition, knowledge draft, installed knowledge
  entry, and retained audit JSON.

## Repository validation

The final full verifier was run as a GPU-bearing command through
`/home/qinhaiyan/glm52-goal-runs/with_flexible_gpu.sh`, using only Task 03
DeepGEMM, SGLang DeepGEMM, Triton, Torch extension, and CUDA caches.

Result: exit 0.

- Python compilation: pass.
- Kernel-Harness structural selftest: 24 tasks, pass.
- Serving-native selftest: 40 fixed workloads, pass.
- Serving-native contract unittests: 29, pass.
- Knowledge lint: 13 entries, zero problems.
- Knowledge indexes: zero stale.
- Knowledge distillation: current.
- GLM52 task projection: all 24 task directories in sync.
- Scoped authored-source/docs whitespace audit: pass.
- Historical result audit sweep: zero invalid.

The pointer auditor reports missing `runs/index.jsonl` in this worktree. The
normal verifier treats this as advisory; no per-task `run.sh` result was
created because the production identity precondition stopped the campaign
before candidate admission.

The same verifier without a leased GPU cannot render generated tensor tables
and reports the 48 generated problem/README files stale. No generated task file
was edited. The authoritative wrapper-leased run above has CUDA available and
passes their projection check.

Scoped whitespace checks pass for authored source/docs and tracked knowledge in
both repositories. Raw capture and source-snapshot files intentionally retain
their original whitespace and are byte-bound by the evidence manifest.
