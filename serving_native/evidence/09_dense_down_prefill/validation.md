# Task 09 validation record

## Passing final gates

All commands ran from the Kernel-Harness repository root:

```text
python3 testbench/bin/selftest.py
  selftest: 24 tasks, 0 problems

python3 -m serving_native.selftest
  serving_native selftest OK: 48 fixed workloads

python3 -m unittest discover -s serving_native -p 'test_*.py'
  Ran 42 tests ... OK

python3 testbench/bin/knowledge.py lint
  knowledge lint: 14 entries, 0 problems

python3 testbench/bin/knowledge.py index --check
  index --check: 0 stale

python3 testbench/bin/knowledge.py distill --check
  distill --check: up to date

python3 -m py_compile <all Task 09 probes, candidates, auditors and tests>
  exit 0

git diff --check
  exit 0

(cd serving_native/evidence/09_dense_down_prefill &&
 sha256sum -c SHA256SUMS)
  every file OK
```

GPU gates passed through the required scheduler wrapper:

- environment check on B200/SM100;
- A0 four-boundary identity timing;
- A1 NK and MNK correctness and three-by-50-pair timing;
- B1 build, identity, both three-by-50-pair variants, and same-lock Nsys;
- final adversarial correctness/fault/stream/immutability/graph/merge matrix;
- exact authoritative measured-cubin/module binary audit.

## Repository-wide verifier caveat

`python3 testbench/bin/verify_harness.py` passed its compile phase, 24-task
self-test, 48-workload serving-native self-test, 31 contract tests, knowledge
lint, knowledge index, and knowledge distillation. It then exited 1 in
`sync_glm52_tasks.py --check`: the configured venv reported no CUDA and omitted
tensor tables, making all 24 generated `problem.json` and README pairs appear
stale (48 files). The pointer audit also reported the advisory pre-existing
absence of `runs/index.jsonl`.

This is the same inherited no-CUDA generated-projection limitation observed in
the pre-change audit. Task 09 does not change `glm52_ops.py`, the sync tool, or
any generated task file, and the governing instructions forbid editing those
files. No stale projection was rewritten or cited as Task 09 evidence.
