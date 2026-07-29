# Task 05 final validation

All checks below ran on 2026-07-29 from the exact Task 05 worktrees. Commands
which initialized CUDA ran only through
`/home/qinhaiyan/glm52-goal-runs/with_flexible_gpu.sh` with caches below
`/home/qinhaiyan/glm52-v2-goal-runs/cache/05-attn_o_prefill`.

## Final environment and harness gate

One final scheduler-leased command ran `testbench/bin/check_env.py` and the
full `testbench/bin/verify_harness.py`. The wrapper allocated physical B200
GPU 1 as logical GPU 0. The environment check resolved:

- Kernel-Harness task worktree and repository-local `.venv`;
- SGLang documentation commit
  `02813f8f3ca592f7065a3a5f71d87d3f281670cf`;
- NVIDIA B200 `sm_100`;
- PyTorch 2.11.0+cu130 / CUDA 13.0;
- the expected GLM-5.2 kernels.

The environment check passed. The full harness verifier then passed:

- Python compilation;
- all 24 task selftests;
- 42 serving-native fixed workloads;
- 29 serving-native contract tests;
- 13 knowledge entries with zero lint problems;
- current knowledge index and distillation;
- all 24 generated task directories in sync with `glm52_ops`;
- scoped `git diff --check`.

The verifier reports one advisory historical-pointer condition:
`runs/index.jsonl` is absent in this worktree. There are no result rows or
latest pointers to audit (`audited=0`, `invalid=0`), and the verifier exits
zero. Task 05 evidence lives in the serving-native bundle and is independently
strict-audited below.

## Dedicated CPU tests

The final combined unit command:

```text
.venv/bin/python -m unittest -v \
  serving_native.test_contract_v2 serving_native.test_task05_prefill
```

passes 34/34 tests: 29 schema-v2 contract tests plus five Task 05 tests. The
Task 05 tests statically enforce the single M4096 promotional bucket,
out-of-timing fail-closed preparation, retained graph cluster attributes,
DeepGEMM exact-call/no-stock-retry behavior, and genuine CUTLASS two-SM direct
packed-scale implementation.

Independent final commands also pass:

- `serving_native/selftest.py`: 42 fixed workloads;
- `testbench/bin/selftest.py`: 24 tasks, zero problems;
- `testbench/bin/verify_harness.py --skip-task-projection`;
- `testbench/bin/knowledge.py lint`: 13 entries, zero problems;
- JSON parsing for every terminal machine-readable record;
- shell syntax for evidence/disassembly scripts;
- Python compilation for every new candidate and harness source;
- repository `git diff --check`.

Tool identities were rechecked as CMake 3.31.10 and Ninja 1.11.1. Root disk
free space remained approximately 38 GiB, above the Task 05 eight-GiB stop
threshold.

## Result and provenance audit

The final result sweep decompresses each path named by `RESULT_AUDIT.json` and
runs:

```text
python3 serving_native/audit_result.py --json <result>
```

with file verification enabled. It closes at:

```text
total=20 valid=20 performance_passes=0
```

The 20 results comprise:

- six final A0 eager/graph identity controls;
- six final current-source stock eager/graph controls;
- two DeepGEMM local146 eager/graph results;
- six CUTLASS eager/graph results.

Twelve pre-final A0/current-source documents with stale recorded support-file
hashes are deliberately absent. They are neither cited nor counted.

`profile/.../harness/package_evidence.sh` recopies the retained cache
artifacts and deterministically regenerates both checksum manifests.
`(cd artifacts && sha256sum -c SHA256SUMS)` validates every one of the 84
non-manifest artifact files. From the evidence root,
`sha256sum -c SHA256SUMS` additionally validates the reports,
machine-readable terminal records, and the artifact manifest.

## CUDA correctness and binary closure

The retained GPU evidence independently proves:

- current runtime reachability, ABI, stream, topology, immutability, and
  exact stock selection;
- source-identical current-stock reproduction and executable-SASS/resource
  identity;
- bitwise DeepGEMM local146 correctness;
- six adversarial CUTLASS correctness cases for each of three variants,
  including packed exponent boundaries;
- fully overwritten poisoned BF16 output and immutable inputs/scales;
- PTX group-2 tcgen05, final SASS `UTCQMMA.2CTA`, TMA, CLC, two-CTA TMEM,
  actual `2x1x1` clusters, one kernel node, and no helpers;
- same-process AB/BA raw samples and independently recomputed four estimators.

No CUDA validation command bypassed the scheduler, no cache was borrowed from
another task, and no installed package or SGLang runtime source was modified.
