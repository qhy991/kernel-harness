# Source and build record

## Repositories

- Kernel-Harness worktree:
  `/home/qinhaiyan/glm52-goal-runs/09-moe_w13_prefill/kernel-harness`
- Kernel-Harness implementation commit:
  `5f1106f8202369eaec17004374bc1a540290de8a`
- SGLang worktree:
  `/home/qinhaiyan/glm52-goal-runs/09-moe_w13_prefill/sglang`
- SGLang implementation commit:
  `7f0365a457379b8f6d435f55fcd6d16b817f733a`
- DeepGEMM import expected from the configured SGLang environment:
  `/mnt/OS-oKqEXySb/home/qinhaiyan/miniconda3/envs/sglang/lib/python3.12/site-packages/deep_gemm/__init__.py`

No installed package was modified in place. The DeepGEMM source implementation
is unchanged; SGLang only exposes opt-in upstream call arguments. The benchmark
imports the isolated SGLang worktree through `SGLANG_ROOT`.

## Source delta

SGLang's `grouped_gemm_nt_f8f8bf16_contig` wrapper accepts four keyword-only
controls and forwards them only when non-default. A CPU unit test proves that
the fused W13 production dimensions and packed tensor tuples are forwarded
unchanged, and that stock callers still pass an empty keyword dictionary.

Kernel-Harness adds the explicit `moe_w13_grouped_prefill_m4096` workload,
frozen provisional router-contract fixture, production-ABI input builder,
NaN-poisoned output handling, valid-row correctness boundary, and four
fail-closed PSUM experiments.

## Build and import behavior

DeepGEMM JIT compilation happens during setup/import, before timed samples.
The locked campaign sets:

```text
SGLANG_GLM52_OPT=0
SGLANG_DEEPGEMM_PDL=1
SGLANG_ENABLE_JIT_DEEPGEMM=1
SGLANG_JIT_DEEPGEMM_PRECOMPILE=0
SGLANG_JIT_DEEPGEMM_FAST_WARMUP=0
DG_JIT_WITH_LINEINFO=0
PYTHONNOUSERSITE=1
```

Each result embeds candidate and transitive helper SHA-256 values. The campaign
log records both repository heads and pre-run status, the runner/workload/
fixture/wrapper hashes, environment check, and physical GPU identity/clocks.

## CPU validation before measurement

- `python3 testbench/bin/selftest.py`: 24 tasks, 0 problems.
- `.venv/bin/python serving_native/selftest.py`: 40 fixed workloads.
- Direct execution of ten relevant SGLang unit-test functions: passed.
- Python bytecode compilation and both worktree `git diff --check`: passed.
- The base `verify_harness.py` currently reports 48 pre-existing generated-task
  sync mismatches and a missing historical `runs/index.jsonl`. No forbidden
  generated/oracle file was changed to mask that infrastructure state.
