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

For the independent EP4 communication diagnostic, the harness venv has no
`deep_ep` installation. The stock SGLang-pinned wheel was therefore unpacked
with `pip install --no-deps --target` into this goal's ignored, isolated
SGLang build path:

```text
sglang/build/deepep-overlay-goal09
```

- Upstream source commit: `9af0e0d0e74f3577af1979c9b9e1ac2cad0104ee`.
- Source/build worktree:
  `/home/qinhaiyan/glm52-goal-runs/25-deepep_dispatch_combine/sglang/build/DeepEP`.
- Wheel:
  `deep_ep-1.2.1+9af0e0d-cp312-cp312-linux_x86_64.whl`.
- Wheel SHA-256:
  `f5bec528e02fddf5b3cc92eca8c672e9575cc88699b5372bc2dcf88090e25088`.
- Goal-local extension SHA-256:
  `3e857a1c88023e3a459d4848d20008f93a7766e86934b349420b836070abedb0`.

This overlay is activated only by the explicit EP4 campaign `PYTHONPATH`. It
is not installed into the venv, is not a candidate, and cannot satisfy the
EP8 production requirement.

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

Profiling uses the original production-ABI runner rather than a copied
standalone kernel because the exact DeepGEMM JIT dispatcher, packed layouts,
and launch context are in scope. A fresh run-local JIT cache plus
`DG_JIT_WITH_LINEINFO=1` provides source/SASS attribution. Stock and PSUM get
separate full+PM and SourceCounters NCU reports; paired Nsight Systems proves
the selected `GemmType=1` and `GemmType=5` launches. The successful profile
collection is rooted at Kernel-Harness commit
`b7808f3b80aa3c8ccef8eb8ae92f904103a72252`; the EP4 campaign is rooted at
`67837b358b34f6a805fc4ee454a8c7feff992880`.

## CPU validation before measurement

- `python3 testbench/bin/selftest.py`: 24 tasks, 0 problems.
- `.venv/bin/python serving_native/selftest.py`: 40 fixed workloads.
- Direct execution of ten relevant SGLang unit-test functions: passed.
- Python bytecode compilation and both worktree `git diff --check`: passed.
- `verify_harness.py` under the required all-GPU lock: passed, including all
  24 generated task directories in sync with `glm52_ops`.
- A CPU-only invocation with `CUDA_VISIBLE_DEVICES=` reports 48 apparent
  problem/README differences because the generator explicitly omits GPU tensor
  tables without CUDA. No generated/oracle file was changed in response.
- Pointer audit retains one advisory corpus issue: historical
  `runs/index.jsonl` is absent. This goal cites no result pointer.
