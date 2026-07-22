# Source and build record

## Isolated sources

- Kernel-Harness worktree:
  `/home/qinhaiyan/glm52-goal-runs/08-moe_w2_prefill/kernel-harness`
- Kernel-Harness base SHA:
  `bcd005409e65786af82c86f621507ebef12b2766`
- SGLang worktree:
  `/home/qinhaiyan/glm52-goal-runs/08-moe_w2_prefill/sglang`
- SGLang SHA:
  `f93f8867b4bc124c9809c9110ec7361ed11b6b4a`
- SGLang local opt-in-control commit:
  `07802235f03e14cfca9d709bc91802d36ca1d9c6`

Both worktrees were clean at session start. The local SGLang commit above is
CPU-validated and leaves stock call kwargs unchanged; it has not been pushed.
No remote state is modified.

## Runtime packages

- Harness Python: `.venv/bin/python`
- Installed DeepGEMM import through the venv:
  `.venv/lib/python3.12/site-packages/deep_gemm/__init__.py`
- Runtime-resolved DeepGEMM import:
  `/mnt/OS-oKqEXySb/home/qinhaiyan/miniconda3/envs/sglang/lib/python3.12/site-packages/deep_gemm/__init__.py`
- Installed distribution observed by source inspection: `sgl-deep-gemm==0.1.4`
- Installed Python wrapper SHA256:
  `243eeaa71fa65cecaddd7298245438cb371ca765d7bf914a9427e132be8d5f26`
- Installed `_C.so` SHA256:
  `0901459aa5687df50b030f1516d1de38afb24ed920d060583d932fb465f70a07`
- DeepGEMM source mirror used for API/source review only:
  `../sglang/third_party/DeepGEMM-GLM52`
- `deep_ep` remains absent from the harness venv. For the EP4 diagnostic only,
  the stock wheel is installed with `--no-deps --target` into the isolated path
  `../sglang/build/deepep-overlay-goal08`.

## Pinned stock DeepEP diagnostic artifact

- Upstream repository: `https://github.com/deepseek-ai/DeepEP.git`
- SGLang-pinned source commit:
  `9af0e0d0e74f3577af1979c9b9e1ac2cad0104ee`
- Build source/worktree used to produce the wheel, read-only for this goal:
  `/home/qinhaiyan/glm52-goal-runs/25-deepep_dispatch_combine/sglang/build/DeepEP`
- Build command and compiler/sysroot provenance:
  `serving_native/evidence/25_deepep_dispatch_combine/deepep_stock_build_provenance.md`
  in goal 25's isolated Kernel-Harness worktree.
- Wheel:
  `/home/qinhaiyan/glm52-goal-runs/25-deepep_dispatch_combine/sglang/build/DeepEP/dist/deep_ep-1.2.1+9af0e0d-cp312-cp312-linux_x86_64.whl`
- Wheel SHA256:
  `f5bec528e02fddf5b3cc92eca8c672e9575cc88699b5372bc2dcf88090e25088`
- Goal-local overlay extension SHA256:
  `3e857a1c88023e3a459d4848d20008f93a7766e86934b349420b836070abedb0`
- Materialization command:
  `kernel-harness/.venv/bin/python -m pip install --no-deps --target sglang/build/deepep-overlay-goal08 <wheel>`

The source is unmodified stock at the SGLang pin; the overlay is an ignored
build artifact in this goal's SGLang worktree and is activated only by explicit
`PYTHONPATH` in a fresh EP4 process. It is not installed into the venv and is
not a candidate optimization. The EP4 run records the resolved import and
extension hash; it cannot satisfy any EP8 requirement.

No installed package has been overwritten. The PSUM attempt uses an existing
public DeepGEMM API and needs no out-of-tree build. If device-source work becomes
necessary, its upstream/base/local SHA and artifact path must be appended here.

DeepGEMM's JIT adds `-lineinfo` only when `DG_JIT_WITH_LINEINFO=1`. The paired
latency sweep explicitly freezes the production/default value at zero. Nsight
Compute source collection will use one new cache directory per profile run with
the variable set to one, then preserve the generated source/cache provenance in
that run's `profile/<run>/harness/` directory. SGLang's `compile_utils.py`
rewrites `DG_JIT_CACHE_DIR` from `SGLANG_DG_CACHE_DIR`, so the collection script
pins both variables to the same fresh directory. This avoids mislabeling a
cached non-lineinfo cubin as a source-attributed report.

The isolated SGLang wrapper is extended with optional PSUM arguments on
`grouped_gemm_nt_f8f8bf16_contig`. Stock callers pass none of them, so their
DeepGEMM call remains unchanged. The candidate enters through that same wrapper
and `deep_gemm_execution_hook`, matching the kernel-enqueue path. Its full ABI
guard runs once as an untimed preflight and is recorded in the result; a cached
membership check and the normal candidate dispatch remain inside the measured
host path. Nsight kernel duration is therefore required to distinguish device
effects from residual Python dispatch effects. A GPU-free forwarding test
covers stock and PSUM keyword sets.

## Structural commands

- Locked `.venv/bin/python testbench/bin/check_env.py`: passed on NVIDIA B200
  SM100 with one visible logical GPU, Torch 2.11.0+cu130, Torch CUDA 13.0,
  `/usr/local/cuda`, and isolated SGLang `f93f8867b`.
- `python3 testbench/bin/selftest.py`: 24 tasks, 0 problems.
- `SGLANG_ROOT=<isolated> .venv/bin/python serving_native/selftest.py`:
  initially 39 workloads; after this goal's addition, 40 workloads.
- `python3 testbench/bin/verify_harness.py`: reached task sync but the configured
  external venv had no CUDA, omitted generated tensor tables, and reported all
  48 generated problem/README projections stale. No file was changed. This is
  an environment-lane failure, not a passing validation result.
- Manual execution of every function in
  `test/registered/kernels/test_glm52_opt_registry.py`: 10 passed. The local
  environments do not install pytest, so this used direct function invocation;
  the file remains pytest-compatible.
- CPU-only fixture replay with `CUDA_VISIBLE_DEVICES=''`, Torch generator seed
  20260722, `randn([32768, 256]).topk(8, sorted=False)`, and `bincount`: all 256
  raw expert counts matched the checked-in fixture, total assignments were
  262144, and the maximum-aligned selected rank was 5.
- Locked identity smoke: correctness passed and the result captured PDL=true,
  148 SMs, tensor-core utilization 100, contiguous-layout alignment 128, and
  PSUM API support. Its one-sample apparent speedup is probe noise and is not a
  performance claim; raw output is `smoke_identity.json`.
