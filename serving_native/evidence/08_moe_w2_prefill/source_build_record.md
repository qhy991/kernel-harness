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

## Local commits and evidence boundaries

- Kernel-Harness measurement code: `83e0352b7b9b0f0e5899c0d23e44bfe86ba917fd`.
- Immutable first campaign: `a1a52ad` (component/profile passed; initial EP4
  failed before measurement and is retained).
- Synchronous DeepEP completion fix: `6180228`.
- Validated NCU analysis: `bcfc77ac02bfb43429177ed4f3d35f4f8c94f584`.
- Corrected EP4 evidence: `382e1f5`.
- SGLang opt-in wrapper/test commit:
  `07802235f03e14cfca9d709bc91802d36ca1d9c6`.

The locked component/profile campaign began with both source commits clean.
Component outputs were generated earlier in that same immutable campaign, so
the profile sub-log records them as untracked while retaining their exact
candidate/source hashes. The corrected EP4 retry began at clean Kernel-Harness
`bcfc77a` and clean SGLang `07802235` and records those heads in its manifest.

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
not a candidate optimization. Corrected campaign `ep4_retry_20260722b`
resolved that overlay, recorded the extension hash, and passed three dispatch
plus three combine identity diagnostics on EP4. It cannot satisfy any EP8
requirement or establish the production deployment's DeepEP configuration.

No installed package has been overwritten. The PSUM attempt uses an existing
public DeepGEMM API and needs no out-of-tree build. If device-source work becomes
necessary, its upstream/base/local SHA and artifact path must be appended here.

DeepGEMM's JIT adds `-lineinfo` only when `DG_JIT_WITH_LINEINFO=1`. The locked
10-repeat component sweep explicitly froze the production/default value at
zero. All profiler collection, including paired Nsys, used a fresh cache
directory with the variable set to one and preserved the generated source/cache
provenance in the profile harness directory. SGLang's `compile_utils.py`
rewrites `DG_JIT_CACHE_DIR` from `SGLANG_DG_CACHE_DIR`, so the collection script
froze both variables to the same fresh directory. This avoids mislabeling a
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
  `/usr/local/cuda`, and isolated SGLang `07802235f`.
- `python3 testbench/bin/selftest.py`: 24 tasks, 0 problems.
- `SGLANG_ROOT=<isolated> .venv/bin/python serving_native/selftest.py`:
  initially 39 workloads; after this goal's addition, 40 workloads.
- An early unwrapped `python3 testbench/bin/verify_harness.py` reached task sync
  through a misconfigured external venv, omitted generated tensor tables, and
  reported the generated projections stale. No file was changed; that attempt
  is retained as an environment-lane failure.
- The locked campaign and the corrected EP4 retry each ran the configured
  verifier under the all-GPU lock and returned status 0. The preserved retry
  log shows 24 tasks/0 problems, 13 knowledge entries/0 problems, fresh
  knowledge index/distillation, and all 24 task directories in sync. Pointer
  audit reports the pre-existing missing `runs/index.jsonl` as advisory.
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

## Profiler artifacts

- Nsight Compute 2026.1.1.0; Nsight Systems 2025.6.3.541.
- Paired Nsys report:
  `profile/moe-w2-prefill-paired-nsys-20260722a/reports/paired.nsys-rep`,
  SHA256 `161f331fc268315fa36434c5f8a5cded5befabd1acf7fe21a04df2b014567a0c`.
- Paired SQLite export: SHA256
  `cfe74bba11a463dea3c11d155508f8c79dc896e15915d904c9e76cb7fa4c7004`.
- Stock full/source NCU reports: SHA256
  `b24c336323e0fefb53750e08aac581194b2eb00514d7ae8721cbdd3c820ae639`
  and `75b9a1cf62a5073aa254a37259d2b317bb42f4bbb72665c373642b50d3796c87`.
- PSUM full/source NCU reports: SHA256
  `8e2c271c1830d9d5d3636bd26434f64bedfdb8ca07358d42daccea5c17258932`
  and `5a906be089637442654518db2f567d4064bab9783d8c370462550f8b03c91fbd`.
- `cuobjdump` resource evidence identifies exact E1/E5 symbols, 38/50
  registers, zero stack/local use, and 1024 static shared bytes. Nsys exports
  identify exactly five E1 and five E5 launches.
- Profile analysis `...20260722a` is preserved as a failed strict analysis:
  optional base-utilization PM series had no instances. Validated analysis
  `...20260722b` preserves real WarpStates series and explicitly records the
  unavailable base series. The complete report is
  `profile/moe-w2-prefill-psum-vs-stock-20260722b/REPORT.md`.

## EP4 campaign history

Immutable campaign `20260722a` recorded four distinct B200 identities and the
pinned DeepEP import, then failed before any EP4 correctness/timing result. Its
synchronous `async_finish=False` call returned an `EventOverlap` wrapper with
no inner event, while the runner unconditionally invoked
`current_stream_wait()`. Commit `6180228` corrected the runner to wait only for
asynchronous completion and to fail closed if an asynchronous call lacks a real
event. CPU selftests cover both cases.

The clean retry `ep4_retry_20260722b` returned status 0 for EP4, the 40-workload
serving-native selftest, and the configured verifier. Its six JSON results,
manifest, GPU/import identities, and logs are committed in `382e1f5`. The logs
retain NVSHMEM IBGDA transport warnings and the default 20-communication-SM
warning; all four ranks nevertheless completed the synchronous diagnostic.
