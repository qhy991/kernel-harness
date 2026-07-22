# Production W2 profiling harness

This run profiles the exact SGLang
`grouped_gemm_nt_f8f8bf16_masked` entry point with the fixed production-native
E=32, slab=1024, K=2048, N=6144 inputs. M16 uses `expected_m=4`; M32 uses
`expected_m=8`. Both scale tensors are pre-transformed packed `int32` UE8M0.

`benchmark.py` is the authoritative paired microbenchmark. It avoids the
serving-native runner's timed `masked_m.tolist()` materialization and stale
shared-output issue while preserving the production callable and ABI.

`profile_once.py` is the in-context NCU target. DeepGEMM is JIT compiled with
`DG_JIT_WITH_LINEINFO=1`; using the original wrapper is intentional because the
selected template, TMA descriptors, packed scales, and persistent scheduling
are part of the target. The generated `kernel.cu`, cubin, compiler log, PTX,
and SASS are copied from the run-local JIT cache into this run directory after
collection.

Every CUDA invocation of either script must be wrapped by
`/home/qinhaiyan/glm52-goal-runs/with_all_gpus_lock.sh`.
