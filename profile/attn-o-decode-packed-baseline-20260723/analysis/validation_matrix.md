# Validation matrix

| Gate | Evidence | Result / policy |
|---|---|---|
| Worktree audit | clean Kernel-Harness and SGLang bases before work | pass |
| CPU task structure | `kernel_harness_selftest.txt` | 24 tasks, 0 problems |
| Serving workload structure | `serving_native_selftest.txt` | 39 fixed workloads pass |
| SGLang registry policy | `sglang_registry_tests.txt` | 9 plain-assert CPU tests pass; required venv lacks pytest |
| Exact production ABI | `source_reachability.md`, paired JSON | packed int32 UE8M0, correct M16/M32 |
| OPT0 control | three identity sessions/bucket | neutral, as expected |
| Direct packed candidate | three alternating sessions/bucket | 3/3 pass M16 and 3/3 pass M32 |
| Device correctness | component and serving-native checks | max absolute error 0 |
| CUDA Graph correctness | two graph sessions/bucket | capture/replay pass, max absolute error 0 |
| Captured layer nodes | graph-node Nsys reports | quant -> GEMM, same stream, no adapter/copy |
| Eager SGLang integration | three alternating sessions/bucket | 0/3 pass both buckets; veto |
| NCU/SASS attribution | four full + four source reports, exact cubins | fixed N/K mechanism confirmed |
| Frozen synthetic audit | two `audit_result.py` runs | both PROVISIONAL; diagnostic only |
| Final GPU-aware verifier | `final_gpu_validation.txt` | pass: environment, 24 tasks, 13 knowledge entries, task sync, audit/pointer sweeps |
| Full attention/server e2e | `external_validation_blockers.md` | blocked: no weights |
| TP8/DP8/EP8 acceptance | host inventory | blocked: only four GPUs; not weakened |
| Final enable policy | default `serving_safe` registry | no bucket enabled; stock fallback |
