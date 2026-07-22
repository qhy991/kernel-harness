# DP AllGather attempt ledger

Campaign: `dp-allgather-production-b200-20260722`

This ledger is append-oriented within the active campaign. Do not replace a failed
attempt with a cleaner story: record the exact change, measurements, and rollback.
No row below is evidence of a win until its status points to committed raw artifacts.

## Claim boundary

- TP4/DP4 measurements are diagnostic only.
- TP8/DP8/EP8 production promotion requires three uncontended paired sessions per
  enabled bucket, at least 3% paired-p50 improvement, exact correctness, repeated
  graph replay, containing-region improvement, and end-to-end improvement.
- `dp_allgather_prefill` is an explicit MAX_LEN alternate-path workload. Default
  DP prefill selects SUM_LEN in the audited source and must not be described as a
  live AllGather bottleneck without a new runtime reachability trace.
- `dp_sumlen_gather_prefill` is the exact default eager-prefill pivot and invokes
  `_dp_gather_via_all_reduce`; it is not an AllGather candidate bucket.
- Stock SGLang remains the fallback until all production gates pass.

## Required fields for every executed attempt

1. Hypothesis and baseline evidence.
2. Exact source/config delta and rollback point.
3. Expected runtime, PTX, or SASS effect.
4. Correctness: rank order, exact values, caller-output alias, unchanged input,
   repeated replay, stream ordering, and applicable tail case.
5. Raw per-rank and rank-max samples, with paired p50 and distribution.
6. Nsight Systems delta (and Nsight Compute/PTX/SASS only for a device-code change).
7. Risk, containing-region result, decision, and enable/fallback policy.

## Attempts

| ID | Lane / bucket | Hypothesis | Exact delta | Expected effect | Correctness | Paired result | Profiler result | Risk / rollback | Decision | Status |
|---|---|---|---|---|---|---|---|---|---|---|
| A00 | TP4 M16, M32; default SUM_LEN prefill; MAX_LEN prefill alternate | Freeze the stock `SGLANG_GLM52_OPT=0` noise floor and runtime identities before changing dispatch. | None. Three locked sessions per bucket. | Establish rank-max distribution, NCCL kernel, protocol, and launch/event gaps. | Decode exact rank order/values, aliasing, unchanged input, and three producer→collective→consumer graph replays passed in all six valid sessions. | M16 p50s `0.100928001`, `0.0931039974`, `0.0989919975` ms; M32 `0.0844639987`, `0.0936479978`, `0.106992003` ms. Prefill remained unmeasured after the bounded wrapper retry exhausted only exit 75. | Valid stock M16 trace: `ncclDevKernel_AllGather_RING_LL`, 196,608 bytes, 32 channels; timed-window NVLink samples max at 1%. Profile timings rejected as perturbed. | None; reference only. | Decode baselines and stock trace frozen; prefill gap disclosed, never inferred. | DECODE_EXECUTED_PREFILL_SCHEDULER_BLOCKED |
| A01 | TP4 decode M16/M32 | Direct PyNCCL is a neutral control for candidate-dispatch noise. | `allgather_pynccl_native.py`; same existing communicator and caller output. | Same `ncclAllGather` graph node and latency within the paired noise floor. | M16 exact correctness and three graph ordering replays passed in all three sessions. | Pre-hardening M16 session speedups `0.865741065`, `1.13422056`, `1.06234725`; minimum session loses. The strict oracle excludes all three because embedded topology and source hashes predate hardening. M32 was not pursued after the identity control exposed session noise. | The later stock trace confirms Ring/LL; no candidate-specific profile was warranted for an identity control. | No production delta; rollback by omitting candidate. | Retain only as a caveated noise/dispatch control, never an admitted oracle group or optimization. | EXECUTED_NO_GAIN_NON_ORACLE_CONTROL |
| A02 | TP4 decode M16/M32 | c10d NCCL may have a different graph launch/event cost than PyNCCL. | `allgather_torch.py`; write directly into caller output, no allocation. | Different host/graph integration with the same gathered payload. | CPU eager ABI contract passes. SGLang source explicitly disables torch.distributed collectives during graph capture; candidate now fails closed for `cuda_graph_replay`. | N/A for decode graph buckets. | Source/runtime-state rejection; no unsafe capture attempted. | c10d capture can fail or hang; stock PyNCCL remains fallback. | Reject for decode graph mode; eligible only for separately named eager workloads. | SOURCE_REJECTED_FOR_GRAPH_MODE |
| A03 | TP4 decode M16/M32 | A group of rank broadcasts may beat native AllGather for these fixed messages. | `allgather_grouped_broadcast.py`; existing PyNCCL communicator, equal `sizes`, caller output. | Replace one native AllGather node with grouped broadcast nodes; no adapter. | Every completed M16 JSON passed exact correctness and three graph ordering replays. | No eligible result. `grouped-auto-m16` reported `1.01998596x`, and contaminated `grouped-auto-m16-v2-s1` reported `1.03203009x`; both entire bundles are excluded by `INCOMPLETE.txt`. A post-hardening M16/M32/prefill bundle never started during a bounded wrapper retry loop whose observed attempts returned 75. | No candidate trace was justified without an admitted paired result. | More launches or worse link scheduling; rollback by omitting candidate. | Decline enablement; preserve candidate only for the exact external TP8 rerun. | NO_ADMITTED_TIMING_SCHEDULER_BLOCKED |
| A04 | TP4 decode M16/M32 | A shape/topology-specific NCCL algorithm or protocol may reduce small-message latency. | One environment/config change per run; preserve auto as reference. | NCCL kernel/protocol or launch-count change visible in trace. | Stock graph correctness passed with auto config. | Auto-vs-forced cannot be paired within one communicator: `NCCL_ALGO/PROTO` is fixed at communicator creation. No performance claim from separate runs is allowed. | Auto trace already selects `RING/LL` with 32 channels; forcing Ring/LL would be an identity configuration. | Alternate protocols are topology-specific and require an external TP8 oracle; no production enable. | Retain auto; optional forced runs are characterization only. | AUTO_CONFIG_IDENTIFIED_NO_DELTA |
| A05 | TP4 decode M16/M32 | Registered or symmetric storage may remove setup overhead only if the caller already owns compatible storage. | Source audit first; no timed allocation or copy adapter accepted. | Stable pointers and reduced setup gaps. | Not applicable to the audited no-`--enable-symm-mem` recipe; TP4 runtime confirms ordinary caller-owned local/output buffers and symmetric memory disabled. | N/A | Runtime metadata confirms `symmetric_memory_enabled=false` on all ranks. | Exact communicator registration and graph lifetime; fail closed to stock. | Reject unless live ABI changes. | SOURCE_REJECTED_FOR_CURRENT_RECIPE |
| A06 | TP4 decode M16/M32 | A persistent/custom path is useful only if NCCL launch latency is the measured limit. | Source/ABI and profiler review; no device code added. | Launch reduction without extra copy or synchronization. | N/A; no ABI-compatible implementation produced. | N/A. | M16 is far below NVLink saturation, but the existing SM100 multimem kernel consumes hidden shards/symmetric storage and is not this rank-row gather; TP4 multicast support also differs. | A new kernel would add a large correctness/topology surface without a validated dispatch point. | Reject for this campaign; no NCU/PTX/SASS because no device code changed. | SOURCE_REJECTED_WRONG_ABI |
| A07 | Live containing region | Producer/consumer overlap is useful only if the traced dependency permits it. | Source audit plus producer→collective→dependent-consumer graph replay. | Communication overlaps independent useful work; region latency falls. | A separate off-timing ordering graph passes three exact replays; its consumer is intentionally dependent on the complete gathered tensor. | N/A. | The profiled timed graph contains the collective only; the ordering graph is correctness evidence, not a live GLM consumer trace. | Moving the sentinel consumer would violate its dependency; live model scheduling could expose other work only with a model trace. | Reject for the exact microbenchmark; preserve as external live-trace question. | SOURCE_REJECTED_NO_INDEPENDENT_CONSUMER |

## Invalid or interrupted bundles

- `raw/tp4-diagnostic/baseline-auto/` is retained but excluded. The first M16
  reference result completed, then the guard detected PID 1150919
  (`python -m omoe.gate_llama 128 --negative-control`) using CUDA while the
  four-card lock was still held. The launcher exited 75 before session 2 and the
  directory carries `INCOMPLETE.txt`; none of its latency samples enter A00 or the
  oracle.
- `baseline-auto-m16-s3/` and `grouped-auto-m16-s1/` exited during setup when the
  external `vibesys` process PID 1694435 opened CUDA. They contain no result JSON.
- `grouped-auto-m16/` completed one JSON and then detected PID 1694435 before the
  next requested session. Its apparent `1.01998596x` is excluded with the entire
  bundle.
- `grouped-auto-m16-v2-s1/` completed one JSON, then the final guard detected a
  new `vibesys` PID 2716928 using CUDA. Its apparent `1.03203009x` and ~2 ms
  contaminated latencies are excluded. The bundle proves the guard works; it is
  not evidence that the 3% gate passed.
- `grouped-auto-all-v3/` does not exist. Repeated nonblocking invocations in a
  bounded retry loop returned exit 75 because another request or foreign CUDA
  process was active. The exact count and time window are not asserted because
  that loop's raw console log was not preserved. No absence or busy result enters
  the oracle.
- `scheduler/final-locked-retry.log` records the final standalone retry exactly:
  start/end `2026-07-22T17:01:50Z`, exit 75, and the wrapper message that another
  four-GPU request was pending or running. It created no result directory.
- `scheduler/atomic-retry-20260722.log` records the first post-upgrade atomic-lock
  retry exactly: start/end `2026-07-22T17:05:32Z`, exit 75 before rank launch, and
  no `grouped-auto-all-v4-atomic/` result directory. It is not timing evidence.
- Revision `05d058547495be9c3c4e431fbf86b4415678cf29` hardens both TP4 launchers to
  require inherited FD 8 for `all4.intent.lock` before accepting FDs 9-12 as proof
  of wrapper admission; the CPU regression test passes.
- `scheduler/atomic-retry2-20260722.log` records the next clean-tree request from
  `5e8a81a`: start/end `2026-07-22T17:10:09Z`, immediate exit 75 because an
  external or scheduled CUDA process was active, no wrapped command, and no
  `grouped-auto-all-v5-atomic/` directory.
- `scheduler/atomic-retry3-20260722.log` records the post-validation clean-tree
  request from `4df0157`: start/end `2026-07-22T17:11:38Z`, the same immediate
  external-or-scheduled-CUDA exit 75, no wrapped command, and no
  `grouped-auto-all-v6-atomic/` directory.

## Production enable/fallback policy

Final policy: no replacement is enabled. A future implementation must dispatch
without a device-to-host read and must key on the full supported tuple:

`world_size x topology x phase x local_M x hidden x dtype x layout x graph_mode x backend`

Every unvalidated tuple, every losing TP4 bucket, and all TP8 buckets until external
acceptance must call the stock `GroupCoordinator.all_gather_into_tensor` path.
