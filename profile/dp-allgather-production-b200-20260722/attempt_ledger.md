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
| A00 | TP4 M16, M32; default SUM_LEN prefill; MAX_LEN prefill alternate | Freeze the stock `SGLANG_GLM52_OPT=0` noise floor and runtime identities before changing dispatch. | None. Three locked sessions per bucket. | Establish rank-max distribution, NCCL kernel, protocol, and launch/event gaps. | Pending | Pending | Pending Nsight Systems + NVLink counters | None; reference only. | Pending | PLANNED |
| A01 | TP4 decode M16/M32 | Direct PyNCCL is a neutral control for candidate-dispatch noise. | `allgather_pynccl_native.py`; same existing communicator and caller output. | Same `ncclAllGather` graph node and latency within the paired noise floor. | CPU contract passed; GPU pending | Pending | Pending | No production delta; rollback by omitting candidate. | Pending | PLANNED |
| A02 | TP4 decode M16/M32 | c10d NCCL may have a different graph launch/event cost than PyNCCL. | `allgather_torch.py`; write directly into caller output, no allocation. | Different host/graph integration with the same gathered payload. | CPU contract passed; graph replay pending | Pending | Pending | c10d capture may fail or regress; stock PyNCCL remains fallback. | Pending | PLANNED |
| A03 | TP4 decode M16/M32 | A group of rank broadcasts may beat native AllGather for these fixed messages. | `allgather_grouped_broadcast.py`; existing PyNCCL communicator, equal `sizes`, caller output. | Replace one native AllGather node with grouped broadcast nodes; no adapter. | CPU contract passed; graph replay pending | Pending | Pending | More launches or worse link scheduling; rollback by omitting candidate. | Pending | PLANNED |
| A04 | TP4 decode M16/M32 | A shape/topology-specific NCCL algorithm or protocol may reduce small-message latency. | One environment/config change per run; preserve auto as reference. | NCCL kernel/protocol or launch-count change visible in trace. | Pending | Pending | Pending | Topology-specific regression; no production enable without TP8 oracle. | Pending | PLANNED |
| A05 | TP4 decode M16/M32 | Registered or symmetric storage may remove setup overhead only if the caller already owns compatible storage. | Source audit first; no timed allocation or copy adapter accepted. | Stable pointers and reduced setup gaps. | Not applicable to the audited no-`--enable-symm-mem` recipe | N/A | Pending source/runtime confirmation | Exact communicator registration and graph lifetime; fail closed to stock. | Reject unless live ABI changes | SOURCE_REJECTED_FOR_CURRENT_RECIPE |
| A06 | TP4 decode M16/M32 | A persistent/custom path is useful only if NCCL launch latency is the measured limit. | Unspecified until A00 profiler evidence; device-code changes require NCU and PTX/SASS evidence. | Launch reduction without extra copy or synchronization. | Pending | Pending | Pending | Existing SM100 multimem kernel has a different hidden-shard ABI and TP4 multicast limits. | Pending | BLOCKED_ON_A00_EVIDENCE |
| A07 | Live containing region | Producer/consumer overlap is useful only if the traced dependency permits it. | Unspecified until caller, stream, and immediate consumer are observed live. | Communication overlaps independent useful work; region latency falls. | Pending | Pending | Pending | Stream/event and tensor-lifetime hazards; stock synchronous path remains fallback. | Pending | BLOCKED_ON_LIVE_TRACE |

## Invalid or interrupted bundles

- `raw/tp4-diagnostic/baseline-auto/` is retained but excluded. The first M16
  reference result completed, then the guard detected PID 1150919
  (`python -m omoe.gate_llama 128 --negative-control`) using CUDA while the
  four-card lock was still held. The launcher exited 75 before session 2 and the
  directory carries `INCOMPLETE.txt`; none of its latency samples enter A00 or the
  oracle.

## Production enable/fallback policy

Current policy: no replacement is enabled. A future implementation must dispatch
without a device-to-host read and must key on the full supported tuple:

`world_size x topology x phase x local_M x hidden x dtype x layout x graph_mode x backend`

Every unvalidated tuple, every losing TP4 bucket, and all TP8 buckets until external
acceptance must call the stock `GroupCoordinator.all_gather_into_tensor` path.
