# External EP8 production acceptance runbook

This runbook records the unchanged acceptance gate that cannot execute on the
four-GPU goal host. It is not evidence that the gate passed. Never run these
steps on four ranks, substitute EP4 artifacts, or label a raw eager DeepEP
buffer composition as the production overlap region.

## Prerequisites

- One uncontended node exposing eight B200 GPUs under that node's eight-GPU
  scheduler/lock. The local `with_all_gpus_lock.sh` exposes only GPUs 0-3 and
  cannot be used for this lane.
- The exact Kernel-Harness and SGLang commits recorded by the local campaign,
  with `SGLANG_GLM52_OPT=0` for every stock arm.
- The production DeepEP and DeepGEMM binaries, recipes, model/configuration,
  server launch flags, CUDA-graph settings, and dispatcher backend. Record
  import paths and binary hashes before measuring.
- A clean, new external artifact directory. Preserve every command, log,
  profiler report, raw sample, and failure.

## Required runtime reachability trace

At M16 and M32, record all eight ranks and prove rather than assume:

- GLM-5.2 reaches the masked W13 -> fused SwiGLU/quant -> masked W2 path;
- local expert count 32, slab 1024, K2048, N6144, and the actual runtime
  `expected_m` (the plan says 4/8; this checkout's source computes 5/9);
- W2 activation and weight scales are packed `int32` UE8M0 with their exact
  shapes and strides, with no online float pack or layout adapter;
- production dispatcher streams/events, recipes, `max_block_n`, overlap
  arguments/signals, optional W2 overlap return, PDL state, and graph mode;
- the concrete callable and kernel names observed during repeated production
  graph replay.

Any 4/8 versus 5/9 mismatch creates a separately named runtime workload; it
must not be hidden by renaming an existing result.

## Frozen stock baselines

Run three uncontended trials per bucket, retaining maximum rank latency and raw
samples, for:

- `deepep_ll_dispatch_decode_m16` and `deepep_ll_dispatch_decode_m32`;
- `deepep_ll_combine_decode_m16` and `deepep_ll_combine_decode_m32`;
- the exact production five-stage region
  `dispatch -> W13 -> SwiGLU+quant -> W2 -> combine`; and
- the complete GLM-5.2 server workload and its fixed request mix/SLA metric.

The standalone dispatch/combine tasks validate communication components. The
five-stage and server measurements must come from the reached production
dispatcher/graph adapter, not from summing component medians.

## Profile and comparison

Capture an Nsight Systems report of each stock five-stage bucket with CUDA,
NVTX, NCCL, CUDA-graph nodes, and OS runtime tracing. Identify allocations,
the fused handoff, grouped-GEMM launches, signals/waits, combine overlap, and
inter-kernel gaps inside named repeated samples. If a production-safe candidate
exists, compare stock/candidate in alternating order in one session for three
trials per bucket and retain all paired ratios.

A bucket may be enabled only when all of these pass:

1. fresh-input correctness on all ranks and no anomaly/tolerance failure;
2. paired p50 speedup of at least 3% in the exact bucket;
3. repeated production `DecodeCudaGraphRunner` capture/replay with changing
   graph-static inputs and live outputs;
4. unchanged recipes, streams, overlap/signal behavior, `max_block_n`, and
   return contract;
5. a faster full five-stage maximum-rank latency without another enabled
   bucket regressing; and
6. an improved complete-server end-to-end metric under the frozen workload and
   SLA.

## Fail-closed disposition

Until the artifacts above exist and pass, production policy is stock
SGLang/DeepGEMM/DeepEP for M16 and M32 and for every active or unknown overlap
state. Resolve the file named by `$SGLANG_GLM52_ENV_FILE`, the default
`/home/ubuntu/wwxq/cache/sglang/glm52_opt.env`, and the SGLang-repository
`glm52_opt/runtime.env` to OPT0 (or keep them absent) before setting
`SGLANG_GLM52_OPT=0`, because worker startup can re-apply those files. Local
single-GPU and EP4 results may prioritize this rerun, but cannot enable a
production bucket.
