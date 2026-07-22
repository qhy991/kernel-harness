# Checkpoint-free DSA backend-class region

This fixture reaches the real
`DeepseekSparseAttnBackend.forward_extend` class and then the TRTLLM-gen leaf.
It includes metadata, fused RoPE/BF16-to-FP8 conversion, raw FP8 cache writes,
and attention. It deliberately excludes model projections, live indexer
score/top-k, collectives, scheduling, and server end-to-end behavior.

The decision-bearing `zeroed_v2` artifacts match FlashInfer's first-use
workspace contract by zeroing the semaphore workspace once during fixture
construction, outside timing. They were collected in one allocation on
physical B200 UUID `GPU-30b619de-87f2-1862-0d07-a595da8fe417`.

## Reachability hit counter

`results/backend_hit_trace_zeroed_v2.json` records exactly one leaf call from
the backend class with:

- prefill backend `trtllm`, `use_mha=false`, fused top-k enabled;
- eager execution, stream 0, no CUDA graph capture;
- FP8 query `[4096,1,64,576]`;
- raw FP8 KV `[513,1,64,576]`, including one dummy page;
- int32 physical sparse table `[4096,1,2048]`;
- 4096 clipped sparse lengths, all 2048, maximum context 32768;
- `backend="trtllm-gen"`;
- finite BF16 output `[4096,1,64,512]`.

The Python stack in the trace contains `forward_extend` and
`_forward_trtllm`, providing runtime evidence beyond source inspection.

## Paired stock controls

| Run | Reference p50 (ms) | Second stock p50 (ms) | Paired speedup p50 |
|---|---:|---:|---:|
| 01 | 0.990112 | 0.994096 | 0.998075x |
| 02 | 0.979568 | 0.979088 | 0.999608x |
| 03 | 0.993392 | 0.994288 | 0.998658x |

Reference median-of-medians is 0.990112 ms; the paired-speedup median is
0.998658x. The identity candidate checks deterministic runner wiring, not an
independent mathematical oracle.

## Region profile

The authoritative CUDA-event mean is 0.947472 ms over 20 iterations. Runtime
launch/GPU correlation joins recover exactly 20 launches of each kernel:

| Kernel | Mean (ms) | Share of event total |
|---|---:|---:|
| Q64 `PersistentKeepsAb` sparse attention | 0.833439 | 87.964% |
| `flashinfer::RopeQuantizeKernel` | 0.102480 | 10.816% |
| `set_mla_kv_buffer_kernel` | 0.003240 | 0.342% |
| residual stream/event gaps | 0.008314 | 0.877% |

The three device kernels sum to 99.123% of the event region. Relative to summed
kernel time, attention/RoPE/KV-store account for 88.743%/10.912%/0.345%.
Attention inside the backend is within about 0.3% of the direct-leaf stock
kernel, showing that the fixture reaches the same generated tactic.

The CPU NVTX range ends before synchronization, so temporal NVTX filtering
omits asynchronous GPU work. CUDA events and correlation-ID joins are the
authoritative region evidence.

## Scope and lifecycle caveats

The fixture imports SGLang's test-only model-runner seam, whose parallel
overrides are process-global. It is supported only through the normal
one-workload-per-process `serving_native/run.sh` path. The synthetic physical
top-k is causal and unique but is not live indexer output. A checkpoint-backed
request and TP8/DP8/EP8 acceptance remain external.
