# External validation blocker

Date: 2026-07-22

## Blocking facts

The following production validation could not be performed in this session:

1. `/mnt/OS-oKqEXySb/models/GLM-5.2-NVFP4` exists but is empty. There is no
   checkpoint/config/tokenizer payload with which to launch a real GLM-5.2
   SGLang prefill request.
2. The session has exclusive access only to physical GPU 3, exposed as logical
   GPU 0 through `CUDA_VISIBLE_DEVICES=3`. The host has four GPUs total, while
   production acceptance requires one node with eight ranks and TP8/DP8/EP8.
3. The instruction to use only the visible/authorized GPU precludes using the
   other three host GPUs. Therefore even the independent four-rank diagnostic
   lane could not be run.

No gate was weakened or relabeled. A one-GPU exact-ABI leaf measurement is not
an eight-rank result, and a hypothetical four-rank result would not replace the
eight-rank gate.

## What remains unvalidated

| Required production evidence | Status |
|---|---|
| Real-request backend/callable trace with launch flags | blocked by empty checkpoint |
| Live local token, context, request-packing, and sparse-index distributions | blocked by empty checkpoint |
| Live cache preparation, score/top-k, page-table transform, and attention region | blocked by empty checkpoint |
| Actual production graph/eager mode and scheduler/stream overlap | blocked by empty checkpoint |
| TP8/DP8/EP8 rank execution and maximum-across-ranks latency | blocked by eight-rank hardware availability |
| Three full-region paired baselines | not run |
| Complete SGLang prefill baseline and candidate comparison | not run |
| Eight-rank correctness/graph/overlap gate | not run |
| Eight-rank end-to-end prefill improvement | not run |
| Four-rank TP4/DP4/EP4 diagnostic | not run; only one GPU was authorized |

The deterministic single-sequence and eight-sequence index tables in the
serving-native workloads are diagnostic inputs. They do not resolve the missing
live-distribution evidence.

## Preserved useful evidence

The blocker does not erase the valid local findings:

- [`reachability.md`](reachability.md) records the current source dispatch chain
  and its limitations.
- [`runtime_abi_trace.json`](runtime_abi_trace.json) records the exact one-rank
  FlashInfer/TRT-LLM callable, tensors, eager/capture state, stream, and device.
- [`isolated_baseline_01.json`](isolated_baseline_01.json),
  [`isolated_baseline_02.json`](isolated_baseline_02.json), and
  [`isolated_baseline_03.json`](isolated_baseline_03.json) preserve three paired
  stock controls.
- Raw Nsight Systems and Nsight Compute reports remain under
  `profile/dsa-prefill-trtllm-m4096-{stock,pdl-off}-20260722/`.
- SGLang commit `b03db3f648f9db5b9264638716d20adacc510d6e` preserves the exact
  source trial; commit `5a444f66cf5764d2d76003a3a4c4631af152a253` preserves its rollback.

## Required external validation lane

If this path is revisited, the production lane must retain all of these
requirements:

1. Provision and record an immutable GLM-5.2 checkpoint/config revision.
2. Launch the current stock SGLang tree on eight B200 ranks with TP8/DP8/EP8,
   `SGLANG_GLM52_OPT=0`, and the intended production flags.
3. Issue a real local-M4096 prefill request and capture the backend class,
   callable, dtypes/layouts, actual request and top-k distributions, page/cache
   metadata, graph mode, streams, and dominant kernels.
4. Record at least three uncontended stock baselines, using maximum latency
   across ranks, for the attention leaf, the complete DSA region (cache
   preparation through score/top-k and attention), and end-to-end SGLang
   prefill.
5. Only for a future candidate that clears the 3% paired leaf gate, run the same
   correctness, graph/overlap, full-region, and end-to-end comparisons in the
   eight-rank lane. Keep unsupported buckets on stock.

The rejected PDL-off trial does not merit promotion while waiting for that
lane. Stock fallback is active now.
