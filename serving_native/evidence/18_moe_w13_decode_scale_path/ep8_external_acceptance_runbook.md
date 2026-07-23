# External EP8 and server acceptance runbook

This runbook must execute on one node with eight B200 GPUs and the exact FP8
GLM-5.2 checkpoint. It has two phases. Phase A is useful diagnostic evidence,
but only Phase B can accept a production bucket.

## Prerequisites

- Clean copies of the two goal commits.
- Eight visible B200s with no competing CUDA work.
- SGLang commit
  `f93f8867b4bc124c9809c9110ec7361ed11b6b4a` or an explicitly reviewed
  descendant.
- The exact stock DeepEP and DeepGEMM artifact hashes recorded in
  `deepep_stock_build_record.md`, or a newly pinned/rebuilt artifact with a
  complete provenance record.
- The exact FP8 GLM-5.2 checkpoint. Do not substitute the local NVFP4 model.
- `SGLANG_DEEPGEMM_PDL=1`; stock reference has
  `SGLANG_GLM52_OPT=0`.

Record GPU UUIDs, topology, clocks, repository status/SHAs, package/import
paths, environment, server command, checkpoint identity, and every output
hash.

## Phase A: lower-level eager EP8 diagnostic

From Kernel-Harness, under the site-wide eight-GPU scheduler:

```text
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  serving_native/tools/run_moe_w13_ep8_external_region.sh \
  <new-output-directory> [stock-deepep-overlay]
```

The script refuses fewer than eight visible GPUs, runs three ten-sample paired
trials for each current-source M16/M32 region, checks all eight rank identities
and a common DeepEP binary, requires registry hits and post-timing fresh-input
correctness, and writes raw samples plus SHA256SUMS.

This phase resolves the current-source expected-M geometry and tests whether
the registry delta survives an eager dispatch-to-combine region. It does not
exercise the production scheduler's CUDA graph or overlap and must be labeled
`external_ep8_lower_level_eager_not_server_acceptance`.

## Phase B: exact FP8 SGLang server acceptance

Launch the verified balanced B200 configuration from
`docs_new/src/snippets/configs/zai-org/glm-5.2.jsx`, including:

```text
--tp 8
--dp 8
--enable-dp-attention
--moe-a2a-backend deepep
```

Freeze all other server, EAGLE, memory, chunking, request, prompt, output-token,
seed, and sampling settings. Explicitly include M16 and M32 in the decode CUDA
graph capture set when required by that SGLang revision.

Run stock and candidate as alternating full server restarts in the same
uncontended session:

```text
# Stock
SGLANG_GLM52_OPT=0

# Candidate policy under test
SGLANG_GLM52_OPT=1
SGLANG_GLM52_OPT_PROFILE=serving_safe
SGLANG_GLM52_OPT_OPS=moe_gate_proj
SGLANG_GLM52_OPT_M_BUCKETS=moe_gate_proj:16|32
SGLANG_GLM52_OPT_HIT_FILE=<unique-hit-file>
```

For each bucket, collect at least three paired trials and the raw per-request
and per-token distributions. Require:

1. exact token/output correctness against stock for the frozen requests;
2. registry hits only at the explicitly enabled M bucket;
3. at least 3% paired p50 improvement for the complete
   dispatch-to-combine region;
4. at least 3% paired p50 improvement for end-to-end decode;
5. no regression in any enabled bucket or required tail-latency metric;
6. successful warmup, capture, and repeated CUDA graph replay with alternating
   live inputs;
7. preserved DeepEP handles, hooks, streams, signals, waits, recipes, output
   order, and W2 overlap return contract;
8. no extra scale pack/cast, allocation, copy, or synchronization in the
   candidate trace.

Capture paired Nsight Systems traces that map dispatch, W13,
SwiGLU+quant, W2, combine, signal, and wait intervals. Confirm the exact W13
kernel binding with Nsight Compute only if device code or launch configuration
differs.

## Promotion rule

Enable M16 and M32 independently. A losing or unmeasured bucket remains stock.
Phase A, EP4, isolated W13, NVFP4, or a favorable single trial cannot satisfy
Phase B. If Phase B is unavailable, preserve all artifacts, record the external
validation blocker, and leave `SGLANG_GLM52_OPT=0`.
