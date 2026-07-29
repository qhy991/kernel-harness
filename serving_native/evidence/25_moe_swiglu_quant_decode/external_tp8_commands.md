# Future TP8/DP8/EP8 validation commands

These commands preserve the external acceptance contract for one eight-B200
node with the exact `zai-org/GLM-5.2-FP8` checkpoint. They were not run on the
audited four-GPU/no-weights host.

Task 25 is already **no-replacement** because every local containing-region
lane missed 1.03. These commands therefore document a future successor
candidate; an external result cannot promote the current candidate.

## Immutable preparation

Use SGLang source commit
`03b41db52f955d9816a62f393233936449e42553` or a separately audited successor.
Use an empty task-local cache for each full restart set.

```bash
export SGLANG_ROOT=/path/to/committed/task25/sglang
export TASK25_CACHE=/path/to/task-local/25-moe_swiglu_quant_decode
export PYTHONPATH="${SGLANG_ROOT}/python"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export TORCH_EXTENSIONS_DIR="${TASK25_CACHE}/torch_extensions"
export TRITON_CACHE_DIR="${TASK25_CACHE}/triton"
export TVM_FFI_CACHE_DIR="${TASK25_CACHE}/tvm_ffi"
export SGLANG_JIT_KERNEL_CACHE_DIR="${TASK25_CACHE}/sglang_jit"
export DEEPGEMM_JIT_CACHE_DIR="${TASK25_CACHE}/deepgemm"
cd "${SGLANG_ROOT}"
```

Reject the lane if the eight worker revisions, build identities, topology,
runtime semantics, or generated candidate hashes differ.

## Frozen stock server

```bash
export SGLANG_GLM52_OPT=0
unset SGLANG_GLM52_OPT_PROFILE
unset SGLANG_GLM52_OPT_OPS
unset SGLANG_GLM52_SWIGLU_QUANT_VARIANT
export SGLANG_DEEPGEMM_PDL=1

/path/to/sglang-python -m sglang.launch_server \
  --model-path zai-org/GLM-5.2-FP8 \
  --trust-remote-code \
  --tp 8 \
  --dp 8 \
  --enable-dp-attention \
  --moe-a2a-backend deepep \
  --deepep-mode low_latency \
  --moe-runner-backend deep_gemm \
  --cuda-graph-bs-decode 16 32 \
  --max-running-requests 256 \
  --mem-fraction-static 0.85 \
  --reasoning-parser glm45 \
  --tool-call-parser glm47 \
  --enable-metrics \
  --host 0.0.0.0 \
  --port 30000
```

## Hypothetical candidate server

Use the identical server command and change only these variables:

```bash
export SGLANG_GLM52_OPT=1
export SGLANG_GLM52_OPT_PROFILE=task25_swiglu_quant
export SGLANG_GLM52_OPT_OPS=moe_swiglu_quant
export SGLANG_GLM52_SWIGLU_QUANT_VARIANT=cuda_valid_cta
```

An explicit candidate request must abort on build, materialization, ABI, or
eligibility failure. It must never silently produce a stock timing.

## Exact decode loads

Global concurrency 128 and 256 target local DP8 decode buckets M16 and M32.
The trace, not the client setting, must prove actual per-rank bucket and
expected-M 4/5/8/9.

```bash
PYTHONPATH="${SGLANG_ROOT}/python" \
  /path/to/sglang-python -m sglang.benchmark.serving \
  --backend sglang \
  --base-url http://127.0.0.1:30000 \
  --model zai-org/GLM-5.2-FP8 \
  --dataset-name random \
  --num-prompts 384 \
  --random-input-len 1024 \
  --random-output-len 256 \
  --random-range-ratio 0 \
  --request-rate inf \
  --max-concurrency 128 \
  --seed 0 \
  --temperature 0 \
  --output-details \
  --output-file /path/to/evidence/m16.jsonl

PYTHONPATH="${SGLANG_ROOT}/python" \
  /path/to/sglang-python -m sglang.benchmark.serving \
  --backend sglang \
  --base-url http://127.0.0.1:30000 \
  --model zai-org/GLM-5.2-FP8 \
  --dataset-name random \
  --num-prompts 768 \
  --random-input-len 1024 \
  --random-output-len 256 \
  --random-range-ratio 0 \
  --request-rate inf \
  --max-concurrency 256 \
  --seed 0 \
  --temperature 0 \
  --output-details \
  --output-file /path/to/evidence/m32.jsonl
```

Use full process restarts in the alternating order stock/candidate,
candidate/stock, stock/candidate. Retain every raw request and maximum-rank
latency sample. Apply all four estimators per independent series to leaf
eager, independently captured leaf graph, full
dispatch→W13→activation→W2→combine eager, and production graph boundaries.

## Checkpoint accuracy

```bash
cd "${SGLANG_ROOT}"
PYTHONPATH="${SGLANG_ROOT}/python" \
  /path/to/sglang-python \
  test/registered/8-gpu-models/test_glm52_fp8.py
```

Repeat the TP8+DP8 checkpoint lane with the candidate environment and compare
outputs to stock before considering performance.

Accept only evidence that records all eight GPU UUIDs and maximum-rank
timings, resolved TP8/DP8/EP8 and DeepEP low-latency mode, exact ABI and
device counts, graph nodes and pointer stability, changed inputs/counts and
poison restoration, one candidate launch with no retry, unchanged non-target
kernel sequence, request success, checkpoint accuracy, and raw alternating
restart estimators. TP4, synthetic weights, or config-only checkpoint data
remain diagnostic.
