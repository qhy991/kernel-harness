# Future immutable checkpoint-backed TP8/DP8/EP8 recipe

These commands are documentation for one external eight-B200 node with the
exact `zai-org/GLM-5.2-FP8` checkpoint. They were not run on this four-GPU
host. Task 08 already fails mandatory local performance, so external evidence
cannot promote the current candidates.

The current source intentionally has no production Task 08 dispatch. An
explicit candidate lane must fail closed rather than launch or time stock.

## Immutable preparation

```bash
export SGLANG_ROOT=/path/to/task08/sglang
export HARNESS_ROOT=/path/to/task08/kernel-harness
export TASK08_CACHE=/path/to/empty/task08-cache
export SGLANG_PYTHON=/path/to/sglang-python
export PYTHONPATH="${SGLANG_ROOT}/python"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export TORCH_EXTENSIONS_DIR="${TASK08_CACHE}/torch_extensions"
export TRITON_CACHE_DIR="${TASK08_CACHE}/triton"
export TVM_FFI_CACHE_DIR="${TASK08_CACHE}/tvm_ffi"
export SGLANG_DG_CACHE_DIR="${TASK08_CACHE}/deepgemm"
export DG_JIT_CACHE_DIR="${TASK08_CACHE}/deepgemm"
export CUDA_CACHE_PATH="${TASK08_CACHE}/cuda"
export XDG_CACHE_HOME="${TASK08_CACHE}/xdg"
export SGLANG_DEEPGEMM_PDL=1

test "$(git -C "${SGLANG_ROOT}" rev-parse HEAD)" = \
  "4024710430a696b93f0d8347a2b484425aa091a7"
test -z "$(git -C "${SGLANG_ROOT}" status --porcelain)"
test -z "$(git -C "${HARNESS_ROOT}" status --porcelain)"
```

Submit this as one indivisible eight-GPU allocation through the external
scheduler. The local single-GPU campaign wrapper is not an eight-GPU
allocator.

## Frozen stock server

```bash
export SGLANG_GLM52_OPT=0
unset SGLANG_GLM52_OPT_PROFILE
unset SGLANG_GLM52_OPT_OPS
unset SGLANG_GLM52_OPT_M_BUCKETS

cd "${SGLANG_ROOT}"
"${SGLANG_PYTHON}" -m sglang.launch_server \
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

Do not force standalone shared-expert mode. Stop if the normal checkpoint
loader/runtime selects fused shared experts, Waterfill, a routed W13 path, a
wrong prefix, or any local shape other than M4096/N4096/K6144.

## Mandatory candidate fail-closed preflight

The present source must abort here because no production selector exists:

```bash
cd "${SGLANG_ROOT}"
"${SGLANG_PYTHON}" - <<'PY'
from pathlib import Path

dispatch = Path("python/sglang/srt/layers/glm52_opt/dispatch.py").read_text()
required = (
    "task08_dense_gate_up_prefill",
    "fp8_gemm_nt_task08_gated_dual",
)
missing = [name for name in required if name not in dispatch]
if missing:
    raise SystemExit(
        "Task 08 production integration is absent; refusing to time stock "
        f"as an explicitly selected candidate: {missing}"
    )
PY
```

Only a separately audited successor may add an exact-bucket, default-off
profile. Unsupported layer, phase, M/N/K, dtype, packed recipe, semantic,
stream, graph, topology or ABI must select stock before candidate launch;
post-selection errors must propagate.

## Exact load and trace requirement

Normal DP8 prefill resolves a 2048 chunk size. A global batch of sixteen
2048-token prompts targets two chunks per DP rank, but scheduler configuration
alone is not proof of local M4096:

```bash
PYTHONPATH="${SGLANG_ROOT}/python" \
  "${SGLANG_PYTHON}" -m sglang.benchmark.serving \
  --backend sglang \
  --base-url http://127.0.0.1:30000 \
  --model zai-org/GLM-5.2-FP8 \
  --dataset-name random \
  --num-prompts 16 \
  --random-input-len 2048 \
  --random-output-len 1 \
  --random-range-ratio 0 \
  --request-rate inf \
  --max-concurrency 16 \
  --seed 0 \
  --temperature 0 \
  --output-details \
  --output-file /path/to/evidence/task08-prefill.jsonl
```

Accept the lane only if an independent per-rank trace proves local M4096,
the standalone shared prefix and merged weight identity, TP8/DP8/EP8,
DeepEP low-latency, eager execution, production PDL=true, caller stream and
events, exact packed pointers/strides, unchanged down projection/merge, and
one explicit candidate invocation with no retry.

Use full stock/candidate process restarts in stock-candidate,
candidate-stock, stock-candidate order. Retain checkpoint correctness and raw
same-process leaf, apply, enlarged, containing-prefix, and production overlap
samples. Every estimator in every series must be at least 1.03. The current
Task 08 source is ineligible regardless because its local predecessor gate
already failed.
