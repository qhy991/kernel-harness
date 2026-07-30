# External checkpoint-backed TP8/DP8/EP8 recipe

These commands document a future eight-B200 validation node with the exact
`zai-org/GLM-5.2-FP8` checkpoint. They were not run on this four-GPU host.
The present candidates already fail mandatory local performance, so external
evidence cannot promote them.

## Immutable preparation

```bash
export SGLANG_ROOT=/path/to/task09/sglang
export HARNESS_ROOT=/path/to/task09/kernel-harness
export TASK09_CACHE=/path/to/empty/task09-cache
export SGLANG_PYTHON=/path/to/sglang-python
export PYTHONPATH="${SGLANG_ROOT}/python"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export TORCH_EXTENSIONS_DIR="${TASK09_CACHE}/torch_extensions"
export TRITON_CACHE_DIR="${TASK09_CACHE}/triton"
export TVM_FFI_CACHE_DIR="${TASK09_CACHE}/tvm_ffi"
export SGLANG_DG_CACHE_DIR="${TASK09_CACHE}/deepgemm"
export DG_JIT_CACHE_DIR="${TASK09_CACHE}/deepgemm"
export CUDA_CACHE_PATH="${TASK09_CACHE}/cuda"
export XDG_CACHE_HOME="${TASK09_CACHE}/xdg"
export SGLANG_DEEPGEMM_PDL=1

test "$(git -C "${SGLANG_ROOT}" rev-parse HEAD)" = \
  "4024710430a696b93f0d8347a2b484425aa091a7"
test -z "$(git -C "${SGLANG_ROOT}" status --porcelain)"
test -z "$(git -C "${HARNESS_ROOT}" status --porcelain)"
```

Submit this as one indivisible eight-GPU allocation through the external
scheduler. The local single-B200 wrapper is not an eight-GPU allocator.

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

Do not force standalone shared-expert mode. Stop if the normal loader/runtime
selects fused shared experts, Waterfill, routed/grouped W2, a wrong prefix, or
any local shape other than M4096/N6144/K2048 at the down leaf.

## Mandatory fail-closed candidate preflight

Current source intentionally has no Task 09 production selector. Confirm that
before any candidate-labelled server run:

```bash
cd "${SGLANG_ROOT}"
"${SGLANG_PYTHON}" - <<'PY'
from pathlib import Path

root = Path("python/sglang")
needle = "task09_dense_down_prefill"
hits = [
    str(path)
    for path in root.rglob("*.py")
    if needle in path.read_text()
]
if not hits:
    raise SystemExit(
        "Task 09 production integration is absent; refusing to time stock "
        "as an explicitly selected candidate"
    )
raise SystemExit(f"unexpected unaudited Task 09 integration: {hits}")
PY
```

Only a separately audited successor may add an exact-bucket default-off
profile. Unsupported layer, phase, shape, dtype, packed recipe, stream, graph,
topology, overlap, or output-ownership metadata must select stock before
candidate launch; selected candidate errors must propagate.

## Exact load and trace

Normal DP8 prefill resolves a 2048 chunk size. Sixteen 2048-token prompts
target two chunks per DP rank, but an independent trace must prove local M4096:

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
  --output-file /path/to/evidence/task09-prefill.jsonl
```

Accept a successor only if per-rank traces prove standalone shared-expert
weight identity, local M4096/N6144/K2048, TP8/DP8/EP8, DeepEP low-latency,
eager execution, production PDL=true, exact packed pointers/strides, caller
stream/output, SBO/TBO events, unchanged merge ordering, and one explicit
candidate invocation without retry.

Use stock/candidate full-process restarts in stock-candidate,
candidate-stock, stock-candidate order. Retain checkpoint correctness and raw
same-process leaf, apply, complete-region, and overlap samples. Every one of
the four estimators in every three-by-50-pair series must reach 1.03.
