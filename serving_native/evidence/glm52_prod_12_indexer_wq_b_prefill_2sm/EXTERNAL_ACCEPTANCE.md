# Task 12 external TP8/DP-attention acceptance recipe

These commands were not run on the audited host: it exposes four B200 GPUs and
does not contain the pinned `zai-org/GLM-5.2-FP8` checkpoint shards. The local
campaign also ends `no-replacement`; every eligible exact candidate loses the
mandatory local leaf gate. External validation is therefore not needed to
close this task and cannot promote the retained evidence wrappers.

The recipe below freezes the checkpoint-backed lane for a future successor.
TP4, the locally cached NVFP4 configuration, or synthetic exact-ABI tensors
must never be relabeled as TP8 FP8 acceptance.

## Immutable preparation

Run in one allocation on an eight-B200 host through that site's campaign GPU
scheduler:

```bash
export TASK12_KH=/path/to/committed/task12/kernel-harness
export TASK12_SGLANG=/path/to/committed/task12/sglang
export TASK12_CACHE=/path/to/empty/task-local/12_indexer_wq_b_prefill
export TASK12_EVIDENCE="${TASK12_CACHE}/external"
export SGLANG_PYTHON=/path/to/sglang-python
export PYTHONPATH="${TASK12_SGLANG}/python"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export DG_JIT_CACHE_DIR="${TASK12_CACHE}/deepgemm/dg_jit"
export SGLANG_DG_CACHE_DIR="${TASK12_CACHE}/deepgemm/sglang"
export TRITON_CACHE_DIR="${TASK12_CACHE}/triton"
export TORCH_EXTENSIONS_DIR="${TASK12_CACHE}/torch_extensions"
export CUDA_CACHE_PATH="${TASK12_CACHE}/cuda"
export XDG_CACHE_HOME="${TASK12_CACHE}/xdg"

cd "${TASK12_KH}"
git merge-base --is-ancestor \
  070ad056bf00fcdeaa95d71d4a0a43458894d799 HEAD
git status --short

cd "${TASK12_SGLANG}"
test "$(git rev-parse HEAD)" = \
  c7565dba14221c900df749af18a74052aee91158
git status --short
```

Reject the lane unless all eight workers report distinct B200 UUIDs, the
expected committed trees, the same CUDA/PyTorch/DeepGEMM identities, and the
packed ABI recorded here.

## Current candidate arm: mandatory refusal

The final SGLang tree intentionally contains no Task-12 production
integration. This preflight must stop before a server launch:

```bash
cd "${TASK12_SGLANG}"
"${SGLANG_PYTHON}" - <<'PY'
from pathlib import Path

roots = [
    Path("python/sglang/srt/layers/quantization/fp8.py"),
    Path("python/sglang/srt/layers/attention/dsv4/indexer.py"),
    Path("python/sglang/srt/layers/glm52_opt"),
]
needles = (
    "task12_indexer_wq_b_prefill",
    "TASK12_CUTLASS_MANIFEST",
    "indexer_wq_b_prefill_deepgemm_nk",
)
text = "\n".join(
    path.read_text()
    for root in roots
    for path in ([root] if root.is_file() else root.rglob("*.py"))
)
present = [needle for needle in needles if needle in text]
if present:
    raise SystemExit(f"unexpected Task-12 production integration: {present}")
raise SystemExit(
    "Task-12 disposition is no-replacement; refusing to time stock as an "
    "explicitly selected candidate"
)
PY
```

Only a separately reviewed successor may create a default-off candidate arm.
Its immutable dispatch must check the exact layer prefix, FP8 method,
M4096/N4096/K2048 shape, EXTEND mode, packed int32 UE8M0 strides, caller-owned
BF16 output, current stream, and eager prefill policy. Unsupported cases and
candidate failures must fail closed.

## Frozen stock server

```bash
cd "${TASK12_SGLANG}"
export SGLANG_GLM52_OPT=0
export SGLANG_JIT_DEEPGEMM_PRECOMPILE=0
export SGLANG_DEEPGEMM_PDL=0

"${SGLANG_PYTHON}" -m sglang.launch_server \
  --model-path zai-org/GLM-5.2-FP8 \
  --revision ba978f7d347eaf65d22f1a86833408afdb953541 \
  --trust-remote-code \
  --tp 8 \
  --dp 8 \
  --enable-dp-attention \
  --moe-a2a-backend deepep \
  --deepep-mode normal \
  --moe-runner-backend deep_gemm \
  --disable-cuda-graph \
  --max-running-requests 8192 \
  --mem-fraction-static 0.85 \
  --reasoning-parser glm45 \
  --tool-call-parser glm47 \
  --enable-metrics \
  --host 0.0.0.0 \
  --port 30000
```

Runtime instrumentation—not the CLI alone—must prove:

- `C4Indexer -> indexer.wq_b -> Fp8LinearMethod.apply`;
- prefix `model.layers.<layer>.self_attn.indexer.wq_b`, op context
  `index_q_upproj`, and no attention `q_b_proj` substitution;
- local M4096, K2048, N4096, FP8 E4M3 operands, packed-int32 UE8M0 K128
  scales with strides `[1,4096]`, and caller-owned BF16 output;
- EXTEND, normal/current-stream eager execution, no promotional PCG/BCG arm,
  and unchanged non-target work;
- exact fused prepared-query FP8 bytes, FP32 head weights, score validity,
  row-wise sparse top-k sets, cache layout, and downstream attention input.

## Exact balanced-prefill load

The actual all-rank trace must prove local M4096; request concurrency alone is
not accepted as a proxy for the bucket.

```bash
mkdir -p "${TASK12_EVIDENCE}"
PYTHONPATH="${TASK12_SGLANG}/python" \
  "${SGLANG_PYTHON}" -m sglang.benchmark.serving \
  --backend sglang \
  --base-url http://127.0.0.1:30000 \
  --model zai-org/GLM-5.2-FP8 \
  --dataset-name random \
  --num-prompts 32768 \
  --random-input-len 4096 \
  --random-output-len 1 \
  --random-range-ratio 0 \
  --request-rate inf \
  --max-concurrency 32768 \
  --seed 0 \
  --temperature 0 \
  --output-details \
  --output-file "${TASK12_EVIDENCE}/balanced-prefill.jsonl"
```

For an eligible successor, use complete server restarts in
stock/candidate, candidate/stock, stock/candidate order. Preserve all-rank
bucket traces, maximum-rank critical-path samples, startup logs, candidate
hit/fallback counts, raw requests, and accuracy outputs.

## Checkpoint accuracy

```bash
cd "${TASK12_SGLANG}"
PYTHONPATH="${TASK12_SGLANG}/python" \
  "${SGLANG_PYTHON}" test/registered/8-gpu-models/test_glm52_fp8.py
```

Promotion requires checkpoint accuracy, exact route/topology/consumer
semantics, no non-target changes or fallback, every required same-process
estimator at least 1.03, and no server latency or throughput regression.
