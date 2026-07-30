# Task 11 external TP8/DP8/EP8 acceptance recipe

These commands were not run on the audited host: it exposes four B200 GPUs and
has only cached GLM-5.2 NVFP4 configuration metadata, not the checkpoint
shards. More importantly, the current Task-11 experiment already fails
mandatory local exact BF16 correctness, so external execution cannot promote
it.

The recipe below freezes a future checkpoint-backed lane. It deliberately
refuses the candidate arm until a separately audited SGLang integration
exists; it must never time stock while labeling the arm as candidate.

## Immutable preparation

Run this in one allocation on an eight-B200 node through that site's campaign
scheduler:

```bash
export TASK11_KH=/path/to/committed/task11/kernel-harness
export TASK11_SGLANG=/path/to/committed/task11/sglang
export TASK11_CACHE=/path/to/empty/task-local/11_indexer_wk_weights_decode
export TASK11_EVIDENCE="${TASK11_CACHE}/external"
export SGLANG_PYTHON=/path/to/sglang-python
export PYTHONPATH="${TASK11_SGLANG}/python"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export DG_JIT_CACHE_DIR="${TASK11_CACHE}/deepgemm/dg_jit"
export SGLANG_DG_CACHE_DIR="${TASK11_CACHE}/deepgemm/sglang"
export TRITON_CACHE_DIR="${TASK11_CACHE}/triton"
export TORCH_EXTENSIONS_DIR="${TASK11_CACHE}/torch_extensions"
export CUDA_CACHE_PATH="${TASK11_CACHE}/cuda"
export XDG_CACHE_HOME="${TASK11_CACHE}/xdg"

mkdir -p "${TASK11_EVIDENCE}"

cd "${TASK11_KH}"
git merge-base --is-ancestor \
  070ad056bf00fcdeaa95d71d4a0a43458894d799 HEAD
git status --short

cd "${TASK11_SGLANG}"
git merge-base --is-ancestor \
  c7565dba14221c900df749af18a74052aee91158 HEAD
git status --short
```

Reject the lane unless every worker reports a distinct B200 UUID, the exact
committed trees, consistent CUDA/PyTorch/CUTLASS identities, and the same
fused BF16 weight ABI.

## Current candidate arm: mandatory refusal

The terminal SGLang head intentionally contains no Task-11 integration. This
command must stop before any server launch:

```bash
cd "${TASK11_SGLANG}"
"${SGLANG_PYTHON}" - <<'PY'
from pathlib import Path

roots = [
    Path("python/sglang/srt/layers/attention/dsa/dsa_indexer.py"),
    Path("python/sglang/srt/layers/glm52_opt"),
]
needles = (
    "task11_indexer_wk_weights_decode_one_sm",
    "TASK11_CUTLASS_MANIFEST",
    "cutlass_bf16_candidate",
)
text = "\n".join(
    path.read_text()
    for root in roots
    for path in ([root] if root.is_file() else root.rglob("*.py"))
)
present = [needle for needle in needles if needle in text]
if present:
    raise SystemExit(f"unexpected Task-11 production integration: {present}")
raise SystemExit(
    "Task-11 disposition is no-replacement; refusing to time stock as an "
    "explicitly selected candidate"
)
PY
```

Only a separately reviewed successor with a default-off immutable
model/layer/prefix/dtype/shape/stream/graph/topology dispatch may define a
candidate server arm. It must first repeat exact local projection and consumer
checks and every required same-process M16/M32 eager/graph containing-region
series.

## Frozen stock server

```bash
cd "${TASK11_SGLANG}"
export SGLANG_GLM52_OPT=0
export SGLANG_JIT_DEEPGEMM_PRECOMPILE=0
export SGLANG_DEEPGEMM_PDL=0

"${SGLANG_PYTHON}" -m sglang.launch_server \
  --model-path nvidia/GLM-5.2-NVFP4 \
  --trust-remote-code \
  --quantization modelopt_fp4 \
  --tp 8 \
  --dp 8 \
  --enable-dp-attention \
  --moe-a2a-backend deepep \
  --deepep-mode low_latency \
  --moe-runner-backend flashinfer_trtllm \
  --cuda-graph-bs-decode 16 32 \
  --max-running-requests 256 \
  --mem-fraction-static 0.85 \
  --reasoning-parser glm45 \
  --tool-call-parser glm47 \
  --enable-metrics \
  --host 0.0.0.0 \
  --port 30000
```

Runtime evidence, not the CLI alone, must prove:

- `GlmMoeDsaForCausalLM -> DeepseekV2Attention -> Indexer`;
- prefix `model.layers.<layer>.self_attn.indexer.wk_weights_proj`;
- checkpoint `wk` and `weights_proj` shards fused in K-then-gate row order;
- local M16/M32, K6144, N160, BF16 operands and caller-owned BF16 output;
- TP8/DP8/EP8 rank ownership and no C4 or attention-projection substitution;
- eager dual-stream and graph split-single-stream selection with every
  event/wait dependency and non-target node unchanged;
- exact K128 values, gate32 values, page-64 cache bytes, scores, and stock
  top-k selected-set semantics;
- candidate hit/fallback counters when a future candidate arm exists.

## Exact decode loads

Global concurrency 128 and 256 target local DP8 M16 and M32. The all-rank trace
must confirm the actual local bucket on every rank.

```bash
PYTHONPATH="${TASK11_SGLANG}/python" \
  "${SGLANG_PYTHON}" -m sglang.benchmark.serving \
  --backend sglang \
  --base-url http://127.0.0.1:30000 \
  --model nvidia/GLM-5.2-NVFP4 \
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
  --output-file "${TASK11_EVIDENCE}/m16.jsonl"

PYTHONPATH="${TASK11_SGLANG}/python" \
  "${SGLANG_PYTHON}" -m sglang.benchmark.serving \
  --backend sglang \
  --base-url http://127.0.0.1:30000 \
  --model nvidia/GLM-5.2-NVFP4 \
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
  --output-file "${TASK11_EVIDENCE}/m32.jsonl"
```

For an eligible successor, use full server restarts in
stock/candidate, candidate/stock, stock/candidate order. Preserve every raw
request, maximum-rank critical-path sample, startup log, graph trace, and
candidate hit/fallback count. Run the repository's GLM-5.2 NVFP4 accuracy
suite against both arms and require no checkpoint-accuracy or server
TTFT/latency regression.

TP4, config-only metadata, a synthetic checkpoint, or stock execution under a
candidate label cannot satisfy this lane.
