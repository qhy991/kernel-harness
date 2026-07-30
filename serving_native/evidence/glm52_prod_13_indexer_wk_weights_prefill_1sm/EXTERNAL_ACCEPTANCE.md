# Task 13 external TP8/DP8/EP8 acceptance recipe

External acceptance is **not eligible**. Both locally correct candidates fail
mandatory leaf and complete dual-stream region latency, so checkpoint-backed
TP8 execution cannot promote either one.

The audited host exposes four B200 GPUs and cached GLM-5.2 configuration
metadata but no checkpoint shards. The recipe below freezes a future stock
verification lane and deliberately refuses a candidate arm until a separately
reviewed successor exists.

## Immutable eight-GPU preparation

Run inside one site-scheduler allocation on an eight-B200 node:

```bash
export TASK13_KH=/path/to/committed/task13/kernel-harness
export TASK13_SGLANG=/path/to/committed/task13/sglang
export TASK13_CACHE=/path/to/empty/task-local/13_indexer_wk_weights_prefill
export TASK13_EVIDENCE="${TASK13_CACHE}/external"
export SGLANG_PYTHON=/path/to/sglang-python
export PYTHONPATH="${TASK13_SGLANG}/python"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export DG_JIT_CACHE_DIR="${TASK13_CACHE}/deepgemm/dg_jit"
export SGLANG_DG_CACHE_DIR="${TASK13_CACHE}/deepgemm/sglang"
export TRITON_CACHE_DIR="${TASK13_CACHE}/triton"
export TORCH_EXTENSIONS_DIR="${TASK13_CACHE}/torch_extensions"
export CUDA_CACHE_PATH="${TASK13_CACHE}/cuda"
export XDG_CACHE_HOME="${TASK13_CACHE}/xdg"

mkdir -p "${TASK13_EVIDENCE}"

cd "${TASK13_KH}"
git merge-base --is-ancestor \
  070ad056bf00fcdeaa95d71d4a0a43458894d799 HEAD
git status --short

cd "${TASK13_SGLANG}"
git merge-base --is-ancestor \
  c7565dba14221c900df749af18a74052aee91158 HEAD
git status --short
```

Reject the lane unless every worker reports a distinct B200 UUID, the exact
committed trees and stack, and the fused BF16
`wk_weights_proj.weight[160,6144]` K-then-gate row ABI.

## Mandatory candidate refusal

The terminal SGLang tree intentionally has no Task 13 integration:

```bash
cd "${TASK13_SGLANG}"
"${SGLANG_PYTHON}" - <<'PY'
from pathlib import Path

roots = [
    Path("python/sglang/srt/layers/attention/dsa/dsa_indexer.py"),
    Path("python/sglang/srt/layers/glm52_opt"),
]
needles = (
    "task13_indexer_wk_weights_prefill",
    "TASK13_CUTLASS_MANIFEST",
    "persistent_clc_refine_128x64",
)
text = "\n".join(
    path.read_text()
    for root in roots
    for path in ([root] if root.is_file() else root.rglob("*.py"))
)
present = [needle for needle in needles if needle in text]
if present:
    raise SystemExit(f"unexpected Task-13 production integration: {present}")
raise SystemExit(
    "Task-13 disposition is no-replacement; refusing to time stock as an "
    "explicitly selected candidate"
)
PY
```

Only a separately audited successor with a default-off immutable
model/layer/prefix/dtype/M4096/stream/topology dispatch may define a candidate
arm. It must first pass the complete local Task 13 gate.

## Frozen stock server

```bash
cd "${TASK13_SGLANG}"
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
  --max-running-requests 256 \
  --mem-fraction-static 0.85 \
  --reasoning-parser glm45 \
  --tool-call-parser glm47 \
  --enable-metrics \
  --host 0.0.0.0 \
  --port 30000
```

An exact prefill probe may start with one 4096-token request per DP rank, but
the all-rank trace—not the CLI—must prove local M4096:

```bash
PYTHONPATH="${TASK13_SGLANG}/python" \
  "${SGLANG_PYTHON}" -m sglang.benchmark.serving \
  --backend sglang \
  --base-url http://127.0.0.1:30000 \
  --model nvidia/GLM-5.2-NVFP4 \
  --dataset-name random \
  --num-prompts 24 \
  --random-input-len 4096 \
  --random-output-len 1 \
  --random-range-ratio 0 \
  --request-rate inf \
  --max-concurrency 8 \
  --seed 0 \
  --temperature 0 \
  --output-details \
  --output-file "${TASK13_EVIDENCE}/stock-prefill-m4096.jsonl"
```

Runtime evidence must prove the `GlmMoeDsaForCausalLM -> Indexer` route,
rank-local M4096/N160/K6144 BF16 operands, K128/gate32 split, page-64 cache,
eager dual-stream dependencies, automatic PCG/BCG disable under DP attention
and DeepEP, exact outputs, and no C4 or attention-projection substitution.

TP4, config-only metadata, a synthetic checkpoint, a chunked shape other than
local M4096, or stock execution under a candidate label cannot satisfy this
lane.
