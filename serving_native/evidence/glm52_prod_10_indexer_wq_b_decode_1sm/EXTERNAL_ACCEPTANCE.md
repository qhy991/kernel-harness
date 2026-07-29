# Task 10 external TP8/DP8/EP8 acceptance recipe

These commands were not run on the audited host: it exposes four B200 GPUs and
has only GLM-5.2 NVFP4 configuration metadata, not the exact FP8 checkpoint
weight shards. More importantly, the current Task-10 candidate already fails
mandatory local correctness/stability and CUDA-Graph performance gates, so an
external result cannot promote it.

The commands below freeze the checkpoint-backed lane for a future successor.
They deliberately fail closed at the candidate preflight until a separately
audited SGLang integration exists; they must never time stock while labeling
the arm as candidate.

## Immutable preparation

Run this as one allocation on an eight-B200 node through that site's campaign
GPU scheduler:

```bash
export TASK10_KH=/path/to/committed/task10/kernel-harness
export TASK10_SGLANG=/path/to/committed/task10/sglang
export TASK10_CACHE=/path/to/empty/task-local/10_indexer_wq_b_decode
export TASK10_EVIDENCE="${TASK10_CACHE}/external"
export SGLANG_PYTHON=/path/to/sglang-python
export PYTHONPATH="${TASK10_SGLANG}/python"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export DG_JIT_CACHE_DIR="${TASK10_CACHE}/deepgemm/dg_jit"
export SGLANG_DG_CACHE_DIR="${TASK10_CACHE}/deepgemm/sglang"
export TRITON_CACHE_DIR="${TASK10_CACHE}/triton"
export TORCH_EXTENSIONS_DIR="${TASK10_CACHE}/torch_extensions"
export CUDA_CACHE_PATH="${TASK10_CACHE}/cuda"
export XDG_CACHE_HOME="${TASK10_CACHE}/xdg"

cd "${TASK10_KH}"
git merge-base --is-ancestor \
  a648060c502f2ebcdb2126af7ed6f33e49a46cc3 HEAD
git status --short

cd "${TASK10_SGLANG}"
git merge-base --is-ancestor \
  0a723222cf653758dcf5ad677453b226f1981444 HEAD
git status --short
```

Reject the lane unless all eight workers report distinct B200 UUIDs, the exact
committed trees, CUDA/PyTorch/DeepGEMM/CUTLASS identities, and the same packed
ABI recorded by this task.

## Current candidate arm: mandatory refusal

The final Task-10 SGLang commit intentionally contains no production
integration. This command must stop before any server launch:

```bash
cd "${TASK10_SGLANG}"
"${SGLANG_PYTHON}" - <<'PY'
from pathlib import Path

roots = [
    Path("python/sglang/srt/layers/quantization/fp8.py"),
    Path("python/sglang/srt/layers/attention/nsa_indexer.py"),
    Path("python/sglang/srt/layers/glm52_opt"),
]
needles = (
    "task10_indexer_wq_b_decode_one_sm",
    "TASK10_CUTLASS_MANIFEST",
    "cutlass_packed_candidate",
)
text = "\n".join(
    path.read_text()
    for root in roots
    for path in ([root] if root.is_file() else root.rglob("*.py"))
)
present = [needle for needle in needles if needle in text]
if present:
    raise SystemExit(f"unexpected Task-10 production integration: {present}")
raise SystemExit(
    "Task-10 disposition is no-replacement; refusing to time stock as an "
    "explicitly selected candidate"
)
PY
```

Only a separately reviewed successor with a default-off, immutable
layer/prefix/ABI/shape/graph/topology dispatch may define a candidate server
arm. Its integration must first repeat the final-hash same-process M16/M32
leaf, `Fp8LinearMethod.apply`, `C4Indexer.compute_q`, preparation critical
path, and score/top-k eager and independently captured graph lanes with three
50-pair AB/BA series and all four estimators at least 1.03.

## Frozen stock server

The stock control is:

```bash
cd "${TASK10_SGLANG}"
export SGLANG_GLM52_OPT=0
export SGLANG_JIT_DEEPGEMM_PRECOMPILE=0
export SGLANG_DEEPGEMM_PDL=0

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

Runtime evidence—not the CLI alone—must prove:

- `DeepSeekV4 -> C4Indexer -> indexer.wq_b -> Fp8LinearMethod.apply`;
- prefix `model.layers.<layer>.self_attn.indexer.wq_b`, op-context
  `index_q_upproj`, and no attention `q_b_proj` substitution;
- local M16 and M32, K2048, N4096, FP8 E4M3 operands, packed-int32 UE8M0
  K128 scales with strides `[1,M]` and `[1,4096]`, and caller-owned BF16
  output;
- the production-active normal versus multi-stream route, graph capture
  policy, all event/wait dependencies, and unchanged non-target nodes;
- exact prepared-query FP8 bytes, FP32 scaled head weights, score validity,
  ordered sparse top-k indices, cache layout, and downstream attention input.

## Exact decode loads

Global concurrency 128 and 256 target local DP8 M16 and M32. The all-rank
trace must confirm the actual bucket on every rank.

```bash
PYTHONPATH="${TASK10_SGLANG}/python" \
  "${SGLANG_PYTHON}" -m sglang.benchmark.serving \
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
  --output-file "${TASK10_EVIDENCE}/m16.jsonl"

PYTHONPATH="${TASK10_SGLANG}/python" \
  "${SGLANG_PYTHON}" -m sglang.benchmark.serving \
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
  --output-file "${TASK10_EVIDENCE}/m32.jsonl"
```

For an eligible successor, use complete server restarts in
stock/candidate, candidate/stock, stock/candidate order. Preserve every raw
request, maximum-rank critical-path sample, startup log, graph trace, and
candidate hit/fallback count.

## Checkpoint accuracy

```bash
cd "${TASK10_SGLANG}"
PYTHONPATH="${TASK10_SGLANG}/python" \
  "${SGLANG_PYTHON}" test/registered/8-gpu-models/test_glm52_fp8.py
```

Promotion requires checkpoint accuracy, exact route/topology and consumer
semantics, no non-target changes or candidate fallback, every required
same-process estimator at least 1.03, and no server TTFT/latency regression.
TP4, NVFP4, config-only metadata, or a synthetic replacement cannot satisfy
this lane.
