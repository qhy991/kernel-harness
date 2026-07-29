# Future immutable TP8/DP8/EP8 validation recipe

These commands document the unavailable external acceptance lane on one
eight-B200 node with the exact `zai-org/GLM-5.2-FP8` checkpoint. They were not
run on this four-GPU/no-weights host.

Task 06 is already `no-replacement` because mandatory local performance lanes
fail. An external result cannot promote the current candidate. In addition,
the current source intentionally has no production Task 06 dispatch. Therefore
an explicit candidate server command must fail closed until a separately
audited successor adds that integration; it must never time stock as a
selected candidate.

The local campaign wrapper
`/home/qinhaiyan/glm52-goal-runs/with_flexible_gpu.sh` admits one of four
physical GPUs and cannot allocate TP8. The commands below must be submitted as
one allocation through the external site's eight-GPU scheduler. They are
documentation, not commands executed during this campaign.

## Immutable preparation

```bash
export SGLANG_ROOT=/path/to/committed/task06/sglang
export TASK06_CACHE=/path/to/empty/task-local/06-dense-gate-up-decode
export SGLANG_PYTHON=/path/to/sglang-python
export PYTHONPATH="${SGLANG_ROOT}/python"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export TORCH_EXTENSIONS_DIR="${TASK06_CACHE}/torch_extensions"
export TRITON_CACHE_DIR="${TASK06_CACHE}/triton"
export TVM_FFI_CACHE_DIR="${TASK06_CACHE}/tvm_ffi"
export SGLANG_JIT_KERNEL_CACHE_DIR="${TASK06_CACHE}/sglang_jit"
export DEEPGEMM_JIT_CACHE_DIR="${TASK06_CACHE}/deepgemm"
export SGLANG_JIT_DEEPGEMM_PRECOMPILE=0
cd "${SGLANG_ROOT}"

test "$(git rev-parse HEAD)" = "32165c92ec2a80e46db99e27430c4b7554379d9a"
test -z "$(git status --porcelain)"
test "$(sha256sum third_party/DeepGEMM-GLM52/build/deep_gemm/_C.so | cut -d' ' -f1)" = \
  "ff0c4707948ba260826499514e505634eb0f081de89b8fd280139687667ee6a5"
```

Reject the lane if any worker revision, build identity, topology, semantic
mode, graph node, or generated kernel hash differs.

## Frozen stock server

```bash
export SGLANG_GLM52_OPT=0
unset SGLANG_GLM52_OPT_PROFILE
unset SGLANG_GLM52_OPT_OPS
unset SGLANG_GLM52_OPT_M_BUCKETS
export SGLANG_DEEPGEMM_PDL=1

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

No option is toggled to manufacture standalone reachability. The immutable
production deployment must prove that its normal DeepEP loader/runtime selects
the standalone shared expert. If it selects fused shared expert or Waterfill,
Task 06 is ineligible and this lane must stop.

## Successor candidate server: mandatory fail-closed preflight

The current commit must stop here because no integration exists:

```bash
"${SGLANG_PYTHON}" - <<'PY'
from pathlib import Path

dispatch = Path(
    "python/sglang/srt/layers/glm52_opt/dispatch.py"
).read_text()
required = (
    "task06_shared_gate_up_decode",
    "fp8_gemm_nt_task06_one_sm",
    "fp8_gemm_nt_task06_gated_dual",
)
missing = [item for item in required if item not in dispatch]
if missing:
    raise SystemExit(
        "Task 06 production integration is absent; refusing to time stock as "
        f"the selected candidate: {missing}"
    )
PY
```

Only a separately audited successor that passes this preflight may use the
identical server command with a narrowly scoped, default-off profile:

```bash
export SGLANG_GLM52_OPT=1
export SGLANG_GLM52_OPT_PROFILE=task06_shared_gate_up_decode
export SGLANG_GLM52_OPT_OPS=shared_gate_up
export SGLANG_GLM52_OPT_M_BUCKETS='shared_gate_up:16|32'
```

It must then run the exact frozen server command above with no other change.
Any build, eligibility, ABI, topology, semantic, or launch failure must abort.

## Exact decode loads

Global concurrency 128 and 256 target local DP8 M16 and M32 buckets. Trace
evidence, not client configuration, must prove the actual per-rank M.

```bash
PYTHONPATH="${SGLANG_ROOT}/python" \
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
  --output-file /path/to/evidence/m16.jsonl

PYTHONPATH="${SGLANG_ROOT}/python" \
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
  --output-file /path/to/evidence/m32.jsonl
```

Use full process restarts in stock/candidate, candidate/stock,
stock/candidate order. Retain maximum-rank raw samples and recompute all four
estimators for leaf, apply, enlarged gate-up-plus-SwiGLU, standalone shared
prefix, and the production-active SBO critical-path eager and independently
captured graph windows.

## Checkpoint correctness

```bash
cd "${SGLANG_ROOT}"
PYTHONPATH="${SGLANG_ROOT}/python" \
  "${SGLANG_PYTHON}" test/registered/8-gpu-models/test_glm52_fp8.py
```

Accept only if all eight UUIDs, TP8/DP8/EP8 and DeepEP low-latency topology,
standalone shared identity, exact ABI, graph dependencies, pointer stability,
changed inputs/scales, poison restoration, one candidate launch with no retry,
unchanged non-target sequence, checkpoint accuracy, and every raw alternating
estimator are retained. TP4, config-only metadata, or synthetic alternate
stream remains diagnostic.
