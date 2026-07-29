# External TP8/DP8/EP8 validation commands

These commands were **not run** on the audited four-B200/no-checkpoint host.
Task 30 already failed its mandatory local containing-region gate, so an
external result cannot promote this revision. They freeze the exact future
full-route and checkpoint lane without implying acceptance.

## Immutable source and build preparation

Use Task 30 SGLang source commit
`f9e00543c8aece7c2dc37005128a794b7bc5f466`, the exact
`zai-org/GLM-5.2-FP8` checkpoint, and a new external-node task cache:

```bash
export SGLANG_ROOT=/path/to/task30/sglang
export TASK30_CACHE=/path/to/task-local/30_moe_w2_prefill_psum
export W2_MANIFEST="${TASK30_CACHE}/deepgemm/w2_prefill_variants/manifest.json"
export PYTHONPATH="${SGLANG_ROOT}/python"
export TORCH_EXTENSIONS_DIR="${TASK30_CACHE}/torch_extensions"
export TRITON_CACHE_DIR="${TASK30_CACHE}/triton"
export CUDA_CACHE_PATH="${TASK30_CACHE}/cuda"
export XDG_CACHE_HOME="${TASK30_CACHE}/xdg"
export TVM_FFI_CACHE_DIR="${TASK30_CACHE}/tvm-ffi"
export SGLANG_DG_CACHE_DIR="${TASK30_CACHE}/deepgemm"
export DG_JIT_CACHE_DIR="${TASK30_CACHE}/deepgemm"
export TORCH_CUDA_ARCH_LIST=10.0
export MAX_JOBS=1

cd "${SGLANG_ROOT}"
git rev-parse HEAD
/path/to/sglang-python third_party/deepgemm_w2_prefill/build_variants.py \
  --output "${TASK30_CACHE}/deepgemm/w2_prefill_variants" --force
/path/to/sglang-python third_party/deepgemm_w2_prefill/build_variants.py \
  --output "${TASK30_CACHE}/deepgemm/w2_prefill_variants" \
  --audit-materialization
sha256sum "${W2_MANIFEST}"
```

Reject unless:

- manifest SHA256 is
  `9bee8aac4df9213cf64f9d92ca611785d0da4b4ecb239377ff7da0bb1cc75891`;
- DeepGEMM is `edcf77b276965de8f03cdc47c23f01b08bf7c7ab`,
  CUTLASS is `f3fde58372d33e9a5650ba7b80fc48b3b49d40c8`, and fmt is
  `553ec11ec06fbe0beebfbb45f9dc3c9eabd83d28`;
- the normalized build plan is `9c3896ef36e4...`;
- stock and PSUM source trees are both `4bfc233540d0...`; and
- stock and PSUM DSOs hash to `4bf3d73962a4...` and `f8cca6b3d785...`
  when the external compiler identity is exactly the same. Otherwise retain a
  new complete compiler/build/binary provenance set instead of assuming binary
  identity.

Do not enable the stage-7 variant. It failed every local source-effect series.

## Frozen server arguments

Use the same arguments for every full restart:

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export SGLANG_DEEPGEMM_PDL=1
export SGLANG_JIT_DEEPGEMM_PRECOMPILE=0
export SGLANG_OPT_USE_JIT_EP_ACTIVATION=1
export SGLANG_OPT_FIX_MEGA_MOE_MEMORY=1

SERVER_ARGS=(
  --model-path zai-org/GLM-5.2-FP8
  --trust-remote-code
  --tp 8
  --dp 8
  --ep 8
  --enable-dp-attention
  --moe-a2a-backend deepep
  --deepep-mode auto
  --moe-runner-backend deep_gemm
  --chunked-prefill-size 4096
  --max-prefill-tokens 32768
  --max-running-requests 64
  --mem-fraction-static 0.85
  --reasoning-parser glm45
  --tool-call-parser glm47
  --enable-metrics
  --host 0.0.0.0
  --port 30000
)
```

For the stock arm, explicitly disable every inherited candidate:

```bash
export SGLANG_GLM52_OPT=0
unset SGLANG_GLM52_OPT_PROFILE
unset SGLANG_GLM52_OPT_OPS
unset SGLANG_GLM52_W13_PREFILL_VARIANT
unset SGLANG_GLM52_W13_PREFILL_MANIFEST
unset SGLANG_GLM52_SWIGLU_QUANT_PREFILL_VARIANT
unset SGLANG_GLM52_W2_PREFILL_VARIANT
unset SGLANG_GLM52_W2_PREFILL_MANIFEST

cd "${SGLANG_ROOT}"
/path/to/sglang-python -m sglang.launch_server "${SERVER_ARGS[@]}"
```

For the candidate arm, change only the two W2 settings:

```bash
export SGLANG_GLM52_OPT=0
unset SGLANG_GLM52_OPT_PROFILE
unset SGLANG_GLM52_OPT_OPS
unset SGLANG_GLM52_W13_PREFILL_VARIANT
unset SGLANG_GLM52_W13_PREFILL_MANIFEST
unset SGLANG_GLM52_SWIGLU_QUANT_PREFILL_VARIANT
export SGLANG_GLM52_W2_PREFILL_VARIANT=psum
export SGLANG_GLM52_W2_PREFILL_MANIFEST="${W2_MANIFEST}"

cd "${SGLANG_ROOT}"
/path/to/sglang-python -m sglang.launch_server "${SERVER_ARGS[@]}"
```

Candidate startup must report exact TP8/DP8/EP8, DP attention, normal DeepEP
AUTO prefill, DeepGEMM runner, eager prefill, PDL true, 148 SMs, TC-util target
100, distinct stock/candidate DSOs and JIT roots, and successful module-state
independence. It must explicitly warm the PSUM E32/N6144/K2048 signature.
Startup, manifest, or exact ABI failure is a failed candidate arm, never a
stock timing.

## Checkpoint load and fair performance series

After each complete stock or candidate server restart:

```bash
PYTHONPATH="${SGLANG_ROOT}/python" \
  /path/to/sglang-python -m sglang.benchmark.serving \
  --backend sglang \
  --base-url http://127.0.0.1:30000 \
  --model zai-org/GLM-5.2-FP8 \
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
  --output-file /path/to/evidence/task30-${SERIES}-${ARM}.jsonl

cd "${SGLANG_ROOT}"
PYTHONPATH="${SGLANG_ROOT}/python" \
  /path/to/sglang-python test/registered/8-gpu-models/test_glm52_fp8.py
```

Run complete server restarts with initial order AB, BA, AB for three
independent series and retain every ordered raw sample. Keep only traced
rank/layer observations whose W2 bucket is exactly E32, 32,982 valid rows,
35,200 aligned rows, N6144/K2048, packed scale `[35200,4]` stride
`[1,35200]`, endpoint `[32]` ending at 35,101, recipes `None`, expected-M1024,
compiled-NK, no gap zeroing, and eager normal DeepEP. Do not infer this bucket
from request length or client concurrency.

## Dispatch-to-combine Nsight Systems trace

For one identity-only trace per arm, wrap the same server command:

```bash
mkdir -p /path/to/evidence/task30-${ARM}-nsys
cd "${SGLANG_ROOT}"
nsys profile \
  -c cudaProfilerApi \
  --capture-range-end=stop \
  --kill=none \
  --trace=cuda,nvtx,osrt \
  --sample=none \
  --cpuctxsw=none \
  --force-overwrite=true \
  -o /path/to/evidence/task30-${ARM}-nsys/server \
  /path/to/sglang-python -m sglang.launch_server "${SERVER_ARGS[@]}"
```

Then trigger the CUDA-profiler capture range around the exact prefill load:

```bash
PYTHONPATH="${SGLANG_ROOT}/python" \
  /path/to/sglang-python -m sglang.benchmark.serving \
  --backend sglang \
  --base-url http://127.0.0.1:30000 \
  --model zai-org/GLM-5.2-FP8 \
  --dataset-name random \
  --num-prompts 8 \
  --random-input-len 4096 \
  --random-output-len 1 \
  --random-range-ratio 0 \
  --request-rate inf \
  --max-concurrency 1 \
  --seed 0 \
  --temperature 0 \
  --profile \
  --profile-activities CUDA_PROFILER \
  --output-details \
  --output-file /path/to/evidence/task30-${ARM}-nsys/client.jsonl
```

The trace is evidence only if all ranks preserve identical normal-DeepEP
dispatch/scatter, stock W13, stock activation/packed quant, combine work,
subbatch split, streams, events, TBO/SBO/async settings, PDL, output
allocations, and rank selection between arms. Only W2 may change. Require:

- no endpoint adapter, scan, copy, or host read;
- exactly one selected GemmType-5 W2 launch on the exact bucket;
- no candidate-to-stock retry;
- direct packed-int32 activation scales and the retained endpoint pointer;
- identical combine-visible output and checkpoint accuracy;
- maximum-rank dispatch-to-combine critical-path samples; and
- all four estimators at least `1.03x` in every leaf, W13-to-W2 region, and
  full dispatch-to-combine series.

Even a passing external run cannot promote this exact revision because its
mandatory local containing-region gate already failed. A future revision must
first clear that local gate and remain default off until every external gate
also passes.
