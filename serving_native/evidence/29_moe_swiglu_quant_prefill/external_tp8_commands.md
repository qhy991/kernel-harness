# External TP8/DP8/EP8 commands

These commands were **not run** on the audited four-B200/no-target-checkpoint
host. Task 29 already failed a mandatory local containing-region gate, so an
external result cannot promote this revision. They freeze the exact future
checkpoint lane without claiming acceptance.

## Immutable source and cache preparation

Use SGLang commit `acf614cb955ab215c467a2d786c4a94818440728` descended from
the required base, the exact `zai-org/GLM-5.2-FP8` checkpoint, and an
external-node task cache:

```bash
export SGLANG_ROOT=/path/to/task29/sglang
export TASK29_CACHE=/path/to/task-local/29-moe_swiglu_quant_prefill
export PYTHONPATH="${SGLANG_ROOT}/python"
export TORCH_EXTENSIONS_DIR="${TASK29_CACHE}/torch_extensions"
export TRITON_CACHE_DIR="${TASK29_CACHE}/triton"
export CUDA_CACHE_PATH="${TASK29_CACHE}/cuda"
export XDG_CACHE_HOME="${TASK29_CACHE}/xdg"
export TVM_FFI_CACHE_DIR="${TASK29_CACHE}/tvm-ffi"
export SGLANG_DG_CACHE_DIR="${TASK29_CACHE}/deepgemm"
export DG_JIT_CACHE_DIR="${TASK29_CACHE}/deepgemm"
export TORCH_CUDA_ARCH_LIST=10.0
export MAX_JOBS=1

cd "${SGLANG_ROOT}"
git rev-parse HEAD
sha256sum \
  python/sglang/srt/layers/glm52_opt/swiglu_quant_prefill.py \
  python/sglang/srt/layers/glm52_opt/swiglu_quant_prefill_cuda.py \
  python/sglang/srt/layers/glm52_opt/kernels/cuda/swiglu_quant_prefill.cu
```

Reject unless the source hashes are respectively `edb275f704c6...`,
`66826a87f58b...`, and `030d084acb00...`.

## Frozen stock server

```bash
cd "${SGLANG_ROOT}"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export SGLANG_DEEPGEMM_PDL=1
export SGLANG_OPT_FIX_MEGA_MOE_MEMORY=0
unset SGLANG_GLM52_OPT
unset SGLANG_GLM52_OPT_PROFILE
unset SGLANG_GLM52_OPT_OPS
unset SGLANG_GLM52_SWIGLU_QUANT_PREFILL_VARIANT

/path/to/sglang-python -m sglang.launch_server \
  --model-path zai-org/GLM-5.2-FP8 \
  --trust-remote-code \
  --tp 8 \
  --dp 8 \
  --ep 8 \
  --enable-dp-attention \
  --moe-a2a-backend deepep \
  --deepep-mode auto \
  --moe-runner-backend deep_gemm \
  --chunked-prefill-size 4096 \
  --max-prefill-tokens 32768 \
  --max-running-requests 64 \
  --mem-fraction-static 0.85 \
  --reasoning-parser glm45 \
  --tool-call-parser glm47 \
  --enable-metrics \
  --host 0.0.0.0 \
  --port 30000
```

For a candidate restart, change only:

```bash
export SGLANG_GLM52_OPT=1
export SGLANG_GLM52_OPT_PROFILE=task29_swiglu_quant_prefill
export SGLANG_GLM52_OPT_OPS=moe_swiglu_quant_prefill
export SGLANG_GLM52_SWIGLU_QUANT_PREFILL_VARIANT=cuda_s8_v16_b128_cgld
```

Startup must report exact TP8/DP8/EP8, DP attention, DeepEP AUTO resolving
prefill to normal mode, DeepGEMM, eager prefill, PDL true, 148 SMs, and
successful per-rank candidate materialization. Any explicit startup or exact
ABI failure is a failed candidate arm, never a stock timing.

After candidate startup, retain and hash each rank's content-addressed
`sglang_glm52_swiglu_quant_prefill_31f18c54da65a2e9` image. The expected DSO
hash applies only when the external compiler/toolchain and binary are proven
identical; otherwise retain the external build plan, DSO hash, resources, and
generated code as a new provenance set.

## Checkpoint and prefill load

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
  --output-file /path/to/evidence/prefill-m4096.jsonl

cd "${SGLANG_ROOT}"
PYTHONPATH="${SGLANG_ROOT}/python" \
  /path/to/sglang-python test/registered/8-gpu-models/test_glm52_fp8.py
```

Use full server restarts in AB, BA, AB initial order for three independent
series. Retain only rank observations where the production bucket is exactly
E32, 32,982 valid rows, 35,200 aligned rows, BF16 width 4,096, FP8 width
2,048, group 128, packed scale `[35200,4]` stride `[1,35200]`, exact retained
endpoint, no recipes, and eager normal DeepEP.

Require identical dispatch/scatter, stock W13, stock W2, combine work, output
allocations, streams/events, and rank selection between arms; exactly two
stock activation launches versus one candidate launch; no adapter or
candidate-to-stock retry; checkpoint accuracy; maximum-rank critical path;
and all four estimators at least `1.03x` in every series.

The two-batch-overlap and Nsys lane would additionally require identical
subbatch split, metadata, SM budget, streams/events, and output work. It is
not authorized for this terminal revision because the local containing-region
gate already failed.
