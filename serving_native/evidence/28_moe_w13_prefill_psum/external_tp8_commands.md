# External TP8/DP8/EP8 validation commands

These commands were **not run** on the audited four-B200/no-checkpoint host.
Task 28 already failed its required local containing-region gate, so an
external result cannot promote this revision. They freeze the correct future
checkpoint lane without implying acceptance.

## Immutable preparation

Use the final committed Task 28 SGLang revision and the exact
`zai-org/GLM-5.2-FP8` checkpoint. Materialize the three DeepGEMM modules on the
external node from the tracked script and patch; never copy the mutable shared
checkout or reuse this host's absolute-path manifest.

```bash
export SGLANG_ROOT=/path/to/task28/sglang
export TASK28_CACHE=/path/to/task-local/28-moe_w13_prefill_psum
export W13_MANIFEST="${TASK28_CACHE}/deepgemm/w13_prefill_variants/manifest.json"
export PYTHONPATH="${SGLANG_ROOT}/python"
export MAX_JOBS=1

cd "${SGLANG_ROOT}"
/path/to/sglang-python third_party/deepgemm_w13_prefill/build_variants.py \
  --output "${TASK28_CACHE}/deepgemm/w13_prefill_variants" --force
/path/to/sglang-python third_party/deepgemm_w13_prefill/build_variants.py \
  --output "${TASK28_CACHE}/deepgemm/w13_prefill_variants" \
  --audit-materialization
sha256sum "${W13_MANIFEST}"
```

Reject unless the manifest reports DeepGEMM
`edcf77b276965de8f03cdc47c23f01b08bf7c7ab`, CUTLASS
`f3fde58372d33e9a5650ba7b80fc48b3b49d40c8`, fmt
`553ec11ec06fbe0beebfbb45f9dc3c9eabd83d28`, and XOR patch SHA256
`e5d75cf8116a3497e5677ab28e2800dda3af2a78b977092417c33b039735e134`.

## Frozen stock server

```bash
cd "${SGLANG_ROOT}"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export SGLANG_DEEPGEMM_PDL=1
unset SGLANG_GLM52_W13_PREFILL_VARIANT
unset SGLANG_GLM52_W13_PREFILL_MANIFEST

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

For the candidate restart, change only:

```bash
export SGLANG_GLM52_W13_PREFILL_VARIANT=psum
export SGLANG_GLM52_W13_PREFILL_MANIFEST="${W13_MANIFEST}"
```

Startup must report exact TP8/DP8/EP8, DP attention, DeepEP AUTO, DeepGEMM,
PDL=true, 148 SMs, 100% TC target, distinct stock/candidate DSOs and JIT roots,
and successful module-state independence. Any explicit candidate startup
failure is a failed arm, never a stock timing.

## Prefill load and checkpoint test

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

Run full server restarts in AB, BA, AB order for three independent series.
Trace each rank and retain only observations where AUTO actually resolves to
normal prefill and the selected rank-local W13 ABI is exactly E32,
35,200 aligned rows, K6144/N4096, packed-int32 scale stride `[1, 35200]`,
endpoint shape `[32]`, and recipes `None`. Do not infer this from client
concurrency.

Require identical ordered dispatch/scatter, activation/quant, W2 and combine
work in both arms; exactly one candidate W13 launch; no endpoint adapter; no
candidate-to-stock retry; maximum-rank critical-path samples; checkpoint
accuracy; and all four estimators >=1.03 in every series. Keep the candidate
default off unless all of those gates pass.
