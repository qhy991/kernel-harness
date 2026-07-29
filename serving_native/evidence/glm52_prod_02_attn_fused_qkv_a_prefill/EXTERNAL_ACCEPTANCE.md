# Task 02 external TP8/DP8/EP8 acceptance

These commands were not run on the audited four-B200/no-checkpoint host. They
freeze the remaining checkpoint-backed acceptance lane. A server restart
comparison is not a substitute for the already binding same-process
leaf/apply/region gates, and an explicit candidate failure must never be timed
as stock.

## Immutable preparation

Use the final committed Task 02 repositories and the exact
`zai-org/GLM-5.2-FP8` checkpoint:

```bash
export TASK02_KH=/path/to/task02/kernel-harness
export TASK02_SGLANG=/path/to/task02/sglang
export TASK02_CACHE=/path/to/task-local/02-attn_fused_qkv_a_prefill
export TASK02_EVIDENCE=/path/to/task-local/02-attn_fused_qkv_a_prefill/external
export PYTHONPATH="${TASK02_SGLANG}/python"

cd "${TASK02_KH}"
git merge-base --is-ancestor \
  e6ddb0f27a9206b705e70d9029b2a9d10fe457c2 HEAD
git merge-base --is-ancestor \
  099e403d91d47fe8379b1ace31d7e46925cdb8f4 HEAD
git status --short

cd "${TASK02_SGLANG}"
git merge-base --is-ancestor \
  57ea0e8dd98b90d9cf33098b11316ba7f5628bdf HEAD
git merge-base --is-ancestor \
  811ed57af0929bebc48a1655e7e666bac8cd75cd HEAD
git status --short

sha256sum \
  python/sglang/srt/environ.py \
  python/sglang/srt/layers/glm52_opt/context.py \
  python/sglang/srt/layers/quantization/fp8.py \
  python/sglang/srt/layers/quantization/fp8_utils.py \
  python/sglang/srt/models/deepseek_v2.py
```

Reject unless both worktrees are clean and the five SGLang source hashes are,
in order:

```text
36a857a88e9c42b7d59dd832ed899744a815627724fb60bcecf2b822be290094
3d27f6fc5a2b825d25adbc377791a1d8db58f4bfd9121ecfd322b6e3ae060a82
8a640b1916cdf1bd04b6f7f2953b6e61f55633542d9710855973deecd7ebd257
58657c2cfa1281dd6fac489791950b54586a868c51fbc9ba69b4621894e0f4ad
6e9a8c85396e496da379f997875ff795fd25d817b84496180c44dd223d5b7b0b
```

The installed `sgl-deep-gemm` tree and loaded `_C.so` must match the hashes in
`PRE_GPU_AUDIT.md`. Use task-local DeepGEMM, Triton, Torch-extension and
profiler caches. On a managed external node, wrap every CUDA command in that
node's campaign allocator; do not bypass GPU scheduling.

## Same-process boundary recheck

Before server startup, reproduce the three binding same-process eager lanes on
one physical B200 from the exact committed trees:

```bash
mkdir -p "${TASK02_EVIDENCE}/same_process"
cd "${TASK02_KH}"

for task in \
  linear_fused_qkv_a_prefill_m4096 \
  linear_fused_qkv_a_fp8_linear_apply_prefill_m4096 \
  linear_fused_qkv_a_projection_split_two_rmsnorm_prefill_m4096
do
  /path/to/campaign-gpu-allocator -- \
    env \
      SGLANG_ROOT="${TASK02_SGLANG}" \
      SGLANG_JIT_DEEPGEMM_PRECOMPILE=0 \
      SGLANG_DEEPGEMM_PDL=0 \
      DG_CACHE_DIR="${TASK02_CACHE}/deepgemm" \
      TRITON_CACHE_DIR="${TASK02_CACHE}/triton" \
      TORCH_EXTENSIONS_DIR="${TASK02_CACHE}/torch_extensions" \
      PYTHONPATH="${TASK02_KH}:${TASK02_SGLANG}/python" \
      /path/to/sglang-python serving_native/runner.py \
        --task "${task}" \
        --candidate \
          serving_native/candidates/fused_qkv_a_prefill_sglang_integration.py \
        --execution-mode eager \
        --warmup 3 \
        --repeat 50 \
        --series 3 \
        --output "${TASK02_EVIDENCE}/same_process/${task}.json"
done
```

Audit every result with `serving_native/audit_result.py`. Every pooled,
order-balanced, AB and BA estimator in every series must be at least 1.03.
The same physical GPU, clocks, stream, tensors and output work must be retained
for each complete series.

## Frozen server environment

For both arms:

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export SGLANG_ROOT="${TASK02_SGLANG}"
export PYTHONPATH="${TASK02_SGLANG}/python"
export SGLANG_GLM52_OPT=0
export SGLANG_OPT_GLM52_FUSED_QKV_A_DECODE_DIRECT_NK=0
export SGLANG_JIT_DEEPGEMM_PRECOMPILE=0
export SGLANG_DEEPGEMM_PDL=0
export DG_CACHE_DIR="${TASK02_CACHE}/deepgemm"
export TRITON_CACHE_DIR="${TASK02_CACHE}/triton"
export TORCH_EXTENSIONS_DIR="${TASK02_CACHE}/torch_extensions"
```

For the stock arm:

```bash
export SGLANG_OPT_GLM52_FUSED_QKV_A_PREFILL_DIRECT_NK=0
```

For the candidate arm, change only:

```bash
export SGLANG_OPT_GLM52_FUSED_QKV_A_PREFILL_DIRECT_NK=1
```

Launch either arm:

```bash
cd "${TASK02_SGLANG}"
/path/to/campaign-gpu-allocator -- \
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

Startup and runtime tracing must prove, rather than infer from CLI arguments:

- exact checkpoint and layer/weight identity;
- TP8/DP8/EP8 with DP attention, and replicated attention TP1 for this
  projection;
- DeepEP AUTO resolving to normal prefill;
- exact `ForwardMode.EXTEND`, rank-local M4096/N2624/K6144;
- no input scatter or collective at the target boundary;
- the packed activation/weight ABI and BF16 output in `PRE_GPU_AUDIT.md`;
- stock dynamic-M/N/K versus candidate compiled-N/K eager identities;
- identical quantizer, split views, two RMSNorm kernels, streams, allocations
  and non-target event sequence;
- zero candidate fallback or reference delegation;
- PDL=false and no global state change.

If the exact external route resolves to PCG or BCG instead of eager, stop. Add
three independent same-process 50-pair graph performance series at leaf,
apply, and region boundaries, in addition to semantic liveness, before any
promotion.

## Exact prefill load, trace and checkpoint test

Run the exact M4096 load against each arm:

```bash
PYTHONPATH="${TASK02_SGLANG}/python" \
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
    --output-file "${TASK02_EVIDENCE}/prefill-m4096.jsonl"
```

Capture a stage profiler trace for the same server:

```bash
PYTHONPATH="${TASK02_SGLANG}/python" \
  /path/to/sglang-python -m sglang.benchmark.one_batch_server \
    --model None \
    --base-url http://127.0.0.1:30000 \
    --batch-size 8 \
    --input-len 4096 \
    --output-len 1 \
    --dataset-name random \
    --temperature 0 \
    --profile \
    --profile-by-stage \
    --profile-activities CPU GPU \
    --profile-output-dir "${TASK02_EVIDENCE}/profile"
```

Run the registered checkpoint test:

```bash
cd "${TASK02_SGLANG}"
PYTHONPATH="${TASK02_SGLANG}/python" \
  /path/to/sglang-python \
    test/registered/8-gpu-models/test_glm52_fp8.py
```

Server-level stock/candidate restarts in AB, BA, AB order across three
independent series are required as an end-to-end regression check, but they
cannot replace the same-process boundary gates. Retain raw requests, all-rank
traces, maximum-rank critical-path samples, startup logs and accuracy output.

Promotion is allowed only if checkpoint accuracy passes, exact route/topology
and semantic liveness pass, no non-target kernel changes, no explicit
candidate failure/fallback, every required same-process boundary estimator is
at least 1.03 in every series, and server TTFT/latency shows no regression.
Otherwise the flag remains default-off.
