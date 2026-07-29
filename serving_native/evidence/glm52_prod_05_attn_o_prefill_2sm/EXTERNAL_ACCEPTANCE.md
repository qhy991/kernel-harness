# External TP8/DP8/EP8 acceptance

Task 05 is already terminal as `no-replacement`: every current candidate
fails the local leaf gate. External topology cannot rescue that failure, so
`external_acceptance_pending` is false and there is deliberately no candidate
launch command.

This runbook preserves an exact stock checkpoint-backed reachability command
for a future source hypothesis. It must not be cited as acceptance of the
rejected Task 05 portfolio.

## Required external system

Use one uncontended eight-B200 node with the real
`zai-org/GLM-5.2-FP8` checkpoint. Do not substitute the locally cached NVIDIA
NVFP4 snapshot. The external node must provide its own scheduler capable of
leasing all eight GPUs; the current host's
`/home/qinhaiyan/glm52-goal-runs/with_flexible_gpu.sh` intentionally leases
only one of four GPUs and cannot execute this lane.

Run the following from a clean documentation-only descendant of exact SGLang
runtime base `0a723222cf653758dcf5ad677453b226f1981444`.

```bash
set -euo pipefail

export SGLANG_ROOT=/absolute/path/to/task05-sglang
export MODEL_PATH=/absolute/path/to/zai-org--GLM-5.2-FP8
export RUN_ROOT=/absolute/new/path/task05-attn-o-prefill-stock
export EXPECTED_RUNTIME_BASE=0a723222cf653758dcf5ad677453b226f1981444
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PYTHONPATH="${SGLANG_ROOT}/python"

test "$(git -C "${SGLANG_ROOT}" merge-base "${EXPECTED_RUNTIME_BASE}" HEAD)" = \
  "${EXPECTED_RUNTIME_BASE}"
test -z "$(
  git -C "${SGLANG_ROOT}" diff --name-only \
    "${EXPECTED_RUNTIME_BASE}..HEAD" |
  grep -v '^docs/glm52_task05_attn_o_prefill_2sm.md$' || true
)"
test -z "$(git -C "${SGLANG_ROOT}" status --porcelain)"
test -f "${MODEL_PATH}/config.json"
test ! -e "${RUN_ROOT}"
mkdir -p "${RUN_ROOT}"/{cache/deepgemm,cache/triton,cache/torch_extensions,profile,provenance}

export DG_JIT_CACHE_DIR="${RUN_ROOT}/cache/deepgemm"
export SGLANG_DG_CACHE_DIR="${RUN_ROOT}/cache/deepgemm"
export TRITON_CACHE_DIR="${RUN_ROOT}/cache/triton"
export TORCH_EXTENSIONS_DIR="${RUN_ROOT}/cache/torch_extensions"
export CUDA_CACHE_PATH="${RUN_ROOT}/cache/cuda"
export XDG_CACHE_HOME="${RUN_ROOT}/cache/xdg"
export SGLANG_TORCH_PROFILER_DIR="${RUN_ROOT}/profile"
export SGLANG_ENABLE_JIT_DEEPGEMM=1
export SGLANG_JIT_DEEPGEMM_PRECOMPILE=0
export SGLANG_GLM52_OPT=0

mkdir -p "${CUDA_CACHE_PATH}" "${XDG_CACHE_HOME}"
git -C "${SGLANG_ROOT}" rev-parse HEAD > "${RUN_ROOT}/provenance/sglang.head"
git -C "${SGLANG_ROOT}" diff "${EXPECTED_RUNTIME_BASE}..HEAD" \
  > "${RUN_ROOT}/provenance/sglang-doc-only.patch"
nvidia-smi --query-gpu=index,uuid,name,driver_version,clocks.sm,clocks.mem,pstate \
  --format=csv,noheader > "${RUN_ROOT}/provenance/gpus-start.csv"
test "$(wc -l < "${RUN_ROOT}/provenance/gpus-start.csv")" -eq 8
realpath "${MODEL_PATH}" > "${RUN_ROOT}/provenance/checkpoint.path"
(
  cd "$(realpath "${MODEL_PATH}")"
  find -L . -type f -print0 | LC_ALL=C sort -z | xargs -0 -r sha256sum
) > "${RUN_ROOT}/provenance/checkpoint-files.sha256"
sha256sum "${RUN_ROOT}/provenance/checkpoint-files.sha256" \
  > "${RUN_ROOT}/provenance/checkpoint-manifest.sha256"
```

## Exact stock server command

Submit this process through the eight-GPU node's scheduler and retain its
stdout/stderr. The topology is TP8/DP8/EP8; DP attention makes attention TP
rank-local, and the server divides the global chunked-prefill limit by DP8,
so 32,768 global tokens admit 4,096 tokens per DP rank.

```bash
cd "${SGLANG_ROOT}"

python3 -m sglang.launch_server \
  --model-path "${MODEL_PATH}" \
  --tp-size 8 \
  --dp-size 8 \
  --ep-size 8 \
  --enable-dp-attention \
  --load-balance-method round_robin \
  --moe-a2a-backend deepep \
  --deepep-mode auto \
  --chunked-prefill-size 32768 \
  --max-prefill-tokens 32768 \
  --max-running-requests 8 \
  --trust-remote-code \
  --reasoning-parser glm45 \
  --tool-call-parser glm47 \
  --mem-fraction-static 0.85 \
  --host 127.0.0.1 \
  --port 30000 \
  2>&1 | tee "${RUN_ROOT}/stock-server.log"
```

Wait for `http://127.0.0.1:30000/health_generate` to return success. Before
measurement, run the request command once as an unrecorded warmup so the exact
M4096 stock DeepGEMM source is compiled and the caches are stable.

## Exact rank-local M4096 request

This creates eight fixed 4096-token prompts at once. Round-robin DP admission
must place one request on each DP rank. The one-token output supplies a
post-prefill step without changing the named prefill bucket.

```bash
cd "${SGLANG_ROOT}"

python3 -m sglang.benchmark.serving \
  --backend sglang \
  --base-url http://127.0.0.1:30000 \
  --model "${MODEL_PATH}" \
  --tokenizer "${MODEL_PATH}" \
  --dataset-name random \
  --num-prompts 8 \
  --random-input-len 4096 \
  --random-output-len 1 \
  --random-range-ratio 1 \
  --request-rate inf \
  --max-concurrency 8 \
  --seed 5 \
  --output-file "${RUN_ROOT}/stock-request.jsonl"
```

## Exact layer-profile command

After the warmup, start the profiler client in one CPU shell, then issue the
same request command in another. The client blocks until it has captured the
prefill and following step and writes per-rank traces plus `server_args.json`.

```bash
cd "${SGLANG_ROOT}"

python3 -m sglang.profiler \
  --url http://127.0.0.1:30000 \
  --output-dir "${RUN_ROOT}/profile" \
  --num-steps 2 \
  --profile-by-stage \
  --merge-profiles \
  --profile-prefix task05-stock
```

The retained server log, profiler trace, generated DeepGEMM cache, and request
record must jointly prove all of the following:

1. The checkpoint architecture is `GlmMoeDsaForCausalLM`.
2. The reached layer is `model.layers.<n>.self_attn.o_proj`, implemented by
   `RowParallelLinear` with `input_is_parallel=True`, attention TP size one,
   local weight `[6144, 16384]`, and `reduce_results=False`.
3. Every rank's reached prefill GEMM is exactly M4096/N6144/K16384. A trace
   with uneven DP assignment or another M must be rejected, not relabeled.
4. The activation and weight scales are packed int32 UE8M0 K128 with the
   exact shapes and strides in `REPORT.md`, and the output is BF16.
5. The selected stock kernel is the current PDL/148, six-stage,
   swap-AB 240x128x128 cooperative binary, with no Triton fallback or helper.
6. All O-projection, quantizer, DeepGEMM, and output operations stay on the
   reached production stream; there is no attention-O collective.
7. Production prefill is eager. Any captured graph is diagnostic and cannot
   be substituted for the eager server path.

## Future candidate rule

There is no Task 05 candidate selector to turn on. The diagnostic CUTLASS
shared objects and DeepGEMM overlay under Kernel-Harness are not production
artifacts and must not be copied into SGLang.

A future task must first introduce one fail-closed exact-shape candidate,
repeat every local leaf/apply/RowParallel three-by-ten 1.03 gate, and preserve
the same ABI, allocation, stream, topology, and graph semantics. Only then may
the external lane be duplicated into stock and candidate arms with AB/BA
server order, immutable checkpoint/request manifests, accuracy checks, and
trace-equivalent non-target work. Default must remain off until every such
gate passes.
