# Task 27 validation runbook

## Local one-B200 evidence bundle

Run exactly once from a clean Kernel-Harness documentation descendant
containing code commit
`23f2c6782803ec126e3fbf8bffc1fd3da0674960` and exact SGLang
`f49d21dc6cf1a459eb7b5a76552be6ac3953726b`. The output directory must not
already exist. The quarantined v5 path must never be reused.

```bash
set -euo pipefail

export KERNEL_HARNESS_PYTHON=/home/qinhaiyan/Kernel-Harness/.venv/bin/python
export TASK27_CACHE=/home/qinhaiyan/glm52-v2-goal-runs/cache/27-attn_o_decode_direct_nk
export TASK27_CODE_SHA=23f2c6782803ec126e3fbf8bffc1fd3da0674960
export TASK27_RUN_STAMP=20260728T194236Z
export TASK27_OUT="${TASK27_CACHE}/evidence/gpu-bundle-20260728-v6-${TASK27_CODE_SHA:0:12}-${TASK27_RUN_STAMP}"
export TASK27_ATTEMPT_SENTINEL="${TASK27_CACHE}/locks/gpu-bundle-v6-attempt-consumed"
export DG_JIT_CACHE_DIR="${TASK27_OUT}/cache/deepgemm"
export SGLANG_DG_CACHE_DIR="${TASK27_OUT}/cache/deepgemm"
export TRITON_CACHE_DIR="${TASK27_OUT}/cache/triton"
export TORCH_EXTENSIONS_DIR="${TASK27_OUT}/cache/torch_extensions"

test ! -e "${TASK27_OUT}"
test ! -e "${TASK27_OUT}.COMPLETE"
test ! -e "${TASK27_OUT}.COMPLETE.tmp"
test ! -e "${TASK27_ATTEMPT_SENTINEL}"
git -C /home/qinhaiyan/glm52-v2-goal-runs/worktrees/27-attn-o-decode-graph-only-root/kernel-harness \
  merge-base --is-ancestor \
  "${TASK27_CODE_SHA}" HEAD
test "$(
  git -C /home/qinhaiyan/glm52-v2-goal-runs/worktrees/27-attn-o-decode-graph-only-root/kernel-harness \
    diff --name-only "${TASK27_CODE_SHA}..HEAD" | LC_ALL=C sort
)" = "$(
  printf '%s\n' \
    profile/attn-o-decode-direct-nk-20260728/analysis/external_validation_runbook.md \
    profile/attn-o-decode-direct-nk-20260728/analysis/pre_gpu_review.md \
    profile/attn-o-decode-direct-nk-20260728/analysis/v5_contamination_postmortem.md |
    LC_ALL=C sort
)"
test "$(git -C /home/qinhaiyan/glm52-v2-goal-runs/worktrees/27-attn-o-decode-graph-only-root/sglang rev-parse HEAD)" = \
  f49d21dc6cf1a459eb7b5a76552be6ac3953726b
test -z "$(git -C /home/qinhaiyan/glm52-v2-goal-runs/worktrees/27-attn-o-decode-graph-only-root/kernel-harness status --porcelain)"
test -z "$(git -C /home/qinhaiyan/glm52-v2-goal-runs/worktrees/27-attn-o-decode-graph-only-root/sglang status --porcelain)"

/home/qinhaiyan/glm52-goal-runs/with_flexible_gpu.sh -- \
  bash /home/qinhaiyan/glm52-v2-goal-runs/worktrees/27-attn-o-decode-graph-only-root/kernel-harness/profile/attn-o-decode-direct-nk-20260728/harness/run_gpu_bundle.sh \
  "${TASK27_OUT}"

test -f "${TASK27_OUT}.COMPLETE"
test ! -e "${TASK27_OUT}.COMPLETE.tmp"
test -f "${TASK27_ATTEMPT_SENTINEL}/attempt.txt"
test "$(sed -n '1p' "${TASK27_ATTEMPT_SENTINEL}/attempt.txt")" = \
  task27-v6-attempt-consumed
test "$(sed -n '2p' "${TASK27_ATTEMPT_SENTINEL}/attempt.txt")" = \
  "output=${TASK27_OUT}"
test "$(sed -n '3p' "${TASK27_ATTEMPT_SENTINEL}/attempt.txt")" = \
  "kernel_harness_head=$(git -C /home/qinhaiyan/glm52-v2-goal-runs/worktrees/27-attn-o-decode-graph-only-root/kernel-harness rev-parse HEAD)"
test "$(sed -n '4p' "${TASK27_ATTEMPT_SENTINEL}/attempt.txt")" = \
  "sglang_head=f49d21dc6cf1a459eb7b5a76552be6ac3953726b"
test "$(wc -l < "${TASK27_OUT}.COMPLETE")" -eq 3
test "$(sed -n '1p' "${TASK27_OUT}.COMPLETE")" = task27-v6-complete
test "$(sed -n '2p' "${TASK27_OUT}.COMPLETE")" = \
  "$(sha256sum "${TASK27_OUT}/manifest.json")"
test "$(sed -n '3p' "${TASK27_OUT}.COMPLETE")" = \
  "$(sha256sum "${TASK27_OUT}/summary.json")"
test -z "$(find "${TASK27_OUT}" -perm /222 -print -quit)"
test ! -w "${TASK27_OUT}.COMPLETE"
test -z "$(find "${TASK27_ATTEMPT_SENTINEL}" -perm /222 -print -quit)"
```

The wrapper invocation must contain the runtime audit and all eight AB/BA
results. Exit 75 means no lease was available; it does not authorize bypassing
the scheduler. Any owned attempted bundle is finalized read-only, including a
failed one. Exit 78 means the one schema-wide v6 owned attempt was already
consumed and does not authorize another nonce. Only the read-only sibling
`.COMPLETE` marker means success. Never chmod an attempted bundle back to
writable and never rerun with either the same or a new path.

## External eight-B200 checkpoint lane

This host cannot run this gate: it has four B200s and no GLM-5.2 FP8
checkpoint. Run the following on one uncontended 8×B200 node with the exact
`zai-org/GLM-5.2-FP8` checkpoint. Do not substitute NVFP4. Run all external
lane snippets below in one Bash process so the strict shell options, exported
paths, and fail-closed helper functions remain active.

Prerequisites:

```bash
set -euo pipefail

export SGLANG_ROOT=/absolute/path/to/sglang-at-f49d21dc6
export MODEL_PATH=/absolute/path/to/zai-org--GLM-5.2-FP8
export RUN_ROOT=/absolute/new/path/task27-tp8-acceptance
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PYTHONPATH="${SGLANG_ROOT}/python"
export SGLANG_ENABLE_JIT_DEEPGEMM=1
export SGLANG_JIT_DEEPGEMM_PRECOMPILE=0
export SGLANG_GLM52_OPT=0
export EXPECTED_DEEPGEMM_VERSION=0.1.4
export EXPECTED_DEEPGEMM_SO_SHA256=0901459aa5687df50b030f1516d1de38afb24ed920d060583d932fb465f70a07
export EXPECTED_NVCC_SHA256=02afd6a20bd29fae33bf278fa847a4e9711db25afec4a1bf648be81a3b210af0
export CUDA_HOME=/usr/local/cuda
unset CUDA_PATH
export DG_JIT_CPP_STANDARD=20
export DG_JIT_DEBUG=0
export DG_JIT_PTXAS_VERBOSE=0
export DG_JIT_PTXAS_CHECK=0
export DG_JIT_WITH_LINEINFO=0
export DG_JIT_USE_NVRTC=0
export SGL_DG_USE_NVRTC=0
export DG_JIT_NVCC_COMPILER=/usr/local/cuda/bin/nvcc
export DG_JIT_DUMP_ASM=0
export DG_JIT_DUMP_PTX=0
export DG_JIT_DUMP_SASS=0
export DG_JIT_PRINT_COMPILER_COMMAND=0

test "$(git -C "${SGLANG_ROOT}" rev-parse HEAD)" = \
  f49d21dc6cf1a459eb7b5a76552be6ac3953726b
test -z "$(git -C "${SGLANG_ROOT}" status --porcelain)"
test -f "${MODEL_PATH}/config.json"
test ! -e "${RUN_ROOT}"
mkdir -p "${RUN_ROOT}"/{stock,candidate,profiles,provenance,cache/deepgemm,cache/triton,cache/torch_extensions}
export DG_JIT_CACHE_DIR="${RUN_ROOT}/cache/deepgemm"
export SGLANG_DG_CACHE_DIR="${RUN_ROOT}/cache/deepgemm"
export TRITON_CACHE_DIR="${RUN_ROOT}/cache/triton"
export TORCH_EXTENSIONS_DIR="${RUN_ROOT}/cache/torch_extensions"
nvidia-smi --query-gpu=index,uuid,name,driver_version,clocks.sm,clocks.mem,pstate \
  --format=csv,noheader > "${RUN_ROOT}/provenance/gpus-start.csv"
realpath "${MODEL_PATH}" > "${RUN_ROOT}/provenance/checkpoint.path"
(
  cd "$(realpath "${MODEL_PATH}")"
  find -L . -type f -print0 | LC_ALL=C sort -z | xargs -0 -r sha256sum
) > "${RUN_ROOT}/provenance/checkpoint-files.sha256"
sha256sum "${RUN_ROOT}/provenance/checkpoint-files.sha256" \
  > "${RUN_ROOT}/provenance/checkpoint-manifest.sha256"
sha256sum \
  "${SGLANG_ROOT}/test/registered/8-gpu-models/test_glm52_fp8.py" \
  > "${RUN_ROOT}/provenance/registered-test-source.sha256"
git -C "${SGLANG_ROOT}" status --porcelain=v1 > "${RUN_ROOT}/provenance/sglang.status"
git -C "${SGLANG_ROOT}" rev-parse HEAD > "${RUN_ROOT}/provenance/sglang.head"
```

First run the registered checkpoint correctness/performance contract with the
feature off and on. The wrapper deliberately replaces the test module's
hard-coded Hugging Face model name before the test method runs, so both lanes
consume the exact local checkpoint whose complete file manifest was hashed
above. `pipefail` makes a failing Python test fail the whole command even
though its output is also sent to `tee`.

```bash
set -euo pipefail

run_registered_contract() {
  local role=$1
  local enable=$2
  SGLANG_OPT_GLM52_ATTN_O_DECODE_DIRECT_NK="${enable}" \
  TASK27_REGISTERED_MODEL_PATH="$(realpath "${MODEL_PATH}")" \
    python3 - \
      "${SGLANG_ROOT}/test/registered/8-gpu-models/test_glm52_fp8.py" \
      2>&1 <<'PY' | tee "${RUN_ROOT}/${role}/registered-test.log"
import importlib.util
import os
from pathlib import Path
import sys
import unittest

test_path = Path(sys.argv[1]).resolve()
spec = importlib.util.spec_from_file_location(
    "task27_registered_glm52_fp8", test_path
)
if spec is None or spec.loader is None:
    raise RuntimeError(f"cannot load registered test: {test_path}")
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
module.GLM_52_FP8_MODEL_PATH = str(
    Path(os.environ["TASK27_REGISTERED_MODEL_PATH"]).resolve()
)
suite = unittest.defaultTestLoader.loadTestsFromTestCase(module.TestGlm52Fp8)
result = unittest.TextTestRunner(verbosity=2).run(suite)
raise SystemExit(0 if result.wasSuccessful() else 1)
PY
}

cd "${RUN_ROOT}"
run_registered_contract stock 0
run_registered_contract candidate 1
```

Create a byte-for-byte reproducible request manifest with the same checked-in
SGLang generator, local tokenizer, seed, lengths, and token-ID mode used by
every timed run. `random_range_ratio=1.0` is required for fixed 1024/256
lengths; a value of zero is not fixed-length in this SGLang revision.

```bash
write_request_manifest() {
  local output=$1
  python3 - \
    "$(realpath "${MODEL_PATH}")" \
    "${SGLANG_ROOT}/python/sglang/benchmark/datasets/random.py" \
    "${output}" <<'PY'
import hashlib
import json
from pathlib import Path
import random
import sys

import numpy as np
from transformers import AutoTokenizer

from sglang.benchmark.datasets.random import sample_random_requests

model_path = Path(sys.argv[1]).resolve()
generator_path = Path(sys.argv[2]).resolve()
output_path = Path(sys.argv[3])
random.seed(27)
np.random.seed(27)
tokenizer = AutoTokenizer.from_pretrained(
    model_path, trust_remote_code=True, local_files_only=True
)
rows = sample_random_requests(
    input_len=1024,
    output_len=256,
    num_prompts=1024,
    range_ratio=1.0,
    tokenizer=tokenizer,
    dataset_path="",
    random_sample=False,
    return_text=False,
)
assert len(rows) == 1024
assert all(row.prompt_len == 1024 and row.output_len == 256 for row in rows)
document = {
    "schema_version": 1,
    "model_path": str(model_path),
    "seed": 27,
    "dataset_name": "random-ids",
    "tokenize_prompt": True,
    "num_prompts": 1024,
    "input_len": 1024,
    "output_len": 256,
    "random_range_ratio": 1.0,
    "generator_sha256": hashlib.sha256(generator_path.read_bytes()).hexdigest(),
    "requests": [
        {
            "prompt_token_ids": row.prompt,
            "prompt_len": row.prompt_len,
            "output_len": row.output_len,
        }
        for row in rows
    ],
}
output_path.write_text(
    json.dumps(document, sort_keys=True, separators=(",", ":")) + "\n",
    encoding="utf-8",
)
PY
}

export REQUEST_MANIFEST="${RUN_ROOT}/provenance/requests.json"
write_request_manifest "${REQUEST_MANIFEST}"
sha256sum "${REQUEST_MANIFEST}" \
  > "${RUN_ROOT}/provenance/requests.sha256"
```

Record the imported DeepGEMM package, VERSION file, `_C.so`, and all generated
cache artifacts. The pre-import check prevents the provenance probe itself
from silently building a missing `_C.so`. Run this once after the two
registered tests have conditioned the caches and again at every server-ready
and server-stopped boundary. Every later JSON and cache manifest must compare
identically with `registered-ready`.

```bash
record_runtime_provenance() {
  local label=$1
  nvidia-smi \
    --query-gpu=index,uuid,name,driver_version,clocks.sm,clocks.mem,pstate \
    --format=csv,noheader \
    > "${RUN_ROOT}/provenance/gpus-${label}.csv"
  nvidia-smi \
    --query-gpu=index,uuid,name,driver_version,persistence_mode,compute_mode,mig.mode.current,clocks.applications.gr,clocks.applications.mem,clocks.max.sm,clocks.max.mem,power.limit,enforced.power.limit \
    --format=csv,noheader,nounits \
    > "${RUN_ROOT}/provenance/gpu-policy-${label}.csv"
  nvidia-smi \
    --query-compute-apps=pid,gpu_uuid,process_name \
    --format=csv,noheader,nounits \
    > "${RUN_ROOT}/provenance/gpu-processes-${label}.csv"
  python3 - "${EXPECTED_DEEPGEMM_VERSION}" \
    "${EXPECTED_DEEPGEMM_SO_SHA256}" \
    "${EXPECTED_NVCC_SHA256}" <<'PY' \
    > "${RUN_ROOT}/provenance/deepgemm-${label}.json"
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

expected_version, expected_so_sha, expected_nvcc_sha = sys.argv[1:]
expected_compiler_env = {
    "CUDA_HOME": "/usr/local/cuda",
    "CUDA_PATH": None,
    "DG_JIT_CPP_STANDARD": "20",
    "DG_JIT_DEBUG": "0",
    "DG_JIT_PTXAS_VERBOSE": "0",
    "DG_JIT_PTXAS_CHECK": "0",
    "DG_JIT_WITH_LINEINFO": "0",
    "DG_JIT_USE_NVRTC": "0",
    "SGL_DG_USE_NVRTC": "0",
    "DG_JIT_NVCC_COMPILER": "/usr/local/cuda/bin/nvcc",
    "DG_JIT_DUMP_ASM": "0",
    "DG_JIT_DUMP_PTX": "0",
    "DG_JIT_DUMP_SASS": "0",
    "DG_JIT_PRINT_COMPILER_COMMAND": "0",
}
compiler_env = {key: os.environ.get(key) for key in expected_compiler_env}
if compiler_env != expected_compiler_env:
    raise RuntimeError(f"compiler environment mismatch: {compiler_env}")
spec = importlib.util.find_spec("deep_gemm")
if spec is None or not spec.submodule_search_locations:
    raise RuntimeError("deep_gemm is not installed")
raw_package_dir = Path(next(iter(spec.submodule_search_locations))).absolute()
package_dir = raw_package_dir.resolve()
so_path = package_dir / "_C.so"
version_path = package_dir / "VERSION"
if not so_path.is_file():
    raise RuntimeError(f"refusing implicit DeepGEMM build: {so_path} is absent")
version = importlib.metadata.version("sgl-deep-gemm")
so_sha = hashlib.sha256(so_path.read_bytes()).hexdigest()
if version != expected_version or so_sha != expected_so_sha:
    raise RuntimeError(
        f"unexpected DeepGEMM provenance: version={version}, _C.so={so_sha}"
    )
cuda_home = Path(os.environ["CUDA_HOME"])
nvcc = Path(os.environ["DG_JIT_NVCC_COMPILER"])
nvcc_sha = hashlib.sha256(nvcc.read_bytes()).hexdigest()
nvcc_version = subprocess.check_output([str(nvcc), "--version"], text=True)
if (
    cuda_home.resolve() != Path("/usr/local/cuda-13.2")
    or nvcc_sha != expected_nvcc_sha
    or "release 13.2, V13.2.78" not in nvcc_version
):
    raise RuntimeError("CUDA compiler provenance mismatch")
import deep_gemm
document = {
    "distribution": "sgl-deep-gemm",
    "version": version,
    "python_raw": sys.executable,
    "python_resolved": str(Path(sys.executable).resolve()),
    "module_raw": str(Path(deep_gemm.__file__).absolute()),
    "module_resolved": str(Path(deep_gemm.__file__).resolve()),
    "package_raw": str(raw_package_dir),
    "package_resolved": str(package_dir),
    "version_file": str(version_path),
    "version_sha256": hashlib.sha256(version_path.read_bytes()).hexdigest(),
    "shared_object": str(so_path),
    "shared_object_sha256": so_sha,
    "compiler_environment": compiler_env,
    "cuda_home_raw": str(cuda_home),
    "cuda_home_resolved": str(cuda_home.resolve()),
    "nvcc_raw": str(nvcc),
    "nvcc_resolved": str(nvcc.resolve()),
    "nvcc_sha256": nvcc_sha,
    "nvcc_version": nvcc_version,
}
print(json.dumps(document, sort_keys=True, separators=(",", ":")))
PY
  (
    for root in \
      "${DG_JIT_CACHE_DIR}" \
      "${TRITON_CACHE_DIR}" \
      "${TORCH_EXTENSIONS_DIR}"; do
      find -L "${root}" -type f -print0
    done
  ) | LC_ALL=C sort -z | xargs -0 -r sha256sum \
    > "${RUN_ROOT}/provenance/cache-${label}.sha256"
}

assert_runtime_provenance_matches() {
  local label=$1
  cmp \
    "${RUN_ROOT}/provenance/deepgemm-registered-ready.json" \
    "${RUN_ROOT}/provenance/deepgemm-${label}.json"
  cmp \
    "${RUN_ROOT}/provenance/cache-registered-ready.sha256" \
    "${RUN_ROOT}/provenance/cache-${label}.sha256"
  cmp \
    "${RUN_ROOT}/provenance/gpu-policy-registered-ready.csv" \
    "${RUN_ROOT}/provenance/gpu-policy-${label}.csv"
}

assert_gpu_processes_owned_by() {
  local label=$1
  local allowed_root_pid=${2:-}
  python3 - \
    "${RUN_ROOT}/provenance/gpu-processes-${label}.csv" \
    "${allowed_root_pid}" <<'PY'
from pathlib import Path
import sys

process_file = Path(sys.argv[1])
allowed_root = int(sys.argv[2]) if sys.argv[2] else None
pids = sorted(
    {
        int(line.split(",", 1)[0].strip())
        for line in process_file.read_text().splitlines()
        if line.strip()
    }
)

def descends_from(pid, root):
    seen = set()
    while pid > 1 and pid not in seen:
        if pid == root:
            return True
        seen.add(pid)
        stat_path = Path(f"/proc/{pid}/stat")
        if not stat_path.is_file():
            raise RuntimeError(f"GPU process {pid} disappeared during ownership audit")
        stat = stat_path.read_text()
        close_paren = stat.rfind(")")
        if close_paren < 0:
            raise RuntimeError(f"cannot parse {stat_path}")
        fields_after_comm = stat[close_paren + 2 :].split()
        pid = int(fields_after_comm[1])
    return pid == root

if allowed_root is None:
    if pids:
        raise RuntimeError(f"unexpected active GPU processes: {pids}")
else:
    foreign = [pid for pid in pids if not descends_from(pid, allowed_root)]
    if foreign:
        raise RuntimeError(
            f"GPU processes outside server tree {allowed_root}: {foreign}"
        )
PY
}

record_runtime_provenance registered-ready
assert_gpu_processes_owned_by registered-ready
```

Then use the verified B200 FP8 high-throughput topology. Each server restart
must use these exact flags; only the feature environment and port differ:

```bash
COMMON_SERVER_ARGS=(
  --model-path "${MODEL_PATH}"
  --tp 8
  --dp 8
  --enable-dp-attention
  --moe-a2a-backend deepep
  --trust-remote-code
  --reasoning-parser glm45
  --tool-call-parser glm47
  --mem-fraction-static 0.85
  --max-running-requests 256
  --cuda-graph-backend-decode full
  --cuda-graph-bs-decode 16 32
  --host 127.0.0.1
)
```

Run three alternating restart pairs in AB/BA/AB order. For each `ROLE`, set
`ENABLE=0` for stock or `ENABLE=1` for candidate, choose an unused `PORT`, and
execute:

```bash
SGLANG_OPT_GLM52_ATTN_O_DECODE_DIRECT_NK="${ENABLE}" \
SGLANG_TORCH_PROFILER_DIR="${RUN_ROOT}/profiles/${SERIES}-${ROLE}" \
  python3 -m sglang.launch_server \
  "${COMMON_SERVER_ARGS[@]}" --port "${PORT}" \
  > "${RUN_ROOT}/${ROLE}/${SERIES}-server.log" 2>&1 &
SERVER_PID=$!

cleanup_server() {
  if kill -0 "${SERVER_PID}" 2>/dev/null; then
    kill -TERM "${SERVER_PID}"
    wait "${SERVER_PID}" || true
  fi
}
trap cleanup_server EXIT INT TERM

SERVER_READY=0
for _ in $(seq 1 1800); do
  if curl --fail --silent --show-error \
    "http://127.0.0.1:${PORT}/health" >/dev/null; then
    SERVER_READY=1
    break
  fi
  kill -0 "${SERVER_PID}"
  sleep 1
done
test "${SERVER_READY}" = 1
record_runtime_provenance "${SERIES}-${ROLE}-ready"
assert_runtime_provenance_matches "${SERIES}-${ROLE}-ready"
assert_gpu_processes_owned_by "${SERIES}-${ROLE}-ready" "${SERVER_PID}"

for LOCAL_M in 16 32; do
  GLOBAL_CONCURRENCY=$((LOCAL_M * 8))
  RUN_REQUEST_MANIFEST="${RUN_ROOT}/${ROLE}/${SERIES}-local-m${LOCAL_M}-requests.json"
  write_request_manifest "${RUN_REQUEST_MANIFEST}"
  cmp "${REQUEST_MANIFEST}" "${RUN_REQUEST_MANIFEST}"
  python3 -m sglang.benchmark.serving \
    --backend sglang \
    --base-url "http://127.0.0.1:${PORT}" \
    --ready-check-timeout-sec 1800 \
    --model "${MODEL_PATH}" \
    --dataset-name random-ids \
    --tokenize-prompt \
    --num-prompts 1024 \
    --random-input-len 1024 \
    --random-output-len 256 \
    --random-range-ratio 1 \
    --request-rate inf \
    --max-concurrency "${GLOBAL_CONCURRENCY}" \
    --temperature 0 \
    --seed 27 \
    --output-details \
    --output-file "${RUN_ROOT}/${ROLE}/${SERIES}-local-m${LOCAL_M}.jsonl"
done

kill -TERM "${SERVER_PID}"
wait "${SERVER_PID}" || test "$?" = 143
record_runtime_provenance "${SERIES}-${ROLE}-stopped"
assert_runtime_provenance_matches "${SERIES}-${ROLE}-stopped"
assert_gpu_processes_owned_by "${SERIES}-${ROLE}-stopped"
trap - EXIT INT TERM
```

Use the restart order:

```text
series-1: stock, candidate
series-2: candidate, stock
series-3: stock, candidate
```

The global concurrency is deliberately `local_M × DP8`, so the per-rank
attention batch is M16/M32. After paired timing, repeat one stock and one
candidate restart with the same requests and `--profile --profile-activities GPU
--profile-output-dir ...`; profiler-bearing runs are diagnostic and are not
mixed into timing samples.

After all six timed restarts, compare the deterministic response fields for
each stock/candidate pair while deliberately excluding timing fields:

```bash
for SERIES in series-1 series-2 series-3; do
  for LOCAL_M in 16 32; do
    python3 - \
      "${RUN_ROOT}/stock/${SERIES}-local-m${LOCAL_M}.jsonl" \
      "${RUN_ROOT}/candidate/${SERIES}-local-m${LOCAL_M}.jsonl" <<'PY'
import json
from pathlib import Path
import sys

def load_one(path):
    lines = [line for line in Path(path).read_text().splitlines() if line.strip()]
    if len(lines) != 1:
        raise RuntimeError(f"{path}: expected exactly one JSONL record")
    return json.loads(lines[0])

stock, candidate = map(load_one, sys.argv[1:])
for field in ("input_lens", "output_lens", "generated_texts", "errors"):
    if stock[field] != candidate[field]:
        raise RuntimeError(f"{field} differs for {sys.argv[1]} vs {sys.argv[2]}")
PY
  done
done
record_runtime_provenance final
assert_runtime_provenance_matches final
assert_gpu_processes_owned_by final
```

The raw current-clock snapshots remain diagnostic because load changes current
clocks. The exact-comparison policy snapshots bind UUIDs, driver, persistence,
compute/MIG modes, application/max clocks, and power limits. The process-tree
check rejects every active GPU process outside the timed server and requires
an empty compute-process set before and after the restart series. Reject a
policy mismatch, competing process, cache mutation, or non-P0 timing interval.

## Acceptance

Accept M16 and M32 independently only when all of the following hold:

1. Both registered eight-GPU test runs pass, including accuracy.
2. Canonicalized per-request outputs for every paired trial are identical.
3. The server logs prove full decode CUDA Graph capture and replay for M16/M32.
4. Candidate traces replace exactly the dynamic-N/K attention-O GEMM with the
   fixed N6144/K16384 kernel, with no extra kernel, copy, allocation, JIT,
   synchronization, or eager-path change.
5. Every one of the three paired series is at least 1.03x for the containing
   attention region and end-to-end decode p50, with no required tail-latency
   regression.
6. GPU UUIDs and clock policy, complete checkpoint manifest, SGLang SHA,
   DeepGEMM import/version/binary/cache manifests, and the deterministic
   request manifest remain identical across all restarts.

If either bucket fails, that bucket stays stock. Until this external lane
passes, keep `SGLANG_OPT_GLM52_ATTN_O_DECODE_DIRECT_NK=0` in production and
label any local result `external-acceptance-candidate`, never
`production-win`.
