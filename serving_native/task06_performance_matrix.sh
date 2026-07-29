#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODE="${1:-all}"
OUTPUT_ROOT="${2:-${ROOT}/serving_native/evidence/06_dense_gate_up_decode/performance/final}"

if [[ "${CUDA_VISIBLE_DEVICES:-}" == "" ]]; then
  echo "Task 06 performance must run through with_flexible_gpu.sh" >&2
  exit 3
fi
if [[ "${DG_JIT_CACHE_DIR:-}" != *"/06_dense_gate_up_decode/"* ]]; then
  echo "Task 06 requires its task-local DeepGEMM cache" >&2
  exit 3
fi
if [[ "${MODE}" != "candidate" && "${MODE}" != "identity" && "${MODE}" != "all" ]]; then
  echo "usage: task06_performance_matrix.sh [candidate|identity|all] [OUTPUT_ROOT]" >&2
  exit 3
fi

export SGLANG_JIT_DEEPGEMM_PRECOMPILE=0

TASKS=(
  shared_gate_up_leaf_decode_m16
  shared_gate_up_apply_decode_m16
  shared_gate_up_swiglu_decode_m16
  shared_expert_prefix_decode_m16
  shared_gate_up_leaf_decode_m32
  shared_gate_up_apply_decode_m32
  shared_gate_up_swiglu_decode_m32
  shared_expert_prefix_decode_m32
)
EXECUTION_MODES=(eager cuda_graph)

run_implementation() {
  local implementation="$1"
  local candidate_path output_dir output_file
  if [[ "${implementation}" == "candidate" ]]; then
    candidate_path="${ROOT}/serving_native/candidates/task06_one_sm.py"
  else
    candidate_path="${ROOT}/serving_native/candidates/reference.py"
  fi
  output_dir="${OUTPUT_ROOT}/${implementation}"
  mkdir -p "${output_dir}"

  for task in "${TASKS[@]}"; do
    for execution_mode in "${EXECUTION_MODES[@]}"; do
      output_file="${output_dir}/${task}_${execution_mode}.json"
      if [[ -e "${output_file}" ]]; then
        echo "preserving existing Task 06 result: ${output_file}" >&2
        continue
      fi
      "${ROOT}/serving_native/run.sh" "${task}" \
        --candidate "${candidate_path}" \
        --warmup 3 \
        --repeat 10 \
        --series 3 \
        --execution-mode "${execution_mode}" \
        --output "${output_file}" \
        > /dev/null
    done
  done
}

if [[ "${MODE}" == "candidate" || "${MODE}" == "all" ]]; then
  run_implementation candidate
fi
if [[ "${MODE}" == "identity" || "${MODE}" == "all" ]]; then
  run_implementation identity
fi
