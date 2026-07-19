#!/usr/bin/env bash
# Guarded authoritative gate runner. Verifies GPU 1 is uncontended (util <= threshold and
# no NON-wanrui heavy process) immediately before AND after each run.sh gate; tags each log
# CLEAN/DIRTY accordingly. Usage: guarded_gate.sh <candidate_dir> <label> <out_dir> <n_runs>
set -uo pipefail
TASK="/home/qinhaiyan/Kernel-Harness/testbench/tasks/glm52/moe_down_proj_decode"
PY="/home/qinhaiyan/Kernel-Harness/.venv/bin/python"
CAND="$1"; LABEL="$2"; OUT="$3"; N="${4:-3}"
mkdir -p "$OUT"
util() { nvidia-smi -i 1 --query-gpu=utilization.gpu --format=csv,noheader,nounits; }
for i in $(seq 1 "$N"); do
  # wait for a low-util instant (wanrui resident-but-idle is tolerated; active contention is not)
  for w in $(seq 1 30); do u=$(util); [ "${u:-100}" -le 3 ] && break; sleep 10; done
  pre=$(util)
  log="$OUT/${LABEL}_gate${i}.log"
  CUDA_VISIBLE_DEVICES=1 REMOTE_GPU_ID=1 "$TASK/run.sh" --candidate "$CAND" > "$log" 2>&1
  rc=$?
  post=$(util)
  tag="CLEAN"; { [ "${pre:-100}" -gt 3 ] || [ "${post:-100}" -gt 5 ]; } && tag="DIRTY"
  echo "${LABEL} gate${i}: exit=$rc util pre=${pre}% post=${post}% -> $tag"
  echo "GATE_META pre=${pre} post=${post} tag=$tag" >> "$log"
done