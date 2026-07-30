#!/usr/bin/env bash
# Round-2 W13 SM-budget screening probe, one GPU lease, one physical B200.
#
# The B200s on this host are not interchangeable: the same stock kernel has
# measured ~7% apart on two of them at identical clocks.  Every arm of a
# comparison must therefore be admitted, warmed, and timed inside a single
# with_hotspot_gpu.sh invocation on one physical device.
set -euo pipefail

ROOT=/home/qinhaiyan/glm52-hotspot-goal-runs/worktrees/moe-gate-decode/kernel-harness
CACHE=/home/qinhaiyan/glm52-hotspot-goal-runs/cache/moe_gate_proj_decode_r2
MANIFEST="$CACHE/deepgemm/w13_r2/build_manifest.json"
OUT="$ROOT/serving_native/evidence/hotspot_moe_gate_proj_r2"
PYTHON="${KERNEL_HARNESS_PYTHON:?KERNEL_HARNESS_PYTHON must be exported}"

mkdir -p "$OUT"

echo "== physical GPU =="
echo "GLM52_PHYSICAL_GPU=${GLM52_PHYSICAL_GPU:-unset} UUID=${GLM52_PHYSICAL_GPU_UUID:-unset}"
nvidia-smi --query-gpu=index,uuid,clocks.max.sm,clocks.max.mem,power.limit \
  --format=csv | tee "$OUT/clocks_probe.csv"

IDENTITY="${1:?usage: run_w13_r2_probe.sh i1|i2}"

for spec in "16 4" "32 8"; do
  set -- $spec
  decode_m="$1"; expected_m="$2"
  echo "== probe $IDENTITY decode_m=$decode_m expected_m=$expected_m =="
  "$PYTHON" "$ROOT/serving_native/w13_r2_identity_probe.py" \
    --manifest "$MANIFEST" \
    --identity "$IDENTITY" \
    --decode-m "$decode_m" \
    --expected-m "$expected_m" \
    --series 3 --pairs 20 --warmup 5 \
    --output "$OUT/${IDENTITY}_probe_m${decode_m}_em${expected_m}.json"
done

echo "== clocks after =="
nvidia-smi --query-gpu=index,uuid,clocks.sm,clocks.mem,temperature.gpu \
  --format=csv | tee -a "$OUT/clocks_probe.csv"
