#!/usr/bin/env bash
# Reusable runner for the moe_gate_proj_decode harness.
#   run_gate.sh <out_prefix> [extra run.sh args...]
# Writes <out_prefix>.log (full table+json) and <out_prefix>.json (clean result JSON
# extracted from between the RESULT_JSON_BEGIN/END markers). Pins GPU 2 (idle).
set -euo pipefail
OUT="$1"; shift
RUNSH=/home/qinhaiyan/Kernel-Harness/testbench/tasks/glm52/moe_gate_proj_decode/run.sh
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2}" "$RUNSH" "$@" > "${OUT}.log" 2>&1 || true
# Extract the JSON block between the markers.
awk '/^RESULT_JSON_BEGIN$/{f=1;next} /^RESULT_JSON_END$/{f=0} f' "${OUT}.log" > "${OUT}.json"
python3 - "$OUT" <<'PY'
import json, sys
out = sys.argv[1]
try:
    d = json.load(open(out + ".json"))
except Exception as e:
    print("NO CLEAN JSON:", e); sys.exit(0)
for s in d["per_shape"]:
    m = s["axes"]["M"]
    print(f"  M{m:>2}  cand_us={s['candidate_us']:.3f}  ref_us={s['reference_us']:.3f}  "
          f"cand_HBM%={s['bw_util']*100:.2f}  ref_HBM%={s['reference_reward']*100:.2f}  "
          f"calc_diff={s['calc_diff']:.1e}  unstable={s['timing_unstable']}  spread={s['timing_spread']:.3f}")
print("  verdict:", d["verdict"])
PY
