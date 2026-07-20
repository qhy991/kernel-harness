#!/usr/bin/env bash
# Three authoritative idle-GPU CUPTI cold-L2 gates for q_b_decode fused fork.
# Fail-fast: any gate whose run.sh reports incorrect/infra failure (exit 2/3) or
# whose parser cannot read the timing rows aborts the whole run with non-zero exit,
# so a broken validation can never look usable from stale/partial logs.
set -euo pipefail
CAMP=/home/qinhaiyan/KDA-Pilot-Exp-worktrees/q-b-deepgemm-fork-hbm35-deepgemm-fork-hbm35-20260719/llm/glm52_harness_q_b_decode_deepgemm_fork
HARNESS=/home/qinhaiyan/Kernel-Harness
NEW=$(cd /home/qinhaiyan/DeepGEMM-GLM52 && git rev-parse HEAD)
export DG_JIT_CACHE_DIR=/home/qinhaiyan/DeepGEMM-GLM52/overlays/$NEW/jit_cache
DEV="${1:-3}"
OUT="$CAMP/results/gates_fused"
mkdir -p "$OUT"
echo "overlay commit: $NEW"
echo "GPU: $DEV   jit: $DG_JIT_CACHE_DIR"
for g in 1 2 3; do
  echo "=== GATE $g (GPU $DEV) ==="
  # run.sh exit codes: 0 win, 1 correct-not-faster, 2 incorrect, 3 infra/contract.
  # 2/3 are hard failures; 0/1 measured cleanly (the HBM verdict is decided below).
  rc=0
  CUDA_VISIBLE_DEVICES=$DEV DG_JIT_CACHE_DIR=$DG_JIT_CACHE_DIR \
    "$HARNESS/testbench/tasks/glm52/q_b_decode/run.sh" --candidate "$CAMP/candidate" \
    > "$OUT/gate$g.log" 2>&1 || rc=$?
  if [[ $rc -ge 2 ]]; then
    echo "FAIL: gate $g run.sh exited $rc (incorrect/infra) — see $OUT/gate$g.log" >&2
    exit "$rc"
  fi
  # extract per-shape cand_us from the table, compute HBM% = bytes/(us*8e6).
  # The parser exits non-zero if it cannot find both shapes' timing rows (partial log).
  python3 - "$OUT/gate$g.log" "$g" <<'PY'
import re, sys, json
log, g = sys.argv[1], sys.argv[2]
txt = open(log).read()
BY = {16: 34120704.0, 32: 34678784.0}
CEIL = {16: 12.185966, 32: 12.385280}
res = {"gate": int(g)}
found = 0
for M in (16, 32):
    m = re.search(rf"M={M}\s+(PASS|FAIL)\s+\S+\s+([0-9.]+)\s+([0-9.]+)", txt)
    if m:
        us = float(m.group(2)); bw = BY[M]/(us*1e-6*8e12)
        res[f"M{M}_us"] = us; res[f"M{M}_bw"] = round(bw,4)
        res[f"M{M}_pass"] = us < CEIL[M]
        found += 1
if found != 2:
    sys.stderr.write(f"FAIL: gate {g} log missing timing rows (found {found}/2)\n")
    sys.exit(1)
print(json.dumps(res))
PY
done
echo "=== verdict lines ==="
grep -h "VERDICT\|performance_gate\|WARN.*timing\|2/2\|1/2\|0/2" "$OUT"/gate*.log | head || true
echo "OK: 3 gates ran and parsed"