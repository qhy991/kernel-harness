#!/usr/bin/env bash
# Three authoritative idle-GPU CUPTI cold-L2 gates for q_b_decode fused fork.
# Fail-fast on measurement failure AND on the performance verdict:
#   - any gate whose run.sh reports incorrect/infra (exit >=2) or whose parser
#     cannot read both shapes' timing rows aborts with non-zero exit;
#   - after all gates, the 3-gate MEDIAN HBM% (the campaign's pass metric) is
#     checked against the >35% ceilings, and the script exits non-zero if either
#     shape misses. A correct-but-not-faster run (run.sh exit 1) can therefore
#     never certify as OK.
set -euo pipefail
# Derive the campaign dir from this script's own location so a copy / another
# worktree validates ITS OWN candidate, not a hard-coded original path.
CAMP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Kernel-Harness is a shared/global resource (overridable by env).
HARNESS="${KDA_HARNESS_ROOT:-/home/qinhaiyan/Kernel-Harness}"
DEV="${1:-3}"

# Validate the EXACT overlay the candidate will import. candidate.py calls
# load_deep_gemm_experimental() with no manifest, and the loader imports its
# package_dir and OVERWRITES DG_JIT_CACHE_DIR from its default manifest
# (_LOADER_DIR/manifest.json). So the authoritative commit/cache come from THAT
# manifest, not from the fork's git HEAD (which can diverge from it). Resolve the
# loader dir from candidate.py (its single source of truth) and read that manifest.
LOADER_DIR="$(python3 - "$CAMP/candidate/candidate.py" <<'PY'
import re, sys
src = open(sys.argv[1]).read()
m = re.search(r'_LOADER_DIR\s*=\s*["\']([^"\']+)["\']', src)
sys.stdout.write(m.group(1) if m else "")
PY
)"
[[ -n "$LOADER_DIR" ]] || { echo "FAIL: could not resolve _LOADER_DIR from candidate.py" >&2; exit 3; }
MANIFEST="$LOADER_DIR/manifest.json"
[[ -f "$MANIFEST" ]] || { echo "FAIL: loader manifest missing: $MANIFEST" >&2; exit 3; }
# Parse the manifest the candidate's loader will actually read.
eval "$(python3 - "$MANIFEST" <<'PY'
import json, sys, shlex
m = json.load(open(sys.argv[1]))
for k in ("active_commit", "jit_cache_dir", "package_dir", "fork_root"):
    print(f'{k.upper()}={shlex.quote(str(m.get(k, "")))}')
PY
)"
[[ -n "${ACTIVE_COMMIT:-}" && -n "${JIT_CACHE_DIR:-}" && -n "${PACKAGE_DIR:-}" ]] \
  || { echo "FAIL: manifest missing active_commit/jit_cache_dir/package_dir: $MANIFEST" >&2; exit 3; }
NEW="$ACTIVE_COMMIT"
export DG_JIT_CACHE_DIR="$JIT_CACHE_DIR"   # matches what the loader sets (consistent display)
# Guard 1: the overlay the candidate imports must actually exist.
[[ -f "$PACKAGE_DIR/_C.so" ]] || { echo "FAIL: manifest overlay missing _C.so: $PACKAGE_DIR" >&2; exit 3; }
# Guard 2: never certify a stale overlay — the manifest's own fork checkout HEAD must
# match active_commit (else source was changed but the overlay wasn't rebuilt).
if [[ -n "${FORK_ROOT:-}" && -d "$FORK_ROOT/.git" ]]; then
  HEAD=$(cd "$FORK_ROOT" && git rev-parse HEAD)
  if [[ "$HEAD" != "$NEW" ]]; then
    echo "FAIL: manifest overlay is $NEW but fork $FORK_ROOT HEAD is $HEAD —" >&2
    echo "      the candidate imports the manifest overlay; rebuild it (build_overlay.sh) before gating." >&2
    exit 3
  fi
fi
OUT="$CAMP/results/gates_fused"
mkdir -p "$OUT"
: > "$OUT/gates.jsonl"   # fresh per-run accumulator (so a prior run can't leak in)
echo "campaign: $CAMP"
echo "validating overlay commit (from loader manifest): $NEW"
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
  # extract per-shape cand_us from the table, compute HBM% = bytes/(us*8e6), and
  # persist a per-gate JSON line. The parser exits non-zero on a partial log.
  python3 - "$OUT/gate$g.log" "$g" >> "$OUT/gates.jsonl" <<'PY'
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
sys.stderr.write(json.dumps(res) + "\n")   # human echo
print(json.dumps(res))                       # persisted to gates.jsonl
PY
done
echo "=== verdict lines ==="
grep -h "VERDICT\|performance_gate\|WARN.*timing\|2/2\|1/2\|0/2" "$OUT"/gate*.log | head || true
# Authoritative performance verdict: the 3-gate MEDIAN HBM% must clear >35% on BOTH
# shapes. This is the campaign's real pass metric, so the script FAILS here if a
# correct-but-slow candidate came in under the ceilings.
python3 - "$OUT/gates.jsonl" <<'PY'
import json, sys, statistics
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
rows = rows[-3:]                              # the three gates just run
CEIL = {16: 12.185966, 32: 12.385280}         # us; == 35% HBM ceiling
TARGET = 0.35
ok = True
for M in (16, 32):
    us = [r[f"M{M}_us"] for r in rows if f"M{M}_us" in r]
    bw = [r[f"M{M}_bw"] for r in rows if f"M{M}_bw" in r]
    if len(us) != 3:
        sys.stderr.write(f"FAIL: shape M{M} has {len(us)}/3 gate samples\n"); ok = False; continue
    mu, mb = statistics.median(us), statistics.median(bw)
    passed = mu < CEIL[M]
    ok = ok and passed
    print(f"M{M}: median {mu:.3f}us  {mb*100:.2f}% HBM  ceiling {CEIL[M]:.6f}us  -> {'PASS' if passed else 'FAIL (<35%)'}")
if not ok:
    sys.stderr.write("FAIL: 3-gate median missed the >35% HBM ceiling on at least one shape\n")
    sys.exit(1)
print("OK: 3 gates ran, parsed, and 3-gate median >35% HBM on both shapes")
PY