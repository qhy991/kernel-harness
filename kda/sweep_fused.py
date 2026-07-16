#!/usr/bin/env python3
"""Cold-L2 sweep driver for the fused split-K kernel.

Runs the authoritative harness gate (evaluate.py --repeat N, CUPTI cold-L2) once per
config, toggling solution.py's env knobs (KDA_INDEX_K_*), parses VERDICT_JSON, and
prints a compact table with per-shape sol_us and min_speedup_conservative. Auxiliary
tooling only; the solution itself is testbench/.../solution.py.

Usage:
  python kda/sweep_fused.py [--repeat N] [--device 3]
Config list is defined below (edit CONFIGS to explore).
"""
import argparse
import json
import os
import re
import subprocess
import sys

ROOT = "/home/qinhaiyan/KDA-Exp/worktrees/glm52-index_k_proj_decode"
TASK = "testbench/tasks/glm52/index_k_proj_decode"
PY = "/home/qinhaiyan/Kernel-Harness/.venv/bin/python"

# Each config: label, env overrides for solution.py knobs.
CONFIGS = [
    # num_stages sweep on the winning sk16/nw8 structure (ns3 anchor re-measured)
    ("fused sk16 nw8 ns1",     {"KDA_INDEX_K_FUSED": "1", "KDA_INDEX_K_SPLIT_K": "16", "KDA_INDEX_K_NUM_WARPS": "8",  "KDA_INDEX_K_NUM_STAGES": "1"}),
    ("fused sk16 nw8 ns2",     {"KDA_INDEX_K_FUSED": "1", "KDA_INDEX_K_SPLIT_K": "16", "KDA_INDEX_K_NUM_WARPS": "8",  "KDA_INDEX_K_NUM_STAGES": "2"}),
    ("fused sk16 nw8 ns3",     {"KDA_INDEX_K_FUSED": "1", "KDA_INDEX_K_SPLIT_K": "16", "KDA_INDEX_K_NUM_WARPS": "8",  "KDA_INDEX_K_NUM_STAGES": "3"}),
    ("fused sk16 nw8 ns4",     {"KDA_INDEX_K_FUSED": "1", "KDA_INDEX_K_SPLIT_K": "16", "KDA_INDEX_K_NUM_WARPS": "8",  "KDA_INDEX_K_NUM_STAGES": "4"}),
    # nw8 vs nw6 vs nw8 re-check at ns3 for stability of the leader
    ("fused sk16 nw8 ns3 (b)", {"KDA_INDEX_K_FUSED": "1", "KDA_INDEX_K_SPLIT_K": "16", "KDA_INDEX_K_NUM_WARPS": "8",  "KDA_INDEX_K_NUM_STAGES": "3"}),
]


def run_one(env_over, repeat, device):
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = str(device)
    env.update(env_over)
    # clear stale harness scratch so we never aggregate a prior run's traces
    subprocess.run("rm -rf /tmp/kernel-harness/glm52-*", shell=True)
    cmd = [PY, "testbench/bin/evaluate.py", TASK, "--repeat", str(repeat)]
    p = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True)
    out = p.stdout
    m = re.search(r"VERDICT_JSON_BEGIN\s*(\{.*?\})\s*VERDICT_JSON_END", out, re.S)
    if not m:
        return None, p.stdout[-2000:] + "\n---STDERR---\n" + p.stderr[-1000:]
    return json.loads(m.group(1)), None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--device", type=int, default=3)
    args = ap.parse_args()

    print(f"{'config':<22} {'ok':<4} {'M16_us':<8} {'M16_cons':<9} {'M32_us':<8} {'M32_cons':<9} {'min_cons':<9}")
    print("-" * 78)
    for label, env_over in CONFIGS:
        v, err = run_one(env_over, args.repeat, args.device)
        if v is None:
            print(f"{label:<22} ERROR: {err[:200]}")
            continue
        per = {s["axes"]["M"]: s for s in v["per_shape"]}
        m16 = per.get(16, {})
        m32 = per.get(32, {})
        ok = "yes" if v.get("correct") else "NO"
        print(f"{label:<22} {ok:<4} "
              f"{m16.get('sol_us', 0):<8.2f} {m16.get('speedup_conservative', 0):<9.3f} "
              f"{m32.get('sol_us', 0):<8.2f} {m32.get('speedup_conservative', 0):<9.3f} "
              f"{v.get('min_speedup_conservative', 0):<9.3f}")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
