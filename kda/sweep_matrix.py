#!/usr/bin/env python3
"""Full AC-4 cold-L2 tuning matrix for the fused split-K kernel.

Runs the authoritative harness gate (evaluate.py --repeat N, CUPTI cold-L2) once per
config over the complete split_k x num_warps x num_stages matrix specified by the plan,
toggling solution.py's env knobs. Parses VERDICT_JSON, prints a compact table, and
appends every result (correct / incorrect / error) to kda/benchmark.csv and
kda/candidates.jsonl. Auxiliary tooling; the solution is testbench/.../solution.py.

Usage:
  python kda/sweep_matrix.py [--repeat N] [--device 3] [--split 8,12,16,24]
                             [--warps 2,4,8,16] [--stages 1,2,3,4] [--fresh-lock]
"""
import argparse
import itertools
import json
import os
import re
import subprocess
import sys
import time

ROOT = "/home/qinhaiyan/KDA-Exp/worktrees/glm52-index_k_proj_decode"
TASK = "testbench/tasks/glm52/index_k_proj_decode"
PY = "/home/qinhaiyan/Kernel-Harness/.venv/bin/python"
BENCH = os.path.join(ROOT, "kda/benchmark.csv")
CAND = os.path.join(ROOT, "kda/candidates.jsonl")


def run_one(sk, nw, ns, repeat, device, fresh_lock):
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = str(device)
    env["KDA_INDEX_K_FUSED"] = "1"
    env["KDA_INDEX_K_SPLIT_K"] = str(sk)
    env["KDA_INDEX_K_NUM_WARPS"] = str(nw)
    env["KDA_INDEX_K_NUM_STAGES"] = str(ns)
    env["KDA_INDEX_K_FRESH_LOCK"] = "1" if fresh_lock else "0"
    subprocess.run("rm -rf /tmp/kernel-harness/glm52-*", shell=True)
    cmd = [PY, "testbench/bin/evaluate.py", TASK, "--repeat", str(repeat)]
    p = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True)
    m = re.search(r"VERDICT_JSON_BEGIN\s*(\{.*?\})\s*VERDICT_JSON_END", p.stdout, re.S)
    if not m:
        # capture a short error signature
        err = "no-verdict"
        tb = re.search(r"(Error|Traceback|Exception)[^\n]*", p.stdout + p.stderr)
        if tb:
            err = tb.group(0)[:120]
        return None, err
    return json.loads(m.group(1)), None


def log_rows(sk, nw, ns, fresh_lock, v, err, ts):
    tag = f"sk{sk}-nw{nw}-ns{ns}" + ("-fresh" if fresh_lock else "-reuse")
    with open(BENCH, "a") as bf, open(CAND, "a") as cf:
        if v is None:
            bf.write(f"{ts},1-rlcr,matrix-{tag},NA,error,NA,NA,NA,NA,evaluate.py --repeat 5 ({err})\n")
            cf.write(json.dumps({"id": f"matrix-{tag}", "round": "1-rlcr", "config": {"split_k": sk, "num_warps": nw, "num_stages": ns, "fresh_lock": fresh_lock}, "correct": False, "error": err, "timestamp": ts, "source": "evaluate.py --repeat 5 CUPTI cold-L2"}) + "\n")
            return
        per = {s["axes"]["M"]: s for s in v["per_shape"]}
        for M in (16, 32):
            s = per.get(M, {})
            bf.write(f"{ts},1-rlcr,matrix-{tag},{M},{str(v.get('correct')).lower()},"
                     f"{s.get('sol_us',0):.2f},{s.get('base_us',0):.2f},"
                     f"{s.get('speedup_conservative',0):.3f},{s.get('max_rel_err',0):.2e},"
                     f"evaluate.py --repeat 5 cons (matrix)\n")
        cf.write(json.dumps({"id": f"matrix-{tag}", "round": "1-rlcr",
                             "config": {"split_k": sk, "num_warps": nw, "num_stages": ns, "fresh_lock": fresh_lock},
                             "correct": v.get("correct"), "win": v.get("win"),
                             "min_speedup_conservative": v.get("min_speedup_conservative"),
                             "per_shape": [{"M": M, "sol_us": per.get(M, {}).get("sol_us"),
                                            "speedup_conservative": per.get(M, {}).get("speedup_conservative")} for M in (16, 32)],
                             "timestamp": ts, "source": "evaluate.py --repeat 5 CUPTI cold-L2"}) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--device", type=int, default=3)
    ap.add_argument("--split", default="8,12,16,24")
    ap.add_argument("--warps", default="2,4,8,16")
    ap.add_argument("--stages", default="1,2,3,4")
    ap.add_argument("--fresh-lock", action="store_true")
    args = ap.parse_args()
    sks = [int(x) for x in args.split.split(",")]
    nws = [int(x) for x in args.warps.split(",")]
    nss = [int(x) for x in args.stages.split(",")]

    print(f"{'config':<20} {'ok':<5} {'M16_us':<8} {'M16_c':<7} {'M32_us':<8} {'M32_c':<7} {'min_c':<7}")
    print("-" * 70)
    best = None
    for sk, nw, ns in itertools.product(sks, nws, nss):
        v, err = run_one(sk, nw, ns, args.repeat, args.device, args.fresh_lock)
        ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        log_rows(sk, nw, ns, args.fresh_lock, v, err, ts)
        label = f"sk{sk} nw{nw} ns{ns}"
        if v is None:
            print(f"{label:<20} ERR   {err}")
        else:
            per = {s["axes"]["M"]: s for s in v["per_shape"]}
            m16, m32 = per.get(16, {}), per.get(32, {})
            mc = v.get("min_speedup_conservative", 0)
            ok = "yes" if v.get("correct") else "NO"
            print(f"{label:<20} {ok:<5} {m16.get('sol_us',0):<8.2f} {m16.get('speedup_conservative',0):<7.3f} "
                  f"{m32.get('sol_us',0):<8.2f} {m32.get('speedup_conservative',0):<7.3f} {mc:<7.3f}")
            if v.get("correct") and (best is None or mc > best[1]):
                best = (label, mc)
        sys.stdout.flush()
    if best:
        print(f"\nBEST correct: {best[0]}  min_cons={best[1]:.3f}")


if __name__ == "__main__":
    main()
