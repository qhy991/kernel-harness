#!/usr/bin/env python3
"""Parse a Kernel-Harness run.sh log and print per-shape median latency + HBM%.
Usage: parse_gate.py <log> [<log> ...]  (prints one row per shape per log)
"""
import json, re, sys

def load(path):
    raw = open(path).read()
    s = raw.rfind("RESULT_JSON_BEGIN")
    e = raw.rfind("RESULT_JSON_END")
    txt = raw[s:e] if s >= 0 else raw
    m = re.search(r'\{.*\}', txt, re.S)
    return json.loads(m.group(0))

for path in sys.argv[1:]:
    d = load(path)
    BYTES_TO_M = {102531072: 16, 104374272: 32}
    for r in d["per_shape"]:
        M = r.get("M") or BYTES_TO_M.get(int(r.get("bytes_hbm", 0)), "?")
        cand = r.get("candidate_us")
        hbm = r.get("bw_util")
        verdict = r.get("shape_verdict")
        cd = r.get("post_timing_calc_diff")
        p90 = r.get("candidate_us_p90")
        print(f"{path} M={M} cand={cand:.3f}us p90={p90} HBM={hbm*100:.2f}% verdict={verdict} calc_diff={cd}")
    v = d["verdict"]
    print(f"{path} verdict={v['status']} exit={v['exit_code']} correct={v['correct']}")
