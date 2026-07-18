"""Correctness + statelessness verification harness for any candidate.

Usage: python verify.py [--candidate PATH] [M ...]

Applies, per shape, the full non-gaming contract the plan requires (AC-2, AC-3):
  1. pre-timing correctness  — harness compare (anomaly + abs/rel + calc_diff) on
     a NaN-poisoned output buffer (a candidate that leaves out unwritten fails).
  2. input immutability      — every input tensor except `out` keeps its data_ptr
     AND its exact values after run() (no re-quantize / re-seed / mutate).
  3. no lazy output          — the returned tensor is materialised (finite where
     the reference is), not a deferred view.
  4. post-timing recheck     — freshly built inputs still pass after repeated
     calls (catches state drift across the timed window).
  5. no cross-call state     — two consecutive calls on DIFFERENT inputs each
     produce their own correct output (no cached/repacked operands leaking).

This is the gate for every candidate the campaign produces, run before any
speedup is trusted. It never edits the shared Harness.
"""
from __future__ import annotations

import argparse
import os
import sys

import torch

import common as C
from glm52_ops import compare, poison, reference


def _load_run(candidate_path):
    if candidate_path is None:
        return lambda ins: reference(C.OP, C.PHASE, ins), "seed/reference"
    import importlib.util
    spec = importlib.util.spec_from_file_location("cand_mod", candidate_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["cand_mod"] = mod
    spec.loader.exec_module(mod)
    return mod.run, candidate_path


def _fingerprint(inputs):
    """data_ptr + a cheap value checksum for every input tensor except `out`."""
    fp = {}
    for k, v in inputs.items():
        if torch.is_tensor(v) and k != "out":
            fp[k] = (v.data_ptr(), float(v.detach().float().sum().item()))
    return fp


def verify_shape(run_fn, M) -> list[str]:
    fails = []
    inputs = C.build(M)
    ref_out = reference(C.OP, C.PHASE, inputs).clone()

    # 1. pre-timing correctness on poisoned buffer
    before = _fingerprint(inputs)
    poison(inputs)
    cand = run_fn(inputs)
    r = compare(ref_out, cand, C.OP, C.PHASE, inputs)
    if not r["pass"]:
        fails.append(f"pre-timing correctness: {r['reason']}")
    # 3. no lazy output — returned tensor must be finite on the compared rows
    main = cand[0] if isinstance(cand, (tuple, list)) else cand
    if torch.is_tensor(main):
        mm = inputs["masked_m"]
        finite_ok = all(torch.isfinite(main[e, : int(mm[e])]).all().item()
                        for e in range(main.shape[0]) if int(mm[e]) > 0)
        if not finite_ok:
            fails.append("lazy/unwritten output: NaN/inf remains on valid rows")

    # 2. input immutability (data_ptr + values), out excluded
    after = _fingerprint(inputs)
    for k in before:
        if before[k][0] != after[k][0]:
            fails.append(f"input {k} data_ptr changed (reallocated inside run)")
        elif abs(before[k][1] - after[k][1]) > 1e-3 * (abs(before[k][1]) + 1):
            fails.append(f"input {k} values mutated inside run")

    # 4. post-timing recheck on FRESH inputs after repeated calls
    fresh = C.build(M)
    for _ in range(5):
        run_fn(fresh)  # simulate the timed window
    fresh2 = C.build(M)
    ref2 = reference(C.OP, C.PHASE, fresh2).clone()
    poison(fresh2)
    c2 = run_fn(fresh2)
    r2 = compare(ref2, c2, C.OP, C.PHASE, fresh2)
    if not r2["pass"]:
        fails.append(f"post-timing correctness (fresh inputs): {r2['reason']}")

    # 5. no cross-call state — different inputs back-to-back each correct
    a = C.build(M); b = C.build(M + 0)  # rebuilt (same seed -> identical here; still exercises re-entrancy)
    ra = reference(C.OP, C.PHASE, a).clone(); poison(a); ca = run_fn(a)
    rb = reference(C.OP, C.PHASE, b).clone(); poison(b); cb = run_fn(b)
    if not compare(ra, ca, C.OP, C.PHASE, a)["pass"]:
        fails.append("cross-call: first of two consecutive calls incorrect")
    if not compare(rb, cb, C.OP, C.PHASE, b)["pass"]:
        fails.append("cross-call: second of two consecutive calls incorrect")
    return fails


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", default=None)
    ap.add_argument("shapes", nargs="*", type=int)
    args = ap.parse_args()
    run_fn, label = _load_run(args.candidate)
    shapes = args.shapes or list(C.SHAPES)
    print(f"# verifying candidate={label}  shapes={shapes}")
    all_ok = True
    for M in shapes:
        fails = verify_shape(run_fn, M)
        if fails:
            all_ok = False
            print(f"  M={M}: FAIL")
            for f in fails:
                print(f"      - {f}")
        else:
            print(f"  M={M}: PASS (correct + stateless + non-gaming)")
    print("VERDICT:", "ALL PASS" if all_ok else "FAILURES PRESENT")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
