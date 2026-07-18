"""Correctness + statelessness verification harness for any candidate.

Usage: python verify.py [--candidate PATH] [M ...]

Applies, per shape, the full non-gaming contract before any speedup is trusted:
  1. pre-timing correctness  — harness compare (anomaly + abs/rel + calc_diff) on
     a NaN-poisoned output buffer (a candidate that leaves out unwritten fails).
  2. input immutability      — every input tensor except `out` keeps its data_ptr
     AND its exact values after run() (no re-quantize / re-seed / mutate).
  3. no lazy output          — the returned tensor is materialised (finite where
     the reference is), not a deferred view.
  4. post-timing recheck     — freshly built inputs still pass after repeated
     calls (catches state drift across the timed window).
  5. cross-workload re-entrancy — consecutive calls on DIFFERENT live shapes each
     produce their own correct output, so a candidate that caches/repacks per
     shape or leaks state across distinct workloads is caught.

This is the gate for every candidate the campaign produces. It never edits the
shared Harness.
"""
from __future__ import annotations

import argparse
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


def _byte_view(t):
    """Raw bytes of any dtype (fp8/bf16/f32/int32) as a flat uint8 tensor, so
    equality is exact regardless of dtype and immune to reduction collisions."""
    return t.detach().contiguous().view(torch.uint8).reshape(-1)


def _snapshot(inputs):
    """data_ptr + a byte-exact clone of every input tensor except `out`. A scalar
    reduction (e.g. sum) can collide under a value-changing but sum-preserving
    mutation (row swap, offsetting edit, sum-invariant fp8 change); a byte clone
    cannot, so any mutation of the frozen inputs is caught."""
    return {k: (v.data_ptr(), _byte_view(v).clone())
            for k, v in inputs.items() if torch.is_tensor(v) and k != "out"}


def _run_and_check(run_fn, M) -> list[str]:
    """One correctness + immutability + lazy-output pass on a fresh poisoned build."""
    fails = []
    inputs = C.build(M)
    ref_out = reference(C.OP, C.PHASE, inputs).clone()
    before = _snapshot(inputs)
    poison(inputs)
    cand = run_fn(inputs)
    r = compare(ref_out, cand, C.OP, C.PHASE, inputs)
    if not r["pass"]:
        fails.append(f"M={M} correctness: {r['reason']}")
    main = cand[0] if isinstance(cand, (tuple, list)) else cand
    if torch.is_tensor(main):
        mm = inputs["masked_m"]
        if not all(torch.isfinite(main[e, : int(mm[e])]).all().item()
                   for e in range(main.shape[0]) if int(mm[e]) > 0):
            fails.append(f"M={M} lazy/unwritten output: NaN/inf on valid rows")
    # input immutability (data_ptr + byte-exact values), out excluded
    for k, (ptr, snap_bytes) in before.items():
        cur = inputs.get(k)
        if not torch.is_tensor(cur) or cur.data_ptr() != ptr:
            fails.append(f"M={M} input {k} data_ptr changed (reallocated/replaced in run)")
        elif not torch.equal(_byte_view(cur), snap_bytes):
            fails.append(f"M={M} input {k} values mutated in run (byte-exact)")
    return fails


def verify_shape(run_fn, M, other_M) -> list[str]:
    fails = _run_and_check(run_fn, M)

    # post-timing recheck on FRESH inputs after repeated calls
    warm = C.build(M)
    for _ in range(5):
        run_fn(warm)
    fails += [f"post-timing {m}" for m in _run_and_check(run_fn, M)]

    # cross-workload re-entrancy: back-to-back calls on TWO DIFFERENT shapes, each
    # with its own poisoned inputs and independent reference. Catches shape-keyed
    # caches / repacked operands / state that leaks across distinct live workloads.
    a = C.build(M)
    b = C.build(other_M)
    ra = reference(C.OP, C.PHASE, a).clone(); poison(a); ca = run_fn(a)
    rb = reference(C.OP, C.PHASE, b).clone(); poison(b); cb = run_fn(b)
    if not compare(ra, ca, C.OP, C.PHASE, a)["pass"]:
        fails.append(f"cross-workload: call on M={M} (before M={other_M}) incorrect")
    if not compare(rb, cb, C.OP, C.PHASE, b)["pass"]:
        fails.append(f"cross-workload: call on M={other_M} (after M={M}) incorrect")
    return fails


def _selftest(M=1024) -> bool:
    """Prove the byte-exact immutability check catches a value-changing but
    sum-preserving mutation the old scalar-sum fingerprint would miss: a run that
    reverses one PADDING row of x_fp8 (index >= masked_m[e], never in the compared
    output, so correctness on valid rows still passes) then returns the correct
    reference output. data_ptr is unchanged; only the bytes move."""
    ins0 = C.build(M)
    pad = int(ins0["masked_m"][0].item())  # first padding row of expert 0 (valid = 0..pad-1)

    def mutating_run(inputs):
        x = inputs["x_fp8"]
        x[0, pad] = x[0, pad].flip(0)      # reorder a padding row: value-changing, sum-preserving
        return reference(C.OP, C.PHASE, inputs)

    fails = verify_shape(mutating_run, M, 2048)
    caught = any("mutated" in f for f in fails)
    corr_ok = not any("correctness" in f for f in fails)
    print(f"# selftest M={M}: sum-preserving padding-row reorder -> immutability "
          f"{'CAUGHT' if caught else 'MISSED'}; correctness-on-valid-rows "
          f"{'unaffected' if corr_ok else 'also flagged'} ({len(fails)} findings)")
    return caught


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", default=None)
    ap.add_argument("--selftest", action="store_true",
                    help="prove the immutability check catches a sum-preserving mutation")
    ap.add_argument("shapes", nargs="*", type=int)
    args = ap.parse_args()
    if args.selftest:
        ok = _selftest()
        print("SELFTEST:", "PASS (mutation caught)" if ok else "FAIL (mutation missed)")
        sys.exit(0 if ok else 1)
    run_fn, label = _load_run(args.candidate)
    shapes = args.shapes or list(C.SHAPES)
    print(f"# verifying candidate={label}  shapes={shapes}")
    all_ok = True
    for i, M in enumerate(shapes):
        other_M = shapes[(i + 1) % len(shapes)] if len(shapes) > 1 else (2048 if M != 2048 else 4096)
        fails = verify_shape(run_fn, M, other_M)
        if fails:
            all_ok = False
            print(f"  M={M} (cross-workload vs M={other_M}): FAIL")
            for f in fails:
                print(f"      - {f}")
        else:
            print(f"  M={M} (cross-workload vs M={other_M}): PASS (correct + stateless + non-gaming)")
    print("VERDICT:", "ALL PASS" if all_ok else "FAILURES PRESENT")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
