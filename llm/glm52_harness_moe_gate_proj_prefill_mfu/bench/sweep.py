"""DeepGEMM knob sweep for fp8_m_grouped_gemm_nt_masked, correctness-gated.

In-process: imports deep_gemm once, builds each shape's frozen inputs once, then
for every knob variant runs a full harness correctness check (anomaly + abs/rel +
calc_diff on the poisoned buffer, masked-grouped) and, only if correct, a
gate-faithful CUPTI device-kernel latency + MFU. Prints a per-shape table and
writes sweep_report.json.

Knobs covered (all lossless, correctness-gated):
  per-call:  compiled_dims, recipe/recipe_a/recipe_b, disable_ue8m0_cast
  module:    set_num_sms, set_tc_util, set_pdl
"""
from __future__ import annotations

import json
import os
import sys

import torch
import deep_gemm

import common as C
from glm52_ops import compare, poison, reference  # harness oracle

_REPORT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sweep_report.json")


def make_run(call_kwargs):
    def run(inputs):
        out = inputs["out"]
        deep_gemm.fp8_m_grouped_gemm_nt_masked(
            (inputs["x_fp8"], inputs["x_scale"]),
            (inputs["w_fp8"], inputs["w_scale"]),
            out, inputs["masked_m"], inputs["expected_m"], **call_kwargs)
        return out
    return run


DEFAULT_SMS = deep_gemm.get_num_sms()


def apply_module(mod):
    deep_gemm.set_num_sms(mod.get("num_sms", DEFAULT_SMS))
    deep_gemm.set_tc_util(mod.get("tc_util", 100))
    deep_gemm.set_pdl(mod.get("pdl", False))


def restore_module():
    deep_gemm.set_num_sms(DEFAULT_SMS)
    deep_gemm.set_tc_util(100)
    deep_gemm.set_pdl(False)


# (name, per-call kwargs, module knobs)
VARIANTS = [
    ("baseline",            {},                                {}),
    ("cdims=mnk",           {"compiled_dims": "mnk"},          {}),
    ("cdims=mn",            {"compiled_dims": "mn"},           {}),
    ("cdims=m",             {"compiled_dims": "m"},            {}),
    ("cdims=k",             {"compiled_dims": "k"},            {}),
    ("cdims=empty",         {"compiled_dims": ""},             {}),
    # recipe / recipe_a / recipe_b — the scale-granularity recipe. The frozen inputs are
    # quantized at gran (1,128,128): A per-token (1 row x 128 K), B per-block (128 N x 128 K).
    # recipe=None (baseline) auto-detects this from the scale shapes. A different recipe would
    # reinterpret the non-re-quantizable scales, so only the matching recipe can be correct;
    # mismatched forms are expected to error or fail correctness (documented, not a regression).
    ("recipe=(1,128,128)",  {"recipe": (1, 128, 128)},         {}),
    ("recipe_a1k+b_block",  {"recipe_a": (1, 128), "recipe_b": (128, 128)}, {}),
    ("recipe=(1,1,128)",    {"recipe": (1, 1, 128)},           {}),
    ("recipe=(128,128,128)", {"recipe": (128, 128, 128)},      {}),
    ("no_ue8m0_cast",       {"disable_ue8m0_cast": True},      {}),
    ("mnk+no_ue8m0",        {"compiled_dims": "mnk", "disable_ue8m0_cast": True}, {}),
    ("pdl=True",            {},                                {"pdl": True}),
    ("sms=144",             {},                                {"num_sms": 144}),
    ("sms=132",             {},                                {"num_sms": 132}),
    ("sms=128",             {},                                {"num_sms": 128}),
    ("sms=112",             {},                                {"num_sms": 112}),
    ("sms=74",              {},                                {"num_sms": 74}),
    ("mnk+sms=132",         {"compiled_dims": "mnk"},          {"num_sms": 132}),
]


def check_correct(run_fn, M):
    inputs = C.build(M)
    ref_out = reference(C.OP, C.PHASE, inputs).clone()
    poison(inputs)
    cand = run_fn(inputs)
    r = compare(ref_out, cand, C.OP, C.PHASE, inputs)
    return r["pass"], r.get("calc_diff"), r.get("reason")


def main():
    shapes = [int(x) for x in sys.argv[1:]] or list(C.SHAPES)
    torch.cuda.init()
    print(f"# deep_gemm {deep_gemm.__version__}  default_sms={DEFAULT_SMS}  shapes={shapes}")
    print(f"# CUPTI={C.HAVE_CUPTI}")
    report = {}
    for M in shapes:
        print(f"\n=== M={M}  (target MFU {100*C.target_mfu(M):.0f}%, <= {C.target_latency_us(M):.2f}us) ===")
        print(f"{'variant':<18}{'ok':<4}{'calc_diff':<12}{'us_p50':<10}{'MFU%':<9}{'vs_base':<9}")
        base_us = None
        rows = []
        for name, call_kwargs, mod in VARIANTS:
            try:
                apply_module(mod)
                run_fn = make_run(call_kwargs)
                ok, cd, reason = check_correct(run_fn, M)
                if not ok:
                    restore_module()
                    print(f"{name:<18}{'NO':<4}{str(cd):<12}FAIL: {str(reason)[:40]}")
                    rows.append({"name": name, "ok": False, "reason": str(reason)[:120], "calc_diff": cd})
                    continue
                t = C.measure(run_fn, M, repeat=3, warmup=3, iters=30)
                restore_module()
                us = t["p50"]; mfu = 100 * t["mfu_p50"]
                if name == "baseline":
                    base_us = us
                ratio = (base_us / us) if base_us else 1.0
                flag = " <==WIN" if t["mfu_p50"] >= C.target_mfu(M) else ""
                print(f"{name:<18}{'OK':<4}{f'{cd:.1e}':<12}{us:<10.2f}{mfu:<9.2f}{ratio:<9.4f}{flag}")
                rows.append({"name": name, "ok": True, "calc_diff": cd, "us_p50": us,
                             "mfu": t["mfu_p50"], "vs_base": ratio,
                             "meets": bool(t["mfu_p50"] >= C.target_mfu(M)), "blocks_us": t["blocks_us"]})
            except Exception as e:
                restore_module()
                print(f"{name:<18}{'ERR':<4}{str(e)[:50]}")
                rows.append({"name": name, "ok": False, "error": str(e)[:200]})
        report[str(M)] = rows
    with open(_REPORT, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n# wrote {_REPORT}")


if __name__ == "__main__":
    main()
