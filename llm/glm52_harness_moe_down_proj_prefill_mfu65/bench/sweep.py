"""Fast per-shape knob sweep for the masked FP8 grouped GEMM.

Ranks caller-visible DeepGEMM levers (pdl / num_sms / tc_util / compiled_dims)
by cold-L2 device-kernel time of the sm100 grouped-GEMM body. Ranking tool only;
the authoritative gate is the harness run.sh. Builds frozen inputs via the
harness build_inputs (seed=0) so shapes/scales match the gate exactly.
"""
import os, sys, json, math, statistics
sys.path.insert(0, os.path.join(os.environ["KDA_HARNESS_ROOT"], "testbench", "harness"))
import torch, glm52_ops as ops, deep_gemm
from deep_gemm.testing.bench import bench_kineto

KERNEL = "sm100_fp8_fp4_gemm_1d1d_impl"
K = ops.MOE_OPS["moe_down"]["K"]; N = ops.MOE_OPS["moe_down"]["N"]; top_k = ops.EXPERTS_PER_TOK
PEAK = 4.5e15

def logical_flops(M):  # matches harness cost(): 2*M*top_k*K*N
    return 2.0 * M * top_k * K * N

def valid_rows(t, masked_m):
    """Flatten only the valid rows out[e, :masked_m[e]], matching the harness
    compare(): the padded rows beyond masked_m[e] are out-of-contract (NaN-poisoned
    here), so comparing the full tensor would yield a meaningless NaN."""
    parts = [t[e, : int(masked_m[e].item())].reshape(-1)
             for e in range(t.shape[0]) if int(masked_m[e].item()) > 0]
    return torch.cat(parts)

def clean_ref(inp):
    out = torch.empty_like(inp["out"])
    deep_gemm.fp8_m_grouped_gemm_nt_masked((inp["x_fp8"],inp["x_scale"]),
        (inp["w_fp8"],inp["w_scale"]), out, inp["masked_m"], inp["expected_m"])
    return out

def apply_knobs(pdl, sms, tc):
    deep_gemm.set_pdl(pdl); deep_gemm.set_num_sms(sms); deep_gemm.set_tc_util(tc)

def reset_knobs():
    deep_gemm.set_pdl(False); deep_gemm.set_num_sms(148); deep_gemm.set_tc_util(100)

def make_fn(inp, cdims):
    a=(inp["x_fp8"],inp["x_scale"]); b=(inp["w_fp8"],inp["w_scale"])
    out=inp["out"]; mm=inp["masked_m"]; em=inp["expected_m"]
    def fn():
        deep_gemm.fp8_m_grouped_gemm_nt_masked(a,b,out,mm,em,compiled_dims=cdims)
    return fn

# knob combos: (name, pdl, sms, tc, cdims)
COMBOS = [
    ("baseline",        False, 148, 100, "nk"),
    ("pdl",             True,  148, 100, "nk"),
    ("sms144",          False, 144, 100, "nk"),
    ("sms132",          False, 132, 100, "nk"),
    ("sms128",          False, 128, 100, "nk"),
    ("pdl+sms144",      True,  144, 100, "nk"),
    ("pdl+sms132",      True,  132, 100, "nk"),
    ("cdims_mnk",       False, 148, 100, "mnk"),
    ("cdims_k",         False, 148, 100, "k"),
    ("pdl+cdims_mnk",   True,  148, 100, "mnk"),
    ("tc90",            False, 148, 90,  "nk"),
]

def bench_combo(inp, ref, name, pdl, sms, tc, cdims, reps=3):
    apply_knobs(pdl, sms, tc)
    fn = make_fn(inp, cdims)
    mm = inp["masked_m"]
    # correctness on valid rows only (fresh, NaN-poisoned out each check)
    out = inp["out"]; out.copy_(torch.full_like(out, float("nan")))
    fn(); torch.cuda.synchronize()
    cd = float(ops.calc_diff(valid_rows(out, mm), valid_rows(ref, mm)))
    cd = cd if math.isfinite(cd) else None   # keep sweep_report.json strict-JSON valid
    ts = []
    for _ in range(reps):
        t = bench_kineto(fn, KERNEL, num_tests=30, suppress_kineto_output=True, flush_l2=True)
        ts.append(t*1e6)  # us
    reset_knobs()
    return {"name": name, "calc_diff": cd, "us": ts, "us_med": statistics.median(ts)}

def main():
    results = {}
    for M in (1024, 2048, 4096):
        inp = ops.build_inputs("moe_down","prefill",M,device="cuda:0")
        ref = clean_ref(inp)
        reset_knobs()
        flops = logical_flops(M)
        base = None; rows=[]
        for (name,pdl,sms,tc,cdims) in COMBOS:
            r = bench_combo(inp, ref, name, pdl, sms, tc, cdims)
            r["mfu"] = flops / (r["us_med"]*1e-6) / PEAK
            if name=="baseline": base = r["us_med"]
            r["vs_base"] = base/r["us_med"] if base else None
            rows.append(r)
            cd_str = "nan/None" if r["calc_diff"] is None else f"{r['calc_diff']:.2e}"
            print(f"M={M:5d} {name:16s} us_med={r['us_med']:8.3f} mfu={r['mfu']*100:6.2f}% "
                  f"vs_base={r['vs_base'] if r['vs_base'] else 0:.4f} calc_diff={cd_str}", flush=True)
        results[str(M)] = rows
        print()
    with open(os.path.join(os.path.dirname(__file__),"sweep_report.json"),"w") as f:
        json.dump(results, f, indent=2, allow_nan=False)   # error out rather than emit bare NaN
    print("wrote sweep_report.json")

if __name__=="__main__":
    main()
