"""Task5 knob sweep: measure DeepGEMM public launch knobs on the masked-grouped packed
path (compiled_dims x num_sms x tc_util x pdl), CUPTI device-span timed to match the gate.
One mechanism (launch knobs) explored here; the winning per-shape config is baked into
the candidate with save/restore. Run: CUDA_VISIBLE_DEVICES=3 python knob_sweep.py
"""
import sys, importlib.util, itertools, statistics
sys.path.insert(0, "/home/qinhaiyan/Kernel-Harness/testbench/harness")
import torch, deep_gemm
import glm52_ops as ops
import timing as tb

DEV="cuda:0"; S=65536
CAND="/home/qinhaiyan/KDA-Pilot-Exp-worktrees/moe-up-decode-hbm40-moe-up-decode-hbm40-20260720/llm/glm52_harness_moe_up_proj_decode_hbm40/candidate/candidate.py"
spec=importlib.util.spec_from_file_location("cand",CAND); cand=importlib.util.module_from_spec(spec); spec.loader.exec_module(cand)

LIM={16:31.882240, 32:32.299520}
BYTES={16:102023168, 32:103358464}

def save():
    return dict(num_sms=deep_gemm.get_num_sms(), tc_util=deep_gemm.get_tc_util(), pdl=deep_gemm.get_pdl())
def apply(num_sms=None,tc_util=None,pdl=None):
    if num_sms is not None: deep_gemm.set_num_sms(num_sms)
    if tc_util is not None: deep_gemm.set_tc_util(tc_util)
    if pdl is not None: deep_gemm.set_pdl(pdl)

COMPILED=["nk","mn","mk","kn","nmk","mnk"]
NUMSMS=[148,132]
TCUTIL=[100]
PDL=[False,True]

for M in (16,32):
    inp=ops.build_inputs("moe_up","decode",M,S,DEV,0)
    xs,ws=inp["x_scale"],inp["w_scale"]; xf,wf=inp["x_fp8"],inp["w_fp8"]
    mm,em,out=inp["masked_m"],inp["expected_m"],inp["out"]
    # reference for correctness
    ref=torch.empty_like(out)
    deep_gemm.fp8_m_grouped_gemm_nt_masked((xf,xs),(wf,ws),ref,mm,em)
    r=ops.prepare(ref,"masked_grouped",inp)

    # discover which compiled_dims are valid
    valid=[]
    for cd in COMPILED:
        try:
            xp,wp=cand._pack_scales(xs,ws)
            deep_gemm.fp8_m_grouped_gemm_nt_masked((xf,xp),(wf,wp),out,mm,em,compiled_dims=cd,disable_ue8m0_cast=True)
            torch.cuda.synchronize(); valid.append(cd)
        except Exception as e:
            print(f"  M{M} compiled_dims={cd} INVALID: {type(e).__name__}")
    print(f"\n===== M={M} valid compiled_dims={valid} limit={LIM[M]}us =====")

    results=[]
    base=save()
    for cd,ns,tc,pdl in itertools.product(valid,NUMSMS,TCUTIL,PDL):
        def fn():
            xp,wp=cand._pack_scales(xs,ws)
            deep_gemm.fp8_m_grouped_gemm_nt_masked((xf,xp),(wf,wp),out,mm,em,compiled_dims=cd,disable_ue8m0_cast=True)
        try:
            apply(ns,tc,pdl)
            # correctness
            out.fill_(float("nan")); fn(); torch.cuda.synchronize()
            cd_diff=ops.calc_diff(ops.prepare(out,"masked_grouped",inp), r)
            # timing: 3 CUPTI samples of rep=30, take median-of-medians
            samples=[tb.time_runnable(fn, setup=None, warmup=5, rep=30, device=DEV)*1e3 for _ in range(3)]
            us=statistics.median(samples)
        finally:
            apply(**base)
        hbm=100*BYTES[M]/(us*1e-6)/8e12
        ok = cd_diff<=5e-6 and hbm>=40.0 and us<=LIM[M]
        results.append((us,hbm,cd,ns,tc,pdl,cd_diff,ok))
    results.sort()
    print(f"  {'us':>8s} {'HBM%':>7s} {'cdim':>4s} {'nsms':>5s} {'tc':>4s} {'pdl':>5s} {'calc_diff':>10s} {'PASS':>5s}")
    for us,hbm,cd,ns,tc,pdl,diff,ok in results[:12]:
        print(f"  {us:8.3f} {hbm:7.2f} {cd:>4s} {ns:5d} {tc:4d} {str(pdl):>5s} {diff:10.1e} {'YES' if ok else '':>5s}")
    # default baseline for reference
    print(f"  (default knobs nk/148/100/False shown among rows above)")
