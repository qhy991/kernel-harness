"""Direction A feasibility probe — packed-UE8M0 DeepGEMM dispatch for o_proj decode.

Builds the EXACT frozen harness inputs (glm52_ops.build_inputs), runs the float32-scale
reference, then tests per-call lossless repack of the float32 ue8m0 scales into DeepGEMM's
packed-int32 UE8M0 layout and dispatches the same fp8_gemm_nt. Reports calc_diff vs the
reference and a rough cold-L2 device-kernel median for each variant.

NOT the authoritative gate (that is run.sh --candidate). This is a fast de-risking probe.
"""
import importlib.util
import sys
from pathlib import Path

import torch

HARNESS = Path("/home/qinhaiyan/Kernel-Harness/testbench/harness")


def _load(name):
    spec = importlib.util.spec_from_file_location(f"_probe_{name}", HARNESS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


# Keep harness dir OFF sys.path[0] to avoid profile.py shadowing (see evaluate_task.py).
sys.path[:] = [p for p in sys.path if p and Path(p).resolve() != HARNESS]
ops = _load("glm52_ops")
timing = _load("timing")

import deep_gemm
from deep_gemm import get_mn_major_tma_aligned_packed_ue8m0_tensor

DEV = torch.device("cuda:0")
OP, PHASE = "o_proj", "decode"


def calc_diff(a, b):
    return ops.calc_diff(a.reshape(-1).float(), b.reshape(-1).float())


def rough_time_us(fn, inputs):
    import statistics
    def call(args):
        return fn(args[0])
    bench = (timing.bench_gpu_time_with_cupti if timing._HAVE_CUPTI
             else timing.bench_time_with_cuda_events)
    times = bench(call, warmup=5, rep=30, setup=lambda: [ops_clone(inputs)], device=DEV)
    return statistics.median(times) * 1e3


def ops_clone(d):
    return {k: (v.clone() if torch.is_tensor(v) else v) for k, v in d.items()}


def ref_run(inputs):
    out = inputs["out"]
    deep_gemm.fp8_gemm_nt((inputs["x_fp8"], inputs["x_scale"]),
                          (inputs["w_fp8"], inputs["w_scale"]), out)
    return out


def packed_run(inputs):
    out = inputs["out"]
    xs = get_mn_major_tma_aligned_packed_ue8m0_tensor(inputs["x_scale"])
    ws = get_mn_major_tma_aligned_packed_ue8m0_tensor(inputs["w_scale"])
    deep_gemm.fp8_gemm_nt((inputs["x_fp8"], xs), (inputs["w_fp8"], ws), out)
    return out


for M in (16, 32):
    print(f"\n===== M={M} =====")
    inputs = ops.build_inputs(OP, PHASE, M, ops.DEFAULT_S, DEV, 0)
    print("x_fp8", tuple(inputs["x_fp8"].shape), inputs["x_fp8"].dtype,
          "| x_scale", tuple(inputs["x_scale"].shape), inputs["x_scale"].dtype,
          "strides", inputs["x_scale"].stride())
    print("w_fp8", tuple(inputs["w_fp8"].shape), inputs["w_fp8"].dtype,
          "| w_scale", tuple(inputs["w_scale"].shape), inputs["w_scale"].dtype,
          "strides", inputs["w_scale"].stride())

    # reference answer (ground truth)
    ref = ref_run(ops_clone(inputs)).clone()

    # Inspect packed shapes
    xs_p = get_mn_major_tma_aligned_packed_ue8m0_tensor(inputs["x_scale"])
    ws_p = get_mn_major_tma_aligned_packed_ue8m0_tensor(inputs["w_scale"])
    print("packed x_scale", tuple(xs_p.shape), xs_p.dtype, "| packed w_scale", tuple(ws_p.shape), ws_p.dtype)

    # correctness of packed variant
    out_p = torch.empty_like(inputs["out"]).fill_(float("nan"))
    ip = ops_clone(inputs); ip["out"] = out_p
    got = packed_run(ip)
    d = calc_diff(ref, got)
    print(f"packed calc_diff vs ref = {d:.3e}  (tol 5e-6)  -> {'OK' if abs(d) <= 5e-6 else 'FAIL'}")

    # rough timing
    t_ref = rough_time_us(ref_run, inputs)
    t_pack = rough_time_us(packed_run, inputs)
    byts = ops.cost(OP, PHASE, M, ops.DEFAULT_S)[1]
    def hbm(us): return byts / (us * 1e-6) / 8.0e12
    print(f"rough cold-L2 median:  ref={t_ref:.2f}us ({hbm(t_ref)*100:.1f}% HBM)   "
          f"packed={t_pack:.2f}us ({hbm(t_pack)*100:.1f}% HBM)   target<=36.2us(35%)")
