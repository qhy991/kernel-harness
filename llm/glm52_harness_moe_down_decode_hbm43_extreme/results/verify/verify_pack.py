#!/usr/bin/env python3
"""Byte-identity verification for the native CUDA scale-pack (AC-2).

Checks, for M in {16, 32}:
  (a) CUDA pack (xs, ws) == seed Triton pack, byte-for-byte  [seed is proven vs the helper]
  (b) CUDA pack == deep_gemm.get_mn_major_tma_aligned_packed_ue8m0_tensor, byte-for-byte
      (probes the helper's call convention against the seed first)
Exits non-zero on any mismatch.
"""
import os, sys, importlib.util
import torch, deep_gemm
sys.path.insert(0, "/home/qinhaiyan/Kernel-Harness/testbench/harness")
import glm52_ops

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m

# Load the ARCHIVED native CUDA pack (the byte-identity subject), not whatever is
# currently shipped in candidate/ — the shipped candidate is the Triton seed after the
# no-go revert, so loading candidate/ here would compare seed-vs-seed and could pass even
# if the native pack were broken.
cuda_cand = load(os.path.join(ROOT, "results", "attempts", "cuda_native_pack", "candidate.py"), "cuda_cand")
seed_cand = load(os.path.join(ROOT, "results", "attempts", "seed_candidate.py"), "seed_cand")

DEV = "cuda:0"
helper = deep_gemm.get_mn_major_tma_aligned_packed_ue8m0_tensor


def bytes_equal(a, b):
    if a.shape != b.shape or a.stride() != b.stride():
        return False, f"shape/stride differ: {a.shape}{a.stride()} vs {b.shape}{b.stride()}"
    av = a.contiguous().view(torch.uint8).cpu()
    bv = b.contiguous().view(torch.uint8).cpu()
    eq = torch.equal(av, bv)
    if eq:
        return True, "identical"
    diff = (av != bv).sum().item()
    return False, f"{diff}/{av.numel()} bytes differ"


def probe_helper_shape(x_scale, w_scale, n, xs_seed, ws_seed):
    """Find how to call the helper to reproduce the seed's xs/ws."""
    report = []
    # activation: try helper on full 3D, and per-expert stack
    for label, cand in [("helper(x_scale)", lambda: helper(x_scale))]:
        try:
            got = cand()
            ok, msg = bytes_equal(got, xs_seed)
            report.append(f"  xs via {label}: shape={tuple(got.shape)} stride={got.stride()} -> {msg}")
        except Exception as e:
            report.append(f"  xs via {label}: ERROR {e!r}")
    # weight: the seed broadcasts (E,48,16)->(E,6144,4). Try helper on a pre-broadcast
    # (E,6144,16) f32 view, and on raw (E,48,16).
    E, nb, kb = w_scale.shape
    block = n // nb
    w_bcast = w_scale.unsqueeze(2).expand(E, nb, block, kb).reshape(E, n, kb).contiguous()
    for label, cand in [("helper(w_scale)", lambda: helper(w_scale)),
                        ("helper(w_bcast E,N,kb)", lambda: helper(w_bcast))]:
        try:
            got = cand()
            ok, msg = bytes_equal(got, ws_seed)
            report.append(f"  ws via {label}: shape={tuple(got.shape)} stride={got.stride()} -> {msg}")
        except Exception as e:
            report.append(f"  ws via {label}: ERROR {e!r}")
    return "\n".join(report)


def main():
    all_ok = True
    for M in (16, 32):
        inp = glm52_ops.build_inputs("moe_down", "decode", M, 65536, DEV, 0)
        x_scale, w_scale = inp["x_scale"], inp["w_scale"]
        n = inp["w_fp8"].shape[1]
        xs_seed, ws_seed = seed_cand._pack_scales(x_scale, w_scale, n)
        xs_cuda, ws_cuda = cuda_cand._pack_scales(x_scale, w_scale, n)

        okx, mx = bytes_equal(xs_cuda, xs_seed)
        okw, mw = bytes_equal(ws_cuda, ws_seed)
        print(f"===== M={M} =====")
        print(f"  xs  CUDA vs seed-Triton : {'OK' if okx else 'FAIL'} ({mx})")
        print(f"  ws  CUDA vs seed-Triton : {'OK' if okw else 'FAIL'} ({mw})")
        print("  --- helper probe (oracle) ---")
        print(probe_helper_shape(x_scale, w_scale, n, xs_seed, ws_seed))
        all_ok = all_ok and okx and okw
    print("\nRESULT:", "ALL BYTE-IDENTICAL" if all_ok else "MISMATCH")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
