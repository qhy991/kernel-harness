"""Search the reduction spelling that reproduces flashinfer's CuTe-DSL RMSNorm exactly.

The layout is settled (see solve_rms.py): thread t of 64 owns hsq[512*b + 8*t + j],
so `hsq.reshape(12, 64, 8)` is [vec_block, thread, lane_value].  What is NOT settled
is how `TensorSSA.reduce(ADD, init_val=0.0)` lowers — ordered vs pairwise, and
whether the `h*h` that feeds it gets contracted into an FMA.  Each candidate is
scored by the only thing that matters: does bf16(h * rsqrt.approx(tot/6144 + eps) * w)
reproduce the reference's own output on every column of the row.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
sim = importlib.util.spec_from_file_location("sim", _HERE / "solve_rms.py")
m = importlib.util.module_from_spec(sim)
sys.modules["sim"] = m
sim.loader.exec_module(m)
ops, f32, f64 = m.ops, m.f32, m.f64

NB, T, V = 12, 64, 8


def _add(a, b):
    return (a + b).astype(f32)


def _fma(h, acc):
    """fma(h, h, acc) elementwise, exactly."""
    return (h.astype(f64) * h.astype(f64) + acc.astype(f64)).astype(f32)


def _seq(vals):
    """Ordered sum of a list of (64,) fp32 arrays, starting from 0."""
    acc = np.zeros(T, dtype=f32)
    for v in vals:
        acc = _add(acc, v)
    return acc


def _tree(vals):
    cur = list(vals)
    while len(cur) > 1:
        cur = [_add(cur[i], cur[i + 1]) if i + 1 < len(cur) else cur[i]
               for i in range(0, len(cur), 2)]
    return cur[0]


def per_thread(h_row: np.ndarray, order: str, use_fma: bool):
    """h_row: (6144,) fp32.  Returns (64,) fp32 per-thread partial sums."""
    H = h_row.reshape(NB, T, V)                       # [b, t, j]
    if use_fma:
        if order == "seq_jb":
            acc = np.zeros(T, dtype=f32)
            for b in range(NB):
                for j in range(V):
                    acc = _fma(H[b, :, j], acc)
            return acc
        if order == "seq8_seq12":
            outs = []
            for b in range(NB):
                a = np.zeros(T, dtype=f32)
                for j in range(V):
                    a = _fma(H[b, :, j], a)
                outs.append(a)
            return _seq(outs)
        if order == "seq8_tree12":
            outs = []
            for b in range(NB):
                a = np.zeros(T, dtype=f32)
                for j in range(V):
                    a = _fma(H[b, :, j], a)
                outs.append(a)
            return _tree(outs)
        if order == "tree96":       # fma only at the leaves: a*a + b*b
            sq = [[None] * V for _ in range(NB)]
            leaves = []
            for b in range(NB):
                for j in range(0, V, 2):
                    leaves.append(_fma(H[b, :, j], (H[b, :, j + 1] * H[b, :, j + 1]).astype(f32)))
            return _tree(leaves)
        raise KeyError(order)

    S = (H * H).astype(f32)                            # h_sq materialised
    if order == "seq_jb":
        return _seq([S[b, :, j] for b in range(NB) for j in range(V)])
    if order == "seq_bj":
        return _seq([S[b, :, j] for j in range(V) for b in range(NB)])
    if order == "seq8_seq12":
        return _seq([_seq([S[b, :, j] for j in range(V)]) for b in range(NB)])
    if order == "seq8_tree12":
        return _tree([_seq([S[b, :, j] for j in range(V)]) for b in range(NB)])
    if order == "tree8_seq12":
        return _seq([_tree([S[b, :, j] for j in range(V)]) for b in range(NB)])
    if order == "tree96":
        return _tree([S[b, :, j] for b in range(NB) for j in range(V)])
    if order == "tree96_bj":
        return _tree([S[b, :, j] for j in range(V) for b in range(NB)])
    if order == "seq12_seq8":
        return _seq([_seq([S[b, :, j] for b in range(NB)]) for j in range(V)])
    if order == "tree12_seq8":
        return _seq([_tree([S[b, :, j] for b in range(NB)]) for j in range(V)])
    if order.startswith("acc"):
        # k interleaved accumulators over the flat order v = j + 8*b, combined
        # sequentially (compilers commonly unroll a reduction this way).
        k, comb = int(order[3:].split("_")[0]), order.split("_")[1]
        flat = [S[b, :, j] for b in range(NB) for j in range(V)]
        accs = []
        for i in range(k):
            accs.append(_seq(flat[i::k]))
        return _seq(accs) if comb == "seq" else _tree(accs)
    if order.startswith("chk"):
        # k chunked accumulators: contiguous chunks of the flat order
        k, comb = int(order[3:].split("_")[0]), order.split("_")[1]
        flat = [S[b, :, j] for b in range(NB) for j in range(V)]
        n = len(flat) // k
        accs = [_seq(flat[i * n:(i + 1) * n]) for i in range(k)]
        return _seq(accs) if comb == "seq" else _tree(accs)
    raise KeyError(order)


def cross_thread(part: np.ndarray) -> np.float32:
    """warp butterfly (ascending offsets) x2 warps, then a + b."""
    idx = np.arange(32)
    ws = []
    for w in range(2):
        v = part[w * 32:(w + 1) * 32].copy()
        for off in (1, 2, 4, 8, 16):
            v = _add(v, v[idx ^ off])
        ws.append(v[0])
    return f32(ws[0] + ws[1])


VARIANTS = ([(o, False) for o in (
    "seq_jb", "seq_bj", "seq8_seq12", "seq8_tree12", "tree8_seq12", "tree96",
    "tree96_bj", "seq12_seq8", "tree12_seq8",
    "acc2_seq", "acc4_seq", "acc8_seq", "acc2_tree", "acc4_tree", "acc8_tree",
    "chk2_seq", "chk4_seq", "chk8_seq", "chk12_seq", "chk2_tree", "chk4_tree",
    "chk8_tree", "chk12_tree")]
    + [(o, True) for o in ("seq_jb", "seq8_seq12", "tree96")])


def main():
    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    from sgl_kernel import fused_add_rmsnorm
    eps = 1e-5
    score = {v: 0 for v in VARIANTS}
    n = 0
    for M, step in ((4096, 7), (1024, 3)):
        ins = ops.build_inputs("norm_quant_gate", "prefill", M, 65536, dev, 0)
        h = ins["_hidden0"].clone()
        r = ins["_residual0"].clone()
        fused_add_rmsnorm(h, r, ins["norm_weight"], ins["eps"])
        w = ins["norm_weight"].float()
        for row in range(0, M, step):
            xt = ins["_hidden0"][row].float() + ins["_residual0"][row].float()
            x = xt.cpu().numpy().astype(f32)
            tots = {k: float(cross_thread(per_thread(x, k[0], k[1]))) for k in VARIANTS}
            if len(set(tots.values())) < 2:
                continue          # uninformative: every candidate agrees
            n += 1
            means, keys = [], []
            for key in VARIANTS:
                tot = cross_thread(per_thread(x, key[0], key[1]))
                means.append(f32(f32(f64(tot) / 6144.0) + eps))
                keys.append(key)
            Rs = m.rsqrt_approx(means)
            for key, R in zip(keys, Rs):
                y = ((xt * R) * w).to(torch.bfloat16)
                if int((y.view(torch.uint16) != h[row].view(torch.uint16)).sum()) == 0:
                    score[key] += 1
    print(f"informative rows checked: {n}")
    for k, v in sorted(score.items(), key=lambda kv: -kv[1]):
        print(f"  {k[0]:14s} fma={int(k[1])}   {v}/{n} rows bit-exact")


if __name__ == "__main__":
    main()
