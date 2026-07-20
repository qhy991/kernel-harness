"""A2 / split-heads reshape — attack the grid==M occupancy wall for FREE.

The stock sm100 head64 sparse kernel launches grid = s_q (one CTA per query
token, all 64 heads inside): 16/32 CTAs on 148 SMs -> 0.11-0.22 waves, DRAM
pinned ~15% (docs/run_log.md). The grid is s_q and is INDEPENDENT of the head
count. So we fold the 64-head axis into the query axis: reshape q from
[M,64,576] to [M*G, 64/G, 576], treating each (query, head-group) as a virtual
query token. The kernel then launches M*G CTAs -> fills the GPU.

Every output element out[m, head, :] is still the FULL softmax over that head's
2048 keys, computed entirely inside one CTA — identical math to the stock kernel,
so the result is bit-identical (calc_diff 0). No KV split, no partial merge, no
bf16-partial precision loss (the A1/P1 failure), no host-gap (single launch).

Cost: the G head-CTAs of a query re-gather the SAME 2048 rows, relying on L2
reuse (working set 30/48 MB << 126 MB L2) to avoid DRAM re-reads. G is swept.

Stateless: only reshapes/one index expand per call. Rollback: pristine seed at
candidate/_reference_seed.py.
"""
from __future__ import annotations
import os
import torch
from sgl_kernel.flash_mla import flash_mla_sparse_fwd

# heads per group G is read from env so one file can sweep without edits.
_G = int(os.environ.get("A2_GROUPS", "8"))   # number of head-groups (grid = M*G)


def run(inputs: dict):
    q = inputs["q"]                      # [M, H=64, D_QK=576] bf16
    kv = inputs["kv"]
    indices = inputs["indices"]          # [M, 1, topk] int32
    sm_scale = inputs["sm_scale"]
    d_v = inputs["d_v"]

    M, H, D_QK = q.shape
    G = _G
    if G <= 1 or H % G != 0:
        return flash_mla_sparse_fwd(q, kv, indices, sm_scale, d_v)
    Hg = H // G

    # Fold head-groups into the query axis (contiguous view, no copy).
    q_r = q.view(M, G, Hg, D_QK).reshape(M * G, Hg, D_QK)
    # Each virtual query (m,g) reuses query m's topk indices.
    idx_r = indices.expand(M, G, indices.shape[2]).reshape(M * G, 1, indices.shape[2]).contiguous()

    out_r, _mx, _lse = flash_mla_sparse_fwd(q_r, kv, idx_r, sm_scale, d_v)
    # out_r: [M*G, Hg, D_V] -> [M, H, D_V]
    return out_r.view(M, G, Hg, out_r.shape[-1]).reshape(M, H, out_r.shape[-1])
