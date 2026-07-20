"""GLM-5.2 DSA Sparse Attention (decode) — split-KV candidate.

Mechanism (attempt A1 / path P1): the stock `flash_mla_sparse_fwd` launches a
grid of exactly M CTAs (one per query token, all 64 heads inside it). On a 148-SM
B200 that is 0.11-0.22 waves — ~89% of the GPU idle, DRAM pinned at ~15%
(measured; see docs/run_log.md). This wrapper attacks that occupancy wall WITHOUT
touching the compiled kernel: it splits the topk index set into S chunks and runs
S concurrent `flash_mla_sparse_fwd` calls on S CUDA streams, so ~M*S CTAs are
resident at once. The per-chunk partials are merged with the exact flash-decoding
log-sum-exp reduction. The harness times the device-timeline SPAN, so the
concurrent splits overlap into a much shorter span.

Stateless: only CUDA stream objects are cached (not data, not gathered KV). The
frozen q/kv/indices contract and BF16 output are preserved; the reduction is done
in FP32 and cast back to BF16. Correctness is exact math (partition of the same
softmax); only floating-point rounding differs from the single-pass reference.

Rollback: the pristine seed is kept at candidate/_reference_seed.py.
"""
from __future__ import annotations

import torch
from sgl_kernel.flash_mla import flash_mla_sparse_fwd

# B200 has 148 SMs; the stock kernel is smem-limited to 1 CTA/SM, so ~M*S CTAs
# want ~M*S SMs. Pick S to land total resident CTAs near the SM count.
# The sm100/head64 sparse kernel asserts topk % B_TOPK == 0 (B_TOPK=64); we cut
# on 128 (=2*B_TOPK) boundaries so every chunk is a legal topk for the kernel.
_NUM_SMS = 148
_TOPK_UNIT = 128
_streams: list[torch.cuda.Stream] | None = None


def _get_streams(n: int, device: torch.device) -> list[torch.cuda.Stream]:
    global _streams
    if _streams is None or len(_streams) < n:
        _streams = [torch.cuda.Stream(device=device) for _ in range(n)]
    return _streams[:n]


def _split_factor(M: int) -> int:
    return max(1, round(_NUM_SMS / M))


def _chunk_sizes(topk: int, S: int) -> list[int]:
    """S chunk lengths along topk, each a multiple of _TOPK_UNIT, summing to topk."""
    units = topk // _TOPK_UNIT
    base, rem = divmod(units, S)
    sizes = [(base + (1 if i < rem else 0)) * _TOPK_UNIT for i in range(S)]
    return [s for s in sizes if s > 0]


def run(inputs: dict):
    q = inputs["q"]
    kv = inputs["kv"]
    indices = inputs["indices"]
    sm_scale = inputs["sm_scale"]
    d_v = inputs["d_v"]

    M = q.shape[0]
    S = _split_factor(M)
    if S <= 1:
        return flash_mla_sparse_fwd(q, kv, indices, sm_scale, d_v)

    # Split the topk axis into S chunks on 128-boundaries (legal topk each).
    sizes = _chunk_sizes(indices.shape[2], S)
    S = len(sizes)
    idx_chunks = [c.contiguous() for c in torch.split(indices, sizes, dim=2)]

    cur = torch.cuda.current_stream(q.device)
    streams = _get_streams(S, q.device)
    outs: list[torch.Tensor] = [None] * S      # type: ignore[list-item]
    lses: list[torch.Tensor] = [None] * S      # type: ignore[list-item]

    for st in streams:
        st.wait_stream(cur)                     # each split waits for inputs
    for i, st in enumerate(streams):
        with torch.cuda.stream(st):
            o, _mx, lse = flash_mla_sparse_fwd(q, kv, idx_chunks[i], sm_scale, d_v)
            outs[i] = o
            lses[i] = lse
    for st in streams:
        cur.wait_stream(st)                     # merge waits for all splits

    # Exact flash-decoding merge (base-2 lse, max-subtracted for stability), FP32.
    #   out = sum_i out_i * 2^(lse_i - lse),  lse = m + log2(sum_i 2^(lse_i - m))
    O = torch.stack([o.float() for o in outs], 0)        # [S, M, H, d_v]
    L = torch.stack([l.float() for l in lses], 0)        # [S, M, H]
    m = L.amax(0)                                        # [M, H]
    w = torch.exp2(L - m)                                # [S, M, H]
    w = w / w.sum(0)                                     # normalize over splits
    out = (O * w.unsqueeze(-1)).sum(0)                   # [M, H, d_v]
    return out.to(torch.bfloat16)
