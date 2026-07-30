"""CPU model of DeepGEMM's SM100 GEMM layout heuristic (decode o_proj r2).

Faithful Python transcription of ``SM100ArchSpec`` in DeepGEMM
``csrc/jit_kernels/heuristics/sm100.hpp`` (worktree
``worktrees/o-proj-decode/deepgemm`` @ 257d714, matching installed deep_gemm
0.1.4).  Only the ``GemmType::Normal`` path is modelled -- that is the decode
``o_proj`` call (``deep_gemm.fp8_gemm_nt``).

Why this exists
---------------
Round 1 established that the decode ``o_proj`` candidate is stock
``fp8_gemm_nt`` with ``compiled_dims="nk"``.  Decoding the r1 evidence's mangled
kernel symbol shows the layout DeepGEMM actually picks at ``num_sms=148``::

    BLOCK_M=16 BLOCK_N=128 stages=12 cluster=2 swap_ab=1  ->  48 tiles (M=16)
                                                              96 tiles (M=32)

``ceil_div(N=6144, BLOCK_N=128) = 48`` tiles is *less than a third* of the 148
SMs on a B200, and at M=32 the second ``BLOCK_M`` row re-reads the whole 100.7 MB
weight matrix.  DeepGEMM lands there because ``compare()`` ranks "doing multicast
is better" (cluster size) above tile count, and a 2-CTA cluster is only legal
when ``num_sms`` is even.

This model exists so the r2 candidate layout is derived and regression-tested
**on CPU**, before spending a GPU lease -- and so the claim "an odd ``num_sms``
selects a different, better-shaped kernel" is checked against the real heuristic
rather than asserted.

The model's predictions are cross-checked against device reality by
``o_proj_r2_gpu_contract.py``, which decodes the mangled symbol of the captured
CUDA-graph GEMM node and asserts it equals ``select_layout(...)``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional

SMEM_CAPACITY = 232448  # SM100ArchSpec::smem_capacity
NUM_MAX_STAGES = 32  # kNumMaxStages
LAYOUT_AD_M = 128  # layout_ad_m
UMMA_STEP_N = 16  # umma_step_n
NUM_UTCCP_ALIGNED_ELEMS = 128


def ceil_div(a: int, b: int) -> int:
    return -(-a // b)


def align(a: int, b: int) -> int:
    return ceil_div(a, b) * b


@dataclass(frozen=True)
class Layout:
    swap_ab: bool
    block_m: int
    block_n: int
    block_k: int
    cluster_m: int
    cluster_n: int

    @property
    def cluster_size(self) -> int:
        return self.cluster_m * self.cluster_n


@dataclass(frozen=True)
class StorageConfig:
    load_block_m: int
    load_block_n: int
    store_block_m: int
    store_block_n: int
    swizzle_a_mode: int
    swizzle_b_mode: int
    swizzle_cd_mode: int


@dataclass(frozen=True)
class Selected:
    layout: Layout
    num_stages: int
    smem_size: int
    num_blocks: int
    num_waves: int
    last_wave_util: int
    num_sms: int
    storage: StorageConfig

    def describe(self) -> str:
        return (
            f"bm={self.layout.block_m} bn={self.layout.block_n} "
            f"bk={self.layout.block_k} stages={self.num_stages} "
            f"cluster={self.layout.cluster_size} swap_ab={int(self.layout.swap_ab)} "
            f"tiles={self.num_blocks} waves={self.num_waves} "
            f"num_sms={self.num_sms} smem={self.smem_size}"
        )


def get_swizzle_mode(block_size_bytes_dim: int, elem_size: int) -> int:
    """DeepGEMM ``get_swizzle_mode``: largest of 128/64/32 B that divides the row."""
    n_bytes = block_size_bytes_dim * elem_size
    for mode in (128, 64, 32):
        if n_bytes % mode == 0:
            return mode
    return 0


def _sf_aligned_block_sizes(block_m: int, block_n: int, mma_kind: str):
    if mma_kind == "BF16":
        return 0, 0
    # MXFP8FP4 (the FP8 1D1D path used by o_proj)
    return align(block_m, NUM_UTCCP_ALIGNED_ELEMS), align(block_n, NUM_UTCCP_ALIGNED_ELEMS)


def get_storage_config(layout: Layout, *, a_elem: int, b_elem: int, cd_elem: int,
                       major_a: str, major_b: str) -> StorageConfig:
    load_block_m = layout.block_m // layout.cluster_n
    load_block_n = layout.block_n // layout.cluster_m
    store_block_m = UMMA_STEP_N if layout.swap_ab else min(LAYOUT_AD_M, layout.block_m)
    store_block_n = layout.block_n

    swizzle_a = get_swizzle_mode(
        layout.block_k if major_a == "K" else load_block_m, a_elem
    )
    swizzle_b = get_swizzle_mode(
        layout.block_k if major_b == "K" else load_block_n, b_elem
    )
    swizzle_cd = get_swizzle_mode(store_block_n, cd_elem)
    return StorageConfig(
        load_block_m, load_block_n, store_block_m, store_block_n,
        swizzle_a, swizzle_b, swizzle_cd,
    )


def get_pipeline_config(layout: Layout, storage: StorageConfig, *,
                        a_elem: int, b_elem: int, cd_elem: int, mma_kind: str):
    if layout.swap_ab:
        smem_cd = storage.store_block_m * storage.store_block_n * cd_elem * 2
    else:
        smem_cd = storage.store_block_m * storage.swizzle_cd_mode * 2

    smem_barriers = NUM_MAX_STAGES * 8 * 3 + 2 * 8 * 2 + 8
    smem_tmem_ptr = 4

    smem_a_per_stage = storage.load_block_m * layout.block_k * a_elem
    smem_b_per_stage = storage.load_block_n * layout.block_k * b_elem

    sf_block_m, sf_block_n = _sf_aligned_block_sizes(layout.block_m, layout.block_n, mma_kind)
    smem_sfa_per_stage = sf_block_m * 4
    smem_sfb_per_stage = sf_block_n * 4

    smem_extra = smem_cd + smem_barriers + smem_tmem_ptr
    smem_per_stage = (
        smem_a_per_stage + smem_b_per_stage + smem_sfa_per_stage + smem_sfb_per_stage
    )
    num_stages = min((SMEM_CAPACITY - smem_extra) // smem_per_stage, NUM_MAX_STAGES)
    return smem_extra + num_stages * smem_per_stage, num_stages


def get_layout_candidates(*, m: int, n: int, num_sms: int, a_elem: int, b_elem: int,
                          major_a: str, major_b: str, mma_kind: str,
                          block_m_multiple_of: int = 1,
                          block_n_multiple_of: int = 1,
                          k: int = 16384,
                          a_is_packed_fp4: bool = False,
                          b_is_packed_fp4: bool = False) -> List[Layout]:
    block_k = 128 // a_elem
    candidates: List[Layout] = []

    for swap_ab in (0, 1):
        if swap_ab:
            step = math.lcm(16, block_m_multiple_of)
            block_m_candidates = list(range(step, 256 + 1, step))
            block_n_candidates = [128]
        else:
            if m <= 32:
                block_m_candidates = [32]
            elif m <= 64:
                block_m_candidates = [64]
            else:
                block_m_candidates = [128]
            block_n_candidates = []
            if 16 % block_n_multiple_of == 0:
                block_n_candidates.append(16)
            step = math.lcm(32, block_n_multiple_of)
            end = 128 if k <= 256 else 256
            block_n_candidates.extend(range(step, end + 1, step))

        for cluster_m in (1, 2):
            if swap_ab == 1 and cluster_m > 1:
                continue
            for cluster_n in (1, 2):
                if cluster_m * cluster_n > 2:
                    continue
                if swap_ab == 0 and cluster_n > 1:
                    continue
                if num_sms % (cluster_m * cluster_n) != 0:
                    continue

                for block_m in block_m_candidates:
                    swizzle_a_req = 128 if a_is_packed_fp4 else 64
                    load_block_m_req = swizzle_a_req if major_a == "MN" else 8
                    if (block_m // cluster_n) % load_block_m_req != 0:
                        continue
                    if ceil_div(m, block_m) % cluster_m != 0:
                        continue

                    for block_n in block_n_candidates:
                        swizzle_b_req = 128 if b_is_packed_fp4 else 64
                        load_block_n_req = swizzle_b_req if major_b == "MN" else 8
                        if (block_n // cluster_m) % load_block_n_req != 0:
                            continue
                        if ceil_div(n, block_n) % cluster_n != 0:
                            continue
                        if swap_ab and block_n != LAYOUT_AD_M:
                            continue

                        sf_block_m, sf_block_n = _sf_aligned_block_sizes(
                            block_m, block_n, mma_kind
                        )
                        tmem_sf_cols = (
                            sf_block_m // 32 + sf_block_n // 32
                            if mma_kind == "MXFP8FP4"
                            else 0
                        )
                        umma_n = block_m if swap_ab else block_n
                        if 2 * umma_n + tmem_sf_cols > 512:
                            continue

                        layout = Layout(bool(swap_ab), block_m, block_n, block_k,
                                        cluster_m, cluster_n)

                        if major_a == "K" or major_b == "K":
                            storage = get_storage_config(
                                layout, a_elem=a_elem, b_elem=b_elem, cd_elem=2,
                                major_a=major_a, major_b=major_b,
                            )
                            if storage.swizzle_a_mode != 128 or storage.swizzle_b_mode != 128:
                                continue

                        candidates.append(layout)

    if not candidates:
        raise AssertionError("no layout candidates (DG_HOST_ASSERT)")
    return candidates


def _compare_key(layout: Layout, num_blocks: int, num_waves: int, last_wave_util: int):
    """Total order equivalent to ``SM100ArchSpec::compare`` (a < b == a better)."""
    # Rule 1 is not a plain key (it only fires when exactly one side is 1 wave),
    # but for a fixed num_sms it is equivalent to ranking `num_waves == 1` first,
    # which the (num_waves != 1, num_waves, ...) prefix below reproduces.
    return (
        0 if num_waves == 1 else 1,
        -layout.cluster_size,
        num_waves,
        -last_wave_util,
        layout.block_m + layout.block_n,
        layout.block_m * layout.block_n,
    )


class NumSmsNotAllowed(ValueError):
    """``num_sms`` violates DeepGEMM's ``GemmDesc::check_validity`` contract."""


def validate_num_sms(num_sms: int, device_sm_count: int = 148) -> None:
    """Reject a ``num_sms`` DeepGEMM would refuse at the descriptor level.

    Discovered on device, not from the layout heuristic: ``GemmDesc``
    unconditionally asserts ``num_sms % 2 == 0``
    (``csrc/jit_kernels/heuristics/config.hpp:51``) *before* any layout is
    enumerated, and ``DeviceRuntime::set_num_sms`` asserts
    ``0 <= num_sms <= multiProcessorCount`` (``csrc/jit/device_runtime.hpp:104``).

    This matters for more than input hygiene: because every legal ``num_sms`` is
    even, the ``num_sms % (cluster_m * cluster_n) != 0`` rejection in the layout
    heuristic can *never* be used to disqualify a 2-CTA cluster.  See
    ``reachable_layouts`` for what that leaves.
    """
    if num_sms % 2 != 0:
        raise NumSmsNotAllowed(
            f"num_sms={num_sms} is odd; DeepGEMM GemmDesc::check_validity asserts "
            "num_sms % 2 == 0"
        )
    if not 0 < num_sms <= device_sm_count:
        raise NumSmsNotAllowed(
            f"num_sms={num_sms} outside (0, {device_sm_count}]; "
            "DeviceRuntime::set_num_sms asserts num_sms <= multiProcessorCount"
        )


def select_layout(*, m: int, n: int, k: int, num_sms: int,
                  a_elem: int = 1, b_elem: int = 1, cd_elem: int = 2,
                  major_a: str = "K", major_b: str = "K",
                  mma_kind: str = "MXFP8FP4",
                  block_m_multiple_of: int = 1,
                  block_n_multiple_of: int = 1) -> Selected:
    """Return the layout DeepGEMM's SM100 heuristic picks for a Normal GEMM."""
    candidates = get_layout_candidates(
        m=m, n=n, k=k, num_sms=num_sms, a_elem=a_elem, b_elem=b_elem,
        major_a=major_a, major_b=major_b, mma_kind=mma_kind,
        block_m_multiple_of=block_m_multiple_of,
        block_n_multiple_of=block_n_multiple_of,
    )

    best: Optional[Selected] = None
    best_key = None
    for layout in candidates:
        num_blocks = ceil_div(m, layout.block_m) * ceil_div(n, layout.block_n)
        num_waves = ceil_div(num_blocks, num_sms)
        num_last = num_blocks % num_sms
        last_wave_util = num_sms if num_last == 0 else num_last
        key = _compare_key(layout, num_blocks, num_waves, last_wave_util)
        if best_key is None or key < best_key:
            storage = get_storage_config(
                layout, a_elem=a_elem, b_elem=b_elem, cd_elem=cd_elem,
                major_a=major_a, major_b=major_b,
            )
            smem_size, num_stages = get_pipeline_config(
                layout, storage, a_elem=a_elem, b_elem=b_elem, cd_elem=cd_elem,
                mma_kind=mma_kind,
            )
            best_key = key
            best = Selected(layout, num_stages, smem_size, num_blocks, num_waves,
                            last_wave_util, num_sms, storage)
    assert best is not None
    return best


# --- decode o_proj shape shortcuts -----------------------------------------

O_PROJ_N = 6144
O_PROJ_K = 16384
O_PROJ_WEIGHT_BYTES = O_PROJ_N * O_PROJ_K  # fp8 e4m3, 1 byte/elem


def o_proj_layout(m: int, num_sms: int, *, enforce_validity: bool = False) -> Selected:
    """Layout for the decode o_proj shape.

    ``enforce_validity=True`` additionally applies DeepGEMM's descriptor-level
    ``num_sms`` contract, i.e. answers "what would the device actually run",
    rather than "what would the layout comparator prefer".
    """
    if enforce_validity:
        validate_num_sms(num_sms)
    return select_layout(m=m, n=O_PROJ_N, k=O_PROJ_K, num_sms=num_sms)


def reachable_layouts(m: int, device_sm_count: int = 148) -> dict[int, Selected]:
    """Every layout reachable for decode o_proj via ``deep_gemm.set_num_sms``.

    Enumerates only the *legal* (even, in-range) values, so this is the true
    search space of the "schedule" lever available without changing DeepGEMM.
    """
    out: dict[int, Selected] = {}
    for num_sms in range(2, device_sm_count + 1, 2):
        out[num_sms] = o_proj_layout(m, num_sms, enforce_validity=True)
    return out


def distinct_reachable_layouts(m: int, device_sm_count: int = 148) -> dict:
    """Reachable layouts collapsed to distinct (bm, bn, stages, cluster, swap_ab).

    Maps each distinct layout to the sorted list of ``num_sms`` values that
    select it, and the resulting tile count and weight-sweep count.
    """
    grouped: dict[tuple, dict] = {}
    for num_sms, sel in reachable_layouts(m, device_sm_count).items():
        key = (
            sel.layout.block_m,
            sel.layout.block_n,
            sel.num_stages,
            sel.layout.cluster_size,
            sel.layout.swap_ab,
        )
        entry = grouped.setdefault(
            key,
            {
                "block_m": key[0],
                "block_n": key[1],
                "num_stages": key[2],
                "cluster_size": key[3],
                "swap_ab": key[4],
                "tiles": sel.num_blocks,
                "weight_sweeps": weight_sweeps(sel, m),
                "num_sms_values": [],
            },
        )
        entry["num_sms_values"].append(num_sms)
    return grouped


def weight_sweeps(sel: Selected, m: int) -> int:
    """How many times the whole [N,K] weight matrix is fetched by the grid.

    Every tile loads its own ``BLOCK_N x K`` weight slice, so the N direction is
    covered exactly once per ``BLOCK_M`` row of tiles.
    """
    return ceil_div(m, sel.layout.block_m)


# --- reading the layout back off a real device kernel -----------------------

# ``sm100_fp8_fp4_gemm_1d1d_impl`` takes its whole configuration as non-type
# template parameters, so the Itanium-mangled symbol of a captured CUDA-graph
# GEMM node states the layout the device actually ran.  In mangling order the
# ``Lj<n>E`` (unsigned) literals are:
_SYMBOL_UINT_FIELDS = (
    "gran_k_a",
    "gran_k_b",
    "k_alignment",
    "shape_m",  # 0 unless 'm' in compiled_dims
    "shape_n",  # 0 unless 'n' in compiled_dims
    "shape_k",  # 0 unless 'k' in compiled_dims
    "block_m",
    "block_n",
    "block_k",
    "num_groups",
    "swizzle_a_mode",
    "swizzle_b_mode",
    "swizzle_cd_mode",
    "num_stages",
    "num_non_epilogue_threads",
    "num_epilogue_threads",
    "num_multicast",
    "num_sms",
)
# ...and the ``Lb<0|1>E`` (bool) literals, interleaved after num_multicast:
_SYMBOL_BOOL_FIELDS = (
    "is_multicast_on_a",
    "swap_ab",
    "ensure_zero_padding",
    "with_accumulation",
)

_SM100_GEMM_SYMBOL_MARK = "sm100_fp8_fp4_gemm_1d1d_impl"


def decode_sm100_gemm_symbol(symbol: str) -> dict:
    """Decode a mangled ``sm100_fp8_fp4_gemm_1d1d_impl`` symbol into its config.

    Raises ``ValueError`` if the symbol is not that kernel or does not carry the
    expected number of literals -- a decoder that silently returned partial
    fields would let a layout regression pass a contract unnoticed.
    """
    import re

    if _SM100_GEMM_SYMBOL_MARK not in symbol:
        raise ValueError(f"not an SM100 fp8 1d1d GEMM symbol: {symbol[:120]}")
    uints = [int(v) for v in re.findall(r"Lj(\d+)E", symbol)]
    bools = [v == "1" for v in re.findall(r"Lb([01])E", symbol)]
    if len(uints) < len(_SYMBOL_UINT_FIELDS):
        raise ValueError(
            f"expected >= {len(_SYMBOL_UINT_FIELDS)} unsigned template literals, "
            f"got {len(uints)} in {symbol[:160]}"
        )
    if len(bools) < len(_SYMBOL_BOOL_FIELDS):
        raise ValueError(
            f"expected >= {len(_SYMBOL_BOOL_FIELDS)} bool template literals, "
            f"got {len(bools)} in {symbol[:160]}"
        )
    decoded = dict(zip(_SYMBOL_UINT_FIELDS, uints))
    decoded.update(zip(_SYMBOL_BOOL_FIELDS, bools))
    decoded["cluster_size"] = decoded["num_multicast"]
    return decoded


def layout_matches_symbol(sel: Selected, decoded: dict) -> list[str]:
    """Return the mismatches between a predicted layout and a decoded symbol."""
    expected = {
        "block_m": sel.layout.block_m,
        "block_n": sel.layout.block_n,
        "block_k": sel.layout.block_k,
        "num_stages": sel.num_stages,
        "cluster_size": sel.layout.cluster_size,
        "swap_ab": sel.layout.swap_ab,
        "num_sms": sel.num_sms,
    }
    return [
        f"{field}: predicted {want!r} != device {decoded.get(field)!r}"
        for field, want in expected.items()
        if decoded.get(field) != want
    ]


if __name__ == "__main__":  # pragma: no cover - manual inspection aid
    print(f"{'num_sms':>8} {'M':>3}  layout")
    for num_sms in (148, 147, 97, 96, 95, 48):
        for m in (16, 32):
            sel = o_proj_layout(m, num_sms)
            print(
                f"{num_sms:>8} {m:>3}  {sel.describe()}  "
                f"weight_sweeps={weight_sweeps(sel, m)}"
            )
