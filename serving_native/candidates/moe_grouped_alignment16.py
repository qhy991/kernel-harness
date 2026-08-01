"""Probe a scoped BM16-compatible DeepGEMM alignment on grouped MoE leaves."""

from __future__ import annotations


def run(inputs, runtime):
    if runtime.workload.family != "moe_grouped_masked":
        raise RuntimeError("alignment16 candidate supports grouped masked MoE only")

    import deep_gemm

    stock_alignment = deep_gemm.get_mk_alignment_for_contiguous_layout()
    if stock_alignment != 128:
        raise RuntimeError(
            "alignment16 probe requires an uncontaminated stock alignment of 128; "
            f"found {stock_alignment}"
        )
    deep_gemm.set_mk_alignment_for_contiguous_layout(16)
    try:
        return runtime.reference(inputs)
    finally:
        # Paired R/C,C/R timing is meaningful only if the following reference
        # call sees the exact stock selector again.
        deep_gemm.set_mk_alignment_for_contiguous_layout(stock_alignment)
