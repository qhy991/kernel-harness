"""Strict DeepGEMM kernel-identity parsing shared by Task 27 oracles."""

from __future__ import annotations

import re
from typing import Any

MANGLED_PREFIX = (
    "_ZN9deep_gemm28sm100_fp8_fp4_gemm_1d1d_implI"
    "LN4cute4UMMA5MajorE0ELS3_0ELj128ELj128ELj128ELj"
)
MANGLED_SUFFIX = (
    "ELj16ELj128ELj128ELj1ELj128ELj128ELj128ELj12"
    "ELj128ELj128ELj2ELb1ELj148ELb1ELb1ELNS_8GemmTypeE0"
    "ELb0EN7cutlass12float_e4m3_tES6_NS5_10bfloat16_tE"
    "NS_8epilogue9transform16EpilogueIdentityEEEvPijjj"
    "14CUtensorMap_stSC_SC_SC_SC_"
)
DEMANGLED_PREFIX = (
    "void deep_gemm::sm100_fp8_fp4_gemm_1d1d_impl<"
    "(cute::UMMA::Major)0, (cute::UMMA::Major)0, "
    "128u, 128u, 128u, "
)
DEMANGLED_SUFFIX = (
    "u, 16u, 128u, 128u, 1u, 128u, 128u, 128u, 12u, "
    "128u, 128u, 2u, true, 148u, true, true, "
    "(deep_gemm::GemmType)0, false, cutlass::float_e4m3_t, "
    "cutlass::float_e4m3_t, cutlass::bfloat16_t, "
    "deep_gemm::epilogue::transform::EpilogueIdentity>"
    "(int*, unsigned int, unsigned int, unsigned int, "
    "CUtensorMap_st, CUtensorMap_st, CUtensorMap_st, "
    "CUtensorMap_st, CUtensorMap_st)"
)

_INTEGER = r"(?:0|[1-9][0-9]*)"
_PATTERNS = (
    (
        "cuda_driver_mangled",
        re.compile(
            re.escape(MANGLED_PREFIX)
            + rf"(?P<m>{_INTEGER})ELj"
            + rf"(?P<n>{_INTEGER})ELj"
            + rf"(?P<k>{_INTEGER})"
            + re.escape(MANGLED_SUFFIX)
        ),
    ),
    (
        "torch_profiler_demangled",
        re.compile(
            re.escape(DEMANGLED_PREFIX)
            + rf"(?P<m>{_INTEGER})u, "
            + rf"(?P<n>{_INTEGER})u, "
            + rf"(?P<k>{_INTEGER})"
            + re.escape(DEMANGLED_SUFFIX)
        ),
    ),
)


def parse_deep_gemm_kernel(name: str) -> dict[str, Any] | None:
    """Parse only the two verbatim signatures emitted by the audited stack."""
    for representation, pattern in _PATTERNS:
        match = pattern.fullmatch(name)
        if match is None:
            continue
        dimensions = tuple(int(match.group(field)) for field in ("m", "n", "k"))
        normalized = name
        for field, placeholder in reversed(
            (
                ("m", "<COMPILED_M>"),
                ("n", "<COMPILED_N>"),
                ("k", "<COMPILED_K>"),
            )
        ):
            start, end = match.span(field)
            normalized = normalized[:start] + placeholder + normalized[end:]
        return {
            "compiled_dims": dimensions,
            "representation": representation,
            "normalized_identity": normalized,
        }
    return None
