"""Task-07 bounded DeepGEMM per-call fixed-N/K control."""

from __future__ import annotations

from pathlib import Path

import deep_gemm

from serving_native.candidates.task07_contract import hot_boundary


CANDIDATE_IDENTITY = "Task07 stock DeepGEMM with per-call compiled_dims='nk'"
DECLARED_FALLBACK = False
ARTIFACT_PATHS = (
    str(Path(deep_gemm.__file__).resolve()),
    str((Path(deep_gemm.__file__).resolve().parent / "_C.so").resolve()),
)


def _launch(packed_a, packed_b, output) -> None:
    deep_gemm.fp8_gemm_nt(
        packed_a,
        packed_b,
        output,
        compiled_dims="nk",
    )


def run(inputs, runtime):
    hot_boundary(runtime)
    return runtime.run_shared_down(inputs, _launch)
