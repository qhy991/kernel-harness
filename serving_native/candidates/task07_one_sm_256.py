"""Task-07 CUTLASS/CuTe one-SM 256x{16,32}x128 feasibility tile."""

from __future__ import annotations

from pathlib import Path

from serving_native.candidates import task07_contract
from serving_native.candidates.task07_deep_gemm import (
    artifact_paths,
    load_task07_deep_gemm,
)


CANDIDATE_IDENTITY = (
    "Task07 CUTLASS-4.2.1 one-SM swap-AB tile 256x{M}x128"
)
DECLARED_FALLBACK = False
ARTIFACT_PATHS = (
    *artifact_paths(),
    str(Path(task07_contract.__file__).resolve()),
)
_DEEP_GEMM = load_task07_deep_gemm()


def _launch(packed_a, packed_b, output) -> None:
    _DEEP_GEMM.fp8_gemm_nt_task07_one_sm(
        packed_a,
        packed_b,
        output,
        256,
    )


def run(inputs, runtime):
    task07_contract.hot_boundary(runtime)
    return runtime.run_shared_down(inputs, _launch)
