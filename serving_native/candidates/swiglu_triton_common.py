"""Shared explicit Task-25 Triton candidate binding."""

from __future__ import annotations

from pathlib import Path

from sglang.srt.layers.glm52_opt import swiglu_quant


ARTIFACT_PATHS = (str(Path(swiglu_quant.__file__).resolve()),)
DECLARED_FALLBACK = False


def run_variant(inputs, runtime, variant: str):
    return runtime.candidate_swiglu(inputs, variant=variant)
