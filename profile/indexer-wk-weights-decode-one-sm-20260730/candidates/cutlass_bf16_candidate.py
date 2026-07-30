"""Task-11 CUTLASS 4.2.1 BF16 one-SM candidate."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
from typing import Any

import torch
from sglang.srt.utils.custom_op import register_custom_op

_MANIFEST_PATH = Path(os.environ["TASK11_CUTLASS_MANIFEST"]).expanduser().resolve()
_MANIFEST = json.loads(_MANIFEST_PATH.read_text())
_SHARED_OBJECT = Path(_MANIFEST["shared_object"]).resolve()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


if _sha256(_SHARED_OBJECT) != _MANIFEST["shared_object_sha256"]:
    raise RuntimeError("Task-11 CUTLASS binary does not match its manifest")
for _source, _expected_sha in _MANIFEST["sources"].items():
    if _sha256(Path(_source)) != _expected_sha:
        raise RuntimeError(f"Task-11 CUTLASS source drift: {_source}")

_SPEC = importlib.util.spec_from_file_location(_MANIFEST["module_name"], _SHARED_OBJECT)
if _SPEC is None or _SPEC.loader is None:
    raise RuntimeError("cannot import Task-11 CUTLASS extension")
_EXTENSION = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_EXTENSION)

CANDIDATE_IDENTITY = (
    f"task11-cutlass-{_MANIFEST['variant']}-{_MANIFEST['shared_object_sha256'][:12]}"
)
IDENTITY_CONTROL = False
DECLARED_FALLBACK = False
ARTIFACT_PATHS = (
    _MANIFEST_PATH,
    _SHARED_OBJECT,
    *(Path(path) for path in _MANIFEST["sources"]),
)

_TARGET_M = int(_MANIFEST["bucket_m"])
_TARGET_N = 160
_TARGET_K = 6144
_EXTENSION_HITS = 0


def _assert_target_abi(
    activation: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
) -> None:
    expected = (
        activation.dtype == torch.bfloat16
        and tuple(activation.shape) == (_TARGET_M, _TARGET_K)
        and tuple(activation.stride()) == (_TARGET_K, 1)
        and weight.dtype == torch.bfloat16
        and tuple(weight.shape) == (_TARGET_N, _TARGET_K)
        and tuple(weight.stride()) == (_TARGET_K, 1)
        and out.dtype == torch.bfloat16
        and tuple(out.shape) == (_TARGET_M, _TARGET_N)
        and tuple(out.stride()) == (_TARGET_N, 1)
    )
    if not expected:
        raise RuntimeError(
            "candidate reached outside the exact Task-11 BF16 M bucket ABI"
        )


@register_custom_op(mutates_args=["out"])
def task11_cutlass_bf16_bf16_bf16_nt(
    activation: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
) -> None:
    global _EXTENSION_HITS
    _assert_target_abi(activation, weight, out)
    _EXTENSION.run(weight, activation, out)
    _EXTENSION_HITS += 1


def linear_into(
    activation: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    _assert_target_abi(activation, weight, out)
    task11_cutlass_bf16_bf16_bf16_nt(activation, weight, out)
    return out


def inspect(inputs: dict[str, Any]) -> list[int]:
    _assert_target_abi(inputs["x"], inputs["weight"], inputs["out"])
    return list(_EXTENSION.inspect(inputs["weight"], inputs["x"], inputs["out"]))


def extension_hits() -> int:
    return _EXTENSION_HITS


def run(inputs: dict[str, Any], runtime: Any) -> torch.Tensor:
    expected_name = f"indexer_wk_weights_decode_m{_TARGET_M}"
    workload = runtime.workload
    if (
        workload.name != expected_name
        or workload.family != "bf16_linear"
        or workload.phase != "decode"
        or workload.world_size != 1
        or getattr(runtime, "world_size", 1) != 1
        or workload.params
        != {
            "m": _TARGET_M,
            "n": _TARGET_N,
            "k": _TARGET_K,
        }
        or "UnquantizedLinearMethod.apply" not in workload.source_symbol
    ):
        raise RuntimeError(
            "Task-11 candidate is unreachable from non-Indexer or C4 routes"
        )
    if "out" not in inputs:
        raise RuntimeError("Task-11 candidate requires caller-owned output")
    return linear_into(inputs["x"], inputs["weight"], inputs["out"])
