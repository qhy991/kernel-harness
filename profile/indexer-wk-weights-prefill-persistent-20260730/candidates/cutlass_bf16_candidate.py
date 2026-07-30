"""Task-13 CUTLASS 4.2.1 BF16 persistent skinny-N candidate."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
from typing import Any

import torch
from sglang.srt.utils.custom_op import register_custom_op

_MANIFEST_PATH = Path(os.environ["TASK13_CUTLASS_MANIFEST"]).expanduser().resolve()
_MANIFEST = json.loads(_MANIFEST_PATH.read_text())
_SHARED_OBJECT = Path(_MANIFEST["shared_object"]).resolve()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


if _MANIFEST.get("schema") != "glm52-task13-cutlass-build-v1":
    raise RuntimeError("Task-13 candidate received an incompatible manifest")
if _sha256(_SHARED_OBJECT) != _MANIFEST["shared_object_sha256"]:
    raise RuntimeError("Task-13 CUTLASS binary does not match its manifest")
for _source, _expected_sha in _MANIFEST["sources"].items():
    if _sha256(Path(_source)) != _expected_sha:
        raise RuntimeError(f"Task-13 CUTLASS source drift: {_source}")

_SPEC = importlib.util.spec_from_file_location(_MANIFEST["module_name"], _SHARED_OBJECT)
if _SPEC is None or _SPEC.loader is None:
    raise RuntimeError("cannot import Task-13 CUTLASS extension")
_EXTENSION = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_EXTENSION)

CANDIDATE_IDENTITY = (
    f"task13-cutlass-{_MANIFEST['variant']}-"
    f"{_MANIFEST['shared_object_sha256'][:12]}"
)
IDENTITY_CONTROL = False
DECLARED_FALLBACK = False
ARTIFACT_PATHS = (
    _MANIFEST_PATH,
    _SHARED_OBJECT,
    *(Path(path) for path in _MANIFEST["sources"]),
)

_TARGET_M = 4096
_TARGET_N = 160
_TARGET_K = 6144
_EXTENSION_HITS = 0


def _assert_target_abi(
    activation: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor | None = None,
) -> None:
    expected = (
        activation.is_cuda
        and activation.dtype == torch.bfloat16
        and tuple(activation.shape) == (_TARGET_M, _TARGET_K)
        and tuple(activation.stride()) == (_TARGET_K, 1)
        and weight.is_cuda
        and weight.device == activation.device
        and weight.dtype == torch.bfloat16
        and tuple(weight.shape) == (_TARGET_N, _TARGET_K)
        and tuple(weight.stride()) == (_TARGET_K, 1)
    )
    if out is not None:
        expected = (
            expected
            and out.is_cuda
            and out.device == activation.device
            and out.dtype == torch.bfloat16
            and tuple(out.shape) == (_TARGET_M, _TARGET_N)
            and tuple(out.stride()) == (_TARGET_N, 1)
        )
    if not expected:
        raise RuntimeError("candidate reached outside exact Task-13 BF16 M4096 ABI")


@register_custom_op(mutates_args=["out"])
def task13_cutlass_bf16_nt(
    activation: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
) -> None:
    global _EXTENSION_HITS
    _assert_target_abi(activation, weight, out)
    _EXTENSION.run(activation, weight, out)
    _EXTENSION_HITS += 1


def matmul(activation: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    _assert_target_abi(activation, weight)
    out = torch.empty(
        (_TARGET_M, _TARGET_N),
        dtype=torch.bfloat16,
        device=activation.device,
    )
    task13_cutlass_bf16_nt(activation, weight, out)
    return out


def inspect(activation: torch.Tensor, weight: torch.Tensor) -> dict[str, Any]:
    _assert_target_abi(activation, weight)
    out = torch.empty(
        (_TARGET_M, _TARGET_N),
        dtype=torch.bfloat16,
        device=activation.device,
    )
    names = (
        "caller_m",
        "caller_n",
        "caller_k",
        "weight_first",
        "problem_m",
        "problem_n",
        "tile_m",
        "tile_n",
        "tile_k",
        "cluster_x",
        "cluster_y",
        "cluster_z",
        "grid_x",
        "grid_y",
        "grid_z",
        "block_x",
        "block_y",
        "block_z",
        "dynamic_shared_memory_bytes",
        "mainloop_stages",
        "workspace_bytes",
        "max_active_blocks_per_sm",
        "mma_cta_group",
        "dynamic_persistent_scheduler",
    )
    values = list(_EXTENSION.inspect(activation, weight, out))
    if len(values) != len(names):
        raise RuntimeError("Task-13 CUTLASS inspect ABI drift")
    return dict(zip(names, values, strict=True))


def extension_hits() -> int:
    return _EXTENSION_HITS


def run(inputs: dict[str, Any], runtime: Any) -> Any:
    family = runtime.workload.family
    if family == "bf16_linear":
        return matmul(inputs["x"], inputs["weight"])
    if family == "indexer_fused_prepare_store":
        return runtime.indexer_fused_prepare_store(inputs, wk_backend=matmul)
    raise RuntimeError("Task-13 candidate is unreachable outside its two exact workloads")
