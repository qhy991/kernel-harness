#!/usr/bin/env python3
"""Validate the exact GLM-5.2 FlashMLA-KV serving-native workloads."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from serving_native.runner import (
    Runtime,
    TaskResult,
    _candidate_result,
    _clone_observed,
    _compare,
    _load_candidate,
)
from serving_native.workloads import get_workload


TASKS = ("dsa_flashmla_kv_decode_m16", "dsa_flashmla_kv_decode_m32")


def _tensor_abi(tensor: torch.Tensor) -> dict[str, Any]:
    return {
        "device": str(tensor.device),
        "dtype": str(tensor.dtype),
        "shape": list(tensor.shape),
        "stride": list(tensor.stride()),
        "contiguous": tensor.is_contiguous(),
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _assert_abi(runtime: Runtime, inputs: dict[str, Any], result: TaskResult) -> dict:
    p = runtime.workload.params
    batch = p["batch"]
    pages = batch * p["context"] // p["page_size"] + 1
    out = result.observed

    expected = {
        "query": (torch.bfloat16, (batch, 1, 64, 576)),
        "kv_cache": (torch.uint8, (pages, 64, 1, 656)),
        "indices": (torch.int32, (batch, 1, 2048)),
        "page_table_1": (torch.int32, (batch, 2048)),
        "cache_seqlens": (torch.int32, (batch,)),
        "tile_scheduler_metadata": (
            torch.int32,
            (torch.cuda.get_device_properties(runtime.device).multi_processor_count, 8),
        ),
        "num_splits": (torch.int32, (batch + 1,)),
    }
    for name, (dtype, shape) in expected.items():
        tensor = inputs[name]
        assert tensor.dtype == dtype, (name, tensor.dtype, dtype)
        assert tuple(tensor.shape) == shape, (name, tuple(tensor.shape), shape)
        assert tensor.is_contiguous(), f"{name} must be contiguous"
    assert inputs["head_dim_v"] == 512
    assert inputs["softmax_scale"] == 0.0625
    assert out.dtype == torch.bfloat16 and tuple(out.shape) == (batch, 1, 64, 512)
    assert torch.isfinite(out).all()
    assert inputs["page_table_1"].data_ptr() == inputs["indices"].data_ptr()
    assert int(inputs["indices"].min().item()) >= p["page_size"]
    assert int(inputs["indices"].max().item()) < pages * p["page_size"]

    split_values = [int(value) for value in inputs["num_splits"].cpu().tolist()]
    split_deltas = [right - left for left, right in zip(split_values, split_values[1:])]
    assert len(set(split_deltas)) == 1
    return {
        "inputs": {name: _tensor_abi(inputs[name]) for name in expected},
        "output": _tensor_abi(out),
        "softmax_scale": inputs["softmax_scale"],
        "num_splits": split_values,
        "splits_per_request": split_deltas[0],
        "cache_seqlens_unique": sorted(
            {int(value) for value in inputs["cache_seqlens"].cpu().tolist()}
        ),
    }


def _dequantize_selected(inputs: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
    raw = inputs["kv_cache"].reshape(-1, 656)
    indices = inputs["indices"].squeeze(1)
    invalid = indices.lt(0) | indices.ge(raw.shape[0])
    safe_indices = indices.masked_fill(invalid, 0).to(torch.int64)
    selected = raw.index_select(0, safe_indices.flatten()).view(*indices.shape, 656)
    selected_fp8 = selected.view(torch.float8_e4m3fn)

    nope_fp8 = selected_fp8[..., :512].float().view(*indices.shape, 4, 128)
    scales = selected_fp8[..., 512:528].contiguous().view(torch.float32)
    nope = (nope_fp8 * scales.unsqueeze(-1)).flatten(-2)
    rope = selected_fp8[..., 528:].contiguous().view(torch.bfloat16).float()
    # The pinned FlashMLA V32 path consumes BF16 scale products.
    kv = torch.cat((nope, rope), dim=-1).to(torch.bfloat16).float()
    return kv, invalid


def _torch_oracle(inputs: dict[str, Any]) -> TaskResult:
    kv, invalid = _dequantize_selected(inputs)
    query = inputs["query"][:, 0].float()
    scores = torch.einsum("bhd,bkd->bhk", query, kv) * inputs["softmax_scale"]
    scores.masked_fill_(invalid.unsqueeze(1), float("-inf"))
    weights = torch.softmax(scores, dim=-1, dtype=torch.float32)
    out = torch.einsum("bhk,bkv->bhv", weights, kv[..., :512])
    return TaskResult(out.to(torch.bfloat16).unsqueeze(1))


def _diff_stats(reference: TaskResult, candidate: TaskResult) -> dict[str, Any]:
    delta = (reference.observed.float() - candidate.observed.float()).abs()
    return {
        "output": {
            "max_abs_diff": float(delta.max().item()),
            "mean_abs_diff": float(delta.mean().item()),
        }
    }


def _validate_oracle(inputs: dict[str, Any], stock: TaskResult) -> dict[str, Any]:
    oracle = _torch_oracle(inputs)
    _compare(oracle, stock, family="dsa_flashmla_kv")
    return {"status": "pass", "diff": _diff_stats(oracle, stock)}


def _validate_invalid_indices(
    runtime: Runtime,
    inputs: dict[str, Any],
    candidate_module: Any | None = None,
    invalid_count: int = 17,
) -> dict[str, Any]:
    from sgl_kernel.flash_mla import get_mla_metadata

    invalid_inputs = dict(inputs)
    invalid_inputs["indices"] = inputs["indices"].clone()
    invalid_inputs["indices"][..., -invalid_count:] = -1
    invalid_inputs["page_table_1"] = invalid_inputs["indices"].squeeze(1)
    invalid_inputs["cache_seqlens"] = torch.full_like(
        inputs["cache_seqlens"], inputs["indices"].shape[-1] - invalid_count
    )
    metadata, splits = get_mla_metadata(
        cache_seqlens=invalid_inputs["cache_seqlens"],
        num_q_tokens_per_head_k=64,
        num_heads_k=1,
        num_heads_q=64,
        is_fp8_kvcache=True,
        topk=2048,
    )
    invalid_inputs["tile_scheduler_metadata"] = metadata
    invalid_inputs["num_splits"] = splits
    invalid_inputs["metadata_stub"] = SimpleNamespace(
        dsa_cache_seqlens_int32=invalid_inputs["cache_seqlens"],
        flashmla_metadata=SimpleNamespace(
            flashmla_metadata=metadata,
            num_splits=splits,
        ),
    )
    stock = runtime.reference(invalid_inputs)
    torch.cuda.synchronize(runtime.device)
    oracle = _torch_oracle(invalid_inputs)
    _compare(oracle, stock, family="dsa_flashmla_kv")
    result = {
        "status": "pass",
        "invalid_per_request": invalid_count,
        "diff": _diff_stats(oracle, stock),
    }
    if candidate_module is not None:
        candidate = _candidate_result(candidate_module, invalid_inputs, runtime)
        torch.cuda.synchronize(runtime.device)
        _compare(stock, candidate, family="dsa_flashmla_kv")
        result["candidate_status"] = "pass"
        result["candidate_diff"] = _diff_stats(stock, candidate)
    return result


def _validate_graph(runtime: Runtime, inputs: dict[str, Any], repeat: int) -> dict:
    for _ in range(3):
        runtime.reference(inputs)
    torch.cuda.synchronize(runtime.device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = runtime.reference(inputs)
    graph.replay()
    torch.cuda.synchronize(runtime.device)
    before = TaskResult(_clone_observed(captured.observed))

    inputs["query"].neg_()
    inputs["indices"].add_(1).remainder_(inputs["kv_cache"].shape[0] * 64)
    graph.replay()
    torch.cuda.synchronize(runtime.device)
    replay = TaskResult(_clone_observed(captured.observed))
    eager = runtime.reference(inputs)
    torch.cuda.synchronize(runtime.device)
    _compare(eager, replay, family="dsa_flashmla_kv")

    output_change = float(
        (before.observed.float() - replay.observed.float()).abs().max().item()
    )
    assert output_change > 0, "graph returned capture-time values"

    timings = []
    for _ in range(repeat):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        timings.append(float(start.elapsed_time(end)))
    timings.sort()
    return {
        "status": "pass",
        "mutated_output_max_change": output_change,
        "repeat": repeat,
        "median_ms": timings[len(timings) // 2],
        "min_ms": timings[0],
        "max_ms": timings[-1],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--candidate")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--graph-repeat", type=int, default=50)
    parser.add_argument("--skip-oracle", action="store_true")
    parser.add_argument("--skip-graph", action="store_true")
    parser.add_argument("--invalid-indices", action="store_true")
    args = parser.parse_args()

    candidate_module = _load_candidate(args.candidate) if args.candidate else None
    runtime = Runtime(get_workload(args.task))
    try:
        inputs = runtime.build_inputs()
        stock = runtime.reference(inputs)
        torch.cuda.synchronize(runtime.device)
        abi = _assert_abi(runtime, inputs, stock)
        candidate = None
        if candidate_module is not None:
            candidate = _candidate_result(candidate_module, inputs, runtime)
            torch.cuda.synchronize(runtime.device)
            _compare(stock, candidate, family="dsa_flashmla_kv")

        import sgl_kernel
        import sgl_kernel.flash_mla as flash_mla
        import sglang

        extension = Path(sgl_kernel.flashmla_ops.__file__).resolve()
        result: dict[str, Any] = {
            "schema_version": 1,
            "task": args.task,
            "status": "pass",
            "abi": abi,
            "candidate": (
                {
                    "path": str(Path(args.candidate).expanduser().resolve()),
                    "status": "pass",
                    "diff": _diff_stats(stock, candidate),
                    "evidence": (
                        candidate_module.candidate_evidence()
                        if callable(
                            getattr(candidate_module, "candidate_evidence", None)
                        )
                        else None
                    ),
                }
                if candidate is not None
                else None
            ),
            "oracle": None if args.skip_oracle else _validate_oracle(inputs, stock),
            "invalid_indices": (
                _validate_invalid_indices(runtime, inputs, candidate_module)
                if args.invalid_indices
                else None
            ),
            "graph": None if args.skip_graph else _validate_graph(runtime, inputs, args.graph_repeat),
            "identity": {
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "sglang_module": str(Path(sglang.__file__).resolve()),
                "sgl_kernel_distribution": importlib.metadata.version("sglang-kernel"),
                "flash_mla_module": str(Path(flash_mla.__file__).resolve()),
                "flashmla_extension": str(extension),
                "flashmla_extension_sha256": _sha256(extension),
                "device": torch.cuda.get_device_name(runtime.device),
                "capability": list(torch.cuda.get_device_capability(runtime.device)),
                "sm_count": torch.cuda.get_device_properties(runtime.device).multi_processor_count,
            },
            "environment": {
                "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "SGLANG_ROOT": os.environ.get("SGLANG_ROOT"),
                "SGLANG_GLM52_OPT": os.environ.get("SGLANG_GLM52_OPT"),
            },
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        rendered = json.dumps(result, indent=2, sort_keys=True)
        args.output.write_text(rendered + "\n")
        print(rendered)
        return 0
    finally:
        runtime.close()


if __name__ == "__main__":
    raise SystemExit(main())
