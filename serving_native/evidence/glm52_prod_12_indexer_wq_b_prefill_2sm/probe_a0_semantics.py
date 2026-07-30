#!/usr/bin/env python3
"""Capture Task 12 stock boundaries, downstream semantics, and graph liveness."""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import sys
from pathlib import Path
from typing import Any, Callable

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def tensor_meta(tensor: Any) -> dict[str, Any]:
    return {
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype),
        "stride": list(tensor.stride()),
        "contiguous": bool(tensor.is_contiguous()),
        "device": str(tensor.device),
        "data_ptr": int(tensor.data_ptr()),
        "storage_offset": int(tensor.storage_offset()),
    }


def tensor_sha256(tensor: Any) -> str:
    import torch

    raw = tensor.detach().contiguous().view(-1).view(torch.uint8)
    return hashlib.sha256(raw.cpu().numpy().tobytes()).hexdigest()


def source_meta(obj: Any) -> dict[str, str]:
    try:
        source_file = str(inspect.getsourcefile(obj) or inspect.getfile(obj))
    except TypeError:
        source_file = ""
    return {
        "module": getattr(obj, "__module__", ""),
        "qualname": getattr(
            obj, "__qualname__", getattr(obj, "__name__", "")
        ),
        "source_file": source_file,
    }


def clone_tree(value: Any) -> Any:
    import torch

    if torch.is_tensor(value):
        return value.clone()
    if isinstance(value, dict):
        return {key: clone_tree(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(clone_tree(item) for item in value)
    if isinstance(value, list):
        return [clone_tree(item) for item in value]
    return value


def poison_tree(value: Any) -> None:
    import torch

    if torch.is_tensor(value):
        if value.dtype.is_floating_point:
            value.fill_(float("nan"))
        else:
            value.fill_(-1)
    elif isinstance(value, dict):
        for item in value.values():
            poison_tree(item)
    elif isinstance(value, (tuple, list)):
        for item in value:
            poison_tree(item)


def _canonical_tensor(tensor: Any, path: str) -> Any:
    if path.endswith("sparse_page_indices"):
        return tensor.sort(dim=-1).values
    return tensor


def contract_equal(left: Any, right: Any, path: str = "output") -> bool:
    import torch

    if torch.is_tensor(left):
        if not torch.is_tensor(right):
            return False
        left = _canonical_tensor(left, path)
        right = _canonical_tensor(right, path)
        if left.shape != right.shape or left.dtype != right.dtype:
            return False
        if left.dtype.is_floating_point:
            return bool(
                torch.isfinite(right.float()).all().item()
                and torch.allclose(
                    left.float(),
                    right.float(),
                    rtol=2e-2,
                    atol=2e-2,
                    equal_nan=False,
                )
            )
        return bool(torch.equal(left, right))
    if isinstance(left, dict):
        return (
            isinstance(right, dict)
            and left.keys() == right.keys()
            and all(
                contract_equal(left[key], right[key], f"{path}.{key}")
                for key in left
            )
        )
    if isinstance(left, (tuple, list)):
        return (
            isinstance(right, type(left))
            and len(left) == len(right)
            and all(
                contract_equal(a, b, f"{path}[{index}]")
                for index, (a, b) in enumerate(
                    zip(left, right, strict=True)
                )
            )
        )
    return left == right


def tree_changed(left: Any, right: Any, path: str = "output") -> bool:
    import torch

    if torch.is_tensor(left):
        if not torch.is_tensor(right):
            return True
        left = _canonical_tensor(left, path)
        right = _canonical_tensor(right, path)
        return not bool(torch.equal(left, right))
    if isinstance(left, dict):
        return any(
            tree_changed(left[key], right[key], f"{path}.{key}")
            for key in left
        )
    if isinstance(left, (tuple, list)):
        return any(
            tree_changed(a, b, f"{path}[{index}]")
            for index, (a, b) in enumerate(zip(left, right, strict=True))
        )
    return left != right


def output_meta(value: Any, path: str = "output") -> Any:
    import torch

    if torch.is_tensor(value):
        canonical = _canonical_tensor(value, path)
        return {
            **tensor_meta(value),
            "sha256": tensor_sha256(canonical),
            "canonicalization": (
                "row-wise sorted set"
                if path.endswith("sparse_page_indices")
                else "none"
            ),
        }
    if isinstance(value, dict):
        return {
            key: output_meta(item, f"{path}.{key}")
            for key, item in value.items()
        }
    if isinstance(value, tuple):
        return [
            output_meta(item, f"{path}[{index}]")
            for index, item in enumerate(value)
        ]
    return value


def capture_graph_pair(
    *,
    torch: Any,
    inspect_cuda_graph: Callable[[int], dict[str, Any]],
    name: str,
    call: Callable[[], Any],
    reset: Callable[[], None],
    mutate: Callable[[], None],
    restore: Callable[[], None],
) -> dict[str, Any]:
    """Capture independent identity-control graphs and prove replay liveness."""

    restore()
    reset()
    original_eager = clone_tree(call())
    torch.cuda.synchronize()

    records = {}
    graph_ids = []
    live_graphs = []
    for label in ("reference", "candidate_identity"):
        restore()
        reset()
        stream = torch.cuda.Stream()
        current = torch.cuda.current_stream()
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            call()
        stream.synchronize()

        restore()
        reset()
        graph = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(graph, stream=stream):
            captured_output = call()
        stream.synchronize()
        raw_graph = int(graph.raw_cuda_graph())
        live_graphs.append(graph)
        graph_ids.append(raw_graph)
        inspected = inspect_cuda_graph(raw_graph)

        poison_tree(captured_output)
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            graph.replay()
        stream.synchronize()
        current.wait_stream(stream)
        original_replay = clone_tree(captured_output)

        mutate()
        reset()
        mutated_eager = clone_tree(call())
        torch.cuda.synchronize()
        poison_tree(captured_output)
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            graph.replay()
        stream.synchronize()
        current.wait_stream(stream)
        mutated_replay = clone_tree(captured_output)

        restore()
        reset()
        poison_tree(captured_output)
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            graph.replay()
        stream.synchronize()
        current.wait_stream(stream)
        restored_replay = clone_tree(captured_output)

        records[label] = {
            "raw_graph": raw_graph,
            "capture_stream": int(stream.cuda_stream),
            "non_default_stream": (
                int(stream.cuda_stream)
                != int(torch.cuda.default_stream().cuda_stream)
            ),
            "graph": inspected,
            "original_replay_contract_equal": contract_equal(
                original_eager, original_replay
            ),
            "mutated_replay_contract_equal": contract_equal(
                mutated_eager, mutated_replay
            ),
            "restored_replay_contract_equal": contract_equal(
                original_eager, restored_replay
            ),
            "mutation_changed_output": tree_changed(
                original_eager, mutated_eager
            ),
            "poison_overwritten": contract_equal(
                original_eager, original_replay
            )
            and contract_equal(mutated_eager, mutated_replay)
            and contract_equal(original_eager, restored_replay),
            "captured_output": output_meta(captured_output),
        }

    passed = (
        graph_ids[0] != graph_ids[1]
        and all(
            record["non_default_stream"]
            and record["original_replay_contract_equal"]
            and record["mutated_replay_contract_equal"]
            and record["restored_replay_contract_equal"]
            and record["mutation_changed_output"]
            and record["poison_overwritten"]
            and record["graph"]["node_count"] > 0
            for record in records.values()
        )
    )
    return {
        "boundary": name,
        "passed": passed,
        "independent_graph_objects": graph_ids[0] != graph_ids[1],
        "graphs": records,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    os.environ["SGLANG_GLM52_OPT"] = "0"

    import torch
    from torch.profiler import ProfilerActivity

    from serving_native.contract_v2 import inspect_cuda_graph
    from serving_native.runner import Runtime
    from serving_native.task10_region import Task10ProductionRegion
    from serving_native.workloads import get_workload
    from sglang.jit_kernel.dsv4 import (
        fused_q_indexer_rope_hadamard_quant,
        topk_transform_512_v2,
    )
    from sglang.kernels.ops.quantization.fp8_kernel import (
        sglang_per_token_group_quant_fp8,
        w8a8_block_fp8_matmul_deepgemm,
    )
    from sglang.srt.layers.attention.dsv4.indexer import (
        C4Indexer,
        C4IndexerBackendMixin,
    )
    from sglang.srt.layers.quantization.fp8 import Fp8LinearMethod

    leaf_runtime = Runtime(
        get_workload("linear_indexer_wq_b_prefill_m4096")
    )
    try:
        leaf_inputs = leaf_runtime.build_inputs()
        original_leaf_x = leaf_inputs["x_fp8"].clone()

        def leaf_call() -> Any:
            return leaf_runtime.reference(leaf_inputs).observed

        leaf_graphs = capture_graph_pair(
            torch=torch,
            inspect_cuda_graph=inspect_cuda_graph,
            name="packed_gemm_leaf",
            call=leaf_call,
            reset=lambda: None,
            mutate=lambda: leaf_inputs["x_fp8"].zero_(),
            restore=lambda: leaf_inputs["x_fp8"].copy_(original_leaf_x),
        )
        leaf_manifest = {
            key: tensor_meta(value)
            for key, value in leaf_inputs.items()
            if torch.is_tensor(value)
        }
    finally:
        leaf_runtime.close()

    region = Task10ProductionRegion(4096, allow_prefill=True)
    original_q_lora = region.q_lora.clone()
    mutated_q_lora = original_q_lora.roll(shifts=1, dims=0)
    immutable_tensors = {
        "x": region.x,
        "positions": region.positions,
        "weight": region.c4.wq_b.weight,
        "weight_scale": region.c4.wq_b.weight_scale_inv,
        "cache": region.cache,
        "page_table": region.page_table,
        "c4_seq_lens": region.c4_seq_lens,
    }
    immutable_before = {
        name: tensor_sha256(tensor)
        for name, tensor in immutable_tensors.items()
    }

    def restore_q() -> None:
        region.q_lora.copy_(original_q_lora)

    def mutate_q() -> None:
        region.q_lora.copy_(mutated_q_lora)

    def prepared_call() -> dict[str, Any]:
        query, weights = region.run_stock("prepare_normal")
        return {
            "query": query,
            "weights": weights,
            "compressor_marker": region.marker,
        }

    graph_records = {
        "leaf": leaf_graphs,
        "apply": capture_graph_pair(
            torch=torch,
            inspect_cuda_graph=inspect_cuda_graph,
            name="apply",
            call=lambda: region.run_stock("apply"),
            reset=region.reset_outputs,
            mutate=mutate_q,
            restore=restore_q,
        ),
        "compute_q": capture_graph_pair(
            torch=torch,
            inspect_cuda_graph=inspect_cuda_graph,
            name="compute_q",
            call=lambda: region.run_stock("compute_q"),
            reset=region.reset_outputs,
            mutate=mutate_q,
            restore=restore_q,
        ),
        "prepare_normal": capture_graph_pair(
            torch=torch,
            inspect_cuda_graph=inspect_cuda_graph,
            name="prepare_normal",
            call=prepared_call,
            reset=region.reset_outputs,
            mutate=mutate_q,
            restore=restore_q,
        ),
        "score_topk": capture_graph_pair(
            torch=torch,
            inspect_cuda_graph=inspect_cuda_graph,
            name="score_topk",
            call=lambda: region.run_stock("full_normal"),
            reset=region.reset_outputs,
            mutate=mutate_q,
            restore=restore_q,
        ),
    }

    restore_q()
    region.reset_outputs()
    compute_query, compute_weights = region.run_stock("compute_q")
    compute_query = compute_query.clone()
    compute_weights = compute_weights.clone()
    region.reset_outputs()
    prepare_query, prepare_weights = region.run_stock("prepare_normal")
    prepare_query = prepare_query.clone()
    prepare_weights = prepare_weights.clone()
    marker = region.marker.clone()
    torch.cuda.synchronize()

    region.q_lora.copy_(original_q_lora)
    region.reset_outputs()
    dual_query, dual_weights = region.run_stock("prepare_multi_stream")
    dual_query = dual_query.clone()
    dual_weights = dual_weights.clone()
    torch.cuda.synchronize()

    scores = region.run_score_from_prepared(
        (prepare_query, prepare_weights)
    ).clone()
    torch.cuda.synchronize()
    expected_topk = torch.topk(
        scores, k=512, dim=1, largest=True, sorted=False
    ).indices.to(torch.int32)
    expected_topk_sorted = expected_topk.sort(dim=1).values

    region.reset_outputs()
    first_full = clone_tree(region.run_stock("full_normal"))
    torch.cuda.synchronize()
    first_indices = first_full["sparse_page_indices"].clone()
    region.reset_outputs()
    second_full = clone_tree(region.run_stock("full_normal"))
    torch.cuda.synchronize()
    second_indices = second_full["sparse_page_indices"].clone()
    first_sorted = first_indices.sort(dim=1).values
    second_sorted = second_indices.sort(dim=1).values
    unique_each_row = bool(
        (first_sorted[:, 1:] != first_sorted[:, :-1]).all().item()
    )

    with torch.profiler.profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]
    ) as profile:
        region.reset_outputs()
        region.run_stock("full_normal")
        torch.cuda.synchronize()
    eager_events = [
        {
            "name": event.name,
            "duration_us": float(event.device_time_total),
            "device_type": str(event.device_type),
        }
        for event in profile.events()
        if "CUDA" in str(event.device_type)
        and float(event.device_time_total) > 0
    ]

    immutable_after = {
        name: tensor_sha256(tensor)
        for name, tensor in immutable_tensors.items()
    }
    region.q_lora.copy_(original_q_lora)
    q_lora_restored = tensor_sha256(region.q_lora) == tensor_sha256(
        original_q_lora
    )

    downstream = {
        "prepared_query": {
            **tensor_meta(prepare_query),
            "sha256": tensor_sha256(prepare_query),
            "compute_q_exact": bool(
                torch.equal(compute_query, prepare_query)
            ),
            "fp8_bytes_exact": (
                prepare_query.dtype == torch.float8_e4m3fn
                and torch.equal(
                    compute_query.view(torch.uint8),
                    prepare_query.view(torch.uint8),
                )
            ),
        },
        "head_weights": {
            **tensor_meta(prepare_weights),
            "sha256": tensor_sha256(prepare_weights),
            "dtype_fp32": prepare_weights.dtype == torch.float32,
            "compute_q_exact": bool(
                torch.equal(compute_weights, prepare_weights)
            ),
        },
        "compressor_marker": {
            **tensor_meta(marker),
            "finite": bool(torch.isfinite(marker).all().item()),
        },
        "dual_stream_diagnostic": {
            "production_selected_at_m4096": False,
            "reason": (
                "balanced prefill selects eager normal/current-stream; "
                "multi-stream capture buckets are small-M only"
            ),
            "query_exact": bool(torch.equal(prepare_query, dual_query)),
            "weights_exact": bool(
                torch.equal(prepare_weights, dual_weights)
            ),
            "alt_streams": [
                int(stream.cuda_stream) for stream in region.alt_streams
            ],
        },
        "score": {
            **tensor_meta(scores),
            "sha256": tensor_sha256(scores),
            "finite": bool(torch.isfinite(scores).all().item()),
            "min": float(scores.min().item()),
            "max": float(scores.max().item()),
        },
        "topk": {
            "shape": list(first_indices.shape),
            "dtype": str(first_indices.dtype),
            "range_valid": bool(
                (first_indices >= 0).all().item()
                and (first_indices < 2048).all().item()
            ),
            "unique_each_row": unique_each_row,
            "first_set_matches_torch_topk": bool(
                torch.equal(first_sorted, expected_topk_sorted)
            ),
            "second_set_matches_torch_topk": bool(
                torch.equal(second_sorted, expected_topk_sorted)
            ),
            "repeat_order_exact": bool(
                torch.equal(first_indices, second_indices)
            ),
            "repeat_set_exact": bool(
                torch.equal(first_sorted, second_sorted)
            ),
            "order_mismatch_elements": int(
                (first_indices != second_indices).sum().item()
            ),
            "set_mismatch_elements": int(
                (first_sorted != second_sorted).sum().item()
            ),
            "canonical_set_sha256": tensor_sha256(first_sorted),
            "ordering_note": (
                "topk_transform_512_v2 intentionally returns an unsorted "
                "selection; semantic correctness is the exact row-wise set"
            ),
        },
    }

    sources = {
        "Fp8LinearMethod.apply": source_meta(Fp8LinearMethod.apply),
        "C4Indexer.compute_q": source_meta(C4Indexer.compute_q),
        "C4IndexerBackendMixin._forward_prepare_normal": source_meta(
            C4IndexerBackendMixin._forward_prepare_normal
        ),
        "C4IndexerBackendMixin.forward_c4_indexer": source_meta(
            C4IndexerBackendMixin.forward_c4_indexer
        ),
        "sglang_per_token_group_quant_fp8": source_meta(
            sglang_per_token_group_quant_fp8
        ),
        "w8a8_block_fp8_matmul_deepgemm": source_meta(
            w8a8_block_fp8_matmul_deepgemm
        ),
        "fused_q_indexer_rope_hadamard_quant": source_meta(
            fused_q_indexer_rope_hadamard_quant
        ),
        "topk_transform_512_v2": source_meta(topk_transform_512_v2),
    }

    passed = (
        all(record["passed"] for record in graph_records.values())
        and immutable_before == immutable_after
        and q_lora_restored
        and downstream["prepared_query"]["fp8_bytes_exact"]
        and downstream["head_weights"]["dtype_fp32"]
        and downstream["head_weights"]["compute_q_exact"]
        and downstream["dual_stream_diagnostic"]["query_exact"]
        and downstream["dual_stream_diagnostic"]["weights_exact"]
        and downstream["score"]["finite"]
        and downstream["topk"]["range_valid"]
        and downstream["topk"]["unique_each_row"]
        and downstream["topk"]["first_set_matches_torch_topk"]
        and downstream["topk"]["second_set_matches_torch_topk"]
        and downstream["topk"]["repeat_set_exact"]
    )
    document = {
        "schema": "task12_a0_stock_semantics_v1",
        "passed": passed,
        "route": {
            "phase": "prefill",
            "forward_mode": "extend",
            "shape_mnk": [4096, 4096, 2048],
            "prefix": "model.layers.3.self_attn.indexer.wq_b",
            "production_stream": "attention current stream",
            "production_cuda_graph_backend": (
                "disabled by DP attention at balanced prefill"
            ),
            "graph_performance_promotional": False,
            "graph_capture_use": "semantic liveness only",
        },
        "manifest": region.manifest(),
        "leaf_packed_abi": leaf_manifest,
        "sources": sources,
        "graphs": graph_records,
        "downstream": downstream,
        "eager_score_topk_events": eager_events,
        "input_immutability": {
            "before": immutable_before,
            "after": immutable_after,
            "exact": immutable_before == immutable_after,
            "temporarily_mutated_q_lora_restored": q_lora_restored,
        },
        "limitations": [
            (
                "exact-shape deterministic synthetic weights because this "
                "host has no GLM-5.2 checkpoint shards"
            ),
            (
                "unrelated compressor cache write is the task10_region "
                "deterministic marker kernel"
            ),
            (
                "topk_transform_512_v2 order is nondeterministic but its "
                "row-wise selected set is exact and stable"
            ),
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(document, indent=2, sort_keys=True) + "\n"
    )
    print(
        json.dumps(
            {
                "passed": passed,
                "graphs": {
                    name: record["passed"]
                    for name, record in graph_records.items()
                },
                "query_sha256": downstream["prepared_query"]["sha256"],
                "weights_sha256": downstream["head_weights"]["sha256"],
                "score_finite": downstream["score"]["finite"],
                "topk_repeat_order_exact": downstream["topk"][
                    "repeat_order_exact"
                ],
                "topk_repeat_set_exact": downstream["topk"][
                    "repeat_set_exact"
                ],
                "topk_matches_torch": downstream["topk"][
                    "first_set_matches_torch_topk"
                ],
                "immutable": immutable_before == immutable_after,
            },
            sort_keys=True,
        )
    )
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
