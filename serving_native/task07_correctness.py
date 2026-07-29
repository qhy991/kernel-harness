#!/usr/bin/env python3
"""Adversarial exact-correctness, graph, ownership, and fault gates for Task 07."""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
SGLANG_ROOT = Path(
    os.environ.get("SGLANG_ROOT", REPO_ROOT.parent / "sglang")
).resolve(strict=True)
SGLANG_PYTHON = SGLANG_ROOT / "python"
if str(SGLANG_PYTHON) not in sys.path:
    sys.path.insert(0, str(SGLANG_PYTHON))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from serving_native.candidates import (
    task07_contract,
    task07_fixed_nk,
    task07_one_sm_128,
)
from serving_native.candidates.task07_deep_gemm import SOURCE_ARTIFACTS
from serving_native.contract_v2 import (
    collect_hardware_provenance,
    file_artifact,
    graph_forbidden_nodes,
    inspect_cuda_graph,
    utc_now,
)
from serving_native.runner import Runtime
from serving_native.workloads import get_workload

M_VALUES = (16, 32)
N = 6144
K = 2048
SCALE_GROUPS = 16
BOUNDARY_BASES = (
    "shared_down_leaf_decode",
    "shared_down_apply_decode",
    "shared_down_proj_decode",
    "shared_expert_block_decode",
    "shared_expert_overlap_decode",
)
IMMUTABLE_TENSORS = (
    "x_bf16",
    "x_fp8",
    "x_scale",
    "weight_fp8",
    "weight_scale",
    "hidden_bf16",
    "gate_up_weight_fp8",
    "gate_up_weight_scale",
    "routed_output",
)


def _exact_stats(torch: Any, reference: Any, value: Any) -> dict[str, Any]:
    reference_f = reference.float()
    value_f = value.float()
    absolute = (reference_f - value_f).abs()
    anomalies_equal = bool(
        torch.equal(torch.isnan(reference_f), torch.isnan(value_f))
        and torch.equal(torch.isposinf(reference_f), torch.isposinf(value_f))
        and torch.equal(torch.isneginf(reference_f), torch.isneginf(value_f))
    )
    return {
        "exact": bool(torch.equal(reference, value)),
        "anomaly_positions_equal": anomalies_equal,
        "mismatch_elements": int(
            torch.count_nonzero(reference != value).item()
        ),
        "max_abs": float(
            absolute[torch.isfinite(absolute)].max().item()
            if bool(torch.isfinite(absolute).any().item())
            else 0.0
        ),
        "dtype": str(value.dtype),
        "shape": list(value.shape),
        "stride": list(value.stride()),
        "storage_offset": int(value.storage_offset()),
    }


def _output_contract(tensor: Any, m: int) -> dict[str, Any]:
    import torch

    passed = bool(
        tensor.dtype == torch.bfloat16
        and tuple(tensor.shape) == (m, N)
        and tuple(tensor.stride()) == (N, 1)
        and tensor.storage_offset() == 0
        and tensor.is_contiguous()
        and tensor.device.type == "cuda"
    )
    return {
        "passed": passed,
        "dtype": str(tensor.dtype),
        "shape": list(tensor.shape),
        "stride": list(tensor.stride()),
        "storage_offset": int(tensor.storage_offset()),
        "pointer": int(tensor.data_ptr()),
    }


def _clone_immutable(inputs: dict[str, Any]) -> dict[str, Any]:
    return {name: inputs[name].clone() for name in IMMUTABLE_TENSORS}


def _immutability(torch: Any, inputs: dict[str, Any], before: dict[str, Any]):
    records = {
        name: bool(torch.equal(inputs[name], original))
        for name, original in before.items()
    }
    return {"passed": all(records.values()), "tensors": records}


def _poison(torch: Any, output: Any) -> tuple[int, bool]:
    pointer = output.data_ptr()
    output.fill_(float("nan"))
    torch.cuda.synchronize()
    return pointer, bool(torch.isnan(output).all().item())


def _launch_stock(packed_a: Any, packed_b: Any, output: Any) -> None:
    import deep_gemm

    deep_gemm.fp8_gemm_nt(
        packed_a,
        packed_b,
        output,
        compiled_dims="",
    )


def _launch_a1(packed_a: Any, packed_b: Any, output: Any) -> None:
    task07_fixed_nk._launch(packed_a, packed_b, output)


def _launch_b1(packed_a: Any, packed_b: Any, output: Any) -> None:
    task07_one_sm_128._launch(packed_a, packed_b, output)


LAUNCHES = {
    "stock_dynamic": _launch_stock,
    "a1_fixed_nk": _launch_a1,
    "b1_one_sm_128": _launch_b1,
}


def _run_leaf_case(torch: Any, inputs: dict[str, Any]) -> dict[str, Any]:
    m = inputs["x_fp8"].shape[0]
    packed_a = (inputs["x_fp8"], inputs["x_scale"])
    packed_b = (inputs["weight_fp8"], inputs["weight_scale"])
    before = _clone_immutable(inputs)
    outputs: dict[str, Any] = {}
    ownership: dict[str, Any] = {}
    for name, launch in LAUNCHES.items():
        output = torch.empty((m, N), device="cuda", dtype=torch.bfloat16)
        pointer, poison_visible = _poison(torch, output)
        launch(packed_a, packed_b, output)
        torch.cuda.synchronize()
        outputs[name] = output
        ownership[name] = {
            "poison_visible_before_launch": poison_visible,
            "poison_cleared": bool(torch.isfinite(output).all().item()),
            "pointer_stable": pointer == output.data_ptr(),
            "output_contract": _output_contract(output, m),
        }
    reference = outputs["stock_dynamic"]
    comparisons = {
        name: _exact_stats(torch, reference, output)
        for name, output in outputs.items()
        if name != "stock_dynamic"
    }
    passed = bool(
        all(record["exact"] for record in comparisons.values())
        and all(
            record["poison_visible_before_launch"]
            and record["poison_cleared"]
            and record["pointer_stable"]
            and record["output_contract"]["passed"]
            for record in ownership.values()
        )
    )
    immutable = _immutability(torch, inputs, before)
    return {
        "passed": passed and immutable["passed"],
        "comparisons": comparisons,
        "ownership": ownership,
        "immutability": immutable,
        "_outputs": outputs,
    }


def _strip_outputs(record: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in record.items() if key != "_outputs"}


def _quantize_into(torch: Any, inputs: dict[str, Any], x_bf16: Any) -> None:
    from sglang.kernels.ops.quantization.fp8_kernel import (
        sglang_per_token_group_quant_fp8,
    )

    x_fp8, x_scale = sglang_per_token_group_quant_fp8(
        x_bf16,
        128,
        column_major_scales=True,
        scale_tma_aligned=True,
        scale_ue8m0=True,
    )
    inputs["x_bf16"].copy_(x_bf16)
    inputs["x_fp8"].copy_(x_fp8)
    inputs["x_scale"].copy_(x_scale)


def _mutate_packed_byte(torch: Any, words: Any, byte_index: int) -> Any:
    shift = 8 * byte_index
    unsigned = words.to(torch.int64) & 0xFFFFFFFF
    current = (unsigned >> shift) & 0xFF
    replacement = torch.where(
        current == 0x80,
        torch.full_like(current, 0x7E),
        torch.full_like(current, 0x80),
    )
    clear_mask = 0xFFFFFFFF ^ (0xFF << shift)
    return ((unsigned & clear_mask) | (replacement << shift)).to(torch.int32)


def _restore(inputs: dict[str, Any], values: dict[str, Any]) -> None:
    for name, value in values.items():
        inputs[name].copy_(value)


def _capture_graph(
    torch: Any,
    name: str,
    launch: Callable[[Any, Any, Any], None],
    packed_a: Any,
    packed_b: Any,
    output: Any,
) -> dict[str, Any]:
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        launch(packed_a, packed_b, output)
    stream.synchronize()
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(graph, stream=stream):
        launch(packed_a, packed_b, output)
    stream.synchronize()
    details = inspect_cuda_graph(int(graph.raw_cuda_graph()))
    return {
        "name": name,
        "stream": stream,
        "graph": graph,
        "output": output,
        "pointer": int(output.data_ptr()),
        "raw_graph_handle": int(graph.raw_cuda_graph()),
        "details": details,
    }


def _replay_graph(torch: Any, capture: dict[str, Any]) -> tuple[Any, bool]:
    output = capture["output"]
    output.fill_(float("nan"))
    torch.cuda.synchronize()
    poison_visible = bool(torch.isnan(output).all().item())
    with torch.cuda.stream(capture["stream"]):
        capture["graph"].replay()
    capture["stream"].synchronize()
    return output.clone(), poison_visible


def _graph_matrix(torch: Any, inputs: dict[str, Any]) -> dict[str, Any]:
    m = inputs["x_fp8"].shape[0]
    packed_a = (inputs["x_fp8"], inputs["x_scale"])
    packed_b = (inputs["weight_fp8"], inputs["weight_scale"])
    captures = {
        name: _capture_graph(
            torch,
            name,
            launch,
            packed_a,
            packed_b,
            torch.empty((m, N), device="cuda", dtype=torch.bfloat16),
        )
        for name, launch in LAUNCHES.items()
    }

    original_x = inputs["x_fp8"][:, :128].clone()
    original_scale = inputs["x_scale"][:, 0].clone()
    inputs["x_fp8"][:, :128].copy_(
        (-inputs["x_fp8"][:, :128].float()).to(torch.float8_e4m3fn)
    )
    inputs["x_scale"][:, 0].copy_(
        _mutate_packed_byte(torch, inputs["x_scale"][:, 0], 0)
    )
    torch.cuda.synchronize()

    replayed: dict[str, Any] = {}
    poison: dict[str, bool] = {}
    deterministic: dict[str, bool] = {}
    for name, capture in captures.items():
        first, first_poison = _replay_graph(torch, capture)
        second, second_poison = _replay_graph(torch, capture)
        replayed[name] = first
        poison[name] = first_poison and second_poison
        deterministic[name] = bool(torch.equal(first, second))

    inputs["x_fp8"][:, :128].copy_(original_x)
    inputs["x_scale"][:, 0].copy_(original_scale)
    torch.cuda.synchronize()

    reference = replayed["stock_dynamic"]
    comparisons = {
        name: _exact_stats(torch, reference, output)
        for name, output in replayed.items()
        if name != "stock_dynamic"
    }
    default_stream = int(torch.cuda.default_stream().cuda_stream)
    rendered: dict[str, Any] = {}
    for name, capture in captures.items():
        details = capture["details"]
        forbidden = graph_forbidden_nodes(details["nodes"])
        rendered[name] = {
            **details,
            "raw_graph_handle": capture["raw_graph_handle"],
            "stream_id": int(capture["stream"].cuda_stream),
            "non_default_stream": (
                int(capture["stream"].cuda_stream) != default_stream
            ),
            "pointer_stable": (
                capture["pointer"] == capture["output"].data_ptr()
            ),
            "poison_replayed": poison[name],
            "deterministic_replay": deterministic[name],
            "forbidden_nodes": forbidden,
        }
    passed = bool(
        all(record["exact"] for record in comparisons.values())
        and all(
            record["node_count"] == 1
            and record["non_default_stream"]
            and record["pointer_stable"]
            and record["poison_replayed"]
            and record["deterministic_replay"]
            and not record["forbidden_nodes"]
            for record in rendered.values()
        )
    )
    return {
        "passed": passed,
        "input_and_scale_mutated_after_capture": True,
        "captures_independent": len(
            {record["raw_graph_handle"] for record in rendered.values()}
        )
        == len(rendered),
        "comparisons": comparisons,
        "captures": rendered,
    }


def _nondefault_stream(torch: Any, inputs: dict[str, Any]) -> dict[str, Any]:
    m = inputs["x_fp8"].shape[0]
    packed_a = (inputs["x_fp8"], inputs["x_scale"])
    packed_b = (inputs["weight_fp8"], inputs["weight_scale"])
    outputs = {
        name: torch.empty((m, N), device="cuda", dtype=torch.bfloat16)
        for name in LAUNCHES
    }
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for name, launch in LAUNCHES.items():
            launch(packed_a, packed_b, outputs[name])
    stream.synchronize()
    reference = outputs["stock_dynamic"]
    comparisons = {
        name: _exact_stats(torch, reference, output)
        for name, output in outputs.items()
        if name != "stock_dynamic"
    }
    non_default = int(stream.cuda_stream) != int(
        torch.cuda.default_stream().cuda_stream
    )
    return {
        "passed": non_default
        and all(record["exact"] for record in comparisons.values()),
        "stream_id": int(stream.cuda_stream),
        "non_default_stream": non_default,
        "comparisons": comparisons,
    }


def _leaf_adversarial(torch: Any, m: int) -> dict[str, Any]:
    runtime = Runtime(get_workload(f"shared_down_leaf_decode_m{m}"))
    try:
        inputs = runtime.build_inputs()
        baseline = {name: inputs[name].clone() for name in IMMUTABLE_TENSORS}
        cases: dict[str, Any] = {}

        random_record = _run_leaf_case(torch, inputs)
        random_b1 = random_record["_outputs"]["b1_one_sm_128"].clone()
        cases["production_random"] = _strip_outputs(random_record)

        for name, x in (
            (
                "zero",
                torch.zeros((m, K), device="cuda", dtype=torch.bfloat16),
            ),
            (
                "signed_ramp",
                torch.linspace(
                    -4.0, 4.0, K, device="cuda", dtype=torch.float32
                )
                .to(torch.bfloat16)
                .unsqueeze(0)
                .repeat(m, 1),
            ),
            (
                "extreme_finite",
                torch.linspace(
                    -96.0, 96.0, K, device="cuda", dtype=torch.float32
                )
                .to(torch.bfloat16)
                .unsqueeze(0)
                .repeat(m, 1),
            ),
            (
                "saturation_prone",
                torch.full(
                    (m, K), 448.0, device="cuda", dtype=torch.bfloat16
                ),
            ),
        ):
            _quantize_into(torch, inputs, x)
            cases[name] = _strip_outputs(_run_leaf_case(torch, inputs))

        _restore(inputs, baseline)
        activation_groups: dict[str, Any] = {}
        for group in range(SCALE_GROUPS):
            word, byte = divmod(group, 4)
            original = inputs["x_scale"][:, word].clone()
            inputs["x_scale"][:, word].copy_(
                _mutate_packed_byte(
                    torch, inputs["x_scale"][:, word], byte
                )
            )
            record = _run_leaf_case(torch, inputs)
            activation_groups[str(group)] = {
                **_strip_outputs(record),
                "candidate_output_changed": not bool(
                    torch.equal(
                        record["_outputs"]["b1_one_sm_128"],
                        random_b1,
                    )
                ),
                "packed_word": word,
                "byte_position": byte,
            }
            inputs["x_scale"][:, word].copy_(original)
        cases["activation_scale_groups_0_through_15"] = activation_groups

        weight_groups: dict[str, Any] = {}
        for group in range(SCALE_GROUPS):
            word, byte = divmod(group, 4)
            original = inputs["weight_scale"][:, word].clone()
            inputs["weight_scale"][:, word].copy_(
                _mutate_packed_byte(
                    torch, inputs["weight_scale"][:, word], byte
                )
            )
            record = _run_leaf_case(torch, inputs)
            weight_groups[str(group)] = {
                **_strip_outputs(record),
                "candidate_output_changed": not bool(
                    torch.equal(
                        record["_outputs"]["b1_one_sm_128"],
                        random_b1,
                    )
                ),
                "packed_word": word,
                "byte_position": byte,
            }
            inputs["weight_scale"][:, word].copy_(original)
        cases["weight_scale_groups_0_through_15"] = weight_groups

        tiles: dict[str, Any] = {}
        for name, rows in (
            ("first_output_tile", slice(0, 128)),
            ("last_output_tile", slice(N - 128, N)),
        ):
            original = inputs["weight_fp8"][rows, :128].clone()
            inputs["weight_fp8"][rows, :128].copy_(
                (-inputs["weight_fp8"][rows, :128].float()).to(
                    torch.float8_e4m3fn
                )
            )
            record = _run_leaf_case(torch, inputs)
            tiles[name] = _strip_outputs(record)
            inputs["weight_fp8"][rows, :128].copy_(original)
        cases["first_and_last_output_tiles"] = tiles

        _restore(inputs, baseline)
        repeated = torch.empty(
            (m, N), device="cuda", dtype=torch.bfloat16
        )
        _launch_b1(
            (inputs["x_fp8"], inputs["x_scale"]),
            (inputs["weight_fp8"], inputs["weight_scale"]),
            repeated,
        )
        first = repeated.clone()
        inputs["x_fp8"][:, :128].copy_(
            (-inputs["x_fp8"][:, :128].float()).to(torch.float8_e4m3fn)
        )
        inputs["x_scale"][:, 0].copy_(
            _mutate_packed_byte(torch, inputs["x_scale"][:, 0], 3)
        )
        pointer, poison_visible = _poison(torch, repeated)
        _launch_b1(
            (inputs["x_fp8"], inputs["x_scale"]),
            (inputs["weight_fp8"], inputs["weight_scale"]),
            repeated,
        )
        changed_candidate = repeated.clone()
        changed_reference = torch.empty_like(repeated)
        _launch_stock(
            (inputs["x_fp8"], inputs["x_scale"]),
            (inputs["weight_fp8"], inputs["weight_scale"]),
            changed_reference,
        )
        torch.cuda.synchronize()
        cases["changed_input_scale_and_reused_output"] = {
            "passed": bool(
                not torch.equal(first, changed_candidate)
                and torch.equal(changed_reference, changed_candidate)
                and pointer == repeated.data_ptr()
                and poison_visible
            ),
            "fresh_output": not bool(torch.equal(first, changed_candidate)),
            "comparison": _exact_stats(
                torch, changed_reference, changed_candidate
            ),
            "pointer_stable": pointer == repeated.data_ptr(),
            "poison_visible": poison_visible,
        }

        _restore(inputs, baseline)
        graph = _graph_matrix(torch, inputs)
        stream = _nondefault_stream(torch, inputs)
        case_passes = []
        for value in cases.values():
            if "passed" in value:
                case_passes.append(bool(value["passed"]))
            else:
                case_passes.extend(
                    bool(record["passed"]) for record in value.values()
                )
        return {
            "passed": all(case_passes)
            and graph["passed"]
            and stream["passed"],
            "cases": cases,
            "graph": graph,
            "nondefault_stream": stream,
            "abi": {
                "caller_activation": {
                    "dtype": str(inputs["x_bf16"].dtype),
                    "shape": list(inputs["x_bf16"].shape),
                    "stride": list(inputs["x_bf16"].stride()),
                },
                "quantized_activation": {
                    "dtype": str(inputs["x_fp8"].dtype),
                    "shape": list(inputs["x_fp8"].shape),
                    "stride": list(inputs["x_fp8"].stride()),
                },
                "activation_scale": {
                    "dtype": str(inputs["x_scale"].dtype),
                    "shape": list(inputs["x_scale"].shape),
                    "stride": list(inputs["x_scale"].stride()),
                },
                "weight": {
                    "dtype": str(inputs["weight_fp8"].dtype),
                    "shape": list(inputs["weight_fp8"].shape),
                    "stride": list(inputs["weight_fp8"].stride()),
                },
                "weight_scale": {
                    "dtype": str(inputs["weight_scale"].dtype),
                    "shape": list(inputs["weight_scale"].shape),
                    "stride": list(inputs["weight_scale"].stride()),
                },
            },
        }
    finally:
        runtime.close()


def _downstream_matrix(torch: Any) -> dict[str, Any]:
    records: dict[str, Any] = {}
    for m in M_VALUES:
        for base in BOUNDARY_BASES:
            name = f"{base}_m{m}"
            runtime = Runtime(get_workload(name))
            try:
                inputs = runtime.build_inputs()
                before = _clone_immutable(inputs)
                runtime.prepare_inputs(inputs)
                reference = runtime.reference(inputs).observed.clone()
                runtime.prepare_inputs(inputs)
                candidate = task07_one_sm_128.run(inputs, runtime).clone()
                torch.cuda.synchronize()
                comparison = _exact_stats(torch, reference, candidate)
                immutable = _immutability(torch, inputs, before)
                merge = None
                if base == "shared_expert_overlap_decode":
                    shared = runtime._task07_shared_block(
                        inputs, runtime._task07_stock_launch
                    )
                    expected_merge = shared + inputs["routed_output"]
                    torch.cuda.synchronize()
                    merge = _exact_stats(
                        torch, expected_merge, reference
                    )
                records[name] = {
                    "passed": bool(
                        comparison["exact"]
                        and _output_contract(candidate, m)["passed"]
                        and immutable["passed"]
                        and (merge is None or merge["exact"])
                    ),
                    "comparison": comparison,
                    "output_contract": _output_contract(candidate, m),
                    "immutability": immutable,
                    "stock_merge_equals_shared_plus_routed": merge,
                    "boundary": runtime.workload.params["boundary"],
                    "stream_topology": runtime.workload.params[
                        "stream_topology"
                    ],
                }
            finally:
                runtime.close()
    return {
        "passed": all(record["passed"] for record in records.values()),
        "boundaries": records,
    }


def _expect_failure(name: str, fn: Callable[[], None]) -> dict[str, Any]:
    try:
        fn()
    except BaseException as error:
        return {
            "rejected": True,
            "exception_type": type(error).__name__,
            "message": str(error)[:1000],
        }
    return {
        "rejected": False,
        "exception_type": None,
        "message": f"{name} unexpectedly launched or returned",
    }


def _fault_matrix(torch: Any) -> dict[str, Any]:
    runtime = Runtime(get_workload("shared_down_leaf_decode_m16"))
    try:
        inputs = runtime.build_inputs()
        task07_contract.validate_contract(inputs, runtime)
        records: dict[str, Any] = {}
        metadata_faults = {
            "wrong_phase": ("phase", "prefill"),
            "wrong_name": ("name", "shared_down_leaf_decode_m8"),
        }
        for name, (attribute, value) in metadata_faults.items():
            workload = copy.deepcopy(runtime.workload)
            object.__setattr__(workload, attribute, value)
            fake = SimpleNamespace(workload=workload)
            records[name] = _expect_failure(
                name,
                lambda fake=fake: task07_contract.validate_contract(
                    inputs, fake
                ),
            )
        param_faults = {
            "early_dense": {"early_dense_mode": True},
            "routed_expert": {"routed_expert_mode": True},
            "fused_shared": {"fused_shared_mode": True},
            "wrong_prefix": {"layer_prefix": "layers.0.mlp"},
            "wrong_weight": {"weight_identity": "routed_w2"},
            "wrong_n": {"n": 4096},
            "wrong_k": {"k": 6144},
            "bias": {"bias": True},
            "lora": {"lora": True},
            "clamp": {"activation_clamp": 7.0},
            "wrong_topology": {"shared_expert_tp1": False},
        }
        for name, changes in param_faults.items():
            workload = copy.deepcopy(runtime.workload)
            workload.params.update(changes)
            fake = SimpleNamespace(workload=workload)
            records[name] = _expect_failure(
                name,
                lambda fake=fake: task07_contract.validate_contract(
                    inputs, fake
                ),
            )

        tensor_faults: dict[str, Callable[[], dict[str, Any]]] = {
            "wrong_activation_dtype": lambda: {
                **inputs,
                "x_fp8": inputs["x_fp8"].float(),
            },
            "wrong_activation_scale_dtype": lambda: {
                **inputs,
                "x_scale": inputs["x_scale"].float(),
            },
            "wrong_activation_scale_stride": lambda: {
                **inputs,
                "x_scale": inputs["x_scale"].contiguous(),
            },
            "wrong_weight_dtype": lambda: {
                **inputs,
                "weight_fp8": inputs["weight_fp8"].float(),
            },
            "wrong_weight_scale_stride": lambda: {
                **inputs,
                "weight_scale": inputs["weight_scale"].contiguous(),
            },
            "wrong_output_dtype": lambda: {
                **inputs,
                "down_out": torch.empty(
                    (16, N), device="cuda", dtype=torch.float32
                ),
            },
            "wrong_output_storage": lambda: {
                **inputs,
                "down_out": torch.empty(
                    (16, N + 1), device="cuda", dtype=torch.bfloat16
                )[:, 1:],
            },
        }
        for name, build in tensor_faults.items():
            records[name] = _expect_failure(
                name,
                lambda build=build: task07_contract.validate_contract(
                    build(), runtime
                ),
            )

        packed_a = (inputs["x_fp8"], inputs["x_scale"])
        packed_b = (inputs["weight_fp8"], inputs["weight_scale"])
        direct_faults = {
            "cpp_wrong_m": lambda: task07_one_sm_128._DEEP_GEMM.fp8_gemm_nt_task07_one_sm(
                (inputs["x_fp8"][:8], inputs["x_scale"][:8]),
                packed_b,
                torch.empty(
                    (8, N), device="cuda", dtype=torch.bfloat16
                ),
                128,
            ),
            "cpp_wrong_n": lambda: task07_one_sm_128._DEEP_GEMM.fp8_gemm_nt_task07_one_sm(
                packed_a,
                (
                    inputs["weight_fp8"][:4096],
                    inputs["weight_scale"][:4096],
                ),
                torch.empty(
                    (16, 4096), device="cuda", dtype=torch.bfloat16
                ),
                128,
            ),
            "cpp_wrong_output_dtype": lambda: task07_one_sm_128._DEEP_GEMM.fp8_gemm_nt_task07_one_sm(
                packed_a,
                packed_b,
                torch.empty(
                    (16, N), device="cuda", dtype=torch.float32
                ),
                128,
            ),
            "cpp_wrong_tile": lambda: task07_one_sm_128._DEEP_GEMM.fp8_gemm_nt_task07_one_sm(
                packed_a,
                packed_b,
                torch.empty(
                    (16, N), device="cuda", dtype=torch.bfloat16
                ),
                64,
            ),
        }
        for name, fn in direct_faults.items():
            records[name] = _expect_failure(name, fn)
        return {
            "passed": all(record["rejected"] for record in records.values()),
            "validated_canonical_contract": True,
            "records": records,
        }
    finally:
        runtime.close()


def run(output: Path) -> dict[str, Any]:
    import torch

    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible not in {"2", "3"}:
        raise RuntimeError(
            "Task 07 correctness must run under with_flexible_gpu.sh on "
            "physical GPU 2 or 3"
        )
    if "/07_dense_down_decode/" not in os.environ.get(
        "DG_JIT_CACHE_DIR", ""
    ):
        raise RuntimeError("Task 07 task-local DeepGEMM cache is required")
    if output.exists():
        raise RuntimeError(f"refusing to overwrite {output}")

    buckets = {
        f"m{m}": _leaf_adversarial(torch, m) for m in M_VALUES
    }
    downstream = _downstream_matrix(torch)
    faults = _fault_matrix(torch)
    torch.cuda.synchronize()
    passed = bool(
        all(bucket["passed"] for bucket in buckets.values())
        and downstream["passed"]
        and faults["passed"]
    )
    return {
        "schema": "glm52_task07_correctness_v1",
        "created_utc": utc_now(),
        "task": 7,
        "passed": passed,
        "correctness_contract": (
            "bitwise exact versus stock for A1 and valid B1; exact anomaly "
            "positions; exact output ABI/ownership; immutable inputs/scales"
        ),
        "setup_controls": {
            "physical_gpu": int(visible),
            "cuda_visible_devices": visible,
            "SGLANG_JIT_DEEPGEMM_PRECOMPILE": os.environ.get(
                "SGLANG_JIT_DEEPGEMM_PRECOMPILE"
            ),
            "DG_JIT_CACHE_DIR": os.environ.get("DG_JIT_CACHE_DIR"),
            "SGLANG_DG_CACHE_DIR": os.environ.get(
                "SGLANG_DG_CACHE_DIR"
            ),
            "TRITON_CACHE_DIR": os.environ.get("TRITON_CACHE_DIR"),
            "TORCH_EXTENSIONS_DIR": os.environ.get(
                "TORCH_EXTENSIONS_DIR"
            ),
        },
        "hardware": collect_hardware_provenance(
            torch, torch.device("cuda", 0)
        ),
        "buckets": buckets,
        "downstream": downstream,
        "fault_matrix": faults,
        "artifacts": [
            file_artifact(f"task07_source_{index:02d}", path)
            for index, path in enumerate(
                (
                    Path(__file__).resolve(),
                    Path(task07_contract.__file__).resolve(),
                    Path(task07_fixed_nk.__file__).resolve(),
                    Path(task07_one_sm_128.__file__).resolve(),
                    *SOURCE_ARTIFACTS,
                )
            )
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.expanduser().resolve()
    document = run(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "passed": document["passed"],
                "buckets": {
                    name: record["passed"]
                    for name, record in document["buckets"].items()
                },
                "downstream": document["downstream"]["passed"],
                "fault_matrix": document["fault_matrix"]["passed"],
            },
            sort_keys=True,
        )
    )
    return 0 if document["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
