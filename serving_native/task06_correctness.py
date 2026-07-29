#!/usr/bin/env python3
"""Adversarial correctness, graph, ownership, and fault gates for Task 06."""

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

from serving_native.candidates import task06_one_sm as candidate
from serving_native.candidates.task06_deep_gemm import (
    STAGED_EXTENSION,
    SOURCE_ARTIFACTS,
)
from serving_native.contract_v2 import (
    collect_hardware_provenance,
    git_repository,
    graph_forbidden_nodes,
    inspect_cuda_graph,
    sha256_file,
    utc_now,
)
from serving_native.runner import Runtime
from serving_native.workloads import get_workload

M_VALUES = (16, 32)
K = 6144
MERGED_N = 4096
FUSED_N = 2048
PACKED_SCALE_WORDS = 12
SCALE_GROUPS = 48
RTOL = 2e-2
ATOL = 2e-2


def _calc_diff(torch: Any, reference: Any, value: Any) -> float:
    reference_f = reference.double()
    value_f = value.double()
    denominator = (reference_f.square() + value_f.square()).sum()
    if float(denominator.item()) == 0.0:
        return 0.0
    return float(
        (1.0 - 2.0 * (reference_f * value_f).sum() / denominator).item()
    )


def _tensor_stats(torch: Any, reference: Any, value: Any) -> dict[str, Any]:
    reference_f = reference.float()
    value_f = value.float()
    ref_nan = torch.isnan(reference_f)
    value_nan = torch.isnan(value_f)
    ref_posinf = torch.isposinf(reference_f)
    value_posinf = torch.isposinf(value_f)
    ref_neginf = torch.isneginf(reference_f)
    value_neginf = torch.isneginf(value_f)
    anomaly_positions_equal = bool(
        torch.equal(ref_nan, value_nan)
        and torch.equal(ref_posinf, value_posinf)
        and torch.equal(ref_neginf, value_neginf)
    )
    finite = torch.isfinite(reference_f) & torch.isfinite(value_f)
    if bool(finite.any().item()):
        absolute = (reference_f[finite] - value_f[finite]).abs()
        relative = absolute / reference_f[finite].abs().clamp_min(1e-7)
        max_abs = float(absolute.max().item())
        max_rel = float(relative.max().item())
        mean_abs = float(absolute.mean().item())
    else:
        max_abs = max_rel = mean_abs = 0.0
    allclose = bool(
        torch.allclose(
            reference_f,
            value_f,
            rtol=RTOL,
            atol=ATOL,
            equal_nan=False,
        )
    )
    calc_diff = (
        _calc_diff(torch, reference_f, value_f)
        if bool(torch.isfinite(reference_f).all().item())
        and bool(torch.isfinite(value_f).all().item())
        else None
    )
    return {
        "passes_production_tolerance": anomaly_positions_equal and allclose,
        "anomaly_positions_equal": anomaly_positions_equal,
        "allclose_rtol_2e_2_atol_2e_2": allclose,
        "calc_diff": calc_diff,
        "max_abs": max_abs,
        "max_rel": max_rel,
        "mean_abs": mean_abs,
        "bitwise": bool(torch.equal(reference, value)),
        "mismatch_elements": int(torch.count_nonzero(reference != value).item()),
        "reference": {
            "dtype": str(reference.dtype),
            "shape": list(reference.shape),
            "stride": list(reference.stride()),
            "storage_offset": int(reference.storage_offset()),
        },
        "candidate": {
            "dtype": str(value.dtype),
            "shape": list(value.shape),
            "stride": list(value.stride()),
            "storage_offset": int(value.storage_offset()),
        },
    }


def _output_contract(tensor: Any, expected_shape: tuple[int, int]) -> dict[str, Any]:
    return {
        "dtype": str(tensor.dtype),
        "shape": list(tensor.shape),
        "stride": list(tensor.stride()),
        "storage_offset": int(tensor.storage_offset()),
        "pointer": int(tensor.data_ptr()),
        "passes": (
            str(tensor.dtype) == "torch.bfloat16"
            and tuple(tensor.shape) == expected_shape
            and tuple(tensor.stride()) == (expected_shape[1], 1)
            and tensor.storage_offset() == 0
        ),
    }


def _poison(torch: Any, *outputs: Any) -> None:
    for output in outputs:
        output.fill_(float("nan"))
    torch.cuda.synchronize()
    if not all(bool(torch.isnan(output).all().item()) for output in outputs):
        raise AssertionError("output poison was not observable")


def _run_pair(
    torch: Any,
    stock: Any,
    sgl_kernel: Any,
    inputs: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    m = inputs["x_fp8"].shape[0]
    packed_a = (inputs["x_fp8"], inputs["x_scale"])
    packed_b = (inputs["weight_fp8"], inputs["weight_scale"])
    stock_gate = torch.empty(
        (m, MERGED_N), device="cuda", dtype=torch.bfloat16
    )
    candidate_gate = torch.empty_like(stock_gate)
    stock_swiglu = torch.empty(
        (m, FUSED_N), device="cuda", dtype=torch.bfloat16
    )
    candidate_swiglu = torch.empty_like(stock_swiglu)
    _poison(
        torch,
        stock_gate,
        candidate_gate,
        stock_swiglu,
        candidate_swiglu,
    )
    pointers = {
        "candidate_gate_before": int(candidate_gate.data_ptr()),
        "candidate_swiglu_before": int(candidate_swiglu.data_ptr()),
    }
    stock.fp8_gemm_nt(
        packed_a,
        packed_b,
        stock_gate,
        compiled_dims="nk",
    )
    candidate._DEEP_GEMM.fp8_gemm_nt_task06_one_sm(
        packed_a,
        packed_b,
        candidate_gate,
    )
    sgl_kernel.silu_and_mul(stock_gate, stock_swiglu)
    candidate._DEEP_GEMM.fp8_gemm_nt_task06_gated_dual(
        packed_a,
        packed_b,
        candidate_swiglu,
    )
    torch.cuda.synchronize()
    record = {
        "b1": _tensor_stats(torch, stock_gate, candidate_gate),
        "b2": _tensor_stats(torch, stock_swiglu, candidate_swiglu),
        "output_contracts": {
            "b1": _output_contract(candidate_gate, (m, MERGED_N)),
            "b2": _output_contract(candidate_swiglu, (m, FUSED_N)),
        },
        "poison_cleared": {
            "b1": bool(torch.isfinite(candidate_gate).all().item()),
            "b2": bool(torch.isfinite(candidate_swiglu).all().item()),
        },
        "caller_output_ownership": {
            "b1_pointer_stable": (
                pointers["candidate_gate_before"] == candidate_gate.data_ptr()
            ),
            "b2_pointer_stable": (
                pointers["candidate_swiglu_before"] == candidate_swiglu.data_ptr()
            ),
        },
    }
    outputs = {
        "stock_gate": stock_gate.clone(),
        "candidate_gate": candidate_gate.clone(),
        "stock_swiglu": stock_swiglu.clone(),
        "candidate_swiglu": candidate_swiglu.clone(),
    }
    return record, outputs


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


def _graph_capture(
    torch: Any,
    fn: Callable[[], None],
    output: Any,
) -> dict[str, Any]:
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        fn()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(graph, stream=stream):
        fn()
    stream.synchronize()
    details = inspect_cuda_graph(int(graph.raw_cuda_graph()))
    return {
        "graph": graph,
        "stream": stream,
        "output": output,
        "output_pointer": int(output.data_ptr()),
        "details": details,
    }


def _graph_replay(torch: Any, capture: dict[str, Any]) -> Any:
    output = capture["output"]
    output.fill_(float("nan"))
    torch.cuda.synchronize()
    poison_visible = bool(torch.isnan(output).all().item())
    with torch.cuda.stream(capture["stream"]):
        capture["graph"].replay()
    capture["stream"].synchronize()
    return output.clone(), poison_visible


def _graph_matrix(
    torch: Any,
    stock: Any,
    sgl_kernel: Any,
    inputs: dict[str, Any],
) -> dict[str, Any]:
    m = inputs["x_fp8"].shape[0]
    packed_a = (inputs["x_fp8"], inputs["x_scale"])
    packed_b = (inputs["weight_fp8"], inputs["weight_scale"])
    stock_gate_b1 = torch.empty(
        (m, MERGED_N), device="cuda", dtype=torch.bfloat16
    )
    candidate_gate_b1 = torch.empty_like(stock_gate_b1)
    stock_gate_b2 = torch.empty_like(stock_gate_b1)
    stock_swiglu = torch.empty(
        (m, FUSED_N), device="cuda", dtype=torch.bfloat16
    )
    candidate_swiglu = torch.empty_like(stock_swiglu)

    captures = {
        "b1_stock": _graph_capture(
            torch,
            lambda: stock.fp8_gemm_nt(
                packed_a, packed_b, stock_gate_b1, compiled_dims="nk"
            ),
            stock_gate_b1,
        ),
        "b1_candidate": _graph_capture(
            torch,
            lambda: candidate._DEEP_GEMM.fp8_gemm_nt_task06_one_sm(
                packed_a, packed_b, candidate_gate_b1
            ),
            candidate_gate_b1,
        ),
        "b2_stock": _graph_capture(
            torch,
            lambda: (
                stock.fp8_gemm_nt(
                    packed_a, packed_b, stock_gate_b2, compiled_dims="nk"
                ),
                sgl_kernel.silu_and_mul(stock_gate_b2, stock_swiglu),
            ),
            stock_swiglu,
        ),
        "b2_candidate": _graph_capture(
            torch,
            lambda: candidate._DEEP_GEMM.fp8_gemm_nt_task06_gated_dual(
                packed_a, packed_b, candidate_swiglu
            ),
            candidate_swiglu,
        ),
    }

    original_x = inputs["x_fp8"][0, :128].clone()
    original_scale = inputs["x_scale"][:, 0].clone()
    inputs["x_fp8"][0, :128].copy_(
        (-inputs["x_fp8"][0, :128].float()).to(torch.float8_e4m3fn)
    )
    inputs["x_scale"][:, 0].copy_(
        _mutate_packed_byte(torch, inputs["x_scale"][:, 0], 0)
    )
    torch.cuda.synchronize()

    replayed: dict[str, Any] = {}
    poison: dict[str, bool] = {}
    deterministic: dict[str, bool] = {}
    for name, capture in captures.items():
        first, first_poison = _graph_replay(torch, capture)
        second, second_poison = _graph_replay(torch, capture)
        replayed[name] = first
        poison[name] = first_poison and second_poison
        deterministic[name] = bool(torch.equal(first, second))

    inputs["x_fp8"][0, :128].copy_(original_x)
    inputs["x_scale"][:, 0].copy_(original_scale)
    torch.cuda.synchronize()

    rendered: dict[str, Any] = {}
    default_stream_id = int(torch.cuda.default_stream().cuda_stream)
    for name, capture in captures.items():
        details = capture["details"]
        rendered[name] = {
            **details,
            "stream_id": int(capture["stream"].cuda_stream),
            "non_default_stream": (
                int(capture["stream"].cuda_stream) != default_stream_id
            ),
            "output_pointer_stable": (
                capture["output_pointer"] == capture["output"].data_ptr()
            ),
            "output_poison_replayed": poison[name],
            "deterministic_replay": deterministic[name],
            "forbidden_nodes": graph_forbidden_nodes(details["nodes"]),
        }
    return {
        "captures": rendered,
        "mutated_input_replay": {
            "b1": _tensor_stats(
                torch, replayed["b1_stock"], replayed["b1_candidate"]
            ),
            "b2": _tensor_stats(
                torch, replayed["b2_stock"], replayed["b2_candidate"]
            ),
        },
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


def _fault_matrix(
    torch: Any,
    inputs: dict[str, Any],
    runtime: Runtime,
) -> dict[str, Any]:
    m = inputs["x_fp8"].shape[0]
    packed_a = (inputs["x_fp8"], inputs["x_scale"])
    packed_b = (inputs["weight_fp8"], inputs["weight_scale"])
    b1 = candidate._DEEP_GEMM.fp8_gemm_nt_task06_one_sm
    b2 = candidate._DEEP_GEMM.fp8_gemm_nt_task06_gated_dual
    failures = {
        "b1_unsupported_m8": lambda: b1(
            (inputs["x_fp8"][:8], inputs["x_scale"][:8]),
            packed_b,
            torch.empty((8, MERGED_N), device="cuda", dtype=torch.bfloat16),
        ),
        "b2_unsupported_m8": lambda: b2(
            (inputs["x_fp8"][:8], inputs["x_scale"][:8]),
            packed_b,
            torch.empty((8, FUSED_N), device="cuda", dtype=torch.bfloat16),
        ),
        "b1_wrong_n": lambda: b1(
            packed_a,
            (inputs["weight_fp8"][:3968], inputs["weight_scale"][:3968]),
            torch.empty((m, 3968), device="cuda", dtype=torch.bfloat16),
        ),
        "b2_wrong_n": lambda: b2(
            packed_a,
            (inputs["weight_fp8"][:3968], inputs["weight_scale"][:3968]),
            torch.empty((m, FUSED_N), device="cuda", dtype=torch.bfloat16),
        ),
        "b1_wrong_k": lambda: b1(
            (inputs["x_fp8"][:, :6016], inputs["x_scale"][:, :11]),
            (inputs["weight_fp8"][:, :6016], inputs["weight_scale"][:, :11]),
            torch.empty((m, MERGED_N), device="cuda", dtype=torch.bfloat16),
        ),
        "b2_wrong_k": lambda: b2(
            (inputs["x_fp8"][:, :6016], inputs["x_scale"][:, :11]),
            (inputs["weight_fp8"][:, :6016], inputs["weight_scale"][:, :11]),
            torch.empty((m, FUSED_N), device="cuda", dtype=torch.bfloat16),
        ),
        "b1_wrong_output_dtype": lambda: b1(
            packed_a,
            packed_b,
            torch.empty((m, MERGED_N), device="cuda", dtype=torch.float32),
        ),
        "b2_wrong_output_dtype": lambda: b2(
            packed_a,
            packed_b,
            torch.empty((m, FUSED_N), device="cuda", dtype=torch.float32),
        ),
        "b1_wrong_output_stride": lambda: b1(
            packed_a,
            packed_b,
            torch.empty(
                (MERGED_N, m), device="cuda", dtype=torch.bfloat16
            ).t(),
        ),
        "b2_wrong_output_storage_offset": lambda: b2(
            packed_a,
            packed_b,
            torch.empty(
                (m, FUSED_N + 1), device="cuda", dtype=torch.bfloat16
            )[:, 1:],
        ),
        "b1_wrong_input_dtype": lambda: b1(
            (inputs["x_bf16"], inputs["x_scale"]),
            packed_b,
            torch.empty((m, MERGED_N), device="cuda", dtype=torch.bfloat16),
        ),
        "b2_wrong_scale_dtype": lambda: b2(
            (inputs["x_fp8"], inputs["x_scale"].float()),
            packed_b,
            torch.empty((m, FUSED_N), device="cuda", dtype=torch.bfloat16),
        ),
        "b1_wrong_scale_stride": lambda: b1(
            (inputs["x_fp8"], inputs["x_scale"].contiguous()),
            packed_b,
            torch.empty((m, MERGED_N), device="cuda", dtype=torch.bfloat16),
        ),
        "b2_wrong_weight_scale_stride": lambda: b2(
            packed_a,
            (
                inputs["weight_fp8"],
                inputs["weight_scale"].contiguous(),
            ),
            torch.empty((m, FUSED_N), device="cuda", dtype=torch.bfloat16),
        ),
    }
    records = {name: _expect_failure(name, fn) for name, fn in failures.items()}

    metadata_faults = {
        "early_dense_layer_kind": {"layer_kind": "early_dense"},
        "routed_weight_identity": {"weight_identity": "routed_grouped_w13"},
        "fused_shared_mode": {"fused_shared_mode": True},
        "swapped_weight_order": {"weight_order": ["up", "gate"]},
        "clamped_activation": {"activation_clamp": 7.0},
        "unsupported_n24576": {"n": 24576},
        "unsupported_prefix": {"boundary": "early_dense_gate_up"},
        "unsupported_semantic_mode": {"semantic_mode": "waterfill_fused_shared"},
        "unsupported_overlap_arguments": {
            "overlap_contract": "internal_sbo_signal_arguments"
        },
    }
    for name, changes in metadata_faults.items():
        fake_workload = copy.deepcopy(runtime.workload)
        fake_workload.params.update(changes)
        fake_runtime = SimpleNamespace(workload=fake_workload)
        records[f"host_{name}"] = _expect_failure(
            name,
            lambda fake_runtime=fake_runtime: candidate._validate_contract(
                inputs, fake_runtime
            ),
        )
    return {
        "records": records,
        "all_rejected_before_candidate_kernel": all(
            item["rejected"] for item in records.values()
        ),
    }


def _restore(inputs: dict[str, Any], originals: dict[str, Any]) -> None:
    for name, value in originals.items():
        inputs[name].copy_(value)


def _run_m(torch: Any, stock: Any, sgl_kernel: Any, m: int) -> dict[str, Any]:
    workload = get_workload(f"shared_gate_up_leaf_decode_m{m}")
    runtime = Runtime(workload)
    try:
        inputs = runtime.build_inputs()
        runtime._active_inputs = inputs
        immutable_names = ("x_bf16", "x_fp8", "x_scale", "weight_fp8", "weight_scale")
        originals = {name: inputs[name].clone() for name in immutable_names}
        cases: dict[str, Any] = {}

        random_record, random_outputs = _run_pair(
            torch, stock, sgl_kernel, inputs
        )
        cases["production_random"] = random_record

        x_zero = torch.zeros(
            (m, K), device="cuda", dtype=torch.bfloat16
        )
        _quantize_into(torch, inputs, x_zero)
        cases["zero"], _ = _run_pair(torch, stock, sgl_kernel, inputs)

        ramp = torch.linspace(
            -4.0, 4.0, K, device="cuda", dtype=torch.float32
        ).to(torch.bfloat16)
        x_ramp = ramp.unsqueeze(0).repeat(m, 1)
        _quantize_into(torch, inputs, x_ramp)
        cases["signed_ramp"], _ = _run_pair(torch, stock, sgl_kernel, inputs)

        extreme = torch.linspace(
            -96.0, 96.0, K, device="cuda", dtype=torch.float32
        ).to(torch.bfloat16)
        x_extreme = extreme.unsqueeze(0).repeat(m, 1)
        _quantize_into(torch, inputs, x_extreme)
        cases["extreme_finite"], _ = _run_pair(
            torch, stock, sgl_kernel, inputs
        )

        _restore(inputs, originals)
        inputs["x_fp8"].zero_()
        inputs["weight_fp8"].zero_()
        inputs["x_scale"].fill_(0x7F7F7F7F)
        inputs["weight_scale"].fill_(0x7F7F7F7F)
        inputs["x_fp8"][:, 0].fill_(1.0)
        transition = torch.linspace(
            -16.0, 16.0, FUSED_N, device="cuda", dtype=torch.float32
        ).to(torch.float8_e4m3fn)
        inputs["weight_fp8"][:FUSED_N, 0].copy_(transition)
        inputs["weight_fp8"][FUSED_N:, 0].fill_(1.0)
        transition_record, transition_outputs = _run_pair(
            torch, stock, sgl_kernel, inputs
        )
        transition_record["selected_swiglu_values"] = {
            str(index): {
                "stock": float(
                    transition_outputs["stock_swiglu"][0, index].float().item()
                ),
                "candidate": float(
                    transition_outputs["candidate_swiglu"][0, index]
                    .float()
                    .item()
                ),
            }
            for index in (0, 1, 127, 1023, 2047)
        }
        cases["silu_transition"] = transition_record

        inputs["x_fp8"].zero_()
        inputs["weight_fp8"].zero_()
        inputs["x_scale"].fill_(0x7F7F7F7F)
        inputs["weight_scale"].fill_(0x7F7F7F7F)
        inputs["x_fp8"][:, 0].fill_(448.0)
        inputs["weight_fp8"][:FUSED_N, 0].fill_(448.0)
        inputs["weight_fp8"][:FUSED_N:2, 0].fill_(-448.0)
        inputs["weight_fp8"][FUSED_N:, 0].fill_(448.0)
        cases["saturation_prone"], _ = _run_pair(
            torch, stock, sgl_kernel, inputs
        )

        _restore(inputs, originals)
        torch.cuda.synchronize()
        activation_scale_groups: dict[str, Any] = {}
        for group in range(SCALE_GROUPS):
            word, byte = divmod(group, 4)
            original_column = inputs["x_scale"][:, word].clone()
            inputs["x_scale"][:, word].copy_(
                _mutate_packed_byte(
                    torch, inputs["x_scale"][:, word], byte
                )
            )
            record, outputs = _run_pair(torch, stock, sgl_kernel, inputs)
            activation_scale_groups[str(group)] = {
                "b1": record["b1"],
                "b2": record["b2"],
                "candidate_output_changed": not bool(
                    torch.equal(
                        outputs["candidate_swiglu"],
                        random_outputs["candidate_swiglu"],
                    )
                ),
            }
            inputs["x_scale"][:, word].copy_(original_column)
        cases["activation_scale_groups_0_through_47"] = activation_scale_groups

        weight_scale_groups: dict[str, Any] = {}
        for half_name, row_slice in (
            ("gate", slice(0, FUSED_N)),
            ("up", slice(FUSED_N, MERGED_N)),
        ):
            half_records: dict[str, Any] = {}
            for group in range(SCALE_GROUPS):
                word, byte = divmod(group, 4)
                original_column = inputs["weight_scale"][
                    row_slice, word
                ].clone()
                inputs["weight_scale"][row_slice, word].copy_(
                    _mutate_packed_byte(
                        torch,
                        inputs["weight_scale"][row_slice, word],
                        byte,
                    )
                )
                record, outputs = _run_pair(
                    torch, stock, sgl_kernel, inputs
                )
                half_records[str(group)] = {
                    "b1": record["b1"],
                    "b2": record["b2"],
                    "candidate_output_changed": not bool(
                        torch.equal(
                            outputs["candidate_swiglu"],
                            random_outputs["candidate_swiglu"],
                        )
                    ),
                }
                inputs["weight_scale"][row_slice, word].copy_(original_column)
            weight_scale_groups[half_name] = half_records
        cases["weight_scale_groups_gate_and_up"] = weight_scale_groups

        weight_tiles: dict[str, Any] = {}
        for name, rows in (
            ("gate_first_tile", slice(0, 128)),
            ("gate_last_tile", slice(1920, 2048)),
            ("up_first_tile", slice(2048, 2176)),
            ("up_last_tile", slice(3968, 4096)),
        ):
            original_tile = inputs["weight_fp8"][rows, :128].clone()
            inputs["weight_fp8"][rows, :128].copy_(
                (-inputs["weight_fp8"][rows, :128].float()).to(
                    torch.float8_e4m3fn
                )
            )
            record, outputs = _run_pair(torch, stock, sgl_kernel, inputs)
            weight_tiles[name] = {
                "b1": record["b1"],
                "b2": record["b2"],
                "candidate_output_changed": not bool(
                    torch.equal(
                        outputs["candidate_swiglu"],
                        random_outputs["candidate_swiglu"],
                    )
                ),
            }
            inputs["weight_fp8"][rows, :128].copy_(original_tile)
        cases["first_last_gate_up_weight_tiles"] = weight_tiles

        _restore(inputs, originals)
        repeated_output = torch.empty(
            (m, FUSED_N), device="cuda", dtype=torch.bfloat16
        )
        candidate._DEEP_GEMM.fp8_gemm_nt_task06_gated_dual(
            (inputs["x_fp8"], inputs["x_scale"]),
            (inputs["weight_fp8"], inputs["weight_scale"]),
            repeated_output,
        )
        first_replay = repeated_output.clone()
        original_x_tile = inputs["x_fp8"][:, :128].clone()
        original_scale_column = inputs["x_scale"][:, 0].clone()
        inputs["x_fp8"][:, :128].copy_(
            (-inputs["x_fp8"][:, :128].float()).to(torch.float8_e4m3fn)
        )
        inputs["x_scale"][:, 0].copy_(
            _mutate_packed_byte(torch, inputs["x_scale"][:, 0], 3)
        )
        _poison(torch, repeated_output)
        candidate._DEEP_GEMM.fp8_gemm_nt_task06_gated_dual(
            (inputs["x_fp8"], inputs["x_scale"]),
            (inputs["weight_fp8"], inputs["weight_scale"]),
            repeated_output,
        )
        changed_candidate = repeated_output.clone()
        changed_stock_gate = torch.empty(
            (m, MERGED_N), device="cuda", dtype=torch.bfloat16
        )
        changed_stock = torch.empty_like(repeated_output)
        stock.fp8_gemm_nt(
            (inputs["x_fp8"], inputs["x_scale"]),
            (inputs["weight_fp8"], inputs["weight_scale"]),
            changed_stock_gate,
            compiled_dims="nk",
        )
        sgl_kernel.silu_and_mul(changed_stock_gate, changed_stock)
        torch.cuda.synchronize()
        inputs["x_fp8"][:, :128].copy_(original_x_tile)
        inputs["x_scale"][:, 0].copy_(original_scale_column)
        cases["repeated_changed_input_and_scale"] = {
            "fresh_output": not bool(
                torch.equal(first_replay, changed_candidate)
            ),
            "changed_call": _tensor_stats(
                torch, changed_stock, changed_candidate
            ),
        }

        _restore(inputs, originals)
        graph_matrix = _graph_matrix(torch, stock, sgl_kernel, inputs)

        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            nondefault_record, _ = _run_pair(
                torch, stock, sgl_kernel, inputs
            )
        stream.synchronize()
        nondefault_record["stream_id"] = int(stream.cuda_stream)
        nondefault_record["default_stream_id"] = int(
            torch.cuda.default_stream().cuda_stream
        )
        nondefault_record["non_default_stream"] = (
            nondefault_record["stream_id"]
            != nondefault_record["default_stream_id"]
        )

        producer = torch.cuda.Stream()
        sbo_lane = torch.cuda.Stream()
        producer_event = torch.cuda.Event()
        with torch.cuda.stream(producer):
            inputs["x_fp8"].copy_(originals["x_fp8"])
            producer_event.record()
        sbo_output = torch.empty(
            (m, FUSED_N), device="cuda", dtype=torch.bfloat16
        )
        with torch.cuda.stream(sbo_lane):
            sbo_lane.wait_event(producer_event)
            candidate._DEEP_GEMM.fp8_gemm_nt_task06_gated_dual(
                (inputs["x_fp8"], inputs["x_scale"]),
                (inputs["weight_fp8"], inputs["weight_scale"]),
                sbo_output,
            )
        sbo_lane.synchronize()
        sbo_reference_gate = torch.empty(
            (m, MERGED_N), device="cuda", dtype=torch.bfloat16
        )
        sbo_reference = torch.empty_like(sbo_output)
        stock.fp8_gemm_nt(
            (inputs["x_fp8"], inputs["x_scale"]),
            (inputs["weight_fp8"], inputs["weight_scale"]),
            sbo_reference_gate,
            compiled_dims="nk",
        )
        sgl_kernel.silu_and_mul(sbo_reference_gate, sbo_reference)
        torch.cuda.synchronize()
        sbo_diagnostic = {
            "classification": (
                "synthetic alternate-stream diagnostic only; not the "
                "unavailable checkpoint-backed TP8 SBO acceptance lane"
            ),
            "producer_stream": int(producer.cuda_stream),
            "consumer_stream": int(sbo_lane.cuda_stream),
            "event_dependency": True,
            "candidate_matches_stock": _tensor_stats(
                torch, sbo_reference, sbo_output
            ),
        }

        torch.cuda.synchronize()
        allocation_before = int(torch.cuda.memory_allocated())
        no_intermediate_output = torch.empty(
            (m, FUSED_N), device="cuda", dtype=torch.bfloat16
        )
        allocation_with_output = int(torch.cuda.memory_allocated())
        candidate._DEEP_GEMM.fp8_gemm_nt_task06_gated_dual(
            (inputs["x_fp8"], inputs["x_scale"]),
            (inputs["weight_fp8"], inputs["weight_scale"]),
            no_intermediate_output,
        )
        torch.cuda.synchronize()
        allocation_after = int(torch.cuda.memory_allocated())
        forbidden_intermediate = {
            "api_output_shape": [m, FUSED_N],
            "bf16_n4096_argument_or_return": False,
            "activation_helper_launch_in_candidate_graph": any(
                "silu" in str(node.get("kernel", "")).lower()
                or "act_and_mul" in str(node.get("kernel", "")).lower()
                for node in graph_matrix["captures"]["b2_candidate"]["nodes"]
            ),
            "allocated_bytes_before_output": allocation_before,
            "allocated_bytes_with_output": allocation_with_output,
            "allocated_bytes_after_kernel": allocation_after,
            "kernel_added_persistent_tensor_bytes": (
                allocation_after - allocation_with_output
            ),
        }

        down_generator = torch.Generator(device="cuda")
        down_generator.manual_seed(20260729 + m)
        down_weight = torch.randn(
            (K, FUSED_N),
            device="cuda",
            dtype=torch.bfloat16,
            generator=down_generator,
        ) * (FUSED_N**-0.5)
        down_reference = torch.nn.functional.linear(
            random_outputs["stock_swiglu"], down_weight
        )
        down_candidate = torch.nn.functional.linear(
            random_outputs["candidate_swiglu"], down_weight
        )
        torch.cuda.synchronize()
        down_consumer = _tensor_stats(
            torch, down_reference, down_candidate
        )

        fault_matrix = _fault_matrix(torch, inputs, runtime)

        _restore(inputs, originals)
        torch.cuda.synchronize()
        inputs_restored = {
            name: bool(torch.equal(inputs[name], original))
            for name, original in originals.items()
        }

        all_case_records = [
            cases[name]
            for name in (
                "production_random",
                "zero",
                "signed_ramp",
                "extreme_finite",
                "silu_transition",
                "saturation_prone",
            )
        ]
        scalar_cases_pass = all(
            item["b1"]["passes_production_tolerance"]
            and item["b2"]["passes_production_tolerance"]
            and item["output_contracts"]["b1"]["passes"]
            and item["output_contracts"]["b2"]["passes"]
            and all(item["poison_cleared"].values())
            and all(item["caller_output_ownership"].values())
            for item in all_case_records
        )
        scale_groups_pass = all(
            record[route]["passes_production_tolerance"]
            for matrix in (
                activation_scale_groups,
                weight_scale_groups["gate"],
                weight_scale_groups["up"],
            )
            for record in matrix.values()
            for route in ("b1", "b2")
        )
        tiles_pass = all(
            record[route]["passes_production_tolerance"]
            for record in weight_tiles.values()
            for route in ("b1", "b2")
        )
        graphs_pass = (
            graph_matrix["mutated_input_replay"]["b1"][
                "passes_production_tolerance"
            ]
            and graph_matrix["mutated_input_replay"]["b2"][
                "passes_production_tolerance"
            ]
            and all(
                capture["non_default_stream"]
                and capture["output_pointer_stable"]
                and capture["output_poison_replayed"]
                and capture["deterministic_replay"]
                and not capture["forbidden_nodes"]
                for capture in graph_matrix["captures"].values()
            )
        )
        passed = bool(
            scalar_cases_pass
            and scale_groups_pass
            and tiles_pass
            and cases["repeated_changed_input_and_scale"]["fresh_output"]
            and cases["repeated_changed_input_and_scale"]["changed_call"][
                "passes_production_tolerance"
            ]
            and nondefault_record["non_default_stream"]
            and nondefault_record["b1"]["passes_production_tolerance"]
            and nondefault_record["b2"]["passes_production_tolerance"]
            and graphs_pass
            and not forbidden_intermediate[
                "activation_helper_launch_in_candidate_graph"
            ]
            and forbidden_intermediate[
                "kernel_added_persistent_tensor_bytes"
            ]
            == 0
            and down_consumer["passes_production_tolerance"]
            and fault_matrix["all_rejected_before_candidate_kernel"]
            and all(inputs_restored.values())
        )
        return {
            "m": m,
            "passed": passed,
            "cases": cases,
            "graph_matrix": graph_matrix,
            "non_default_stream_eager": nondefault_record,
            "sbo_alternate_stream_diagnostic": sbo_diagnostic,
            "forbidden_intermediate": forbidden_intermediate,
            "down_consumer": down_consumer,
            "fault_matrix": fault_matrix,
            "inputs_weights_scales_restored_exactly": inputs_restored,
            "gate_summary": {
                "scalar_cases_pass": scalar_cases_pass,
                "all_48_activation_scale_groups_pass": scale_groups_pass
                and len(activation_scale_groups) == SCALE_GROUPS,
                "all_48_gate_scale_groups_pass": scale_groups_pass
                and len(weight_scale_groups["gate"]) == SCALE_GROUPS,
                "all_48_up_scale_groups_pass": scale_groups_pass
                and len(weight_scale_groups["up"]) == SCALE_GROUPS,
                "first_last_gate_up_tiles_pass": tiles_pass,
                "graphs_pass": graphs_pass,
                "faults_fail_closed": fault_matrix[
                    "all_rejected_before_candidate_kernel"
                ],
            },
        }
    finally:
        runtime.close()


def run() -> dict[str, Any]:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Task 06 correctness requires a leased B200")
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        raise RuntimeError(
            "run Task 06 correctness only through with_flexible_gpu.sh"
        )
    if os.environ.get("SGLANG_JIT_DEEPGEMM_PRECOMPILE", "").lower() not in {
        "0",
        "false",
        "no",
    }:
        raise RuntimeError(
            "Task 06 forbids the broad all-M setup sweep; set "
            "SGLANG_JIT_DEEPGEMM_PRECOMPILE=0"
        )
    torch.cuda.set_device(0)
    device = torch.device("cuda", 0)

    import deep_gemm as stock
    import sgl_kernel

    buckets = {
        f"m{m}": _run_m(torch, stock, sgl_kernel, m) for m in M_VALUES
    }
    passed = all(bucket["passed"] for bucket in buckets.values())
    return {
        "schema": "glm52_task06_correctness_v1",
        "created_utc": utc_now(),
        "task": 6,
        "passed": passed,
        "timing_samples_collected": False,
        "promotional_buckets": {
            "m16": {"m": 16, "n": MERGED_N, "k": K, "fused_n": FUSED_N},
            "m32": {"m": 32, "n": MERGED_N, "k": K, "fused_n": FUSED_N},
        },
        "semantic_contract": {
            "caller_input": "BF16 at apply/prefix; production FP8 E4M3 at leaf",
            "scales": "packed int32 UE8M0 K128",
            "merged_weight_order": ["gate", "up"],
            "b1_output": "caller-owned BF16 [M,4096]",
            "b2_output": "caller-owned BF16 [M,2048]",
            "activation": "exact silu(gate) * up; no clamp or alpha",
            "layer_identity": "standalone GLM-5.2 shared expert",
        },
        "setup_controls": {
            "SGLANG_JIT_DEEPGEMM_PRECOMPILE": os.environ.get(
                "SGLANG_JIT_DEEPGEMM_PRECOMPILE"
            ),
            "broad_jit_sweep": False,
        },
        "buckets": buckets,
        "artifacts": [
            {
                "path": str(path.resolve()),
                "sha256": sha256_file(path.resolve()),
            }
            for path in (
                Path(__file__),
                Path(candidate.__file__),
                HERE / "runner.py",
                HERE / "workloads.py",
                STAGED_EXTENSION,
                *SOURCE_ARTIFACTS,
            )
            if path.is_file()
        ],
        "repositories": {
            "kernel_harness": git_repository(REPO_ROOT),
            "sglang": git_repository(SGLANG_ROOT),
        },
        "hardware": collect_hardware_provenance(torch, device),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.expanduser().resolve()
    if output.exists():
        raise RuntimeError(f"refusing to overwrite {output}")
    result = run()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "passed": result["passed"],
                "buckets": {
                    name: {
                        "passed": bucket["passed"],
                        "gate_summary": bucket["gate_summary"],
                    }
                    for name, bucket in result["buckets"].items()
                },
            },
            sort_keys=True,
        )
    )
    return 0 if result["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
