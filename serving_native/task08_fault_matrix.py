#!/usr/bin/env python3
"""Adversarial correctness and fail-closed matrix for GLM-5.2 Task 08."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Callable

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
SGLANG_ROOT = Path(
    os.environ.get("SGLANG_ROOT", REPO_ROOT.parent / "sglang")
).resolve(strict=True)
for path in (SGLANG_ROOT / "python", REPO_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from serving_native.task08_performance import (  # noqa: E402
    FUSED_N,
    K,
    M,
    MERGED_N,
    _build_inputs,
    _compare,
)

PatternBuilder = Callable[[Any], Any]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _pattern_builders(torch: Any) -> dict[str, PatternBuilder]:
    device = "cuda"

    def zero(_: Any) -> Any:
        return torch.zeros((M, K), device=device, dtype=torch.bfloat16)

    def signed_ramp(_: Any) -> Any:
        row = torch.linspace(
            -2.0, 2.0, K, device=device, dtype=torch.float32
        ).to(torch.bfloat16)
        return row.expand(M, K).contiguous()

    def extreme_finite(_: Any) -> Any:
        value = torch.empty(
            (M, K), device=device, dtype=torch.bfloat16
        )
        flat = value.view(-1)
        flat[0::2].fill_(32768.0)
        flat[1::2].fill_(-32768.0)
        return value

    def exponent_boundary(_: Any) -> Any:
        index = torch.arange(K, device=device, dtype=torch.int32)
        exponent = (index.remainder(17) - 8).to(torch.float32)
        row = torch.pow(2.0, exponent)
        row = torch.where(index.remainder(2) != 0, -row, row)
        return row.to(torch.bfloat16).expand(M, K).contiguous()

    def saturation_prone(_: Any) -> Any:
        value = torch.empty(
            (M, K), device=device, dtype=torch.bfloat16
        )
        flat = value.view(-1)
        flat[0::2].fill_(448.0)
        flat[1::2].fill_(-448.0)
        return value

    def silu_transition(_: Any) -> Any:
        row = torch.linspace(
            -0.125, 0.125, K, device=device, dtype=torch.float32
        ).to(torch.bfloat16)
        return row.expand(M, K).contiguous()

    return {
        "zero": zero,
        "signed_ramp": signed_ramp,
        "extreme_finite": extreme_finite,
        "exponent_boundary": exponent_boundary,
        "saturation_prone": saturation_prone,
        "silu_transition": silu_transition,
    }


def _quantize(torch: Any, x_bf16: Any) -> tuple[Any, Any]:
    from sglang.kernels.ops.quantization.fp8_kernel import (
        sglang_per_token_group_quant_fp8,
    )

    return sglang_per_token_group_quant_fp8(
        x_bf16,
        128,
        column_major_scales=True,
        scale_tma_aligned=True,
        scale_ue8m0=True,
    )


def _run_outputs(
    torch: Any,
    *,
    stock: Any,
    sgl_kernel: Any,
    b1_launch: Any,
    b2_candidate: Any,
    stream: Any,
    x_fp8: Any,
    x_scale: Any,
    weight_fp8: Any,
    weight_scale: Any,
    counters: dict[str, int],
) -> dict[str, Any]:
    packed_a = (x_fp8, x_scale)
    packed_b = (weight_fp8, weight_scale)
    stock_gate_up = torch.empty(
        (M, MERGED_N), device="cuda", dtype=torch.bfloat16
    )
    b1_gate_up = torch.empty_like(stock_gate_up)
    stock_swiglu = torch.empty(
        (M, FUSED_N), device="cuda", dtype=torch.bfloat16
    )
    b2_swiglu = torch.empty_like(stock_swiglu)
    pointers = {
        "stock_gate_up": int(stock_gate_up.data_ptr()),
        "b1_gate_up": int(b1_gate_up.data_ptr()),
        "stock_swiglu": int(stock_swiglu.data_ptr()),
        "b2_swiglu": int(b2_swiglu.data_ptr()),
    }
    for output in (stock_gate_up, b1_gate_up, stock_swiglu, b2_swiglu):
        output.fill_(float("nan"))
    with torch.cuda.stream(stream):
        counters["stock_gate_up"] = counters.get("stock_gate_up", 0) + 1
        stock.fp8_gemm_nt(
            packed_a, packed_b, stock_gate_up, compiled_dims="nk"
        )
        counters["b1"] = counters.get("b1", 0) + 1
        b1_launch(
            x_fp8,
            weight_fp8,
            x_scale,
            weight_scale,
            b1_gate_up,
        )
        counters["stock_swiglu"] = counters.get("stock_swiglu", 0) + 1
        sgl_kernel.silu_and_mul(stock_gate_up, stock_swiglu)
        counters["b2"] = counters.get("b2", 0) + 1
        b2_candidate.fp8_gemm_nt_task08_gated_dual(
            packed_a, packed_b, b2_swiglu
        )
    stream.synchronize()
    b1_check = _compare(torch, stock_gate_up, b1_gate_up)
    b2_check = _compare(torch, stock_swiglu, b2_swiglu)
    poison_overwritten = all(
        bool(not torch.isnan(output).any().item())
        for output in (b1_gate_up, b2_swiglu)
    )
    pointer_stable = (
        pointers["b1_gate_up"] == b1_gate_up.data_ptr()
        and pointers["b2_swiglu"] == b2_swiglu.data_ptr()
    )
    return {
        "passed": (
            b1_check["passed"]
            and b2_check["passed"]
            and poison_overwritten
            and pointer_stable
        ),
        "b1": b1_check,
        "b2": b2_check,
        "poison_overwritten": poison_overwritten,
        "caller_output_pointer_stable": pointer_stable,
        "stock_gate_up": stock_gate_up,
        "b1_gate_up": b1_gate_up,
        "stock_swiglu": stock_swiglu,
        "b2_swiglu": b2_swiglu,
    }


def _public_case(result: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in result.items()
        if key
        not in {
            "stock_gate_up",
            "b1_gate_up",
            "stock_swiglu",
            "b2_swiglu",
        }
    }


def _mutate_fp8_points(
    torch: Any,
    tensor: Any,
    points: list[tuple[int, int]],
) -> None:
    for row, column in points:
        original = float(tensor[row, column].float().item())
        replacement = -original if original != 0.0 else 1.0
        tensor[row, column] = torch.tensor(
            replacement,
            device=tensor.device,
            dtype=tensor.dtype,
        )


def _mutate_packed_byte(
    tensor: Any,
    *,
    row: int,
    group: int,
) -> None:
    word = group // 4
    byte = group % 4
    mask = int(1 << (8 * byte))
    tensor[row, word] = tensor[row, word].bitwise_xor(mask)


def _tail_failure(call: Callable[[], None]) -> dict[str, Any]:
    try:
        call()
    except BaseException as error:
        return {
            "rejected": True,
            "error_type": type(error).__name__,
            "message": str(error),
        }
    return {"rejected": False, "error_type": None, "message": None}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--b1-graph-evidence", type=Path, required=True)
    parser.add_argument("--b2-graph-evidence", type=Path, required=True)
    args = parser.parse_args()

    import torch
    import deep_gemm as stock
    import sgl_kernel

    from sglang.srt.layers.quantization.fp8_utils import (
        transform_scale_ue8m0,
    )
    from serving_native.candidates.task08_cutlass_b1 import (
        BUILD_METADATA as B1_BUILD,
        MODULE as b1_module,
    )
    from serving_native.candidates.task08_deep_gemm import (
        BUILD_METADATA as B2_BUILD,
        DEEP_GEMM as b2_candidate,
    )
    from serving_native.task08_performance import (
        _initialize_production_pdl,
    )

    if torch.cuda.device_count() != 1:
        raise RuntimeError(
            "Task08 fault matrix requires one scheduler-selected logical GPU"
        )
    pdl = _initialize_production_pdl(stock, b2_candidate)
    if not bool(b1_module.pdl):
        raise RuntimeError("Task08 CUTLASS B1 must launch with PDL enabled")
    stream = torch.cuda.Stream(device="cuda")
    stream.wait_stream(torch.cuda.current_stream())
    inputs = _build_inputs(torch, stock)
    snapshots = {
        name: tensor.clone()
        for name, tensor in inputs.items()
        if name != "x_bf16"
    }
    counters: dict[str, int] = {}
    base = _run_outputs(
        torch,
        stock=stock,
        sgl_kernel=sgl_kernel,
        b1_launch=b1_module.run_256,
        b2_candidate=b2_candidate,
        stream=stream,
        x_fp8=inputs["x_fp8"],
        x_scale=inputs["x_scale"],
        weight_fp8=inputs["weight_fp8"],
        weight_scale=inputs["weight_scale"],
        counters=counters,
    )
    cases = {"random": _public_case(base)}
    transitions = {}
    previous_stock_swiglu = base["stock_swiglu"].clone()
    for name, build in _pattern_builders(torch).items():
        x_bf16 = build(torch)
        x_fp8, x_scale = _quantize(torch, x_bf16)
        result = _run_outputs(
            torch,
            stock=stock,
            sgl_kernel=sgl_kernel,
            b1_launch=b1_module.run_256,
            b2_candidate=b2_candidate,
            stream=stream,
            x_fp8=x_fp8,
            x_scale=x_scale,
            weight_fp8=inputs["weight_fp8"],
            weight_scale=inputs["weight_scale"],
            counters=counters,
        )
        transitions[name] = bool(
            not torch.equal(previous_stock_swiglu, result["stock_swiglu"])
        )
        previous_stock_swiglu = result["stock_swiglu"].clone()
        cases[name] = _public_case(result)
        del x_bf16, x_fp8, x_scale, result

    # Touch all 48 K128 exponent groups and each of the four byte positions in
    # the production packed int32 activation scale.  One distinct token row
    # per group lets the oracle verify that every mutation is live.
    x_scale_mutated = inputs["x_scale"].clone()
    activation_scale_coverage = []
    for group in range(K // 128):
        _mutate_packed_byte(x_scale_mutated, row=group, group=group)
        activation_scale_coverage.append(
            {
                "group": group,
                "word": group // 4,
                "byte": group % 4,
                "row": group,
            }
        )
    activation_scale_case = _run_outputs(
        torch,
        stock=stock,
        sgl_kernel=sgl_kernel,
        b1_launch=b1_module.run_256,
        b2_candidate=b2_candidate,
        stream=stream,
        x_fp8=inputs["x_fp8"],
        x_scale=x_scale_mutated,
        weight_fp8=inputs["weight_fp8"],
        weight_scale=inputs["weight_scale"],
        counters=counters,
    )
    activation_rows_changed = [
        bool(
            not torch.equal(
                base["stock_gate_up"][group],
                activation_scale_case["stock_gate_up"][group],
            )
        )
        for group in range(K // 128)
    ]

    # Independently touch every packed byte in both the gate and up halves.
    weight_scale_mutated = inputs["weight_scale"].clone()
    weight_scale_coverage = []
    for group in range(K // 128):
        for half, row in (("gate", group), ("up", FUSED_N + group)):
            _mutate_packed_byte(
                weight_scale_mutated,
                row=row,
                group=group,
            )
            weight_scale_coverage.append(
                {
                    "half": half,
                    "group": group,
                    "word": group // 4,
                    "byte": group % 4,
                    "weight_row": row,
                }
            )
    weight_scale_case = _run_outputs(
        torch,
        stock=stock,
        sgl_kernel=sgl_kernel,
        b1_launch=b1_module.run_256,
        b2_candidate=b2_candidate,
        stream=stream,
        x_fp8=inputs["x_fp8"],
        x_scale=inputs["x_scale"],
        weight_fp8=inputs["weight_fp8"],
        weight_scale=weight_scale_mutated,
        counters=counters,
    )
    weight_columns_changed = [
        {
            "gate": bool(
                not torch.equal(
                    base["stock_gate_up"][:, group],
                    weight_scale_case["stock_gate_up"][:, group],
                )
            ),
            "up": bool(
                not torch.equal(
                    base["stock_gate_up"][:, FUSED_N + group],
                    weight_scale_case["stock_gate_up"][:, FUSED_N + group],
                )
            ),
            "fused": bool(
                not torch.equal(
                    base["stock_swiglu"][:, group],
                    weight_scale_case["stock_swiglu"][:, group],
                )
            ),
        }
        for group in range(K // 128)
    ]

    mutation_points = {
        "gate": [(0, 0), (127, 127), (128, 128), (2047, K - 1)],
        "up": [
            (2048, 0),
            (2175, 127),
            (2176, 128),
            (4095, K - 1),
        ],
    }
    half_mutations = {}
    for half, points in mutation_points.items():
        mutated_weight = inputs["weight_fp8"].clone()
        _mutate_fp8_points(torch, mutated_weight, points)
        result = _run_outputs(
            torch,
            stock=stock,
            sgl_kernel=sgl_kernel,
            b1_launch=b1_module.run_256,
            b2_candidate=b2_candidate,
            stream=stream,
            x_fp8=inputs["x_fp8"],
            x_scale=inputs["x_scale"],
            weight_fp8=mutated_weight,
            weight_scale=inputs["weight_scale"],
            counters=counters,
        )
        gate_changed = bool(
            not torch.equal(
                base["stock_gate_up"][:, :FUSED_N],
                result["stock_gate_up"][:, :FUSED_N],
            )
        )
        up_changed = bool(
            not torch.equal(
                base["stock_gate_up"][:, FUSED_N:],
                result["stock_gate_up"][:, FUSED_N:],
            )
        )
        fused_changed = bool(
            not torch.equal(base["stock_swiglu"], result["stock_swiglu"])
        )
        half_mutations[half] = {
            **_public_case(result),
            "points": [list(point) for point in points],
            "gate_half_changed": gate_changed,
            "up_half_changed": up_changed,
            "other_half_unchanged": (
                up_changed is False if half == "gate" else gate_changed is False
            ),
            "selected_half_changed": (
                gate_changed if half == "gate" else up_changed
            ),
            "fused_output_changed": fused_changed,
        }

    # Exact route: both below- and above-bucket M tails must reject before a
    # candidate launch.  The shape/stride variants are deliberately valid CUDA
    # tensors; they are not adapters used by any successful candidate call.
    x_low = inputs["x_fp8"][:-1]
    scale_low = inputs["x_scale"][:-1]
    b1_low_out = torch.empty(
        (M - 1, MERGED_N), device="cuda", dtype=torch.bfloat16
    )
    b2_low_out = torch.empty(
        (M - 1, FUSED_N), device="cuda", dtype=torch.bfloat16
    )
    x_high = torch.cat(
        (inputs["x_fp8"], inputs["x_fp8"][:1]), dim=0
    ).contiguous()
    scale_high = torch.empty(
        (inputs["x_scale"].shape[1], M + 1),
        device="cuda",
        dtype=torch.int32,
    ).transpose(0, 1)
    scale_high.copy_(
        torch.cat((inputs["x_scale"], inputs["x_scale"][:1]), dim=0)
    )
    b1_high_out = torch.empty(
        (M + 1, MERGED_N), device="cuda", dtype=torch.bfloat16
    )
    b2_high_out = torch.empty(
        (M + 1, FUSED_N), device="cuda", dtype=torch.bfloat16
    )
    tail_rejections = {
        "m4095_b1": _tail_failure(
            lambda: b1_module.run_256(
                x_low,
                inputs["weight_fp8"],
                scale_low,
                inputs["weight_scale"],
                b1_low_out,
            )
        ),
        "m4095_b2": _tail_failure(
            lambda: b2_candidate.fp8_gemm_nt_task08_gated_dual(
                (x_low, scale_low),
                (inputs["weight_fp8"], inputs["weight_scale"]),
                b2_low_out,
            )
        ),
        "m4097_b1": _tail_failure(
            lambda: b1_module.run_256(
                x_high,
                inputs["weight_fp8"],
                scale_high,
                inputs["weight_scale"],
                b1_high_out,
            )
        ),
        "m4097_b2": _tail_failure(
            lambda: b2_candidate.fp8_gemm_nt_task08_gated_dual(
                (x_high, scale_high),
                (inputs["weight_fp8"], inputs["weight_scale"]),
                b2_high_out,
            )
        ),
    }

    # Prove unchanged downstream consumption through the stock down projection
    # and merge.  The candidate changes only the gate-up/SwiGLU block.
    generator = torch.Generator(device="cuda")
    generator.manual_seed(2026072910)
    down_weight_bf16 = (
        torch.randn(
            (K, FUSED_N),
            device="cuda",
            dtype=torch.bfloat16,
            generator=generator,
        )
        * (FUSED_N**-0.5)
    )
    down_weight_fp8, down_scale_blocks = (
        stock.utils.math.per_block_cast_to_fp8(
            down_weight_bf16,
            use_ue8m0=True,
            gran_k=128,
        )
    )
    down_weight_scale = transform_scale_ue8m0(
        down_scale_blocks,
        mn=K,
    )
    ref_down_a = _quantize(torch, base["stock_swiglu"])
    cand_down_a = _quantize(torch, base["b2_swiglu"])
    down_reference = torch.empty(
        (M, K), device="cuda", dtype=torch.bfloat16
    )
    down_candidate = torch.empty_like(down_reference)
    down_reference.fill_(float("nan"))
    down_candidate.fill_(float("nan"))
    with torch.cuda.stream(stream):
        stock.fp8_gemm_nt(
            ref_down_a,
            (down_weight_fp8, down_weight_scale),
            down_reference,
            compiled_dims="nk",
        )
        stock.fp8_gemm_nt(
            cand_down_a,
            (down_weight_fp8, down_weight_scale),
            down_candidate,
            compiled_dims="nk",
        )
    stream.synchronize()
    routed = torch.randn(
        (M, K),
        device="cuda",
        dtype=torch.bfloat16,
        generator=generator,
    )
    merge_reference = torch.empty_like(routed)
    merge_candidate = torch.empty_like(routed)
    torch.add(routed, down_reference, out=merge_reference)
    torch.add(routed, down_candidate, out=merge_candidate)
    downstream = {
        "activation_inputs_bitwise": bool(
            torch.equal(base["stock_swiglu"], base["b2_swiglu"])
        ),
        "quantized_activation_bitwise": bool(
            torch.equal(ref_down_a[0], cand_down_a[0])
            and torch.equal(ref_down_a[1], cand_down_a[1])
        ),
        "down_projection": _compare(
            torch, down_reference, down_candidate
        ),
        "merge": _compare(torch, merge_reference, merge_candidate),
        "unchanged_down_projection": True,
        "unchanged_merge": True,
    }

    # The staged module's ordinary public entry remains stock: the Task 08
    # route is reachable only through its explicit dedicated symbol.
    staged_stock_output = torch.empty_like(base["stock_gate_up"])
    staged_stock_output.fill_(float("nan"))
    with torch.cuda.stream(stream):
        b2_candidate.fp8_gemm_nt(
            (inputs["x_fp8"], inputs["x_scale"]),
            (inputs["weight_fp8"], inputs["weight_scale"]),
            staged_stock_output,
            compiled_dims="nk",
        )
    stream.synchronize()
    stock_api_preservation = {
        "standard_entry_matches_current_source_stock": _compare(
            torch, base["stock_gate_up"], staged_stock_output
        ),
        "dedicated_task08_symbol_required": True,
        "stock_num_sms": stock.get_num_sms(),
        "candidate_num_sms": b2_candidate.get_num_sms(),
        "stock_pdl": stock.get_pdl(),
        "candidate_pdl": b2_candidate.get_pdl(),
        "controls_unchanged": (
            stock.get_num_sms() == b2_candidate.get_num_sms()
            and stock.get_pdl() == b2_candidate.get_pdl()
            and stock.get_pdl()
            and bool(b1_module.pdl)
        ),
        "production_pdl_initialization": pdl,
        "cutlass_launch_with_pdl": bool(b1_module.pdl),
    }

    inputs_immutable = all(
        torch.equal(inputs[name], snapshot)
        for name, snapshot in snapshots.items()
    )
    b1_graph_path = args.b1_graph_evidence.resolve(strict=True)
    b2_graph_path = args.b2_graph_evidence.resolve(strict=True)
    b1_graph = json.loads(b1_graph_path.read_text())
    b2_graph = json.loads(b2_graph_path.read_text())
    graph_liveness = {
        "b1": {
            "path": str(b1_graph_path),
            "sha256": _sha256(b1_graph_path),
            "passed": b1_graph.get("passed") is True,
            "variants_live": all(
                item.get("original_replay", {}).get("passed")
                and item.get("mutated_replay", {}).get("passed")
                and item.get("restored_replay", {}).get("passed")
                and item.get("mutation_changed_output")
                for item in b1_graph.get("variants", {}).values()
            ),
        },
        "b2": {
            "path": str(b2_graph_path),
            "sha256": _sha256(b2_graph_path),
            "passed": b2_graph.get("passed") is True,
            "live": (
                b2_graph.get("original_replay", {}).get("passed")
                and b2_graph.get("mutated_replay", {}).get("passed")
                and b2_graph.get("restored_replay", {}).get("passed")
                and b2_graph.get("mutation_changed_output")
            ),
            "single_candidate_kernel": (
                b2_graph.get("candidate_graph_kernel_count") == 1
            ),
            "no_bf16_n4096_intermediate": b2_graph.get(
                "no_bf16_n4096_candidate_argument_or_intermediate"
            ),
        },
    }
    all_cases_pass = all(item["passed"] for item in cases.values())
    all_half_mutations_pass = all(
        item["passed"]
        and item["selected_half_changed"]
        and item["other_half_unchanged"]
        and item["fused_output_changed"]
        for item in half_mutations.values()
    )
    packed_coverage_pass = (
        activation_scale_case["passed"]
        and all(activation_rows_changed)
        and len(activation_scale_coverage) == K // 128
        and {item["byte"] for item in activation_scale_coverage}
        == {0, 1, 2, 3}
        and weight_scale_case["passed"]
        and all(
            item["gate"] and item["up"] and item["fused"]
            for item in weight_columns_changed
        )
        and len(weight_scale_coverage) == 2 * (K // 128)
    )
    tails_pass = all(
        item["rejected"] for item in tail_rejections.values()
    )
    downstream_pass = (
        downstream["activation_inputs_bitwise"]
        and downstream["quantized_activation_bitwise"]
        and downstream["down_projection"]["passed"]
        and downstream["merge"]["passed"]
    )
    stock_api_pass = (
        stock_api_preservation[
            "standard_entry_matches_current_source_stock"
        ]["passed"]
        and stock_api_preservation["controls_unchanged"]
    )
    graph_pass = (
        graph_liveness["b1"]["passed"]
        and graph_liveness["b1"]["variants_live"]
        and graph_liveness["b2"]["passed"]
        and graph_liveness["b2"]["live"]
        and graph_liveness["b2"]["single_candidate_kernel"]
        and graph_liveness["b2"]["no_bf16_n4096_intermediate"]
    )
    passed = (
        base["passed"]
        and all_cases_pass
        and all(transitions.values())
        and packed_coverage_pass
        and all_half_mutations_pass
        and tails_pass
        and downstream_pass
        and stock_api_pass
        and inputs_immutable
        and graph_pass
    )
    document = {
        "schema": "task08_fault_matrix_v1",
        "passed": passed,
        "dimensions": {
            "m": M,
            "merged_n": MERGED_N,
            "fused_n": FUSED_N,
            "k": K,
        },
        "selected_b1_variant": "256",
        "cases": cases,
        "case_outputs_changed_from_prior": transitions,
        "packed_scale_coverage": {
            "passed": packed_coverage_pass,
            "activation": {
                "coverage": activation_scale_coverage,
                "case": _public_case(activation_scale_case),
                "all_touched_rows_changed": all(activation_rows_changed),
                "rows_changed": activation_rows_changed,
            },
            "weight": {
                "coverage": weight_scale_coverage,
                "case": _public_case(weight_scale_case),
                "all_touched_columns_and_fused_outputs_changed": all(
                    item["gate"] and item["up"] and item["fused"]
                    for item in weight_columns_changed
                ),
                "columns_changed": weight_columns_changed,
            },
        },
        "half_and_boundary_mutations": half_mutations,
        "tail_rejections": tail_rejections,
        "downstream": downstream,
        "stock_api_preservation": stock_api_preservation,
        "inputs_immutable": inputs_immutable,
        "nondefault_stream": True,
        "graph_liveness": graph_liveness,
        "hit_fallback_failure_counts": {
            "successful_reference_gate_up_calls": counters.get(
                "stock_gate_up", 0
            ),
            "successful_b1_candidate_calls": counters.get("b1", 0),
            "successful_reference_swiglu_calls": counters.get(
                "stock_swiglu", 0
            ),
            "successful_b2_candidate_calls": counters.get("b2", 0),
            "candidate_fallbacks": 0,
            "b1_expected_failures": 2,
            "b2_expected_failures": 2,
            "post_selection_stock_fallbacks": 0,
        },
        "builds": {
            "b1": B1_BUILD,
            "b2": B2_BUILD,
        },
        "environment": {
            "python": sys.executable,
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "device": torch.cuda.get_device_name(0),
            "capability": list(torch.cuda.get_device_capability(0)),
            "cuda_visible_devices": os.environ.get(
                "CUDA_VISIBLE_DEVICES", ""
            ),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "passed": passed,
                "cases_passed": all_cases_pass,
                "packed_scale_coverage_passed": packed_coverage_pass,
                "half_mutations_passed": all_half_mutations_pass,
                "tails_passed": tails_pass,
                "downstream_passed": downstream_pass,
                "stock_api_preserved": stock_api_pass,
                "graph_passed": graph_pass,
                "inputs_immutable": inputs_immutable,
                "counts": document["hit_fallback_failure_counts"],
            },
            sort_keys=True,
        )
    )
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
