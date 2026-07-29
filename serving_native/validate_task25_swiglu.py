#!/usr/bin/env python3
"""Adversarial eager/graph correctness matrix for GLM-5.2 Task 25."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from serving_native.contract_v2 import inspect_cuda_graph, utc_now
from serving_native.runner import (
    Runtime,
    _clone_result,
    _compare_for_workload,
)
from serving_native.workloads import get_workload


VARIANTS = (
    "row2048_w8",
    "split1024_w4",
    "group512_w1",
    "cuda_valid_cta",
)
OUTPUT_POISON = float("nan")
SCALE_POISON = 0x5A5A5A5A


def _production_counts(torch, assignments: int, seed: int) -> tuple[int, ...]:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    expert_ids = torch.randint(
        32,
        (assignments,),
        generator=generator,
        dtype=torch.int64,
    )
    return tuple(
        int(value) for value in torch.bincount(expert_ids, minlength=32).tolist()
    )


def _cases(torch) -> list[dict[str, Any]]:
    prod16 = _production_counts(torch, 128, 2026072516)
    prod32 = _production_counts(torch, 256, 2026072532)
    empty_expert = list(prod16)
    empty_expert[0] += empty_expert[31]
    empty_expert[31] = 0
    return [
        {"name": "production_m16_random", "m": 16, "counts": prod16, "data": "random"},
        {"name": "production_m16_zero", "m": 16, "counts": prod16, "data": "zero"},
        {"name": "production_m16_ramp", "m": 16, "counts": prod16, "data": "ramp"},
        {
            "name": "production_m32_extreme_finite",
            "m": 32,
            "counts": prod32,
            "data": "extreme_finite",
        },
        {
            "name": "near_clamp_values_without_clamp",
            "m": 16,
            "counts": prod16,
            "data": "near_clamp",
        },
        {
            "name": "fp8_saturation_scale",
            "m": 32,
            "counts": prod32,
            "data": "saturation",
        },
        {
            "name": "values_across_128_boundaries",
            "m": 16,
            "counts": prod16,
            "data": "group_boundary",
        },
        {
            "name": "exceptional_values",
            "m": 16,
            "counts": prod16,
            "data": "exceptional",
        },
        {
            "name": "zero_total_mask",
            "m": 16,
            "counts": (0,) * 32,
            "data": "zero",
        },
        {
            "name": "count_boundaries_31_32_33",
            "m": 16,
            "counts": (31, 32, 33, 32) + (0,) * 28,
            "data": "ramp",
        },
        {
            "name": "maximum_single_expert_m32",
            "m": 32,
            "counts": (256,) + (0,) * 31,
            "data": "random",
        },
        {
            "name": "skewed_with_empty_expert",
            "m": 16,
            "counts": tuple(empty_expert),
            "data": "group_boundary",
        },
    ]


def _set_pattern(torch, gateup, counts: tuple[int, ...], pattern: str, seed: int) -> None:
    gateup.fill_(OUTPUT_POISON)
    ramp = None
    if pattern == "ramp":
        ramp = (
            torch.arange(4096, device=gateup.device, dtype=torch.int32)
            .remainder(33)
            .sub(16)
            .to(torch.bfloat16)
            .div_(8)
        )
    generator = torch.Generator(device=gateup.device)
    generator.manual_seed(seed)
    for expert, count in enumerate(counts):
        if not count:
            continue
        active = gateup[expert, :count]
        if pattern == "random":
            active.normal_(mean=0.0, std=1.5, generator=generator)
        elif pattern == "zero":
            active.zero_()
        elif pattern == "ramp":
            assert ramp is not None
            active.copy_(ramp)
        elif pattern == "extreme_finite":
            active[..., :2048].fill_(88.0)
            active[..., 2048:].fill_(448.0)
            active[..., 1::2].neg_()
        elif pattern == "near_clamp":
            active[..., :2048].fill_(6.999)
            active[..., 2048:].fill_(-7.001)
            active[..., 127::128].fill_(7.001)
            active[..., 2048 + 128 :: 256].fill_(6.999)
        elif pattern == "saturation":
            active[..., :2048].fill_(100.0)
            active[..., 2048:].fill_(448.0)
            active[..., 2048 + 1 :: 2].fill_(-448.0)
        elif pattern == "group_boundary":
            active.zero_()
            for index, value in (
                (126, -1.0),
                (127, 1.0),
                (128, -2.0),
                (129, 2.0),
                (254, -4.0),
                (255, 4.0),
                (256, -8.0),
                (257, 8.0),
                (2048 + 126, 3.0),
                (2048 + 127, -3.0),
                (2048 + 128, 5.0),
                (2048 + 129, -5.0),
            ):
                active[..., index] = value
        elif pattern == "exceptional":
            active.fill_(1.0)
            active[..., 0] = float("nan")
            active[..., 1] = float("inf")
            active[..., 2] = float("-inf")
            active[..., 2048] = 2.0
            active[..., 2049] = -2.0
            active[..., 2050] = 0.0
        else:
            raise ValueError(pattern)


def _allocate(torch, gateup):
    output = torch.empty(
        (32, 1024, 2048),
        device=gateup.device,
        dtype=torch.float8_e4m3fn,
    )
    scale_storage = torch.empty(
        (32, 4, 1024),
        device=gateup.device,
        dtype=torch.int32,
    )
    return output, scale_storage


def _poison(output, scale_storage) -> None:
    output.fill_(OUTPUT_POISON)
    scale_storage.fill_(SCALE_POISON)


def _stock_launch(
    gateup,
    output,
    scale_storage,
    masked_m,
) -> None:
    from sglang.jit_kernel.dsv4 import silu_and_mul_masked_post_quant

    silu_and_mul_masked_post_quant(
        gateup,
        output,
        scale_storage,
        128,
        masked_m,
        scale_ue8m0=True,
        topk=8,
        transposed=True,
        swiglu_limit=None,
        swizzle=False,
    )


def _candidate_launch(
    gateup,
    output,
    scale_storage,
    masked_m,
    *,
    m: int,
    variant: str,
) -> None:
    from sglang.srt.layers.glm52_opt.swiglu_quant import (
        silu_mul_quant_packed_into,
    )

    silu_mul_quant_packed_into(
        gateup,
        output,
        scale_storage,
        masked_m,
        num_real_tokens=m,
        variant=variant,
    )


def _contract(output, scale_storage, gateup) -> dict[str, Any]:
    scale = scale_storage.transpose(1, 2)
    observed = {
        "output_shape": list(output.shape),
        "output_stride": list(output.stride()),
        "output_dtype": str(output.dtype),
        "output_storage_offset": int(output.storage_offset()),
        "scale_shape": list(scale.shape),
        "scale_stride": list(scale.stride()),
        "scale_dtype": str(scale.dtype),
        "scale_storage_offset": int(scale.storage_offset()),
        "output_scale_distinct": (
            output.untyped_storage().data_ptr()
            != scale.untyped_storage().data_ptr()
        ),
        "output_input_distinct": (
            output.untyped_storage().data_ptr()
            != gateup.untyped_storage().data_ptr()
        ),
    }
    expected = {
        "output_shape": [32, 1024, 2048],
        "output_stride": [2097152, 2048, 1],
        "output_dtype": "torch.float8_e4m3fn",
        "output_storage_offset": 0,
        "scale_shape": [32, 1024, 4],
        "scale_stride": [4096, 1, 1024],
        "scale_dtype": "torch.int32",
        "scale_storage_offset": 0,
        "output_scale_distinct": True,
        "output_input_distinct": True,
    }
    if observed != expected:
        raise AssertionError(f"Task-25 tensor ABI mismatch: {observed}")
    return observed


def _mask(torch, counts: tuple[int, ...], device) -> Any:
    count_tensor = torch.tensor(counts, device=device, dtype=torch.int64)
    rows = torch.arange(1024, device=device, dtype=torch.int64)
    return rows[None, :] < count_tensor[:, None]


def _compare(
    torch,
    reference_output,
    reference_scale_storage,
    candidate_output,
    candidate_scale_storage,
    counts: tuple[int, ...],
) -> dict[str, Any]:
    live = _mask(torch, counts, reference_output.device)
    inactive = ~live
    reference_scale = reference_scale_storage.transpose(1, 2)
    candidate_scale = candidate_scale_storage.transpose(1, 2)

    if not bool(torch.isnan(reference_output[inactive].float()).all().item()):
        raise AssertionError("stock wrote an inactive FP8 row")
    if not bool(torch.isnan(candidate_output[inactive].float()).all().item()):
        raise AssertionError("candidate wrote an inactive FP8 row")
    if not bool(reference_scale[inactive].eq(SCALE_POISON).all().item()):
        raise AssertionError("stock wrote an inactive packed-scale row")
    if not bool(candidate_scale[inactive].eq(SCALE_POISON).all().item()):
        raise AssertionError("candidate wrote an inactive packed-scale row")

    ref = reference_output[live].float()
    cand = candidate_output[live].float()
    ref_finite = torch.isfinite(ref)
    cand_finite = torch.isfinite(cand)
    anomaly_mismatches = int(ref_finite.ne(cand_finite).sum().item())
    finite = ref_finite & cand_finite
    if bool(finite.any().item()):
        difference = (ref[finite] - cand[finite]).abs()
        relative = difference / ref[finite].abs().clamp_min(1.0e-6)
        failures = (difference > 2.0e-2) & (relative > 2.0e-2)
        failing_elements = int(failures.sum().item())
        max_abs = float(difference.max().item())
        max_rel = float(relative.max().item())
    else:
        failing_elements = 0
        max_abs = 0.0
        max_rel = 0.0
    if anomaly_mismatches or failing_elements:
        raise AssertionError(
            "candidate differs from stock: "
            f"anomaly_mismatches={anomaly_mismatches}, "
            f"failing_elements={failing_elements}, "
            f"max_abs={max_abs}, max_rel={max_rel}"
        )
    if not torch.equal(reference_scale[live], candidate_scale[live]):
        mismatch = int(reference_scale[live].ne(candidate_scale[live]).sum().item())
        raise AssertionError(f"{mismatch} live packed UE8M0 words differ")

    fp8_byte_mismatches = int(
        reference_output[live]
        .view(torch.uint8)
        .ne(candidate_output[live].view(torch.uint8))
        .sum()
        .item()
    )
    return {
        "live_rows": int(live.sum().item()),
        "inactive_rows_checked": int(inactive.sum().item()),
        "anomaly_mismatches": anomaly_mismatches,
        "failing_elements": failing_elements,
        "max_abs_error": max_abs,
        "max_rel_error": max_rel,
        "packed_scale_word_mismatches": 0,
        "fp8_byte_mismatches_diagnostic": fp8_byte_mismatches,
        "rtol": 2.0e-2,
        "atol": 2.0e-2,
    }


def _validate_eager(torch, variant: str) -> dict[str, Any]:
    device = torch.device("cuda")
    gateup = torch.empty(
        (32, 1024, 4096),
        device=device,
        dtype=torch.bfloat16,
    )
    masked_m = torch.empty((32,), device=device, dtype=torch.int32)
    reference_output, reference_scale = _allocate(torch, gateup)
    candidate_output, candidate_scale = _allocate(torch, gateup)
    contracts = {
        "reference": _contract(reference_output, reference_scale, gateup),
        "candidate": _contract(candidate_output, candidate_scale, gateup),
    }
    if len(
        {
            gateup.untyped_storage().data_ptr(),
            reference_output.untyped_storage().data_ptr(),
            reference_scale.untyped_storage().data_ptr(),
            candidate_output.untyped_storage().data_ptr(),
            candidate_scale.untyped_storage().data_ptr(),
        }
    ) != 5:
        raise AssertionError("input/reference/candidate buffers alias")

    cases = []
    for index, case in enumerate(_cases(torch)):
        counts = case["counts"]
        if sum(counts) > case["m"] * 8:
            raise AssertionError(f"{case['name']}: counts exceed routed slots")
        masked_m.copy_(torch.tensor(counts, device=device, dtype=torch.int32))
        _set_pattern(torch, gateup, counts, case["data"], 25000 + index)
        _poison(reference_output, reference_scale)
        _poison(candidate_output, candidate_scale)
        _stock_launch(gateup, reference_output, reference_scale, masked_m)
        _candidate_launch(
            gateup,
            candidate_output,
            candidate_scale,
            masked_m,
            m=case["m"],
            variant=variant,
        )
        torch.cuda.synchronize()
        cases.append(
            {
                "name": case["name"],
                "decode_m": case["m"],
                "counts": list(counts),
                "data_pattern": case["data"],
                "comparison": _compare(
                    torch,
                    reference_output,
                    reference_scale,
                    candidate_output,
                    candidate_scale,
                    counts,
                ),
            }
        )
    return {
        "status": "pass",
        "contracts": contracts,
        "buffers_distinct": True,
        "cases": cases,
    }


def _capture(torch, stream, fn):
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        fn()
    stream.synchronize()
    with torch.cuda.graph(graph, stream=stream):
        fn()
    stream.synchronize()
    return graph


def _validate_graph(torch, variant: str) -> dict[str, Any]:
    device = torch.device("cuda")
    gateup = torch.empty(
        (32, 1024, 4096),
        device=device,
        dtype=torch.bfloat16,
    )
    masked_m = torch.empty((32,), device=device, dtype=torch.int32)
    reference_output, reference_scale = _allocate(torch, gateup)
    candidate_output, candidate_scale = _allocate(torch, gateup)
    initial_counts = _production_counts(torch, 128, 2026072501)
    replay_counts = (31, 32, 33, 32) + (0,) * 28
    masked_m.copy_(torch.tensor(initial_counts, device=device, dtype=torch.int32))
    _set_pattern(torch, gateup, initial_counts, "random", 25001)
    _poison(reference_output, reference_scale)
    _poison(candidate_output, candidate_scale)
    reference_stream = torch.cuda.Stream(device=device)
    candidate_stream = torch.cuda.Stream(device=device)
    reference_graph = _capture(
        torch,
        reference_stream,
        lambda: _stock_launch(
            gateup,
            reference_output,
            reference_scale,
            masked_m,
        ),
    )
    candidate_graph = _capture(
        torch,
        candidate_stream,
        lambda: _candidate_launch(
            gateup,
            candidate_output,
            candidate_scale,
            masked_m,
            m=16,
            variant=variant,
        ),
    )

    masked_m.copy_(torch.tensor(replay_counts, device=device, dtype=torch.int32))
    _set_pattern(torch, gateup, replay_counts, "group_boundary", 25002)
    _poison(reference_output, reference_scale)
    _poison(candidate_output, candidate_scale)
    reference_graph.replay()
    candidate_graph.replay()
    torch.cuda.synchronize()
    first = _compare(
        torch,
        reference_output,
        reference_scale,
        candidate_output,
        candidate_scale,
        replay_counts,
    )
    live = _mask(torch, replay_counts, device)
    first_candidate_bytes = candidate_output[live].view(torch.uint8).clone()
    first_candidate_scale = candidate_scale.transpose(1, 2)[live].clone()

    _poison(reference_output, reference_scale)
    _poison(candidate_output, candidate_scale)
    reference_graph.replay()
    candidate_graph.replay()
    torch.cuda.synchronize()
    second = _compare(
        torch,
        reference_output,
        reference_scale,
        candidate_output,
        candidate_scale,
        replay_counts,
    )
    if not torch.equal(
        first_candidate_bytes,
        candidate_output[live].view(torch.uint8),
    ):
        raise AssertionError("candidate graph replay changed live FP8 bytes")
    if not torch.equal(
        first_candidate_scale,
        candidate_scale.transpose(1, 2)[live],
    ):
        raise AssertionError("candidate graph replay changed packed scale words")

    reference_inspection = inspect_cuda_graph(reference_graph.raw_cuda_graph())
    candidate_inspection = inspect_cuda_graph(candidate_graph.raw_cuda_graph())
    if reference_inspection["forbidden_nodes"]:
        raise AssertionError("reference graph contains forbidden nodes")
    if candidate_inspection["forbidden_nodes"]:
        raise AssertionError("candidate graph contains forbidden nodes")
    if reference_inspection["node_count"] != 1:
        raise AssertionError("reference leaf graph is not exactly one kernel")
    if candidate_inspection["node_count"] != 1:
        raise AssertionError("candidate leaf graph is not exactly one kernel")
    return {
        "status": "pass",
        "captures_independent": (
            reference_graph.raw_cuda_graph() != candidate_graph.raw_cuda_graph()
        ),
        "input_and_count_mutated_after_capture": True,
        "outputs_poisoned_before_each_replay": True,
        "live_replay_deterministic_exact": True,
        "reference_graph": reference_inspection,
        "candidate_graph": candidate_inspection,
        "first_replay": first,
        "second_replay": second,
    }


def _validate_w2_consumption(torch, variant: str) -> list[dict[str, Any]]:
    results = []
    for workload_name in (
        "moe_swiglu_region_decode_m16_em4",
        "moe_swiglu_region_decode_m32_em9",
    ):
        runtime = Runtime(get_workload(workload_name), candidate_module=None)
        try:
            inputs = runtime.build_inputs()
            reference = _clone_result(runtime.reference(inputs))
            candidate = _clone_result(
                runtime.run_swiglu_region(inputs, variant=variant)
            )
            _compare_for_workload(
                runtime,
                inputs,
                reference,
                candidate,
                counts=inputs["masked_m_initial_cpu"],
            )
            results.append(
                {
                    "workload": workload_name,
                    "status": "pass",
                    "candidate_packed_scale_consumed_directly_by_stock_w2": True,
                    "stock_w13_and_stock_w2": True,
                }
            )
        finally:
            runtime.close()
            del runtime
            torch.cuda.empty_cache()
    return results


def _validate_fail_closed(torch) -> dict[str, Any]:
    from sglang.srt.layers.glm52_opt import swiglu_quant

    gateup = torch.empty(
        (32, 1024, 4096),
        device="cuda",
        dtype=torch.bfloat16,
    )
    masked_m = torch.zeros((32,), device="cuda", dtype=torch.int32)
    common = {
        "group_size": 128,
        "topk": 8,
        "num_real_tokens": 16,
        "variant": "row2048_w8",
        "swiglu_limit": None,
        "swizzle": False,
        "gemm1_alpha": None,
        "gemm1_clamp_limit": None,
    }
    rejected: dict[str, str] = {}
    mutations = {
        "shape": (gateup[:, :, :2048], masked_m, {}),
        "stride": (gateup.transpose(1, 2), masked_m, {}),
        "dtype": (gateup.float(), masked_m, {}),
        "masked_dtype": (gateup, masked_m.to(torch.int64), {}),
        "group_size": (gateup, masked_m, {"group_size": 64}),
        "topk": (gateup, masked_m, {"topk": 4}),
        "unknown_m": (gateup, masked_m, {"num_real_tokens": None}),
        "unsupported_m": (gateup, masked_m, {"num_real_tokens": 64}),
        "clamp": (gateup, masked_m, {"swiglu_limit": 7.0}),
        "swizzle": (gateup, masked_m, {"swizzle": True}),
        "gemm1_mode": (gateup, masked_m, {"gemm1_alpha": 1.0}),
        "unknown_variant": (gateup, masked_m, {"variant": "not_a_variant"}),
    }
    for name, (candidate_input, candidate_mask, overrides) in mutations.items():
        kwargs = {**common, **overrides}
        result = swiglu_quant.maybe_silu_mul_quant_packed(
            candidate_input,
            candidate_mask,
            **kwargs,
        )
        if result is not None:
            raise AssertionError(f"{name}: automatic candidate did not fail closed")
        try:
            swiglu_quant.silu_mul_quant_packed_explicit(
                candidate_input,
                candidate_mask,
                **kwargs,
            )
        except RuntimeError as exc:
            rejected[name] = str(exc)
        else:
            raise AssertionError(f"{name}: explicit candidate did not raise")
    return {
        "status": "pass",
        "automatic_misses_returned_none_before_candidate_launch": sorted(rejected),
        "explicit_misses_aborted": rejected,
    }


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    os.environ["SGLANG_GLM52_OPT"] = "0"
    os.environ["SGLANG_MASKED_GEMM_FAST_ACT"] = "0"
    os.environ["SGLANG_OPT_USE_JIT_EP_ACTIVATION"] = "1"
    os.environ["SGLANG_DEEPGEMM_PDL"] = "1"

    import torch

    result: dict[str, Any] = {
        "schema_version": 1,
        "kind": "glm52_task25_swiglu_correctness",
        "started_utc": utc_now(),
        "variants": {},
    }
    for variant in VARIANTS:
        result["variants"][variant] = {
            "eager": _validate_eager(torch, variant),
            "cuda_graph": _validate_graph(torch, variant),
            "stock_w2_consumption": _validate_w2_consumption(torch, variant),
        }
        torch.cuda.empty_cache()
    result["fail_closed"] = _validate_fail_closed(torch)
    result["finished_utc"] = utc_now()
    result["status"] = "pass"
    result["source"] = str(Path(__file__).resolve())
    result["source_sha256"] = _file_sha256(Path(__file__).resolve())

    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, args.output)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
