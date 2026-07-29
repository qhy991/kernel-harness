#!/usr/bin/env python3
"""Leased-B200 correctness and ABI matrix for Task 30 W2 PSUM stage 8."""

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

from serving_native.runner import MOE_OUTPUT_POISON, Runtime, _load_candidate
from serving_native.workloads import get_workload

CANDIDATE = HERE / "candidates" / "w2_prefill_psum.py"
ROWS = 35200
EXPERTS = 32
N = 6144
K = 2048
ALIGNMENT = 128
STORE_ALIGNMENT = 16
UNITY_UE8M0_PACKED = 0x7F7F7F7F
SMALL_UE8M0_PACKED = 0x77777777

EXPECTED_TENSOR_CONTRACT = {
    "activation_fp8": {
        "shape": (ROWS, K),
        "stride": (K, 1),
        "dtype": "torch.float8_e4m3fn",
    },
    "activation_scale": {
        "shape": (ROWS, K // ALIGNMENT // 4),
        "stride": (1, ROWS),
        "dtype": "torch.int32",
    },
    "weight_fp8": {
        "shape": (EXPERTS, N, K),
        "stride": (N * K, K, 1),
        "dtype": "torch.float8_e4m3fn",
    },
    "weight_scale": {
        "shape": (EXPERTS, N, K // ALIGNMENT // 4),
        "stride": (N * (K // ALIGNMENT // 4), 1, N),
        "dtype": "torch.int32",
    },
    "out": {
        "shape": (ROWS, N),
        "stride": (N, 1),
        "dtype": "torch.bfloat16",
    },
    "m_indices": {
        "shape": (ROWS,),
        "stride": (1,),
        "dtype": "torch.int32",
    },
    "endpoint": {
        "shape": (EXPERTS,),
        "stride": (1,),
        "dtype": "torch.int32",
    },
}


def _align(value: int, alignment: int = ALIGNMENT) -> int:
    return ((value + alignment - 1) // alignment) * alignment


def _tensor_bytes_sha256(tensor: Any) -> str:
    value = tensor.detach().contiguous().cpu()
    return hashlib.sha256(value.numpy().tobytes()).hexdigest()


def _assert_tensor_contract(inputs: dict[str, Any]) -> dict[str, Any]:
    observed = {}
    device = inputs["activation_fp8"].device
    for name, expected in EXPECTED_TENSOR_CONTRACT.items():
        tensor = inputs[name]
        actual = {
            "shape": tuple(tensor.shape),
            "stride": tuple(tensor.stride()),
            "dtype": str(tensor.dtype),
            "storage_offset": int(tensor.storage_offset()),
            "device": str(tensor.device),
        }
        if (
            actual["shape"] != expected["shape"]
            or actual["stride"] != expected["stride"]
            or actual["dtype"] != expected["dtype"]
            or actual["storage_offset"] != 0
            or tensor.device != device
        ):
            raise AssertionError(
                f"W2 tensor contract mismatch for {name}: "
                f"actual={actual}, expected={expected}"
            )
        observed[name] = actual
    return observed


def _boundary_counts() -> tuple[int, ...]:
    prefix = (0, 1, 15, 16, 127, 128, 129, 255, 256, 257, 1023, 1024, 1025, 1151, 1152)
    remaining = ROWS - sum(_align(value) for value in prefix)
    if remaining <= 0 or remaining % ALIGNMENT:
        raise AssertionError("boundary fixture cannot fill the exact aligned slab")
    return (*prefix, remaining, *((0,) * (EXPERTS - len(prefix) - 1)))


def _repeated_zero_counts() -> tuple[int, ...]:
    # 3 * 18 + 13 * 17 = 275 alignment blocks = 35200 rows.
    active = (18 * ALIGNMENT,) * 3 + (17 * ALIGNMENT,) * 13
    values: list[int] = []
    for count in active:
        values.extend((0, count))
    return tuple(values)


def _cases(exact_counts: tuple[int, ...]) -> list[dict[str, Any]]:
    uniform = (1025,) * 19 + (897,) * 13
    skewed = (1,) * 31 + (31105,)
    dominant = (ROWS,) + (0,) * 31
    cases = [
        {
            "name": "exact_32982_of_35200_random",
            "counts": exact_counts,
            "data": "random",
        },
        {
            "name": "empty_repeated_endpoints_poisoned",
            "counts": (0,) * EXPERTS,
            "data": "poison_all",
        },
        {
            "name": "uniform_zero",
            "counts": uniform,
            "data": "zero",
        },
        {
            "name": "highly_skewed_ramp",
            "counts": skewed,
            "data": "ramp",
        },
        {
            "name": "one_dominant_maximum_extreme_finite",
            "counts": dominant,
            "data": "extreme_finite",
        },
        {
            "name": "repeated_zero_length_intervals_poisoned_gaps",
            "counts": _repeated_zero_counts(),
            "data": "poison_invalid",
        },
        {
            "name": "endpoint_tile_boundaries_poisoned_valid",
            "counts": _boundary_counts(),
            "data": "poison_valid",
        },
    ]
    for case in cases:
        counts = case["counts"]
        if len(counts) != EXPERTS:
            raise AssertionError(f"{case['name']}: expected {EXPERTS} counts")
        aligned = sum(_align(value) for value in counts)
        if aligned > ROWS:
            raise AssertionError(f"{case['name']}: aligned rows {aligned} exceed {ROWS}")
        case["aligned_rows"] = aligned
    return cases


def _layout(
    torch: Any,
    counts: tuple[int, ...],
    device: Any,
) -> tuple[Any, Any, list[dict[str, int]]]:
    rowmap: list[int] = []
    endpoints: list[int] = []
    segments = []
    start = 0
    for expert, count in enumerate(counts):
        aligned = _align(count)
        rowmap.extend((expert,) * aligned)
        endpoints.append(start + count)
        segments.append(
            {
                "expert": expert,
                "start": start,
                "count": count,
                "aligned": aligned,
                "endpoint": start + count,
            }
        )
        start += aligned
    rowmap.extend((-1,) * (ROWS - start))
    if len(rowmap) != ROWS or len(endpoints) != EXPERTS:
        raise AssertionError("W2 layout construction changed the fixed ABI")
    return (
        torch.tensor(rowmap, device=device, dtype=torch.int32),
        torch.tensor(endpoints, device=device, dtype=torch.int32),
        segments,
    )


def _valid_row_slices(segments: list[dict[str, int]]):
    for segment in segments:
        if segment["count"]:
            start = segment["start"]
            yield slice(start, start + segment["count"])


def _set_data_pattern(
    torch: Any,
    inputs: dict[str, Any],
    case: dict[str, Any],
    segments: list[dict[str, int]],
) -> None:
    activation = inputs["activation_fp8"]
    activation_scale = inputs["activation_scale"]
    weight = inputs["weight_fp8"]
    weight_scale = inputs["weight_scale"]
    pattern = case["data"]
    if pattern == "random":
        return
    if pattern == "zero":
        activation.zero_()
        activation_scale.fill_(UNITY_UE8M0_PACKED)
        return

    weight.fill_(1.0)
    weight_scale.fill_(UNITY_UE8M0_PACKED)
    if pattern == "ramp":
        ramp = (
            torch.arange(K, device=activation.device, dtype=torch.int32)
            .remainder(7)
            .sub(3)
            .to(activation.dtype)
        )
        activation.copy_(ramp)
        activation_scale.fill_(UNITY_UE8M0_PACKED)
        return
    if pattern == "extreme_finite":
        activation.fill_(448.0)
        activation_scale.fill_(SMALL_UE8M0_PACKED)
        return
    if pattern == "poison_all":
        activation.fill_(float("nan"))
        activation_scale.fill_(-1)
        return
    if pattern == "poison_invalid":
        activation.fill_(float("nan"))
        activation_scale.fill_(-1)
        for row_slice in _valid_row_slices(segments):
            activation[row_slice].fill_(1.0)
            activation_scale[row_slice].fill_(UNITY_UE8M0_PACKED)
        return
    if pattern == "poison_valid":
        activation.fill_(1.0)
        activation_scale.fill_(UNITY_UE8M0_PACKED)
        first = next(_valid_row_slices(segments), None)
        if first is None:
            raise AssertionError("poison-valid fixture has no valid row")
        activation[first.start, 0] = float("nan")
        activation_scale[first.start, 0] = -1
        return
    raise ValueError(pattern)


def _assert_candidate_gap_envelope(
    output: Any,
    segments: list[dict[str, int]],
) -> dict[str, int]:
    untouched_rows = 0
    tail_start = 0
    for segment in segments:
        start = segment["start"]
        aligned = segment["aligned"]
        store_limit = start + _align(segment["count"], STORE_ALIGNMENT)
        end = start + aligned
        untouched = output[store_limit:end]
        untouched_rows += int(untouched.shape[0])
        if untouched.numel() and not bool(
            untouched.eq(MOE_OUTPUT_POISON).all().item()
        ):
            raise AssertionError(
                "candidate wrote beyond the 16-row PSUM output-tail envelope: "
                f"expert={segment['expert']} count={segment['count']} "
                f"store_limit={store_limit} aligned_end={end}"
            )
        tail_start = end
    trailing = output[tail_start:]
    untouched_rows += int(trailing.shape[0])
    if trailing.numel() and not bool(trailing.eq(MOE_OUTPUT_POISON).all().item()):
        raise AssertionError("candidate wrote the unused trailing aligned slab")
    return {
        "store_alignment_rows": STORE_ALIGNMENT,
        "untouched_rows_checked": untouched_rows,
        "contract": (
            "rows beyond ceil(endpoint_count/16) through each 128-row aligned "
            "segment and the unused trailing slab remain pre-poisoned"
        ),
    }


def _compare_valid(
    torch: Any,
    reference: Any,
    candidate: Any,
    segments: list[dict[str, int]],
) -> dict[str, Any]:
    max_abs = 0.0
    max_rel = 0.0
    anomaly_mismatches = 0
    failing_elements = 0
    compared_elements = 0
    reference_nonfinite = 0
    candidate_nonfinite = 0
    dot = 0.0
    norms = 0.0
    for row_slice in _valid_row_slices(segments):
        ref = reference[row_slice].float()
        cand = candidate[row_slice].float()
        ref_finite = torch.isfinite(ref)
        cand_finite = torch.isfinite(cand)
        reference_nonfinite += int((~ref_finite).sum().item())
        candidate_nonfinite += int((~cand_finite).sum().item())
        anomaly_mismatches += int(ref_finite.ne(cand_finite).sum().item())
        finite = ref_finite & cand_finite
        if not bool(finite.any().item()):
            continue
        ref_valid = ref[finite]
        cand_valid = cand[finite]
        diff = (ref_valid - cand_valid).abs()
        rel = diff / ref_valid.abs().clamp_min(1e-6)
        max_abs = max(max_abs, float(diff.max().item()))
        max_rel = max(max_rel, float(rel.max().item()))
        failing_elements += int(((diff > 2e-2) & (rel > 2e-2)).sum().item())
        compared_elements += int(diff.numel())
        ref_d = ref_valid.double()
        cand_d = cand_valid.double()
        dot += float((ref_d * cand_d).sum().item())
        norms += float((ref_d.square() + cand_d.square()).sum().item())
    calc_diff = 0.0 if norms == 0.0 else 1.0 - 2.0 * dot / norms
    if anomaly_mismatches or failing_elements or abs(calc_diff) > 5e-6:
        raise AssertionError(
            "W2 PSUM differs from same-base row-map stock: "
            f"anomaly_mismatches={anomaly_mismatches}, "
            f"reference_nonfinite={reference_nonfinite}, "
            f"candidate_nonfinite={candidate_nonfinite}, "
            f"failing_elements={failing_elements}, "
            f"calc_diff={calc_diff}, max_abs={max_abs}, max_rel={max_rel}"
        )
    return {
        "compared_elements": compared_elements,
        "anomaly_mismatches": anomaly_mismatches,
        "reference_nonfinite": reference_nonfinite,
        "candidate_nonfinite": candidate_nonfinite,
        "failing_elements": failing_elements,
        "max_abs_error": max_abs,
        "max_rel_error": max_rel,
        "calc_diff": calc_diff,
        "calc_diff_limit": 5e-6,
        "rtol": 2e-2,
        "atol": 2e-2,
    }


def _validate(manifest: Path) -> dict[str, Any]:
    import torch

    os.environ["SGLANG_GLM52_W2_PREFILL_MANIFEST"] = str(manifest)
    candidate = _load_candidate(str(CANDIDATE))
    assert candidate is not None
    runtime = Runtime(get_workload("moe_w2_grouped_prefill_m4096"), candidate)
    try:
        inputs = runtime.build_inputs()
        tensor_contract = _assert_tensor_contract(inputs)
        exact_counts = tuple(int(value) for value in inputs["raw_m_initial_cpu"])
        if sum(exact_counts) != 32982:
            raise AssertionError("Task 28 exact valid-row fixture changed")
        exact_endpoint_last = int(inputs["endpoint"][-1].item())
        if exact_endpoint_last != 35101:
            raise AssertionError("Task 28 exact endpoint fixture changed")

        reference_out = inputs["out"]
        candidate_out = torch.empty_strided(
            reference_out.shape,
            reference_out.stride(),
            device=reference_out.device,
            dtype=reference_out.dtype,
        )
        reference_guard = torch.empty_strided(
            reference_out.shape,
            reference_out.stride(),
            device=reference_out.device,
            dtype=reference_out.dtype,
        )
        if len(
            {
                int(reference_out.data_ptr()),
                int(candidate_out.data_ptr()),
                int(reference_guard.data_ptr()),
            }
        ) != 3:
            raise AssertionError("stock, candidate, and guard outputs alias")

        stream = torch.cuda.Stream(device=runtime.device)
        cases = []
        previous_signature = None
        for case in _cases(exact_counts):
            rowmap, endpoint, segments = _layout(
                torch, case["counts"], runtime.device
            )
            inputs["m_indices"].copy_(rowmap)
            inputs["endpoint"].copy_(endpoint)
            _set_data_pattern(torch, inputs, case, segments)
            metadata_before = {
                "rowmap": rowmap.clone(),
                "endpoint": endpoint.clone(),
                "activation_scale": inputs["activation_scale"].clone(),
                "weight_scale": inputs["weight_scale"].clone(),
            }
            reference_out.fill_(MOE_OUTPUT_POISON)
            candidate_out.fill_(MOE_OUTPUT_POISON)
            stream.wait_stream(torch.cuda.current_stream(runtime.device))
            with torch.cuda.stream(stream):
                stock_return = runtime.w2_prefill_runtime.reference_launcher(
                    (inputs["activation_fp8"], inputs["activation_scale"]),
                    (inputs["weight_fp8"], inputs["weight_scale"]),
                    reference_out,
                    inputs["m_indices"],
                    inputs["endpoint"],
                )
                reference_guard.copy_(reference_out)
                candidate_return = runtime.w2_prefill_runtime.candidate_launcher(
                    (inputs["activation_fp8"], inputs["activation_scale"]),
                    (inputs["weight_fp8"], inputs["weight_scale"]),
                    candidate_out,
                    inputs["m_indices"],
                    inputs["endpoint"],
                )
            stream.synchronize()
            if stock_return is not None or candidate_return is not None:
                raise AssertionError("W2 launch changed the exact None return ABI")
            if not torch.equal(
                reference_out.view(torch.int16),
                reference_guard.view(torch.int16),
            ):
                raise AssertionError("candidate launch changed the distinct stock output")
            if not torch.equal(inputs["m_indices"], metadata_before["rowmap"]):
                raise AssertionError("W2 launch mutated the stock row map")
            if not torch.equal(inputs["endpoint"], metadata_before["endpoint"]):
                raise AssertionError("W2 launch mutated the Task 28 endpoint")
            for name in ("activation_scale", "weight_scale"):
                if not torch.equal(inputs[name], metadata_before[name]):
                    raise AssertionError(f"W2 launch mutated packed scale {name}")

            comparison = _compare_valid(
                torch, reference_guard, candidate_out, segments
            )
            gap = _assert_candidate_gap_envelope(candidate_out, segments)
            valid_signature = 0.0
            for row_slice in _valid_row_slices(segments):
                values = candidate_out[row_slice]
                finite = torch.where(
                    torch.isfinite(values),
                    values.float(),
                    torch.zeros((), device=values.device),
                )
                valid_signature += float(finite.sum().item())
            changed_from_previous = (
                None
                if previous_signature is None
                else valid_signature != previous_signature
            )
            previous_signature = valid_signature
            cases.append(
                {
                    "name": case["name"],
                    "counts": list(case["counts"]),
                    "valid_rows": sum(case["counts"]),
                    "aligned_rows": case["aligned_rows"],
                    "repeated_endpoint_intervals": sum(
                        left == right
                        for left, right in zip(
                            endpoint.tolist(), endpoint.tolist()[1:]
                        )
                    ),
                    "minimum_count": min(case["counts"]),
                    "maximum_count": max(case["counts"]),
                    "data_pattern": case["data"],
                    "stock_return": None,
                    "candidate_return": None,
                    "stock_output_preserved_after_candidate": True,
                    "metadata_and_packed_scales_immutable": True,
                    "candidate_gap_behavior": gap,
                    "comparison": comparison,
                    "valid_output_signature": valid_signature,
                    "changed_from_previous_case": changed_from_previous,
                }
            )

        return {
            "status": "pass",
            "tensor_contract": tensor_contract,
            "output_ownership_distinct": True,
            "nondefault_stream": int(stream.cuda_stream),
            "runtime_identity": runtime.w2_prefill_runtime.identity,
            "exact_fixture": {
                "valid_rows": sum(exact_counts),
                "aligned_rows": ROWS,
                "endpoint_last": exact_endpoint_last,
            },
            "cases": cases,
        }
    finally:
        runtime.close()
        del runtime
        torch.cuda.empty_cache()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = args.manifest.expanduser().resolve()
    result = {
        "schema_version": 1,
        "kind": "glm52_task30_w2_same_base_correctness",
        "manifest": str(manifest),
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "validation": _validate(manifest),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, args.output)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
