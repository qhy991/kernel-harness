#!/usr/bin/env python3
"""Task-29 exact correctness, leaf, region and identity measurements.

Every CUDA invocation of this program must be admitted by
``/home/qinhaiyan/glm52-goal-runs/with_flexible_gpu.sh``.  The program never
selects stock as the explicit candidate arm: candidate calls enter the
Task-29 implementation directly and fail on any ABI error.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import torch

from serving_native.contract_v2 import (
    PERFORMANCE_THRESHOLD,
    git_repository,
    latency_summary,
    profile_cuda_callable,
    sha256_file,
    utc_now,
)

EXPERTS = 32
ALIGNED_M = 35200
VALID_M = 32982
W13_K = 6144
GATE_UP = 4096
HIDDEN = 2048
W2_N = 6144
GROUP_SIZE = 128
PACKED_WORDS = 4
VARIANT = "cuda_s8_v16_b128"
VARIANT_CHOICES = (
    "endpoint512_w4",
    "endpoint1024_w8",
    "endpoint2048_w8",
    "cuda_s8_v16_b128",
    "cuda_s16_v8_b256",
    "cuda_s8_v16_b128_cgld",
)
POISON_BYTE = 0xA5
POISON_WORD = 0x5A5A5A5A

RAW_COUNTS = (
    1061,
    975,
    985,
    1046,
    1044,
    1049,
    1016,
    1027,
    1043,
    1059,
    1065,
    1038,
    1045,
    1014,
    995,
    1015,
    1104,
    1051,
    1047,
    996,
    1023,
    999,
    995,
    984,
    1073,
    1029,
    1053,
    997,
    1021,
    1050,
    1030,
    1053,
)
ALIGNED_COUNTS = (
    1152,
    1024,
    1024,
    1152,
    1152,
    1152,
    1024,
    1152,
    1152,
    1152,
    1152,
    1152,
    1152,
    1024,
    1024,
    1024,
    1152,
    1152,
    1152,
    1024,
    1024,
    1024,
    1024,
    1024,
    1152,
    1152,
    1152,
    1024,
    1024,
    1152,
    1152,
    1152,
)
FIXED_ENDPOINTS = (
    1061,
    2127,
    3161,
    4246,
    5396,
    6553,
    7672,
    8707,
    9875,
    11043,
    12201,
    13326,
    14485,
    15606,
    16611,
    17655,
    18768,
    19867,
    21015,
    22116,
    23167,
    24167,
    25187,
    26200,
    27313,
    28421,
    29597,
    30693,
    31741,
    32794,
    33926,
    35101,
)


def _sglang_root() -> Path:
    raw = os.environ.get("TASK29_SGLANG_ROOT", "").strip()
    if not raw:
        raise RuntimeError("TASK29_SGLANG_ROOT must identify the Task-29 checkout")
    path = Path(raw).resolve()
    if not (path / "python" / "sglang").is_dir():
        raise RuntimeError(f"invalid Task-29 SGLang root: {path}")
    return path


def _output_path(value: str) -> Path:
    path = Path(value).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def _check_device() -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("Task-29 measurements require CUDA")
    if torch.cuda.device_count() != 1:
        raise RuntimeError(
            "the flexible-GPU wrapper must expose exactly one physical B200"
        )
    if torch.cuda.get_device_capability(0) != (10, 0):
        raise RuntimeError("Task-29 measurements require sm_100")
    import triton

    if triton.__version__ != "3.6.0":
        raise RuntimeError(f"Task-29 requires Triton 3.6.0, got {triton.__version__}")
    return {
        "logical_device": 0,
        "name": torch.cuda.get_device_name(0),
        "capability": list(torch.cuda.get_device_capability(0)),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "triton": triton.__version__,
    }


def _rowmap(device: torch.device) -> torch.Tensor:
    return torch.repeat_interleave(
        torch.arange(EXPERTS, device=device, dtype=torch.int32),
        torch.tensor(ALIGNED_COUNTS, device=device, dtype=torch.int64),
    )


def _endpoints_from_counts(counts: tuple[int, ...]) -> tuple[int, ...]:
    if len(counts) != EXPERTS:
        raise ValueError("endpoint fixture must contain 32 counts")
    endpoints: list[int] = []
    start = 0
    for count, aligned in zip(counts, ALIGNED_COUNTS):
        if count < 0 or count > aligned:
            raise ValueError(f"invalid live count {count} for aligned slab {aligned}")
        endpoints.append(start + count)
        start += aligned
    if start != ALIGNED_M:
        raise AssertionError("aligned fixture drifted")
    return tuple(endpoints)


def _valid_mask(
    rowmap: torch.Tensor, endpoint: torch.Tensor
) -> torch.Tensor:
    rows = torch.arange(ALIGNED_M, device=rowmap.device, dtype=torch.int32)
    return rows < endpoint[rowmap.to(torch.int64)]


def _scale_storage(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    storage = torch.empty(
        (PACKED_WORDS, ALIGNED_M), device=device, dtype=torch.int32
    )
    return storage, storage.transpose(0, 1)


def _fill_gateup(
    gateup: torch.Tensor,
    pattern: str,
    *,
    seed: int,
) -> None:
    generator = torch.Generator(device=gateup.device)
    generator.manual_seed(seed)
    if pattern == "random":
        gateup.normal_(mean=0.0, std=1.75, generator=generator)
        return
    if pattern == "zero":
        gateup.zero_()
        return
    if pattern == "ramp":
        row = torch.linspace(
            -8.0,
            8.0,
            GATE_UP,
            device=gateup.device,
            dtype=torch.float32,
        ).to(torch.bfloat16)
        gateup.copy_(row.unsqueeze(0).expand_as(gateup))
        return
    if pattern == "extreme_finite":
        values = torch.tensor(
            [
                -65504.0,
                -1024.0,
                -448.0,
                -1.0,
                -0.0,
                0.0,
                1.0,
                448.0,
                1024.0,
                65504.0,
            ],
            device=gateup.device,
            dtype=torch.bfloat16,
        )
        indices = torch.arange(
            GATE_UP, device=gateup.device, dtype=torch.int64
        ).remainder(values.numel())
        row = values[indices]
        gateup.copy_(row.unsqueeze(0).expand_as(gateup))
        return
    if pattern == "near_clamp":
        gate = torch.linspace(
            -12.0,
            12.0,
            HIDDEN,
            device=gateup.device,
            dtype=torch.float32,
        ).to(torch.bfloat16)
        up_values = torch.tensor(
            [-896.0, -448.5, -448.0, -447.5, 447.5, 448.0, 448.5, 896.0],
            device=gateup.device,
            dtype=torch.bfloat16,
        )
        up = up_values[
            torch.arange(HIDDEN, device=gateup.device).remainder(
                up_values.numel()
            )
        ]
        row = torch.cat((gate, up))
        gateup.copy_(row.unsqueeze(0).expand_as(gateup))
        return
    if pattern == "group_boundaries":
        gateup.normal_(mean=0.0, std=0.5, generator=generator)
        for boundary in range(0, HIDDEN, GROUP_SIZE):
            for delta, value in (
                (-1, -7.0),
                (0, 7.0),
                (1, -3.5),
                (GROUP_SIZE - 1, 3.5),
            ):
                column = min(HIDDEN - 1, max(0, boundary + delta))
                gateup[:, column].fill_(value)
                gateup[:, HIDDEN + column].fill_(448.0 + delta / 16.0)
        return
    if pattern == "exceptional":
        gateup.normal_(mean=0.0, std=1.0, generator=generator)
        patches = (
            (0, float("nan")),
            (1, float("inf")),
            (2, -float("inf")),
            (127, float("nan")),
            (128, float("inf")),
            (HIDDEN, float("nan")),
            (HIDDEN + 1, float("inf")),
            (HIDDEN + 2, -float("inf")),
        )
        for column, value in patches:
            gateup[:16, column].fill_(value)
        return
    raise ValueError(f"unknown Task-29 input pattern {pattern!r}")


@dataclass
class LeafFixture:
    gateup: torch.Tensor
    rowmap: torch.Tensor
    endpoint: torch.Tensor
    reference_mid: torch.Tensor
    reference_q: torch.Tensor
    reference_scale_storage: torch.Tensor
    reference_scale: torch.Tensor
    candidate_q: torch.Tensor
    candidate_scale_storage: torch.Tensor
    candidate_scale: torch.Tensor


def build_leaf(*, seed: int = 29000, pattern: str = "random") -> LeafFixture:
    device = torch.device("cuda", 0)
    gateup = torch.empty(
        (ALIGNED_M, GATE_UP), device=device, dtype=torch.bfloat16
    )
    _fill_gateup(gateup, pattern, seed=seed)
    reference_scale_storage, reference_scale = _scale_storage(device)
    candidate_scale_storage, candidate_scale = _scale_storage(device)
    return LeafFixture(
        gateup=gateup,
        rowmap=_rowmap(device),
        endpoint=torch.tensor(FIXED_ENDPOINTS, device=device, dtype=torch.int32),
        reference_mid=torch.empty(
            (ALIGNED_M, HIDDEN), device=device, dtype=torch.bfloat16
        ),
        reference_q=torch.empty(
            (ALIGNED_M, HIDDEN), device=device, dtype=torch.float8_e4m3fn
        ),
        reference_scale_storage=reference_scale_storage,
        reference_scale=reference_scale,
        candidate_q=torch.empty(
            (ALIGNED_M, HIDDEN), device=device, dtype=torch.float8_e4m3fn
        ),
        candidate_scale_storage=candidate_scale_storage,
        candidate_scale=candidate_scale,
    )


def stock_leaf_into(
    gateup: torch.Tensor,
    mid: torch.Tensor,
    output: torch.Tensor,
    scale: torch.Tensor,
) -> None:
    from sglang.jit_kernel.activation import silu_and_mul
    from sglang.kernels.ops.quantization.fp8_kernel import (
        _run_per_token_group_quant_8bit_kernel,
        fp8_max,
        fp8_min,
    )

    silu_and_mul(gateup, mid)
    _run_per_token_group_quant_8bit_kernel(
        mid,
        output,
        scale,
        GROUP_SIZE,
        1.0e-10,
        fp8_min,
        fp8_max,
        column_major_scales=True,
        scale_ue8m0=True,
        fuse_silu_and_mul=False,
        masked_m=None,
        enable_v2=None,
    )


def candidate_leaf_into(
    gateup: torch.Tensor,
    output: torch.Tensor,
    scale_storage: torch.Tensor,
    rowmap: torch.Tensor,
    endpoint: torch.Tensor,
) -> None:
    from sglang.srt.layers.glm52_opt.swiglu_quant_prefill import (
        silu_mul_quant_packed_into,
    )

    silu_mul_quant_packed_into(
        gateup,
        output,
        scale_storage,
        rowmap,
        endpoint,
        variant=VARIANT,
        graph_mode=False,
        pdl=True,
    )


def run_leaf_reference(fixture: LeafFixture) -> None:
    stock_leaf_into(
        fixture.gateup,
        fixture.reference_mid,
        fixture.reference_q,
        fixture.reference_scale,
    )


def run_leaf_candidate(fixture: LeafFixture) -> None:
    candidate_leaf_into(
        fixture.gateup,
        fixture.candidate_q,
        fixture.candidate_scale_storage,
        fixture.rowmap,
        fixture.endpoint,
    )


def _poison_candidate(fixture: LeafFixture) -> None:
    fixture.candidate_q.view(torch.uint8).fill_(POISON_BYTE)
    fixture.candidate_scale_storage.fill_(POISON_WORD)


def _leaf_correctness(fixture: LeafFixture) -> dict[str, Any]:
    torch.cuda.synchronize()
    valid = _valid_mask(fixture.rowmap, fixture.endpoint)
    invalid = ~valid
    q_mismatch = int(
        (
            fixture.reference_q.view(torch.uint8)[valid]
            != fixture.candidate_q.view(torch.uint8)[valid]
        )
        .count_nonzero()
        .item()
    )
    scale_mismatch = int(
        (fixture.reference_scale[valid] != fixture.candidate_scale[valid])
        .count_nonzero()
        .item()
    )
    ref_fp32 = fixture.reference_q[valid].float()
    cand_fp32 = fixture.candidate_q[valid].float()
    if ref_fp32.numel():
        finite = torch.isfinite(ref_fp32) & torch.isfinite(cand_fp32)
        if bool(finite.any().item()):
            absolute = (ref_fp32[finite] - cand_fp32[finite]).abs()
            relative = absolute / ref_fp32[finite].abs().clamp_min(1.0e-12)
            max_abs = float(absolute.max().item())
            max_rel = float(relative.max().item())
        else:
            max_abs = 0.0
            max_rel = 0.0
    else:
        max_abs = 0.0
        max_rel = 0.0
    result = {
        "valid_rows": int(valid.count_nonzero().item()),
        "q_elements_compared": int(valid.count_nonzero().item()) * HIDDEN,
        "scale_words_compared": int(valid.count_nonzero().item())
        * PACKED_WORDS,
        "fp8_byte_mismatches": q_mismatch,
        "packed_word_mismatches": scale_mismatch,
        "max_abs_final_fp8_numeric_error": max_abs,
        "max_rel_final_fp8_numeric_error": max_rel,
        "candidate_gap_fp8_poison_preserved": bool(
            (
                fixture.candidate_q.view(torch.uint8)[invalid]
                == POISON_BYTE
            )
            .all()
            .item()
        ),
        "candidate_gap_scale_poison_preserved": bool(
            (fixture.candidate_scale[invalid] == POISON_WORD).all().item()
        ),
    }
    result["passed"] = (
        q_mismatch == 0
        and scale_mismatch == 0
        and result["candidate_gap_fp8_poison_preserved"]
        and result["candidate_gap_scale_poison_preserved"]
    )
    return result


def correctness_matrix() -> dict[str, Any]:
    fixture = build_leaf(seed=29010)
    distribution_cases = {
        "fixed": RAW_COUNTS,
        "no_live_rows": tuple(0 for _ in range(EXPERTS)),
        "all_live_rows": ALIGNED_COUNTS,
        "one_dominant_expert": (
            ALIGNED_COUNTS[0],
            *(0 for _ in range(EXPERTS - 1)),
        ),
        "empty_experts_and_repeated_endpoints": tuple(
            aligned if index % 4 == 0 else 0
            for index, aligned in enumerate(ALIGNED_COUNTS)
        ),
        "uniform": tuple(min(1000, aligned) for aligned in ALIGNED_COUNTS),
        "skewed": tuple(
            min(aligned, 64 + ((index * 337) % aligned))
            for index, aligned in enumerate(ALIGNED_COUNTS)
        ),
        "tile_boundaries": tuple(
            min(
                aligned,
                (1, 127, 128, 129, 511, 512, 513, 1023)[index % 8],
            )
            for index, aligned in enumerate(ALIGNED_COUNTS)
        ),
    }
    cases: list[dict[str, Any]] = []
    for index, (name, counts) in enumerate(distribution_cases.items()):
        _fill_gateup(fixture.gateup, "random", seed=29100 + index)
        fixture.endpoint.copy_(
            torch.tensor(
                _endpoints_from_counts(tuple(counts)),
                device=fixture.endpoint.device,
                dtype=torch.int32,
            )
        )
        _poison_candidate(fixture)
        run_leaf_reference(fixture)
        run_leaf_candidate(fixture)
        observation = _leaf_correctness(fixture)
        cases.append(
            {
                "category": "metadata_distribution",
                "name": name,
                "raw_counts": list(counts),
                "endpoints": list(_endpoints_from_counts(tuple(counts))),
                **observation,
            }
        )

    fixture.endpoint.copy_(
        torch.tensor(
            FIXED_ENDPOINTS, device=fixture.endpoint.device, dtype=torch.int32
        )
    )
    for index, pattern in enumerate(
        (
            "random",
            "zero",
            "ramp",
            "extreme_finite",
            "near_clamp",
            "group_boundaries",
            "exceptional",
        )
    ):
        _fill_gateup(fixture.gateup, pattern, seed=29200 + index)
        _poison_candidate(fixture)
        run_leaf_reference(fixture)
        run_leaf_candidate(fixture)
        cases.append(
            {
                "category": "value_pattern",
                "name": pattern,
                **_leaf_correctness(fixture),
            }
        )

    # Eager freshness: both the data and the endpoint tensor change in place.
    _fill_gateup(fixture.gateup, "zero", seed=29300)
    fixture.endpoint.copy_(
        torch.tensor(
            _endpoints_from_counts(tuple(0 for _ in range(EXPERTS))),
            device=fixture.endpoint.device,
            dtype=torch.int32,
        )
    )
    _poison_candidate(fixture)
    run_leaf_candidate(fixture)
    torch.cuda.synchronize()
    first_snapshot = fixture.candidate_q.view(torch.uint8).clone()
    _fill_gateup(fixture.gateup, "ramp", seed=29301)
    fixture.endpoint.copy_(
        torch.tensor(
            FIXED_ENDPOINTS, device=fixture.endpoint.device, dtype=torch.int32
        )
    )
    _poison_candidate(fixture)
    run_leaf_reference(fixture)
    run_leaf_candidate(fixture)
    torch.cuda.synchronize()
    second_snapshot = fixture.candidate_q.view(torch.uint8)
    eager_changed = bool(first_snapshot.ne(second_snapshot).any().item())
    eager_observation = {
        "input_and_endpoint_mutated_in_place": True,
        "output_changed": eager_changed,
        "fresh_result_exact": _leaf_correctness(fixture)["passed"],
    }

    # A non-default stream must own the launch and its writes.
    stream = torch.cuda.Stream()
    _poison_candidate(fixture)
    with torch.cuda.stream(stream):
        run_leaf_candidate(fixture)
        completion = torch.cuda.Event()
        completion.record(stream)
    stream.synchronize()
    stream_observation = {
        "non_default_stream_id": int(stream.cuda_stream),
        "default_stream_id": int(torch.cuda.default_stream().cuda_stream),
        "non_default_stream": int(stream.cuda_stream)
        != int(torch.cuda.default_stream().cuda_stream),
        "completion_event_recorded": bool(completion.query()),
        "exact_after_stream_sync": _leaf_correctness(fixture)["passed"],
    }

    # Explicit failures happen before a launch and preserve caller poison.
    from sglang.srt.layers.glm52_opt.swiglu_quant_prefill import (
        silu_mul_quant_packed_explicit,
    )

    failures: list[dict[str, Any]] = []
    failure_specs = (
        ("wrong_group", {"group_size": 64}),
        ("swiglu_limit", {"group_size": 128, "swiglu_limit": 1.0}),
        ("swizzle", {"group_size": 128, "swizzle": True}),
        ("wrong_scale_abi", {"group_size": 128, "scale_ue8m0": False}),
        ("pdl_disabled", {"group_size": 128, "pdl": False}),
    )
    for name, kwargs in failure_specs:
        try:
            silu_mul_quant_packed_explicit(
                fixture.gateup,
                fixture.rowmap,
                fixture.endpoint,
                variant=VARIANT,
                **kwargs,
            )
        except RuntimeError as exc:
            failures.append(
                {"name": name, "raised": True, "message": str(exc)}
            )
        else:
            failures.append({"name": name, "raised": False, "message": ""})

    # Automatic production dispatch remains stock unless startup armed this
    # exact bucket. Even when armed, decode and unrelated contiguous shapes
    # return None before metadata validation or candidate output allocation.
    task29_module = importlib.import_module(
        "sglang.srt.layers.glm52_opt.swiglu_quant_prefill"
    )
    prior_state = task29_module._STATE
    automatic_dispatch: dict[str, Any] = {}
    try:
        task29_module._STATE = task29_module._DispatchState(
            False, "correctness_default_off"
        )
        default_off_result = task29_module.maybe_silu_mul_quant_packed(
            fixture.gateup,
            fixture.rowmap,
            fixture.endpoint,
            group_size=GROUP_SIZE,
            swiglu_limit=None,
            swizzle=False,
            column_major_scales=True,
            scale_tma_aligned=True,
            scale_ue8m0=True,
            pdl=True,
        )
        task29_module._STATE = task29_module._DispatchState(
            True,
            "correctness_armed",
            variant=VARIANT,
            gpu_id=0,
            graph_mode=False,
        )
        masked_decode = fixture.gateup[:32]
        unrelated_contiguous = fixture.gateup[:1024]
        masked_decode_result = task29_module.maybe_silu_mul_quant_packed(
            masked_decode,
            None,
            None,
            group_size=GROUP_SIZE,
            swiglu_limit=None,
            swizzle=False,
            column_major_scales=True,
            scale_tma_aligned=True,
            scale_ue8m0=True,
            pdl=True,
        )
        unrelated_result = task29_module.maybe_silu_mul_quant_packed(
            unrelated_contiguous,
            None,
            None,
            group_size=GROUP_SIZE,
            swiglu_limit=None,
            swizzle=False,
            column_major_scales=True,
            scale_tma_aligned=True,
            scale_ue8m0=True,
            pdl=True,
        )
        exact_missing_metadata_raised = False
        exact_missing_metadata_message = ""
        try:
            task29_module.maybe_silu_mul_quant_packed(
                fixture.gateup,
                None,
                fixture.endpoint,
                group_size=GROUP_SIZE,
                swiglu_limit=None,
                swizzle=False,
                column_major_scales=True,
                scale_tma_aligned=True,
                scale_ue8m0=True,
                pdl=True,
            )
        except RuntimeError as exc:
            exact_missing_metadata_raised = True
            exact_missing_metadata_message = str(exc)
        automatic_dispatch = {
            "default_off_exact_bucket_returns_none": default_off_result is None,
            "masked_decode_shape": list(masked_decode.shape),
            "masked_decode_is_contiguous": masked_decode.is_contiguous(),
            "masked_decode_returns_none": masked_decode_result is None,
            "unrelated_shape": list(unrelated_contiguous.shape),
            "unrelated_is_contiguous": unrelated_contiguous.is_contiguous(),
            "unrelated_returns_none": unrelated_result is None,
            "exact_missing_metadata_raised": exact_missing_metadata_raised,
            "exact_missing_metadata_message": exact_missing_metadata_message,
        }
        automatic_dispatch["passed"] = all(
            (
                automatic_dispatch[
                    "default_off_exact_bucket_returns_none"
                ],
                automatic_dispatch["masked_decode_is_contiguous"],
                automatic_dispatch["masked_decode_returns_none"],
                automatic_dispatch["unrelated_is_contiguous"],
                automatic_dispatch["unrelated_returns_none"],
                automatic_dispatch["exact_missing_metadata_raised"],
            )
        )
    finally:
        task29_module._STATE = prior_state

    passed = (
        all(bool(case["passed"]) for case in cases)
        and eager_observation["output_changed"]
        and eager_observation["fresh_result_exact"]
        and stream_observation["non_default_stream"]
        and stream_observation["completion_event_recorded"]
        and stream_observation["exact_after_stream_sync"]
        and all(item["raised"] for item in failures)
        and bool(automatic_dispatch["passed"])
    )
    return {
        "schema": "task29_swiglu_quant_correctness_v1",
        "created_at": utc_now(),
        "variant": VARIANT,
        "device": _check_device(),
        "fixed_abi": {
            "experts": EXPERTS,
            "valid_rows": VALID_M,
            "aligned_rows": ALIGNED_M,
            "gate_up": GATE_UP,
            "output_width": HIDDEN,
            "group_size": GROUP_SIZE,
            "packed_scale_shape": [ALIGNED_M, PACKED_WORDS],
            "packed_scale_stride": [1, ALIGNED_M],
        },
        "output_contract": {
            "fp8": {
                "shape": list(fixture.candidate_q.shape),
                "stride": list(fixture.candidate_q.stride()),
                "dtype": str(fixture.candidate_q.dtype),
                "storage_offset": fixture.candidate_q.storage_offset(),
            },
            "scale_view": {
                "shape": list(fixture.candidate_scale.shape),
                "stride": list(fixture.candidate_scale.stride()),
                "dtype": str(fixture.candidate_scale.dtype),
                "storage_offset": fixture.candidate_scale.storage_offset(),
                "same_data_pointer_as_physical_storage": (
                    fixture.candidate_scale.data_ptr()
                    == fixture.candidate_scale_storage.data_ptr()
                ),
            },
        },
        "cases": cases,
        "eager_freshness": eager_observation,
        "stream": stream_observation,
        "explicit_failures": failures,
        "automatic_dispatch": automatic_dispatch,
        "passed": passed,
    }


def _performance_estimates(
    raw_samples: list[dict[str, Any]],
) -> dict[str, Any]:
    reference_values: list[float] = []
    candidate_values: list[float] = []
    by_order: dict[str, list[float]] = {"AB": [], "BA": []}
    for offset in range(0, len(raw_samples), 2):
        pair = raw_samples[offset : offset + 2]
        if len(pair) != 2:
            raise RuntimeError("incomplete Task-29 ordered pair")
        order = str(pair[0]["order"])
        if order not in by_order or pair[1]["order"] != order:
            raise RuntimeError("malformed Task-29 pair order")
        values = {
            str(sample["implementation"]): float(sample["latency_ms"])
            for sample in pair
        }
        if set(values) != {"reference", "candidate"}:
            raise RuntimeError("Task-29 pair lacks an explicit arm")
        reference_values.append(values["reference"])
        candidate_values.append(values["candidate"])
        by_order[order].append(values["reference"] / values["candidate"])
    if not by_order["AB"] or not by_order["BA"]:
        raise RuntimeError("Task-29 series requires both AB and BA pairs")
    pooled = statistics.median(reference_values) / statistics.median(
        candidate_values
    )
    ab = statistics.median(by_order["AB"])
    ba = statistics.median(by_order["BA"])
    balanced = math.sqrt(ab * ba)
    estimates = {
        "pooled_speedup": pooled,
        "order_balanced_speedup": balanced,
        "ab_median_speedup": ab,
        "ba_median_speedup": ba,
    }
    return {
        **estimates,
        "all_finite": all(
            math.isfinite(value) and value > 0.0
            for value in estimates.values()
        ),
    }


def _time_one(fn: Callable[[], None]) -> float:
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    fn()
    end.record()
    end.synchronize()
    return float(start.elapsed_time(end))


def measure_three_series(
    reference: Callable[[], None],
    candidate: Callable[[], None],
    *,
    prepare_series: Callable[[int], None],
    warmup_pairs: int = 3,
    repeat_pairs: int = 10,
) -> list[dict[str, Any]]:
    series_records: list[dict[str, Any]] = []
    for series_index in range(3):
        prepare_series(series_index)
        for _ in range(warmup_pairs):
            reference()
            candidate()
        torch.cuda.synchronize()
        start_order = "AB" if series_index % 2 == 0 else "BA"
        raw: list[dict[str, Any]] = []
        reference_values: list[float] = []
        candidate_values: list[float] = []
        for pair_index in range(repeat_pairs):
            order = (
                start_order
                if pair_index % 2 == 0
                else ("BA" if start_order == "AB" else "AB")
            )
            sequence = (
                (("reference", reference), ("candidate", candidate))
                if order == "AB"
                else (("candidate", candidate), ("reference", reference))
            )
            for position, (implementation, fn) in enumerate(sequence):
                latency = _time_one(fn)
                raw.append(
                    {
                        "sequence": len(raw),
                        "pair_index": pair_index,
                        "position": position,
                        "order": order,
                        "implementation": implementation,
                        "latency_ms": latency,
                    }
                )
                if implementation == "reference":
                    reference_values.append(latency)
                else:
                    candidate_values.append(latency)
        estimates = _performance_estimates(raw)
        passes = estimates["all_finite"] and all(
            estimates[name] >= PERFORMANCE_THRESHOLD
            for name in (
                "pooled_speedup",
                "order_balanced_speedup",
                "ab_median_speedup",
                "ba_median_speedup",
            )
        )
        series_records.append(
            {
                "series_index": series_index,
                "start_order": start_order,
                "warmup_pairs": warmup_pairs,
                "repeat_pairs": repeat_pairs,
                "raw_ordered_samples": raw,
                "reference": latency_summary(reference_values),
                "candidate": latency_summary(candidate_values),
                "performance_estimates": estimates,
                "passes_3pct_gate": passes,
            }
        )
    return series_records


def _source_provenance() -> dict[str, Any]:
    sglang_root = _sglang_root()
    candidate_source = (
        sglang_root
        / "python/sglang/srt/layers/glm52_opt/kernels/cuda/swiglu_quant_prefill.cu"
    )
    triton_source = (
        sglang_root
        / "python/sglang/srt/layers/glm52_opt/swiglu_quant_prefill.py"
    )
    return {
        "kernel_harness": git_repository(Path.cwd()),
        "sglang": git_repository(sglang_root),
        "candidate_cuda": {
            "path": str(candidate_source),
            "sha256": sha256_file(candidate_source),
        },
        "portfolio_python": {
            "path": str(triton_source),
            "sha256": sha256_file(triton_source),
        },
    }


def leaf_benchmark(*, identity: bool) -> dict[str, Any]:
    fixture = build_leaf(seed=29400)
    if identity:
        other_mid = torch.empty_like(fixture.reference_mid)
        other_q = torch.empty_like(fixture.reference_q)
        _, other_scale = _scale_storage(fixture.gateup.device)

        def candidate() -> None:
            stock_leaf_into(fixture.gateup, other_mid, other_q, other_scale)

    else:

        def candidate() -> None:
            run_leaf_candidate(fixture)

    def reference() -> None:
        run_leaf_reference(fixture)

    def prepare(series_index: int) -> None:
        _fill_gateup(
            fixture.gateup,
            "random",
            seed=29410 + series_index,
        )
        fixture.endpoint.copy_(
            torch.tensor(
                FIXED_ENDPOINTS,
                device=fixture.endpoint.device,
                dtype=torch.int32,
            )
        )
        if not identity:
            # This sentinel setup is outside both measured arms.  It makes the
            # gap-preservation assertion deterministic without adding any
            # launch to the candidate callable.
            _poison_candidate(fixture)
        reference()
        candidate()
        torch.cuda.synchronize()
        if not identity:
            correctness = _leaf_correctness(fixture)
            if not correctness["passed"]:
                raise AssertionError(
                    f"leaf correctness failed before series: {correctness}"
                )

    prepare(0)
    reference_profile = profile_cuda_callable(torch, reference)
    candidate_profile = profile_cuda_callable(torch, candidate)
    series = measure_three_series(
        reference,
        candidate,
        prepare_series=prepare,
    )
    passes = (
        False if identity else all(item["passes_3pct_gate"] for item in series)
    )
    return {
        "schema": "task29_swiglu_quant_leaf_benchmark_v1",
        "created_at": utc_now(),
        "boundary": "stock_precise_activation_plus_stock_packed_quant",
        "candidate": (
            "stock_identity_independent_buffers"
            if identity
            else VARIANT
        ),
        "identity_control": identity,
        "explicit_candidate_never_delegates_to_stock": not identity,
        "device": _check_device(),
        "source": _source_provenance(),
        "profiles": {
            "reference": reference_profile,
            "candidate": candidate_profile,
        },
        "series": series,
        "all_required_series_pass": passes,
    }


@dataclass
class RegionFixture:
    w13_input: torch.Tensor
    w13_input_scale: torch.Tensor
    w13_weight: torch.Tensor
    w13_weight_scale: torch.Tensor
    rowmap: torch.Tensor
    endpoint: torch.Tensor
    gateup_reference: torch.Tensor
    gateup_candidate: torch.Tensor
    reference_mid: torch.Tensor
    reference_q: torch.Tensor
    reference_scale_storage: torch.Tensor
    reference_scale: torch.Tensor
    candidate_q: torch.Tensor
    candidate_scale_storage: torch.Tensor
    candidate_scale: torch.Tensor
    w2_weight: torch.Tensor
    w2_weight_scale: torch.Tensor
    output_reference: torch.Tensor
    output_candidate: torch.Tensor
    deep_gemm_state: dict[str, Any]


def _quantize_weight(
    deep_gemm: Any,
    *,
    n: int,
    k: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator(device="cuda")
    generator.manual_seed(seed)
    weight_bf16 = torch.empty(
        (EXPERTS, n, k), device="cuda", dtype=torch.bfloat16
    )
    weight_bf16.normal_(
        mean=0.0, std=k**-0.5, generator=generator
    )
    pairs = [
        deep_gemm.utils.math.per_block_cast_to_fp8(
            weight_bf16[expert], use_ue8m0=True
        )
        for expert in range(EXPERTS)
    ]
    weight = torch.stack([pair[0] for pair in pairs])
    scale = torch.stack([pair[1] for pair in pairs])
    scale = deep_gemm.transform_sf_into_required_layout(
        scale,
        mn=n,
        k=k,
        recipe=(1, 128, 128),
        num_groups=EXPERTS,
        is_sfa=False,
    )
    del weight_bf16, pairs
    return weight, scale


def build_region() -> RegionFixture:
    import deep_gemm
    from sglang.kernels.ops.quantization.fp8_kernel import (
        sglang_per_token_group_quant_fp8,
    )
    from sglang.srt.layers import deep_gemm_wrapper

    compile_utils = importlib.import_module(
        "sglang.srt.layers.deep_gemm_wrapper.compile_utils"
    )
    compile_utils._ENABLE_JIT_DEEPGEMM_PRECOMPILE = False
    state_before = {
        "pdl": bool(deep_gemm.get_pdl()),
        "num_sms": int(deep_gemm.get_num_sms()),
        "tc_util": int(deep_gemm.get_tc_util()),
    }
    if state_before["num_sms"] != 148 or state_before["tc_util"] != 100:
        raise RuntimeError(
            f"installed DeepGEMM denominator state drifted: {state_before}"
        )
    # This is the frozen production setting applied by
    # deep_gemm_wrapper.update_deep_gemm_config after worker assignment.
    deep_gemm.set_pdl(True)
    state_after = {
        "pdl": bool(deep_gemm.get_pdl()),
        "num_sms": int(deep_gemm.get_num_sms()),
        "tc_util": int(deep_gemm.get_tc_util()),
    }
    if state_after != {"pdl": True, "num_sms": 148, "tc_util": 100}:
        raise RuntimeError(f"failed to reproduce production state: {state_after}")
    if not deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0:
        raise RuntimeError("Task-29 region requires packed UE8M0 DeepGEMM")

    generator = torch.Generator(device="cuda")
    generator.manual_seed(29500)
    input_bf16 = torch.empty(
        (ALIGNED_M, W13_K), device="cuda", dtype=torch.bfloat16
    )
    input_bf16.normal_(mean=0.0, std=1.0, generator=generator)
    start = 0
    for raw, aligned in zip(RAW_COUNTS, ALIGNED_COUNTS):
        input_bf16[start + raw : start + aligned].zero_()
        start += aligned
    w13_input, w13_input_scale = sglang_per_token_group_quant_fp8(
        input_bf16,
        GROUP_SIZE,
        column_major_scales=True,
        scale_tma_aligned=True,
        scale_ue8m0=True,
    )
    del input_bf16
    w13_weight, w13_weight_scale = _quantize_weight(
        deep_gemm, n=GATE_UP, k=W13_K, seed=29501
    )
    w2_weight, w2_weight_scale = _quantize_weight(
        deep_gemm, n=W2_N, k=HIDDEN, seed=29502
    )
    reference_scale_storage, reference_scale = _scale_storage(
        torch.device("cuda")
    )
    candidate_scale_storage, candidate_scale = _scale_storage(
        torch.device("cuda")
    )
    fixture = RegionFixture(
        w13_input=w13_input,
        w13_input_scale=w13_input_scale,
        w13_weight=w13_weight,
        w13_weight_scale=w13_weight_scale,
        rowmap=_rowmap(torch.device("cuda")),
        endpoint=torch.tensor(
            FIXED_ENDPOINTS, device="cuda", dtype=torch.int32
        ),
        gateup_reference=torch.empty(
            (ALIGNED_M, GATE_UP), device="cuda", dtype=torch.bfloat16
        ),
        gateup_candidate=torch.empty(
            (ALIGNED_M, GATE_UP), device="cuda", dtype=torch.bfloat16
        ),
        reference_mid=torch.empty(
            (ALIGNED_M, HIDDEN), device="cuda", dtype=torch.bfloat16
        ),
        reference_q=torch.empty(
            (ALIGNED_M, HIDDEN), device="cuda", dtype=torch.float8_e4m3fn
        ),
        reference_scale_storage=reference_scale_storage,
        reference_scale=reference_scale,
        candidate_q=torch.empty(
            (ALIGNED_M, HIDDEN), device="cuda", dtype=torch.float8_e4m3fn
        ),
        candidate_scale_storage=candidate_scale_storage,
        candidate_scale=candidate_scale,
        w2_weight=w2_weight,
        w2_weight_scale=w2_weight_scale,
        output_reference=torch.empty(
            (ALIGNED_M, W2_N), device="cuda", dtype=torch.bfloat16
        ),
        output_candidate=torch.empty(
            (ALIGNED_M, W2_N), device="cuda", dtype=torch.bfloat16
        ),
        deep_gemm_state={
            "before_production_setup": state_before,
            "timed_shared_state": state_after,
            "module": str(Path(deep_gemm.__file__).resolve()),
            "broad_precompile_enabled": bool(
                compile_utils._ENABLE_JIT_DEEPGEMM_PRECOMPILE
            ),
        },
    )
    expected_contracts = (
        (
            fixture.w13_input.shape == (ALIGNED_M, W13_K)
            and fixture.w13_input_scale.shape == (ALIGNED_M, 12)
            and fixture.w13_input_scale.stride() == (1, ALIGNED_M)
        ),
        (
            fixture.w13_weight.shape == (EXPERTS, GATE_UP, W13_K)
            and fixture.w13_weight_scale.shape == (EXPERTS, GATE_UP, 12)
            and fixture.w13_weight_scale.stride()
            == (GATE_UP * 12, 1, GATE_UP)
        ),
        (
            fixture.w2_weight.shape == (EXPERTS, W2_N, HIDDEN)
            and fixture.w2_weight_scale.shape == (EXPERTS, W2_N, 4)
            and fixture.w2_weight_scale.stride()
            == (W2_N * 4, 1, W2_N)
        ),
    )
    if not all(expected_contracts):
        raise RuntimeError("Task-29 region packed DeepGEMM ABI drifted")
    return fixture


def _grouped_gemm(
    lhs: tuple[torch.Tensor, torch.Tensor],
    rhs: tuple[torch.Tensor, torch.Tensor],
    output: torch.Tensor,
    rowmap: torch.Tensor,
) -> None:
    from sglang.srt.layers import deep_gemm_wrapper

    returned = deep_gemm_wrapper.grouped_gemm_nt_f8f8bf16_contig(
        lhs,
        rhs,
        output,
        rowmap,
    )
    if returned is not None:
        raise RuntimeError("stock contiguous DeepGEMM return ABI changed")


def run_region_reference(fixture: RegionFixture) -> None:
    _grouped_gemm(
        (fixture.w13_input, fixture.w13_input_scale),
        (fixture.w13_weight, fixture.w13_weight_scale),
        fixture.gateup_reference,
        fixture.rowmap,
    )
    stock_leaf_into(
        fixture.gateup_reference,
        fixture.reference_mid,
        fixture.reference_q,
        fixture.reference_scale,
    )
    _grouped_gemm(
        (fixture.reference_q, fixture.reference_scale),
        (fixture.w2_weight, fixture.w2_weight_scale),
        fixture.output_reference,
        fixture.rowmap,
    )


def run_region_candidate(fixture: RegionFixture) -> None:
    _grouped_gemm(
        (fixture.w13_input, fixture.w13_input_scale),
        (fixture.w13_weight, fixture.w13_weight_scale),
        fixture.gateup_candidate,
        fixture.rowmap,
    )
    candidate_leaf_into(
        fixture.gateup_candidate,
        fixture.candidate_q,
        fixture.candidate_scale_storage,
        fixture.rowmap,
        fixture.endpoint,
    )
    _grouped_gemm(
        (fixture.candidate_q, fixture.candidate_scale),
        (fixture.w2_weight, fixture.w2_weight_scale),
        fixture.output_candidate,
        fixture.rowmap,
    )


def _region_correctness(fixture: RegionFixture) -> dict[str, Any]:
    torch.cuda.synchronize()
    valid = _valid_mask(fixture.rowmap, fixture.endpoint)
    gateup_mismatch = int(
        (
            fixture.gateup_reference[valid].view(torch.uint16)
            != fixture.gateup_candidate[valid].view(torch.uint16)
        )
        .count_nonzero()
        .item()
    )
    fp8_mismatch = int(
        (
            fixture.reference_q[valid].view(torch.uint8)
            != fixture.candidate_q[valid].view(torch.uint8)
        )
        .count_nonzero()
        .item()
    )
    scale_mismatch = int(
        (fixture.reference_scale[valid] != fixture.candidate_scale[valid])
        .count_nonzero()
        .item()
    )
    output_mismatch = int(
        (
            fixture.output_reference[valid].view(torch.uint16)
            != fixture.output_candidate[valid].view(torch.uint16)
        )
        .count_nonzero()
        .item()
    )
    return {
        "valid_rows": int(valid.count_nonzero().item()),
        "stock_w13_bf16_bit_mismatches": gateup_mismatch,
        "activation_fp8_byte_mismatches": fp8_mismatch,
        "activation_scale_word_mismatches": scale_mismatch,
        "stock_w2_bf16_bit_mismatches": output_mismatch,
        "passed": all(
            value == 0
            for value in (
                gateup_mismatch,
                fp8_mismatch,
                scale_mismatch,
                output_mismatch,
            )
        ),
    }


def region_benchmark() -> dict[str, Any]:
    fixture = build_region()

    def prepare(series_index: int) -> None:
        # Mutate the already-quantized W13 input without changing any pointer,
        # allocation, row map, endpoint, or weight. Both arms see the same data.
        if series_index:
            fixture.w13_input.view(torch.uint8)[:, 0].bitwise_xor_(0x80)
        run_region_reference(fixture)
        run_region_candidate(fixture)
        torch.cuda.synchronize()
        correctness = _region_correctness(fixture)
        if not correctness["passed"]:
            raise AssertionError(
                f"region correctness failed before timing: {correctness}"
            )

    prepare(0)
    reference_profile = profile_cuda_callable(
        torch, lambda: run_region_reference(fixture)
    )
    candidate_profile = profile_cuda_callable(
        torch, lambda: run_region_candidate(fixture)
    )
    series = measure_three_series(
        lambda: run_region_reference(fixture),
        lambda: run_region_candidate(fixture),
        prepare_series=prepare,
    )
    correctness = _region_correctness(fixture)
    reference_kernels = reference_profile["kernel_identities"]
    candidate_kernels = candidate_profile["kernel_identities"]
    return {
        "schema": "task29_swiglu_quant_region_benchmark_v1",
        "created_at": utc_now(),
        "boundary": (
            "stock_W13 -> stock_or_candidate_activation_quant -> stock_W2"
        ),
        "candidate": VARIANT,
        "device": _check_device(),
        "source": _source_provenance(),
        "deep_gemm_state": fixture.deep_gemm_state,
        "correctness": correctness,
        "profiles": {
            "reference": reference_profile,
            "candidate": candidate_profile,
        },
        "profile_kernel_counts": {
            "reference": len(reference_profile["events"]),
            "candidate": len(candidate_profile["events"]),
        },
        "non_activation_kernel_identity_sets": {
            "reference": [
                name
                for name in reference_kernels
                if "act_and_mul" not in name
                and "per_token_group_quant" not in name
            ],
            "candidate": [
                name
                for name in candidate_kernels
                if "swiglu_quant_prefill" not in name
            ],
        },
        "series": series,
        "all_required_series_pass": (
            correctness["passed"]
            and all(item["passes_3pct_gate"] for item in series)
        ),
    }


def profile_candidate_once() -> dict[str, Any]:
    """Launch exactly one fixed-bucket candidate kernel for NCU collection."""

    fixture = build_leaf(seed=29600)
    _poison_candidate(fixture)
    run_leaf_candidate(fixture)
    torch.cuda.synchronize()
    return {
        "schema": "task29_swiglu_quant_ncu_target_v1",
        "created_at": utc_now(),
        "variant": VARIANT,
        "fixed_bucket": {
            "valid_rows": VALID_M,
            "aligned_rows": ALIGNED_M,
            "gate_up": GATE_UP,
            "output_width": HIDDEN,
            "group_size": GROUP_SIZE,
        },
        "device": _check_device(),
        "source": _source_provenance(),
        "launches": 1,
    }


def main() -> int:
    global VARIANT
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "mode",
        choices=("correctness", "leaf", "identity", "region", "profile"),
    )
    parser.add_argument("--variant", choices=VARIANT_CHOICES, default=VARIANT)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    VARIANT = args.variant
    _check_device()
    if args.mode == "correctness":
        result = correctness_matrix()
    elif args.mode == "leaf":
        result = leaf_benchmark(identity=False)
    elif args.mode == "identity":
        result = leaf_benchmark(identity=True)
    elif args.mode == "profile":
        result = profile_candidate_once()
    else:
        result = region_benchmark()
    output = _output_path(args.output)
    _write_json(output, result)
    print(json.dumps({"output": str(output), "summary": result}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
