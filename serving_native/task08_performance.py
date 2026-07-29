#!/usr/bin/env python3
"""Same-process paired performance gates for GLM-5.2 Task 08.

This harness is intentionally exact-shape and fail-closed.  It compares the
current-source stock DeepGEMM implementation with the two explicit Task 08
entry points on one scheduler-selected B200.  All input construction, JIT
compilation, semantic checks, and output poisoning happen outside the CUDA
event timing interval.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
SGLANG_ROOT = Path(
    os.environ.get("SGLANG_ROOT", REPO_ROOT.parent / "sglang")
).resolve(strict=True)
SGLANG_PYTHON = SGLANG_ROOT / "python"
for path in (SGLANG_PYTHON, REPO_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

M = 4096
MERGED_N = 4096
FUSED_N = 2048
K = 6144
PACKED_SCALE_WORDS = K // 128 // 4
THRESHOLD = 1.03
REL_TOL = 2.01 / 128
ABS_TOL_FACTOR = 1e-4
NEAR_ZERO_FLOOR = 1e-3
DIFF_TOL = 5e-6
PRODUCTION_PDL = True

Fn = Callable[[], None]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _initialize_production_pdl(*modules: Any) -> dict[str, Any]:
    """Apply SGLang's production PDL default once, before measured work."""
    before = [bool(module.get_pdl()) for module in modules]
    for module in modules:
        module.set_pdl(PRODUCTION_PDL)
    after = [bool(module.get_pdl()) for module in modules]
    if not after or not all(after):
        raise RuntimeError("Task08 requires production DeepGEMM PDL=true")
    return {
        "source": (
            "sglang.srt.environ.SGLANG_DEEPGEMM_PDL=EnvBool(True); "
            "update_deep_gemm_config calls set_pdl(True)"
        ),
        "initialization_only": True,
        "performance_sweep_or_toggle": False,
        "before_initialization": before,
        "after_initialization": after,
    }


def _calc_diff(torch: Any, reference: Any, value: Any) -> float:
    reference_d = reference.double()
    value_d = value.double()
    denominator = (reference_d.square() + value_d.square()).sum()
    if float(denominator.item()) == 0.0:
        return 0.0
    return float(
        (
            1.0
            - 2.0 * (reference_d * value_d).sum() / denominator
        ).item()
    )


def _compare(torch: Any, reference: Any, value: Any) -> dict[str, Any]:
    reference_f = reference.float()
    value_f = value.float()
    anomaly_positions_equal = all(
        bool(torch.equal(reference_mask, value_mask))
        for reference_mask, value_mask in (
            (torch.isnan(reference_f), torch.isnan(value_f)),
            (torch.isposinf(reference_f), torch.isposinf(value_f)),
            (torch.isneginf(reference_f), torch.isneginf(value_f)),
        )
    )
    finite = torch.isfinite(reference_f) & torch.isfinite(value_f)
    clean_reference = reference_f.masked_fill(~finite, 0.0)
    clean_value = value_f.masked_fill(~finite, 0.0)
    raw_abs = (clean_reference - clean_value).abs()
    raw_rel = raw_abs / (clean_reference.abs() + 1e-6)
    abs_tol = max(
        ABS_TOL_FACTOR * float(clean_reference.abs().max().item()),
        NEAR_ZERO_FLOOR,
    )
    pass_mask = (raw_abs < abs_tol) | (raw_rel < REL_TOL)
    elementwise_failed = int((~pass_mask).sum().item())
    calc_diff = _calc_diff(torch, clean_reference, clean_value)
    return {
        "passed": (
            anomaly_positions_equal
            and elementwise_failed == 0
            and abs(calc_diff) <= DIFF_TOL
        ),
        "anomaly_positions_equal": anomaly_positions_equal,
        "elementwise_failed": elementwise_failed,
        "elements": int(reference.numel()),
        "max_abs_err": float(raw_abs.max().item()),
        "max_rel_err": float(raw_rel.max().item()),
        "abs_tol": abs_tol,
        "rel_tol": REL_TOL,
        "calc_diff": calc_diff,
        "diff_tol": DIFF_TOL,
        "bitwise": bool(torch.equal(reference, value)),
        "finite": bool(torch.isfinite(value).all().item()),
    }


def _median(values: list[float]) -> float:
    if not values:
        raise ValueError("empty latency stratum")
    return float(statistics.median(values))


def _estimates(samples: list[dict[str, Any]]) -> dict[str, Any]:
    reference: list[float] = []
    candidate: list[float] = []
    ratios: dict[str, list[float]] = {"AB": [], "BA": []}
    by_pair: dict[int, dict[str, Any]] = {}
    for sample in samples:
        by_pair.setdefault(int(sample["pair_index"]), {})[
            sample["implementation"]
        ] = sample
    for pair_index in sorted(by_pair):
        pair = by_pair[pair_index]
        if set(pair) != {"reference", "candidate"}:
            raise RuntimeError(f"incomplete pair {pair_index}")
        ref_ms = float(pair["reference"]["latency_ms"])
        cand_ms = float(pair["candidate"]["latency_ms"])
        order = str(pair["reference"]["order"])
        if order != pair["candidate"]["order"] or order not in ratios:
            raise RuntimeError(f"invalid order in pair {pair_index}")
        reference.append(ref_ms)
        candidate.append(cand_ms)
        ratios[order].append(ref_ms / cand_ms)
    pooled = _median(reference) / _median(candidate)
    ab = _median(ratios["AB"])
    ba = _median(ratios["BA"])
    balanced = math.sqrt(ab * ba)
    values = (pooled, balanced, ab, ba)
    return {
        "contract": "finite_pooled_order_balanced_ab_ba_v1",
        "pair_count": len(by_pair),
        "pooled_speedup": pooled,
        "order_balanced_speedup": balanced,
        "ab_median_speedup": ab,
        "ba_median_speedup": ba,
        "all_finite": all(
            math.isfinite(value) and value > 0.0 for value in values
        ),
    }


def _passes(estimates: dict[str, Any]) -> bool:
    return bool(estimates["all_finite"]) and all(
        float(estimates[field]) >= THRESHOLD
        for field in (
            "pooled_speedup",
            "order_balanced_speedup",
            "ab_median_speedup",
            "ba_median_speedup",
        )
    )


def _clock_snapshot() -> dict[str, Any]:
    physical = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    command = [
        "nvidia-smi",
        "-i",
        physical,
        "--query-gpu="
        "index,uuid,name,pstate,clocks.current.sm,clocks.current.memory,"
        "temperature.gpu,power.draw",
        "--format=csv,noheader,nounits",
    ]
    try:
        output = subprocess.run(
            command,
            check=True,
            text=True,
            capture_output=True,
        ).stdout.strip()
    except BaseException as error:
        output = f"ERROR: {type(error).__name__}: {error}"
    return {
        "physical_cuda_visible_devices": physical,
        "query": command,
        "raw": output,
    }


def _time_one(
    torch: Any,
    *,
    stream: Any,
    invoke: Fn,
    prepare: Fn,
) -> float:
    stream.synchronize()
    with torch.cuda.stream(stream):
        prepare()
    stream.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    with torch.cuda.stream(stream):
        start.record(stream)
        invoke()
        end.record(stream)
    end.synchronize()
    latency = float(start.elapsed_time(end))
    if not math.isfinite(latency) or latency <= 0.0:
        raise RuntimeError(f"invalid CUDA-event latency: {latency}")
    return latency


def _run_series(
    torch: Any,
    *,
    lane: str,
    series_index: int,
    stream: Any,
    reference: Fn,
    candidate: Fn,
    prepare_reference: Fn,
    prepare_candidate: Fn,
    warmup: int,
    repeat: int,
) -> dict[str, Any]:
    start_order = "AB" if series_index % 2 == 0 else "BA"
    functions = {
        "reference": (reference, prepare_reference),
        "candidate": (candidate, prepare_candidate),
    }
    for pair_index in range(warmup):
        order = (
            start_order
            if pair_index % 2 == 0
            else ("BA" if start_order == "AB" else "AB")
        )
        for implementation in (
            ("reference", "candidate")
            if order == "AB"
            else ("candidate", "reference")
        ):
            invoke, prepare = functions[implementation]
            _time_one(
                torch,
                stream=stream,
                invoke=invoke,
                prepare=prepare,
            )

    before = _clock_snapshot()
    samples: list[dict[str, Any]] = []
    for pair_index in range(repeat):
        order = (
            start_order
            if pair_index % 2 == 0
            else ("BA" if start_order == "AB" else "AB")
        )
        implementations = (
            ("reference", "candidate")
            if order == "AB"
            else ("candidate", "reference")
        )
        for position, implementation in enumerate(implementations):
            invoke, prepare = functions[implementation]
            latency = _time_one(
                torch,
                stream=stream,
                invoke=invoke,
                prepare=prepare,
            )
            samples.append(
                {
                    "sequence": len(samples),
                    "pair_index": pair_index,
                    "position": position,
                    "order": order,
                    "implementation": implementation,
                    "label": (
                        "A" if implementation == "reference" else "B"
                    ),
                    "latency_ms": latency,
                }
            )
    after = _clock_snapshot()
    estimates = _estimates(samples)
    reference_values = [
        float(sample["latency_ms"])
        for sample in samples
        if sample["implementation"] == "reference"
    ]
    candidate_values = [
        float(sample["latency_ms"])
        for sample in samples
        if sample["implementation"] == "candidate"
    ]
    return {
        "series_index": series_index,
        "series_id": f"{lane}:series-{series_index + 1:02d}",
        "independent": True,
        "execution_mode": "eager",
        "start_order": start_order,
        "warmup_pairs": warmup,
        "repeat": repeat,
        "raw_ordered_samples": samples,
        "reference": {
            "median_ms": _median(reference_values),
            "min_ms": min(reference_values),
            "max_ms": max(reference_values),
        },
        "candidate": {
            "median_ms": _median(candidate_values),
            "min_ms": min(candidate_values),
            "max_ms": max(candidate_values),
        },
        "performance_estimates": estimates,
        "passes_3pct_gate": _passes(estimates),
        "clock_before": before,
        "clock_after": after,
    }


def _run_lane(
    torch: Any,
    *,
    lane: str,
    stream: Any,
    reference: Fn,
    candidate: Fn,
    prepare_reference: Fn,
    prepare_candidate: Fn,
    reference_output: Any,
    candidate_output: Any,
    warmup: int,
    repeat: int,
    identity: bool,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    # Exact-shape JIT, allocator warmup, and semantic validation are complete
    # before the first promotional event.
    for invoke, prepare in (
        (reference, prepare_reference),
        (candidate, prepare_candidate),
    ):
        with torch.cuda.stream(stream):
            prepare()
            invoke()
        stream.synchronize()
    pre = _compare(torch, reference_output, candidate_output)
    if not pre["passed"]:
        raise AssertionError(f"{lane} pre-timing correctness failed: {pre}")

    series = [
        _run_series(
            torch,
            lane=lane,
            series_index=index,
            stream=stream,
            reference=reference,
            candidate=candidate,
            prepare_reference=prepare_reference,
            prepare_candidate=prepare_candidate,
            warmup=warmup,
            repeat=repeat,
        )
        for index in range(3)
    ]

    with torch.cuda.stream(stream):
        prepare_reference()
        reference()
    stream.synchronize()
    with torch.cuda.stream(stream):
        prepare_candidate()
        candidate()
    stream.synchronize()
    post = _compare(torch, reference_output, candidate_output)
    if not post["passed"]:
        raise AssertionError(f"{lane} post-timing correctness failed: {post}")
    all_series = all(item["passes_3pct_gate"] for item in series)
    # An identity comparison is a fairness control and is never a win.
    performance_passed = all_series and not identity
    return {
        "lane": lane,
        "execution_mode": "eager",
        "identity_control": identity,
        "threshold": THRESHOLD,
        "series_gate_contract": (
            "all_four_estimates_each_series_gte_1p03_v1"
        ),
        "series": series,
        "pre_timing_correctness": pre,
        "post_timing_correctness": post,
        "every_series_passes_3pct": all_series,
        "identity_control_forced_non_win": identity,
        "performance_gate_passed": performance_passed,
        "metadata": metadata,
    }


def _build_inputs(torch: Any, stock: Any) -> dict[str, Any]:
    from sglang.kernels.ops.quantization.fp8_kernel import (
        sglang_per_token_group_quant_fp8,
    )
    from sglang.srt.layers.quantization.fp8_utils import (
        transform_scale_ue8m0,
    )

    generator = torch.Generator(device="cuda")
    generator.manual_seed(2026072908)
    x_bf16 = torch.randn(
        (M, K),
        device="cuda",
        dtype=torch.bfloat16,
        generator=generator,
    )
    weight_bf16 = (
        torch.randn(
            (MERGED_N, K),
            device="cuda",
            dtype=torch.bfloat16,
            generator=generator,
        )
        * (K**-0.5)
    )
    x_fp8, x_scale = sglang_per_token_group_quant_fp8(
        x_bf16,
        128,
        column_major_scales=True,
        scale_tma_aligned=True,
        scale_ue8m0=True,
    )
    weight_fp8, weight_scale_blocks = (
        stock.utils.math.per_block_cast_to_fp8(
            weight_bf16,
            use_ue8m0=True,
            gran_k=128,
        )
    )
    weight_scale = transform_scale_ue8m0(
        weight_scale_blocks,
        mn=MERGED_N,
    )
    del weight_bf16, weight_scale_blocks
    return {
        "x_bf16": x_bf16,
        "x_fp8": x_fp8,
        "x_scale": x_scale,
        "weight_fp8": weight_fp8,
        "weight_scale": weight_scale,
    }


def _abi(inputs: dict[str, Any]) -> dict[str, Any]:
    tensors = {
        name: {
            "dtype": str(tensor.dtype),
            "shape": list(tensor.shape),
            "stride": list(tensor.stride()),
            "storage_offset": int(tensor.storage_offset()),
        }
        for name, tensor in inputs.items()
    }
    passed = (
        tensors["x_bf16"]["dtype"] == "torch.bfloat16"
        and tensors["x_bf16"]["shape"] == [M, K]
        and tensors["x_fp8"]["dtype"] == "torch.float8_e4m3fn"
        and tensors["x_fp8"]["shape"] == [M, K]
        and tensors["x_scale"]["dtype"] == "torch.int32"
        and tensors["x_scale"]["shape"] == [M, PACKED_SCALE_WORDS]
        and tensors["x_scale"]["stride"] == [1, M]
        and tensors["weight_fp8"]["dtype"] == "torch.float8_e4m3fn"
        and tensors["weight_fp8"]["shape"] == [MERGED_N, K]
        and tensors["weight_scale"]["dtype"] == "torch.int32"
        and tensors["weight_scale"]["shape"]
        == [MERGED_N, PACKED_SCALE_WORDS]
        and tensors["weight_scale"]["stride"] == [1, MERGED_N]
    )
    return {"passed": passed, "tensors": tensors}


def _module_record(module: Any) -> dict[str, Any]:
    path = Path(module.__file__).resolve(strict=True)
    extension = path.parent / "_C.so"
    return {
        "module": module.__name__,
        "init_path": str(path),
        "init_sha256": _sha256(path),
        "extension_path": str(extension),
        "extension_sha256": _sha256(extension),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--lanes",
        default="b1_leaf,b1_apply,b2_enlarged",
        help="Comma-separated exact lane names.",
    )
    parser.add_argument("--b1-variant", choices=("128", "256"), default="256")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeat", type=int, default=10)
    args = parser.parse_args()
    if args.warmup < 3 or args.repeat < 10:
        raise ValueError("Task08 final evidence requires warmup>=3, repeat>=10")
    requested = [item for item in args.lanes.split(",") if item]
    allowed = {"b1_leaf", "b1_apply", "b2_enlarged"}
    if not requested or not set(requested).issubset(allowed):
        raise ValueError(f"lanes must be a subset of {sorted(allowed)}")

    import torch
    import deep_gemm as stock
    import sgl_kernel

    from sglang.kernels.ops.quantization.fp8_kernel import (
        sglang_per_token_group_quant_fp8,
    )
    from serving_native.candidates.task08_cutlass_b1 import (
        BUILD_METADATA as B1_BUILD,
        MODULE as b1_module,
    )
    from serving_native.candidates.task08_deep_gemm import (
        BUILD_METADATA as B2_BUILD,
        DEEP_GEMM as b2_candidate,
    )

    if torch.cuda.device_count() != 1:
        raise RuntimeError(
            "Task08 timing requires one scheduler-selected logical GPU"
        )
    pdl = _initialize_production_pdl(stock, b2_candidate)
    if M != 4096 or MERGED_N != 4096 or FUSED_N != 2048 or K != 6144:
        raise AssertionError("Task08 exact dimensions changed")
    if (
        b2_candidate.get_num_sms() != stock.get_num_sms()
        or b2_candidate.get_pdl() != stock.get_pdl()
    ):
        raise RuntimeError("stock/candidate SM-count or PDL controls differ")
    inputs = _build_inputs(torch, stock)
    abi = _abi(inputs)
    if not abi["passed"]:
        raise AssertionError(f"production packed ABI mismatch: {abi}")
    packed_a = (inputs["x_fp8"], inputs["x_scale"])
    packed_b = (inputs["weight_fp8"], inputs["weight_scale"])
    stream = torch.cuda.Stream(device="cuda")
    stream.wait_stream(torch.cuda.current_stream())
    b1_launch = (
        b1_module.run_128
        if args.b1_variant == "128"
        else b1_module.run_256
    )
    call_counts: dict[str, int] = {}

    def counted(name: str, fn: Fn) -> Fn:
        def invoke() -> None:
            call_counts[name] = call_counts.get(name, 0) + 1
            fn()

        return invoke

    lanes: dict[str, dict[str, Any]] = {}
    identities: dict[str, dict[str, Any]] = {}
    for lane in requested:
        if lane == "b1_leaf":
            ref_out = torch.empty(
                (M, MERGED_N), device="cuda", dtype=torch.bfloat16
            )
            cand_out = torch.empty_like(ref_out)
            identity_out = torch.empty_like(ref_out)

            def reference() -> None:
                stock.fp8_gemm_nt(
                    packed_a, packed_b, ref_out, compiled_dims="nk"
                )

            def candidate() -> None:
                b1_launch(
                    inputs["x_fp8"],
                    inputs["weight_fp8"],
                    inputs["x_scale"],
                    inputs["weight_scale"],
                    cand_out,
                )

            def identity_candidate() -> None:
                stock.fp8_gemm_nt(
                    packed_a, packed_b, identity_out, compiled_dims="nk"
                )

            prepare_ref = lambda: ref_out.fill_(float("nan"))
            prepare_cand = lambda: cand_out.fill_(float("nan"))
            prepare_identity = lambda: identity_out.fill_(float("nan"))
            metadata = {
                "boundary": "prequantized_packed_gate_up_leaf",
                "shape": [M, MERGED_N, K],
                "candidate_variant": args.b1_variant,
                "reference": "current-source DeepGEMM compiled_dims=nk",
                "candidate": (
                    "CUTLASS 4.2.1 two-SM packed-scale gate-up"
                ),
                "allocation_inside_target": False,
                "scale_transform_inside_target": False,
            }
        elif lane == "b1_apply":
            ref_out = torch.empty(
                (M, MERGED_N), device="cuda", dtype=torch.bfloat16
            )
            cand_out = torch.empty_like(ref_out)
            identity_out = torch.empty_like(ref_out)

            def quantized() -> tuple[Any, Any]:
                return sglang_per_token_group_quant_fp8(
                    inputs["x_bf16"],
                    128,
                    column_major_scales=True,
                    scale_tma_aligned=True,
                    scale_ue8m0=True,
                )

            def reference() -> None:
                dynamic_a = quantized()
                stock.fp8_gemm_nt(
                    dynamic_a, packed_b, ref_out, compiled_dims="nk"
                )

            def candidate() -> None:
                dynamic_x, dynamic_scale = quantized()
                b1_launch(
                    dynamic_x,
                    inputs["weight_fp8"],
                    dynamic_scale,
                    inputs["weight_scale"],
                    cand_out,
                )

            def identity_candidate() -> None:
                dynamic_a = quantized()
                stock.fp8_gemm_nt(
                    dynamic_a, packed_b, identity_out, compiled_dims="nk"
                )

            prepare_ref = lambda: ref_out.fill_(float("nan"))
            prepare_cand = lambda: cand_out.fill_(float("nan"))
            prepare_identity = lambda: identity_out.fill_(float("nan"))
            metadata = {
                "boundary": "bf16_caller_quantize_plus_gate_up_apply",
                "shape": [M, MERGED_N, K],
                "candidate_variant": args.b1_variant,
                "reference": (
                    "production BF16 quantizer + current-source DeepGEMM nk"
                ),
                "candidate": (
                    "same production BF16 quantizer + CUTLASS 4.2.1 "
                    "two-SM packed-scale gate-up"
                ),
                "same_quantizer": True,
                "candidate_kernel_allocation": False,
                "scale_transform_inside_target": False,
            }
        else:
            ref_intermediate = torch.empty(
                (M, MERGED_N), device="cuda", dtype=torch.bfloat16
            )
            identity_intermediate = torch.empty_like(ref_intermediate)
            ref_out = torch.empty(
                (M, FUSED_N), device="cuda", dtype=torch.bfloat16
            )
            cand_out = torch.empty_like(ref_out)
            identity_out = torch.empty_like(ref_out)

            def reference() -> None:
                stock.fp8_gemm_nt(
                    packed_a,
                    packed_b,
                    ref_intermediate,
                    compiled_dims="nk",
                )
                sgl_kernel.silu_and_mul(ref_intermediate, ref_out)

            def candidate() -> None:
                b2_candidate.fp8_gemm_nt_task08_gated_dual(
                    packed_a, packed_b, cand_out
                )

            def identity_candidate() -> None:
                stock.fp8_gemm_nt(
                    packed_a,
                    packed_b,
                    identity_intermediate,
                    compiled_dims="nk",
                )
                sgl_kernel.silu_and_mul(
                    identity_intermediate, identity_out
                )

            def prepare_ref() -> None:
                ref_intermediate.fill_(float("nan"))
                ref_out.fill_(float("nan"))

            prepare_cand = lambda: cand_out.fill_(float("nan"))

            def prepare_identity() -> None:
                identity_intermediate.fill_(float("nan"))
                identity_out.fill_(float("nan"))

            metadata = {
                "boundary": "prequantized_gate_up_plus_exact_swiglu",
                "shape": [M, FUSED_N, K],
                "reference": (
                    "current-source DeepGEMM nk BF16 N4096 + "
                    "stock sgl_kernel unclamped SwiGLU"
                ),
                "candidate": (
                    "explicit Task08 two-SM gated-dual GEMM + exact "
                    "FP32 SwiGLU + direct BF16 N2048"
                ),
                "candidate_bf16_n4096_intermediate": False,
                "candidate_activation_helper": False,
                "candidate_allocation": False,
            }

        lanes[lane] = _run_lane(
            torch,
            lane=lane,
            stream=stream,
            reference=counted(f"{lane}:reference", reference),
            candidate=counted(f"{lane}:candidate", candidate),
            prepare_reference=prepare_ref,
            prepare_candidate=prepare_cand,
            reference_output=ref_out,
            candidate_output=cand_out,
            warmup=args.warmup,
            repeat=args.repeat,
            identity=False,
            metadata=metadata,
        )
        identities[lane] = _run_lane(
            torch,
            lane=f"{lane}:identity",
            stream=stream,
            reference=counted(f"{lane}:identity_reference", reference),
            candidate=counted(
                f"{lane}:identity_candidate", identity_candidate
            ),
            prepare_reference=prepare_ref,
            prepare_candidate=prepare_identity,
            reference_output=ref_out,
            candidate_output=identity_out,
            warmup=args.warmup,
            repeat=args.repeat,
            identity=True,
            metadata={
                **metadata,
                "candidate": "same stock callable with disjoint output",
            },
        )

    torch.cuda.synchronize()
    stock_record = _module_record(stock)
    b2_record = _module_record(b2_candidate)
    b1_path = Path(B1_BUILD["module_path"]).resolve(strict=True)
    document = {
        "schema": "task08_same_process_performance_v1",
        "passed": all(
            result["performance_gate_passed"] for result in lanes.values()
        ),
        "terminal_predecessor_gate_passed": all(
            result["performance_gate_passed"] for result in lanes.values()
        ),
        "threshold": THRESHOLD,
        "dimensions": {
            "m": M,
            "merged_n": MERGED_N,
            "fused_n": FUSED_N,
            "k": K,
        },
        "abi": abi,
        "execution": {
            "same_process": True,
            "same_logical_device": True,
            "same_nondefault_stream": True,
            "cuda_event_boundary": (
                "one Python boundary invocation, submission through device "
                "completion"
            ),
            "build_and_jit_before_timing": True,
            "output_poison_outside_timing": True,
            "series_count": 3,
            "warmup_pairs": args.warmup,
            "repeat_pairs": args.repeat,
            "series_initial_orders": ["AB", "BA", "AB"],
            "production_pdl": pdl,
        },
        "lanes": lanes,
        "identity_controls": identities,
        "identity_controls_neutral": all(
            not result["performance_gate_passed"]
            for result in identities.values()
        ),
        "call_counts": call_counts,
        "artifacts": {
            "stock": stock_record,
            "b1_module": {
                "path": str(b1_path),
                "sha256": _sha256(b1_path),
                "build": B1_BUILD,
            },
            "b2_module": {
                **b2_record,
                "build": B2_BUILD,
            },
        },
        "environment": {
            "python": sys.executable,
            "python_version": sys.version,
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "device_name": torch.cuda.get_device_name(0),
            "device_capability": list(torch.cuda.get_device_capability(0)),
            "cuda_visible_devices": os.environ.get(
                "CUDA_VISIBLE_DEVICES", ""
            ),
            "dg_jit_cache_dir": os.environ.get("DG_JIT_CACHE_DIR", ""),
            "torch_extensions_dir": os.environ.get(
                "TORCH_EXTENSIONS_DIR", ""
            ),
            "task08_deepgemm_package": os.environ.get(
                "TASK08_DEEPGEMM_PACKAGE", ""
            ),
            "sglang_root": str(SGLANG_ROOT),
            "clock_final": _clock_snapshot(),
            "timestamp_unix": time.time(),
        },
        "candidate_selection": {
            "explicit": True,
            "b1_variant": args.b1_variant,
            "fallback_to_stock": False,
            "post_selection_errors_propagate": True,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n")
    summary = {
        "passed": document["passed"],
        "lanes": {
            name: {
                "passed": result["performance_gate_passed"],
                "series": [
                    {
                        "passed": series["passes_3pct_gate"],
                        **series["performance_estimates"],
                        "reference_median_ms": series["reference"]["median_ms"],
                        "candidate_median_ms": series["candidate"]["median_ms"],
                    }
                    for series in result["series"]
                ],
            }
            for name, result in lanes.items()
        },
        "identity_balanced_ranges": {
            name: [
                min(
                    series["performance_estimates"][
                        "order_balanced_speedup"
                    ]
                    for series in result["series"]
                ),
                max(
                    series["performance_estimates"][
                        "order_balanced_speedup"
                    ]
                    for series in result["series"]
                ),
            ]
            for name, result in identities.items()
        },
    }
    print(json.dumps(summary, sort_keys=True))
    return 0 if document["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
