"""Recompute and audit the persisted Task 29 serving-native evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path
from typing import Any

PERFORMANCE_THRESHOLD = 1.03
MEASUREMENT_KERNEL_HARNESS = "91d207c7b8e5efaee236c1d6ee469d6a6a8ed8b0"
MEASUREMENT_SGLANG = "acf614cb955ab215c467a2d786c4a94818440728"
CUDA_SOURCE_SHA256 = (
    "030d084acb00d767003fed014ca0774d6b3c8515dc9d73e4962f231b1b7d40d1"
)
PORTFOLIO_SOURCE_SHA256 = (
    "edb275f704c699607badf39b8e242b8af2b783263422cd55348f9724a27fa238"
)
ENDPOINT = [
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
]

PERFORMANCE_FILES = {
    "identity_stock_vs_stock.json": ("stock_identity_independent_buffers", False),
    "leaf_endpoint512_w4.json": ("endpoint512_w4", False),
    "leaf_endpoint1024_w8.json": ("endpoint1024_w8", False),
    "leaf_endpoint2048_w8.json": ("endpoint2048_w8", False),
    "leaf_cuda_s8_v16_b128_cgld.json": ("cuda_s8_v16_b128_cgld", True),
    "region_cuda_s8_v16_b128_cgld.json": ("cuda_s8_v16_b128_cgld", False),
}

CORRECTNESS_FILES = {
    "correctness_endpoint512_w4.json": "endpoint512_w4",
    "correctness_endpoint1024_w8.json": "endpoint1024_w8",
    "correctness_endpoint2048_w8.json": "endpoint2048_w8",
    "correctness_cuda_s8_v16_b128_cgld.json": "cuda_s8_v16_b128_cgld",
}

BINARY_HASHES = {
    "binaries/candidate_31f18c54da65a2e9.so": (
        "033d52cf4102beb72b52972927b6eba93f702a9fc9c5ad44c15b58856da1f088"
    ),
    "binaries/candidate_build_31f18c54da65a2e9.ninja": (
        "530696e2e936e00e31f6123e09185b46ec153e6c18618275cb1f2f93c9e9b1be"
    ),
    "binaries/stock_activation_9cfabe61e413f94d.so": (
        "22f328aeadc52f35f4943160bc901aa5a402ea464d84addaa3bad02714806ee2"
    ),
    "binaries/stock_activation_build_9cfabe61e413f94d.ninja": (
        "796ce2300f225b872c0db9cd0747b82ad9282ba1f4dc1ee3275c64aea98ddbb2"
    ),
    "binaries/stock_quant_c69bee0da5fd3d76.so": (
        "f782dc6aee35b322b18ee75bdd6ba32c62466fd3e60b7c09e78d8a5b3fdbbbed"
    ),
    "binaries/stock_quant_build_c69bee0da5fd3d76.ninja": (
        "ef02ae903fcc59eecdf80dbd4f7b076befdc68cb6005b422f9f87069acbd09b8"
    ),
}


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise TypeError(f"{path} is not a JSON object")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _recompute(raw: list[dict[str, Any]], start_order: str) -> dict[str, Any]:
    if len(raw) != 20:
        raise ValueError(f"expected 20 raw samples, found {len(raw)}")
    reference: list[float] = []
    candidate: list[float] = []
    by_order: dict[str, list[float]] = {"AB": [], "BA": []}
    for offset in range(0, len(raw), 2):
        pair_index = offset // 2
        pair = raw[offset : offset + 2]
        expected_order = (
            start_order
            if pair_index % 2 == 0
            else ("BA" if start_order == "AB" else "AB")
        )
        expected_impl = (
            ["reference", "candidate"]
            if expected_order == "AB"
            else ["candidate", "reference"]
        )
        if [item["sequence"] for item in pair] != [offset, offset + 1]:
            raise ValueError("non-contiguous sample sequence")
        if [item["pair_index"] for item in pair] != [pair_index, pair_index]:
            raise ValueError("incorrect pair index")
        if [item["position"] for item in pair] != [0, 1]:
            raise ValueError("incorrect pair position")
        if [item["order"] for item in pair] != [expected_order, expected_order]:
            raise ValueError("incorrect alternating order")
        if [item["implementation"] for item in pair] != expected_impl:
            raise ValueError("implementation does not match recorded order")
        values = {
            str(item["implementation"]): float(item["latency_ms"])
            for item in pair
        }
        if not all(math.isfinite(value) and value > 0 for value in values.values()):
            raise ValueError("non-finite or non-positive latency")
        reference.append(values["reference"])
        candidate.append(values["candidate"])
        by_order[expected_order].append(
            values["reference"] / values["candidate"]
        )
    ab = statistics.median(by_order["AB"])
    ba = statistics.median(by_order["BA"])
    estimates = {
        "pooled_speedup": statistics.median(reference)
        / statistics.median(candidate),
        "order_balanced_speedup": math.sqrt(ab * ba),
        "ab_median_speedup": ab,
        "ba_median_speedup": ba,
    }
    return {
        **estimates,
        "all_finite": all(
            math.isfinite(value) and value > 0 for value in estimates.values()
        ),
    }


def _audit_performance(
    path: Path,
    expected_candidate: str,
    expected_pass: bool,
    problems: list[str],
) -> dict[str, Any]:
    data = _load(path)
    if data.get("candidate") != expected_candidate:
        problems.append(f"{path.name}: unexpected candidate")
    source = data.get("source", {})
    for key, expected in (
        ("kernel_harness", MEASUREMENT_KERNEL_HARNESS),
        ("sglang", MEASUREMENT_SGLANG),
    ):
        repo = source.get(key, {})
        if repo.get("head") != expected or repo.get("dirty") is not False:
            problems.append(f"{path.name}: invalid clean {key} provenance")
    if source.get("candidate_cuda", {}).get("sha256") != CUDA_SOURCE_SHA256:
        problems.append(f"{path.name}: CUDA source hash mismatch")
    if source.get("portfolio_python", {}).get("sha256") != PORTFOLIO_SOURCE_SHA256:
        problems.append(f"{path.name}: portfolio source hash mismatch")

    series_summary: list[dict[str, Any]] = []
    recorded_series = data.get("series", [])
    if len(recorded_series) != 3:
        problems.append(f"{path.name}: expected three independent series")
    for index, series in enumerate(recorded_series):
        try:
            recomputed = _recompute(
                series["raw_ordered_samples"], str(series["start_order"])
            )
        except (KeyError, TypeError, ValueError) as exc:
            problems.append(f"{path.name} series {index}: {exc}")
            continue
        recorded = series.get("performance_estimates", {})
        for key, value in recomputed.items():
            if isinstance(value, bool):
                equal = recorded.get(key) is value
            else:
                equal = math.isclose(
                    float(recorded.get(key, math.nan)),
                    value,
                    rel_tol=1e-12,
                    abs_tol=1e-12,
                )
            if not equal:
                problems.append(
                    f"{path.name} series {index}: recomputed {key} mismatch"
                )
        passes = recomputed["all_finite"] and all(
            recomputed[key] >= PERFORMANCE_THRESHOLD
            for key in (
                "pooled_speedup",
                "order_balanced_speedup",
                "ab_median_speedup",
                "ba_median_speedup",
            )
        )
        if series.get("passes_3pct_gate") is not passes:
            problems.append(f"{path.name} series {index}: gate mismatch")
        series_summary.append(
            {
                "series_index": index,
                "start_order": series.get("start_order"),
                "recomputed": recomputed,
                "passes_3pct_gate": passes,
            }
        )
    all_pass = len(series_summary) == 3 and all(
        item["passes_3pct_gate"] for item in series_summary
    )
    if data.get("all_required_series_pass") is not all_pass:
        problems.append(f"{path.name}: aggregate gate mismatch")
    if all_pass is not expected_pass:
        problems.append(f"{path.name}: unexpected terminal gate result")
    if path.name.startswith("leaf_"):
        if data.get("explicit_candidate_never_delegates_to_stock") is not True:
            problems.append(f"{path.name}: explicit candidate delegation not excluded")
    elif path.name.startswith("identity_") and (
        data.get("identity_control") is not True
        or data.get("explicit_candidate_never_delegates_to_stock") is not False
    ):
        problems.append(f"{path.name}: malformed stock identity control")
    return {
        "candidate": expected_candidate,
        "series": series_summary,
        "all_required_series_pass": all_pass,
    }


def _audit_correctness(
    path: Path,
    expected_variant: str,
    problems: list[str],
) -> dict[str, Any]:
    data = _load(path)
    if data.get("variant") != expected_variant or data.get("passed") is not True:
        problems.append(f"{path.name}: correctness did not pass for expected variant")
    fixed = data.get("fixed_abi", {})
    expected_fixed = {
        "experts": 32,
        "valid_rows": 32982,
        "aligned_rows": 35200,
        "gate_up": 4096,
        "output_width": 2048,
        "group_size": 128,
        "packed_scale_shape": [35200, 4],
        "packed_scale_stride": [1, 35200],
    }
    if fixed != expected_fixed:
        problems.append(f"{path.name}: fixed ABI mismatch")
    for case in data.get("cases", []):
        if (
            case.get("passed") is not True
            or case.get("fp8_byte_mismatches") != 0
            or case.get("packed_word_mismatches") != 0
            or case.get("candidate_gap_fp8_poison_preserved") is not True
            or case.get("candidate_gap_scale_poison_preserved") is not True
        ):
            problems.append(f"{path.name}: failed exact case {case.get('name')}")
    if data.get("automatic_dispatch", {}).get("passed") is not True:
        problems.append(f"{path.name}: automatic dispatch guard failure")
    if data.get("eager_freshness", {}).get("fresh_result_exact") is not True:
        problems.append(f"{path.name}: eager freshness failure")
    if data.get("stream", {}).get("exact_after_stream_sync") is not True:
        problems.append(f"{path.name}: non-default stream failure")
    return {
        "variant": expected_variant,
        "passed": data.get("passed") is True,
        "case_count": len(data.get("cases", [])),
    }


def audit(evidence: Path) -> dict[str, Any]:
    problems: list[str] = []
    route = _load(evidence / "route_and_endpoint.json")
    resolved = route.get("resolved_route", {})
    exact_scatter = route.get("exact_scatter", {})
    if resolved.get("authoritative_execution_mode") != "eager":
        problems.append("route: authoritative mode is not eager")
    if exact_scatter.get("endpoint") != ENDPOINT:
        problems.append("route: fixed endpoint mismatch")
    if (
        exact_scatter.get("valid_assignments") != 32982
        or exact_scatter.get("aligned_rows") != 35200
        or exact_scatter.get("poisoned_gaps_preserved") is not True
    ):
        problems.append("route: gap/row contract mismatch")
    if (
        route.get("environment", {}).get("sglang_head")
        != "3df09d5576a5e5c153859b9d7231f93f0c9fc888"
    ):
        problems.append("route: prior SGLang base mismatch")

    correctness = {
        name: _audit_correctness(evidence / name, variant, problems)
        for name, variant in CORRECTNESS_FILES.items()
    }
    performance = {
        name: _audit_performance(
            evidence / name, candidate, expected_pass, problems
        )
        for name, (candidate, expected_pass) in PERFORMANCE_FILES.items()
    }

    region = _load(evidence / "region_cuda_s8_v16_b128_cgld.json")
    region_correctness = region.get("correctness", {})
    if region_correctness != {
        "activation_fp8_byte_mismatches": 0,
        "activation_scale_word_mismatches": 0,
        "passed": True,
        "stock_w13_bf16_bit_mismatches": 0,
        "stock_w2_bf16_bit_mismatches": 0,
        "valid_rows": 32982,
    }:
        problems.append("region: exact W13/activation/W2 correctness mismatch")
    deep_gemm = region.get("deep_gemm_state", {})
    timed = deep_gemm.get("timed_shared_state", {})
    if (
        deep_gemm.get("broad_precompile_enabled") is not False
        or timed.get("num_sms") != 148
        or timed.get("pdl") is not True
        or timed.get("tc_util") != 100
    ):
        problems.append("region: DeepGEMM state mismatch")
    identities = region.get("non_activation_kernel_identity_sets", {})
    if identities.get("candidate") != identities.get("reference"):
        problems.append("region: W13/W2 kernel identity sets differ")
    if region.get("profile_kernel_counts") != {"candidate": 3, "reference": 4}:
        problems.append("region: launch-count substitution mismatch")

    binary_hashes: dict[str, str] = {}
    for relative, expected in BINARY_HASHES.items():
        path = evidence / relative
        actual = _sha256(path)
        binary_hashes[relative] = actual
        if actual != expected:
            problems.append(f"{relative}: binary/build hash mismatch")

    verify = _load(evidence / "verify_harness.json")
    if verify.get("ok") is not True:
        problems.append("verify_harness.json: verifier did not pass")

    return {
        "schema": "task29_swiglu_quant_evidence_audit_v1",
        "passed": not problems,
        "problems": problems,
        "threshold": PERFORMANCE_THRESHOLD,
        "route": {
            "authoritative_execution_mode": resolved.get(
                "authoritative_execution_mode"
            ),
            "valid_rows": exact_scatter.get("valid_assignments"),
            "aligned_rows": exact_scatter.get("aligned_rows"),
            "endpoint": exact_scatter.get("endpoint"),
        },
        "correctness": correctness,
        "performance": performance,
        "region_contract": {
            "correctness_passed": region_correctness.get("passed") is True,
            "broad_precompile_enabled": deep_gemm.get("broad_precompile_enabled"),
            "deep_gemm_timed_state": timed,
            "non_activation_kernel_identity_equal": (
                identities.get("candidate") == identities.get("reference")
            ),
            "profile_kernel_counts": region.get("profile_kernel_counts"),
        },
        "binary_sha256": binary_hashes,
        "terminal_disposition": "no-replacement",
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "evidence",
        nargs="?",
        type=Path,
        default=Path(__file__).resolve().parent
        / "evidence"
        / "29_moe_swiglu_quant_prefill",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = audit(args.evidence.resolve())
    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.write_text(rendered)
    print(rendered, end="")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
