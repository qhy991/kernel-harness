#!/usr/bin/env python3
"""Validate the locked paired W2 JSON files and render their table rows."""

from __future__ import annotations

import hashlib
import json
import math
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
SERVING_NATIVE = REPO_ROOT / "serving_native"
CANDIDATES = SERVING_NATIVE / "candidates"
EXPECTED_SGLANG_ROOT = (REPO_ROOT.parent / "sglang").resolve()
EXPECTED_DEEP_GEMM_IMPORT = Path(
    "/mnt/OS-oKqEXySb/home/qinhaiyan/miniconda3/envs/sglang/"
    "lib/python3.12/site-packages/deep_gemm/__init__.py"
)


@dataclass(frozen=True)
class RowSpec:
    label: str
    path: Path
    candidate_path: Path
    source_paths: tuple[Path, ...]
    metadata: dict[str, Any] | None
    preflight: dict[str, Any] | None


REFERENCE = (CANDIDATES / "reference.py").resolve()
PSUM_SHARED = (CANDIDATES / "_moe_w2_contig_psum.py").resolve()


def _psum_spec(
    label: str,
    result_name: str,
    candidate_name: str,
    *,
    expected_m: int | None,
    zero_padding: bool,
    compiled_dims: str,
    promotion_risk: str | None = None,
) -> RowSpec:
    candidate_path = (CANDIDATES / candidate_name).resolve()
    metadata: dict[str, Any] = {
        "control": "use_psum_layout",
        "ensure_zero_padding": zero_padding,
        "expected_m_for_psum_layout": expected_m,
        "compiled_dims": compiled_dims,
    }
    if promotion_risk is not None:
        metadata["promotion_risk"] = promotion_risk
    return RowSpec(
        label=label,
        path=HERE / "experiments" / result_name,
        candidate_path=candidate_path,
        source_paths=(PSUM_SHARED, candidate_path),
        metadata=metadata,
        preflight={
            "active": True,
            "fallback": False,
            "mk_alignment": 128,
            "layout_elements": 32,
            "expected_m_for_psum_layout": expected_m,
        },
    )


ROWS = (
    *(
        RowSpec(
            label=f"identity pair {trial}",
            path=HERE / "baselines" / f"identity_pair_{trial}.json",
            candidate_path=REFERENCE,
            source_paths=(REFERENCE,),
            metadata=None,
            preflight=None,
        )
        for trial in (1, 2, 3)
    ),
    _psum_spec(
        "PSUM, expected M 1024, no output-gap zeroing",
        "moe_w2_contig_psum_probe.json",
        "moe_w2_contig_psum.py",
        expected_m=1024,
        zero_padding=False,
        compiled_dims="nk",
    ),
    _psum_spec(
        "PSUM, no expected-M hint",
        "moe_w2_contig_psum_expected_none_probe.json",
        "moe_w2_contig_psum_expected_none.py",
        expected_m=None,
        zero_padding=False,
        compiled_dims="nk",
    ),
    _psum_spec(
        "PSUM, expected M 1024, zero output gaps",
        "moe_w2_contig_psum_zero_padding_probe.json",
        "moe_w2_contig_psum_zero_padding.py",
        expected_m=1024,
        zero_padding=True,
        compiled_dims="nk",
    ),
    _psum_spec(
        "PSUM, compiled_dims=mnk diagnostic",
        "moe_w2_contig_psum_mnk_probe.json",
        "moe_w2_contig_psum_mnk.py",
        expected_m=1024,
        zero_padding=False,
        compiled_dims="mnk",
        promotion_risk="dynamic routing changes total M; diagnostic only",
    ),
)


EXPECTED_DEEP_GEMM_CONFIG = {
    "mk_alignment": 128,
    "num_sms": 148,
    "pdl": True,
    "supports_psum_layout": True,
    "tc_util": 100.0,
}
EXPECTED_ENVIRONMENT = {
    "torch": "2.11.0+cu130",
    "torch_cuda": "13.0",
    "gpu_name": "NVIDIA B200",
    "compute_capability": [10, 0],
    "multiprocessor_count": 148,
    "total_memory_bytes": 191490555904,
    "sglang_root": str(EXPECTED_SGLANG_ROOT),
    "deep_gemm_import": str(EXPECTED_DEEP_GEMM_IMPORT),
}
EXPECTED_CORRECTNESS = {
    "status": "passed",
    "comparison_scope": "valid per-expert rows consumed by ep_gather",
    "checked_before_timing": True,
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def close(actual: float, expected: float) -> bool:
    return abs(actual - expected) <= max(1e-12, abs(expected) * 1e-12)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def require_equal(actual: Any, expected: Any, field: str) -> None:
    if actual != expected:
        raise AssertionError(f"{field} mismatch")


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_non_finite(value: str) -> Any:
    raise ValueError(f"non-finite JSON number: {value}")


def _expected_workload() -> dict[str, Any]:
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from serving_native.workloads import as_dict, get_workload

    return as_dict(get_workload("moe_w2_grouped_prefill_m4096"))


def _expected_input_abi(workload: dict[str, Any]) -> dict[str, Any]:
    params = workload["params"]
    all_tokens = params["all_tokens"]
    experts = params["experts_per_rank"]
    k = params["k"]
    n = params["n"]
    scale_columns = k // 512

    def tensor(
        shape: list[int], stride: list[int], dtype: str, *, contiguous: bool
    ) -> dict[str, Any]:
        return {
            "shape": shape,
            "stride": stride,
            "dtype": dtype,
            "device": "cuda:0",
            "is_contiguous": contiguous,
        }

    return {
        "activation_fp8": tensor(
            [all_tokens, k], [k, 1], "torch.float8_e4m3fn", contiguous=True
        ),
        "activation_scale": tensor(
            [all_tokens, scale_columns],
            [1, all_tokens],
            "torch.int32",
            contiguous=False,
        ),
        "m_indices": tensor(
            [all_tokens], [1], "torch.int32", contiguous=True
        ),
        "out": tensor([all_tokens, n], [n, 1], "torch.bfloat16", contiguous=True),
        "psum_layout": tensor([experts], [1], "torch.int32", contiguous=True),
        "recipe_a": None,
        "recipe_b": None,
        "weight_fp8": tensor(
            [experts, n, k], [n * k, k, 1], "torch.float8_e4m3fn", contiguous=True
        ),
        "weight_scale": tensor(
            [experts, n, scale_columns],
            [n * scale_columns, 1, n],
            "torch.int32",
            contiguous=False,
        ),
    }


def _expected_source_manifest(spec: RowSpec) -> dict[str, str]:
    return {str(path): sha256(path) for path in spec.source_paths}


def _require_samples(values: Any, field: str) -> list[float]:
    require(isinstance(values, list), f"{field} must be a list")
    require(len(values) == 10, f"{field} must contain exactly 10 samples")
    for value in values:
        require(
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
            and value > 0,
            f"{field} must contain positive finite numbers",
        )
    return values


def _require_summary(summary: dict[str, Any], values: list[float], field: str) -> None:
    ordered = sorted(values)
    expected = {
        "median_ms": statistics.median(values),
        "min_ms": min(values),
        "p95_ms": ordered[8],
    }
    for name, value in expected.items():
        require(
            isinstance(summary[name], (int, float))
            and not isinstance(summary[name], bool)
            and math.isfinite(summary[name])
            and close(summary[name], value),
            f"{field}.{name} does not match its samples",
        )


def validate_data(data: dict[str, Any], spec: RowSpec) -> dict[str, Any]:
    """Validate one result against its filename-specific immutable contract."""

    expected_workload = _expected_workload()
    require_equal(data["schema_version"], 1, "schema_version")
    require_equal(data["workload"], expected_workload, "workload")
    require_equal(data["input_abi"], _expected_input_abi(expected_workload), "input_abi")
    require_equal(data["correctness"], EXPECTED_CORRECTNESS, "correctness")
    require_equal(
        data["reference_policy"],
        "SGLANG_GLM52_OPT=0 production path",
        "reference_policy",
    )
    require_equal(data["execution_mode"], "eager_cuda_event", "execution_mode")
    require_equal(
        data["timing_contract"],
        "interleaved paired A/B; maximum CUDA-event latency across ranks",
        "timing_contract",
    )
    require_equal(data["environment"], EXPECTED_ENVIRONMENT, "environment")
    require_equal(
        data["runtime_config"],
        {"current_stream": 0, "deep_gemm": EXPECTED_DEEP_GEMM_CONFIG},
        "runtime_config",
    )

    reference = data["reference"]
    candidate = data["candidate"]
    require(isinstance(reference, dict), "reference must be an object")
    require(isinstance(candidate, dict), "candidate must be an object")
    reference_values = _require_samples(reference["samples_ms"], "reference.samples_ms")
    candidate_values = _require_samples(candidate["samples_ms"], "candidate.samples_ms")
    _require_summary(reference, reference_values, "reference")
    _require_summary(candidate, candidate_values, "candidate")

    ratios = [
        ref_ms / cand_ms
        for ref_ms, cand_ms in zip(reference_values, candidate_values)
    ]
    paired_speedups = _require_samples(
        candidate["paired_speedups"], "candidate.paired_speedups"
    )
    require(
        all(close(actual, expected) for actual, expected in zip(paired_speedups, ratios)),
        "candidate.paired_speedups do not match the paired samples",
    )
    require(
        close(candidate["speedup"], statistics.median(ratios)),
        "candidate.speedup does not match the paired median",
    )
    ordered_ratios = sorted(ratios)
    require(
        close(candidate["paired_p10_speedup"], ordered_ratios[1]),
        "candidate.paired_p10_speedup mismatch",
    )
    require(
        close(candidate["paired_p90_speedup"], ordered_ratios[8]),
        "candidate.paired_p90_speedup mismatch",
    )
    expected_gate = candidate["speedup"] >= 1.03
    require(
        type(candidate["passes_3pct_median_gate"]) is bool
        and candidate["passes_3pct_median_gate"] == expected_gate,
        "candidate.passes_3pct_median_gate mismatch",
    )

    expected_candidate_path = str(spec.candidate_path)
    expected_manifest = _expected_source_manifest(spec)
    require_equal(candidate["path"], expected_candidate_path, "candidate.path")
    require_equal(
        candidate["sha256"], expected_manifest[expected_candidate_path], "candidate.sha256"
    )
    require_equal(candidate["source_sha256"], expected_manifest, "candidate.source_sha256")
    require_equal(candidate["metadata"], spec.metadata, "candidate.metadata")
    require_equal(candidate["preflight"], spec.preflight, "candidate.preflight")
    return data


def load_and_validate(spec: RowSpec) -> dict[str, Any]:
    data = json.loads(
        spec.path.read_text(),
        object_pairs_hook=_reject_duplicate_keys,
        parse_constant=_reject_non_finite,
    )
    require(isinstance(data, dict), f"{spec.path.name} must contain a JSON object")
    return validate_data(data, spec)


def _measurement_fingerprint(data: dict[str, Any]) -> str:
    """Identify copied trials while ignoring their row-specific source envelope."""

    measurement = {
        "reference_samples_ms": data["reference"]["samples_ms"],
        "candidate_samples_ms": data["candidate"]["samples_ms"],
        "paired_speedups": data["candidate"]["paired_speedups"],
    }
    return json.dumps(measurement, sort_keys=True, separators=(",", ":"))


def summarize(
    rows: tuple[RowSpec, ...] = ROWS, *, link_root: Path = HERE
) -> list[str]:
    rendered = []
    seen_measurements: dict[str, str] = {}
    for spec in rows:
        data = load_and_validate(spec)
        fingerprint = _measurement_fingerprint(data)
        prior = seen_measurements.get(fingerprint)
        require(
            prior is None,
            f"{spec.label} duplicates/copies the measurement payload from {prior}",
        )
        seen_measurements[fingerprint] = spec.label
        reference = data["reference"]
        candidate = data["candidate"]
        if spec.candidate_path == REFERENCE:
            gate = "n/a"
            decision = "identity/noise control; not an optimization gate"
        else:
            gate = "yes" if candidate["passes_3pct_median_gate"] else "no"
            decision = (
                "component gate passed; production gate still blocked"
                if candidate["passes_3pct_median_gate"]
                else "reject: below 3% component gate"
            )
        rendered.append(
            "| {label} | [{name}]({link}) | yes | {ref:.6f} ms | "
            "{cand:.6f} ms | {speedup:.6f}x | {p10:.6f}x–{p90:.6f}x | "
            "{gate} | {decision} |".format(
                label=spec.label,
                name=spec.path.name,
                link=spec.path.relative_to(link_root).as_posix(),
                ref=reference["median_ms"],
                cand=candidate["median_ms"],
                speedup=candidate["speedup"],
                p10=candidate["paired_p10_speedup"],
                p90=candidate["paired_p90_speedup"],
                gate=gate,
                decision=decision,
            )
        )
    return rendered


def main() -> int:
    rendered = summarize()
    print("\n".join(rendered))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
