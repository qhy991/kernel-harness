#!/usr/bin/env python3
"""Fail-closed audit for the complete goal-27 graph-only evidence bundle."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import re
import statistics
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
EXPECTED_REPOSITORY_PATHS = {
    "kernel_harness": REPO_ROOT.resolve(),
    "sglang": (REPO_ROOT.parent / "sglang").resolve(),
}
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from kernel_identity import parse_deep_gemm_kernel as _parse_deep_gemm_kernel

from serving_native.audit_result import audit_document
from serving_native.contract_v2 import (
    graph_forbidden_nodes,
    graph_kernel_identities,
    graph_node_type_counts,
)

LEAF_CANDIDATE = HERE / "compiled_nk_leaf_candidate.py"
APPLY_CANDIDATE = HERE / "compiled_nk_apply_candidate.py"
IDENTITY_CANDIDATE = REPO_ROOT / "serving_native" / "candidates" / "reference.py"
TASK_CACHE_ROOT = Path(
    "/home/qinhaiyan/glm52-v2-goal-runs/cache/27-attn_o_decode_direct_nk"
)
GPU_LOCK_ROOT = Path("/home/qinhaiyan/glm52-goal-runs/locks")
SCHEDULER_WRAPPER = Path(
    "/home/qinhaiyan/glm52-goal-runs/with_flexible_gpu.sh"
)
EXPECTED_PYTHON_EXECUTABLE = Path(
    "/home/qinhaiyan/Kernel-Harness/.venv/bin/python"
)
EXPECTED_DEEP_GEMM_RAW_ROOT = Path(
    "/home/qinhaiyan/Kernel-Harness/.venv/lib/python3.12/site-packages/deep_gemm"
)
EXPECTED_DEEP_GEMM_VERSION = "0.1.4"
EXPECTED_DEEP_GEMM_SO_SHA256 = (
    "0901459aa5687df50b030f1516d1de38afb24ed920d060583d932fb465f70a07"
)
EXPECTED_CUDA_HOME = Path("/usr/local/cuda")
EXPECTED_CUDA_HOME_RESOLVED = Path("/usr/local/cuda-13.2")
EXPECTED_NVCC = Path("/usr/local/cuda/bin/nvcc")
EXPECTED_NVCC_SHA256 = (
    "02afd6a20bd29fae33bf278fa847a4e9711db25afec4a1bf648be81a3b210af0"
)
RUNTIME_SCHEMA = "glm52-goal27-runtime-contract-v6"
MANIFEST_SCHEMA = "glm52-goal27-evidence-manifest-v6"
SUMMARY_SCHEMA = "glm52-goal27-graph-only-bundle-summary-v6"
CACHE_CHECK_SCHEMA = "glm52-goal27-cache-check-v1"
PERFORMANCE_RATIO = 1.03
IDENTITY_HEALTH_LOWER = 1.0 / PERFORMANCE_RATIO
IDENTITY_HEALTH_UPPER = PERFORMANCE_RATIO

COMPARISON_FIELDS = {
    "exact",
    "allclose",
    "finite",
    "shape_equal",
    "dtype_equal",
    "max_abs",
    "max_rel",
}
JIT_DELTA_FIELDS = {
    "phase",
    "clean",
    "new_imports",
    "new_shared_objects",
    "cache_changes",
    "candidate_artifact_changes",
}
FILE_RECORD_FIELDS = {"path", "size_bytes", "sha256"}
DEEP_GEMM_TEMPLATE = "sm100_fp8_fp4_gemm_1d1d_impl<"

# This is an oracle policy, not a hidden relaxation of the V2 win gate:
# - leaf rows prove the fixed-N/K device mechanism;
# - eager apply rows prove that the graph-only production policy is the exact
#   stock path and does not regress;
# - graph apply rows are the only production buckets eligible for promotion.
EXPECTED_RESULTS: dict[str, dict[str, Any]] = {}
for boundary in ("leaf", "apply"):
    for m in (16, 32):
        for short_mode, execution_mode in (
            ("eager", "eager"),
            ("graph", "cuda_graph"),
        ):
            name = f"{boundary}_m{m}_{short_mode}"
            if boundary == "leaf":
                role = "leaf_mechanism"
                candidate = LEAF_CANDIDATE
            elif execution_mode == "eager":
                role = "eager_stock_safety"
                candidate = IDENTITY_CANDIDATE
            else:
                role = "graph_promotion"
                candidate = APPLY_CANDIDATE
            if role == "eager_stock_safety":
                performance_policy = "identity_negative_control_health"
                minimum_speedup = IDENTITY_HEALTH_LOWER
                maximum_speedup = IDENTITY_HEALTH_UPPER
            else:
                performance_policy = "stable_win"
                minimum_speedup = PERFORMANCE_RATIO
                maximum_speedup = None
            EXPECTED_RESULTS[name] = {
                "filename": f"{name}.json",
                "workload": (
                    f"linear_attn_o_decode_m{m}"
                    if boundary == "leaf"
                    else f"linear_attn_o_apply_decode_m{m}"
                ),
                "execution_mode": execution_mode,
                "candidate": candidate,
                "boundary": boundary,
                "m": m,
                "role": role,
                "expected_graph_kernel_nodes": 1 if boundary == "leaf" else 2,
                "performance_policy": performance_policy,
                "minimum_speedup": minimum_speedup,
                "maximum_speedup": maximum_speedup,
            }

PROMOTED_BUCKETS = {
    name for name, spec in EXPECTED_RESULTS.items() if spec["role"] == "graph_promotion"
}
EAGER_SAFETY_BUCKETS = {
    name
    for name, spec in EXPECTED_RESULTS.items()
    if spec["role"] == "eager_stock_safety"
}
REQUIRED_EVIDENCE_FILES = {
    "runtime_contract.json",
    "environment.txt",
    "cache_checks.jsonl",
    *[spec["filename"] for spec in EXPECTED_RESULTS.values()],
    *[f"audits/{name}.json" for name in EXPECTED_RESULTS],
}
CACHE_CHECK_LABELS = [
    "post_runtime",
    *[
        f"after_{boundary}_m{m}_{mode}"
        for m in (16, 32)
        for boundary, mode in (
            ("leaf", "eager"),
            ("apply", "eager"),
            ("leaf", "graph"),
            ("apply", "graph"),
        )
    ],
    "final",
]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_mapping(value: Any) -> bool:
    return isinstance(value, dict)


def _is_int(value: Any, *, minimum: int | None = None) -> bool:
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and (minimum is None or value >= minimum)
    )


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _exact_keys(
    value: Any,
    expected: set[str],
    *,
    label: str,
    errors: list[str],
) -> bool:
    if not _is_mapping(value):
        errors.append(f"{label}: expected an object")
        return False
    observed = set(value)
    if observed != expected:
        errors.append(
            f"{label}: field set mismatch "
            f"(missing={sorted(expected - observed)}, extra={sorted(observed - expected)})"
        )
        return False
    return True


def _file_record(path: Path) -> dict[str, Any]:
    resolved = path.resolve()
    return {
        "path": str(resolved),
        "size_bytes": resolved.stat().st_size,
        "sha256": _sha256(resolved),
    }


def _template_arguments(source: str) -> list[str]:
    start = source.find(DEEP_GEMM_TEMPLATE)
    if start < 0 or source.find(DEEP_GEMM_TEMPLATE, start + 1) >= 0:
        raise ValueError("expected exactly one DeepGEMM 1d1d template instantiation")
    cursor = start + len(DEEP_GEMM_TEMPLATE)
    depth = 1
    argument_start = cursor
    while cursor < len(source) and depth:
        token = source[cursor]
        if token == "<":
            depth += 1
        elif token == ">":
            depth -= 1
        cursor += 1
    if depth:
        raise ValueError("unterminated DeepGEMM 1d1d template instantiation")
    payload = source[argument_start : cursor - 1]
    arguments: list[str] = []
    current: list[str] = []
    nested = 0
    for token in payload:
        if token == "<":
            nested += 1
        elif token == ">":
            nested -= 1
        if token == "," and nested == 0:
            arguments.append("".join(current).strip())
            current = []
        else:
            current.append(token)
    arguments.append("".join(current).strip())
    return arguments


def _compiled_dims_from_source(path: Path) -> tuple[int, int, int]:
    arguments = _template_arguments(path.read_text())
    if len(arguments) < 8:
        raise ValueError("DeepGEMM template has fewer than eight arguments")
    try:
        values = [int(value) for value in arguments[5:8]]
    except ValueError as exc:
        raise ValueError("DeepGEMM compiled dimensions are not integer literals") from exc
    return values[0], values[1], values[2]


def _installed_deep_gemm_root() -> Path:
    distribution = importlib.metadata.distribution("sgl-deep-gemm")
    if distribution.version != EXPECTED_DEEP_GEMM_VERSION:
        raise ValueError(
            "installed sgl-deep-gemm version mismatch: "
            f"{distribution.version!r} != {EXPECTED_DEEP_GEMM_VERSION!r}"
        )
    return Path(distribution.locate_file("deep_gemm")).resolve()


def _validate_file_record(
    record: Any,
    *,
    expected_path: Path,
    label: str,
    errors: list[str],
    expected_sha256: str | None = None,
) -> bool:
    if not _exact_keys(
        record,
        FILE_RECORD_FIELDS,
        label=label,
        errors=errors,
    ):
        return False
    try:
        path = Path(record["path"])
    except TypeError:
        errors.append(f"{label}: path is not a string/path")
        return False
    if not path.is_absolute():
        errors.append(f"{label}: path is not absolute")
        return False
    try:
        resolved = path.resolve(strict=True)
        expected_resolved = expected_path.resolve(strict=True)
    except (FileNotFoundError, OSError) as exc:
        errors.append(f"{label}: artifact cannot be resolved: {exc}")
        return False
    valid = True
    if resolved != expected_resolved:
        errors.append(f"{label}: path does not identify the selected artifact")
        valid = False
    if not resolved.is_file():
        errors.append(f"{label}: artifact is not a file")
        return False
    actual_size = resolved.stat().st_size
    actual_sha256 = _sha256(resolved)
    if record["size_bytes"] != actual_size:
        errors.append(f"{label}: recorded size does not match current file")
        valid = False
    if record["sha256"] != actual_sha256:
        errors.append(f"{label}: recorded SHA-256 does not match current file")
        valid = False
    if expected_sha256 is not None and actual_sha256 != expected_sha256:
        errors.append(f"{label}: current artifact is not the approved baseline")
        valid = False
    return valid


def _discover_cache_roles(cache_root: Path) -> dict[str, tuple[Path, tuple[int, int, int]]]:
    matches: dict[str, list[tuple[Path, tuple[int, int, int]]]] = {
        "dynamic_nk": [],
        "compiled_nk": [],
    }
    pattern = "cache/kernel.sm100_fp8_fp4_gemm_1d1d.*/kernel.cu"
    for source in sorted(cache_root.glob(pattern)):
        dimensions = _compiled_dims_from_source(source)
        if dimensions == (0, 0, 0):
            matches["dynamic_nk"].append((source, dimensions))
        elif dimensions == (0, 6144, 16384):
            matches["compiled_nk"].append((source, dimensions))
    invalid = {
        role: values for role, values in matches.items() if len(values) != 1
    }
    if invalid:
        rendered = ", ".join(
            f"{role}={len(values)}" for role, values in sorted(invalid.items())
        )
        raise ValueError(f"expected one selected cache artifact per role: {rendered}")
    return {role: values[0] for role, values in matches.items()}


def _validate_deep_gemm_provenance(
    provenance: Any,
    imports: Any,
    environment: dict[str, Any],
    *,
    installed_deep_gemm_root: Path,
    expected_raw_import_root: Path,
    task_cache_root: Path,
    expected_so_sha256: str,
    errors: list[str],
) -> dict[str, Any] | None:
    if not _exact_keys(
        provenance,
        {"deep_gemm", "deep_gemm_cache"},
        label="provenance",
        errors=errors,
    ):
        return None

    install = provenance.get("deep_gemm", {})
    install_fields = {
        "distribution",
        "version",
        "raw_import_root",
        "import_root",
        "version_file",
        "shared_object",
    }
    install_ok = _exact_keys(
        install,
        install_fields,
        label="provenance.deep_gemm",
        errors=errors,
    )
    expected_root = installed_deep_gemm_root.resolve()
    if install_ok:
        if install["distribution"] != "sgl-deep-gemm":
            errors.append("provenance.deep_gemm: distribution mismatch")
        if install["version"] != EXPECTED_DEEP_GEMM_VERSION:
            errors.append("provenance.deep_gemm: version mismatch")
        try:
            recorded_root = Path(install["import_root"]).resolve(strict=True)
        except (FileNotFoundError, OSError, TypeError) as exc:
            errors.append(f"provenance.deep_gemm: invalid import root: {exc}")
            recorded_root = Path("/")
        if recorded_root != expected_root:
            errors.append(
                "provenance.deep_gemm: import root is not the installed distribution"
            )
        if install["raw_import_root"] != str(expected_raw_import_root.absolute()):
            errors.append(
                "provenance.deep_gemm: raw import root changes the JIT signature"
            )
        version_path = expected_root / "VERSION"
        shared_object_path = expected_root / "_C.so"
        _validate_file_record(
            install["version_file"],
            expected_path=version_path,
            label="provenance.deep_gemm.version_file",
            errors=errors,
        )
        _validate_file_record(
            install["shared_object"],
            expected_path=shared_object_path,
            label="provenance.deep_gemm.shared_object",
            errors=errors,
            expected_sha256=expected_so_sha256,
        )
        try:
            version_contents = version_path.read_text()
        except OSError as exc:
            errors.append(f"provenance.deep_gemm: cannot read VERSION: {exc}")
        else:
            if version_contents != EXPECTED_DEEP_GEMM_VERSION:
                errors.append(
                    "provenance.deep_gemm: VERSION contents are not exactly 0.1.4"
                )

    if not _exact_keys(
        imports,
        {"python_executable", "torch", "sglang", "deep_gemm"},
        label="imports",
        errors=errors,
    ):
        imports = {}
    deep_import = imports.get("deep_gemm")
    expected_import = str((expected_root / "__init__.py").resolve())
    expected_raw_import = str(
        (expected_raw_import_root / "__init__.py").absolute()
    )
    if not _exact_keys(
        deep_import,
        {"raw", "resolved"},
        label="imports.deep_gemm",
        errors=errors,
    ):
        deep_import = {}
    if (
        deep_import.get("raw") != expected_raw_import
        or deep_import.get("resolved") != expected_import
    ):
        errors.append("imports.deep_gemm does not bind the installed import root")

    cache = provenance.get("deep_gemm_cache", {})
    cache_fields = {"root", "dynamic_nk", "compiled_nk"}
    cache_ok = _exact_keys(
        cache,
        cache_fields,
        label="provenance.deep_gemm_cache",
        errors=errors,
    )
    expected_cache_root = task_cache_root.resolve() / "deepgemm"
    if environment.get("DG_JIT_CACHE_DIR") != str(expected_cache_root):
        errors.append("environment.DG_JIT_CACHE_DIR is not the selected cache root")
    if cache_ok:
        try:
            recorded_cache_root = Path(cache["root"]).resolve(strict=True)
        except (FileNotFoundError, OSError, TypeError) as exc:
            errors.append(f"provenance.deep_gemm_cache: invalid root: {exc}")
            recorded_cache_root = Path("/")
        if recorded_cache_root != expected_cache_root:
            errors.append("provenance.deep_gemm_cache: root is outside task cache")
        try:
            discovered = _discover_cache_roles(expected_cache_root)
        except (OSError, ValueError) as exc:
            errors.append(f"provenance.deep_gemm_cache: discovery failed: {exc}")
            discovered = {}
        for role, expected_dims in (
            ("dynamic_nk", (0, 0, 0)),
            ("compiled_nk", (0, 6144, 16384)),
        ):
            record = cache.get(role, {})
            role_fields = {
                "role",
                "cache_key",
                "compiled_dims",
                "directory",
                "source",
                "cubin",
            }
            if not _exact_keys(
                record,
                role_fields,
                label=f"provenance.deep_gemm_cache.{role}",
                errors=errors,
            ):
                continue
            selected = discovered.get(role)
            if selected is None:
                continue
            selected_source, parsed_dims = selected
            selected_directory = selected_source.parent.resolve()
            selected_cubin = selected_directory / "kernel.cubin"
            prefix = "kernel.sm100_fp8_fp4_gemm_1d1d."
            directory_name = selected_directory.name
            selected_key = (
                directory_name[len(prefix) :]
                if directory_name.startswith(prefix)
                else ""
            )
            if record["role"] != role:
                errors.append(f"provenance.deep_gemm_cache.{role}: role mismatch")
            if (
                not isinstance(record["cache_key"], str)
                or not re.fullmatch(r"[0-9a-f]{32}", record["cache_key"])
                or record["cache_key"] != selected_key
            ):
                errors.append(
                    f"provenance.deep_gemm_cache.{role}: cache key/path mismatch"
                )
            if record["compiled_dims"] != list(expected_dims):
                errors.append(
                    f"provenance.deep_gemm_cache.{role}: recorded dimensions mismatch"
                )
            if parsed_dims != expected_dims:
                errors.append(
                    f"provenance.deep_gemm_cache.{role}: source role mismatch"
                )
            try:
                recorded_directory = Path(record["directory"]).resolve(strict=True)
            except (FileNotFoundError, OSError, TypeError) as exc:
                errors.append(
                    f"provenance.deep_gemm_cache.{role}: invalid directory: {exc}"
                )
                recorded_directory = Path("/")
            if recorded_directory != selected_directory:
                errors.append(
                    f"provenance.deep_gemm_cache.{role}: directory mismatch"
                )
            try:
                selected_directory.relative_to(expected_cache_root)
            except ValueError:
                errors.append(
                    f"provenance.deep_gemm_cache.{role}: artifact escapes task cache"
                )
            _validate_file_record(
                record["source"],
                expected_path=selected_source,
                label=f"provenance.deep_gemm_cache.{role}.source",
                errors=errors,
            )
            _validate_file_record(
                record["cubin"],
                expected_path=selected_cubin,
                label=f"provenance.deep_gemm_cache.{role}.cubin",
                errors=errors,
            )
    return provenance if not errors else None


def _git_state(path: Path) -> dict[str, Any]:
    head = subprocess.check_output(
        ["git", "-C", str(path), "rev-parse", "HEAD"],
        text=True,
    ).strip()
    status = subprocess.check_output(
        ["git", "-C", str(path), "status", "--porcelain"],
        text=True,
    ).splitlines()
    return {"path": str(path.resolve()), "head": head, "status": status, "dirty": bool(status)}


def _artifact(result: dict[str, Any], role: str) -> dict[str, Any]:
    matches = [
        item for item in result["provenance"]["artifacts"] if item.get("role") == role
    ]
    if len(matches) != 1:
        raise ValueError(f"expected one {role!r} artifact, got {len(matches)}")
    return matches[0]


def _cuda_event_count(result: dict[str, Any], implementation: str) -> int:
    profiles = result["execution"]["kernel_profiles"]
    return len(profiles[implementation]["events"])


def _is_compiled_nk_kernel(name: str) -> bool:
    parsed = _parse_deep_gemm_kernel(name)
    return bool(parsed is not None and parsed["compiled_dims"] == (0, 6144, 16384))


def _is_dynamic_nk_kernel(name: str) -> bool:
    parsed = _parse_deep_gemm_kernel(name)
    return bool(parsed is not None and parsed["compiled_dims"] == (0, 0, 0))


def _single_kernel_replacement(
    reference_kernels: list[str],
    candidate_kernels: list[str],
) -> dict[str, Any]:
    reference = Counter(reference_kernels)
    candidate = Counter(candidate_kernels)
    common = reference & candidate
    removed = reference - common
    added = candidate - common
    removed_names = list(removed.elements())
    added_names = list(added.elements())
    exact_one = len(removed_names) == 1 and len(added_names) == 1
    removed_parsed = (
        _parse_deep_gemm_kernel(removed_names[0]) if exact_one else None
    )
    added_parsed = _parse_deep_gemm_kernel(added_names[0]) if exact_one else None
    same_representation = bool(
        removed_parsed is not None
        and added_parsed is not None
        and removed_parsed["representation"] == added_parsed["representation"]
    )
    normalized_identity_equal = bool(
        same_representation
        and removed_parsed["normalized_identity"]
        == added_parsed["normalized_identity"]
    )
    return {
        "removed": removed_names,
        "added": added_names,
        "exactly_one_kernel_replaced": exact_one,
        "removed_compiled_dims": (
            None if removed_parsed is None else list(removed_parsed["compiled_dims"])
        ),
        "added_compiled_dims": (
            None if added_parsed is None else list(added_parsed["compiled_dims"])
        ),
        "same_representation": same_representation,
        "normalized_identity_equal": normalized_identity_equal,
        "dynamic_nk_removed": (
            exact_one and _is_dynamic_nk_kernel(removed_names[0])
        ),
        "compiled_nk_added": (
            exact_one and _is_compiled_nk_kernel(added_names[0])
        ),
        "pass": bool(
            exact_one
            and _is_dynamic_nk_kernel(removed_names[0])
            and _is_compiled_nk_kernel(added_names[0])
            and same_representation
            and normalized_identity_equal
        ),
    }


def _eager_profile_contract(
    result: dict[str, Any],
    *,
    require_identity_delta: bool,
) -> dict[str, Any]:
    profiles = result["execution"]["kernel_profiles"]
    reference_events = _cuda_event_count(result, "reference")
    candidate_events = _cuda_event_count(result, "candidate")
    reference_event_kernels = [
        str(event["name"]) for event in profiles["reference"]["events"]
    ]
    candidate_event_kernels = [
        str(event["name"]) for event in profiles["candidate"]["events"]
    ]
    reference_kernels = list(profiles["reference"]["kernel_identities"])
    candidate_kernels = list(profiles["candidate"]["kernel_identities"])
    identity_delta = Counter(reference_event_kernels) != Counter(
        candidate_event_kernels
    )
    replacement = _single_kernel_replacement(
        reference_event_kernels,
        candidate_event_kernels,
    )
    identity_ok = (
        replacement["pass"]
        if require_identity_delta
        else reference_event_kernels == candidate_event_kernels
    )
    return {
        "reference_cuda_events": reference_events,
        "candidate_cuda_events": candidate_events,
        "same_event_count": candidate_events == reference_events,
        "reference_kernels": reference_kernels,
        "candidate_kernels": candidate_kernels,
        "kernel_identity_delta": identity_delta,
        "single_kernel_replacement": replacement,
        "identity_expectation": "different" if require_identity_delta else "identical",
        "identity_expectation_met": identity_ok,
        "pass": candidate_events == reference_events and identity_ok,
    }


def _graph_node_replacement(
    reference_nodes: list[dict[str, Any]],
    candidate_nodes: list[dict[str, Any]],
) -> dict[str, Any]:
    node_fields = {
        "index",
        "type",
        "kernel",
        "grid",
        "block",
        "shared_memory_bytes",
    }
    errors: list[str] = []
    replacements: list[dict[str, Any]] = []
    if len(reference_nodes) != len(candidate_nodes):
        errors.append("node counts differ")
    for index, (reference, candidate) in enumerate(
        zip(reference_nodes, candidate_nodes)
    ):
        if set(reference) != node_fields or set(candidate) != node_fields:
            errors.append(f"node {index} fields differ from the exact schema")
            continue
        for field in node_fields - {"kernel"}:
            if reference[field] != candidate[field]:
                errors.append(f"node {index} launch field {field} differs")
        if reference["kernel"] != candidate["kernel"]:
            replacements.append(
                _single_kernel_replacement(
                    [str(reference["kernel"])],
                    [str(candidate["kernel"])],
                )
            )
    exact_replacement = len(replacements) == 1 and replacements[0]["pass"]
    if not exact_replacement:
        errors.append("nodes do not contain exactly one dimension-only replacement")
    return {
        "errors": errors,
        "replacement_count": len(replacements),
        "single_kernel_replacement": (
            replacements[0] if len(replacements) == 1 else None
        ),
        "pass": not errors,
    }


def _graph_contract(
    result: dict[str, Any],
    *,
    expected_kernel_nodes: int,
) -> dict[str, Any]:
    records = []
    all_equal = True
    every_series_exact_replacement = True
    expected_types = {"CU_GRAPH_NODE_TYPE_KERNEL": expected_kernel_nodes}
    for series in result["series"]:
        captures = series["graph"]["captures"]
        reference = [
            capture for capture in captures if capture["implementation"] == "reference"
        ]
        candidate = [
            capture for capture in captures if capture["implementation"] == "candidate"
        ]
        exact_capture_set = len(captures) == 4 and len(reference) == len(candidate) == 2
        capture_node_contract = bool(
            exact_capture_set
            and all(
                capture["node_count"] == expected_kernel_nodes
                and len(capture["nodes"]) == expected_kernel_nodes
                and capture["node_type_counts"] == expected_types
                and capture["kernel_identities"]
                == [
                    node["kernel"]
                    for node in capture["nodes"]
                    if node.get("type") == "CU_GRAPH_NODE_TYPE_KERNEL"
                ]
                for capture in reference + candidate
            )
        )
        equal = bool(
            exact_capture_set
            and capture_node_contract
            and all(
                not capture["forbidden_nodes"]
                for capture in reference + candidate
            )
        )
        reference_kernel_lists = [
            list(capture["kernel_identities"]) for capture in reference
        ]
        candidate_kernel_lists = [
            list(capture["kernel_identities"]) for capture in candidate
        ]
        reference_node_lists = [list(capture["nodes"]) for capture in reference]
        candidate_node_lists = [list(capture["nodes"]) for capture in candidate]
        stable_within_role = bool(
            reference_kernel_lists
            and candidate_kernel_lists
            and all(
                kernels == reference_kernel_lists[0]
                for kernels in reference_kernel_lists
            )
            and all(
                kernels == candidate_kernel_lists[0]
                for kernels in candidate_kernel_lists
            )
            and all(nodes == reference_node_lists[0] for nodes in reference_node_lists)
            and all(nodes == candidate_node_lists[0] for nodes in candidate_node_lists)
        )
        node_replacement = (
            _graph_node_replacement(
                reference_node_lists[0],
                candidate_node_lists[0],
            )
            if stable_within_role
            else {
                "errors": ["capture nodes are not stable within each role"],
                "replacement_count": 0,
                "single_kernel_replacement": None,
                "pass": False,
            }
        )
        all_equal = all_equal and equal
        every_series_exact_replacement = (
            every_series_exact_replacement
            and stable_within_role
            and node_replacement["pass"]
        )
        records.append(
            {
                "series_index": series["series_index"],
                "exact_four_capture_set": exact_capture_set,
                "expected_kernel_node_count": expected_kernel_nodes,
                "reference_node_count": (
                    reference[0]["node_count"] if reference else -1
                ),
                "candidate_node_counts": [
                    capture["node_count"] for capture in candidate
                ],
                "node_type_counts_equal": equal,
                "reference_kernels": (
                    reference_kernel_lists[0] if reference_kernel_lists else []
                ),
                "candidate_kernels": (
                    candidate_kernel_lists[0] if candidate_kernel_lists else []
                ),
                "stable_within_role": stable_within_role,
                "node_launch_contract": node_replacement,
            }
        )
    return {
        "series": records,
        "no_extra_or_forbidden_nodes": all_equal,
        "every_series_exact_single_kernel_replacement": (
            every_series_exact_replacement
        ),
        "pass": all_equal and every_series_exact_replacement,
    }


def _order_balanced_series_speedup(series: dict[str, Any]) -> dict[str, Any]:
    pairs: dict[int, dict[str, Any]] = {}
    errors: list[str] = []
    for sample in series["raw_ordered_samples"]:
        pair_index = sample.get("pair_index")
        implementation = sample.get("implementation")
        if not isinstance(pair_index, int) or implementation not in {
            "reference",
            "candidate",
        }:
            errors.append("raw sample has an invalid pair or implementation")
            continue
        pair = pairs.setdefault(pair_index, {"order": sample.get("order")})
        if pair["order"] != sample.get("order") or implementation in pair:
            errors.append(f"pair {pair_index} is not a unique stable-order pair")
            continue
        latency = float(sample["latency_ms"])
        if not math.isfinite(latency) or latency <= 0.0:
            errors.append(f"pair {pair_index} has a non-finite/non-positive latency")
            continue
        pair[implementation] = latency
    by_order: dict[str, list[float]] = {"AB": [], "BA": []}
    for pair_index in sorted(pairs):
        pair = pairs[pair_index]
        if set(pair) != {"order", "reference", "candidate"}:
            errors.append(f"pair {pair_index} is incomplete")
            continue
        order = pair["order"]
        if order not in by_order:
            errors.append(f"pair {pair_index} has an invalid order or latency")
            continue
        ratio = pair["reference"] / pair["candidate"]
        if not math.isfinite(ratio) or ratio <= 0.0:
            errors.append(f"pair {pair_index} has a non-finite speedup")
            continue
        by_order[order].append(ratio)
    if not by_order["AB"] or not by_order["BA"]:
        errors.append("both AB and BA order strata are required")
    elif len(by_order["AB"]) != len(by_order["BA"]):
        errors.append("AB and BA order strata are not balanced")
    order_speedups = {
        order: (
            math.exp(statistics.median([math.log(value) for value in values]))
            if values
            and all(math.isfinite(value) and value > 0.0 for value in values)
            else None
        )
        for order, values in by_order.items()
    }
    if any(value is None for value in order_speedups.values()):
        errors.append("order-stratum speedups are invalid")
        balanced = None
    else:
        balanced = math.exp(
            (
                math.log(order_speedups["AB"])
                + math.log(order_speedups["BA"])
            )
            / 2.0
        )
        if not math.isfinite(balanced) or balanced <= 0.0:
            errors.append("order-balanced speedup is non-finite")
    reported_median = float(series["median_speedup"])
    if not math.isfinite(reported_median) or reported_median <= 0.0:
        errors.append("reported median speedup is non-finite/non-positive")
    return {
        "series_index": series["series_index"],
        "reported_median_speedup": reported_median,
        "order_speedups": order_speedups,
        "order_balanced_speedup": balanced,
        "errors": errors,
        "pass": not errors,
    }


def _series_performance_contract(
    result: dict[str, Any],
    spec: dict[str, Any],
) -> dict[str, Any]:
    lower = float(spec["minimum_speedup"])
    upper_raw = spec["maximum_speedup"]
    upper = None if upper_raw is None else float(upper_raw)
    records = [_order_balanced_series_speedup(series) for series in result["series"]]
    errors = [
        f"series {record['series_index']}: {error}"
        for record in records
        for error in record["errors"]
    ]
    for record in records:
        values = [
            record["reported_median_speedup"],
            record["order_balanced_speedup"],
            *record["order_speedups"].values(),
        ]
        if any(value is None for value in values):
            continue
        if any(not math.isfinite(value) or value <= 0.0 for value in values):
            errors.append(
                f"series {record['series_index']}: a performance estimate "
                "is non-finite/non-positive"
            )
            continue
        if any(value < lower for value in values):
            errors.append(
                f"series {record['series_index']}: a pooled/order-balanced "
                f"estimate is below {lower:.9f}x"
            )
        if upper is not None and any(value > upper for value in values):
            errors.append(
                f"series {record['series_index']}: a negative-control estimate "
                f"is above {upper:.9f}x"
            )
    return {
        "policy": spec["performance_policy"],
        "minimum_speedup": lower,
        "maximum_speedup": upper,
        "series": records,
        "errors": errors,
        "pass": not errors,
    }


def _repository_contract(
    route: dict[str, Any],
    results: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    errors: list[str] = []
    observed: dict[str, Any] = {}
    if set(route.get("repositories", {})) != set(EXPECTED_REPOSITORY_PATHS):
        errors.append("runtime-contract repository set is not exact")
        return {"pass": False, "errors": errors, "current": observed}
    for repo_name, expected_path in EXPECTED_REPOSITORY_PATHS.items():
        route_repo = route["repositories"][repo_name]
        repo_path = Path(route_repo["path"]).resolve()
        if repo_path != expected_path:
            errors.append(
                f"{repo_name}: runtime-contract path is not the audited worktree"
            )
        current = _git_state(expected_path)
        observed[repo_name] = current
        if route_repo.get("head") != current["head"]:
            errors.append(f"{repo_name}: runtime-contract head is not current HEAD")
        if route_repo.get("dirty") is not False or route_repo.get("status") != []:
            errors.append(f"{repo_name}: runtime contract does not prove a clean tree")
        if current["dirty"]:
            errors.append(f"{repo_name}: current worktree is dirty")
        for result_name, result in results.items():
            result_repo = result["provenance"]["repositories"][repo_name]
            if Path(result_repo["path"]).resolve() != expected_path:
                errors.append(f"{result_name}: {repo_name} path differs")
            if result_repo.get("head") != current["head"]:
                errors.append(f"{result_name}: {repo_name} head differs")
            if result_repo.get("dirty") is not False or result_repo.get("status") != []:
                errors.append(f"{result_name}: {repo_name} result is dirty")
    return {"pass": not errors, "errors": errors, "current": observed}


def _stored_audit_contract(
    bundle: Path,
    result_name: str,
    recomputed: dict[str, Any],
) -> dict[str, Any]:
    errors: list[str] = []
    path = bundle / "audits" / f"{result_name}.json"
    try:
        stored = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        errors.append(f"{result_name}: stored audit is unreadable: {error}")
        return {"pass": False, "errors": errors}
    if stored != recomputed:
        errors.append(f"{result_name}: stored audit differs from fresh recomputation")
    return {"pass": not errors, "errors": errors}


def _result_jit_contract(result: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    jit = result.get("provenance", {}).get("jit", {})
    fields = {
        "capture_or_timing_detected",
        "observations",
        "warmup_activity",
        "warmup_completed",
    }
    if not _exact_keys(jit, fields, label="result.jit", errors=errors):
        return {"pass": False, "errors": errors}
    if jit["warmup_completed"] is not True:
        errors.append("result.jit: JIT prewarm did not complete")
    _jit_delta_contract(
        jit["warmup_activity"],
        label="result.jit.warmup_activity",
        errors=errors,
        expected_phase="jit_warmup",
    )
    observations = jit["observations"]
    series_count = len(result.get("series", []))
    expected_count = series_count * (
        5 if result.get("execution", {}).get("mode") == "cuda_graph" else 1
    )
    if not isinstance(observations, list) or len(observations) != expected_count:
        errors.append("result.jit: observation count does not match execution mode")
        observations = []
    phases: list[str] = []
    for index, observation in enumerate(observations):
        _jit_delta_contract(
            observation,
            label=f"result.jit.observations[{index}]",
            errors=errors,
        )
        if _is_mapping(observation) and isinstance(observation.get("phase"), str):
            phases.append(observation["phase"])
    if len(phases) != len(set(phases)):
        errors.append("result.jit: observation phases are not unique")
    derived_detected = bool(
        errors
        or not _is_mapping(jit["warmup_activity"])
        or jit["warmup_activity"].get("clean") is not True
        or any(
            not _is_mapping(observation)
            or observation.get("clean") is not True
            for observation in observations
        )
    )
    if (
        not isinstance(jit["capture_or_timing_detected"], bool)
        or jit["capture_or_timing_detected"] is not derived_detected
    ):
        errors.append(
            "result.jit.capture_or_timing_detected does not match raw observations"
        )
    if derived_detected:
        errors.append("result.jit: capture/timing modified import/JIT/cache state")
    return {"pass": not errors, "errors": errors}


def _bundle_identity_contract(
    route: dict[str, Any],
    results: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    errors: list[str] = []
    run_ids = [result["run"]["run_id"] for result in results.values()]
    if len(set(run_ids)) != len(EXPECTED_RESULTS):
        errors.append("the eight results do not have unique run IDs")

    result_uuids = {
        result["provenance"]["hardware"]["uuid"] for result in results.values()
    }
    route_uuid = route.get("device", {}).get("uuid")
    if len(result_uuids) != 1:
        errors.append("results span more than one physical GPU UUID")
    elif route_uuid not in result_uuids:
        errors.append("runtime contract and result GPU UUID differ")

    visible_devices = {
        result["provenance"]["hardware"]["cuda_visible_devices"]
        for result in results.values()
    }
    route_visible = route.get("environment", {}).get("CUDA_VISIBLE_DEVICES")
    if len(visible_devices) != 1 or route_visible not in visible_devices:
        errors.append("CUDA_VISIBLE_DEVICES differs inside the bundle")

    runner_identities = {
        (
            str(Path(_artifact(result, "runner")["path"]).resolve()),
            _artifact(result, "runner")["sha256"],
        )
        for result in results.values()
    }
    workload_identities = {
        (
            str(Path(_artifact(result, "workloads")["path"]).resolve()),
            _artifact(result, "workloads")["sha256"],
        )
        for result in results.values()
    }
    if len(runner_identities) != 1:
        errors.append("runner artifact differs across results")
    if len(workload_identities) != 1:
        errors.append("workload artifact differs across results")

    install = route.get("provenance", {}).get("deep_gemm", {})
    expected_import = str(
        (Path(install.get("import_root", "/")) / "__init__.py").resolve()
    )
    expected_shared_object = str(
        Path(install.get("shared_object", {}).get("path", "/")).resolve()
    )
    expected_cache_paths = {
        key: route.get("environment", {}).get(key)
        for key in (
            "DG_JIT_CACHE_DIR",
            "SGLANG_DG_CACHE_DIR",
            "TRITON_CACHE_DIR",
            "TORCH_EXTENSIONS_DIR",
        )
    }
    stable_hardware_fields = {
        "logical_index",
        "physical_index",
        "uuid",
        "name",
        "driver_version",
        "compute_capability",
        "multi_processor_count",
        "total_memory_bytes",
        "torch_version",
        "cuda_runtime_version",
        "cuda_visible_devices",
    }
    for result_name, spec in EXPECTED_RESULTS.items():
        result = results[result_name]
        candidate = _artifact(result, "candidate")
        expected_path = Path(spec["candidate"]).resolve()
        if Path(candidate["path"]).resolve() != expected_path:
            errors.append(f"{result_name}: candidate artifact path mismatch")
        elif candidate["sha256"] != _sha256(expected_path):
            errors.append(f"{result_name}: candidate artifact hash mismatch")
        imports = result.get("provenance", {}).get("imports", {})
        modules = imports.get("modules", []) if _is_mapping(imports) else []
        deep_modules = [
            module
            for module in modules
            if _is_mapping(module) and module.get("module") == "deep_gemm"
        ]
        if (
            len(deep_modules) != 1
            or str(Path(deep_modules[0].get("path", "/")).resolve())
            != expected_import
        ):
            errors.append(
                f"{result_name}: deep_gemm import does not match runtime provenance"
            )
        shared_objects = (
            imports.get("shared_objects", []) if _is_mapping(imports) else []
        )
        resolved_shared_objects = [
            str(Path(path).resolve())
            for path in shared_objects
            if isinstance(path, str)
        ]
        if resolved_shared_objects.count(expected_shared_object) != 1:
            errors.append(
                f"{result_name}: loaded DeepGEMM shared object does not match runtime"
            )
        if result.get("provenance", {}).get("cache_paths") != expected_cache_paths:
            errors.append(f"{result_name}: task cache paths differ from runtime")
        hardware = result.get("provenance", {}).get("hardware", {})
        for field in stable_hardware_fields:
            if hardware.get(field) != route.get("device", {}).get(field):
                errors.append(
                    f"{result_name}: hardware field {field} differs from runtime"
                )
        jit_contract = _result_jit_contract(result)
        if not jit_contract["pass"]:
            errors.extend(
                f"{result_name}: {error}" for error in jit_contract["errors"]
            )

    return {
        "pass": not errors,
        "errors": errors,
        "run_ids": run_ids,
        "gpu_uuids": sorted(result_uuids),
        "cuda_visible_devices": sorted(visible_devices),
        "runtime_gpu_uuid": route_uuid,
        "runner_artifacts": sorted(runner_identities),
        "workload_artifacts": sorted(workload_identities),
    }


def _comparison_contract(
    record: Any,
    *,
    label: str,
    errors: list[str],
    expect_exact: bool,
) -> bool:
    if not _exact_keys(
        record,
        COMPARISON_FIELDS,
        label=label,
        errors=errors,
    ):
        return False
    for field in ("exact", "allclose", "finite", "shape_equal", "dtype_equal"):
        if not isinstance(record[field], bool):
            errors.append(f"{label}.{field}: expected a boolean")
    numeric_fields_valid = True
    for field in ("max_abs", "max_rel"):
        if not _is_finite_number(record[field]) or float(record[field]) < 0.0:
            errors.append(f"{label}.{field}: expected a finite nonnegative number")
            numeric_fields_valid = False
    max_abs = float(record["max_abs"]) if numeric_fields_valid else math.nan
    max_rel = float(record["max_rel"]) if numeric_fields_valid else math.nan
    if expect_exact:
        passed = bool(
            numeric_fields_valid
            and record["exact"] is True
            and record["allclose"] is True
            and record["finite"] is True
            and record["shape_equal"] is True
            and record["dtype_equal"] is True
            and max_abs == 0.0
            and max_rel == 0.0
        )
    else:
        passed = bool(
            numeric_fields_valid
            and record["exact"] is False
            and record["allclose"] is False
            and record["finite"] is True
            and record["shape_equal"] is True
            and record["dtype_equal"] is True
            and max_abs > 0.0
            and max_rel > 0.0
        )
    if not passed:
        expectation = "exact equality" if expect_exact else "a real finite delta"
        errors.append(f"{label}: primitive comparison facts do not prove {expectation}")
    return passed


def _jit_delta_contract(
    record: Any,
    *,
    label: str,
    errors: list[str],
    expected_phase: str | None = None,
) -> bool:
    if not _exact_keys(
        record,
        JIT_DELTA_FIELDS,
        label=label,
        errors=errors,
    ):
        return False
    phase = record["phase"]
    if not isinstance(phase, str) or not phase:
        errors.append(f"{label}.phase: expected a nonempty string")
    elif expected_phase is not None and phase != expected_phase:
        errors.append(f"{label}.phase: phase mismatch")
    delta_fields = (
        "new_imports",
        "new_shared_objects",
        "cache_changes",
        "candidate_artifact_changes",
    )
    lists_are_raw = all(isinstance(record[field], list) for field in delta_fields)
    if not lists_are_raw:
        errors.append(f"{label}: raw JIT/cache delta fields must be lists")
    derived_clean = bool(
        lists_are_raw and all(not record[field] for field in delta_fields)
    )
    if not isinstance(record["clean"], bool) or record["clean"] is not derived_clean:
        errors.append(f"{label}.clean: does not match raw deltas")
    if not derived_clean:
        errors.append(f"{label}: capture or timing changed import/JIT/cache state")
    return derived_clean


def _graph_record_contract(
    record: Any,
    *,
    label: str,
    errors: list[str],
) -> bool:
    fields = {
        "node_count",
        "nodes",
        "node_type_counts",
        "kernel_identities",
        "forbidden_nodes",
    }
    if not _exact_keys(record, fields, label=label, errors=errors):
        return False
    nodes = record["nodes"]
    if not isinstance(nodes, list) or not nodes:
        errors.append(f"{label}.nodes: expected a nonempty raw node list")
        return False
    valid_nodes: list[dict[str, Any]] = []
    for index, node in enumerate(nodes):
        node_label = f"{label}.nodes[{index}]"
        if not _is_mapping(node):
            errors.append(f"{node_label}: expected an object")
            continue
        node_type = node.get("type")
        kernel_node = isinstance(node_type, str) and "KERNEL" in node_type
        expected_fields = (
            {
                "index",
                "type",
                "kernel",
                "grid",
                "block",
                "shared_memory_bytes",
            }
            if kernel_node
            else {"index", "type"}
        )
        if not _exact_keys(
            node,
            expected_fields,
            label=node_label,
            errors=errors,
        ):
            continue
        if node["index"] != index:
            errors.append(f"{node_label}.index: sequence mismatch")
        if not isinstance(node_type, str) or not node_type:
            errors.append(f"{node_label}.type: expected a nonempty string")
        if kernel_node:
            if not isinstance(node["kernel"], str) or not node["kernel"]:
                errors.append(f"{node_label}.kernel: identity missing")
            for dimension in ("grid", "block"):
                value = node[dimension]
                if not (
                    isinstance(value, list)
                    and len(value) == 3
                    and all(_is_int(item, minimum=1) for item in value)
                ):
                    errors.append(f"{node_label}.{dimension}: invalid launch dimensions")
            if not _is_int(node["shared_memory_bytes"], minimum=0):
                errors.append(f"{node_label}.shared_memory_bytes: invalid")
        valid_nodes.append(node)

    recomputed_count = len(nodes)
    recomputed_types = graph_node_type_counts(valid_nodes)
    recomputed_kernels = graph_kernel_identities(valid_nodes)
    recomputed_forbidden = graph_forbidden_nodes(valid_nodes)
    if record["node_count"] != recomputed_count:
        errors.append(f"{label}.node_count: does not match raw nodes")
    if record["node_type_counts"] != recomputed_types:
        errors.append(f"{label}.node_type_counts: does not match raw nodes")
    if record["kernel_identities"] != recomputed_kernels:
        errors.append(f"{label}.kernel_identities: does not match raw nodes")
    if record["forbidden_nodes"] != recomputed_forbidden:
        errors.append(f"{label}.forbidden_nodes: does not match raw nodes")
    if recomputed_forbidden:
        errors.append(f"{label}: raw graph contains a forbidden node")
    if recomputed_count != 2 or recomputed_types != {
        "CU_GRAPH_NODE_TYPE_KERNEL": 2
    }:
        errors.append(f"{label}: expected exactly quantization plus one GEMM kernel")
    if sum(_is_compiled_nk_kernel(name) for name in recomputed_kernels) != 1:
        errors.append(f"{label}: expected exactly one fixed-N/K GEMM")
    if any(_is_dynamic_nk_kernel(name) for name in recomputed_kernels):
        errors.append(f"{label}: dynamic-N/K GEMM is still present")
    return not any(error.startswith(label) for error in errors)


def _tensor_meta_contract(
    record: Any,
    *,
    label: str,
    shape: list[int],
    stride: list[int],
    dtype: str,
    contiguous: bool,
    errors: list[str],
) -> int | None:
    fields = {"shape", "stride", "dtype", "device", "data_ptr", "contiguous"}
    if not _exact_keys(record, fields, label=label, errors=errors):
        return None
    expected = {
        "shape": shape,
        "stride": stride,
        "dtype": dtype,
        "device": "cuda:0",
        "contiguous": contiguous,
    }
    for field, value in expected.items():
        if record[field] != value:
            errors.append(f"{label}.{field}: packed ABI mismatch")
    pointer = record["data_ptr"]
    if not _is_int(pointer, minimum=1):
        errors.append(f"{label}.data_ptr: invalid device pointer")
        return None
    return pointer


def _expected_environment_values(
    task_cache_root: Path,
) -> dict[str, str | None]:
    root = task_cache_root.resolve()
    return {
        "DG_JIT_CACHE_DIR": str(root / "deepgemm"),
        "SGLANG_DG_CACHE_DIR": str(root / "deepgemm"),
        "TRITON_CACHE_DIR": str(root / "triton"),
        "TORCH_EXTENSIONS_DIR": str(root / "torch_extensions"),
        "SGLANG_ENABLE_JIT_DEEPGEMM": "1",
        "SGLANG_JIT_DEEPGEMM_PRECOMPILE": "0",
        "SGLANG_GLM52_OPT": "0",
        "SGLANG_OPT_GLM52_ATTN_O_DECODE_DIRECT_NK": "0",
        "SGLANG_GLM52_ENV_FILE": str((HERE / "empty_glm52.env").resolve()),
        "CUDA_HOME": "/usr/local/cuda",
        "CUDA_PATH": None,
        "DG_JIT_CPP_STANDARD": "20",
        "DG_JIT_DEBUG": "0",
        "DG_JIT_PTXAS_VERBOSE": "0",
        "DG_JIT_PTXAS_CHECK": "0",
        "DG_JIT_WITH_LINEINFO": "0",
        "DG_JIT_USE_NVRTC": "0",
        "SGL_DG_USE_NVRTC": "0",
        "DG_JIT_NVCC_COMPILER": "/usr/local/cuda/bin/nvcc",
        "DG_JIT_DUMP_ASM": "0",
        "DG_JIT_DUMP_PTX": "0",
        "DG_JIT_DUMP_SASS": "0",
        "DG_JIT_PRINT_COMPILER_COMMAND": "0",
    }


def _compiler_contract(record: Any, errors: list[str]) -> bool:
    start = len(errors)
    fields = {
        "cuda_home_raw",
        "cuda_home_resolved",
        "nvcc_raw",
        "nvcc",
        "nvcc_version",
    }
    if not _exact_keys(record, fields, label="compiler", errors=errors):
        return False
    if record["cuda_home_raw"] != str(EXPECTED_CUDA_HOME):
        errors.append("compiler.cuda_home_raw mismatch")
    if record["cuda_home_resolved"] != str(EXPECTED_CUDA_HOME_RESOLVED):
        errors.append("compiler.cuda_home_resolved mismatch")
    if record["nvcc_raw"] != str(EXPECTED_NVCC):
        errors.append("compiler.nvcc_raw mismatch")
    _validate_file_record(
        record["nvcc"],
        expected_path=EXPECTED_NVCC,
        label="compiler.nvcc",
        errors=errors,
        expected_sha256=EXPECTED_NVCC_SHA256,
    )
    if (
        not isinstance(record["nvcc_version"], str)
        or "release 13.2, V13.2.78" not in record["nvcc_version"]
    ):
        errors.append("compiler.nvcc_version mismatch")
    try:
        resolved_cuda_home = EXPECTED_CUDA_HOME.resolve(strict=True)
    except (FileNotFoundError, OSError) as exc:
        errors.append(f"compiler CUDA_HOME cannot resolve: {exc}")
    else:
        if resolved_cuda_home != EXPECTED_CUDA_HOME_RESOLVED:
            errors.append("compiler current CUDA_HOME target changed")
    return len(errors) == start


def _prewarm_contract(
    prewarm: Any,
    *,
    task_cache_root: Path,
    errors: list[str],
) -> bool:
    start = len(errors)
    fields = {
        "initial_cache_files",
        "buckets",
        "final_cache_files",
        "post_audit_cache_files",
    }
    if not _exact_keys(prewarm, fields, label="prewarm", errors=errors):
        return False
    if prewarm["initial_cache_files"] != {}:
        errors.append("prewarm.initial_cache_files: bundle cache was not empty")

    buckets = prewarm["buckets"]
    if _exact_keys(buckets, {"16", "32"}, label="prewarm.buckets", errors=errors):
        record_fields = {
            "armed_count",
            "direct_hit_count",
            "compiled_nk_hit_count",
            "postquant_fallback_hit_count",
            "runner_restored",
            "output",
        }
        expected_counts = {
            "armed_count": 1,
            "direct_hit_count": 1,
            "compiled_nk_hit_count": 1,
            "postquant_fallback_hit_count": 0,
        }
        for m in ("16", "32"):
            record = buckets[m]
            if not _exact_keys(
                record,
                record_fields,
                label=f"prewarm.buckets.{m}",
                errors=errors,
            ):
                continue
            for key, expected in expected_counts.items():
                if record[key] != expected:
                    errors.append(
                        f"prewarm.buckets.{m}.{key}: expected {expected}"
                    )
            if record["runner_restored"] is not True:
                errors.append(f"prewarm.buckets.{m}: runner was not restored")
            _comparison_contract(
                record["output"],
                label=f"prewarm.buckets.{m}.output",
                errors=errors,
                expect_exact=True,
            )

    records = prewarm["final_cache_files"]
    if not isinstance(records, dict) or not records:
        errors.append("prewarm.final_cache_files: missing full cache-tree records")
        records = {}
    root = task_cache_root.resolve()
    current = {
        str(path.relative_to(root)): path
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }
    for relative, path in current.items():
        if path.is_symlink():
            errors.append(
                f"prewarm.final_cache_files.{relative}: symlink is forbidden"
            )
        try:
            path.resolve(strict=True).relative_to(root)
        except (FileNotFoundError, OSError, ValueError):
            errors.append(
                f"prewarm.final_cache_files.{relative}: path escapes cache root"
            )
    if set(records) != set(current):
        errors.append(
            "prewarm.final_cache_files: current cache tree differs from frozen tree"
        )
    for relative, record in records.items():
        if (
            not isinstance(relative, str)
            or not relative
            or Path(relative).is_absolute()
            or ".." in Path(relative).parts
        ):
            errors.append(f"prewarm.final_cache_files: unsafe path {relative!r}")
            continue
        expected = current.get(relative, root / relative)
        _validate_file_record(
            record,
            expected_path=expected,
            label=f"prewarm.final_cache_files.{relative}",
            errors=errors,
        )
    if prewarm["post_audit_cache_files"] != records:
        errors.append(
            "prewarm.post_audit_cache_files: runtime audit mutated frozen cache"
        )
    return len(errors) == start


def _route_contract(
    route: dict[str, Any],
    *,
    installed_deep_gemm_root: Path | None = None,
    expected_python_executable: Path = EXPECTED_PYTHON_EXECUTABLE,
    expected_deep_gemm_raw_root: Path = EXPECTED_DEEP_GEMM_RAW_ROOT,
    task_cache_root: Path = TASK_CACHE_ROOT,
    expected_so_sha256: str = EXPECTED_DEEP_GEMM_SO_SHA256,
) -> dict[str, Any]:
    errors: list[str] = []
    top_level_fields = {
        "schema",
        "policy",
        "repositories",
        "scheduler_lock",
        "environment",
        "imports",
        "device",
        "compiler",
        "build",
        "prewarmed_compiled_nk_buckets",
        "prewarm",
        "provenance",
        "buckets",
        "pass",
    }
    if not _exact_keys(
        route,
        top_level_fields,
        label="runtime_contract",
        errors=errors,
    ):
        return {"pass": False, "errors": errors}
    if route["schema"] != RUNTIME_SCHEMA:
        errors.append("runtime contract schema mismatch")
    if route["policy"] != "graph_only":
        errors.append("runtime contract is not the graph-only policy")
    _compiler_contract(route["compiler"], errors)

    environment = route["environment"]
    expected_environment = _expected_environment_values(task_cache_root)
    environment_fields = {"CUDA_VISIBLE_DEVICES", *expected_environment}
    if _exact_keys(
        environment,
        environment_fields,
        label="environment",
        errors=errors,
    ):
        visible = environment["CUDA_VISIBLE_DEVICES"]
        if not isinstance(visible, str) or not re.fullmatch(r"[0-3]", visible):
            errors.append("environment.CUDA_VISIBLE_DEVICES must select one GPU 0-3")
        for key, expected in expected_environment.items():
            if environment[key] != expected:
                errors.append(f"environment.{key}: exact value mismatch")
        for key in (
            "DG_JIT_CACHE_DIR",
            "SGLANG_DG_CACHE_DIR",
            "TRITON_CACHE_DIR",
            "TORCH_EXTENSIONS_DIR",
        ):
            cache_path = Path(expected_environment[key])
            if not cache_path.is_dir():
                errors.append(f"environment.{key}: cache directory is missing")
            else:
                try:
                    cache_path.resolve().relative_to(task_cache_root.resolve())
                except ValueError:
                    errors.append(f"environment.{key}: cache escapes task root")
        empty_env = Path(expected_environment["SGLANG_GLM52_ENV_FILE"])
        policy_lines = (
            empty_env.read_text().splitlines() if empty_env.is_file() else []
        )
        if not empty_env.is_file() or any(
            line.strip() and not line.lstrip().startswith("#")
            for line in policy_lines
        ):
            errors.append("environment.SGLANG_GLM52_ENV_FILE is not the empty policy file")
    else:
        visible = None

    build = route["build"]
    build_fields = {
        "enable_jit_deepgemm",
        "blackwell",
        "packed_ue8m0",
        "compiled_dims_supported",
    }
    if _exact_keys(build, build_fields, label="build", errors=errors):
        for field in sorted(build_fields):
            if build[field] is not True:
                errors.append(f"build.{field}: required capability is not enabled")
    if route["prewarmed_compiled_nk_buckets"] != [16, 32]:
        errors.append("prewarmed compiled-N/K bucket set is not exactly M16/M32")
    _prewarm_contract(
        route["prewarm"],
        task_cache_root=task_cache_root,
        errors=errors,
    )

    device = route["device"]
    device_fields = {
        "logical_index",
        "physical_index",
        "uuid",
        "name",
        "driver_version",
        "sm_clock_mhz",
        "memory_clock_mhz",
        "pstate",
        "compute_capability",
        "multi_processor_count",
        "total_memory_bytes",
        "torch_version",
        "cuda_runtime_version",
        "cuda_visible_devices",
    }
    if _exact_keys(device, device_fields, label="device", errors=errors):
        if device["logical_index"] != 0:
            errors.append("device.logical_index is not CUDA logical device 0")
        expected_physical = int(visible) if isinstance(visible, str) and visible.isdigit() else None
        if device["physical_index"] != expected_physical:
            errors.append("device.physical_index does not match visible GPU")
        if (
            not isinstance(device["uuid"], str)
            or not re.fullmatch(r"GPU-[0-9a-fA-F-]+", device["uuid"])
        ):
            errors.append("device.uuid is invalid")
        if device["name"] != "NVIDIA B200":
            errors.append("device.name is not the exact NVIDIA B200 target")
        if device["compute_capability"] != [10, 0]:
            errors.append("device.compute_capability is not SM100")
        if device["multi_processor_count"] != 148:
            errors.append("device.multi_processor_count is not the B200 target")
        if device["total_memory_bytes"] != 191490555904:
            errors.append("device.total_memory_bytes is not the B200 target")
        for field in ("sm_clock_mhz", "memory_clock_mhz"):
            if not _is_int(device[field], minimum=1):
                errors.append(f"device.{field}: invalid")
        for field in (
            "driver_version",
            "pstate",
            "torch_version",
            "cuda_runtime_version",
        ):
            if not isinstance(device[field], str) or not device[field]:
                errors.append(f"device.{field}: missing")
        if device["cuda_visible_devices"] != visible:
            errors.append("device.cuda_visible_devices differs from environment")

    scheduler = route["scheduler_lock"]
    scheduler_fields = {
        "wrapper",
        "visible_gpu",
        "expected_lock",
        "inherited_lock_fds",
        "independent_probe_blocked",
        "pass",
    }
    if _exact_keys(
        scheduler,
        scheduler_fields,
        label="scheduler_lock",
        errors=errors,
    ):
        expected_lock = (
            str((GPU_LOCK_ROOT / f"gpu{visible}.lock").resolve())
            if isinstance(visible, str) and visible.isdigit()
            else None
        )
        inherited = scheduler["inherited_lock_fds"]
        inherited_valid = bool(
            isinstance(inherited, list)
            and inherited
            and all(_is_int(fd, minimum=3) for fd in inherited)
            and inherited == sorted(set(inherited))
        )
        derived_scheduler_pass = bool(
            scheduler["wrapper"] == str(SCHEDULER_WRAPPER)
            and scheduler["visible_gpu"] == visible
            and scheduler["expected_lock"] == expected_lock
            and inherited_valid
            and scheduler["independent_probe_blocked"] is True
        )
        if not inherited_valid:
            errors.append("scheduler_lock.inherited_lock_fds is not valid raw proof")
        if scheduler["expected_lock"] != expected_lock:
            errors.append("scheduler_lock.expected_lock does not match visible GPU")
        if scheduler["visible_gpu"] != visible:
            errors.append("scheduler_lock.visible_gpu differs from environment")
        if scheduler["wrapper"] != str(SCHEDULER_WRAPPER):
            errors.append("scheduler_lock.wrapper mismatch")
        if scheduler["independent_probe_blocked"] is not True:
            errors.append("scheduler_lock independent flock probe was not blocked")
        if scheduler["pass"] is not derived_scheduler_pass:
            errors.append("scheduler_lock.pass does not match primitive facts")
        if not derived_scheduler_pass:
            errors.append("runtime contract does not prove the scheduler lock")

    imports = route["imports"]
    if not _is_mapping(imports):
        errors.append("imports: expected an object")
        imports = {}
    python_record = imports.get("python_executable", {})
    if not _exact_keys(
        python_record,
        {"raw", "resolved"},
        label="imports.python_executable",
        errors=errors,
    ):
        python_record = {}
    try:
        expected_python_resolved = str(
            expected_python_executable.resolve(strict=True)
        )
    except (FileNotFoundError, OSError) as exc:
        errors.append(f"canonical Python cannot be resolved: {exc}")
        expected_python_resolved = ""
    if (
        python_record.get("raw") != str(expected_python_executable.absolute())
        or python_record.get("resolved") != expected_python_resolved
    ):
        errors.append("imports.python_executable is not the canonical interpreter")
    if installed_deep_gemm_root is None:
        try:
            installed_deep_gemm_root = _installed_deep_gemm_root()
        except (importlib.metadata.PackageNotFoundError, OSError, ValueError) as exc:
            errors.append(f"cannot resolve installed sgl-deep-gemm: {exc}")
            installed_deep_gemm_root = Path("/")
    _validate_deep_gemm_provenance(
        route["provenance"],
        imports,
        environment if _is_mapping(environment) else {},
        installed_deep_gemm_root=installed_deep_gemm_root,
        expected_raw_import_root=expected_deep_gemm_raw_root,
        task_cache_root=task_cache_root,
        expected_so_sha256=expected_so_sha256,
        errors=errors,
    )
    if _is_mapping(imports):
        for name in ("torch", "sglang"):
            path = imports.get(name)
            if (
                not isinstance(path, str)
                or not Path(path).is_absolute()
                or not Path(path).resolve().is_file()
            ):
                errors.append(f"imports.{name}: import file is not current/readable")

    buckets = route["buckets"]
    if not _exact_keys(
        buckets,
        {"16", "32"},
        label="buckets",
        errors=errors,
    ):
        buckets = {}
    for m_string, m in (("16", 16), ("32", 32)):
        bucket_start = len(errors)
        bucket = buckets.get(m_string, {})
        bucket_fields = {
            "shape",
            "packed_tensors",
            "shared_tensor_identity",
            "resting_runner_is_exact_stock",
            "eager",
            "graph_capture",
            "pass",
        }
        if not _exact_keys(
            bucket,
            bucket_fields,
            label=f"M{m}",
            errors=errors,
        ):
            continue
        if bucket["shape"] != {"m": m, "n": 6144, "k": 16384}:
            errors.append(f"M{m}.shape: exact production shape mismatch")
        packed = bucket["packed_tensors"]
        pointers: list[int | None] = []
        if _exact_keys(
            packed,
            {"input_bf16", "weight_fp8", "weight_scale"},
            label=f"M{m}.packed_tensors",
            errors=errors,
        ):
            pointers = [
                _tensor_meta_contract(
                    packed["input_bf16"],
                    label=f"M{m}.packed_tensors.input_bf16",
                    shape=[m, 16384],
                    stride=[16384, 1],
                    dtype="torch.bfloat16",
                    contiguous=True,
                    errors=errors,
                ),
                _tensor_meta_contract(
                    packed["weight_fp8"],
                    label=f"M{m}.packed_tensors.weight_fp8",
                    shape=[6144, 16384],
                    stride=[16384, 1],
                    dtype="torch.float8_e4m3fn",
                    contiguous=True,
                    errors=errors,
                ),
                _tensor_meta_contract(
                    packed["weight_scale"],
                    label=f"M{m}.packed_tensors.weight_scale",
                    shape=[6144, 32],
                    stride=[1, 6144],
                    dtype="torch.int32",
                    contiguous=False,
                    errors=errors,
                ),
            ]
            if None in pointers or len(set(pointers)) != 3:
                errors.append(f"M{m}.packed_tensors: pointers are not distinct")
        if bucket["shared_tensor_identity"] is not True:
            errors.append(f"M{m}: stock/candidate tensors are not shared exactly")
        if bucket["resting_runner_is_exact_stock"] is not True:
            errors.append(f"M{m}: resting runner is not exact stock")

        eager = bucket["eager"]
        eager_fields = {
            "direct_hit_count",
            "compiled_nk_hit_count",
            "postquant_fallback_hit_count",
            "stock_apply_call_count",
            "candidate_apply_call_count",
            "stock_callable_identity",
            "output",
            "post_capture_counts",
            "post_capture_stock_apply_call_count",
            "post_capture_candidate_apply_call_count",
            "post_capture_output",
        }
        if _exact_keys(
            eager,
            eager_fields,
            label=f"M{m}.eager",
            errors=errors,
        ):
            for key in (
                "direct_hit_count",
                "compiled_nk_hit_count",
                "postquant_fallback_hit_count",
            ):
                if eager[key] != 0:
                    errors.append(f"M{m}.eager.{key}: candidate path was reached")
            if (
                eager["stock_apply_call_count"] != 1
                or eager["candidate_apply_call_count"] != 1
            ):
                errors.append(f"M{m}.eager: observed apply call counts mismatch")
            if eager["stock_callable_identity"] is not True:
                errors.append(f"M{m}.eager: callable is not exact stock")
            _comparison_contract(
                eager["output"],
                label=f"M{m}.eager.output",
                errors=errors,
                expect_exact=True,
            )
            post_counts = eager["post_capture_counts"]
            count_fields = {
                "direct_hit_count",
                "compiled_nk_hit_count",
                "postquant_fallback_hit_count",
            }
            if _exact_keys(
                post_counts,
                count_fields,
                label=f"M{m}.eager.post_capture_counts",
                errors=errors,
            ) and any(post_counts[key] != 0 for key in count_fields):
                errors.append(f"M{m}.eager: post-capture candidate path was reached")
            if (
                eager["post_capture_stock_apply_call_count"] != 0
                or eager["post_capture_candidate_apply_call_count"] != 1
            ):
                errors.append(
                    f"M{m}.eager: post-capture observed apply counts mismatch"
                )
            _comparison_contract(
                eager["post_capture_output"],
                label=f"M{m}.eager.post_capture_output",
                errors=errors,
                expect_exact=True,
            )

        graph = bucket["graph_capture"]
        graph_fields = {
            "direct_hit_count",
            "compiled_nk_hit_count",
            "postquant_fallback_hit_count",
            "stock_fallback_hit_count",
            "armed_count",
            "armed_callable_identity",
            "runner_restored",
            "jit_state",
            "graph",
            "stream_id",
            "default_stream_id",
            "non_default_stream",
            "input_data_ptr",
            "output_data_ptr",
            "replay",
        }
        if _exact_keys(
            graph,
            graph_fields,
            label=f"M{m}.graph_capture",
            errors=errors,
        ):
            expected_counts = {
                "direct_hit_count": 1,
                "compiled_nk_hit_count": 1,
                "postquant_fallback_hit_count": 0,
                "stock_fallback_hit_count": 0,
                "armed_count": 1,
            }
            for key, expected in expected_counts.items():
                if graph[key] != expected:
                    errors.append(f"M{m}.graph_capture.{key}: expected {expected}")
            if graph["armed_callable_identity"] is not True:
                errors.append(f"M{m}.graph_capture: exact callable was not armed")
            if graph["runner_restored"] is not True:
                errors.append(f"M{m}.graph_capture: stock runner was not restored")
            _jit_delta_contract(
                graph["jit_state"],
                label=f"M{m}.graph_capture.jit_state",
                errors=errors,
                expected_phase=f"M{m}:graph_capture",
            )
            _graph_record_contract(
                graph["graph"],
                label=f"M{m}.graph_capture.graph",
                errors=errors,
            )
            stream_id = graph["stream_id"]
            default_stream_id = graph["default_stream_id"]
            valid_stream_ids = bool(
                _is_int(stream_id, minimum=1)
                and _is_int(default_stream_id, minimum=0)
            )
            derived_non_default = valid_stream_ids and stream_id != default_stream_id
            if graph["non_default_stream"] is not derived_non_default:
                errors.append(
                    f"M{m}.graph_capture.non_default_stream: does not match stream IDs"
                )
            if not derived_non_default:
                errors.append(f"M{m}.graph_capture: capture stream is default/invalid")
            for field in ("input_data_ptr", "output_data_ptr"):
                if not _is_int(graph[field], minimum=1):
                    errors.append(f"M{m}.graph_capture.{field}: invalid")
            if graph["input_data_ptr"] == graph["output_data_ptr"]:
                errors.append(f"M{m}.graph_capture: input/output pointers alias")

            replay = graph["replay"]
            replay_fields = {
                "poison_visible_before_original",
                "original_output",
                "input_mutation_changed_oracle",
                "input_mutation_oracle",
                "poison_visible_before_mutated",
                "mutated_output",
                "poison_visible_before_restored",
                "restored_output",
                "allocation",
            }
            if _exact_keys(
                replay,
                replay_fields,
                label=f"M{m}.graph_capture.replay",
                errors=errors,
            ):
                for key in (
                    "poison_visible_before_original",
                    "poison_visible_before_mutated",
                    "poison_visible_before_restored",
                ):
                    if replay[key] is not True:
                        errors.append(f"M{m}.graph_capture.replay.{key}: missing")
                for key in ("original_output", "mutated_output", "restored_output"):
                    _comparison_contract(
                        replay[key],
                        label=f"M{m}.graph_capture.replay.{key}",
                        errors=errors,
                        expect_exact=True,
                    )
                mutation_proven = _comparison_contract(
                    replay["input_mutation_oracle"],
                    label=f"M{m}.graph_capture.replay.input_mutation_oracle",
                    errors=errors,
                    expect_exact=False,
                )
                if replay["input_mutation_changed_oracle"] is not mutation_proven:
                    errors.append(
                        f"M{m}.graph_capture.replay.input_mutation_changed_oracle: "
                        "does not match primitive comparison"
                    )
                allocation = replay["allocation"]
                if _exact_keys(
                    allocation,
                    {"baseline_bytes", "live_delta_bytes", "peak_delta_bytes"},
                    label=f"M{m}.graph_capture.replay.allocation",
                    errors=errors,
                ):
                    if not _is_int(allocation["baseline_bytes"], minimum=0):
                        errors.append(
                            f"M{m}.graph_capture.replay.allocation: invalid baseline"
                        )
                    if allocation["live_delta_bytes"] != 0:
                        errors.append(
                            f"M{m}.graph_capture.replay: live allocation changed"
                        )
                    if allocation["peak_delta_bytes"] != 0:
                        errors.append(
                            f"M{m}.graph_capture.replay: peak allocation changed"
                        )

        derived_bucket_pass = len(errors) == bucket_start
        if bucket["pass"] is not derived_bucket_pass:
            errors.append(f"M{m}.pass does not match primitive bucket evidence")
        if not derived_bucket_pass:
            errors.append(f"M{m}: runtime bucket contract failed")

    derived_route_pass = not errors
    if route["pass"] is not derived_route_pass:
        errors.append("runtime contract pass flag does not match primitive evidence")
    if not derived_route_pass:
        errors.append("runtime contract failed")
    return {"pass": not errors, "errors": errors}


def _cache_checks_contract(
    bundle: Path,
    route: dict[str, Any],
) -> dict[str, Any]:
    errors: list[str] = []
    if not isinstance(route, dict):
        return {
            "pass": False,
            "errors": ["runtime contract is not an object"],
        }
    path = bundle / "cache_checks.jsonl"
    try:
        raw_lines = [
            line for line in path.read_text().splitlines() if line.strip()
        ]
    except OSError as exc:
        return {"pass": False, "errors": [f"cache checks cannot be read: {exc}"]}
    records: list[dict[str, Any]] = []
    for index, line in enumerate(raw_lines):
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            errors.append(f"cache check {index}: invalid JSON: {exc}")
            continue
        if not isinstance(record, dict):
            errors.append(f"cache check {index}: expected object")
            continue
        records.append(record)
    labels = [record.get("label") for record in records]
    if labels != CACHE_CHECK_LABELS:
        errors.append("cache check labels/order are not exact")

    frozen = route.get("prewarm", {}).get("final_cache_files", {})
    if not isinstance(frozen, dict):
        errors.append("runtime frozen cache inventory is malformed")
        frozen = {}
    normalized = {
        relative: {
            "size_bytes": record.get("size_bytes"),
            "sha256": record.get("sha256"),
        }
        for relative, record in sorted(frozen.items())
        if isinstance(record, dict)
    }
    expected_tree_sha = hashlib.sha256(
        json.dumps(
            normalized,
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()
    expected_bundle = str(bundle.resolve())
    expected_cache_root = str((bundle / "cache").resolve())
    fields = {
        "schema",
        "label",
        "bundle",
        "cache_root",
        "file_count",
        "tree_sha256",
        "pass",
        "errors",
    }
    for index, record in enumerate(records):
        label = f"cache_checks[{index}]"
        if not _exact_keys(record, fields, label=label, errors=errors):
            continue
        if record["schema"] != CACHE_CHECK_SCHEMA:
            errors.append(f"{label}: schema mismatch")
        if record["bundle"] != expected_bundle:
            errors.append(f"{label}: bundle path mismatch")
        if record["cache_root"] != expected_cache_root:
            errors.append(f"{label}: cache root mismatch")
        if record["file_count"] != len(frozen):
            errors.append(f"{label}: file count mismatch")
        if record["tree_sha256"] != expected_tree_sha:
            errors.append(f"{label}: tree SHA-256 mismatch")
        if record["pass"] is not True or record["errors"] != []:
            errors.append(f"{label}: cache verification did not pass")
    return {"pass": not errors, "errors": errors}


def _manifest_contract(
    bundle: Path,
    manifest: dict[str, Any],
    route: dict[str, Any],
    results: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    errors: list[str] = []
    manifest_fields = {
        "schema",
        "generated_utc",
        "bundle",
        "pid",
        "files",
        "results",
        "repositories",
        "device",
        "scheduler_lock",
        "provenance",
    }
    if not _exact_keys(
        manifest,
        manifest_fields,
        label="manifest",
        errors=errors,
    ):
        return {"pass": False, "errors": errors}
    if manifest["schema"] != MANIFEST_SCHEMA:
        errors.append("manifest schema mismatch")
    if (
        not isinstance(manifest["bundle"], str)
        or Path(manifest["bundle"]).resolve() != bundle.resolve()
    ):
        errors.append("manifest bundle path mismatch")
    if not _is_int(manifest["pid"], minimum=1):
        errors.append("manifest PID is invalid")
    if (
        not isinstance(manifest["generated_utc"], str)
        or re.fullmatch(
            r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z",
            manifest["generated_utc"],
        )
        is None
    ):
        errors.append("manifest generation timestamp is invalid")
    file_records = manifest.get("files", {})
    if set(file_records) != REQUIRED_EVIDENCE_FILES:
        errors.append("manifest does not contain the exact required evidence-file set")
    for relative in sorted(REQUIRED_EVIDENCE_FILES):
        path = bundle / relative
        record = file_records.get(relative, {})
        if not path.is_file():
            errors.append(f"manifest file is missing: {relative}")
            continue
        if record.get("sha256") != _sha256(path):
            errors.append(f"manifest hash mismatch: {relative}")
        if record.get("size_bytes") != path.stat().st_size:
            errors.append(f"manifest size mismatch: {relative}")

    raw_results = {
        path.name
        for path in bundle.glob("*.json")
        if path.name.startswith(("leaf_", "apply_"))
    }
    expected_raw = {spec["filename"] for spec in EXPECTED_RESULTS.values()}
    if raw_results != expected_raw:
        errors.append("bundle root does not contain exactly eight raw result files")
    audit_files = {
        f"audits/{path.name}" for path in (bundle / "audits").glob("*.json")
    }
    expected_audits = {f"audits/{name}.json" for name in EXPECTED_RESULTS}
    if audit_files != expected_audits:
        errors.append("bundle does not contain exactly eight audit files")

    result_records = manifest.get("results", {})
    if set(result_records) != set(EXPECTED_RESULTS):
        errors.append("manifest result mapping is not exact")
    for name, spec in EXPECTED_RESULTS.items():
        if name not in results:
            continue
        record = result_records.get(name, {})
        result = results[name]
        candidate = _artifact(result, "candidate")
        expected = {
            "result": spec["filename"],
            "audit": f"audits/{name}.json",
            "run_id": result["run"]["run_id"],
            "workload": spec["workload"],
            "execution_mode": spec["execution_mode"],
            "candidate_path": str(Path(candidate["path"]).resolve()),
            "candidate_sha256": candidate["sha256"],
        }
        if record != expected:
            errors.append(f"{name}: manifest result mapping mismatch")

    if manifest.get("repositories") != route.get("repositories"):
        errors.append("manifest repository state differs from runtime contract")
    if manifest.get("device") != {
        "uuid": route.get("device", {}).get("uuid"),
        "cuda_visible_devices": route.get("environment", {}).get(
            "CUDA_VISIBLE_DEVICES"
        ),
    }:
        errors.append("manifest device state differs from runtime contract")
    if manifest.get("scheduler_lock") != route.get("scheduler_lock"):
        errors.append("manifest scheduler-lock proof differs from runtime contract")
    if manifest.get("provenance") != route.get("provenance"):
        errors.append("manifest DeepGEMM provenance differs from runtime contract")
    return {"pass": not errors, "errors": errors}


def audit_bundle(bundle: Path) -> dict[str, Any]:
    route = json.loads((bundle / "runtime_contract.json").read_text())
    manifest_path = bundle / "manifest.json"
    manifest = (
        json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    )
    results: dict[str, dict[str, Any]] = {}
    summary_results: dict[str, Any] = {}
    errors: list[str] = []

    for name, spec in EXPECTED_RESULTS.items():
        path = bundle / spec["filename"]
        if not path.is_file():
            errors.append(f"{name}: missing {path.name}")
            continue
        result = json.loads(path.read_text())
        results[name] = result
        audit = audit_document(result, verify_files=True)
        stored_audit_contract = _stored_audit_contract(bundle, name, audit)
        if not stored_audit_contract["pass"]:
            errors.extend(stored_audit_contract["errors"])
        if result["workload"]["name"] != spec["workload"]:
            errors.append(f"{name}: workload mapping mismatch")
        if result["execution"]["mode"] != spec["execution_mode"]:
            errors.append(f"{name}: execution-mode mapping mismatch")
        if result["workload"]["params"] != {
            "m": spec["m"],
            "n": 6144,
            "k": 16384,
        }:
            errors.append(f"{name}: shape mapping mismatch")

        performance_contract = _series_performance_contract(result, spec)
        if not performance_contract["pass"]:
            errors.extend(
                f"{name}: {error}" for error in performance_contract["errors"]
            )

        require_v2_win = spec["role"] != "eager_stock_safety"
        v2_gate_ok = (
            bool(result["aggregate"]["performance_gate_passed"])
            if require_v2_win
            else True
        )
        if not v2_gate_ok:
            errors.append(f"{name}: V2 performance gate did not pass")

        if result["execution"]["mode"] == "cuda_graph":
            execution_contract = _graph_contract(
                result,
                expected_kernel_nodes=spec["expected_graph_kernel_nodes"],
            )
        else:
            execution_contract = _eager_profile_contract(
                result,
                require_identity_delta=spec["role"] == "leaf_mechanism",
            )
        if not execution_contract["pass"]:
            errors.append(f"{name}: kernel/node identity contract failed")

        implementation = result["implementations"]["candidate"]
        identity_control = bool(implementation.get("identity_control"))
        permitted_identity_delegation = bool(
            spec["role"] == "eager_stock_safety" and identity_control
        )
        clean_candidate = (
            implementation["fallback_count"] == 0
            and (
                implementation["reference_delegations"] == 0
                or permitted_identity_delegation
            )
            and not result["provenance"]["jit"]["capture_or_timing_detected"]
        )
        if spec["role"] == "eager_stock_safety" and not identity_control:
            clean_candidate = False
        if not clean_candidate:
            errors.append(f"{name}: candidate fallback/delegation/JIT contract failed")
        if not audit["valid"]:
            errors.append(f"{name}: serving-native V2 audit is invalid")

        summary_results[name] = {
            "path": str(path),
            "role": spec["role"],
            "workload": result["workload"]["name"],
            "execution_mode": result["execution"]["mode"],
            "run_id": result["run"]["run_id"],
            "audit": audit,
            "performance_contract": performance_contract,
            "v2_performance_gate_required": require_v2_win,
            "v2_performance_gate_passed": bool(
                result["aggregate"]["performance_gate_passed"]
            ),
            "candidate_fallback_count": implementation["fallback_count"],
            "candidate_reference_delegations": implementation[
                "reference_delegations"
            ],
            "jit_capture_or_timing_detected": result["provenance"]["jit"][
                "capture_or_timing_detected"
            ],
            "execution_contract": execution_contract,
        }

    complete = set(results) == set(EXPECTED_RESULTS)
    if not complete:
        errors.append("bundle does not contain the exact eight-result manifest")

    route_contract = _route_contract(
        route,
        task_cache_root=bundle / "cache",
    )
    if not route_contract["pass"]:
        errors.extend(f"route: {error}" for error in route_contract["errors"])

    cache_checks_contract = _cache_checks_contract(bundle, route)
    if not cache_checks_contract["pass"]:
        errors.extend(
            f"cache_checks: {error}"
            for error in cache_checks_contract["errors"]
        )

    repository_contract = (
        _repository_contract(route, results)
        if complete
        else {"pass": False, "errors": ["incomplete result set"]}
    )
    if not repository_contract["pass"]:
        errors.extend(
            f"repository: {error}" for error in repository_contract["errors"]
        )

    identity_contract = (
        _bundle_identity_contract(route, results)
        if complete
        else {"pass": False, "errors": ["incomplete result set"]}
    )
    if not identity_contract["pass"]:
        errors.extend(f"bundle: {error}" for error in identity_contract["errors"])

    manifest_contract = (
        _manifest_contract(bundle, manifest, route, results)
        if complete
        else {"pass": False, "errors": ["incomplete result set"]}
    )
    if not manifest_contract["pass"]:
        errors.extend(
            f"manifest: {error}" for error in manifest_contract["errors"]
        )

    local_pass = not errors
    return {
        "schema": SUMMARY_SCHEMA,
        "bundle": str(bundle),
        "policy": {
            "name": "graph_only",
            "promoted_buckets": sorted(PROMOTED_BUCKETS),
            "eager_safety_buckets": sorted(EAGER_SAFETY_BUCKETS),
            "fallback": "stock SGLang eager and all unsupported calls",
        },
        "runtime_contract": route,
        "results": summary_results,
        "contracts": {
            "route": route_contract,
            "cache_checks": cache_checks_contract,
            "repositories": repository_contract,
            "bundle_identity": identity_contract,
            "manifest": manifest_contract,
        },
        "aggregate": {
            "exact_manifest_complete": complete,
            "local_pass": local_pass,
            "errors": errors,
            "disposition": (
                "external-acceptance-candidate-graph-only"
                if local_pass
                else "no-replacement"
            ),
            "production_default": "off",
            "external_gate": "TP8/DP8/EP8 GLM-5.2 checkpoint server validation",
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    summary = audit_bundle(args.bundle.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary["aggregate"], sort_keys=True))
    return 0 if summary["aggregate"]["local_pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
