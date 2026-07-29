#!/usr/bin/env python3
"""GPU preflight for Task01 A1 before any performance samples."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
KERNEL_HARNESS_ROOT = HERE.parent
if str(KERNEL_HARNESS_ROOT) not in sys.path:
    sys.path.insert(0, str(KERNEL_HARNESS_ROOT))

from serving_native.audit_result import TASK01_CANDIDATE_CONFIGURATION
from serving_native.contract_v2 import (
    file_artifact,
    graph_forbidden_nodes,
    graph_kernel_identities,
    graph_node_type_counts,
    profile_cuda_callable,
)
from serving_native.runner import (
    Runtime,
    _candidate_artifacts,
    _candidate_result,
    _capture_one_graph,
    _compare,
    _correctness_snapshot,
    _graph_runtime_preflight,
    _load_candidate,
)
from serving_native.task01_ready import LANES, verify_ready
from serving_native.workloads import get_workload

DEEP_GEMM_TEMPLATE = "sm100_fp8_fp4_gemm_1d1d_impl<"
EXPECTED_KERNEL_CONFIGS = {
    "stock": {
        "compiled_dims": (0, 0, 0),
    },
    "candidate": {
        "compiled_dims": (0, 2624, 6144),
    },
}
EXPECTED_SOURCE_CONFIGURATION = {
    "major": ("cute::UMMA::Major::K", "cute::UMMA::Major::K"),
    "granularity": (128, 128, 128),
    "block": (32, 32, 128),
    "num_groups": 1,
    "swizzle": (128, 128, 64),
    "num_stages": 24,
    "threads": (128, 128),
    "num_multicast": 1,
    "is_multicast_on_a": False,
    "num_sms": 148,
    "swap_ab": False,
    "ensure_zero_padding": True,
    "gemm_type": "GemmType::Normal",
    "with_accumulation": False,
    "dtypes": (
        "cutlass::float_e4m3_t",
        "cutlass::float_e4m3_t",
        "cutlass::bfloat16_t",
    ),
    "epilogue": "epilogue::transform::EpilogueIdentity",
}
EXPECTED_LAUNCH = {
    "grid": [148, 1, 1],
    "block": [256, 1, 1],
    "shared_memory_bytes": 226092,
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _arguments_after_unique_marker(text: str, marker: str) -> list[str]:
    start = text.find(marker)
    if start < 0 or text.find(marker, start + 1) >= 0:
        raise RuntimeError("expected exactly one DeepGEMM 1d1d template")
    cursor = start + len(marker)
    depth = 1
    argument_start = cursor
    while cursor < len(text) and depth:
        token = text[cursor]
        if token == "<":
            depth += 1
        elif token == ">":
            depth -= 1
        cursor += 1
    if depth:
        raise RuntimeError("unterminated DeepGEMM 1d1d template")
    payload = text[argument_start : cursor - 1]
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


def _template_arguments(source: str) -> list[str]:
    return _arguments_after_unique_marker(source, DEEP_GEMM_TEMPLATE)


def _identity_compiled_dims(identity: str) -> tuple[int, int, int]:
    if "ELj0ELj0ELj0E" in identity:
        return (0, 0, 0)
    if "ELj0ELj2624ELj6144E" in identity:
        return (0, 2624, 6144)
    arguments = _arguments_after_unique_marker(identity, DEEP_GEMM_TEMPLATE)
    if len(arguments) != 29:
        raise RuntimeError(
            f"unexpected profiler DeepGEMM template arity: {len(arguments)}"
        )
    dimensions: list[int] = []
    for value in arguments[5:8]:
        match = re.fullmatch(r"([0-9]+)u?", value)
        if match is None:
            raise RuntimeError(f"profiler DeepGEMM dimension is not literal: {value}")
        dimensions.append(int(match.group(1)))
    return (dimensions[0], dimensions[1], dimensions[2])


def _canonical_target_identity(identity: str) -> dict[str, Any]:
    if "sm100_fp8_fp4_gemm_1d1d" not in identity:
        raise RuntimeError("target identity is not DeepGEMM 1d1d")
    return {
        "kernel_family": "sm100_fp8_fp4_gemm_1d1d",
        "compiled_dims": _identity_compiled_dims(identity),
    }


def _bool_literal(value: str) -> bool:
    if value in {"0", "false"}:
        return False
    if value in {"1", "true"}:
        return True
    raise RuntimeError(f"DeepGEMM boolean is not literal: {value}")


def _kernel_configuration(source: Path) -> dict[str, Any]:
    arguments = _template_arguments(source.read_text())
    if len(arguments) != 29:
        raise RuntimeError(f"unexpected DeepGEMM template arity: {len(arguments)}")
    try:
        major = tuple(arguments[0:2])
        granularity = tuple(int(value) for value in arguments[2:5])
        compiled_dims = tuple(int(value) for value in arguments[5:8])
        block = tuple(int(value) for value in arguments[8:11])
        num_groups = int(arguments[11])
        swizzle = tuple(int(value) for value in arguments[12:15])
        num_stages = int(arguments[15])
        threads = tuple(int(value) for value in arguments[16:18])
        num_multicast = int(arguments[18])
        num_sms = int(arguments[20])
    except ValueError as exc:
        raise RuntimeError("DeepGEMM configuration is not literal") from exc
    return {
        "major": major,
        "granularity": granularity,
        "compiled_dims": compiled_dims,
        "block": block,
        "num_groups": num_groups,
        "swizzle": swizzle,
        "num_stages": num_stages,
        "threads": threads,
        "num_multicast": num_multicast,
        "is_multicast_on_a": _bool_literal(arguments[19]),
        "num_sms": num_sms,
        "swap_ab": _bool_literal(arguments[21]),
        "ensure_zero_padding": _bool_literal(arguments[22]),
        "gemm_type": arguments[23],
        "with_accumulation": _bool_literal(arguments[24]),
        "dtypes": tuple(arguments[25:28]),
        "epilogue": arguments[28],
        "arguments": arguments,
    }


def _validate_nvdisasm(text: str) -> dict[str, Any]:
    markers = {
        "tcgen05_1cta": "EIATTR_TCGEN05_1CTA_USED" in text,
        "tcgen05_2cta": "EIATTR_TCGEN05_2CTA_USED" in text,
        "tmem_load": "UTMALDG" in text,
        "tma_store": "UTMASTG" in text,
        "tma_prefetch": "UTMACCTL.PF" in text,
    }
    if (
        not markers["tcgen05_1cta"]
        or markers["tcgen05_2cta"]
        or not markers["tmem_load"]
        or not markers["tma_store"]
        or not markers["tma_prefetch"]
    ):
        raise RuntimeError(
            f"DeepGEMM cubin failed 1-SM tcgen05/TMEM/TMA proof: {markers}"
        )
    return markers


def _file_record(path: Path) -> dict[str, Any]:
    resolved = path.resolve(strict=True)
    return {
        "path": str(resolved),
        "size_bytes": resolved.stat().st_size,
        "sha256": _sha256(resolved),
    }


def _deep_gemm_codegen(
    cache_root: Path,
    codegen_dir: Path,
) -> dict[str, Any]:
    deep_gemm_cache = cache_root.resolve(strict=True) / "deepgemm/cache"
    matches: dict[str, tuple[Path, dict[str, Any]]] = {}
    for source in sorted(
        deep_gemm_cache.glob("kernel.sm100_fp8_fp4_gemm_1d1d.*/kernel.cu")
    ):
        configuration = _kernel_configuration(source)
        role = next(
            (
                name
                for name, expected in EXPECTED_KERNEL_CONFIGS.items()
                if configuration["compiled_dims"] == expected["compiled_dims"]
            ),
            None,
        )
        if role is None:
            raise RuntimeError(
                f"unexpected Task01 DeepGEMM dimensions: "
                f"{configuration['compiled_dims']}"
            )
        if role in matches:
            raise RuntimeError(f"multiple Task01 kernels found for {role}")
        matches[role] = (source, configuration)
    if set(matches) != set(EXPECTED_KERNEL_CONFIGS):
        raise RuntimeError(f"Task01 cache kernel roles do not close: {sorted(matches)}")

    codegen_dir.mkdir(parents=True, exist_ok=False)
    records: dict[str, Any] = {}
    for role, expected in EXPECTED_KERNEL_CONFIGS.items():
        source, configuration = matches[role]
        expected_configuration = {
            **EXPECTED_SOURCE_CONFIGURATION,
            **expected,
        }
        for field, expected_value in expected_configuration.items():
            if configuration[field] != expected_value:
                raise RuntimeError(
                    f"{role} DeepGEMM {field} mismatch: "
                    f"{configuration[field]} != {expected_value}"
                )
        if configuration["num_multicast"] != 1:
            raise RuntimeError(f"{role} is not a one-SM DeepGEMM kernel")
        cubin = source.parent / "kernel.cubin"
        if not cubin.is_file():
            raise RuntimeError(f"{role} DeepGEMM cubin is missing")

        nvdisasm_path = codegen_dir / f"{role}.nvdisasm.txt"
        resource_path = codegen_dir / f"{role}.resource_usage.txt"
        nvdisasm = subprocess.check_output(
            ["/usr/local/cuda/bin/nvdisasm", str(cubin)],
            text=True,
        )
        resources = subprocess.check_output(
            [
                "/usr/local/cuda/bin/cuobjdump",
                "--dump-resource-usage",
                str(cubin),
            ],
            text=True,
            stderr=subprocess.STDOUT,
        )
        nvdisasm_path.write_text(nvdisasm)
        resource_path.write_text(resources)
        markers = _validate_nvdisasm(nvdisasm)
        cache_key = source.parent.name.rsplit(".", 1)[-1]
        if re.fullmatch(r"[0-9a-f]{32}", cache_key) is None:
            raise RuntimeError(f"{role} DeepGEMM cache key is invalid")
        records[role] = {
            "cache_key": cache_key,
            "configuration": {
                **configuration,
                "compiled_dims": list(configuration["compiled_dims"]),
                "block": list(configuration["block"]),
            },
            "source": _file_record(source),
            "cubin": _file_record(cubin),
            "nvdisasm": _file_record(nvdisasm_path),
            "resource_usage": _file_record(resource_path),
            "codegen_markers": markers,
        }
    return records


def _profile_names(profile: dict[str, Any]) -> list[str]:
    return [
        str(event["name"])
        for event in profile.get("events", [])
        if isinstance(event, dict)
        and isinstance(event.get("name"), str)
        and event["name"]
    ]


def _validate_substitution(
    reference: list[str],
    candidate: list[str],
    *,
    expected_count: int,
    target_index: int,
    label: str,
) -> tuple[str, str]:
    if len(reference) != expected_count or len(candidate) != expected_count:
        raise RuntimeError(
            f"{label} kernel count mismatch: "
            f"{len(reference)}, {len(candidate)}, expected {expected_count}"
        )
    changed = [
        index
        for index, (stock, replacement) in enumerate(zip(reference, candidate))
        if stock != replacement
    ]
    if changed != [target_index]:
        raise RuntimeError(
            f"{label} did not substitute only target {target_index}: {changed}"
        )
    if any(
        reference[index] != candidate[index]
        for index in range(expected_count)
        if index != target_index
    ):
        raise RuntimeError(f"{label} non-target kernel order drifted")
    stock_target = reference[target_index]
    candidate_target = candidate[target_index]
    if "sm100_fp8_fp4_gemm_1d1d" not in stock_target:
        raise RuntimeError(f"{label} stock target is not DeepGEMM 1d1d")
    if "sm100_fp8_fp4_gemm_1d1d" not in candidate_target:
        raise RuntimeError(f"{label} candidate target is not DeepGEMM 1d1d")
    stock_dimensions = _identity_compiled_dims(stock_target)
    candidate_dimensions = _identity_compiled_dims(candidate_target)
    if stock_dimensions != (0, 0, 0):
        raise RuntimeError(
            f"{label} stock target is not dynamic-M/N/K: {stock_dimensions}"
        )
    if candidate_dimensions != (0, 2624, 6144):
        raise RuntimeError(
            f"{label} candidate target is not compiled-N/K: {candidate_dimensions}"
        )
    return stock_target, candidate_target


def _validate_target_launch(
    nodes: list[dict[str, Any]],
    *,
    target_index: int,
    label: str,
) -> dict[str, Any]:
    kernel_nodes = [
        node for node in nodes if isinstance(node.get("kernel"), str) and node["kernel"]
    ]
    if not 0 <= target_index < len(kernel_nodes):
        raise RuntimeError(f"{label} target kernel index is out of range")
    target = kernel_nodes[target_index]
    actual = {
        field: target.get(field) for field in ("grid", "block", "shared_memory_bytes")
    }
    if actual != EXPECTED_LAUNCH:
        raise RuntimeError(
            f"{label} launch geometry drifted: {actual} != {EXPECTED_LAUNCH}"
        )
    return actual


def _tensor_metadata(value: Any, prefix: str = "output") -> list[dict[str, Any]]:
    import torch

    if hasattr(value, "observed"):
        return _tensor_metadata(value.observed, prefix)
    if torch.is_tensor(value):
        return [
            {
                "name": prefix,
                "shape": list(value.shape),
                "stride": list(value.stride()),
                "dtype": str(value.dtype),
                "device": str(value.device),
                "finite": bool(torch.isfinite(value).all().item()),
            }
        ]
    records: list[dict[str, Any]] = []
    if isinstance(value, dict):
        for key in sorted(value):
            records.extend(_tensor_metadata(value[key], f"{prefix}.{key}"))
    elif isinstance(value, (tuple, list)):
        for index, item in enumerate(value):
            records.extend(_tensor_metadata(item, f"{prefix}[{index}]"))
    else:
        records.append({"name": prefix, "value": value})
    return records


def run_preflight(
    *,
    output: Path,
    cache_root: Path,
    codegen_dir: Path,
    ready_path: Path,
) -> dict[str, Any]:
    ready = verify_ready(ready_path)
    candidate_path = Path(ready["candidate"]["path"])
    candidate = _load_candidate(str(candidate_path))
    assert candidate is not None
    if candidate.__candidate_configuration__ != TASK01_CANDIDATE_CONFIGURATION:
        raise RuntimeError("Task01 candidate configuration drifted at GPU preflight")

    cache = cache_root.resolve(strict=True)
    expected_cache_env = {
        "DG_JIT_CACHE_DIR": cache / "deepgemm",
        "SGLANG_DG_CACHE_DIR": cache / "deepgemm",
        "TRITON_CACHE_DIR": cache / "triton",
        "TORCH_EXTENSIONS_DIR": cache / "torch_extensions",
    }
    for name, expected in expected_cache_env.items():
        actual = Path(os.environ.get(name, "")).resolve()
        if actual != expected.resolve(strict=True):
            raise RuntimeError(f"{name} does not resolve to the bundle-local cache")

    lane_tasks: list[str] = []
    for task, _mode in LANES:
        if task not in lane_tasks:
            lane_tasks.append(task)
    records: list[dict[str, Any]] = []
    graph_replicas = []
    stock_targets: set[str] = set()
    candidate_targets: set[str] = set()
    graph_preflight_done = False
    candidate_hits = 0
    candidate_fallbacks = 0
    candidate_reference_delegations = 0
    for task in lane_tasks:
        workload = get_workload(task)
        runtime = Runtime(workload)
        try:
            if not graph_preflight_done:
                _graph_runtime_preflight(runtime)
                graph_preflight_done = True
            inputs = runtime.build_inputs()
            runtime._active_inputs = inputs
            reference_fn = lambda runtime=runtime, inputs=inputs: runtime.reference(
                inputs
            )
            candidate_fn = lambda runtime=runtime, inputs=inputs: _candidate_result(
                candidate,
                inputs,
                runtime,
            )
            reference = _correctness_snapshot(
                runtime,
                inputs,
                reference_fn,
            )
            candidate_result = _correctness_snapshot(
                runtime,
                inputs,
                candidate_fn,
            )
            _compare(reference, candidate_result, exact=True)
            runtime.prepare_inputs(inputs)
            reference_profile = profile_cuda_callable(
                runtime.torch,
                reference_fn,
            )
            runtime.prepare_inputs(inputs)
            candidate_profile = profile_cuda_callable(
                runtime.torch,
                candidate_fn,
            )
            expected_count = int(workload.params["expected_cuda_kernel_count"])
            target_index = int(workload.params["target_cuda_kernel_index"])
            eager_stock, eager_candidate = _validate_substitution(
                _profile_names(reference_profile),
                _profile_names(candidate_profile),
                expected_count=expected_count,
                target_index=target_index,
                label=f"{task} eager",
            )

            reference_graph, reference_observation = _capture_one_graph(
                runtime,
                inputs,
                reference_fn,
                implementation="reference",
                capture_id=f"preflight:{task}:reference",
                candidate_artifacts=_candidate_artifacts(candidate),
            )
            candidate_graph, candidate_observation = _capture_one_graph(
                runtime,
                inputs,
                candidate_fn,
                implementation="candidate",
                capture_id=f"preflight:{task}:candidate",
                candidate_artifacts=_candidate_artifacts(candidate),
            )
            graph_replicas.extend((reference_graph, candidate_graph))
            if not reference_observation["clean"]:
                raise RuntimeError(f"{task} stock graph capture triggered late JIT")
            if not candidate_observation["clean"]:
                raise RuntimeError(f"{task} candidate graph capture triggered late JIT")
            reference_nodes = reference_graph.details["nodes"]
            candidate_nodes = candidate_graph.details["nodes"]
            if graph_forbidden_nodes(reference_nodes):
                raise RuntimeError(f"{task} stock graph has forbidden nodes")
            if graph_forbidden_nodes(candidate_nodes):
                raise RuntimeError(f"{task} candidate graph has forbidden nodes")
            if graph_node_type_counts(reference_nodes) != graph_node_type_counts(
                candidate_nodes
            ):
                raise RuntimeError(f"{task} graph node-type topology drifted")
            graph_stock, graph_candidate = _validate_substitution(
                graph_kernel_identities(reference_nodes),
                graph_kernel_identities(candidate_nodes),
                expected_count=expected_count,
                target_index=target_index,
                label=f"{task} graph",
            )
            stock_launch = _validate_target_launch(
                reference_nodes,
                target_index=target_index,
                label=f"{task} stock graph",
            )
            candidate_launch = _validate_target_launch(
                candidate_nodes,
                target_index=target_index,
                label=f"{task} candidate graph",
            )
            eager_targets = tuple(
                _canonical_target_identity(identity)
                for identity in (eager_stock, eager_candidate)
            )
            graph_targets = tuple(
                _canonical_target_identity(identity)
                for identity in (graph_stock, graph_candidate)
            )
            if eager_targets != graph_targets:
                raise RuntimeError(
                    f"{task} eager and graph target semantics differ: "
                    f"{eager_targets} != {graph_targets}"
                )
            stock_targets.add(graph_stock)
            candidate_targets.add(graph_candidate)
            records.append(
                {
                    "task": task,
                    "workload": {
                        "m": workload.params["m"],
                        "n": workload.params["n"],
                        "k": workload.params["k"],
                        "boundary": workload.params["boundary"],
                        "expected_cuda_kernel_count": expected_count,
                        "target_cuda_kernel_index": target_index,
                    },
                    "correctness": {
                        "bitwise_equal": True,
                        "output": _tensor_metadata(candidate_result),
                    },
                    "eager_profiles": {
                        "reference": reference_profile,
                        "candidate": candidate_profile,
                    },
                    "graphs": {
                        "reference": reference_graph.details,
                        "candidate": candidate_graph.details,
                    },
                    "target_launch": {
                        "reference": stock_launch,
                        "candidate": candidate_launch,
                    },
                }
            )
        finally:
            candidate_hits += runtime.accounting.candidate_hits
            candidate_fallbacks += runtime.accounting.candidate_fallbacks
            candidate_reference_delegations += (
                runtime.accounting.candidate_reference_delegations
            )
            runtime.close()
    if len(stock_targets) != 1 or len(candidate_targets) != 1:
        raise RuntimeError(
            "Task01 target kernel identities are not shared across M/boundaries"
        )
    if candidate_hits <= 0:
        raise RuntimeError("Task01 GPU preflight recorded zero candidate hits")
    if candidate_fallbacks != 0 or candidate_reference_delegations != 0:
        raise RuntimeError(
            "Task01 GPU preflight detected fallback or reference delegation"
        )
    codegen = _deep_gemm_codegen(cache, codegen_dir)
    result = {
        "schema_version": 1,
        "task": "01",
        "variant": "a1-compiled-nk-v3",
        "status": "GPU_PREFLIGHT_PASS",
        "ready": {
            "path": str(ready_path.resolve(strict=True)),
            "contract_sha256": ready["contract_sha256"],
        },
        "candidate_configuration": candidate.__candidate_configuration__,
        "target_identities": {
            "stock": next(iter(stock_targets)),
            "candidate": next(iter(candidate_targets)),
        },
        "workloads": records,
        "deep_gemm_codegen": codegen,
        "artifacts": {
            "candidate": file_artifact("candidate", candidate_path),
            "preflight": file_artifact("preflight", Path(__file__)),
        },
        "candidate_accounting": {
            "hits": candidate_hits,
            "fallbacks": candidate_fallbacks,
            "reference_delegations": candidate_reference_delegations,
        },
    }
    output_path = output.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        raise RuntimeError(f"Task01 preflight output already exists: {output_path}")
    output_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--codegen-dir", type=Path, required=True)
    parser.add_argument("--ready", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        result = run_preflight(
            output=args.output,
            cache_root=args.cache_root,
            codegen_dir=args.codegen_dir,
            ready_path=args.ready,
        )
    except (
        AssertionError,
        OSError,
        RuntimeError,
        subprocess.SubprocessError,
        ValueError,
    ) as exc:
        print(f"Task01 GPU preflight error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
