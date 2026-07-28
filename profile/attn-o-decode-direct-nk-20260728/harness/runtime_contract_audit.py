#!/usr/bin/env python3
"""Audit the exact graph-only GLM-5.2 attention-O production policy."""

from __future__ import annotations

import argparse
import fcntl
import gc
import hashlib
import importlib.metadata
import json
import os
import re
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from kernel_identity import parse_deep_gemm_kernel

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

GPU_LOCK_ROOT = Path("/home/qinhaiyan/glm52-goal-runs/locks")
SCHEDULER_WRAPPER = Path(
    "/home/qinhaiyan/glm52-goal-runs/with_flexible_gpu.sh"
)
TASK_CACHE_ROOT = Path(
    "/home/qinhaiyan/glm52-v2-goal-runs/cache/27-attn_o_decode_direct_nk"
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
DEEP_GEMM_TEMPLATE = "sm100_fp8_fp4_gemm_1d1d_impl<"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _file_record(path: Path) -> dict[str, Any]:
    resolved = path.resolve(strict=True)
    return {
        "path": str(resolved),
        "size_bytes": resolved.stat().st_size,
        "sha256": _sha256(resolved),
    }


def _compiler_provenance() -> dict[str, Any]:
    cuda_home = Path(os.environ["CUDA_HOME"])
    nvcc = Path(os.environ["DG_JIT_NVCC_COMPILER"])
    if cuda_home != EXPECTED_CUDA_HOME:
        raise RuntimeError("CUDA_HOME is not the canonical raw toolkit path")
    if cuda_home.resolve(strict=True) != EXPECTED_CUDA_HOME_RESOLVED:
        raise RuntimeError("CUDA_HOME resolves to an unexpected toolkit")
    if nvcc != EXPECTED_NVCC or _sha256(nvcc) != EXPECTED_NVCC_SHA256:
        raise RuntimeError("nvcc is not the approved compiler binary")
    version = subprocess.check_output(
        [str(nvcc), "--version"],
        text=True,
    )
    if "release 13.2, V13.2.78" not in version:
        raise RuntimeError("nvcc version is not CUDA 13.2.78")
    return {
        "cuda_home_raw": str(cuda_home),
        "cuda_home_resolved": str(cuda_home.resolve(strict=True)),
        "nvcc_raw": str(nvcc),
        "nvcc": _file_record(nvcc),
        "nvcc_version": version,
    }


def _template_arguments(source: str) -> list[str]:
    start = source.find(DEEP_GEMM_TEMPLATE)
    if start < 0 or source.find(DEEP_GEMM_TEMPLATE, start + 1) >= 0:
        raise RuntimeError("expected exactly one DeepGEMM 1d1d template")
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
        raise RuntimeError("unterminated DeepGEMM 1d1d template")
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


def _compiled_dims(path: Path) -> tuple[int, int, int]:
    arguments = _template_arguments(path.read_text())
    if len(arguments) < 8:
        raise RuntimeError("DeepGEMM template has fewer than eight arguments")
    try:
        values = [int(value) for value in arguments[5:8]]
    except ValueError as exc:
        raise RuntimeError("DeepGEMM dimensions are not integer literals") from exc
    if len(values) != 3:
        raise RuntimeError("DeepGEMM dimension tuple is incomplete")
    return values[0], values[1], values[2]


def _cache_artifact_record(
    role: str,
    source: Path,
    dimensions: tuple[int, int, int],
) -> dict[str, Any]:
    directory = source.parent.resolve(strict=True)
    prefix = "kernel.sm100_fp8_fp4_gemm_1d1d."
    if not directory.name.startswith(prefix):
        raise RuntimeError(f"{role}: DeepGEMM cache directory name is invalid")
    cache_key = directory.name[len(prefix) :]
    if re.fullmatch(r"[0-9a-f]{32}", cache_key) is None:
        raise RuntimeError(f"{role}: DeepGEMM cache key is invalid")
    cubin = directory / "kernel.cubin"
    return {
        "role": role,
        "cache_key": cache_key,
        "compiled_dims": list(dimensions),
        "directory": str(directory),
        "source": _file_record(source),
        "cubin": _file_record(cubin),
    }


def _preflight_installed_deep_gemm() -> Path:
    """Reject a missing/wrong install before importing its auto-build loader."""
    distribution = importlib.metadata.distribution("sgl-deep-gemm")
    if distribution.version != EXPECTED_DEEP_GEMM_VERSION:
        raise RuntimeError("installed sgl-deep-gemm version is not 0.1.4")
    package_root = Path(distribution.locate_file("deep_gemm")).resolve(
        strict=True
    )
    version_file = package_root / "VERSION"
    shared_object = package_root / "_C.so"
    if version_file.read_text() != EXPECTED_DEEP_GEMM_VERSION:
        raise RuntimeError("installed deep_gemm VERSION contents are not exactly 0.1.4")
    if not shared_object.is_file():
        raise RuntimeError("installed deep_gemm _C.so is missing; refusing auto-build")
    if _sha256(shared_object) != EXPECTED_DEEP_GEMM_SO_SHA256:
        raise RuntimeError("installed deep_gemm _C.so is not the approved baseline")
    return package_root


def _deep_gemm_provenance(
    deep_gemm,
    bundle_cache_root: Path,
) -> tuple[dict[str, Any], list[Path]]:
    distribution = importlib.metadata.distribution("sgl-deep-gemm")
    distribution_root = _preflight_installed_deep_gemm()
    raw_package_root = Path(deep_gemm.__file__).absolute().parent
    package_root = Path(deep_gemm.__file__).resolve().parent
    if raw_package_root != EXPECTED_DEEP_GEMM_RAW_ROOT:
        raise RuntimeError("deep_gemm raw import path changes the JIT cache signature")
    if package_root != distribution_root:
        raise RuntimeError("deep_gemm import does not come from sgl-deep-gemm 0.1.4")
    version_file = package_root / "VERSION"
    shared_object = package_root / "_C.so"
    if version_file.read_text() != EXPECTED_DEEP_GEMM_VERSION:
        raise RuntimeError("installed deep_gemm VERSION contents are not exactly 0.1.4")
    if _sha256(shared_object) != EXPECTED_DEEP_GEMM_SO_SHA256:
        raise RuntimeError("installed deep_gemm _C.so is not the approved baseline")

    cache_root = Path(os.environ["DG_JIT_CACHE_DIR"]).resolve(strict=True)
    expected_cache_root = (bundle_cache_root / "deepgemm").resolve(strict=True)
    if cache_root != expected_cache_root:
        raise RuntimeError("DG_JIT_CACHE_DIR is not the exact bundle-local cache")
    matches: dict[str, list[tuple[Path, tuple[int, int, int]]]] = {
        "dynamic_nk": [],
        "compiled_nk": [],
    }
    for source in sorted(
        cache_root.glob("cache/kernel.sm100_fp8_fp4_gemm_1d1d.*/kernel.cu")
    ):
        dimensions = _compiled_dims(source)
        if dimensions == (0, 0, 0):
            matches["dynamic_nk"].append((source, dimensions))
        elif dimensions == (0, 6144, 16384):
            matches["compiled_nk"].append((source, dimensions))
    if any(len(values) != 1 for values in matches.values()):
        raise RuntimeError("task cache does not contain one source-parsed kernel per role")
    cache_records = {
        role: _cache_artifact_record(role, *values[0])
        for role, values in matches.items()
    }
    tracked = [version_file, shared_object]
    for record in cache_records.values():
        tracked.extend(
            [
                Path(record["source"]["path"]),
                Path(record["cubin"]["path"]),
            ]
        )
    return (
        {
            "deep_gemm": {
                "distribution": "sgl-deep-gemm",
                "version": distribution.version,
                "raw_import_root": str(raw_package_root),
                "import_root": str(package_root),
                "version_file": _file_record(version_file),
                "shared_object": _file_record(shared_object),
            },
            "deep_gemm_cache": {
                "root": str(cache_root),
                **cache_records,
            },
        },
        tracked,
    )


def _git_state(path: Path) -> dict[str, Any]:
    head = subprocess.check_output(
        ["git", "-C", str(path), "rev-parse", "HEAD"],
        text=True,
    ).strip()
    status = subprocess.check_output(
        ["git", "-C", str(path), "status", "--porcelain=v1"],
        text=True,
    ).splitlines()
    return {
        "path": str(path.resolve()),
        "head": head,
        "status": status,
        "dirty": bool(status),
    }


def _tensor_meta(tensor) -> dict[str, Any]:
    return {
        "shape": list(tensor.shape),
        "stride": list(tensor.stride()),
        "dtype": str(tensor.dtype),
        "device": str(tensor.device),
        "data_ptr": int(tensor.data_ptr()),
        "contiguous": bool(tensor.is_contiguous()),
    }


def _compare(torch, reference, candidate) -> dict[str, Any]:
    torch.cuda.synchronize()
    delta = (reference.float() - candidate.float()).abs()
    denominator = reference.float().abs().clamp_min(1.0e-12)
    return {
        "exact": bool(torch.equal(reference, candidate)),
        "allclose": bool(
            torch.allclose(
                reference.float(),
                candidate.float(),
                rtol=2e-2,
                atol=2e-2,
                equal_nan=False,
            )
        ),
        "finite": bool(
            torch.isfinite(reference).all().item()
            and torch.isfinite(candidate).all().item()
        ),
        "shape_equal": tuple(reference.shape) == tuple(candidate.shape),
        "dtype_equal": reference.dtype == candidate.dtype,
        "max_abs": float(delta.max().item()),
        "max_rel": float((delta / denominator).max().item()),
    }


def _exact_comparison(record: dict[str, Any]) -> bool:
    return bool(
        record["exact"]
        and record["allclose"]
        and record["finite"]
        and record["shape_equal"]
        and record["dtype_equal"]
        and record["max_abs"] == 0.0
        and record["max_rel"] == 0.0
    )


def _changed_comparison(record: dict[str, Any]) -> bool:
    return bool(
        not record["exact"]
        and not record["allclose"]
        and record["finite"]
        and record["shape_equal"]
        and record["dtype_equal"]
        and record["max_abs"] > 0.0
        and record["max_rel"] > 0.0
    )


def _scheduler_lock_contract() -> dict[str, Any]:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    parts = [part.strip() for part in visible.split(",") if part.strip()]
    expected = (
        GPU_LOCK_ROOT / f"gpu{parts[0]}.lock"
        if len(parts) == 1 and parts[0] in {"0", "1", "2", "3"}
        else None
    )
    inherited: list[int] = []
    if expected is not None:
        for entry in Path("/proc/self/fd").iterdir():
            try:
                if entry.resolve() == expected.resolve():
                    inherited.append(int(entry.name))
            except (FileNotFoundError, OSError, ValueError):
                continue

    independent_probe_blocked = False
    if expected is not None:
        probe_fd = os.open(expected, os.O_WRONLY | os.O_CLOEXEC)
        try:
            try:
                fcntl.flock(probe_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                independent_probe_blocked = True
            else:
                fcntl.flock(probe_fd, fcntl.LOCK_UN)
        finally:
            os.close(probe_fd)

    return {
        "wrapper": str(SCHEDULER_WRAPPER),
        "visible_gpu": parts[0] if len(parts) == 1 else None,
        "expected_lock": None if expected is None else str(expected),
        "inherited_lock_fds": sorted(inherited),
        "independent_probe_blocked": independent_probe_blocked,
        "pass": bool(expected is not None and inherited and independent_probe_blocked),
    }


@contextmanager
def _route_counters(fp8_module, fp8_utils) -> Iterator[dict[str, int]]:
    originals = {
        "direct": fp8_module.deepgemm_w8a8_block_fp8_linear_attn_o_decode_direct_nk,
        "compiled_nk": fp8_utils.w8a8_block_fp8_matmul_deepgemm_compiled_nk,
        "postquant_fallback": (
            fp8_utils._glm52_attn_o_decode_candidate_postquant_fallback
        ),
    }
    counts = {
        "direct_hit_count": 0,
        "compiled_nk_hit_count": 0,
        "postquant_fallback_hit_count": 0,
    }

    def counted_direct(*args, **kwargs):
        counts["direct_hit_count"] += 1
        return originals["direct"](*args, **kwargs)

    def counted_compiled_nk(*args, **kwargs):
        counts["compiled_nk_hit_count"] += 1
        return originals["compiled_nk"](*args, **kwargs)

    def counted_postquant_fallback(*args, **kwargs):
        counts["postquant_fallback_hit_count"] += 1
        return originals["postquant_fallback"](*args, **kwargs)

    fp8_module.deepgemm_w8a8_block_fp8_linear_attn_o_decode_direct_nk = (
        counted_direct
    )
    fp8_utils.w8a8_block_fp8_matmul_deepgemm_compiled_nk = counted_compiled_nk
    fp8_utils._glm52_attn_o_decode_candidate_postquant_fallback = (
        counted_postquant_fallback
    )
    try:
        yield counts
    finally:
        fp8_utils._glm52_attn_o_decode_candidate_postquant_fallback = originals[
            "postquant_fallback"
        ]
        fp8_utils.w8a8_block_fp8_matmul_deepgemm_compiled_nk = originals[
            "compiled_nk"
        ]
        fp8_module.deepgemm_w8a8_block_fp8_linear_attn_o_decode_direct_nk = (
            originals["direct"]
        )


def _cache_file_records(cache_root: Path) -> dict[str, dict[str, Any]]:
    resolved_root = cache_root.resolve(strict=True)
    records: dict[str, dict[str, Any]] = {}
    for path in sorted(resolved_root.rglob("*")):
        if path.is_symlink():
            raise RuntimeError(f"bundle cache contains a symlink: {path}")
        if not path.is_file():
            continue
        resolved = path.resolve(strict=True)
        try:
            resolved.relative_to(resolved_root)
        except ValueError as exc:
            raise RuntimeError(f"bundle cache file escapes root: {path}") from exc
        records[str(path.relative_to(resolved_root))] = _file_record(path)
    return records


def _prewarm_required_buckets() -> dict[str, dict[str, Any]]:
    from sglang.srt.layers.quantization import fp8 as fp8_module
    from sglang.srt.layers.quantization import fp8_utils
    from sglang.srt.layers.quantization.fp8 import (
        arm_glm52_attn_o_decode_direct_nk_for_cuda_graph,
    )
    from sglang.srt.layers.quantization.fp8_utils import (
        deepgemm_w8a8_block_fp8_linear_with_fallback,
    )

    from serving_native.runner import Runtime, _graph_runtime_preflight
    from serving_native.workloads import get_workload

    records: dict[str, dict[str, Any]] = {}
    for m in (16, 32):
        runtime = Runtime(
            get_workload(f"linear_attn_o_apply_decode_m{m}"),
            execution_mode="cuda_graph",
        )
        torch = runtime.torch
        inputs = None
        try:
            _graph_runtime_preflight(runtime)
            inputs = runtime.build_inputs()
            runtime._active_inputs = inputs
            stock_method = inputs["stock_layer"].quant_method
            candidate_method = inputs["candidate_layer"].quant_method
            candidate_model = inputs["candidate_model"]
            if (
                stock_method.w8a8_block_fp8_linear
                is not deepgemm_w8a8_block_fp8_linear_with_fallback
                or candidate_method.w8a8_block_fp8_linear
                is not deepgemm_w8a8_block_fp8_linear_with_fallback
            ):
                raise RuntimeError("prewarm runners are not exact stock")
            with torch.no_grad():
                reference = stock_method.apply(
                    inputs["stock_layer"],
                    inputs["x"],
                )
                with _route_counters(
                    fp8_module,
                    fp8_utils,
                ) as counts, arm_glm52_attn_o_decode_direct_nk_for_cuda_graph(
                    candidate_model
                ) as armed:
                    candidate = candidate_method.apply(
                        inputs["candidate_layer"],
                        inputs["x"],
                    )
                torch.cuda.synchronize(runtime.device)
            records[str(m)] = {
                "armed_count": int(armed),
                **dict(counts),
                "runner_restored": (
                    candidate_method.w8a8_block_fp8_linear
                    is deepgemm_w8a8_block_fp8_linear_with_fallback
                ),
                "output": _compare(torch, reference, candidate),
            }
        finally:
            runtime._active_inputs = None
            runtime.close()
            del inputs
            gc.collect()
            torch.cuda.synchronize(runtime.device)
            torch.cuda.empty_cache()
    return records


def _prewarm_pass(prewarm: dict[str, Any]) -> bool:
    expected_counts = {
        "armed_count": 1,
        "direct_hit_count": 1,
        "compiled_nk_hit_count": 1,
        "postquant_fallback_hit_count": 0,
    }
    buckets = prewarm.get("buckets", {})
    return bool(
        prewarm.get("initial_cache_files") == {}
        and set(buckets) == {"16", "32"}
        and all(
            all(record.get(key) == value for key, value in expected_counts.items())
            and record.get("runner_restored") is True
            and _exact_comparison(record.get("output", {}))
            for record in buckets.values()
        )
        and bool(prewarm.get("final_cache_files"))
        and prewarm.get("post_audit_cache_files")
        == prewarm.get("final_cache_files")
    )


def _replay_snapshot(torch, graph, stream, output):
    current = torch.cuda.current_stream()
    stream.wait_stream(current)
    with torch.cuda.stream(stream):
        graph.replay()
    stream.synchronize()
    current.wait_stream(stream)
    return output.clone()


def _poison_output(torch, stream, output) -> bool:
    with torch.cuda.stream(stream):
        output.fill_(float("nan"))
    stream.synchronize()
    return bool(torch.isnan(output).all().item())


def _audit_bucket(m: int, tracked_artifacts: list[Path]) -> dict[str, Any]:
    from sglang.srt.layers.quantization import fp8 as fp8_module
    from sglang.srt.layers.quantization import fp8_utils
    from sglang.srt.layers.quantization.fp8 import (
        arm_glm52_attn_o_decode_direct_nk_for_cuda_graph,
    )
    from sglang.srt.layers.quantization.fp8_utils import (
        deepgemm_w8a8_block_fp8_linear_with_fallback,
    )

    from serving_native.contract_v2 import (
        inspect_cuda_graph,
        runtime_state_delta,
        runtime_state_snapshot,
    )
    from serving_native.runner import Runtime, _graph_runtime_preflight
    from serving_native.workloads import get_workload

    runtime = Runtime(
        get_workload(f"linear_attn_o_apply_decode_m{m}"),
        execution_mode="cuda_graph",
    )
    torch = runtime.torch
    inputs = runtime.build_inputs()
    runtime._active_inputs = inputs
    stock_layer = inputs["stock_layer"]
    candidate_layer = inputs["candidate_layer"]
    candidate_model = inputs["candidate_model"]
    stock_method = stock_layer.quant_method
    candidate_method = candidate_layer.quant_method
    apply_call_counts = {"stock": 0, "candidate": 0}

    def stock():
        apply_call_counts["stock"] += 1
        return stock_method.apply(stock_layer, inputs["x"])

    def resting_candidate():
        apply_call_counts["candidate"] += 1
        return candidate_method.apply(candidate_layer, inputs["x"])

    try:
        _graph_runtime_preflight(runtime)
        stock_runner = deepgemm_w8a8_block_fp8_linear_with_fallback
        shared_tensor_identity = bool(
            stock_layer.weight is candidate_layer.weight is inputs["weight_fp8"]
            and stock_layer.weight_scale_inv
            is candidate_layer.weight_scale_inv
            is inputs["weight_scale"]
        )
        resting_identity_before = bool(
            stock_method.w8a8_block_fp8_linear is stock_runner
            and candidate_method.w8a8_block_fp8_linear is stock_runner
            and getattr(
                candidate_layer,
                "_glm52_attn_o_decode_direct_nk_graph",
                False,
            )
        )

        eager_apply_before = dict(apply_call_counts)
        with _route_counters(fp8_module, fp8_utils) as eager_counts:
            eager_reference = stock()
            eager_candidate = resting_candidate()
            eager_counts = dict(eager_counts)
        eager_apply_counts = {
            key: apply_call_counts[key] - eager_apply_before[key]
            for key in apply_call_counts
        }
        eager_comparison = _compare(torch, eager_reference, eager_candidate)
        resting_identity_after_eager = (
            candidate_method.w8a8_block_fp8_linear is stock_runner
        )

        stream = torch.cuda.Stream(device=runtime.device)
        current = torch.cuda.current_stream(runtime.device)
        stream.wait_stream(current)
        with (
            _route_counters(fp8_module, fp8_utils) as graph_counts,
            arm_glm52_attn_o_decode_direct_nk_for_cuda_graph(
                candidate_model
            ) as armed,
        ):
            armed_identity = bool(
                armed == 1
                and candidate_method.w8a8_block_fp8_linear
                is fp8_module.deepgemm_w8a8_block_fp8_linear_attn_o_decode_direct_nk
            )
            with torch.cuda.stream(stream):
                for _ in range(3):
                    candidate_method.apply(candidate_layer, inputs["x"])
            stream.synchronize()
            current.wait_stream(stream)

            for key in graph_counts:
                graph_counts[key] = 0
            before_capture = runtime_state_snapshot(tracked_artifacts)
            graph = torch.cuda.CUDAGraph(keep_graph=True)
            with torch.cuda.graph(graph, stream=stream):
                graph_output = candidate_method.apply(
                    candidate_layer,
                    inputs["x"],
                )
            stream.synchronize()
            current.wait_stream(stream)
            after_capture = runtime_state_snapshot(tracked_artifacts)
            capture_counts = dict(graph_counts)

        runner_restored_after_capture = (
            candidate_method.w8a8_block_fp8_linear is stock_runner
        )
        capture_state = runtime_state_delta(
            before_capture,
            after_capture,
            phase=f"M{m}:graph_capture",
        )
        graph_details = inspect_cuda_graph(int(graph.raw_cuda_graph()))
        graph_kernels = graph_details["kernel_identities"]
        parsed_graph_kernels = [
            parsed
            for name in graph_kernels
            if (parsed := parse_deep_gemm_kernel(name)) is not None
        ]
        graph_shape_valid = bool(
            graph_details["node_count"] == 2
            and graph_details["node_type_counts"]
            == {"CU_GRAPH_NODE_TYPE_KERNEL": 2}
            and len(graph_details["nodes"]) == 2
            and graph_details["node_count"] == len(graph_details["nodes"])
            and len(parsed_graph_kernels) == 1
            and parsed_graph_kernels[0]["compiled_dims"] == (0, 6144, 16384)
            and parsed_graph_kernels[0]["representation"]
            == "cuda_driver_mangled"
        )
        # CUDA stream capture records operations without executing them.  The
        # graph output buffer therefore has no correctness semantics until a
        # replay has run.  Poisoned first replay, mutated-input replay, and
        # restored-input replay below are the executable correctness oracles.
        poisoned_before_replay = _poison_output(torch, stream, graph_output)
        replay_original = _replay_snapshot(
            torch,
            graph,
            stream,
            graph_output,
        )
        replay_original_comparison = _compare(
            torch,
            eager_reference,
            replay_original,
        )

        original_input = inputs["x"].clone()
        inputs["x"].zero_()
        torch.cuda.synchronize(runtime.device)
        mutated_reference = stock()
        poisoned_before_mutated_replay = _poison_output(
            torch,
            stream,
            graph_output,
        )
        replay_mutated = _replay_snapshot(
            torch,
            graph,
            stream,
            graph_output,
        )
        replay_mutated_comparison = _compare(
            torch,
            mutated_reference,
            replay_mutated,
        )
        input_mutation_changed_output = not torch.equal(
            eager_reference,
            mutated_reference,
        )
        input_mutation_comparison = _compare(
            torch,
            eager_reference,
            mutated_reference,
        )

        inputs["x"].copy_(original_input)
        torch.cuda.synchronize(runtime.device)
        restored_reference = stock()
        poisoned_before_restored_replay = _poison_output(
            torch,
            stream,
            graph_output,
        )
        replay_restored = _replay_snapshot(
            torch,
            graph,
            stream,
            graph_output,
        )
        replay_restored_comparison = _compare(
            torch,
            restored_reference,
            replay_restored,
        )

        gc.collect()
        torch.cuda.synchronize(runtime.device)
        replay_baseline = int(torch.cuda.memory_allocated(runtime.device))
        torch.cuda.reset_peak_memory_stats(runtime.device)
        with torch.cuda.stream(stream):
            graph.replay()
        stream.synchronize()
        current.wait_stream(stream)
        replay_live = int(torch.cuda.memory_allocated(runtime.device))
        replay_peak = int(torch.cuda.max_memory_allocated(runtime.device))

        post_eager_apply_before = dict(apply_call_counts)
        with _route_counters(fp8_module, fp8_utils) as post_eager_counts:
            post_eager_candidate = resting_candidate()
            post_eager_counts = dict(post_eager_counts)
        post_eager_apply_counts = {
            key: apply_call_counts[key] - post_eager_apply_before[key]
            for key in apply_call_counts
        }
        post_eager_comparison = _compare(
            torch,
            restored_reference,
            post_eager_candidate,
        )
        resting_identity_final = (
            candidate_method.w8a8_block_fp8_linear is stock_runner
        )

        eager = {
            **eager_counts,
            "stock_apply_call_count": eager_apply_counts["stock"],
            "candidate_apply_call_count": eager_apply_counts["candidate"],
            "stock_callable_identity": bool(
                resting_identity_before
                and resting_identity_after_eager
                and resting_identity_final
            ),
            "output": eager_comparison,
            "post_capture_counts": post_eager_counts,
            "post_capture_stock_apply_call_count": post_eager_apply_counts["stock"],
            "post_capture_candidate_apply_call_count": post_eager_apply_counts[
                "candidate"
            ],
            "post_capture_output": post_eager_comparison,
        }
        graph_capture = {
            **capture_counts,
            "stock_fallback_hit_count": 0,
            "armed_count": 1,
            "armed_callable_identity": armed_identity,
            "runner_restored": runner_restored_after_capture,
            "jit_state": capture_state,
            "graph": graph_details,
            "stream_id": int(stream.cuda_stream),
            "default_stream_id": int(
                torch.cuda.default_stream(runtime.device).cuda_stream
            ),
            "non_default_stream": int(stream.cuda_stream)
            != int(torch.cuda.default_stream(runtime.device).cuda_stream),
            "input_data_ptr": int(inputs["x"].data_ptr()),
            "output_data_ptr": int(graph_output.data_ptr()),
            "replay": {
                "poison_visible_before_original": poisoned_before_replay,
                "original_output": replay_original_comparison,
                "input_mutation_changed_oracle": input_mutation_changed_output,
                "input_mutation_oracle": input_mutation_comparison,
                "poison_visible_before_mutated": poisoned_before_mutated_replay,
                "mutated_output": replay_mutated_comparison,
                "poison_visible_before_restored": poisoned_before_restored_replay,
                "restored_output": replay_restored_comparison,
                "allocation": {
                    "baseline_bytes": replay_baseline,
                    "live_delta_bytes": replay_live - replay_baseline,
                    "peak_delta_bytes": replay_peak - replay_baseline,
                },
            },
        }
        result = {
            "shape": {"m": m, "n": 6144, "k": 16384},
            "packed_tensors": {
                "input_bf16": _tensor_meta(inputs["x"]),
                "weight_fp8": _tensor_meta(inputs["weight_fp8"]),
                "weight_scale": _tensor_meta(inputs["weight_scale"]),
            },
            "shared_tensor_identity": shared_tensor_identity,
            "resting_runner_is_exact_stock": resting_identity_before,
            "eager": eager,
            "graph_capture": graph_capture,
        }
        result["pass"] = bool(
            shared_tensor_identity
            and resting_identity_before
            and eager["stock_callable_identity"]
            and eager["direct_hit_count"] == 0
            and eager["compiled_nk_hit_count"] == 0
            and eager["postquant_fallback_hit_count"] == 0
            and eager["stock_apply_call_count"] == 1
            and eager["candidate_apply_call_count"] == 1
            and _exact_comparison(eager_comparison)
            and post_eager_counts["direct_hit_count"] == 0
            and post_eager_counts["compiled_nk_hit_count"] == 0
            and post_eager_counts["postquant_fallback_hit_count"] == 0
            and eager["post_capture_stock_apply_call_count"] == 0
            and eager["post_capture_candidate_apply_call_count"] == 1
            and _exact_comparison(post_eager_comparison)
            and armed_identity
            and runner_restored_after_capture
            and capture_counts["direct_hit_count"] == 1
            and capture_counts["compiled_nk_hit_count"] == 1
            and capture_counts["postquant_fallback_hit_count"] == 0
            and capture_state["clean"]
            and not graph_details["forbidden_nodes"]
            and graph_shape_valid
            and graph_capture["non_default_stream"]
            and poisoned_before_replay
            and _exact_comparison(replay_original_comparison)
            and input_mutation_changed_output
            and _changed_comparison(input_mutation_comparison)
            and poisoned_before_mutated_replay
            and _exact_comparison(replay_mutated_comparison)
            and poisoned_before_restored_replay
            and _exact_comparison(replay_restored_comparison)
            and graph_capture["replay"]["allocation"]["live_delta_bytes"] == 0
            and graph_capture["replay"]["allocation"]["peak_delta_bytes"] == 0
        )
        return result
    finally:
        runtime.close()
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    bundle_root = args.output.resolve().parent
    evidence_root = (TASK_CACHE_ROOT / "evidence").resolve()
    try:
        bundle_root.relative_to(evidence_root)
    except ValueError as exc:
        raise RuntimeError("runtime output is outside Task-27 evidence") from exc
    bundle_cache_root = (bundle_root / "cache").resolve(strict=True)
    if Path(sys.executable).absolute() != EXPECTED_PYTHON_EXECUTABLE:
        raise RuntimeError("runtime Python is not the canonical Kernel-Harness path")
    expected_cache_environment = {
        "DG_JIT_CACHE_DIR": str(bundle_cache_root / "deepgemm"),
        "SGLANG_DG_CACHE_DIR": str(bundle_cache_root / "deepgemm"),
        "TRITON_CACHE_DIR": str(bundle_cache_root / "triton"),
        "TORCH_EXTENSIONS_DIR": str(bundle_cache_root / "torch_extensions"),
    }
    for key, expected in expected_cache_environment.items():
        actual = os.environ.get(key)
        if actual != expected or not Path(expected).is_dir():
            raise RuntimeError(f"{key} is not the exact bundle-local cache")
    initial_cache_files = _cache_file_records(bundle_cache_root)
    if initial_cache_files:
        raise RuntimeError("bundle-local caches are not empty before prewarm")

    _preflight_installed_deep_gemm()
    import deep_gemm
    import sglang
    import torch
    from sglang.srt.layers import deep_gemm_wrapper

    from serving_native.contract_v2 import collect_hardware_provenance

    sglang_root = Path(sglang.__file__).resolve().parents[2]
    device = torch.device("cuda", torch.cuda.current_device())
    hardware = collect_hardware_provenance(torch, device)
    scheduler_lock = _scheduler_lock_contract()
    environment = {
        key: os.environ.get(key)
        for key in (
            "CUDA_VISIBLE_DEVICES",
            "DG_JIT_CACHE_DIR",
            "SGLANG_DG_CACHE_DIR",
            "TRITON_CACHE_DIR",
            "TORCH_EXTENSIONS_DIR",
            "SGLANG_ENABLE_JIT_DEEPGEMM",
            "SGLANG_JIT_DEEPGEMM_PRECOMPILE",
            "SGLANG_GLM52_OPT",
            "SGLANG_OPT_GLM52_ATTN_O_DECODE_DIRECT_NK",
            "SGLANG_GLM52_ENV_FILE",
            "CUDA_HOME",
            "CUDA_PATH",
            "DG_JIT_CPP_STANDARD",
            "DG_JIT_DEBUG",
            "DG_JIT_PTXAS_VERBOSE",
            "DG_JIT_PTXAS_CHECK",
            "DG_JIT_WITH_LINEINFO",
            "DG_JIT_USE_NVRTC",
            "SGL_DG_USE_NVRTC",
            "DG_JIT_NVCC_COMPILER",
            "DG_JIT_DUMP_ASM",
            "DG_JIT_DUMP_PTX",
            "DG_JIT_DUMP_SASS",
            "DG_JIT_PRINT_COMPILER_COMMAND",
        )
    }
    prewarm = {
        "initial_cache_files": initial_cache_files,
        "buckets": _prewarm_required_buckets(),
    }
    prewarm["final_cache_files"] = _cache_file_records(bundle_cache_root)
    provenance, tracked_artifacts = _deep_gemm_provenance(
        deep_gemm,
        bundle_cache_root,
    )
    buckets = {
        str(m): _audit_bucket(m, tracked_artifacts) for m in (16, 32)
    }
    prewarm["post_audit_cache_files"] = _cache_file_records(
        bundle_cache_root
    )
    repositories = {
        "kernel_harness": _git_state(REPO_ROOT),
        "sglang": _git_state(sglang_root),
    }
    payload = {
        "schema": "glm52-goal27-runtime-contract-v6",
        "policy": "graph_only",
        "repositories": repositories,
        "scheduler_lock": scheduler_lock,
        "environment": environment,
        "imports": {
            "python_executable": {
                "raw": sys.executable,
                "resolved": str(Path(sys.executable).resolve()),
            },
            "torch": str(Path(torch.__file__).resolve()),
            "sglang": str(Path(sglang.__file__).resolve()),
            "deep_gemm": {
                "raw": str(Path(deep_gemm.__file__).absolute()),
                "resolved": str(Path(deep_gemm.__file__).resolve()),
            },
        },
        "device": hardware,
        "compiler": _compiler_provenance(),
        "build": {
            "enable_jit_deepgemm": bool(deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM),
            "blackwell": bool(deep_gemm_wrapper.DEEPGEMM_BLACKWELL),
            "packed_ue8m0": bool(deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0),
            "compiled_dims_supported": bool(
                deep_gemm_wrapper.DEEPGEMM_SUPPORTS_COMPILED_DIMS
            ),
        },
        "prewarmed_compiled_nk_buckets": [16, 32],
        "prewarm": prewarm,
        "provenance": provenance,
        "buckets": buckets,
    }
    expected_environment = {
        "CUDA_VISIBLE_DEVICES": environment["CUDA_VISIBLE_DEVICES"],
        **expected_cache_environment,
        "SGLANG_ENABLE_JIT_DEEPGEMM": "1",
        "SGLANG_JIT_DEEPGEMM_PRECOMPILE": "0",
        "SGLANG_GLM52_OPT": "0",
        "SGLANG_OPT_GLM52_ATTN_O_DECODE_DIRECT_NK": "0",
        "SGLANG_GLM52_ENV_FILE": str(
            (Path(__file__).resolve().parent / "empty_glm52.env").resolve()
        ),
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
    payload["pass"] = bool(
        scheduler_lock["pass"]
        and all(not repo["dirty"] for repo in repositories.values())
        and environment == expected_environment
        and hardware["logical_index"] == 0
        and hardware["name"] == "NVIDIA B200"
        and hardware["compute_capability"] == [10, 0]
        and hardware["multi_processor_count"] == 148
        and hardware["total_memory_bytes"] == 191490555904
        and payload["build"]["enable_jit_deepgemm"]
        and payload["build"]["blackwell"]
        and payload["build"]["packed_ue8m0"]
        and payload["build"]["compiled_dims_supported"]
        and _prewarm_pass(prewarm)
        and all(bucket["pass"] for bucket in buckets.values())
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"pass": payload["pass"]}, sort_keys=True))
    return 0 if payload["pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
