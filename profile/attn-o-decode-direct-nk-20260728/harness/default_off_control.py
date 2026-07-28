#!/usr/bin/env python3
"""Paired unmodified-HEAD controls for task-27 default-off host overhead."""

from __future__ import annotations

import argparse
import ast
import gc
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import time
import types
from collections.abc import Callable
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

BASE_COMMIT = "0a723222cf653758dcf5ad677453b226f1981444"
V2_COMMIT = "c1c48c3d1e826c243727ed45d52ef8dbfeb3f701"
MARKER = "_glm52_attn_o_decode_direct_nk"
SCHEMA = "glm52-goal27-default-off-control-v1"
FORWARD_PATH = (
    "python/sglang/srt/models/deepseek_common/"
    "attention_forward_methods/forward_mla.py"
)
FP8_PATH = "python/sglang/srt/layers/quantization/fp8.py"
FP8_UTILS_PATH = "python/sglang/srt/layers/quantization/fp8_utils.py"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_path(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _git(root: Path, *args: str, check: bool = True) -> str:
    result = subprocess.run(
        ["git", "-C", str(root), *args],
        check=False,
        capture_output=True,
        text=True,
    )
    if check and result.returncode:
        raise RuntimeError(result.stderr.strip() or "git command failed")
    return result.stdout.strip()


def _git_show(root: Path, commit: str, path: str) -> str:
    return _git(root, "show", f"{commit}:{path}")


def _class_method(source: str, class_name: str, method_name: str) -> ast.FunctionDef:
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == method_name:
                    return item
    raise AssertionError(f"{class_name}.{method_name} not found")


def _function(source: str, function_name: str) -> ast.FunctionDef:
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == function_name:
            return node
    raise AssertionError(f"{function_name} not found")


def _self_o_proj_calls(node: ast.AST) -> int:
    return sum(
        1
        for item in ast.walk(node)
        if isinstance(item, ast.Call)
        and isinstance(item.func, ast.Attribute)
        and isinstance(item.func.value, ast.Name)
        and item.func.value.id == "self"
        and item.func.attr == "o_proj"
    )


def _has_marker_getattr(node: ast.AST) -> bool:
    for item in ast.walk(node):
        if not isinstance(item, ast.Call):
            continue
        if not isinstance(item.func, ast.Name) or item.func.id != "getattr":
            continue
        if any(isinstance(arg, ast.Constant) and arg.value == MARKER for arg in item.args):
            return True
    return False


def _source_contract(sglang_root: Path) -> tuple[dict[str, Any], ast.FunctionDef]:
    base_forward = _git_show(sglang_root, BASE_COMMIT, FORWARD_PATH)
    patched_forward = (sglang_root / FORWARD_PATH).read_text()
    base_fp8 = _git_show(sglang_root, BASE_COMMIT, FP8_PATH)
    patched_fp8 = (sglang_root / FP8_PATH).read_text()
    base_fp8_utils = _git_show(sglang_root, BASE_COMMIT, FP8_UTILS_PATH)
    patched_fp8_utils = (sglang_root / FP8_UTILS_PATH).read_text()

    base_forward_node = _class_method(
        base_forward, "DeepseekMLAForwardMixin", "forward_absorb_core"
    )
    patched_forward_node = _class_method(
        patched_forward, "DeepseekMLAForwardMixin", "forward_absorb_core"
    )
    if _self_o_proj_calls(base_forward_node) != 1:
        raise AssertionError("unmodified HEAD must contain one direct MLA O call")
    if _self_o_proj_calls(patched_forward_node) != 2:
        raise AssertionError("patched MLA path must contain guarded true/false O calls")
    if _has_marker_getattr(base_forward_node):
        raise AssertionError("unmodified HEAD unexpectedly contains task marker")
    if not _has_marker_getattr(patched_forward_node):
        raise AssertionError("patched MLA path lacks the default-off marker branch")

    base_weight_node = _class_method(
        base_fp8, "Fp8LinearMethod", "process_weights_after_loading_block_quant"
    )
    patched_weight_node = _class_method(
        patched_fp8, "Fp8LinearMethod", "process_weights_after_loading_block_quant"
    )
    if any(
        isinstance(item, ast.Name)
        and item.id == "use_glm52_attn_o_direct_nk_runner"
        for item in ast.walk(base_weight_node)
    ):
        raise AssertionError("unmodified HEAD unexpectedly contains task runner check")
    if not any(
        isinstance(item, ast.Name)
        and item.id == "use_glm52_attn_o_direct_nk_runner"
        for item in ast.walk(patched_weight_node)
    ):
        raise AssertionError("patched weight lifecycle lacks task runner check")

    base_apply = _class_method(base_fp8, "Fp8LinearMethod", "apply")
    patched_apply = _class_method(patched_fp8, "Fp8LinearMethod", "apply")
    if ast.dump(base_apply, include_attributes=False) != ast.dump(
        patched_apply, include_attributes=False
    ):
        raise AssertionError("stock Fp8LinearMethod.apply differs from unmodified HEAD")
    base_stock = _function(
        base_fp8_utils, "deepgemm_w8a8_block_fp8_linear_with_fallback"
    )
    patched_stock = _function(
        patched_fp8_utils, "deepgemm_w8a8_block_fp8_linear_with_fallback"
    )
    if ast.dump(base_stock, include_attributes=False) != ast.dump(
        patched_stock, include_attributes=False
    ):
        raise AssertionError("stock DeepGEMM fallback differs from unmodified HEAD")

    sources = {
        "base_commit": BASE_COMMIT,
        "patched_commit": _git(sglang_root, "rev-parse", "HEAD"),
        "control_harness": {
            "path": str(Path(__file__).resolve()),
            "sha256": _sha256_path(Path(__file__).resolve()),
        },
        "forward_mla": {
            "path": FORWARD_PATH,
            "base_sha256": _sha256_bytes(base_forward.encode()),
            "patched_sha256": _sha256_bytes(patched_forward.encode()),
            "base_o_proj_calls": 1,
            "patched_o_proj_calls": 2,
            "marker_getattr_only_in_patched": True,
        },
        "fp8": {
            "path": FP8_PATH,
            "base_sha256": _sha256_bytes(base_fp8.encode()),
            "patched_sha256": _sha256_bytes(patched_fp8.encode()),
            "stock_apply_ast_equal": True,
        },
        "fp8_utils": {
            "path": FP8_UTILS_PATH,
            "base_sha256": _sha256_bytes(base_fp8_utils.encode()),
            "patched_sha256": _sha256_bytes(patched_fp8_utils.encode()),
            "stock_fallback_ast_equal": True,
        },
    }
    return sources, base_weight_node


class _NoopProjection:
    __slots__ = ("value",)

    def __init__(self) -> None:
        self.value = object()

    def __call__(self, _value: object) -> tuple[object, None]:
        return self.value, None


def _head_o_call(o_proj: Callable, value: object) -> object:
    output, _ = o_proj(value)
    return output


def _patched_default_off_o_call(o_proj: Callable, value: object) -> object:
    if getattr(o_proj, MARKER, False):
        raise AssertionError("default-off control unexpectedly reached marked path")
    output, _ = o_proj(value)
    return output


class _FakeTensorData:
    __slots__ = ()

    @property
    def data(self) -> _FakeTensorData:
        return self


class _DataBox:
    __slots__ = ("data", "shape")

    def __init__(self, shape: tuple[int, ...]) -> None:
        self.data = _FakeTensorData()
        self.shape = shape


def _compile_base_weight_method(
    node: ast.FunctionDef, namespace: dict[str, Any]
) -> Callable:
    copied = deepcopy(node)
    copied.decorator_list = []
    module = ast.Module(body=[copied], type_ignores=[])
    ast.fix_missing_locations(module)
    exec(  # noqa: S102 - the source is the pinned local Git object above
        compile(module, f"{BASE_COMMIT}:{FP8_PATH}", "exec"),
        namespace,
    )
    return namespace[node.name]


def _weight_fixture(stock_runner: Callable) -> tuple[Any, Any]:
    method = SimpleNamespace(
        convert_mxfp8_to_block=False,
        use_mxfp8=False,
        w8a8_block_fp8_linear=stock_runner,
        quant_config=SimpleNamespace(weight_block_size=[128, 128]),
        weight_block_size=[128, 128],
    )
    layer = SimpleNamespace(
        weight=_DataBox((6144, 16384)),
        weight_scale_inv=_DataBox((48, 128)),
    )
    return method, layer


def _weight_methods(base_node: ast.FunctionDef) -> tuple[Callable, Callable, Any, Any]:
    from sglang.srt.layers.quantization import fp8 as fp8_module
    from sglang.srt.layers.quantization import fp8_utils

    def no_requant(*_args: Any, **_kwargs: Any) -> None:
        return None

    overrides = {
        "_is_fp8_fnuz": False,
        "_is_cpu": False,
        "_use_aiter_bpreshuffle_gfx95": False,
        "requant_block_scale_ue8m0_for_deepgemm": no_requant,
    }
    base_globals = dict(fp8_module.__dict__)
    base_globals.update(overrides)
    patched_globals = dict(fp8_module.__dict__)
    patched_globals.update(overrides)
    base_fn = _compile_base_weight_method(base_node, base_globals)
    current = fp8_module.Fp8LinearMethod.process_weights_after_loading_block_quant
    patched_fn = types.FunctionType(
        current.__code__,
        patched_globals,
        name=current.__name__,
        argdefs=current.__defaults__,
        closure=current.__closure__,
    )
    base_fixture = _weight_fixture(
        fp8_utils.deepgemm_w8a8_block_fp8_linear_with_fallback
    )
    patched_fixture = _weight_fixture(
        fp8_utils.deepgemm_w8a8_block_fp8_linear_with_fallback
    )
    base_fn(*base_fixture)
    patched_fn(*patched_fixture)
    return base_fn, patched_fn, base_fixture, patched_fixture


def _measure_cpu_batch(fn: Callable[[], object], iterations: int) -> float:
    started = time.perf_counter_ns()
    value = None
    for _ in range(iterations):
        value = fn()
    elapsed = time.perf_counter_ns() - started
    if value is None:
        raise AssertionError("timed callable returned no sentinel")
    return elapsed / iterations


def _summary(values: list[float], unit: str) -> dict[str, Any]:
    ordered = sorted(values)
    p95_index = max(0, min(len(ordered) - 1, int(len(ordered) * 0.95 + 0.999) - 1))
    return {
        "unit": unit,
        "median": statistics.median(values),
        "min": min(values),
        "p95": ordered[p95_index],
    }


def _paired_cpu_series(
    head_fn: Callable[[], object],
    patched_fn: Callable[[], object],
    *,
    batch_iterations: int,
    warmup: int,
    repeat: int,
    series_count: int,
) -> list[dict[str, Any]]:
    functions = {"head": head_fn, "patched_default_off": patched_fn}
    rendered: list[dict[str, Any]] = []
    for series_index in range(series_count):
        start_order = "AB" if series_index % 2 == 0 else "BA"
        for pair_index in range(warmup):
            order = start_order if pair_index % 2 == 0 else (
                "BA" if start_order == "AB" else "AB"
            )
            names = (
                ("head", "patched_default_off")
                if order == "AB"
                else ("patched_default_off", "head")
            )
            for name in names:
                _measure_cpu_batch(functions[name], batch_iterations)
        raw: list[dict[str, Any]] = []
        values = {"head": [], "patched_default_off": []}
        for pair_index in range(repeat):
            order = start_order if pair_index % 2 == 0 else (
                "BA" if start_order == "AB" else "AB"
            )
            names = (
                ("head", "patched_default_off")
                if order == "AB"
                else ("patched_default_off", "head")
            )
            for position, name in enumerate(names):
                latency = _measure_cpu_batch(functions[name], batch_iterations)
                values[name].append(latency)
                raw.append(
                    {
                        "sequence": len(raw),
                        "pair_index": pair_index,
                        "position": position,
                        "order": order,
                        "implementation": name,
                        "ns_per_call": latency,
                    }
                )
        deltas = [
            patched - head
            for head, patched in zip(
                values["head"], values["patched_default_off"], strict=True
            )
        ]
        speedups = [
            head / patched
            for head, patched in zip(
                values["head"], values["patched_default_off"], strict=True
            )
        ]
        rendered.append(
            {
                "series_index": series_index,
                "start_order": start_order,
                "warmup_pairs": warmup,
                "repeat": repeat,
                "batch_iterations": batch_iterations,
                "raw_ordered_samples": raw,
                "head": _summary(values["head"], "ns_per_call"),
                "patched_default_off": _summary(
                    values["patched_default_off"], "ns_per_call"
                ),
                "paired_delta_ns": deltas,
                "median_delta_ns": statistics.median(deltas),
                "paired_speedups": speedups,
                "median_speedup": statistics.median(speedups),
            }
        )
    return rendered


def _cpu_mode(args: argparse.Namespace, sources: dict[str, Any], base_node: ast.FunctionDef) -> dict[str, Any]:
    import torch

    if torch.cuda.is_initialized():
        raise AssertionError("CPU preflight started with CUDA initialized")
    affinity_before = (
        sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else []
    )
    pinned_cpu = affinity_before[0] if affinity_before else None
    if pinned_cpu is not None:
        os.sched_setaffinity(0, {pinned_cpu})

    projection = _NoopProjection()
    sentinel = object()
    if _head_o_call(projection, sentinel) is not _patched_default_off_o_call(
        projection, sentinel
    ):
        raise AssertionError("default-off O-call controls differ")
    base_weight, patched_weight, base_fixture, patched_fixture = _weight_methods(
        base_node
    )

    old_gc = gc.isenabled()
    gc.disable()
    try:
        forward_series = _paired_cpu_series(
            lambda: _head_o_call(projection, sentinel),
            lambda: _patched_default_off_o_call(projection, sentinel),
            batch_iterations=args.cpu_iterations,
            warmup=args.warmup,
            repeat=args.cpu_repeat,
            series_count=args.series,
        )
        weight_series = _paired_cpu_series(
            lambda: (base_weight(*base_fixture), sentinel)[1],
            lambda: (patched_weight(*patched_fixture), sentinel)[1],
            batch_iterations=args.cpu_iterations,
            warmup=args.warmup,
            repeat=args.cpu_repeat,
            series_count=args.series,
        )
    finally:
        if old_gc:
            gc.enable()
        if affinity_before:
            os.sched_setaffinity(0, set(affinity_before))

    forward_max = max(max(0.0, item["median_delta_ns"]) for item in forward_series)
    weight_max = max(max(0.0, item["median_delta_ns"]) for item in weight_series)
    repositories = {
        "kernel_harness": {
            "path": str(args.kernel_harness_root),
            "head": _git(args.kernel_harness_root, "rev-parse", "HEAD"),
            "status": _git(
                args.kernel_harness_root, "status", "--porcelain"
            ).splitlines(),
        },
        "sglang": {
            "path": str(args.sglang_root),
            "head": _git(args.sglang_root, "rev-parse", "HEAD"),
            "status": _git(args.sglang_root, "status", "--porcelain").splitlines(),
        },
    }
    repositories_clean = all(
        not repository["status"] for repository in repositories.values()
    )
    cpu_pass = (
        forward_max <= args.forward_budget_ns
        and weight_max <= args.weight_budget_ns
        and not torch.cuda.is_initialized()
        and repositories_clean
    )
    return {
        "schema": SCHEMA,
        "mode": "cpu",
        "created_utc": _utc_now(),
        "sources": sources,
        "repositories": repositories,
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "affinity_before": affinity_before,
            "pinned_cpu": pinned_cpu,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
            "cuda_initialized_after": torch.cuda.is_initialized(),
        },
        "controls": {
            "forward_mla_default_off_branch": {
                "identity": "unmodified direct O call vs patched missing-marker branch",
                "series": forward_series,
                "absolute_budget_ns": args.forward_budget_ns,
                "max_positive_series_median_delta_ns": forward_max,
                "pass": forward_max <= args.forward_budget_ns,
            },
            "weight_processing_identity_check": {
                "identity": (
                    "exact unmodified vs patched process_weights_after_loading_block_quant "
                    "with the shared requant body stubbed"
                ),
                "series": weight_series,
                "absolute_budget_ns": args.weight_budget_ns,
                "max_positive_series_median_delta_ns": weight_max,
                "pass": weight_max <= args.weight_budget_ns,
            },
        },
        "aggregate": {
            "pass": cpu_pass,
            "cuda_initialized": torch.cuda.is_initialized(),
            "repositories_clean": repositories_clean,
        },
    }


class _GpuProjection:
    __slots__ = ("layer",)

    def __init__(self, layer: Any) -> None:
        self.layer = layer

    def __call__(self, value: Any) -> tuple[Any, None]:
        return self.layer.quant_method.apply(self.layer, value), None


def _measure_gpu_batch(torch: Any, device: Any, fn: Callable[[], Any], calls: int) -> float:
    torch.cuda.synchronize(device)
    started = time.perf_counter_ns()
    result = None
    for _ in range(calls):
        result = fn()
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter_ns() - started
    if result is None:
        raise AssertionError("GPU control produced no result")
    return elapsed / calls / 1.0e6


def _paired_gpu_series(
    torch: Any,
    device: Any,
    head_fn: Callable[[], Any],
    patched_fn: Callable[[], Any],
    *,
    calls_per_sample: int,
    warmup: int,
    repeat: int,
    series_count: int,
    artifacts: list[Path],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    from serving_native.contract_v2 import runtime_state_delta, runtime_state_snapshot

    functions = {"head": head_fn, "patched_default_off": patched_fn}
    rendered: list[dict[str, Any]] = []
    observations: list[dict[str, Any]] = []
    for series_index in range(series_count):
        start_order = "AB" if series_index % 2 == 0 else "BA"
        for pair_index in range(warmup):
            order = start_order if pair_index % 2 == 0 else (
                "BA" if start_order == "AB" else "AB"
            )
            names = (
                ("head", "patched_default_off")
                if order == "AB"
                else ("patched_default_off", "head")
            )
            for name in names:
                _measure_gpu_batch(
                    torch, device, functions[name], calls_per_sample
                )
        before = runtime_state_snapshot(artifacts)
        raw: list[dict[str, Any]] = []
        values = {"head": [], "patched_default_off": []}
        for pair_index in range(repeat):
            order = start_order if pair_index % 2 == 0 else (
                "BA" if start_order == "AB" else "AB"
            )
            names = (
                ("head", "patched_default_off")
                if order == "AB"
                else ("patched_default_off", "head")
            )
            for position, name in enumerate(names):
                latency = _measure_gpu_batch(
                    torch, device, functions[name], calls_per_sample
                )
                values[name].append(latency)
                raw.append(
                    {
                        "sequence": len(raw),
                        "pair_index": pair_index,
                        "position": position,
                        "order": order,
                        "implementation": name,
                        "latency_ms_per_call": latency,
                    }
                )
        after = runtime_state_snapshot(artifacts)
        observation = runtime_state_delta(
            before,
            after,
            phase=f"default_off_control_series_{series_index}",
        )
        observations.append(observation)
        speedups = [
            head / patched
            for head, patched in zip(
                values["head"], values["patched_default_off"], strict=True
            )
        ]
        rendered.append(
            {
                "series_index": series_index,
                "start_order": start_order,
                "warmup_pairs": warmup,
                "repeat": repeat,
                "calls_per_sample": calls_per_sample,
                "raw_ordered_samples": raw,
                "head": _summary(values["head"], "ms_per_call"),
                "patched_default_off": _summary(
                    values["patched_default_off"], "ms_per_call"
                ),
                "paired_speedups": speedups,
                "median_speedup": statistics.median(speedups),
            }
        )
    return rendered, observations


def _capture_control(torch: Any, device: Any, fn: Callable[[], Any], label: str) -> tuple[Any, Any, dict[str, Any]]:
    from serving_native.contract_v2 import inspect_cuda_graph

    stream = torch.cuda.Stream(device=device)
    current = torch.cuda.current_stream(device)
    stream.wait_stream(current)
    with torch.cuda.stream(stream):
        for _ in range(3):
            fn()
    stream.synchronize()
    current.wait_stream(stream)
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(graph, stream=stream):
        output = fn()
    stream.synchronize()
    current.wait_stream(stream)
    details = inspect_cuda_graph(int(graph.raw_cuda_graph()))
    details.update(
        {
            "label": label,
            "raw_graph_handle": int(graph.raw_cuda_graph()),
            "stream_id": int(stream.cuda_stream),
            "default_stream_id": int(torch.cuda.default_stream(device).cuda_stream),
            "non_default_stream": int(stream.cuda_stream)
            != int(torch.cuda.default_stream(device).cuda_stream),
        }
    )
    return graph, output, details


def _gpu_mode(
    args: argparse.Namespace,
    sources: dict[str, Any],
    cpu_control: dict[str, Any],
) -> dict[str, Any]:
    if not cpu_control.get("aggregate", {}).get("pass"):
        raise AssertionError("CPU default-off control did not pass")
    if os.environ.get("SGLANG_OPT_GLM52_ATTN_O_DECODE_DIRECT_NK", "0") != "0":
        raise AssertionError("GPU default-off control requires the task flag off")

    import torch

    from serving_native.contract_v2 import (
        clock_sample,
        collect_hardware_provenance,
        profile_cuda_callable,
    )
    from serving_native.runner import Runtime
    from serving_native.workloads import get_workload

    buckets: dict[str, Any] = {}
    hardware = None
    clocks: list[dict[str, Any]] = []
    keepalive: list[Any] = []
    for m in (16, 32):
        runtime = Runtime(get_workload(f"linear_attn_o_apply_decode_m{m}"))
        try:
            inputs = runtime.build_inputs()
            layer = inputs["stock_layer"]
            projection = _GpuProjection(layer)
            if hasattr(projection, MARKER):
                raise AssertionError("default-off projection unexpectedly marked")
            x = inputs["x_bf16"]

            def head_call(projection: Any = projection, x: Any = x) -> Any:
                return _head_o_call(projection, x)

            def patched_call(projection: Any = projection, x: Any = x) -> Any:
                return _patched_default_off_o_call(projection, x)

            for _ in range(5):
                head_call()
                patched_call()
            torch.cuda.synchronize(runtime.device)
            head_output = head_call()
            patched_output = patched_call()
            torch.cuda.synchronize(runtime.device)
            output_exact = torch.equal(head_output, patched_output)
            if not output_exact:
                raise AssertionError(f"M{m} default-off output mismatch")

            head_profile = profile_cuda_callable(torch, head_call)
            patched_profile = profile_cuda_callable(torch, patched_call)
            profile_equal = (
                len(head_profile["events"]) == len(patched_profile["events"])
                and head_profile["kernel_identities"]
                == patched_profile["kernel_identities"]
            )
            if not profile_equal:
                raise AssertionError(f"M{m} default-off profiler mismatch")

            head_graph, head_graph_output, head_graph_details = _capture_control(
                torch, runtime.device, head_call, "unmodified_head"
            )
            patched_graph, patched_graph_output, patched_graph_details = _capture_control(
                torch, runtime.device, patched_call, "patched_default_off"
            )
            keepalive.extend((head_graph, patched_graph, head_graph_output, patched_graph_output))
            graph_equal = (
                head_graph_details["node_count"]
                == patched_graph_details["node_count"]
                and head_graph_details["node_type_counts"]
                == patched_graph_details["node_type_counts"]
                and head_graph_details["kernel_identities"]
                == patched_graph_details["kernel_identities"]
                and not head_graph_details["forbidden_nodes"]
                and not patched_graph_details["forbidden_nodes"]
                and head_graph_details["non_default_stream"]
                and patched_graph_details["non_default_stream"]
            )
            if not graph_equal:
                raise AssertionError(f"M{m} default-off graph mismatch")

            series, observations = _paired_gpu_series(
                torch,
                runtime.device,
                head_call,
                patched_call,
                calls_per_sample=args.calls_per_sample,
                warmup=args.warmup,
                repeat=args.gpu_repeat,
                series_count=args.series,
                artifacts=[Path(__file__).resolve()],
            )
            no_jit = all(
                observation.get("clean") is True for observation in observations
            )
            all_series_non_regressing = all(
                item["median_speedup"] >= args.gpu_min_speedup for item in series
            )
            if hardware is None:
                hardware = collect_hardware_provenance(torch, runtime.device)
                clocks.append(clock_sample())
            buckets[f"m{m}"] = {
                "m": m,
                "series": series,
                "minimum_series_speedup": args.gpu_min_speedup,
                "all_series_non_regressing": all_series_non_regressing,
                "output_exact": output_exact,
                "profiler": {
                    "head": head_profile,
                    "patched_default_off": patched_profile,
                    "equal": profile_equal,
                },
                "graphs": {
                    "head": head_graph_details,
                    "patched_default_off": patched_graph_details,
                    "equal": graph_equal,
                },
                "jit_observations": observations,
                "no_jit_or_import_activity_during_timing": no_jit,
                "pass": (
                    all_series_non_regressing
                    and output_exact
                    and profile_equal
                    and graph_equal
                    and no_jit
                ),
            }
        finally:
            runtime.close()
    clocks.append(clock_sample())
    if hardware is None:
        raise AssertionError("GPU hardware provenance missing")
    hardware["clock_samples"] = clocks
    aggregate_pass = all(bucket["pass"] for bucket in buckets.values())
    return {
        "schema": SCHEMA,
        "mode": "gpu",
        "created_utc": _utc_now(),
        "sources": sources,
        "cpu_control": {
            "path": str(args.cpu_control.resolve()),
            "sha256": _sha256_path(args.cpu_control),
            "pass": True,
        },
        "repositories": {
            "kernel_harness": {
                "path": str(args.kernel_harness_root),
                "head": _git(args.kernel_harness_root, "rev-parse", "HEAD"),
                "status": _git(
                    args.kernel_harness_root,
                    "status",
                    "--porcelain",
                ).splitlines(),
            },
            "sglang": {
                "path": str(args.sglang_root),
                "head": _git(args.sglang_root, "rev-parse", "HEAD"),
                "status": _git(args.sglang_root, "status", "--porcelain").splitlines(),
            },
        },
        "environment": {
            "task_flag": os.environ.get(
                "SGLANG_OPT_GLM52_ATTN_O_DECODE_DIRECT_NK", ""
            ),
            "legacy_flag": os.environ.get("SGLANG_GLM52_OPT", ""),
            "jit_cache": os.environ.get("DG_JIT_CACHE_DIR", ""),
        },
        "hardware": hardware,
        "buckets": buckets,
        "aggregate": {
            "pass": aggregate_pass,
            "production_default": "off",
            "identity": "unmodified HEAD O-call statement vs patched default-off branch",
        },
    }


def audit_result(document: dict[str, Any], *, verify_files: bool = True) -> dict[str, Any]:
    errors: list[str] = []
    if document.get("schema") != SCHEMA:
        errors.append("schema mismatch")
    mode = document.get("mode")
    if mode not in ("cpu", "gpu"):
        errors.append("mode must be cpu or gpu")
    sources = document.get("sources", {})
    if sources.get("base_commit") != BASE_COMMIT:
        errors.append("unmodified HEAD identity mismatch")
    for key in ("forward_mla", "fp8", "fp8_utils"):
        if not isinstance(sources.get(key), dict):
            errors.append(f"missing source record {key}")
    if not isinstance(sources.get("control_harness"), dict):
        errors.append("missing control harness identity")
    if document.get("aggregate", {}).get("pass") is not True:
        errors.append("aggregate pass is false")
    if mode == "cpu":
        if document.get("environment", {}).get("cuda_initialized_after") is not False:
            errors.append("CPU control initialized CUDA")
        if document.get("aggregate", {}).get("repositories_clean") is not True:
            errors.append("CPU control repositories were dirty")
        controls = document.get("controls", {})
        for name in (
            "forward_mla_default_off_branch",
            "weight_processing_identity_check",
        ):
            control = controls.get(name, {})
            if control.get("pass") is not True:
                errors.append(f"{name} failed")
            series = control.get("series", [])
            if len(series) != 3:
                errors.append(f"{name} series count mismatch")
            for index, item in enumerate(series):
                if item.get("start_order") != ("AB" if index % 2 == 0 else "BA"):
                    errors.append(f"{name} series order mismatch")
                repeat = item.get("repeat")
                if len(item.get("raw_ordered_samples", [])) != 2 * repeat:
                    errors.append(f"{name} raw sample count mismatch")
    elif mode == "gpu":
        if document.get("environment", {}).get("task_flag") != "0":
            errors.append("task feature was not default-off")
        cpu = document.get("cpu_control", {})
        cpu_path = Path(cpu.get("path", ""))
        if verify_files:
            if not cpu_path.is_file():
                errors.append("CPU control artifact missing")
            elif _sha256_path(cpu_path) != cpu.get("sha256"):
                errors.append("CPU control artifact hash mismatch")
        repositories = document.get("repositories", {})
        if any(
            repository.get("status")
            for repository in repositories.values()
            if isinstance(repository, dict)
        ):
            errors.append("GPU control repositories were dirty")
        kh_head = repositories.get("kernel_harness", {}).get("head", "")
        kh_root = Path(repositories.get("kernel_harness", {}).get("path", ""))
        if (
            not kh_root.is_dir()
            or subprocess.run(
                ["git", "-C", str(kh_root), "merge-base", "--is-ancestor", V2_COMMIT, kh_head],
                check=False,
                capture_output=True,
            ).returncode
            != 0
        ):
            errors.append("exact task00 commit is not an ancestor")
        for name in ("m16", "m32"):
            bucket = document.get("buckets", {}).get(name, {})
            if bucket.get("pass") is not True:
                errors.append(f"{name} failed")
            if bucket.get("output_exact") is not True:
                errors.append(f"{name} output mismatch")
            if bucket.get("profiler", {}).get("equal") is not True:
                errors.append(f"{name} profiler mismatch")
            if bucket.get("graphs", {}).get("equal") is not True:
                errors.append(f"{name} graph mismatch")
            series = bucket.get("series", [])
            if len(series) != 3:
                errors.append(f"{name} series count mismatch")
            minimum = bucket.get("minimum_series_speedup")
            for index, item in enumerate(series):
                if item.get("start_order") != ("AB" if index % 2 == 0 else "BA"):
                    errors.append(f"{name} series order mismatch")
                if item.get("median_speedup", 0.0) < minimum:
                    errors.append(f"{name} series regression")
                repeat = item.get("repeat")
                if len(item.get("raw_ordered_samples", [])) != 2 * repeat:
                    errors.append(f"{name} raw sample count mismatch")
    return {
        "valid": not errors,
        "schema": document.get("schema"),
        "mode": mode,
        "errors": errors,
    }


def main() -> int:
    here = Path(__file__).resolve()
    default_root = here.parents[3]
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("cpu", "gpu"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--kernel-harness-root", type=Path, default=default_root
    )
    parser.add_argument(
        "--sglang-root", type=Path, default=default_root.parent / "sglang"
    )
    parser.add_argument("--cpu-control", type=Path)
    parser.add_argument("--series", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--cpu-repeat", type=int, default=30)
    parser.add_argument("--cpu-iterations", type=int, default=100_000)
    parser.add_argument("--forward-budget-ns", type=float, default=250.0)
    parser.add_argument("--weight-budget-ns", type=float, default=1_000.0)
    parser.add_argument("--gpu-repeat", type=int, default=20)
    parser.add_argument("--calls-per-sample", type=int, default=10)
    parser.add_argument("--gpu-min-speedup", type=float, default=0.97)
    args = parser.parse_args()
    args.kernel_harness_root = args.kernel_harness_root.resolve()
    args.sglang_root = args.sglang_root.resolve()
    if args.series != 3:
        raise SystemExit("default-off control fixes exactly three series")
    if args.mode == "gpu" and args.cpu_control is None:
        raise SystemExit("--cpu-control is required in GPU mode")

    sys.path.insert(0, str(args.sglang_root / "python"))
    sys.path.insert(0, str(args.kernel_harness_root))
    sources, base_node = _source_contract(args.sglang_root)
    if args.mode == "cpu":
        document = _cpu_mode(args, sources, base_node)
    else:
        cpu_control = json.loads(args.cpu_control.read_text())
        cpu_audit = audit_result(cpu_control)
        if not cpu_audit["valid"]:
            raise AssertionError(cpu_audit["errors"])
        document = _gpu_mode(args, sources, cpu_control)
    audit = audit_result(document)
    if not audit["valid"]:
        raise AssertionError(audit["errors"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n")
    print(json.dumps(document["aggregate"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
