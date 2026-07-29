#!/usr/bin/env python3
"""GPU correctness, graph, and code-generation probe for one Task 31 tactic."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
KERNEL_HARNESS_ROOT = HERE.parent
if str(KERNEL_HARNESS_ROOT) not in sys.path:
    sys.path.insert(0, str(KERNEL_HARNESS_ROOT))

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
    _validate_graph_replicas,
)
from serving_native.task31_ready import verify_ready
from serving_native.workloads import get_workload

PROFILE_ID = "task31-b200-cublas-noaux-v1"
TACTICS = ("A", "B", "C", "D")
PATTERNS = (
    "random",
    "zero",
    "ramp",
    "alternating_sign",
    "small_finite",
    "large_finite",
    "exact_tie",
    "near_tie",
)
RTOL = 2e-2
ATOL = 2e-2


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _file_record(path: Path) -> dict[str, Any]:
    resolved = path.resolve(strict=True)
    return {
        "path": str(resolved),
        "size_bytes": resolved.stat().st_size,
        "sha256": _sha256(resolved),
    }


def _require_environment(
    *,
    m: int,
    tactic: str,
    codegen_dir: Path | None,
    warm_cache: bool,
) -> None:
    expected = {
        "SGLANG_OPT_BF16_FP32_GEMM_ALGO": "cublas",
        "SGLANG_GLM52_ROUTER_LOGIT_GEMM_PROFILE": PROFILE_ID,
        "SGLANG_GLM52_ROUTER_LOGIT_GEMM_TACTICS": f"m{m}={tactic}",
        "TASK31_ROUTER_TACTIC": tactic,
        "CUTE_DSL_ARCH": "sm_100a",
        "CUTE_DSL_NO_CACHE": "0",
        "CUTE_DSL_DISABLE_FILE_CACHING": "0",
        "CUTE_DSL_ENABLE_TVM_FFI": "0",
        "CUTE_DSL_LINEINFO": "0",
        "CUTE_EXPERIMENTAL_DSL_ARCH": "sm_100a",
        "CUTE_EXPERIMENTAL_DSL_NO_CACHE": "0",
        "CUTE_EXPERIMENTAL_DSL_DISABLE_FILE_CACHING": "0",
        "CUTE_EXPERIMENTAL_DSL_ENABLE_TVM_FFI": "0",
        "CUTE_EXPERIMENTAL_DSL_LINEINFO": "0",
    }
    mismatches = {
        name: {"expected": value, "actual": os.environ.get(name)}
        for name, value in expected.items()
        if os.environ.get(name) != value
    }
    if mismatches:
        raise RuntimeError(f"Task31 controlled environment drifted: {mismatches}")
    for name in (
        "CUTE_DSL_CACHE_DIR",
        "CUTE_EXPERIMENTAL_DSL_CACHE_DIR",
        "TRITON_CACHE_DIR",
        "TORCH_EXTENSIONS_DIR",
        "TORCHINDUCTOR_CACHE_DIR",
        "CUDA_CACHE_PATH",
    ):
        value = os.environ.get(name)
        if not value or not Path(value).is_absolute():
            raise RuntimeError(f"Task31 {name} is not an absolute local cache path")
    keep = os.environ.get("CUTE_EXPERIMENTAL_DSL_KEEP", "")
    dump = os.environ.get("CUTE_EXPERIMENTAL_DSL_DUMP_DIR")
    if warm_cache:
        if keep or dump:
            raise RuntimeError("Task31 warm-cache mode forbids CuTe dump/keep controls")
    else:
        if set(keep.split(",")) != {"ir", "ptx", "cubin"}:
            raise RuntimeError(
                "Task31 proof requires CUTE_EXPERIMENTAL_DSL_KEEP=ir,ptx,cubin"
            )
        if codegen_dir is None or not dump:
            raise RuntimeError("Task31 proof requires an exact CuTe dump directory")
        if Path(dump).resolve() != codegen_dir.resolve():
            raise RuntimeError(
                "Task31 CuTe dump directory does not match --codegen-dir"
            )
    if os.environ.get("CUTE_DSL_KEEP") or os.environ.get("CUTE_DSL_DUMP_DIR"):
        raise RuntimeError(
            "Task31 proof forbids artifact controls on the non-experimental DSL"
        )
    if "sglang.jit_kernel.dsv4.gemm" in sys.modules:
        raise RuntimeError("Task31 SGLang GEMM was imported before environment freeze")


def _load_exact_candidate(
    *,
    ready_path: Path,
    m: int,
    tactic: str,
) -> Any:
    ready = verify_ready(ready_path)
    candidate = _load_candidate(str(ready["candidate"]["path"]))
    assert candidate is not None
    configuration = candidate.__candidate_configuration__
    if (
        configuration.get("tactic") != tactic
        or configuration.get("stock_algorithm") != "cublas"
        or set(configuration) != {"tactic", "stock_algorithm", "distribution_trees"}
    ):
        raise RuntimeError("Task31 candidate configuration does not close")
    expected_lane = {
        "task": f"router_logit_gemm_decode_m{m}_leaf",
        "execution_mode": "eager",
    }
    if expected_lane not in ready["lanes"]:
        raise RuntimeError("Task31 READY does not contain the requested bucket")
    return ready, candidate


def _pattern_inputs(runtime: Runtime, pattern: str) -> dict[str, Any]:
    torch = runtime.torch
    m = int(runtime.workload.params["m"])
    n = int(runtime.workload.params["n"])
    k = int(runtime.workload.params["k"])
    generator = torch.Generator(device=runtime.device)
    generator.manual_seed(20260731 + m * 101 + PATTERNS.index(pattern))

    if pattern == "random":
        x = torch.randn(
            (m, k),
            device=runtime.device,
            dtype=torch.bfloat16,
            generator=generator,
        )
        weight = torch.randn(
            (n, k),
            device=runtime.device,
            dtype=torch.bfloat16,
            generator=generator,
        ) * (k**-0.5)
        correction_bias = (
            torch.randn(
                (n,),
                device=runtime.device,
                dtype=torch.float32,
                generator=generator,
            )
            * 0.01
        )
    elif pattern == "zero":
        x = torch.zeros((m, k), device=runtime.device, dtype=torch.bfloat16)
        weight = torch.zeros((n, k), device=runtime.device, dtype=torch.bfloat16)
        correction_bias = torch.zeros((n,), device=runtime.device, dtype=torch.float32)
    elif pattern == "ramp":
        base = torch.linspace(
            -1.0,
            1.0,
            k,
            device=runtime.device,
            dtype=torch.float32,
        ).to(torch.bfloat16)
        rows = torch.linspace(
            0.25,
            1.0,
            m,
            device=runtime.device,
            dtype=torch.float32,
        ).to(torch.bfloat16)
        experts = torch.linspace(
            -0.02,
            0.02,
            n,
            device=runtime.device,
            dtype=torch.float32,
        ).to(torch.bfloat16)
        x = (rows[:, None] * base[None, :]).contiguous()
        weight = (experts[:, None] * base[None, :]).contiguous()
        correction_bias = torch.linspace(
            -0.01,
            0.01,
            n,
            device=runtime.device,
            dtype=torch.float32,
        )
    elif pattern == "alternating_sign":
        signs = (torch.arange(k, device=runtime.device) & 1).float().mul_(2).sub_(1)
        row_signs = (torch.arange(m, device=runtime.device) & 1).float().mul_(2).sub_(1)
        expert_signs = (
            (torch.arange(n, device=runtime.device) & 1).float().mul_(2).sub_(1)
        )
        x = (row_signs[:, None] * signs[None, :]).to(torch.bfloat16).contiguous()
        weight = (
            (expert_signs[:, None] * signs[None, :] * (k**-0.5))
            .to(torch.bfloat16)
            .contiguous()
        )
        correction_bias = torch.linspace(
            -0.03,
            0.03,
            n,
            device=runtime.device,
            dtype=torch.float32,
        )
    elif pattern in {"small_finite", "large_finite"}:
        scale = 2.0**-8 if pattern == "small_finite" else 4.0
        x = (
            torch.randn(
                (m, k),
                device=runtime.device,
                dtype=torch.bfloat16,
                generator=generator,
            )
            * scale
        )
        weight = torch.randn(
            (n, k),
            device=runtime.device,
            dtype=torch.bfloat16,
            generator=generator,
        ) * (scale * k**-0.5)
        correction_bias = torch.linspace(
            -0.02,
            0.02,
            n,
            device=runtime.device,
            dtype=torch.float32,
        )
    else:
        x = torch.randn(
            (m, k),
            device=runtime.device,
            dtype=torch.bfloat16,
            generator=generator,
        )
        base = torch.randn(
            (1, k),
            device=runtime.device,
            dtype=torch.bfloat16,
            generator=generator,
        ) * (k**-0.5)
        weight = base.expand(n, k).clone()
        correction_bias = torch.zeros((n,), device=runtime.device, dtype=torch.float32)
        if pattern == "near_tie":
            x[:, 0] = 1
            weight[:, 0] += (
                torch.arange(
                    n,
                    device=runtime.device,
                    dtype=torch.float32,
                )
                * (2.0**-10)
            ).to(torch.bfloat16)
    return {
        "x": x.contiguous(),
        "weight": weight.contiguous(),
        "correction_bias": correction_bias.contiguous(),
    }


def _observed_logits(result: Any) -> Any:
    observed = result.observed
    return observed["router_logits"] if isinstance(observed, dict) else observed


def _ordered_float32(value: Any) -> Any:
    import torch

    bits = value.contiguous().view(torch.int32).to(torch.int64)
    magnitude = bits.bitwise_and(0x7FFFFFFF)
    return torch.where(
        bits < 0,
        0x80000000 - magnitude,
        0x80000000 + magnitude,
    )


def _numeric_metrics(reference: Any, candidate: Any, oracle: Any) -> dict[str, Any]:
    import torch

    if not (
        torch.isfinite(reference).all()
        and torch.isfinite(candidate).all()
        and torch.isfinite(oracle).all()
    ):
        raise RuntimeError("Task31 numeric probe produced a non-finite value")
    if not torch.allclose(reference, candidate, rtol=RTOL, atol=ATOL):
        raise RuntimeError(
            "Task31 candidate logits exceed the stock correctness tolerance"
        )
    oracle_gpu = oracle.to(device=reference.device, dtype=torch.float32)
    if not torch.allclose(reference, oracle_gpu, rtol=RTOL, atol=ATOL):
        raise RuntimeError("Task31 cublas logits exceed the FP64-oracle tolerance")
    if not torch.allclose(candidate, oracle_gpu, rtol=RTOL, atol=ATOL):
        raise RuntimeError("Task31 candidate logits exceed the FP64-oracle tolerance")

    absolute = (reference - candidate).abs()
    denominator = reference.abs().clamp_min(torch.finfo(torch.float32).tiny)
    ulp = (_ordered_float32(reference) - _ordered_float32(candidate)).abs()
    return {
        "max_abs_candidate_vs_stock": float(absolute.max().item()),
        "max_rel_candidate_vs_stock": float((absolute / denominator).max().item()),
        "max_ulp_candidate_vs_stock": int(ulp.max().item()),
        "max_abs_stock_vs_fp64_oracle": float(
            (reference - oracle_gpu).abs().max().item()
        ),
        "max_abs_candidate_vs_fp64_oracle": float(
            (candidate - oracle_gpu).abs().max().item()
        ),
        "rtol": RTOL,
        "atol": ATOL,
    }


def _output_contract(logits: Any, inputs: dict[str, Any]) -> dict[str, Any]:
    import torch

    expected_shape = (int(inputs["x"].shape[0]), 256)
    if (
        logits.dtype != torch.float32
        or tuple(logits.shape) != expected_shape
        or tuple(logits.stride()) != (256, 1)
        or logits.storage_offset() != 0
        or not logits.is_contiguous()
        or logits._base is not None
        or int(logits.data_ptr())
        in {int(inputs["x"].data_ptr()), int(inputs["weight"].data_ptr())}
    ):
        raise RuntimeError("Task31 candidate violated output ownership/layout ABI")
    return {
        "shape": list(logits.shape),
        "stride": list(logits.stride()),
        "dtype": str(logits.dtype),
        "storage_offset": int(logits.storage_offset()),
        "contiguous": bool(logits.is_contiguous()),
        "owns_storage": logits._base is None,
        "distinct_from_inputs": True,
    }


def _pattern_correctness(
    runtime: Runtime,
    candidate: Any,
) -> list[dict[str, Any]]:
    import torch

    records: list[dict[str, Any]] = []
    runtime.accounting.phase = "adversarial_correctness"
    for pattern in PATTERNS:
        inputs = _pattern_inputs(runtime, pattern)
        runtime._active_inputs = inputs
        reference = runtime.reference(inputs)
        candidate_result = _candidate_result(candidate, inputs, runtime)
        torch.cuda.synchronize(runtime.device)
        reference_logits = _observed_logits(reference)
        candidate_logits = _observed_logits(candidate_result)
        oracle = (
            inputs["x"].cpu().to(torch.float64)
            @ inputs["weight"].cpu().to(torch.float64).t()
        )
        metrics = _numeric_metrics(reference_logits, candidate_logits, oracle)
        contract = _output_contract(candidate_logits, inputs)
        reference_observed = reference.observed
        candidate_observed = candidate_result.observed
        assert isinstance(reference_observed, dict)
        assert isinstance(candidate_observed, dict)
        if not torch.equal(
            reference_observed["topk_ids"],
            candidate_observed["topk_ids"],
        ):
            raise RuntimeError(f"Task31 {pattern} changed exact TopK IDs/order")
        tie_policy = None
        if pattern == "exact_tie":
            expected_ids = torch.arange(
                8,
                device=runtime.device,
                dtype=torch.int32,
            ).expand(int(inputs["x"].shape[0]), 8)
            if not torch.equal(reference_observed["topk_ids"], expected_ids):
                raise RuntimeError(
                    "Task31 stock exact-tie routing did not preserve "
                    "lowest-expert-ID order"
                )
            tie_policy = "lowest-expert-id-order"
        if not torch.allclose(
            reference_observed["topk_weights"],
            candidate_observed["topk_weights"],
            rtol=RTOL,
            atol=ATOL,
        ):
            raise RuntimeError(f"Task31 {pattern} changed routed TopK weights")
        records.append(
            {
                "pattern": pattern,
                "logits": metrics,
                "output_contract": contract,
                "topk_ids_exact": True,
                "topk_order_exact": True,
                "topk_weights_tolerance_passed": True,
                "tie_policy": tie_policy,
            }
        )
    return records


def _event_names(profile: dict[str, Any]) -> list[str]:
    return [
        str(event["name"])
        for event in profile["events"]
        if isinstance(event, dict) and isinstance(event.get("name"), str)
    ]


def _is_stock_main(name: str) -> bool:
    lowered = name.lower()
    return (
        any(token in lowered for token in ("nvjet", "gemm", "sgemm", "mma"))
        and "reduce" not in lowered
    )


def _is_stock_splitk_reduce(name: str) -> bool:
    lowered = name.lower()
    return "splitk" in lowered and "reduce" in lowered


def _is_candidate_gemm(name: str) -> bool:
    lowered = name.lower()
    return any(token in lowered for token in ("cutlass", "cute", "tgv")) and any(
        token in lowered for token in ("gemm", "kernel")
    )


def _validate_substitution(
    reference: list[str],
    candidate: list[str],
    *,
    boundary: str,
    label: str,
) -> dict[str, list[int]]:
    if (
        len(reference) < 2
        or not _is_stock_main(reference[0])
        or not _is_stock_splitk_reduce(reference[1])
    ):
        raise RuntimeError(
            f"Task31 {label} stock target is not GEMM plus split-K reduction: "
            f"{reference}"
        )
    if not candidate or not _is_candidate_gemm(candidate[0]):
        raise RuntimeError(
            f"Task31 {label} candidate target is not one CuTe/CUTLASS GEMM: {candidate}"
        )
    if boundary == "leaf":
        if len(reference) != 2 or len(candidate) != 1:
            raise RuntimeError(
                f"Task31 {label} leaf target-subgraph counts drifted: "
                f"{len(reference)} != 2 and {len(candidate)} != 1"
            )
    elif len(reference) != len(candidate) + 1 or reference[2:] != candidate[1:]:
        raise RuntimeError(
            f"Task31 {label} non-target region suffix drifted: "
            f"{reference[2:]} != {candidate[1:]}"
        )
    return {"reference": [0, 1], "candidate": [0]}


def _graph_signature(details: dict[str, Any]) -> list[tuple[Any, ...]]:
    return [
        (
            node.get("type"),
            node.get("kernel"),
            tuple(node.get("grid", ())),
            tuple(node.get("block", ())),
            node.get("shared_memory_bytes"),
        )
        for node in details["nodes"]
    ]


def _boundary_proof(
    runtime: Runtime,
    candidate: Any,
    *,
    graph_preflight: bool,
) -> tuple[dict[str, Any], bool]:
    boundary = str(runtime.workload.params["boundary"])
    inputs = runtime.build_inputs()
    runtime._active_inputs = inputs
    reference_fn = lambda: runtime.reference(inputs)
    candidate_fn = lambda: _candidate_result(candidate, inputs, runtime)

    runtime.accounting.phase = f"{boundary}_preflight_correctness"
    reference = _correctness_snapshot(runtime, inputs, reference_fn)
    candidate_result = _correctness_snapshot(runtime, inputs, candidate_fn)
    _compare(reference, candidate_result)

    runtime.accounting.phase = f"{boundary}_eager_profile"
    runtime.prepare_inputs(inputs)
    reference_profile = profile_cuda_callable(runtime.torch, reference_fn)
    runtime.prepare_inputs(inputs)
    candidate_profile = profile_cuda_callable(runtime.torch, candidate_fn)
    eager_targets = _validate_substitution(
        _event_names(reference_profile),
        _event_names(candidate_profile),
        boundary=boundary,
        label=f"{boundary} eager",
    )

    if not graph_preflight:
        _graph_runtime_preflight(runtime)
        graph_preflight = True
    reference_graph, reference_observation = _capture_one_graph(
        runtime,
        inputs,
        reference_fn,
        implementation="reference",
        capture_id=f"task31:{boundary}:reference",
        candidate_artifacts=_candidate_artifacts(candidate),
    )
    candidate_graph, candidate_observation = _capture_one_graph(
        runtime,
        inputs,
        candidate_fn,
        implementation="candidate",
        capture_id=f"task31:{boundary}:candidate",
        candidate_artifacts=_candidate_artifacts(candidate),
    )
    if not reference_observation["clean"] or not candidate_observation["clean"]:
        raise RuntimeError("Task31 capture performed JIT/import/artifact work")
    _validate_graph_replicas(
        runtime,
        inputs,
        reference_fn,
        reference,
        [reference_graph, candidate_graph],
    )
    replay_proofs = (
        "stable_input_pointers",
        "stable_output_pointers",
        "input_mutation_replayed",
        "output_poison_replayed",
        "deterministic_replay",
        "approved_tolerance_passed",
    )
    for replica in (reference_graph, candidate_graph):
        details = replica.details
        if (
            graph_forbidden_nodes(details["nodes"])
            or details["node_type_counts"] != graph_node_type_counts(details["nodes"])
            or details["kernel_identities"] != graph_kernel_identities(details["nodes"])
            or not all(details.get(name) is True for name in replay_proofs)
        ):
            raise RuntimeError("Task31 graph topology self-audit failed")
    reference_signature = _graph_signature(reference_graph.details)
    candidate_signature = _graph_signature(candidate_graph.details)
    graph_targets = _validate_substitution(
        graph_kernel_identities(reference_graph.details["nodes"]),
        graph_kernel_identities(candidate_graph.details["nodes"]),
        boundary=boundary,
        label=f"{boundary} graph",
    )
    if eager_targets != graph_targets:
        raise RuntimeError("Task31 eager and graph target subgraphs differ")
    if reference_signature[2:] != candidate_signature[1:]:
        raise RuntimeError(f"Task31 {boundary} non-target graph suffix drifted")
    return (
        {
            "boundary": boundary,
            "correctness": "pass",
            "eager": {
                "reference": reference_profile,
                "candidate": candidate_profile,
                "target_kernel_indices": eager_targets,
            },
            "cuda_graph": {
                "reference": reference_graph.details,
                "candidate": candidate_graph.details,
                "target_kernel_indices": graph_targets,
            },
        },
        graph_preflight,
    )


def _materialize_cute_artifacts(
    codegen_dir: Path,
    *,
    compile_cache: Mapping[object, object] | None = None,
) -> dict[str, Any]:
    """Close compiler dumps against the one in-memory CuTe compiled object."""

    if compile_cache is None:
        module = sys.modules.get("sglang.jit_kernel.cutedsl_glm52_router_logit_gemm")
        if module is None:
            raise RuntimeError("Task31 CuTe implementation module is not loaded")
        compile_cache = getattr(module, "_COMPILE_CACHE", None)
    if not isinstance(compile_cache, Mapping) or len(compile_cache) != 1:
        count = len(compile_cache) if isinstance(compile_cache, Mapping) else -1
        raise RuntimeError(
            f"Task31 requires exactly one compiled CuTe object, found {count}"
        )
    compiled = next(iter(compile_cache.values()))
    payloads = {
        "mlir": getattr(compiled, "__mlir__", None),
        "ptx": getattr(compiled, "__ptx__", None),
        "cubin": getattr(compiled, "__cubin__", None),
    }
    if (
        not isinstance(payloads["mlir"], str)
        or not payloads["mlir"]
        or not isinstance(payloads["ptx"], str)
        or not payloads["ptx"]
        or not isinstance(payloads["cubin"], bytes)
        or not payloads["cubin"]
    ):
        types = {
            name: type(payload).__name__ if payload is not None else None
            for name, payload in payloads.items()
        }
        raise RuntimeError(
            "Task31 compiled CuTe object did not retain non-empty "
            f"MLIR/PTX/CUBIN payloads: {types}"
        )

    records: dict[str, Any] = {}
    for suffix, payload in payloads.items():
        encoded = payload if isinstance(payload, bytes) else payload.encode()
        existing = sorted(codegen_dir.glob(f"*.{suffix}"))
        if len(existing) > 1:
            raise RuntimeError(
                f"Task31 compiler emitted multiple {suffix.upper()} artifacts"
            )
        if existing:
            path = existing[0]
            if path.read_bytes() != encoded:
                raise RuntimeError(
                    f"Task31 {suffix.upper()} dump differs from compiled object"
                )
            source = "compiler-dump-verified-against-object"
        else:
            path = codegen_dir / f"kernel.{suffix}"
            path.write_bytes(encoded)
            source = "compiled-object-export"
        records[suffix] = {
            "source": source,
            **_file_record(path),
        }
    return records


def _codegen_proof(codegen_dir: Path) -> dict[str, Any]:
    cubins = sorted(codegen_dir.glob("*.cubin"))
    ptx_files = sorted(codegen_dir.glob("*.ptx"))
    mlir_files = sorted(codegen_dir.glob("*.mlir"))
    if len(cubins) != 1 or len(ptx_files) != 1 or len(mlir_files) != 1:
        raise RuntimeError(
            "Task31 CuTe artifact closure must contain exactly one "
            f"MLIR/PTX/CUBIN, found {len(mlir_files)}/{len(ptx_files)}/{len(cubins)}"
        )
    cubin = cubins[0]
    ptx = ptx_files[0]
    mlir = mlir_files[0]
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
    nvdisasm_path = codegen_dir / "kernel.nvdisasm.txt"
    resource_path = codegen_dir / "kernel.resource_usage.txt"
    nvdisasm_path.write_text(nvdisasm)
    resource_path.write_text(resources)
    ptx_text = ptx.read_text()
    mlir_text = mlir.read_text()
    fp32_scalar_store = bool(
        re.search(r"st\.global[^;]*(?:\.b32|\.u32|\.f32)", ptx_text)
    )
    direct_global_store_sass = bool(re.search(r"\bSTG(?:\.|\s)", nvdisasm))
    markers = {
        "sm100": ".target sm_100" in ptx_text,
        "tcgen05_ptx": "tcgen05" in ptx_text,
        "tcgen05_1cta": "EIATTR_TCGEN05_1CTA_USED" in nvdisasm,
        "tcgen05_2cta": "EIATTR_TCGEN05_2CTA_USED" in nvdisasm,
        "tma_load": "UTMALDG" in nvdisasm,
        "tma_store": "UTMASTG" in nvdisasm,
        "direct_global_store_sass": direct_global_store_sass,
        "tmem_or_tcgen05": (
            "TCGEN05" in nvdisasm or "tcgen05" in ptx_text or "tmem" in ptx_text
        ),
        "fp32_ir": "f32" in mlir_text,
        "fp32_scalar_store": fp32_scalar_store,
        "fp32_store_path": (
            "f32" in mlir_text and fp32_scalar_store and direct_global_store_sass
        ),
    }
    if (
        not markers["sm100"]
        or not markers["tcgen05_ptx"]
        or not markers["tcgen05_1cta"]
        or markers["tcgen05_2cta"]
        or not markers["tma_load"]
        or markers["tma_store"]
        or not markers["direct_global_store_sass"]
        or not markers["tmem_or_tcgen05"]
        or not markers["fp32_ir"]
        or not markers["fp32_store_path"]
    ):
        raise RuntimeError(
            "Task31 one-SM tcgen05/TMEM/TMA-load/direct-FP32-store "
            f"proof failed: {markers}"
        )
    return {
        "mlir": _file_record(mlir),
        "ptx": _file_record(ptx),
        "cubin": _file_record(cubin),
        "nvdisasm": _file_record(nvdisasm_path),
        "resource_usage": _file_record(resource_path),
        "markers": markers,
    }


def _warm_cache(
    *,
    ready_path: Path,
    m: int,
    tactic: str,
) -> dict[str, Any]:
    ready, candidate = _load_exact_candidate(
        ready_path=ready_path,
        m=m,
        tactic=tactic,
    )
    runtime = Runtime(get_workload(f"router_logit_gemm_decode_m{m}_leaf"))
    try:
        inputs = runtime.build_inputs()
        runtime._active_inputs = inputs
        reference = _correctness_snapshot(
            runtime,
            inputs,
            lambda: runtime.reference(inputs),
        )
        candidate_result = _correctness_snapshot(
            runtime,
            inputs,
            lambda: _candidate_result(candidate, inputs, runtime),
        )
        _compare(reference, candidate_result)
        if (
            runtime.accounting.candidate_hits < 1
            or runtime.accounting.candidate_fallbacks
            or runtime.accounting.candidate_reference_delegations
        ):
            raise RuntimeError("Task31 warm-cache candidate accounting failed")
        return {
            "schema_version": 1,
            "task": "31",
            "variant": ready["variant"],
            "status": "WARM_CACHE_PASS",
            "m": m,
            "tactic": tactic,
            "candidate_hits": runtime.accounting.candidate_hits,
        }
    finally:
        runtime.close()


def run_probe(
    *,
    output: Path,
    ready_path: Path,
    m: int,
    tactic: str,
    codegen_dir: Path | None,
    warm_cache: bool,
) -> dict[str, Any]:
    _require_environment(
        m=m,
        tactic=tactic,
        codegen_dir=codegen_dir,
        warm_cache=warm_cache,
    )
    if warm_cache:
        result = _warm_cache(ready_path=ready_path, m=m, tactic=tactic)
    else:
        assert codegen_dir is not None
        codegen_dir.mkdir(parents=True, exist_ok=False)
        ready, candidate = _load_exact_candidate(
            ready_path=ready_path,
            m=m,
            tactic=tactic,
        )
        graph_preflight = False
        boundaries: list[dict[str, Any]] = []
        region_runtime = Runtime(get_workload(f"router_logit_gemm_decode_m{m}_region"))
        try:
            patterns = _pattern_correctness(region_runtime, candidate)
        finally:
            region_runtime.close()
        for boundary in ("leaf", "region"):
            runtime = Runtime(get_workload(f"router_logit_gemm_decode_m{m}_{boundary}"))
            try:
                record, graph_preflight = _boundary_proof(
                    runtime,
                    candidate,
                    graph_preflight=graph_preflight,
                )
                if (
                    runtime.accounting.candidate_hits < 1
                    or runtime.accounting.candidate_fallbacks
                    or runtime.accounting.candidate_reference_delegations
                ):
                    raise RuntimeError(
                        "Task31 proof detected candidate fallback/delegation"
                    )
                record["candidate_accounting"] = {
                    "hits": runtime.accounting.candidate_hits,
                    "fallbacks": runtime.accounting.candidate_fallbacks,
                    "reference_delegations": (
                        runtime.accounting.candidate_reference_delegations
                    ),
                }
                boundaries.append(record)
            finally:
                runtime.close()
        compiled_artifacts = _materialize_cute_artifacts(codegen_dir)
        result = {
            "schema_version": 1,
            "task": "31",
            "variant": ready["variant"],
            "status": "GPU_PROBE_PASS",
            "m": m,
            "tactic": tactic,
            "ready": {
                "path": str(ready_path.resolve(strict=True)),
                "contract_sha256": ready["contract_sha256"],
            },
            "candidate_configuration": candidate.__candidate_configuration__,
            "patterns": patterns,
            "boundaries": boundaries,
            "compiled_artifacts": compiled_artifacts,
            "codegen": _codegen_proof(codegen_dir),
            "artifacts": {
                "candidate": file_artifact(
                    "candidate",
                    Path(candidate.__candidate_path__),
                ),
                "probe": file_artifact("probe", Path(__file__)),
            },
        }
    destination = output.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise RuntimeError(f"Task31 probe output already exists: {destination}")
    destination.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ready", type=Path, required=True)
    parser.add_argument("--m", type=int, choices=(16, 32), required=True)
    parser.add_argument("--tactic", choices=TACTICS, required=True)
    parser.add_argument("--codegen-dir", type=Path)
    parser.add_argument("--warm-cache", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.warm_cache == (args.codegen_dir is not None):
            raise RuntimeError(
                "exactly one of --warm-cache or --codegen-dir is required"
            )
        result = run_probe(
            output=args.output,
            ready_path=args.ready,
            m=args.m,
            tactic=args.tactic,
            codegen_dir=args.codegen_dir,
            warm_cache=args.warm_cache,
        )
    except (
        AssertionError,
        OSError,
        RuntimeError,
        subprocess.SubprocessError,
        TypeError,
        ValueError,
    ) as exc:
        print(f"Task31 GPU probe error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
