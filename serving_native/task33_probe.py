#!/usr/bin/env python3
"""Untimed GPU correctness, topology, and codegen proof for Task 33."""

from __future__ import annotations

import argparse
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

from serving_native.contract_v2 import (
    collect_hardware_provenance,
    file_artifact,
    git_repository,
    graph_forbidden_nodes,
    graph_kernel_identities,
    graph_node_type_counts,
    profile_cuda_callable,
    utc_now,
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
from serving_native.task31_probe import (
    ATOL,
    PATTERNS,
    RTOL,
    _event_names,
    _file_record,
    _materialize_cute_artifacts,
    _observed_logits,
    _ordered_float32,
    _output_contract,
    _pattern_inputs,
)
from serving_native.task33_ready import verify_ready
from serving_native.workloads import get_workload

PROFILE_ID = "task33-b200-cublas-prefill-v1"
TACTICS = ("A", "B", "C", "D")
ORACLE_ROWS = (0, 1, 2047, 4095)


def _require_environment(*, tactic: str, codegen_dir: Path) -> None:
    expected = {
        "SGLANG_OPT_BF16_FP32_GEMM_ALGO": "cublas",
        "TASK33_ROUTER_TACTIC": tactic,
        "TASK33_ROUTER_LAUNCH": "tvmffi",
        "CUTE_DSL_ARCH": "sm_100a",
        "CUTE_DSL_NO_CACHE": "0",
        "CUTE_DSL_DISABLE_FILE_CACHING": "0",
        "CUTE_DSL_ENABLE_TVM_FFI": "1",
        "CUTE_DSL_LINEINFO": "0",
        "CUTE_EXPERIMENTAL_DSL_ARCH": "sm_100a",
        "CUTE_EXPERIMENTAL_DSL_NO_CACHE": "0",
        "CUTE_EXPERIMENTAL_DSL_DISABLE_FILE_CACHING": "0",
        "CUTE_EXPERIMENTAL_DSL_ENABLE_TVM_FFI": "1",
        "CUTE_EXPERIMENTAL_DSL_LINEINFO": "0",
    }
    mismatches = {
        name: {"expected": value, "actual": os.environ.get(name)}
        for name, value in expected.items()
        if os.environ.get(name) != value
    }
    if mismatches:
        raise RuntimeError(f"Task33 controlled environment drifted: {mismatches}")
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
            raise RuntimeError(f"Task33 {name} is not an absolute local cache path")
    keep = set(os.environ.get("CUTE_EXPERIMENTAL_DSL_KEEP", "").split(","))
    dump = os.environ.get("CUTE_EXPERIMENTAL_DSL_DUMP_DIR")
    if keep != {"ir", "ptx", "cubin"}:
        raise RuntimeError("Task33 proof requires CuTe MLIR/PTX/CUBIN retention")
    if not dump or Path(dump).resolve() != codegen_dir.resolve():
        raise RuntimeError("Task33 CuTe dump directory differs from --codegen-dir")
    if os.environ.get("CUTE_DSL_KEEP") or os.environ.get("CUTE_DSL_DUMP_DIR"):
        raise RuntimeError("Task33 forbids non-experimental DSL dump controls")
    if "sglang.jit_kernel.dsv4.gemm" in sys.modules:
        raise RuntimeError("Task33 SGLang GEMM imported before environment freeze")


def _load_exact_candidate(
    *, ready_path: Path, tactic: str
) -> tuple[dict[str, Any], Any]:
    ready = verify_ready(ready_path)
    candidate = _load_candidate(str(ready["candidate"]["path"]))
    assert candidate is not None
    expected = {
        "tactic": tactic,
        "launch_backend": "tvmffi",
        "stock_algorithm": "cublas",
        "distribution_trees": ready["jit_distributions"],
    }
    if candidate.__candidate_configuration__ != expected:
        raise RuntimeError("Task33 candidate configuration does not close")
    expected_lane = {
        "task": "router_logit_gemm_prefill_m4096_leaf",
        "execution_mode": "eager",
    }
    if expected_lane not in ready["lanes"]:
        raise RuntimeError("Task33 READY omits the required M4096 lane")
    if (
        os.environ.get("SGLANG_GLM52_ROUTER_LOGIT_GEMM_PROFILE") != PROFILE_ID
        or os.environ.get("SGLANG_GLM52_ROUTER_LOGIT_GEMM_TACTICS")
        != f"m4096={tactic}"
        or os.environ.get("SGLANG_GLM52_ROUTER_PREFILL_LAUNCH") != "tvmffi"
    ):
        raise RuntimeError("Task33 candidate did not freeze exact production dispatch")
    return ready, candidate


def _sampled_numeric_metrics(
    reference: Any,
    candidate: Any,
    inputs: dict[str, Any],
) -> dict[str, Any]:
    import torch

    if not torch.isfinite(reference).all() or not torch.isfinite(candidate).all():
        raise RuntimeError("Task33 produced non-finite logits")
    if not torch.allclose(reference, candidate, rtol=RTOL, atol=ATOL):
        difference = float((reference - candidate).abs().max().item())
        raise RuntimeError(
            f"Task33 candidate exceeds stock tolerance; max abs {difference}"
        )
    rows = torch.tensor(ORACLE_ROWS, device=inputs["x"].device)
    oracle = (
        inputs["x"].index_select(0, rows).cpu().to(torch.float64)
        @ inputs["weight"].cpu().to(torch.float64).t()
    )
    oracle_gpu = oracle.to(device=reference.device, dtype=torch.float32)
    reference_sample = reference.index_select(0, rows)
    candidate_sample = candidate.index_select(0, rows)
    for label, observed in (
        ("stock", reference_sample),
        ("candidate", candidate_sample),
    ):
        if not torch.allclose(observed, oracle_gpu, rtol=RTOL, atol=ATOL):
            difference = float((observed - oracle_gpu).abs().max().item())
            raise RuntimeError(
                f"Task33 {label} exceeds sampled FP64 oracle; max abs {difference}"
            )
    absolute = (reference - candidate).abs()
    denominator = reference.abs().clamp_min(torch.finfo(torch.float32).tiny)
    ulp = (_ordered_float32(reference) - _ordered_float32(candidate)).abs()
    return {
        "full_shape": [4096, 256],
        "fp64_oracle_rows": list(ORACLE_ROWS),
        "max_abs_candidate_vs_stock": float(absolute.max().item()),
        "max_rel_candidate_vs_stock": float((absolute / denominator).max().item()),
        "max_ulp_candidate_vs_stock": int(ulp.max().item()),
        "max_abs_stock_vs_sampled_fp64": float(
            (reference_sample - oracle_gpu).abs().max().item()
        ),
        "max_abs_candidate_vs_sampled_fp64": float(
            (candidate_sample - oracle_gpu).abs().max().item()
        ),
        "rtol": RTOL,
        "atol": ATOL,
    }


def _pattern_correctness(runtime: Runtime, candidate: Any) -> list[dict[str, Any]]:
    import torch

    records: list[dict[str, Any]] = []
    runtime.accounting.phase = "task33_full_shape_adversarial_correctness"
    for pattern in PATTERNS:
        inputs = _pattern_inputs(runtime, pattern)
        runtime._active_inputs = inputs
        reference = runtime.reference(inputs)
        candidate_result = _candidate_result(candidate, inputs, runtime)
        torch.cuda.synchronize(runtime.device)
        reference_logits = _observed_logits(reference)
        candidate_logits = _observed_logits(candidate_result)
        metrics = _sampled_numeric_metrics(
            reference_logits, candidate_logits, inputs
        )
        contract = _output_contract(candidate_logits, inputs)
        reference_observed = reference.observed
        candidate_observed = candidate_result.observed
        assert isinstance(reference_observed, dict)
        assert isinstance(candidate_observed, dict)
        if not torch.equal(
            reference_observed["topk_ids"], candidate_observed["topk_ids"]
        ):
            mismatch = int(
                reference_observed["topk_ids"]
                .ne(candidate_observed["topk_ids"])
                .sum()
                .item()
            )
            raise RuntimeError(
                f"Task33 {pattern} changed {mismatch} ordered TopK IDs"
            )
        tie_policy = None
        if pattern == "exact_tie":
            expected_ids = torch.arange(
                8, device=runtime.device, dtype=torch.int32
            ).expand(4096, 8)
            if not torch.equal(reference_observed["topk_ids"], expected_ids):
                raise RuntimeError("Task33 stock exact-tie ordering drifted")
            tie_policy = "lowest-expert-id-order"
        if not torch.allclose(
            reference_observed["topk_weights"],
            candidate_observed["topk_weights"],
            rtol=RTOL,
            atol=ATOL,
        ):
            raise RuntimeError(f"Task33 {pattern} changed TopK weights")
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


def _is_stock_gemm(name: str) -> bool:
    lowered = name.lower()
    return (
        any(token in lowered for token in ("nvjet", "gemm", "sgemm", "mma"))
        and "reduce" not in lowered
    )


def _is_candidate_gemm(name: str) -> bool:
    lowered = name.lower()
    return any(token in lowered for token in ("cutlass", "cute", "tgv")) and any(
        token in lowered for token in ("gemm", "bmm", "kernel")
    )


def _validate_substitution(
    reference: list[str], candidate: list[str], *, boundary: str, label: str
) -> dict[str, list[int]]:
    if not reference or not _is_stock_gemm(reference[0]):
        raise RuntimeError(f"Task33 {label} stock first node is not GEMM: {reference}")
    if not candidate or not _is_candidate_gemm(candidate[0]):
        raise RuntimeError(
            f"Task33 {label} candidate first node is not CuTe GEMM: {candidate}"
        )
    if len(reference) != len(candidate):
        raise RuntimeError(
            f"Task33 {label} changed kernel count: {len(reference)} != {len(candidate)}"
        )
    if boundary == "leaf":
        if len(reference) != 1:
            raise RuntimeError(
                f"Task33 {label} leaf must be one-for-one: {reference}, {candidate}"
            )
    elif reference[1:] != candidate[1:]:
        raise RuntimeError(
            f"Task33 {label} changed non-target region suffix: "
            f"{reference[1:]} != {candidate[1:]}"
        )
    return {"reference": [0], "candidate": [0]}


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
    runtime: Runtime, candidate: Any, *, graph_preflight: bool
) -> tuple[dict[str, Any], bool]:
    boundary = str(runtime.workload.params["boundary"])
    inputs = runtime.build_inputs()
    runtime._active_inputs = inputs
    reference_fn = lambda: runtime.reference(inputs)
    candidate_fn = lambda: _candidate_result(candidate, inputs, runtime)

    runtime.accounting.phase = f"task33_{boundary}_correctness"
    reference = _correctness_snapshot(runtime, inputs, reference_fn)
    candidate_result = _correctness_snapshot(runtime, inputs, candidate_fn)
    _compare(reference, candidate_result)

    runtime.accounting.phase = f"task33_{boundary}_eager_profile"
    reference_profile = profile_cuda_callable(runtime.torch, reference_fn)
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
        capture_id=f"task33:{boundary}:reference",
        candidate_artifacts=_candidate_artifacts(candidate),
    )
    candidate_graph, candidate_observation = _capture_one_graph(
        runtime,
        inputs,
        candidate_fn,
        implementation="candidate",
        capture_id=f"task33:{boundary}:candidate",
        candidate_artifacts=_candidate_artifacts(candidate),
    )
    if not reference_observation["clean"] or not candidate_observation["clean"]:
        raise RuntimeError("Task33 graph capture performed setup/JIT/artifact work")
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
            or details["kernel_identities"]
            != graph_kernel_identities(details["nodes"])
            or not all(details.get(name) is True for name in replay_proofs)
        ):
            raise RuntimeError("Task33 graph topology self-audit failed")
    reference_signature = _graph_signature(reference_graph.details)
    candidate_signature = _graph_signature(candidate_graph.details)
    graph_targets = _validate_substitution(
        graph_kernel_identities(reference_graph.details["nodes"]),
        graph_kernel_identities(candidate_graph.details["nodes"]),
        boundary=boundary,
        label=f"{boundary} graph",
    )
    if eager_targets != graph_targets:
        raise RuntimeError("Task33 eager and graph substitutions differ")
    if reference_signature[1:] != candidate_signature[1:]:
        raise RuntimeError(f"Task33 {boundary} graph suffix changed")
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


def _codegen_proof(codegen_dir: Path) -> dict[str, Any]:
    cubins = sorted(codegen_dir.glob("*.cubin"))
    ptx_files = sorted(codegen_dir.glob("*.ptx"))
    mlir_files = sorted(codegen_dir.glob("*.mlir"))
    if len(cubins) != 1 or len(ptx_files) != 1 or len(mlir_files) != 1:
        raise RuntimeError(
            "Task33 artifact closure requires one MLIR/PTX/CUBIN, found "
            f"{len(mlir_files)}/{len(ptx_files)}/{len(cubins)}"
        )
    cubin, ptx, mlir = cubins[0], ptx_files[0], mlir_files[0]
    nvdisasm = subprocess.check_output(
        ["/usr/local/cuda/bin/nvdisasm", str(cubin)], text=True
    )
    resources = subprocess.check_output(
        ["/usr/local/cuda/bin/cuobjdump", "--dump-resource-usage", str(cubin)],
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
    direct_global_store = bool(re.search(r"\bSTG(?:\.|\s)", nvdisasm))
    markers = {
        "sm100": ".target sm_100" in ptx_text,
        "tcgen05_ptx": "tcgen05" in ptx_text,
        "tcgen05_1cta": "EIATTR_TCGEN05_1CTA_USED" in nvdisasm,
        "tcgen05_2cta": "EIATTR_TCGEN05_2CTA_USED" in nvdisasm,
        "cta_group_2": "cta_group::2" in ptx_text,
        "tma_load": "UTMALDG" in nvdisasm,
        "tma_store": "UTMASTG" in nvdisasm,
        "direct_global_store_sass": direct_global_store,
        "tmem_or_tcgen05": (
            "TCGEN05" in nvdisasm or "tcgen05" in ptx_text or "tmem" in ptx_text
        ),
        "fp32_ir": "f32" in mlir_text,
        "fp32_scalar_store": fp32_scalar_store,
        "fp32_store_path": (
            "f32" in mlir_text and fp32_scalar_store and direct_global_store
        ),
    }
    if (
        not markers["sm100"]
        or not markers["tcgen05_ptx"]
        or markers["tcgen05_1cta"]
        or not markers["tcgen05_2cta"]
        or not markers["cta_group_2"]
        or not markers["tma_load"]
        or markers["tma_store"]
        or not markers["tmem_or_tcgen05"]
        or not markers["fp32_store_path"]
    ):
        raise RuntimeError(f"Task33 two-SM codegen proof failed: {markers}")
    return {
        "mlir": _file_record(mlir),
        "ptx": _file_record(ptx),
        "cubin": _file_record(cubin),
        "nvdisasm": _file_record(nvdisasm_path),
        "resource_usage": _file_record(resource_path),
        "markers": markers,
    }


def run_probe(
    *, output: Path, ready_path: Path, tactic: str, codegen_dir: Path
) -> dict[str, Any]:
    _require_environment(tactic=tactic, codegen_dir=codegen_dir)
    if output.exists() or codegen_dir.exists():
        raise RuntimeError("Task33 output/codegen destination must not exist")
    codegen_dir.mkdir(parents=True, exist_ok=False)
    ready, candidate = _load_exact_candidate(
        ready_path=ready_path, tactic=tactic
    )
    graph_preflight = False
    boundaries: list[dict[str, Any]] = []
    region_runtime = Runtime(
        get_workload("router_logit_gemm_prefill_m4096_region")
    )
    try:
        patterns = _pattern_correctness(region_runtime, candidate)
    finally:
        region_runtime.close()
    for boundary in ("leaf", "region"):
        runtime = Runtime(
            get_workload(f"router_logit_gemm_prefill_m4096_{boundary}")
        )
        try:
            record, graph_preflight = _boundary_proof(
                runtime, candidate, graph_preflight=graph_preflight
            )
            if (
                runtime.accounting.candidate_hits < 1
                or runtime.accounting.candidate_fallbacks
                or runtime.accounting.candidate_reference_delegations
            ):
                raise RuntimeError("Task33 detected candidate fallback/delegation")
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
    module = sys.modules.get(
        "sglang.jit_kernel.cutedsl_glm52_router_logit_gemm_prefill"
    )
    if module is None:
        raise RuntimeError("Task33 CuTe implementation was not imported")
    compiled_artifacts = _materialize_cute_artifacts(
        codegen_dir, compile_cache=getattr(module, "_COMPILE_CACHE", None)
    )
    result = {
        "schema_version": 1,
        "task": "33",
        "variant": ready["variant"],
        "status": "GPU_PROBE_PASS",
        "captured_utc": utc_now(),
        "m": 4096,
        "tactic": tactic,
        "ready": {
            "path": str(ready_path.resolve(strict=True)),
            "contract_sha256": ready["contract_sha256"],
        },
        "repositories": {
            "kernel_harness": git_repository(KERNEL_HARNESS_ROOT),
            "sglang": git_repository(
                Path(os.environ["SGLANG_ROOT"]).resolve(strict=True)
            ),
        },
        "hardware": collect_hardware_provenance(
            region_runtime.torch, region_runtime.device
        ),
        "candidate_configuration": candidate.__candidate_configuration__,
        "patterns": patterns,
        "boundaries": boundaries,
        "compiled_artifacts": compiled_artifacts,
        "codegen": _codegen_proof(codegen_dir),
        "artifacts": {
            "candidate": file_artifact(
                "candidate", Path(candidate.__candidate_path__)
            ),
            "probe": file_artifact("probe", Path(__file__)),
        },
        "timing_samples_collected": 0,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ready", type=Path, required=True)
    parser.add_argument("--tactic", choices=TACTICS, required=True)
    parser.add_argument("--codegen-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        result = run_probe(
            output=args.output,
            ready_path=args.ready,
            tactic=args.tactic,
            codegen_dir=args.codegen_dir,
        )
    except (
        AssertionError,
        OSError,
        RuntimeError,
        subprocess.SubprocessError,
        TypeError,
        ValueError,
    ) as exc:
        print(f"Task33 GPU probe error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
