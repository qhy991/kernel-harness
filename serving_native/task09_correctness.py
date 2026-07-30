#!/usr/bin/env python3
"""Adversarial, fault, stream, graph, and merge gates for Task 09."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Callable

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
SGLANG_ROOT = Path(
    os.environ.get("SGLANG_ROOT", REPO_ROOT.parent / "sglang")
).resolve(strict=True)
for path in (SGLANG_ROOT / "python", REPO_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from serving_native.task08_performance import (  # noqa: E402
    _compare,
    _initialize_production_pdl,
)
from serving_native.task09_a0_boundaries import (  # noqa: E402
    BLOCK_K,
    HIDDEN,
    INTERMEDIATE,
    M,
    MERGED_GATE_UP,
    _packed_weight,
    _quantize,
)
from serving_native.task09_a1_probe import (  # noqa: E402
    K,
    N,
    _abi_record,
    _build_inputs,
)

Candidate = Callable[[Any, Any, Any], None]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _output_contract(output: Any) -> dict[str, Any]:
    return {
        "dtype": str(output.dtype),
        "shape": list(output.shape),
        "stride": list(output.stride()),
        "storage_offset": int(output.storage_offset()),
        "pointer": int(output.data_ptr()),
        "passed": (
            str(output.dtype) == "torch.bfloat16"
            and tuple(output.shape) == (M, N)
            and tuple(output.stride()) == (N, 1)
            and output.storage_offset() == 0
        ),
    }


def _patterns(torch: Any, random_input: Any) -> dict[str, Any]:
    index = torch.arange(K, device="cuda", dtype=torch.int32)
    exponent = (index.remainder(17) - 8).to(torch.float32)
    exponent_row = torch.pow(2.0, exponent)
    exponent_row = torch.where(
        index.remainder(2) != 0, -exponent_row, exponent_row
    )
    signed_row = torch.linspace(
        -2.0, 2.0, K, device="cuda", dtype=torch.float32
    )
    extreme = torch.empty(
        (M, K), device="cuda", dtype=torch.bfloat16
    )
    extreme.view(-1)[0::2].fill_(32768.0)
    extreme.view(-1)[1::2].fill_(-32768.0)
    saturation = torch.empty_like(extreme)
    saturation.view(-1)[0::2].fill_(448.0)
    saturation.view(-1)[1::2].fill_(-448.0)
    first = torch.zeros_like(random_input)
    first[:128].copy_(random_input[:128])
    last = torch.zeros_like(random_input)
    last[-128:].copy_(random_input[-128:])
    return {
        "random": random_input.clone(),
        "zero": torch.zeros_like(random_input),
        "signed_ramp": signed_row.to(torch.bfloat16)
        .expand(M, K)
        .contiguous(),
        "extreme_finite": extreme,
        "exponent_boundary": exponent_row.to(torch.bfloat16)
        .expand(M, K)
        .contiguous(),
        "saturation_prone": saturation,
        "first_m_tile_only": first,
        "last_m_tile_only": last,
    }


def _run_leaf(
    torch: Any,
    *,
    stream: Any,
    x_fp8: Any,
    x_scale: Any,
    weight_fp8: Any,
    weight_scale: Any,
    candidate: Candidate,
) -> tuple[Any, dict[str, Any], bool]:
    output = torch.empty(
        (M, N), device="cuda", dtype=torch.bfloat16
    )
    pointer = int(output.data_ptr())
    output.fill_(float("nan"))
    with torch.cuda.stream(stream):
        candidate(
            (x_fp8, x_scale),
            (weight_fp8, weight_scale),
            output,
        )
    stream.synchronize()
    poison_overwritten = bool(not torch.isnan(output).any().item())
    return output, _output_contract(output), pointer == output.data_ptr() and poison_overwritten


def _replace_packed_byte(
    tensor: Any,
    *,
    row: int,
    group: int,
) -> dict[str, int]:
    word = group // 4
    byte_position = group % 4
    shift = byte_position * 8
    original_signed = int(tensor[row, word].item())
    original = original_signed & 0xFFFFFFFF
    old_byte = (original >> shift) & 0xFF
    new_byte = old_byte + 1 if old_byte < 254 else old_byte - 1
    updated = (original & ~(0xFF << shift)) | (new_byte << shift)
    updated_signed = updated if updated < 2**31 else updated - 2**32
    tensor[row, word] = updated_signed
    return {
        "group": group,
        "word": word,
        "byte_position": byte_position,
        "row": row,
        "old_byte": old_byte,
        "new_byte": new_byte,
    }


def _graph_liveness(
    torch: Any,
    *,
    name: str,
    invoke: Callable[[], None],
    fresh_reference: Callable[[], Any],
    output: Any,
    mutable_input: Any,
    mutable_scale: Any | None,
    require_cluster: bool,
) -> dict[str, Any]:
    from serving_native.contract_v2 import inspect_cuda_graph

    stream = torch.cuda.Stream(device="cuda")
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        invoke()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(graph, stream=stream):
        invoke()
    stream.synchronize()
    details = inspect_cuda_graph(int(graph.raw_cuda_graph()))
    kernel_nodes = [
        node for node in details["nodes"] if "KERNEL" in node["type"]
    ]

    def replay_and_compare(expected: Any) -> dict[str, Any]:
        with torch.cuda.stream(stream):
            output.fill_(float("nan"))
            graph.replay()
        stream.synchronize()
        return _compare(torch, expected, output)

    baseline_reference = fresh_reference()
    original = replay_and_compare(baseline_reference)
    input_snapshot = mutable_input.clone()
    mutable_input.zero_()
    changed_input_reference = fresh_reference()
    changed_input = replay_and_compare(changed_input_reference)
    input_changed_output = bool(
        not torch.equal(baseline_reference, changed_input_reference)
    )
    # The comparison above is the correctness gate.  Compare references
    # separately to prove the mutation itself was observable.
    mutable_input.copy_(input_snapshot)
    restored_input = replay_and_compare(fresh_reference())

    scale_changed = None
    restored_scale = None
    scale_changed_output = None
    if mutable_scale is not None:
        baseline_reference = fresh_reference()
        scale_snapshot = mutable_scale.clone()
        _replace_packed_byte(mutable_scale, row=0, group=0)
        changed_reference = fresh_reference()
        scale_changed = replay_and_compare(changed_reference)
        scale_changed_output = bool(
            not torch.equal(baseline_reference, changed_reference)
        )
        mutable_scale.copy_(scale_snapshot)
        restored_scale = replay_and_compare(fresh_reference())

    clusters = [node.get("cluster") for node in kernel_nodes]
    cluster_passed = (
        not require_cluster
        or (len(kernel_nodes) == 1 and clusters == [[2, 1, 1]])
    )
    passed = (
        original["passed"]
        and changed_input["passed"]
        and restored_input["passed"]
        and input_changed_output
        and (scale_changed is None or scale_changed["passed"])
        and (restored_scale is None or restored_scale["passed"])
        and (scale_changed_output is None or scale_changed_output)
        and cluster_passed
        and not details["forbidden_nodes"]
    )
    return {
        "name": name,
        "passed": passed,
        "independent_capture": True,
        "graph": details,
        "kernel_node_count": len(kernel_nodes),
        "clusters": clusters,
        "original_replay": original,
        "changed_input_replay": changed_input,
        "restored_input_replay": restored_input,
        "input_mutation_observable": input_changed_output,
        "changed_scale_replay": scale_changed,
        "restored_scale_replay": restored_scale,
        "scale_mutation_observable": scale_changed_output,
    }


def _expect_rejected(name: str, invoke: Callable[[], None]) -> dict[str, Any]:
    try:
        invoke()
    except BaseException as error:
        return {
            "name": name,
            "passed": True,
            "error_type": type(error).__name__,
            "message": str(error),
        }
    return {
        "name": name,
        "passed": False,
        "error_type": None,
        "message": "invalid ABI was accepted",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jit-cache", type=Path, required=True)
    args = parser.parse_args()
    cache = args.jit_cache.resolve(strict=True)
    for name in ("DG_JIT_CACHE_DIR", "SGLANG_DG_CACHE_DIR"):
        configured = Path(os.environ.get(name, "")).resolve(strict=True)
        if configured != cache:
            raise RuntimeError(
                f"--jit-cache {cache} does not match {name} {configured}"
            )

    import deep_gemm
    import sgl_kernel
    import torch

    from serving_native.candidates.task09_cutlass_b1 import (
        BUILD_METADATA,
        MODULE,
    )

    if torch.cuda.device_count() != 1:
        raise RuntimeError(
            "Task09 correctness requires one scheduler-selected B200"
        )
    if torch.cuda.get_device_capability(0) != (10, 0):
        raise RuntimeError("Task09 correctness requires SM100")
    pdl = _initialize_production_pdl(deep_gemm)
    if not bool(MODULE.pdl):
        raise RuntimeError("Task09 CUTLASS B1 must use PDL")

    base = _build_inputs(torch, deep_gemm)
    immutable = {
        name: tensor.clone()
        for name, tensor in base.items()
        if name != "x_bf16"
    }
    stream = torch.cuda.Stream(device="cuda")
    stream.wait_stream(torch.cuda.current_stream())

    def stock(packed_a: Any, packed_b: Any, output: Any) -> None:
        deep_gemm.fp8_gemm_nt(
            packed_a, packed_b, output, compiled_dims=""
        )

    def fixed(dimensions: str) -> Candidate:
        def invoke(packed_a: Any, packed_b: Any, output: Any) -> None:
            deep_gemm.fp8_gemm_nt(
                packed_a,
                packed_b,
                output,
                compiled_dims=dimensions,
            )

        return invoke

    def cutlass(launch: Any) -> Candidate:
        def invoke(packed_a: Any, packed_b: Any, output: Any) -> None:
            launch(
                packed_a[0],
                packed_b[0],
                packed_a[1],
                packed_b[1],
                output,
            )

        return invoke

    candidates: dict[str, Candidate] = {
        "a1_nk": fixed("nk"),
        "a1_mnk": fixed("mnk"),
        "b1_128": cutlass(MODULE.run_128),
        "b1_256": cutlass(MODULE.run_256),
    }
    distribution_results: dict[str, Any] = {}
    for pattern_name, x_bf16 in _patterns(
        torch, base["x_bf16"]
    ).items():
        x_fp8, x_scale = _quantize(x_bf16)
        packed_b = (base["weight_fp8"], base["weight_scale"])
        reference, reference_contract, reference_owned = _run_leaf(
            torch,
            stream=stream,
            x_fp8=x_fp8,
            x_scale=x_scale,
            weight_fp8=packed_b[0],
            weight_scale=packed_b[1],
            candidate=stock,
        )
        variants = {}
        for candidate_name, candidate in candidates.items():
            output, contract, owned = _run_leaf(
                torch,
                stream=stream,
                x_fp8=x_fp8,
                x_scale=x_scale,
                weight_fp8=packed_b[0],
                weight_scale=packed_b[1],
                candidate=candidate,
            )
            check = _compare(torch, reference, output)
            edge_checks = {
                "first_n_tile": _compare(
                    torch, reference[:, :128], output[:, :128]
                ),
                "last_n_tile": _compare(
                    torch, reference[:, -128:], output[:, -128:]
                ),
            }
            variants[candidate_name] = {
                "comparison": check,
                "output_contract": contract,
                "caller_pointer_stable_and_poison_overwritten": owned,
                "edge_tiles": edge_checks,
                "passed": (
                    check["passed"]
                    and contract["passed"]
                    and owned
                    and all(
                        item["passed"] for item in edge_checks.values()
                    )
                ),
            }
        distribution_results[pattern_name] = {
            "reference_contract": reference_contract,
            "reference_pointer_stable_and_poison_overwritten": (
                reference_owned
            ),
            "variants": variants,
            "passed": (
                reference_contract["passed"]
                and reference_owned
                and all(item["passed"] for item in variants.values())
            ),
        }

    # Exercise every K128 group and every byte position in the packed int32
    # scale ABI.  The risk is specific to the custom CUTLASS scale loader, so
    # both B1 variants are checked for every mutation.
    scale_results = []
    base_reference, _, _ = _run_leaf(
        torch,
        stream=stream,
        x_fp8=base["x_fp8"],
        x_scale=base["x_scale"],
        weight_fp8=base["weight_fp8"],
        weight_scale=base["weight_scale"],
        candidate=stock,
    )
    for group in range(K // BLOCK_K):
        row = 0 if group % 2 == 0 else M - 1
        x_scale = base["x_scale"].clone()
        mutation = _replace_packed_byte(
            x_scale, row=row, group=group
        )
        reference, _, _ = _run_leaf(
            torch,
            stream=stream,
            x_fp8=base["x_fp8"],
            x_scale=x_scale,
            weight_fp8=base["weight_fp8"],
            weight_scale=base["weight_scale"],
            candidate=stock,
        )
        x_checks = {}
        for name in ("b1_128", "b1_256"):
            output, _, _ = _run_leaf(
                torch,
                stream=stream,
                x_fp8=base["x_fp8"],
                x_scale=x_scale,
                weight_fp8=base["weight_fp8"],
                weight_scale=base["weight_scale"],
                candidate=candidates[name],
            )
            x_checks[name] = _compare(torch, reference, output)
        x_observable = bool(
            not torch.equal(base_reference[row], reference[row])
        )

        weight_row = 0 if group % 2 == 0 else N - 1
        weight_scale = base["weight_scale"].clone()
        weight_mutation = _replace_packed_byte(
            weight_scale, row=weight_row, group=group
        )
        weight_reference, _, _ = _run_leaf(
            torch,
            stream=stream,
            x_fp8=base["x_fp8"],
            x_scale=base["x_scale"],
            weight_fp8=base["weight_fp8"],
            weight_scale=weight_scale,
            candidate=stock,
        )
        weight_checks = {}
        for name in ("b1_128", "b1_256"):
            output, _, _ = _run_leaf(
                torch,
                stream=stream,
                x_fp8=base["x_fp8"],
                x_scale=base["x_scale"],
                weight_fp8=base["weight_fp8"],
                weight_scale=weight_scale,
                candidate=candidates[name],
            )
            weight_checks[name] = _compare(
                torch, weight_reference, output
            )
        weight_observable = bool(
            not torch.equal(
                base_reference[:, weight_row],
                weight_reference[:, weight_row],
            )
        )
        passed = (
            x_observable
            and weight_observable
            and all(item["passed"] for item in x_checks.values())
            and all(item["passed"] for item in weight_checks.values())
        )
        scale_results.append(
            {
                "group": group,
                "activation_mutation": mutation,
                "activation_mutation_observable": x_observable,
                "activation_checks": x_checks,
                "weight_mutation": weight_mutation,
                "weight_mutation_observable": weight_observable,
                "weight_checks": weight_checks,
                "passed": passed,
            }
        )

    # Independent leaf captures retain actual launch cluster and changed
    # input/scale replay behavior for each material custom binary.
    leaf_graphs = {}
    graph_candidates = {
        "stock": stock,
        "b1_128": candidates["b1_128"],
        "b1_256": candidates["b1_256"],
    }
    for name, candidate in graph_candidates.items():
        output = torch.empty(
            (M, N), device="cuda", dtype=torch.bfloat16
        )

        def invoke(
            candidate: Candidate = candidate,
            output: Any = output,
        ) -> None:
            candidate(
                (base["x_fp8"], base["x_scale"]),
                (base["weight_fp8"], base["weight_scale"]),
                output,
            )

        def fresh() -> Any:
            result, _, _ = _run_leaf(
                torch,
                stream=torch.cuda.current_stream(),
                x_fp8=base["x_fp8"],
                x_scale=base["x_scale"],
                weight_fp8=base["weight_fp8"],
                weight_scale=base["weight_scale"],
                candidate=stock,
            )
            return result

        leaf_graphs[name] = _graph_liveness(
            torch,
            name=f"{name}_leaf",
            invoke=invoke,
            fresh_reference=fresh,
            output=output,
            mutable_input=base["x_fp8"],
            mutable_scale=base["x_scale"],
            require_cluster=name.startswith("b1_"),
        )

    # Build an exact standalone shared MLP and retain independent stock and
    # B1-256 region graphs through the unchanged local merge arithmetic.
    generator = torch.Generator(device="cuda")
    generator.manual_seed(20260730091)
    hidden = torch.randn(
        (M, HIDDEN),
        device="cuda",
        dtype=torch.bfloat16,
        generator=generator,
    )
    routed = torch.randn(
        (M, HIDDEN),
        device="cuda",
        dtype=torch.bfloat16,
        generator=generator,
    )
    gate_weight, gate_scale = _packed_weight(
        torch,
        deep_gemm,
        rows=MERGED_GATE_UP,
        columns=HIDDEN,
        generator=generator,
    )
    region_snapshots = {
        "hidden": hidden.clone(),
        "routed": routed.clone(),
        "gate_weight": gate_weight.clone(),
        "gate_scale": gate_scale.clone(),
    }

    def make_region(
        down_candidate: Candidate,
    ) -> tuple[Callable[[], None], Any]:
        gate = torch.empty(
            (M, MERGED_GATE_UP),
            device="cuda",
            dtype=torch.bfloat16,
        )
        activated = torch.empty(
            (M, INTERMEDIATE),
            device="cuda",
            dtype=torch.bfloat16,
        )
        output = torch.empty(
            (M, HIDDEN), device="cuda", dtype=torch.bfloat16
        )

        def invoke() -> None:
            hidden_packed = _quantize(hidden)
            deep_gemm.fp8_gemm_nt(
                hidden_packed,
                (gate_weight, gate_scale),
                gate,
                compiled_dims="",
            )
            sgl_kernel.silu_and_mul(gate, activated)
            down_packed = _quantize(activated)
            down_candidate(
                down_packed,
                (base["weight_fp8"], base["weight_scale"]),
                output,
            )
            output.add_(routed)

        return invoke, output

    def fresh_region() -> Any:
        invoke, output = make_region(stock)
        invoke()
        torch.cuda.synchronize()
        return output

    stock_region, stock_region_output = make_region(stock)
    candidate_region, candidate_region_output = make_region(
        candidates["b1_256"]
    )
    region_graphs = {
        "stock": _graph_liveness(
            torch,
            name="stock_complete_shared_mlp_merge",
            invoke=stock_region,
            fresh_reference=fresh_region,
            output=stock_region_output,
            mutable_input=hidden,
            mutable_scale=None,
            require_cluster=False,
        ),
        "b1_256": _graph_liveness(
            torch,
            name="b1_256_complete_shared_mlp_merge",
            invoke=candidate_region,
            fresh_reference=fresh_region,
            output=candidate_region_output,
            mutable_input=hidden,
            mutable_scale=None,
            require_cluster=False,
        ),
    }
    downstream_reference = fresh_region()
    candidate_region()
    torch.cuda.synchronize()
    downstream_merge = _compare(
        torch, downstream_reference, candidate_region_output
    )

    wrong_out = torch.empty(
        (M, N), device="cuda", dtype=torch.bfloat16
    )
    fault_matrix = [
        _expect_rejected(
            "wrong_m",
            lambda: MODULE.run_128(
                base["x_fp8"][:-1],
                base["weight_fp8"],
                base["x_scale"][:-1],
                base["weight_scale"],
                wrong_out[:-1],
            ),
        ),
        _expect_rejected(
            "wrong_x_scale_stride",
            lambda: MODULE.run_128(
                base["x_fp8"],
                base["weight_fp8"],
                base["x_scale"].contiguous(),
                base["weight_scale"],
                wrong_out,
            ),
        ),
        _expect_rejected(
            "wrong_weight_scale_stride",
            lambda: MODULE.run_128(
                base["x_fp8"],
                base["weight_fp8"],
                base["x_scale"],
                base["weight_scale"].contiguous(),
                wrong_out,
            ),
        ),
        _expect_rejected(
            "wrong_output_dtype",
            lambda: MODULE.run_128(
                base["x_fp8"],
                base["weight_fp8"],
                base["x_scale"],
                base["weight_scale"],
                torch.empty(
                    (M, N), device="cuda", dtype=torch.float16
                ),
            ),
        ),
        _expect_rejected(
            "wrong_weight_layout",
            lambda: MODULE.run_128(
                base["x_fp8"],
                base["weight_fp8"].T,
                base["x_scale"],
                base["weight_scale"],
                wrong_out,
            ),
        ),
    ]

    base_immutable = {
        name: bool(torch.equal(base[name], snapshot))
        for name, snapshot in immutable.items()
    }
    region_immutable = {
        "routed": bool(torch.equal(routed, region_snapshots["routed"])),
        "gate_weight": bool(
            torch.equal(gate_weight, region_snapshots["gate_weight"])
        ),
        "gate_scale": bool(
            torch.equal(gate_scale, region_snapshots["gate_scale"])
        ),
    }
    # _graph_liveness restores hidden after every mutation.
    region_immutable["hidden_restored"] = bool(
        torch.equal(hidden, region_snapshots["hidden"])
    )

    distributions_passed = all(
        item["passed"] for item in distribution_results.values()
    )
    scales_passed = all(item["passed"] for item in scale_results)
    leaf_graphs_passed = all(
        item["passed"] for item in leaf_graphs.values()
    )
    region_graphs_passed = all(
        item["passed"] for item in region_graphs.values()
    )
    faults_passed = all(item["passed"] for item in fault_matrix)
    immutability_passed = all(base_immutable.values()) and all(
        region_immutable.values()
    )
    passed = (
        distributions_passed
        and scales_passed
        and leaf_graphs_passed
        and region_graphs_passed
        and faults_passed
        and immutability_passed
        and downstream_merge["passed"]
    )
    document = {
        "schema": "task09_correctness_fault_graph_v1",
        "passed": passed,
        "reference": "current-source DeepGEMM compiled_dims=''",
        "dimensions": {"m": M, "n": N, "k": K},
        "production_pdl": {
            "stock": pdl,
            "cutlass_launch_with_pdl": bool(MODULE.pdl),
        },
        "abi": _abi_record(base),
        "non_default_stream": True,
        "distributions": distribution_results,
        "scale_group_and_packed_byte_matrix": {
            "groups": K // BLOCK_K,
            "all_four_byte_positions_covered": (
                {item["group"] % 4 for item in scale_results}
                == {0, 1, 2, 3}
            ),
            "results": scale_results,
            "passed": scales_passed,
        },
        "leaf_graph_liveness": leaf_graphs,
        "region_graph_liveness": region_graphs,
        "graph_performance_promotional": False,
        "downstream_merge": downstream_merge,
        "fault_matrix": fault_matrix,
        "immutability": {
            "passed": immutability_passed,
            "base": base_immutable,
            "region": region_immutable,
        },
        "build": BUILD_METADATA,
        "artifacts": {
            "probe": {
                "path": str(Path(__file__).resolve()),
                "sha256": _sha256(Path(__file__).resolve()),
            },
            "module": {
                "path": BUILD_METADATA["module_path"],
                "sha256": BUILD_METADATA["module_sha256"],
            },
        },
        "summary": {
            "distributions_passed": distributions_passed,
            "scale_matrix_passed": scales_passed,
            "leaf_graphs_passed": leaf_graphs_passed,
            "region_graphs_passed": region_graphs_passed,
            "faults_passed": faults_passed,
            "immutability_passed": immutability_passed,
            "downstream_merge_passed": downstream_merge["passed"],
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(document, indent=2, sort_keys=True) + "\n"
    )
    print(
        json.dumps(
            {
                "passed": passed,
                "summary": document["summary"],
                "leaf_graphs": {
                    name: {
                        "passed": value["passed"],
                        "kernel_node_count": value[
                            "kernel_node_count"
                        ],
                        "clusters": value["clusters"],
                    }
                    for name, value in leaf_graphs.items()
                },
                "region_graphs": {
                    name: {
                        "passed": value["passed"],
                        "kernel_node_count": value[
                            "kernel_node_count"
                        ],
                    }
                    for name, value in region_graphs.items()
                },
                "output": str(args.output),
            },
            sort_keys=True,
        )
    )
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
