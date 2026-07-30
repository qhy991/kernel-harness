#!/usr/bin/env python3
"""Validate one exact Task-13 candidate through leaf, region, and graph semantics."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tensor_bytes_equal(left: Any, right: Any) -> bool:
    import torch

    return (
        torch.is_tensor(left)
        and torch.is_tensor(right)
        and left.shape == right.shape
        and left.dtype == right.dtype
        and torch.equal(
            left.contiguous().view(torch.uint8),
            right.contiguous().view(torch.uint8),
        )
    )


def tensor_report(reference: Any, candidate: Any, *, exact: bool) -> dict[str, Any]:
    import torch

    if not torch.is_tensor(reference) or not torch.is_tensor(candidate):
        raise TypeError("tensor_report requires two tensors")
    report: dict[str, Any] = {
        "shape_equal": reference.shape == candidate.shape,
        "dtype_equal": reference.dtype == candidate.dtype,
        "exact": tensor_bytes_equal(reference, candidate),
        "numel": reference.numel(),
    }
    if not report["shape_equal"] or not report["dtype_equal"]:
        report["passed"] = False
        return report
    if reference.dtype.is_floating_point:
        ref = reference.float()
        cand = candidate.float()
        anomaly_exact = (
            torch.equal(torch.isnan(ref), torch.isnan(cand))
            and torch.equal(torch.isposinf(ref), torch.isposinf(cand))
            and torch.equal(torch.isneginf(ref), torch.isneginf(cand))
        )
        finite = torch.isfinite(ref) & torch.isfinite(cand)
        absolute = (ref - cand).abs()
        report.update(
            {
                "anomaly_positions_exact": bool(anomaly_exact),
                "allclose_rtol_2e_2_atol_2e_2": bool(
                    torch.allclose(ref, cand, rtol=2e-2, atol=2e-2, equal_nan=False)
                ),
                "max_abs_finite": (
                    float(absolute[finite].max().item())
                    if bool(finite.any().item())
                    else None
                ),
                "mean_abs_finite": (
                    float(absolute[finite].mean().item())
                    if bool(finite.any().item())
                    else None
                ),
            }
        )
        report["passed"] = bool(
            anomaly_exact
            and (report["exact"] if exact else report["allclose_rtol_2e_2_atol_2e_2"])
        )
    else:
        report["passed"] = bool(report["exact"])
    return report


def clone_tree(value: Any) -> Any:
    import torch

    if torch.is_tensor(value):
        return value.clone()
    if isinstance(value, dict):
        return {key: clone_tree(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(clone_tree(item) for item in value)
    if isinstance(value, list):
        return [clone_tree(item) for item in value]
    return value


def tree_pointers(value: Any, prefix: str = "output") -> dict[str, int]:
    import torch

    if torch.is_tensor(value):
        return {prefix: int(value.data_ptr())}
    if isinstance(value, dict):
        result: dict[str, int] = {}
        for key in sorted(value):
            result.update(tree_pointers(value[key], f"{prefix}.{key}"))
        return result
    if isinstance(value, (tuple, list)):
        result = {}
        for index, item in enumerate(value):
            result.update(tree_pointers(item, f"{prefix}[{index}]"))
        return result
    return {}


def poison_tree(value: Any) -> int:
    import torch

    if torch.is_tensor(value):
        if value.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
            value.view(torch.uint8).fill_(0x7F)
        elif value.dtype.is_floating_point:
            value.fill_(float("nan"))
        elif value.dtype == torch.bool:
            value.fill_(True)
        else:
            value.fill_(torch.iinfo(value.dtype).max)
        return 1
    if isinstance(value, dict):
        return sum(poison_tree(item) for item in value.values())
    if isinstance(value, (tuple, list)):
        return sum(poison_tree(item) for item in value)
    return 0


def output_digest(value: Any) -> str:
    import torch

    digest = hashlib.sha256()

    def update(item: Any) -> None:
        if torch.is_tensor(item):
            tensor = item.detach().contiguous()
            digest.update(str(tuple(tensor.shape)).encode())
            digest.update(str(tensor.dtype).encode())
            digest.update(tensor.view(torch.uint8).cpu().numpy().tobytes())
        elif isinstance(item, dict):
            for key in sorted(item):
                digest.update(key.encode())
                update(item[key])
        elif isinstance(item, (tuple, list)):
            for child in item:
                update(child)
        else:
            digest.update(repr(item).encode())

    update(value)
    return digest.hexdigest()


def load_candidate(path: Path) -> Any:
    spec = importlib.util.spec_from_file_location("task13_candidate_validation", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import candidate {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    for symbol in ("matmul", "inspect", "extension_hits", "run"):
        if not callable(getattr(module, symbol, None)):
            raise TypeError(f"candidate lacks callable {symbol}()")
    return module


def compare_region(reference: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    reports = {
        "prepared_q": tensor_report(reference["q_fp8"], candidate["q_fp8"], exact=True),
        "head_gates": tensor_report(reference["weights"], candidate["weights"], exact=False),
        "prepared_k_cache": tensor_report(
            reference["index_k_cache"],
            candidate["index_k_cache"],
            exact=True,
        ),
    }
    return {
        "reports": reports,
        "passed": all(report["passed"] for report in reports.values()),
    }


class CapturedGraph:
    def __init__(
        self,
        *,
        name: str,
        graph: Any,
        stream: Any,
        output: Any,
        graph_meta: dict[str, Any],
    ):
        self.name = name
        self.graph = graph
        self.stream = stream
        self.output = output
        self.graph_meta = graph_meta
        self.output_pointers = tree_pointers(output)

    def replay_poisoned(self) -> tuple[Any, dict[str, Any]]:
        import torch

        current = torch.cuda.current_stream()
        self.stream.wait_stream(current)
        with torch.cuda.stream(self.stream):
            poison_count = poison_tree(self.output)
            self.graph.replay()
        self.stream.synchronize()
        current.wait_stream(self.stream)
        pointers = tree_pointers(self.output)
        return clone_tree(self.output), {
            "poisoned_tensor_count": poison_count,
            "stable_output_pointers": pointers == self.output_pointers,
            "output_pointers": pointers,
        }


def capture_graph(name: str, fn: Callable[[], Any]) -> CapturedGraph:
    import torch

    from serving_native.contract_v2 import inspect_cuda_graph

    stream = torch.cuda.Stream()
    current = torch.cuda.current_stream()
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
    metadata = inspect_cuda_graph(graph.raw_cuda_graph())
    if metadata["node_count"] < 1:
        raise AssertionError(f"{name}: graph captured no nodes")
    return CapturedGraph(
        name=name,
        graph=graph,
        stream=stream,
        output=output,
        graph_meta=metadata,
    )


def fail_closed(module: Any, region: Any) -> dict[str, Any]:
    import torch

    probes: dict[str, Any] = {}

    def probe(name: str, fn: Callable[[], Any]) -> None:
        try:
            fn()
        except (RuntimeError, TypeError, ValueError) as exc:
            probes[name] = {
                "rejected": True,
                "exception_type": type(exc).__name__,
                "message": str(exc),
            }
        else:
            probes[name] = {"rejected": False}

    probe(
        "wrong_m",
        lambda: module.matmul(region.x[:1], region.wk_weights_proj.weight),
    )
    probe(
        "wrong_n",
        lambda: module.matmul(region.x, region.wk_weights_proj.weight[:159]),
    )
    probe(
        "wrong_k",
        lambda: module.matmul(region.x[:, :3072], region.wk_weights_proj.weight),
    )
    probe(
        "wrong_dtype",
        lambda: module.matmul(
            torch.empty((1, 6144), dtype=torch.float32, device=region.device),
            region.wk_weights_proj.weight,
        ),
    )
    fake_runtime = SimpleNamespace(workload=SimpleNamespace(family="unrelated"))
    probe("wrong_workload", lambda: module.run({}, fake_runtime))
    return {
        "probes": probes,
        "passed": all(row["rejected"] for row in probes.values()),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sglang-root", type=Path, required=True)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[3]
    sglang_root = args.sglang_root.expanduser().resolve(strict=True)
    sys.path.insert(0, str(repo_root))
    sys.path.insert(0, str(sglang_root / "python"))

    import torch

    from serving_native.task13_region import Task13ProductionRegion

    candidate_path = args.candidate.expanduser().resolve(strict=True)
    module = load_candidate(candidate_path)
    region = Task13ProductionRegion(Task13ProductionRegion.REQUIRED_PARAMS)
    document: dict[str, Any] = {
        "schema": "glm52-task13-correctness-v1",
        "candidate": {
            "path": str(candidate_path),
            "sha256": sha256(candidate_path),
            "identity": str(module.CANDIDATE_IDENTITY),
            "manifest": os.environ["TASK13_CUTLASS_MANIFEST"],
        },
        "production_manifest": region.manifest(),
        "leaf_cases": [],
        "region_cases": [],
    }
    try:
        initial_pointers = tree_pointers(region.inputs, "inputs")
        immutable_before = region.input_hashes()
        prior_candidate_digest: str | None = None

        for case_index, poison in enumerate((0x3C, 0xC3, 0x5A)):
            if case_index:
                region.regenerate()
            stock_leaf = clone_tree(region.run_leaf())
            torch.cuda.synchronize(region.device)
            candidate_leaf = clone_tree(region.run_leaf(module.matmul))
            torch.cuda.synchronize(region.device)
            leaf = {
                "case": case_index,
                "key_rows": tensor_report(
                    stock_leaf[:, :128],
                    candidate_leaf[:, :128],
                    exact=False,
                ),
                "head_gate_source_rows": tensor_report(
                    stock_leaf[:, 128:],
                    candidate_leaf[:, 128:],
                    exact=False,
                ),
                "whole_projection": tensor_report(
                    stock_leaf,
                    candidate_leaf,
                    exact=False,
                ),
            }
            leaf["passed"] = all(
                leaf[name]["passed"]
                for name in ("key_rows", "head_gate_source_rows", "whole_projection")
            )
            document["leaf_cases"].append(leaf)

            region.prepare_outputs(poison)
            stock_region = clone_tree(
                region.run(region.inputs, enable_dual_stream=True)
            )
            torch.cuda.synchronize(region.device)
            region.prepare_outputs(poison ^ 0xFF)
            candidate_region = clone_tree(
                region.run(
                    region.inputs,
                    wk_backend=module.matmul,
                    enable_dual_stream=True,
                )
            )
            torch.cuda.synchronize(region.device)
            region_report = compare_region(stock_region, candidate_region)
            candidate_digest = output_digest(candidate_region)
            region_report.update(
                {
                    "case": case_index,
                    "cache_poison": poison,
                    "candidate_output_sha256": candidate_digest,
                    "changed_from_previous_case": (
                        prior_candidate_digest is None
                        or candidate_digest != prior_candidate_digest
                    ),
                }
            )
            region_report["passed"] = bool(
                region_report["passed"]
                and region_report["changed_from_previous_case"]
            )
            prior_candidate_digest = candidate_digest
            document["region_cases"].append(region_report)

        immutable_after = region.input_hashes()
        document["ownership_and_immutability"] = {
            "stable_input_pointers": tree_pointers(region.inputs, "inputs")
            == initial_pointers,
            "input_hashes_before": immutable_before,
            "input_hashes_after": immutable_after,
            # Regeneration changes inputs between cases, so immutability is
            # checked within a fresh fourth case below.
        }
        region.regenerate()
        before_call_hashes = region.input_hashes()
        region.prepare_outputs(0x96)
        region.run(
            region.inputs,
            wk_backend=module.matmul,
            enable_dual_stream=True,
        )
        torch.cuda.synchronize(region.device)
        after_call_hashes = region.input_hashes()
        document["ownership_and_immutability"].update(
            {
                "fresh_case_input_hashes_before": before_call_hashes,
                "fresh_case_input_hashes_after": after_call_hashes,
                "candidate_inputs_immutable": before_call_hashes == after_call_hashes,
            }
        )

        document["inspect"] = module.inspect(
            region.x,
            region.wk_weights_proj.weight,
        )
        document["extension_hits_before_graphs"] = module.extension_hits()
        document["fail_closed"] = fail_closed(module, region)

        graph_input_pointers = tree_pointers(region.inputs, "inputs")
        graphs = {
            "stock_leaf": capture_graph("stock_leaf", region.run_leaf),
            "candidate_leaf": capture_graph(
                "candidate_leaf",
                lambda: region.run_leaf(module.matmul),
            ),
            "stock_region": capture_graph(
                "stock_region",
                lambda: region.run(region.inputs, enable_dual_stream=False),
            ),
            "candidate_region": capture_graph(
                "candidate_region",
                lambda: region.run(
                    region.inputs,
                    wk_backend=module.matmul,
                    enable_dual_stream=False,
                ),
            ),
        }

        region.regenerate()
        torch.cuda.synchronize(region.device)
        region.prepare_outputs(0x69)
        graph_stock_leaf = clone_tree(region.run_leaf())
        graph_stock_region = clone_tree(
            region.run(region.inputs, enable_dual_stream=False)
        )
        torch.cuda.synchronize(region.device)

        graph_rows: dict[str, Any] = {}
        replayed: dict[str, Any] = {}
        for name, captured in graphs.items():
            first, first_meta = captured.replay_poisoned()
            second, second_meta = captured.replay_poisoned()
            replayed[name] = first
            graph_rows[name] = {
                "graph": captured.graph_meta,
                "first_replay": first_meta,
                "second_replay": second_meta,
                "deterministic_replay_exact": output_digest(first)
                == output_digest(second),
                "stable_input_pointers": tree_pointers(region.inputs, "inputs")
                == graph_input_pointers,
            }

        graph_rows["stock_leaf"]["correctness"] = tensor_report(
            graph_stock_leaf,
            replayed["stock_leaf"],
            exact=True,
        )
        graph_rows["candidate_leaf"]["correctness"] = tensor_report(
            graph_stock_leaf,
            replayed["candidate_leaf"],
            exact=False,
        )
        graph_rows["stock_region"]["correctness"] = compare_region(
            graph_stock_region,
            replayed["stock_region"],
        )
        graph_rows["candidate_region"]["correctness"] = compare_region(
            graph_stock_region,
            replayed["candidate_region"],
        )
        for row in graph_rows.values():
            row["passed"] = bool(
                row["deterministic_replay_exact"]
                and row["stable_input_pointers"]
                and row["first_replay"]["stable_output_pointers"]
                and row["second_replay"]["stable_output_pointers"]
                and row["correctness"]["passed"]
            )
        document["graph_semantics"] = {
            "production_graph_performance_promotional": False,
            "reason": (
                "frozen TP8/DP8/EP8 prefill uses DP attention and DeepEP; "
                "current ServerArgs disables PCG and BCG"
            ),
            "captures": graph_rows,
            "passed": all(row["passed"] for row in graph_rows.values()),
        }
        document["extension_hits_after_graphs"] = module.extension_hits()
        document["passed"] = bool(
            all(row["passed"] for row in document["leaf_cases"])
            and all(row["passed"] for row in document["region_cases"])
            and document["ownership_and_immutability"]["candidate_inputs_immutable"]
            and document["fail_closed"]["passed"]
            and document["graph_semantics"]["passed"]
            and document["extension_hits_after_graphs"]
            > document["extension_hits_before_graphs"]
        )
        document["status"] = "PASS" if document["passed"] else "FAIL"
    finally:
        region.close()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n")
    print(json.dumps(document, indent=2, sort_keys=True))
    return 0 if document["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
