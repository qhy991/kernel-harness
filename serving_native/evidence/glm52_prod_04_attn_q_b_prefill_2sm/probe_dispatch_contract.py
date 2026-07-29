#!/usr/bin/env python3
"""Task 04 default-off, exact-arm, fallback, and fail-closed dispatch probe.

This is an evidence-only selector probe.  No Task 04 candidate is installed in
SGLang because no candidate passed the production graph performance gates.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _contract_equal(torch: Any, reference: Any, candidate: Any) -> bool:
    return bool(
        tuple(reference.shape) == tuple(candidate.shape) == (4096, 16384)
        and reference.dtype == candidate.dtype == torch.bfloat16
        and tuple(reference.stride()) == tuple(candidate.stride())
        and torch.allclose(
            reference.float(),
            candidate.float(),
            rtol=2e-2,
            atol=2e-2,
            equal_nan=False,
        )
    )


def _exact_metadata(metadata: dict[str, Any]) -> bool:
    return (
        metadata.get("workload") == "linear_attn_q_b_prefill_m4096"
        and metadata.get("family") == "packed_fp8_gemm"
        and metadata.get("phase") == "prefill"
        and metadata.get("boundary") == "packed_gemm_leaf"
        and metadata.get("forward_mode") == "extend"
        and metadata.get("stream_policy") == "attention_current_stream"
        and (
            metadata.get("m"),
            metadata.get("n"),
            metadata.get("k"),
        )
        == (4096, 16384, 2048)
        and metadata.get("a_dtype") == "torch.float8_e4m3fn"
        and metadata.get("b_dtype") == "torch.float8_e4m3fn"
        and metadata.get("a_scale_dtype") == "torch.int32"
        and metadata.get("b_scale_dtype") == "torch.int32"
        and metadata.get("output_dtype") == "torch.bfloat16"
        and metadata.get("a_scale_stride") == [1, 4096]
        and metadata.get("b_scale_stride") == [1, 16384]
        and metadata.get("block_size") == [128, 128]
    )


@dataclass
class Counts:
    hits: int = 0
    misses: int = 0
    fallbacks: int = 0
    candidate_invocations: int = 0
    stock_invocations: int = 0
    post_selection_failures: int = 0


class EvidenceSelector:
    """Minimal fail-closed policy matching the Task 04 dispatch contract."""

    def __init__(
        self,
        *,
        enabled: bool,
        stock: Callable[[], Any],
        candidate: Callable[[], Any],
    ) -> None:
        self.enabled = enabled
        self.stock = stock
        self.candidate = candidate
        self.counts = Counts()

    def _stock(self) -> Any:
        self.counts.stock_invocations += 1
        return self.stock()

    def dispatch(self, metadata: dict[str, Any]) -> tuple[Any, str]:
        if not self.enabled:
            self.counts.misses += 1
            self.counts.fallbacks += 1
            return self._stock(), "stock-default-off"
        if not _exact_metadata(metadata):
            self.counts.misses += 1
            self.counts.fallbacks += 1
            return self._stock(), "stock-unsupported-before-candidate"

        self.counts.hits += 1
        self.counts.candidate_invocations += 1
        try:
            return self.candidate(), "candidate-exact-armed"
        except Exception:
            self.counts.post_selection_failures += 1
            raise


def _representative_capture(
    path: Path,
    implementation: str,
) -> dict[str, Any]:
    result = json.loads(path.read_text())
    captures = [
        capture
        for series in result["series"]
        for capture in series["graph"]["captures"]
        if capture["implementation"] == implementation
    ]
    if not captures:
        raise RuntimeError(
            f"{path}: no graph capture for implementation={implementation}"
        )
    capture = captures[0]
    return {
        "source_result": {
            "path": str(path.resolve()),
            "sha256": _sha256(path),
        },
        "capture_id": capture["capture_id"],
        "non_default_stream": capture["non_default_stream"],
        "input_mutation_replayed": capture["input_mutation_replayed"],
        "output_poison_replayed": capture["output_poison_replayed"],
        "deterministic_replay": capture["deterministic_replay"],
        "forbidden_nodes": capture["forbidden_nodes"],
        "nodes": capture["nodes"],
    }


def _metadata(inputs: dict[str, Any], runtime: Any) -> dict[str, Any]:
    p = runtime.workload.params
    return {
        "workload": runtime.workload.name,
        "family": runtime.workload.family,
        "phase": runtime.workload.phase,
        "boundary": p["boundary"],
        "forward_mode": p["forward_mode"],
        "stream_policy": p["stream_policy"],
        "m": p["m"],
        "n": p["n"],
        "k": p["k"],
        "a_dtype": str(inputs["x_fp8"].dtype),
        "b_dtype": str(inputs["weight_fp8"].dtype),
        "a_scale_dtype": str(inputs["x_scale"].dtype),
        "b_scale_dtype": str(inputs["weight_scale"].dtype),
        "output_dtype": str(runtime.torch.bfloat16),
        "a_scale_stride": list(inputs["x_scale"].stride()),
        "b_scale_stride": list(inputs["weight_scale"].stride()),
        "block_size": list(inputs["block_size"]),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    import torch

    from serving_native.candidates import (
        attn_q_b_prefill_deepgemm_mnk as mnk,
    )
    from serving_native.runner import Runtime, _clone_result
    from serving_native.workloads import get_workload

    runtime = Runtime(
        get_workload("linear_attn_q_b_prefill_m4096"),
        "eager",
    )
    try:
        inputs = runtime.build_inputs()
        runtime._active_inputs = inputs
        metadata = _metadata(inputs, runtime)

        def stock() -> Any:
            value = _clone_result(runtime.reference(inputs)).observed
            torch.cuda.synchronize(runtime.device)
            return value

        def candidate() -> Any:
            value = mnk.run(inputs, runtime)
            torch.cuda.synchronize(runtime.device)
            return value

        stock_oracle = stock()

        disabled = EvidenceSelector(
            enabled=False,
            stock=stock,
            candidate=candidate,
        )
        default_value, default_route = disabled.dispatch(metadata)
        default_off = {
            "route": default_route,
            "counts": asdict(disabled.counts),
            "stock_contract_equal": _contract_equal(
                torch, stock_oracle, default_value
            ),
            "sglang_glm52_opt": os.environ.get("SGLANG_GLM52_OPT"),
        }

        armed = EvidenceSelector(
            enabled=True,
            stock=stock,
            candidate=candidate,
        )
        candidate_value, armed_route = armed.dispatch(metadata)
        exact_armed = {
            "route": armed_route,
            "counts": asdict(armed.counts),
            "candidate_contract_equal": _contract_equal(
                torch, stock_oracle, candidate_value
            ),
            "candidate_identity": mnk.CANDIDATE_IDENTITY,
            "candidate_configuration": mnk.CANDIDATE_CONFIGURATION,
        }

        unsupported_candidate_calls = 0

        def forbidden_candidate() -> Any:
            nonlocal unsupported_candidate_calls
            unsupported_candidate_calls += 1
            raise AssertionError(
                "unsupported metadata reached the candidate"
            )

        unsupported_metadata = dict(metadata)
        unsupported_metadata["m"] = 32
        unsupported = EvidenceSelector(
            enabled=True,
            stock=stock,
            candidate=forbidden_candidate,
        )
        unsupported_value, unsupported_route = unsupported.dispatch(
            unsupported_metadata
        )
        unsupported_fallback = {
            "route": unsupported_route,
            "metadata_delta": {"m": 32},
            "counts": asdict(unsupported.counts),
            "candidate_body_calls": unsupported_candidate_calls,
            "stock_contract_equal": _contract_equal(
                torch, stock_oracle, unsupported_value
            ),
        }

        direct_unsupported_reference_before = (
            runtime.accounting.reference_calls
        )
        bad_runtime = SimpleNamespace(
            workload=SimpleNamespace(
                name=runtime.workload.name,
                family=runtime.workload.family,
                phase=runtime.workload.phase,
                params={**runtime.workload.params, "m": 32},
            ),
            torch=torch,
        )
        direct_unsupported_error = None
        try:
            mnk.run(inputs, bad_runtime)
        except RuntimeError as exc:
            direct_unsupported_error = str(exc)
        direct_explicit_unsupported = {
            "raised": direct_unsupported_error is not None,
            "error": direct_unsupported_error,
            "stock_calls_after_explicit_selection": (
                runtime.accounting.reference_calls
                - direct_unsupported_reference_before
            ),
            "meaning": (
                "An explicitly selected candidate fails closed; it never "
                "silently substitutes stock."
            ),
        }

        class InjectedPostSelectionFailure(RuntimeError):
            pass

        def fail_after_selection() -> Any:
            raise InjectedPostSelectionFailure(
                "task04 intentional post-selection failure"
            )

        failure = EvidenceSelector(
            enabled=True,
            stock=stock,
            candidate=fail_after_selection,
        )
        propagated = False
        failure_text = None
        try:
            failure.dispatch(metadata)
        except InjectedPostSelectionFailure as exc:
            propagated = True
            failure_text = str(exc)
        post_selection_failure = {
            "propagated": propagated,
            "error": failure_text,
            "counts": asdict(failure.counts),
            "stock_retry_after_failure": (
                failure.counts.stock_invocations != 0
            ),
        }

        stock_graph_path = (
            HERE
            / "a0_boundaries_20260729"
            / "region_graph_identity.json"
        )
        candidate_graph_path = (
            HERE
            / "a1_deepgemm_20260729"
            / "mnk_boundaries"
            / "region_graph.json"
        )
        stock_graph = _representative_capture(
            stock_graph_path, "reference"
        )
        candidate_graph = _representative_capture(
            candidate_graph_path, "candidate"
        )
        stock_nodes = stock_graph["nodes"]
        candidate_nodes = candidate_graph["nodes"]
        target_indices = [
            index
            for index, node in enumerate(candidate_nodes)
            if "4096ELj16384ELj2048" in node.get("kernel", "")
        ]
        non_target_equal = (
            len(stock_nodes) == len(candidate_nodes)
            and target_indices == [2]
            and all(
                stock_nodes[index] == candidate_nodes[index]
                for index in range(len(stock_nodes))
                if index != target_indices[0]
            )
        )
        raw_graph_nodes = {
            "stock_default_off_region": stock_graph,
            "candidate_exact_armed_region": candidate_graph,
            "candidate_target_indices": target_indices,
            "only_target_node_substituted": non_target_equal,
        }

        passed = bool(
            default_off["stock_contract_equal"]
            and default_off["counts"]
            == {
                "hits": 0,
                "misses": 1,
                "fallbacks": 1,
                "candidate_invocations": 0,
                "stock_invocations": 1,
                "post_selection_failures": 0,
            }
            and default_off["sglang_glm52_opt"] == "0"
            and exact_armed["candidate_contract_equal"]
            and exact_armed["counts"]
            == {
                "hits": 1,
                "misses": 0,
                "fallbacks": 0,
                "candidate_invocations": 1,
                "stock_invocations": 0,
                "post_selection_failures": 0,
            }
            and unsupported_fallback["stock_contract_equal"]
            and unsupported_fallback["candidate_body_calls"] == 0
            and unsupported_fallback["counts"]["fallbacks"] == 1
            and direct_explicit_unsupported["raised"]
            and direct_explicit_unsupported[
                "stock_calls_after_explicit_selection"
            ]
            == 0
            and post_selection_failure["propagated"]
            and not post_selection_failure["stock_retry_after_failure"]
            and post_selection_failure["counts"][
                "post_selection_failures"
            ]
            == 1
            and not stock_graph["forbidden_nodes"]
            and not candidate_graph["forbidden_nodes"]
            and stock_graph["input_mutation_replayed"]
            and candidate_graph["input_mutation_replayed"]
            and stock_graph["output_poison_replayed"]
            and candidate_graph["output_poison_replayed"]
            and non_target_equal
        )
        document = {
            "schema": "task04_dispatch_contract_probe_v1",
            "passed": passed,
            "scope": (
                "Evidence-only selector semantics. No candidate is installed "
                "or enabled in production because performance gates failed."
            ),
            "production_default": "stock",
            "candidate_enabled_in_sglang": False,
            "metadata": metadata,
            "default_off": default_off,
            "exact_armed": exact_armed,
            "unsupported_fallback_before_candidate": unsupported_fallback,
            "explicit_selected_unsupported": direct_explicit_unsupported,
            "intentional_post_selection_failure": post_selection_failure,
            "raw_graph_nodes": raw_graph_nodes,
            "artifacts": {
                "probe": {
                    "path": str(Path(__file__).resolve()),
                    "sha256": _sha256(Path(__file__).resolve()),
                },
                "candidate": {
                    "path": str(Path(mnk.__file__).resolve()),
                    "sha256": _sha256(Path(mnk.__file__).resolve()),
                },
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
                    "default_off": default_off["counts"],
                    "exact_armed": exact_armed["counts"],
                    "unsupported": unsupported_fallback["counts"],
                    "post_selection_failure": post_selection_failure[
                        "counts"
                    ],
                    "only_target_graph_node_substituted": non_target_equal,
                },
                sort_keys=True,
            )
        )
        return 0 if passed else 2
    finally:
        runtime.close()


if __name__ == "__main__":
    raise SystemExit(main())
