"""Exact, graph-aware runner for the three fixed TP4 AllReduce diagnostics.

This module is intentionally separate from ``serving_native.runner`` so the
existing behavior of the other serving-native workloads remains unchanged.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import statistics
import subprocess
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from types import MappingProxyType, ModuleType
from typing import Any, Callable, Optional

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from serving_native.runner import (
    SGLANG_ROOT,
    Runtime as GenericRuntime,
    TaskResult,
)
from serving_native.workloads import Workload, as_dict, get_workload

ALLREDUCE_TASKS = (
    "tp4_allreduce_decode_m16",
    "tp4_allreduce_decode_m32",
    "tp4_allreduce_prefill",
)
TRACE_ENV = "SGLANG_ALL_REDUCE_TRACE"
SCHEDULED_START_LEAD_NS = 5_000_000
START_RECORD_ENVELOPE_LIMIT_NS = 500_000
MAX_PAIR_ALIGNMENT_ATTEMPTS = 10
DISPATCH_ENV_KEYS = (
    "SGLANG_GLM52_OPT",
    "SGLANG_OPT_USE_CUSTOM_ALL_REDUCE_V2",
    "NCCL_ALGO",
    "NCCL_PROTO",
)


class SharedValidationError(RuntimeError):
    """A validation error aggregated through the TP CPU group."""


class StartAlignmentExhausted(SharedValidationError):
    """A bounded measurement retry failure with a persistable raw ledger."""

    def __init__(self, message: str, receipt: dict[str, Any]):
        super().__init__(message)
        self.receipt = receipt


@dataclass(frozen=True)
class Candidate:
    module: ModuleType
    requested_path: str
    entrypoint: Path
    manifest_root: Path
    entrypoint_sha256: str


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_candidate(path: Optional[str]) -> Optional[Candidate]:
    if path is None:
        return None
    requested = Path(path).expanduser()
    resolved = requested.resolve()
    if resolved.is_dir():
        manifest_root = resolved
        entrypoint = resolved / "candidate.py"
    else:
        manifest_root = resolved.parent
        entrypoint = resolved
    if not entrypoint.is_file():
        raise FileNotFoundError(f"candidate not found: {entrypoint}")

    entrypoint_sha256 = _sha256_file(entrypoint)
    module_name = f"serving_native_tp_allreduce_{entrypoint_sha256[:16]}"
    spec = importlib.util.spec_from_file_location(module_name, entrypoint)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import candidate: {entrypoint}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not callable(getattr(module, "run", None)):
        raise TypeError(f"{entrypoint} must export run(inputs, runtime)")
    if callable(getattr(module, "setup", None)):
        raise TypeError(
            "TP AllReduce candidates must not export setup(inputs, runtime); "
            "initialize lazily during the untimed correctness call"
        )
    return Candidate(
        module=module,
        requested_path=str(requested),
        entrypoint=entrypoint,
        manifest_root=manifest_root,
        entrypoint_sha256=entrypoint_sha256,
    )


def _candidate_manifest(candidate: Candidate) -> dict[str, Any]:
    if Path(candidate.requested_path).expanduser().resolve().is_dir():
        paths = sorted(
            path
            for path in candidate.manifest_root.rglob("*")
            if "__pycache__" not in path.parts and path.suffix != ".pyc"
        )
    else:
        paths = [candidate.entrypoint]

    files: list[dict[str, Any]] = []
    for path in paths:
        relative = str(path.relative_to(candidate.manifest_root))
        if path.is_symlink():
            entry: dict[str, Any] = {
                "path": relative,
                "type": "symlink",
                "target": os.readlink(path),
            }
            resolved = path.resolve()
            if resolved.is_file():
                entry["resolved_size"] = resolved.stat().st_size
                entry["resolved_sha256"] = _sha256_file(resolved)
            files.append(entry)
        elif path.is_file():
            files.append(
                {
                    "path": relative,
                    "type": "file",
                    "size": path.stat().st_size,
                    "sha256": _sha256_file(path),
                }
            )
        elif path.is_dir():
            files.append({"path": relative, "type": "directory"})

    encoded = json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
    return {
        "requested_path": candidate.requested_path,
        "root": str(candidate.manifest_root),
        "entrypoint": str(candidate.entrypoint),
        "entrypoint_sha256_at_import": candidate.entrypoint_sha256,
        "manifest_sha256": hashlib.sha256(encoded).hexdigest(),
        "excluded_generated_files": ["**/__pycache__/**", "**/*.pyc"],
        "entries": files,
    }


def _tensor_identity(tensor: Any) -> dict[str, Any]:
    return {
        "python_id": id(tensor),
        "data_ptr": int(tensor.data_ptr()),
        "storage_data_ptr": int(tensor.untyped_storage().data_ptr()),
        "storage_offset": int(tensor.storage_offset()),
        "shape": list(tensor.shape),
        "stride": list(tensor.stride()),
        "dtype": str(tensor.dtype),
        "device": str(tensor.device),
    }


def _comm_snapshot(comm: Any) -> Optional[dict[str, Any]]:
    if comm is None:
        return None
    fields = {}
    for name in (
        "disabled",
        "max_size",
        "tms_cudagraph",
        "_IS_CAPTURING",
        "override_algo",
        "config",
        "world_size",
        "rank",
        "local_size",
        "full_nvlink",
    ):
        if hasattr(comm, name):
            fields[name] = repr(getattr(comm, name))
    return {
        "python_id": id(comm),
        "class": f"{type(comm).__module__}.{type(comm).__qualname__}",
        "fields": fields,
    }


class AllReduceRuntime(GenericRuntime):
    def __init__(
        self,
        workload: Workload,
        *,
        execution_mode: str,
        stream_mode: str,
    ):
        if workload.name not in ALLREDUCE_TASKS or workload.family != "allreduce":
            raise RuntimeError(
                f"tp_allreduce_runner refuses non-goal workload {workload.name}"
            )
        super().__init__(workload)
        self.execution_mode = execution_mode
        self.stream_mode = stream_mode
        self.default_stream = self.torch.cuda.default_stream(self.device)
        self.execution_stream = (
            self.default_stream
            if stream_mode == "default"
            else self.torch.cuda.Stream(device=self.device)
        )
        self._source_variants = None
        self._source_variant_guards = None
        self._expected_variants = None
        self._expected_variant_guards = None
        self._expected = None
        self._active_variant = 0
        self.probe = None
        self.probe_expected = None
        self.probe_indices = None
        self._probe_expected_variants = None
        self._probe_expected_variant_guards = None
        self._probe_indices_guard = None
        self.consumer = None
        self.consumer_expected = None
        self._consumer_expected_variants = None
        self._consumer_expected_variant_guards = None
        self.probe_positions: list[list[int]] = []
        self.readiness_wait_count = 0
        self._captured_graphs: list[Any] = []

        # Group construction and candidate import can enqueue work on the
        # default stream. Always establish the default-to-selected-stream edge
        # outside capture and timing, including the default-stream no-op case.
        self.establish_default_to_execution_readiness()

    @contextmanager
    def use_execution_stream(self):
        with self.torch.cuda.stream(self.execution_stream):
            yield

    def establish_default_to_execution_readiness(self) -> None:
        self.execution_stream.wait_stream(self.default_stream)
        self.readiness_wait_count += 1

    def _build_allreduce(self) -> dict[str, Any]:
        p = self.workload.params
        if p != {
            "local_tokens": p["local_tokens"],
            "hidden": 6144,
            "dtype": "bfloat16",
        }:
            raise RuntimeError(f"unexpected TP AllReduce workload contract: {p}")

        # The signed base is bounded by 63. TP4 proper-subset sums stay within
        # 198 and the final sum within 252, so every possible reduction order
        # remains in BF16's consecutive-integer range.
        rows = self.torch.arange(
            p["local_tokens"], device=self.device, dtype=self.torch.int32
        ).remainder_(127)
        columns = self.torch.arange(
            p["hidden"], device=self.device, dtype=self.torch.int32
        ).remainder_(127)
        row_grid = rows.unsqueeze(1)
        column_grid = columns.unsqueeze(0)
        hashed = (
            row_grid.mul(37)
            .add(column_grid.mul(17))
            .add(row_grid.mul(column_grid).mul_(13))
            .remainder_(127)
        )
        # For even world sizes this produces symmetric odd rank terms, e.g.
        # TP4 -> {-3, -1, 1, 3}; their exact sum is zero.
        rank_term = 2 * self.rank - (self.world_size - 1)
        bases = [hashed.add(shift).remainder(127).sub(63) for shift in (0, 31)]
        self._source_variants = [
            base.add(rank_term).to(self.torch.bfloat16).contiguous() for base in bases
        ]
        self._expected_variants = [
            base.mul(self.world_size).to(self.torch.bfloat16).contiguous()
            for base in bases
        ]
        self._source_variant_guards = [item.clone() for item in self._source_variants]
        self._expected_variant_guards = [
            item.clone() for item in self._expected_variants
        ]
        self._expected = self._expected_variants[0]
        return {
            "source": self._source_variants[0],
            "local": self.torch.empty_like(self._source_variants[0]),
        }

    def initialize_probe(self, inputs: dict[str, Any]) -> None:
        rows, columns = inputs["local"].shape
        row_positions = sorted(
            {0, min(1, rows - 1), rows // 3, rows // 2, max(0, rows - 2), rows - 1}
        )
        column_positions = sorted(
            {
                0,
                1,
                2,
                3,
                columns // 3,
                columns // 2,
                max(0, columns - 4),
                max(0, columns - 3),
                max(0, columns - 2),
                columns - 1,
            }
        )
        self.probe_positions = [
            [row, column] for row in row_positions for column in column_positions
        ]
        flat_indices = [row * columns + column for row, column in self.probe_positions]
        self.probe_indices = self.torch.tensor(
            flat_indices, device=self.device, dtype=self.torch.int64
        )
        self.probe = self.torch.empty(
            len(flat_indices), device=self.device, dtype=self.torch.bfloat16
        )
        self.consumer = self.torch.empty_like(inputs["local"])
        self._consumer_expected_variants = [
            expected.neg() for expected in self._expected_variants
        ]
        self._probe_expected_variants = [
            expected.view(-1).index_select(0, self.probe_indices)
            for expected in self._consumer_expected_variants
        ]
        self.consumer_expected = self._consumer_expected_variants[0]
        self.probe_expected = self._probe_expected_variants[0]
        self._probe_indices_guard = self.probe_indices.clone()
        self._consumer_expected_variant_guards = [
            item.clone() for item in self._consumer_expected_variants
        ]
        self._probe_expected_variant_guards = [
            item.clone() for item in self._probe_expected_variants
        ]
        self.establish_default_to_execution_readiness()

    def prepare_for_call(self, inputs: dict[str, Any], variant: int) -> None:
        self._active_variant = int(variant) % len(self._source_variants)
        self._expected = self._expected_variants[self._active_variant]
        self.consumer_expected = self._consumer_expected_variants[self._active_variant]
        self.probe_expected = self._probe_expected_variants[self._active_variant]
        inputs["local"].copy_(self._source_variants[self._active_variant])
        self.consumer.fill_(float("nan"))
        self.probe.fill_(float("nan"))

    def gather_cpu(self, value: Any) -> list[Any]:
        gathered = [None] * self.world_size
        self.torch.distributed.all_gather_object(
            gathered, value, group=self.tp_group.cpu_group
        )
        return gathered

    def cpu_barrier(self) -> None:
        self.torch.distributed.barrier(group=self.tp_group.cpu_group)

    def align_scheduled_start(self) -> tuple[int, list[int]]:
        """Return after every same-host rank reaches one common launch deadline."""
        arrivals_ns = [
            int(value) for value in self.gather_cpu(time.perf_counter_ns())
        ]
        target_ns = max(arrivals_ns) + SCHEDULED_START_LEAD_NS
        while time.perf_counter_ns() < target_ns:
            pass
        return target_ns, arrivals_ns

    def candidate_guard_snapshot(self, inputs: dict[str, Any]) -> dict[str, Any]:
        group = self.tp_group
        return {
            "input_keys": sorted(inputs),
            "source": _tensor_identity(inputs["source"]),
            "local": _tensor_identity(inputs["local"]),
            "source_variants": [
                _tensor_identity(item) for item in self._source_variants
            ],
            "source_variant_guards": [
                _tensor_identity(item) for item in self._source_variant_guards
            ],
            "expected_variants": [
                _tensor_identity(item) for item in self._expected_variants
            ],
            "expected_variant_guards": [
                _tensor_identity(item) for item in self._expected_variant_guards
            ],
            "probe": _tensor_identity(self.probe),
            "probe_indices": _tensor_identity(self.probe_indices),
            "probe_indices_guard": _tensor_identity(self._probe_indices_guard),
            "probe_expected_variants": [
                _tensor_identity(item) for item in self._probe_expected_variants
            ],
            "probe_expected_variant_guards": [
                _tensor_identity(item) for item in self._probe_expected_variant_guards
            ],
            "consumer": _tensor_identity(self.consumer),
            "consumer_expected_variants": [
                _tensor_identity(item) for item in self._consumer_expected_variants
            ],
            "consumer_expected_variant_guards": [
                _tensor_identity(item)
                for item in self._consumer_expected_variant_guards
            ],
            "runtime_reference_function": id(type(self).reference),
            "runtime_reference_override": repr(self.__dict__.get("reference")),
            "runtime_tp_group_id": id(self.tp_group),
            "runtime_device_group_id": id(self.device_group),
            "runtime_execution_mode": self.execution_mode,
            "runtime_stream_mode": self.stream_mode,
            "group": {
                "python_id": id(group),
                "all_reduce_function": id(type(group).all_reduce),
                "device_group_id": id(group.device_group),
                "cpu_group_id": id(group.cpu_group),
                "ranks": list(group.ranks),
                "world_size": group.world_size,
                "rank": group.rank,
                "ca_comm": _comm_snapshot(group.ca_comm),
                "qr_comm": _comm_snapshot(group.qr_comm),
                "pymscclpp_comm": _comm_snapshot(group.pymscclpp_comm),
                "torch_symm_mem_comm": _comm_snapshot(group.torch_symm_mem_comm),
                "pynccl_comm": _comm_snapshot(group.pynccl_comm),
            },
            "execution_stream_id": id(self.execution_stream),
            "execution_stream": int(self.execution_stream.cuda_stream),
            "env": {key: os.environ.get(key) for key in DISPATCH_ENV_KEYS},
        }

    def validate_candidate_guard(
        self,
        inputs: dict[str, Any],
        baseline: dict[str, Any],
        *,
        full_values: bool,
    ) -> None:
        with self.use_execution_stream():
            current = self.candidate_guard_snapshot(inputs)
            if current != baseline:
                raise AssertionError(
                    "candidate mutated or rebound inputs/coordinator dispatch state: "
                    f"before={baseline}, after={current}"
                )
            if full_values:
                for value, guard in zip(
                    self._source_variants, self._source_variant_guards
                ):
                    if not self.torch.equal(value, guard):
                        raise AssertionError("candidate modified source variants")
                for value, guard in zip(
                    self._expected_variants, self._expected_variant_guards
                ):
                    if not self.torch.equal(value, guard):
                        raise AssertionError("candidate modified expected variants")
                if not self.torch.equal(self.probe_indices, self._probe_indices_guard):
                    raise AssertionError("candidate modified readiness-probe indices")
                for value, guard in zip(
                    self._probe_expected_variants,
                    self._probe_expected_variant_guards,
                ):
                    if not self.torch.equal(value, guard):
                        raise AssertionError(
                            "candidate modified readiness-probe expected variants"
                        )
                for value, guard in zip(
                    self._consumer_expected_variants,
                    self._consumer_expected_variant_guards,
                ):
                    if not self.torch.equal(value, guard):
                        raise AssertionError(
                            "candidate modified consumer expected variants"
                        )
        if full_values:
            self.execution_stream.synchronize()

    def dispatch_snapshot(
        self, inputs: dict[str, Any], *, phase: str
    ) -> dict[str, Any]:
        inp = inputs["local"]
        group = self.tp_group

        def predicate(comm: Any, method: str) -> dict[str, Any]:
            if comm is None:
                return {"value": False}
            try:
                return {"value": bool(getattr(comm, method)(inp))}
            except Exception as exc:
                return {"value": None, "error": f"{type(exc).__name__}: {exc}"}

        py = predicate(group.pymscclpp_comm, "should_mscclpp_allreduce")
        custom = predicate(group.ca_comm, "should_custom_ar")
        quick = predicate(group.qr_comm, "should_quick_allreduce")
        torch_symm = predicate(
            group.torch_symm_mem_comm, "should_torch_symm_mem_allreduce"
        )
        try:
            symmetric_pool = {"value": bool(group.is_symmetric_memory_enabled())}
        except Exception as exc:
            symmetric_pool = {
                "value": None,
                "error": f"{type(exc).__name__}: {exc}",
            }

        py_ok = bool(py.get("value"))
        custom_ok = bool(
            group.ca_comm is not None
            and not getattr(group.ca_comm, "disabled", True)
            and custom.get("value")
        )
        quick_ok = bool(
            group.qr_comm is not None
            and not getattr(group.qr_comm, "disabled", True)
            and quick.get("value")
        )
        torch_symm_ok = bool(
            group.torch_symm_mem_comm is not None
            and not getattr(group.torch_symm_mem_comm, "disabled", True)
            and torch_symm.get("value")
        )
        if group.pynccl_comm is not None and symmetric_pool.get("value") and not py_ok:
            selected = "pynccl_symmetric_inplace"
        elif custom_ok and not py_ok:
            selected = "custom_all_reduce_outplace"
        elif quick_ok:
            selected = "quick_all_reduce_outplace"
        elif py_ok:
            selected = "pymscclpp_outplace"
        elif torch_symm_ok:
            selected = "torch_symm_mem_outplace"
        elif group.pynccl_comm is not None and not getattr(
            group.pynccl_comm, "disabled", True
        ):
            selected = "pynccl_inplace"
        else:
            selected = "torch_distributed_inplace"

        algorithm = None
        if group.ca_comm is not None and hasattr(group.ca_comm, "_determine_algo"):
            try:
                algo = group.ca_comm._determine_algo(inp)
                algorithm = str(getattr(algo, "name", algo))
            except Exception as exc:
                algorithm = f"unresolved: {type(exc).__name__}: {exc}"

        if selected == "custom_all_reduce_outplace":
            selected_algorithm = algorithm
        elif selected == "quick_all_reduce_outplace":
            selected_algorithm = "QUICK_REDUCE_SUM"
        elif selected == "pymscclpp_outplace":
            selected_algorithm = "MSCCLPP_SUM"
        elif selected == "torch_symm_mem_outplace":
            selected_algorithm = "TORCH_SYMM_MEM_SUM"
        elif selected.startswith("pynccl"):
            selected_algorithm = "NCCL_SUM"
        else:
            selected_algorithm = "SUM"

        current_stream = self.torch.cuda.current_stream(self.device)
        return {
            "phase": phase,
            "rank": self.rank,
            "group_name": group.unique_name,
            "group_ranks": list(group.ranks),
            "world_size": group.world_size,
            "local_size": group.local_size,
            "shape": list(inp.shape),
            "stride": list(inp.stride()),
            "dtype": str(inp.dtype),
            "message_bytes": inp.numel() * inp.element_size(),
            "execution_mode": self.execution_mode,
            "stream": {
                "requested": self.stream_mode,
                "cuda_stream": int(current_stream.cuda_stream),
            },
            "communicators": {
                "custom": {
                    **(_comm_snapshot(group.ca_comm) or {}),
                    "should_custom_ar": custom,
                    "algorithm": algorithm,
                },
                "quick": {
                    **(_comm_snapshot(group.qr_comm) or {}),
                    "should_quick_allreduce": quick,
                },
                "pymscclpp": {
                    **(_comm_snapshot(group.pymscclpp_comm) or {}),
                    "should_mscclpp_allreduce": py,
                },
                "torch_symmetric_memory": {
                    **(_comm_snapshot(group.torch_symm_mem_comm) or {}),
                    "should_torch_symm_mem_allreduce": torch_symm,
                },
                "pynccl": {
                    **(_comm_snapshot(group.pynccl_comm) or {}),
                    "symmetric_pool_enabled": symmetric_pool,
                },
            },
            "predicted_reference_backend": selected,
            "predicted_reference_algorithm": selected_algorithm,
        }

    def close_best_effort(self, *, failed: bool) -> None:
        if not self.torch.distributed.is_initialized():
            return
        if not failed:
            # A captured raw c10d AllReduce can leave the NCCL communicator
            # unable to service GenericRuntime.close()'s device-group entry
            # barrier even after every measured replay and result-persistence
            # acknowledgement completed.  SGLang's GroupCoordinator.barrier()
            # deliberately uses its CPU group for the same reason.  Preserve
            # fail-closed teardown errors, but never enqueue a fresh NCCL
            # collective solely to rendezvous at process shutdown.
            self.cpu_barrier()
            try:
                from sglang.srt.distributed.parallel_state import (
                    destroy_model_parallel,
                )

                destroy_model_parallel()
            finally:
                self.torch.distributed.destroy_process_group()
            return
        # A shared validation failure must not send one rank into another NCCL
        # barrier. Tear down without the normal close() entry barrier.
        try:
            from sglang.srt.distributed.parallel_state import destroy_model_parallel

            destroy_model_parallel()
        except Exception:
            pass
        try:
            self.torch.distributed.destroy_process_group()
        except Exception:
            pass

    def register_captured_graph(self, graph: Any) -> None:
        # Register before capture begins. An exception traceback can otherwise
        # retain a partially captured NCCL graph that never reaches its replay
        # callable, leaving teardown unable to find it.
        self._captured_graphs.append(graph)

    def release_captured_graphs(
        self,
        callables: tuple[Optional[Callable[[], TaskResult]], ...],
        *,
        failed: bool,
    ) -> bool:
        """Reset captured graphs before their NCCL process groups are destroyed."""

        local: dict[str, Any] = {"rank": self.rank, "errors": []}
        try:
            self.execution_stream.synchronize()
        except BaseException as exc:
            local["errors"].append(f"stream synchronize: {_error_text(exc)}")
        seen: set[int] = set()
        graphs: list[Any] = []
        # Reverse creation order puts the candidate graph before the reference
        # graph and covers a graph whose capture failed before returning a
        # replay callable.
        for graph in reversed(self._captured_graphs):
            if id(graph) not in seen:
                seen.add(id(graph))
                graphs.append(graph)
        for fn in callables:
            graph = getattr(fn, "__serving_native_graph__", None)
            if graph is None:
                continue
            if id(graph) not in seen:
                seen.add(id(graph))
                graphs.append(graph)
        for graph in graphs:
            try:
                graph.reset()
            except BaseException as exc:
                local["errors"].append(f"graph reset: {_error_text(exc)}")
        # Always sever runner-owned graph references. If reset failed, the
        # caller skips explicit process-group destruction so graph destructors
        # run before any communicator teardown attempted by interpreter unwind.
        self._captured_graphs.clear()
        for fn in callables:
            if hasattr(fn, "__serving_native_graph__"):
                delattr(fn, "__serving_native_graph__")
        if failed:
            # A shared run failure may leave ranks on different paths. Avoid a
            # new rendezvous and retain the existing barrier-free teardown.
            return not local["errors"]
        gathered = self.gather_cpu(local)
        reset_failures = [item for item in gathered if item["errors"]]
        if reset_failures:
            raise SharedValidationError(
                "captured graph release failed collectively: "
                f"{json.dumps(reset_failures, sort_keys=True)}"
            )
        return True


def _normalize_result(value: Any) -> TaskResult:
    return value if isinstance(value, TaskResult) else TaskResult(value)


def _error_text(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"


def _gather_status_or_raise(
    runtime: AllReduceRuntime,
    *,
    label: str,
    local: dict[str, Any],
) -> list[dict[str, Any]]:
    gathered = runtime.gather_cpu(local)
    failures = [item for item in gathered if item.get("error")]
    if failures:
        raise SharedValidationError(
            f"{label} failed collectively: {json.dumps(failures, sort_keys=True)}"
        )
    return gathered


def _collective_python_action(
    runtime: AllReduceRuntime,
    *,
    label: str,
    fn: Callable[[], Any],
) -> tuple[Any, list[dict[str, Any]]]:
    value = None
    try:
        value = fn()
        local = {"rank": runtime.rank, "error": None}
    except BaseException as exc:
        local = {"rank": runtime.rank, "error": _error_text(exc)}
    gathered = _gather_status_or_raise(runtime, label=label, local=local)
    return value, gathered


def _tensor_contract(tensor: Any) -> dict[str, Any]:
    return {
        "shape": list(tensor.shape),
        "stride": list(tensor.stride()),
        "dtype": str(tensor.dtype),
        "device": str(tensor.device),
    }


def _validate_full_result(
    runtime: AllReduceRuntime,
    inputs: dict[str, Any],
    result: TaskResult,
    *,
    reference_contract: Optional[dict[str, Any]],
) -> dict[str, Any]:
    torch = runtime.torch
    output = result.observed
    if not torch.is_tensor(output):
        raise AssertionError("AllReduce output is not a tensor")
    expected = runtime._expected
    expected_meta = _tensor_contract(expected)
    output_meta = _tensor_contract(output)
    if output_meta != expected_meta:
        raise AssertionError(f"output ABI differs: {output_meta} != {expected_meta}")
    if not torch.equal(output, expected):
        difference = (output.float() - expected.float()).abs().max().item()
        raise AssertionError(f"exact AllReduce mismatch; max abs diff={difference}")
    current_source = runtime._source_variants[runtime._active_variant]
    if not torch.equal(
        current_source, runtime._source_variant_guards[runtime._active_variant]
    ):
        raise AssertionError("active immutable source variant was modified")

    local = inputs["local"]
    local_is_source = torch.equal(local, current_source)
    local_is_reduced = torch.equal(local, expected)
    if not local_is_source and not local_is_reduced:
        raise AssertionError("local poststate is neither source nor exact reduction")
    output_aliases_local = output.data_ptr() == local.data_ptr()
    local_poststate = "source" if local_is_source else "reduced"
    if output_aliases_local and local_poststate != "reduced":
        raise AssertionError("output aliases local without the reduced poststate")

    contract = {
        "output": output_meta,
        "output_aliases_local": output_aliases_local,
        "local_poststate": local_poststate,
        "source_immutable": True,
        "exact_values": True,
    }
    if reference_contract is not None and contract != reference_contract:
        raise AssertionError(
            "candidate destructive/alias ABI differs from reference: "
            f"{contract} != {reference_contract}"
        )
    return contract


def _invoke(
    runtime: AllReduceRuntime,
    inputs: dict[str, Any],
    fn: Callable[[], TaskResult],
    *,
    label: str,
    sample_index: int,
    position: int,
    variant: int,
    full_validation: bool,
    reference_contract: Optional[dict[str, Any]],
    candidate_guard: Optional[dict[str, Any]],
) -> tuple[TaskResult, Optional[dict[str, Any]], dict[str, Any]]:
    torch = runtime.torch
    result: Optional[TaskResult] = None
    contract = None
    local: dict[str, Any] = {"rank": runtime.rank, "error": None}
    try:
        with runtime.use_execution_stream():
            runtime.prepare_for_call(inputs, variant)
            start = torch.cuda.Event(enable_timing=True)
            collective_end = torch.cuda.Event(enable_timing=True)
            ready_end = torch.cuda.Event(enable_timing=True)
            # A device-group barrier is asynchronous with respect to the host
            # and can leave its cross-rank wait between the start event and the
            # collective. Complete restoration first. The CPU all-gather then
            # selects one same-host monotonic deadline five milliseconds after
            # the latest arrival; each rank busy-waits to avoid scheduler wakeup
            # jitter. Host brackets keep the actual launch envelope auditable.
            runtime.execution_stream.synchronize()
            (
                scheduled_start_target_ns,
                scheduled_start_arrival_ns_by_rank,
            ) = runtime.align_scheduled_start()
            start_record_before_ns = time.perf_counter_ns()
            start.record(runtime.execution_stream)
            start_record_after_ns = time.perf_counter_ns()
            local["scheduled_start_target_ns"] = scheduled_start_target_ns
            local["scheduled_start_arrival_ns_by_rank"] = (
                scheduled_start_arrival_ns_by_rank
            )
            local["start_record_bracket_ns"] = [
                start_record_before_ns,
                start_record_after_ns,
            ]
            result = _normalize_result(fn())
            collective_end.record(runtime.execution_stream)
            output = result.observed
            if not torch.is_tensor(output):
                raise AssertionError("AllReduce output is not a tensor")
            output_contract = _tensor_contract(output)
            expected_contract = _tensor_contract(runtime._expected)
            if output_contract != expected_contract:
                raise AssertionError(
                    f"AllReduce output ABI {output_contract} != {expected_contract}"
                )
            # A full-tensor same-stream consumer makes readiness observable for
            # every element, not just the sampled positions. Alternating exact
            # variants ensure a persistent graph output cannot pass with a
            # stale result from the preceding replay.
            torch.neg(output, out=runtime.consumer)
            torch.index_select(
                runtime.consumer.view(-1),
                0,
                runtime.probe_indices,
                out=runtime.probe,
            )
            ready_end.record(runtime.execution_stream)

        # Wait only for the selected stream. If a backend returned from an
        # internal stream without establishing dependency, the in-stream probe
        # remains poisoned/stale and fails below even though a later device sync
        # could have hidden the bug.
        ready_end.synchronize()
        collective_ms = float(start.elapsed_time(collective_end))
        ready_ms = float(start.elapsed_time(ready_end))

        with runtime.use_execution_stream():
            if not torch.equal(runtime.consumer, runtime.consumer_expected):
                raise AssertionError(
                    "full-tensor same-stream consumer does not equal the exact variant"
                )
            if not torch.equal(runtime.probe, runtime.probe_expected):
                raise AssertionError(
                    "in-stream readiness probe does not equal the exact output slice"
                )
            if candidate_guard is not None:
                runtime.validate_candidate_guard(
                    inputs, candidate_guard, full_values=False
                )
            if full_validation:
                contract = _validate_full_result(
                    runtime,
                    inputs,
                    result,
                    reference_contract=reference_contract,
                )
        runtime.execution_stream.synchronize()
        local.update(
            {
                "collective_ms": collective_ms,
                "ready_ms": ready_ms,
                "contract": contract,
            }
        )
    except BaseException as exc:
        try:
            runtime.execution_stream.synchronize()
        except BaseException as sync_exc:
            local["stream_sync_error"] = _error_text(sync_exc)
        local["error"] = _error_text(exc)

    gathered = _gather_status_or_raise(runtime, label=label, local=local)
    assert result is not None
    collective_rank_ms = [float(item["collective_ms"]) for item in gathered]
    ready_rank_ms = [float(item["ready_ms"]) for item in gathered]
    start_record_brackets_ns = [
        [int(value) for value in item["start_record_bracket_ns"]]
        for item in gathered
    ]
    scheduled_start_targets_ns = [
        int(item["scheduled_start_target_ns"]) for item in gathered
    ]
    scheduled_start_arrivals_ns = [
        int(value)
        for value in gathered[0]["scheduled_start_arrival_ns_by_rank"]
    ]
    sample = {
        "sample_index": sample_index,
        "position": position,
        "variant": variant,
        "scheduled_start_arrival_ns_by_rank": scheduled_start_arrivals_ns,
        "scheduled_start_target_ns_by_rank": scheduled_start_targets_ns,
        "start_record_bracket_ns_by_rank": start_record_brackets_ns,
        "start_record_envelope_span_ns": max(
            bracket[1] for bracket in start_record_brackets_ns
        )
        - min(bracket[0] for bracket in start_record_brackets_ns),
        "readiness_probe_exact": True,
        "collective_only": {
            "local_ms": float(local["collective_ms"]),
            "rank_ms": collective_rank_ms,
            "rank_max_ms": max(collective_rank_ms),
        },
        "ready_region": {
            "local_ms": float(local["ready_ms"]),
            "rank_ms": ready_rank_ms,
            "rank_max_ms": max(ready_rank_ms),
        },
    }
    return result, contract, sample


def _start_alignment_rejection(
    sample: dict[str, Any], *, side: str
) -> Optional[dict[str, Any]]:
    """Validate host-only launch metadata and classify one retryable skew."""

    arrivals = sample.get("scheduled_start_arrival_ns_by_rank")
    targets = sample.get("scheduled_start_target_ns_by_rank")
    brackets = sample.get("start_record_bracket_ns_by_rank")
    recorded_span = sample.get("start_record_envelope_span_ns")
    if (
        not isinstance(arrivals, list)
        or len(arrivals) != 4
        or any(
            not isinstance(value, int)
            or isinstance(value, bool)
            or value <= 0
            for value in arrivals
        )
        or not isinstance(targets, list)
        or len(targets) != 4
        or any(
            not isinstance(value, int)
            or isinstance(value, bool)
            or value <= 0
            for value in targets
        )
        or len(set(targets)) != 1
        or not isinstance(brackets, list)
        or len(brackets) != 4
        or any(
            not isinstance(bracket, list)
            or len(bracket) != 2
            or any(
                not isinstance(value, int)
                or isinstance(value, bool)
                or value <= 0
                for value in bracket
            )
            or bracket[1] < bracket[0]
            for bracket in brackets
        )
        or not isinstance(recorded_span, int)
        or isinstance(recorded_span, bool)
        or recorded_span < 0
    ):
        raise ValueError(f"{side} has malformed scheduled-start metadata")

    expected_target = max(arrivals) + SCHEDULED_START_LEAD_NS
    if targets[0] != expected_target:
        raise ValueError(
            f"{side} scheduled target {targets[0]} != {expected_target}"
        )
    if any(
        bracket[0] < target for bracket, target in zip(brackets, targets)
    ):
        raise ValueError(f"{side} recorded a start event before its common target")
    derived_span = max(bracket[1] for bracket in brackets) - min(
        bracket[0] for bracket in brackets
    )
    if recorded_span != derived_span:
        raise ValueError(
            f"{side} recorded start span {recorded_span} != {derived_span}"
        )
    if derived_span <= START_RECORD_ENVELOPE_LIMIT_NS:
        return None
    return {
        "side": side,
        "start_record_envelope_span_ns": derived_span,
        "limit_ns": START_RECORD_ENVELOPE_LIMIT_NS,
    }


def _pair_alignment_rejections(
    samples: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Return retry reasons using no CUDA latency or output measurement."""

    reasons = []
    for side, sample in samples.items():
        reason = _start_alignment_rejection(sample, side=side)
        if reason is not None:
            reasons.append(reason)
    return reasons


def _measurement_alignment_receipt(
    *,
    requested_logical_pairs: int,
    initial_variant: int,
    measurement_attempts: list[dict[str, Any]],
) -> dict[str, Any]:
    accepted_attempts = sum(
        bool(attempt["accepted"]) for attempt in measurement_attempts
    )
    rejected_attempts = len(measurement_attempts) - accepted_attempts
    return {
        "policy": {
            "start_record_envelope_limit_ns": START_RECORD_ENVELOPE_LIMIT_NS,
            "max_pair_attempts": MAX_PAIR_ALIGNMENT_ATTEMPTS,
            "requested_logical_pairs": requested_logical_pairs,
            "accepted_pair_attempts": accepted_attempts,
            "rejected_pair_attempts": rejected_attempts,
            "total_pair_attempts": len(measurement_attempts),
            "initial_input_variant": initial_variant,
            "next_input_variant": (
                initial_variant + len(measurement_attempts)
            )
            % 2,
            "admission_fields": [
                "scheduled_start_arrival_ns_by_rank",
                "scheduled_start_target_ns_by_rank",
                "start_record_bracket_ns_by_rank",
                "start_record_envelope_span_ns",
            ],
            "latency_fields_excluded": True,
        },
        "measurement_attempts": measurement_attempts,
    }


def _capture_callable(
    runtime: AllReduceRuntime,
    inputs: dict[str, Any],
    fn: Callable[[], TaskResult],
    *,
    label: str,
    candidate_guard: Optional[dict[str, Any]],
    variant: int,
) -> tuple[Callable[[], TaskResult], list[dict[str, Any]]]:
    torch = runtime.torch
    graph = None
    captured_result = None
    diagnostics = None
    local: dict[str, Any] = {"rank": runtime.rank, "error": None}
    try:
        runtime.establish_default_to_execution_readiness()
        with runtime.use_execution_stream():
            runtime.prepare_for_call(inputs, variant)
        runtime.execution_stream.synchronize()
        runtime.cpu_barrier()

        graph = torch.cuda.CUDAGraph()
        runtime.register_captured_graph(graph)
        with runtime.tp_group.graph_capture(stream=runtime.execution_stream) as context:
            diagnostics = runtime.dispatch_snapshot(inputs, phase=f"{label}_capture")
            with torch.cuda.graph(graph, stream=context.stream):
                captured_result = fn()
        runtime.establish_default_to_execution_readiness()
        runtime.execution_stream.synchronize()
        if candidate_guard is not None:
            with runtime.use_execution_stream():
                runtime.validate_candidate_guard(
                    inputs, candidate_guard, full_values=True
                )
            runtime.execution_stream.synchronize()
        local["diagnostics"] = diagnostics
    except BaseException as exc:
        try:
            runtime.execution_stream.synchronize()
        except BaseException as sync_exc:
            local["stream_sync_error"] = _error_text(sync_exc)
        local["error"] = _error_text(exc)

    gathered = _gather_status_or_raise(
        runtime, label=f"{label} graph capture", local=local
    )
    assert graph is not None and captured_result is not None

    def replay() -> TaskResult:
        graph.replay()
        return captured_result

    replay.__serving_native_graph__ = graph
    return replay, [item["diagnostics"] for item in gathered]


def _metric_summary(samples: list[dict[str, Any]], metric: str) -> dict[str, float]:
    values = [float(item[metric]["rank_max_ms"]) for item in samples]
    ordered = sorted(values)
    p95_index = min(len(ordered) - 1, max(0, int(0.95 * len(ordered)) - 1))
    return {
        "median_ms": statistics.median(values),
        "min_ms": min(values),
        "p95_ms": ordered[p95_index],
    }


def _sample_summary(samples: list[dict[str, Any]]) -> dict[str, Any]:
    collective = _metric_summary(samples, "collective_only")
    ready = _metric_summary(samples, "ready_region")
    overheads = [
        item["ready_region"]["rank_max_ms"] - item["collective_only"]["rank_max_ms"]
        for item in samples
    ]
    return {
        "collective_only": collective,
        "ready_region": ready,
        "readiness_probe_overhead_median_ms": statistics.median(overheads),
        "gate_metric": "ready_region.rank_max_ms",
    }


def _run_warmups(
    runtime: AllReduceRuntime,
    inputs: dict[str, Any],
    reference_fn: Callable[[], TaskResult],
    candidate_fn: Optional[Callable[[], TaskResult]],
    *,
    warmup: int,
    initial_variant: int,
    reference_contract: dict[str, Any],
    candidate_guard: Optional[dict[str, Any]],
) -> tuple[list[list[str]], list[int]]:
    order: list[list[str]] = []
    variants: list[int] = []
    for index in range(warmup):
        variant = (initial_variant + index) % 2
        pair = (
            [("reference", reference_fn)]
            if candidate_fn is None
            else (
                [("reference", reference_fn), ("candidate", candidate_fn)]
                if index % 2 == 0
                else [("candidate", candidate_fn), ("reference", reference_fn)]
            )
        )
        order.append([name for name, _ in pair])
        variants.append(variant)
        for position, (name, fn) in enumerate(pair):
            _invoke(
                runtime,
                inputs,
                fn,
                label=f"warmup {index} {name}",
                sample_index=index,
                position=position,
                variant=variant,
                full_validation=False,
                reference_contract=reference_contract if name == "candidate" else None,
                candidate_guard=candidate_guard if name == "candidate" else None,
            )
    return order, variants


def _run_measurements(
    runtime: AllReduceRuntime,
    inputs: dict[str, Any],
    reference_fn: Callable[[], TaskResult],
    candidate_fn: Optional[Callable[[], TaskResult]],
    *,
    repeat: int,
    initial_variant: int,
    reference_contract: dict[str, Any],
    candidate_guard: Optional[dict[str, Any]],
    nvtx_range: str,
) -> tuple[
    list[dict[str, Any]],
    Optional[list[dict[str, Any]]],
    list[list[str]],
    dict[str, Any],
]:
    reference_samples: list[dict[str, Any]] = []
    candidate_samples: Optional[list[dict[str, Any]]] = (
        [] if candidate_fn is not None else None
    )
    order: list[list[str]] = []
    measurement_attempts: list[dict[str, Any]] = []
    attempt_id = 0

    runtime.execution_stream.synchronize()
    runtime.cpu_barrier()
    # One rank owns the process-tree capture trigger. A second CPU-group
    # barrier ensures every rank begins only after rank 0 has entered the
    # range; the final barrier keeps rank 0 from ending it early.
    if runtime.rank == 0:
        runtime.torch.cuda.nvtx.range_push(nvtx_range)
    runtime.cpu_barrier()
    try:
        for index in range(repeat):
            pair = (
                [("reference", reference_fn)]
                if candidate_fn is None
                else (
                    [("reference", reference_fn), ("candidate", candidate_fn)]
                    if index % 2 == 0
                    else [("candidate", candidate_fn), ("reference", reference_fn)]
                )
            )
            pair_order = [name for name, _ in pair]
            for retry_ordinal in range(MAX_PAIR_ALIGNMENT_ATTEMPTS):
                # The order is fixed by the logical pair, but the exact input
                # variant alternates for every physical attempt. This prevents
                # a rejected replay from leaving a private out-of-place graph
                # output that could pass a same-variant retry while stale.
                variant = (initial_variant + attempt_id) % 2
                attempt_samples: dict[str, dict[str, Any]] = {}
                for position, (name, fn) in enumerate(pair):
                    _, _, sample = _invoke(
                        runtime,
                        inputs,
                        fn,
                        label=(
                            f"measurement {index} attempt {retry_ordinal} {name}"
                        ),
                        sample_index=index,
                        position=position,
                        variant=variant,
                        full_validation=False,
                        reference_contract=(
                            reference_contract if name == "candidate" else None
                        ),
                        candidate_guard=(
                            candidate_guard if name == "candidate" else None
                        ),
                    )
                    sample["pair_attempt_id"] = attempt_id
                    sample["pair_retry_ordinal"] = retry_ordinal
                    attempt_samples[name] = sample

                try:
                    rejection_reasons = _pair_alignment_rejections(
                        attempt_samples
                    )
                except ValueError as exc:
                    raise SharedValidationError(
                        f"measurement {index} attempt {retry_ordinal} has invalid "
                        f"start-alignment metadata: {exc}"
                    ) from exc
                accepted = not rejection_reasons
                measurement_attempts.append(
                    {
                        "attempt_id": attempt_id,
                        "logical_pair_index": index,
                        "retry_ordinal": retry_ordinal,
                        "order": pair_order,
                        "variant": variant,
                        "accepted": accepted,
                        "rejection_reasons": rejection_reasons,
                        "samples": attempt_samples,
                    }
                )
                attempt_id += 1
                if accepted:
                    order.append(pair_order)
                    reference_samples.append(attempt_samples["reference"])
                    if candidate_samples is not None:
                        candidate_samples.append(attempt_samples["candidate"])
                    break
            else:
                receipt = _measurement_alignment_receipt(
                    requested_logical_pairs=repeat,
                    initial_variant=initial_variant,
                    measurement_attempts=measurement_attempts,
                )
                raise StartAlignmentExhausted(
                    f"measurement {index} exhausted "
                    f"{MAX_PAIR_ALIGNMENT_ATTEMPTS} whole-pair start-alignment "
                    "attempts",
                    receipt,
                )
    finally:
        runtime.execution_stream.synchronize()
        runtime.cpu_barrier()
        if runtime.rank == 0:
            runtime.torch.cuda.nvtx.range_pop()
    return (
        reference_samples,
        candidate_samples,
        order,
        _measurement_alignment_receipt(
            requested_logical_pairs=repeat,
            initial_variant=initial_variant,
            measurement_attempts=measurement_attempts,
        ),
    )


def _git_metadata(root: Path) -> dict[str, Any]:
    def command(*args: str) -> str:
        completed = subprocess.run(
            ["git", "-C", str(root), *args],
            check=True,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        return completed.stdout.strip()

    try:
        status = command("status", "--short").splitlines()
        return {
            "root": str(root),
            "sha": command("rev-parse", "HEAD"),
            "branch": command("branch", "--show-current"),
            "dirty": bool(status),
            "status": status,
        }
    except (OSError, subprocess.CalledProcessError) as exc:
        return {"root": str(root), "error": _error_text(exc)}


def _distribution_version(name: str) -> Optional[str]:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _environment_metadata(runtime: AllReduceRuntime) -> dict[str, Any]:
    torch = runtime.torch
    packages: dict[str, Any] = {
        "torch": {
            "version": torch.__version__,
            "path": str(Path(torch.__file__).resolve()),
            "cuda": torch.version.cuda,
            "nccl": torch.cuda.nccl.version(),
        },
        "sglang": {
            "version": _distribution_version("sglang"),
            "path": str(runtime.imported_sglang),
        },
    }
    for import_name, distribution_name in (
        ("sgl_kernel", "sglang-kernel"),
        ("triton", "triton"),
        ("flashinfer", "flashinfer-python"),
    ):
        try:
            module = __import__(import_name)
            module_path = getattr(module, "__file__", None)
            packages[import_name] = {
                "version": _distribution_version(distribution_name),
                "path": str(Path(module_path).resolve()) if module_path else None,
            }
        except Exception as exc:
            packages[import_name] = {"error": _error_text(exc)}

    properties = torch.cuda.get_device_properties(runtime.device)
    return {
        "kernel_harness_git": _git_metadata(REPO_ROOT),
        "sglang_git": _git_metadata(SGLANG_ROOT),
        "python": sys.executable,
        "python_version": sys.version,
        "packages": packages,
        "device": {
            "rank": runtime.rank,
            "name": properties.name,
            "total_memory": properties.total_memory,
            "capability": list(torch.cuda.get_device_capability(runtime.device)),
        },
        "env": {
            key: os.environ.get(key)
            for key in (
                "CUDA_VISIBLE_DEVICES",
                "SGLANG_ROOT",
                "SGLANG_GLM52_OPT",
                "SGLANG_ALL_REDUCE_TRACE",
                "SGLANG_OPT_USE_CUSTOM_ALL_REDUCE_V2",
                "NCCL_ALGO",
                "NCCL_PROTO",
            )
        },
    }


def _flush_trace(runtime: AllReduceRuntime) -> tuple[dict[str, Any], bool]:
    from sglang.srt.distributed.all_reduce_trace import (
        ALL_REDUCE_TRACE_ENABLED,
        REPLAY_LIMITATION,
        flush_all_reduce_trace,
        get_all_reduce_trace_failure_counts,
    )

    if not ALL_REDUCE_TRACE_ENABLED:
        return {
            "enabled": False,
            "evidence_valid": None,
            "measurement_instrumented": False,
            "paths_by_rank": None,
            "failure_counts_by_rank": None,
            "replay_limitation": REPLAY_LIMITATION,
        }, False

    runtime.execution_stream.synchronize()
    local = {"rank": runtime.rank, "path": None, "failure_counts": {}, "error": None}
    try:
        path = flush_all_reduce_trace()
        local["path"] = str(path.resolve()) if path is not None else None
    except BaseException as exc:
        local["error"] = _error_text(exc)
    try:
        local["failure_counts"] = get_all_reduce_trace_failure_counts()
    except BaseException as exc:
        failure_error = _error_text(exc)
        local["error"] = (
            f"{local['error']}; failure-count query: {failure_error}"
            if local["error"]
            else f"failure-count query: {failure_error}"
        )
    gathered = runtime.gather_cpu(local)
    invalid = [
        item
        for item in gathered
        if item["error"]
        or item["path"] is None
        or any(int(count) > 0 for count in item["failure_counts"].values())
    ]
    evidence = {
        "enabled": True,
        "evidence_valid": not invalid,
        "measurement_instrumented": True,
        "paths_by_rank": [
            {"rank": item["rank"], "path": item["path"]} for item in gathered
        ],
        "failure_counts_by_rank": [
            {"rank": item["rank"], "counts": item["failure_counts"]}
            for item in gathered
        ],
        "errors_by_rank": [
            {"rank": item["rank"], "error": item["error"]}
            for item in gathered
            if item["error"]
        ],
        "invalid_reasons": invalid,
        "replay_limitation": REPLAY_LIMITATION,
    }
    return evidence, bool(invalid)


def _persist_result(
    runtime: AllReduceRuntime,
    result: dict[str, Any],
    output: Optional[str],
) -> None:
    if output:
        local_path = (
            str(Path(output).expanduser().resolve()) if runtime.rank == 0 else None
        )
    elif runtime.rank == 0:
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        local_path = str(
            REPO_ROOT
            / "runs"
            / "serving_native"
            / result["workload"]["name"]
            / run_id
            / "result.json"
        )
    else:
        local_path = None
    paths = runtime.gather_cpu({"rank": runtime.rank, "path": local_path})
    output_path = Path(next(item["path"] for item in paths if item["path"] is not None))
    result["result_path"] = str(output_path)

    local = {"rank": runtime.rank, "error": None}
    if runtime.rank == 0:
        try:
            rendered = json.dumps(result, indent=2, sort_keys=True)
            print(rendered, flush=True)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(rendered + "\n")
        except BaseException as exc:
            local["error"] = _error_text(exc)
    _gather_status_or_raise(runtime, label="result persistence", local=local)


def _persist_alignment_failure(
    runtime: AllReduceRuntime,
    *,
    failure: StartAlignmentExhausted,
    output: Optional[str],
    workload: Workload,
    execution_mode: str,
    stream: str,
    candidate: Optional[Candidate],
) -> Path:
    if output and runtime.rank == 0:
        requested = Path(output).expanduser().resolve()
        suffix = requested.suffix if requested.suffix else ".json"
        stem = requested.name[: -len(requested.suffix)] if requested.suffix else requested.name
        local_path = str(
            requested.with_name(f"{stem}.alignment_failure{suffix}")
        )
    elif runtime.rank == 0:
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        local_path = str(
            REPO_ROOT
            / "runs"
            / "serving_native"
            / workload.name
            / run_id
            / "alignment_failure.json"
        )
    else:
        local_path = None
    paths = runtime.gather_cpu({"rank": runtime.rank, "path": local_path})
    failure_path = Path(
        next(item["path"] for item in paths if item["path"] is not None)
    )

    local = {"rank": runtime.rank, "error": None}
    if runtime.rank == 0:
        try:
            payload = {
                "schema_version": 1,
                "scope": "tp4_allreduce_diagnostic_only",
                "disposition": "start_alignment_retry_exhausted",
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "failure": str(failure),
                "result_path": str(failure_path),
                "workload": as_dict(workload),
                "execution": {
                    "mode": execution_mode,
                    "stream": stream,
                },
                "gate": {
                    "performance_eligible": False,
                    "passed": False,
                    "stock_fallback_active": True,
                },
                "candidate": (
                    None
                    if candidate is None
                    else {
                        "requested_path": candidate.requested_path,
                        "entrypoint": str(candidate.entrypoint),
                        "entrypoint_sha256_at_import": candidate.entrypoint_sha256,
                    }
                ),
                "raw_samples": {
                    "rank_order": list(runtime.tp_group.ranks),
                    "alignment_policy": failure.receipt["policy"],
                    "measurement_attempts": failure.receipt[
                        "measurement_attempts"
                    ],
                },
                "source": {
                    "kernel_harness_git": _git_metadata(REPO_ROOT),
                    "sglang_git": _git_metadata(SGLANG_ROOT),
                },
            }
            rendered = json.dumps(payload, indent=2, sort_keys=True)
            failure_path.parent.mkdir(parents=True, exist_ok=True)
            failure_path.write_text(rendered + "\n", encoding="utf-8")
            print(f"alignment failure receipt: {failure_path}", flush=True)
        except BaseException as exc:
            local["error"] = _error_text(exc)
    _gather_status_or_raise(
        runtime, label="alignment failure persistence", local=local
    )
    return failure_path


def run_task(args: argparse.Namespace) -> int:
    workload = get_workload(args.task)
    if args.execution_mode == "cuda_graph" and args.stream != "nondefault":
        raise RuntimeError(
            "--execution-mode cuda_graph requires --stream nondefault because "
            "SGLang coordinator graph capture must use a side stream"
        )

    runtime = AllReduceRuntime(
        workload,
        execution_mode=args.execution_mode,
        stream_mode=args.stream,
    )
    reference_fn: Optional[Callable[[], TaskResult]] = None
    candidate_fn: Optional[Callable[[], TaskResult]] = None
    failed = False
    try:
        inputs = runtime.build_inputs()
        runtime.initialize_probe(inputs)
        candidate_guard = runtime.candidate_guard_snapshot(inputs)

        candidate, _ = _collective_python_action(
            runtime,
            label="candidate import",
            fn=lambda: _load_candidate(args.candidate),
        )
        runtime.establish_default_to_execution_readiness()
        if candidate is not None:
            _collective_python_action(
                runtime,
                label="candidate import guard",
                fn=lambda: runtime.validate_candidate_guard(
                    inputs, candidate_guard, full_values=True
                ),
            )
        candidate_inputs = MappingProxyType(inputs)

        reference_direct = lambda: runtime.reference(inputs)
        candidate_direct = (
            None
            if candidate is None
            else lambda: _normalize_result(
                candidate.module.run(candidate_inputs, runtime)
            )
        )

        dispatch_by_rank = None
        candidate_capture_by_rank = None
        if args.execution_mode == "cuda_graph":
            _, _, _ = _invoke(
                runtime,
                inputs,
                reference_direct,
                label="reference graph prewarm",
                sample_index=-1,
                position=0,
                variant=0,
                full_validation=True,
                reference_contract=None,
                candidate_guard=None,
            )
            if candidate_direct is not None:
                _, _, _ = _invoke(
                    runtime,
                    inputs,
                    candidate_direct,
                    label="candidate graph prewarm",
                    sample_index=-1,
                    position=1,
                    variant=0,
                    full_validation=True,
                    reference_contract=None,
                    candidate_guard=candidate_guard,
                )
            reference_fn, dispatch_by_rank = _capture_callable(
                runtime,
                inputs,
                reference_direct,
                label="reference",
                candidate_guard=None,
                variant=0,
            )
            if candidate_direct is not None:
                candidate_fn, candidate_capture_by_rank = _capture_callable(
                    runtime,
                    inputs,
                    candidate_direct,
                    label="candidate",
                    candidate_guard=candidate_guard,
                    variant=0,
                )
            else:
                candidate_fn = None
        else:
            reference_fn = reference_direct
            candidate_fn = candidate_direct
            with runtime.use_execution_stream():
                dispatch = runtime.dispatch_snapshot(inputs, phase="eager")
            dispatch_by_rank = runtime.gather_cpu(dispatch)

        _, reference_contract, _ = _invoke(
            runtime,
            inputs,
            reference_fn,
            label="reference correctness",
            sample_index=-1,
            position=0,
            variant=0,
            full_validation=True,
            reference_contract=None,
            candidate_guard=None,
        )
        assert reference_contract is not None
        reference_contract_by_rank = runtime.gather_cpu(reference_contract)

        candidate_contract = None
        candidate_contract_by_rank = None
        if candidate_fn is not None:
            _, candidate_contract, _ = _invoke(
                runtime,
                inputs,
                candidate_fn,
                label="candidate correctness",
                sample_index=-1,
                position=1,
                variant=0,
                full_validation=True,
                reference_contract=reference_contract,
                candidate_guard=candidate_guard,
            )
            candidate_contract_by_rank = runtime.gather_cpu(candidate_contract)
            _collective_python_action(
                runtime,
                label="candidate full guard before timing",
                fn=lambda: runtime.validate_candidate_guard(
                    inputs, candidate_guard, full_values=True
                ),
            )

        warmup_initial_variant = 1
        warmup_order, warmup_variants = _run_warmups(
            runtime,
            inputs,
            reference_fn,
            candidate_fn,
            warmup=args.warmup,
            initial_variant=warmup_initial_variant,
            reference_contract=reference_contract,
            candidate_guard=candidate_guard if candidate_fn is not None else None,
        )
        nvtx_range = (
            f"serving_native/{workload.name}/{args.execution_mode}/"
            f"{args.stream}/{'paired' if candidate_fn is not None else 'reference'}"
        )
        (
            reference_samples,
            candidate_samples,
            measured_order,
            measurement_alignment,
        ) = _run_measurements(
            runtime,
            inputs,
            reference_fn,
            candidate_fn,
            repeat=args.repeat,
            initial_variant=(warmup_initial_variant + args.warmup) % 2,
            reference_contract=reference_contract,
            candidate_guard=candidate_guard if candidate_fn is not None else None,
            nvtx_range=nvtx_range,
        )

        _, _, _ = _invoke(
            runtime,
            inputs,
            reference_fn,
            label="reference correctness after timing",
            sample_index=args.repeat,
            position=0,
            variant=measurement_alignment["policy"]["next_input_variant"],
            full_validation=True,
            reference_contract=reference_contract,
            candidate_guard=None,
        )
        if candidate_fn is not None:
            _, _, _ = _invoke(
                runtime,
                inputs,
                candidate_fn,
                label="candidate correctness after timing",
                sample_index=args.repeat,
                position=1,
                variant=measurement_alignment["policy"]["next_input_variant"],
                full_validation=True,
                reference_contract=reference_contract,
                candidate_guard=candidate_guard,
            )
            _collective_python_action(
                runtime,
                label="candidate full guard after timing",
                fn=lambda: runtime.validate_candidate_guard(
                    inputs, candidate_guard, full_values=True
                ),
            )

        trace_evidence, trace_gate_failed = _flush_trace(runtime)

        manifest = None
        if candidate is not None:
            manifest, _ = _collective_python_action(
                runtime,
                label="candidate manifest",
                fn=lambda: _candidate_manifest(candidate),
            )
            manifests = runtime.gather_cpu(manifest)
            manifest_hashes = {item["manifest_sha256"] for item in manifests}
            if len(manifest_hashes) != 1:
                local = {
                    "rank": runtime.rank,
                    "error": f"candidate manifest differs by rank: {sorted(manifest_hashes)}",
                }
                _gather_status_or_raise(
                    runtime, label="candidate manifest consistency", local=local
                )

        environment = _environment_metadata(runtime)
        device_by_rank = runtime.gather_cpu(environment["device"])
        result: dict[str, Any] = {
            "schema_version": 2,
            "scope": "tp4_allreduce_diagnostic_only",
            "production_acceptance": (
                "This direct TP4 callable is not proof of the GLM serving caller/ABI "
                "and cannot be relabeled as TP8 evidence."
            ),
            "workload": as_dict(workload),
            "reference_policy": "SGLANG_GLM52_OPT=0 production GroupCoordinator path",
            "correctness": {
                "passed": True,
                "exact_full_checks": "before and after timing",
                "exact_full_tensor_consumer": "every warmup and measured sample",
                "exact_position_probe": "every warmup and measured sample",
                "alternating_input_variants": 2,
                "candidate_state_guarded": candidate is not None,
                "validation_errors_aggregated_over_tp_cpu_group": True,
            },
            "gate": {
                "candidate_present": candidate is not None,
                "metric": "paired ready-region rank-max p50 speedup",
                "minimum_speedup": 1.03,
                "performance_eligible": not trace_evidence["enabled"],
                "passed": None,
                "stock_fallback_active": True,
            },
            "disposition": "pending",
            "execution": {
                "mode": args.execution_mode,
                "stream": args.stream,
                "cuda_stream": int(runtime.execution_stream.cuda_stream),
                "default_to_execution_waits_outside_timing": (
                    runtime.readiness_wait_count
                ),
                "nvtx_measurement_range": nvtx_range,
                "nvtx_rank_synchronization": (
                    "rank 0 push after a TP CPU-group barrier; all ranks wait at a "
                    "second barrier before measurement and before rank 0 pop"
                ),
            },
            "timing_contract": {
                "gate_metric": "ready_region rank-max paired p50",
                "collective_only": (
                    "start event through event recorded immediately after run()"
                ),
                "ready_region": (
                    "start event through full-tensor same-stream negation and "
                    "position-sensitive gather"
                ),
                "restoration": (
                    "variant source-to-local copy and consumer/probe poison occur "
                    "before every start event"
                ),
                "rank_start_alignment": (
                    "selected stream synchronized after restoration; TP CPU-group "
                    "all-gather selects a common same-host monotonic deadline 5 ms "
                    "after latest arrival; ranks busy-wait; host timestamps bracket "
                    "every start-event record call; a host-only 500 us envelope "
                    "predicate allows at most 10 physical attempts for the whole "
                    "logical A/B pair; the exact input variant alternates on every "
                    "physical pair"
                ),
                "alignment_retry_admission": (
                    "scheduled arrivals, common targets, and start-record brackets "
                    "only; collective and ready-region latency are excluded"
                ),
            },
            "readiness_probe": {
                "positions": runtime.probe_positions,
                "num_elements": len(runtime.probe_positions),
                "dtype": str(runtime.probe.dtype),
                "validation": "exact on every warmup and measured sample",
                "full_tensor_consumer": "preallocated BF16 negation output",
                "full_tensor_validation": "exact on every warmup and measured sample",
            },
            "reference": _sample_summary(reference_samples),
            "candidate": None,
            "raw_samples": {
                "rank_order": list(runtime.tp_group.ranks),
                "warmup_order": warmup_order,
                "warmup_variants": warmup_variants,
                "measured_order": measured_order,
                "reference": reference_samples,
                "candidate": candidate_samples,
                "alignment_policy": measurement_alignment["policy"],
                "measurement_attempts": measurement_alignment[
                    "measurement_attempts"
                ],
            },
            "allreduce": {
                "message_bytes": inputs["local"].numel()
                * inputs["local"].element_size(),
                "exact_oracle": (
                    "hash[row,col]=(37*(row%127)+17*(col%127)+"
                    "13*(row%127)*(col%127))%127; "
                    "base_variant=((hash+shift)%127)-63 for shifts [0,31]; "
                    "source=base+2*rank-(world_size-1); expected=world_size*base"
                ),
                "reference_contract_by_rank": reference_contract_by_rank,
                "candidate_contract_by_rank": candidate_contract_by_rank,
                "reference_dispatch_by_rank": dispatch_by_rank,
                "candidate_capture_context_by_rank": candidate_capture_by_rank,
            },
            "all_reduce_trace": trace_evidence,
            "environment": {
                **environment,
                "device_by_rank": device_by_rank,
            },
        }

        if candidate is not None:
            assert candidate_samples is not None and manifest is not None
            candidate_summary = _sample_summary(candidate_samples)
            paired_ratios = [
                reference["ready_region"]["rank_max_ms"]
                / candidate_sample["ready_region"]["rank_max_ms"]
                for reference, candidate_sample in zip(
                    reference_samples, candidate_samples
                )
            ]
            ordered_ratios = sorted(paired_ratios)
            candidate_summary.update(
                {
                    "manifest": manifest,
                    "speedup": statistics.median(paired_ratios),
                    "speedup_metric": "paired ready-region rank-max",
                    "passes_3pct_median_gate": (
                        statistics.median(paired_ratios) >= 1.03
                        and not trace_evidence["enabled"]
                    ),
                    "paired_p10_speedup": ordered_ratios[
                        min(len(ordered_ratios) - 1, int(0.1 * len(ordered_ratios)))
                    ],
                    "paired_p90_speedup": ordered_ratios[
                        min(
                            len(ordered_ratios) - 1,
                            max(0, int(0.9 * len(ordered_ratios)) - 1),
                        )
                    ],
                }
            )
            if trace_evidence["enabled"]:
                candidate_summary["gate_blocker"] = (
                    "trace instrumentation enabled; rerun without "
                    "SGLANG_ALL_REDUCE_TRACE for performance evidence"
                )
            result["candidate"] = candidate_summary

            result["gate"]["passed"] = candidate_summary["passes_3pct_median_gate"]

        if trace_gate_failed:
            result["disposition"] = "trace_reachability_evidence_rejected"
            result["gate"][
                "blocker"
            ] = "trace enabled with a missing record, hook failure, or flush error"
        elif trace_evidence["enabled"]:
            result["disposition"] = "instrumented_tp4_reachability_only"
            result["gate"][
                "blocker"
            ] = "trace instrumentation makes performance evidence ineligible"
        elif candidate is None:
            result["disposition"] = "tp4_reference_characterization_only"
        elif result["gate"]["passed"]:
            result["disposition"] = "tp4_diagnostic_candidate_win_only"
        else:
            result["disposition"] = "tp4_diagnostic_no_replacement"

        _persist_result(runtime, result, args.output)
        return 2 if trace_gate_failed else 0
    except StartAlignmentExhausted as exc:
        failed = True
        _persist_alignment_failure(
            runtime,
            failure=exc,
            output=args.output,
            workload=workload,
            execution_mode=args.execution_mode,
            stream=args.stream,
            candidate=candidate if "candidate" in locals() else None,
        )
        raise
    except BaseException:
        failed = True
        raise
    finally:
        try:
            # A raw c10d collective captured in a live CUDAGraph can block
            # process-group destruction. Reset candidate first, then reference,
            # after the final replay/consumer synchronization and before any
            # communicator is destroyed.
            graphs_released = runtime.release_captured_graphs(
                (candidate_fn, reference_fn), failed=failed
            )
        finally:
            # Drop the replay closures as well as their reset graph handles so
            # captured outputs and graph-owned resources cannot outlive the
            # process groups they used.
            candidate_fn = None
            reference_fn = None
        if graphs_released:
            runtime.close_best_effort(failed=failed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=ALLREDUCE_TASKS)
    parser.add_argument("--candidate")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeat", type=int, default=10)
    parser.add_argument("--output")
    parser.add_argument(
        "--execution-mode", choices=("eager", "cuda_graph"), default="eager"
    )
    parser.add_argument(
        "--stream", choices=("default", "nondefault"), default="default"
    )
    args = parser.parse_args()
    if args.warmup < 0 or args.repeat < 1:
        parser.error("--warmup must be >= 0 and --repeat must be >= 1")
    return args


if __name__ == "__main__":
    raise SystemExit(run_task(parse_args()))
