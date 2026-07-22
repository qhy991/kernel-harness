"""Runner for fixed, serving-native GLM-5.2 workloads.

Local tasks invoke the exact production kernel ABI.  Distributed tasks must be
launched with torchrun; their latency is the maximum CUDA-event latency across
all ranks, which is the value that gates the serving step.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import statistics
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any, Callable, Optional


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
DEFAULT_SGLANG_ROOT = REPO_ROOT.parent / "sglang"
SGLANG_ROOT = Path(os.environ.get("SGLANG_ROOT", DEFAULT_SGLANG_ROOT)).resolve()
SGLANG_PYTHON = SGLANG_ROOT / "python"
if not (SGLANG_PYTHON / "sglang").is_dir():
    raise RuntimeError(
        f"isolated SGLang source tree not found at {SGLANG_ROOT}; set SGLANG_ROOT explicitly"
    )
if str(SGLANG_PYTHON) not in sys.path:
    sys.path.insert(0, str(SGLANG_PYTHON))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from serving_native.workloads import WORKLOADS, Workload, as_dict, get_workload


@dataclass
class TaskResult:
    observed: Any
    state: Any = None


_DEEPEP_NORMAL_DISPATCH = "deepep_normal_dispatch"
_DEEPEP_LL_DISPATCH = "deepep_ll_dispatch"
_DEEPEP_LL_MOE_REGION = "deepep_ll_moe_region"
_MOE_MASKED_OUTPUT = "moe_masked_output"
_DEEP_GEMM_FAMILIES = frozenset(
    {
        "packed_fp8_gemm",
        "moe_grouped_masked",
        "moe_swiglu_quant",
        "moe_w2_handoff",
        "moe_compute_region",
        "deepep_ll_moe_region",
    }
)
_DEEPEP_CONFIG_KEYS = (
    "num_sms",
    "num_max_nvl_chunked_send_tokens",
    "num_max_nvl_chunked_recv_tokens",
    "num_max_rdma_chunked_send_tokens",
    "num_max_rdma_chunked_recv_tokens",
)
_PINNED_DEEPEP_COMMIT = "9af0e0d0e74f3577af1979c9b9e1ac2cad0104ee"
_PINNED_STOCK_DEEPEP_EXTENSION_SHA256 = (
    "3e857a1c88023e3a459d4848d20008f93a7766e86934b349420b836070abedb0"
)


def _sha256(path: Path) -> Optional[str]:
    try:
        digest = hashlib.sha256()
        with path.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return None


def _run_text(command: list[str], cwd: Path) -> Optional[str]:
    try:
        completed = subprocess.run(
            command,
            cwd=cwd,
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return completed.stdout.strip() if completed.returncode == 0 else None


def _git_identity(root: Path) -> dict[str, Any]:
    status = _run_text(
        ["git", "status", "--porcelain=v1", "--untracked-files=all"], root
    )
    return {
        "root": str(root),
        "sha": _run_text(["git", "rev-parse", "HEAD"], root),
        "branch": _run_text(["git", "rev-parse", "--abbrev-ref", "HEAD"], root),
        "status_porcelain": status.splitlines() if status else [],
        "dirty": bool(status),
    }


def _source_default_configs(world_size: int) -> dict[str, dict[str, int]]:
    """Pinned DeepEP 9af0e0d defaults, whose Config fields are not exposed."""
    dispatch_nvl_send = {4: 6, 8: 6}[world_size]
    combine_nvl_send = {4: 9, 8: 4}[world_size]

    def config(nvl_send: int) -> dict[str, int]:
        return {
            "num_sms": 20,
            "num_max_nvl_chunked_send_tokens": nvl_send,
            "num_max_nvl_chunked_recv_tokens": 256,
            "num_max_rdma_chunked_send_tokens": 6,
            "num_max_rdma_chunked_recv_tokens": 128,
        }

    return {"normal_dispatch": config(dispatch_nvl_send), "normal_combine": config(combine_nvl_send)}


def _validated_config(config: Any) -> dict[str, int]:
    if not isinstance(config, dict):
        raise TypeError("candidate CONFIG must be a dictionary")
    if set(config) != set(_DEEPEP_CONFIG_KEYS):
        raise ValueError(
            f"candidate CONFIG keys must be exactly {list(_DEEPEP_CONFIG_KEYS)}"
        )
    normalized = {key: int(config[key]) for key in _DEEPEP_CONFIG_KEYS}
    if any(value <= 0 for value in normalized.values()):
        raise ValueError("candidate CONFIG values must all be positive")
    if normalized["num_sms"] % 2:
        raise ValueError("candidate CONFIG num_sms must be even")
    return normalized


def _overlay_identity(deep_ep: ModuleType) -> dict[str, Any]:
    """Resolve a stock/candidate binary role without importing a second arm."""
    import deep_ep_cpp

    extension_path = Path(deep_ep_cpp.__file__).resolve()
    extension_sha256 = _sha256(extension_path)
    overlay_root = Path(deep_ep.__file__).resolve().parent.parent
    metadata_path = overlay_root / "deepep_overlay_metadata.json"
    metadata = None
    if metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text())
        if metadata.get("schema") != "deepep-overlay-metadata-v1":
            raise RuntimeError(f"unsupported DeepEP overlay metadata: {metadata_path}")
        if metadata.get("base_commit") != _PINNED_DEEPEP_COMMIT:
            raise RuntimeError(
                f"DeepEP overlay is not based on pinned commit {_PINNED_DEEPEP_COMMIT}"
            )
        if metadata.get("extension_sha256") != extension_sha256:
            raise RuntimeError("DeepEP overlay metadata does not match imported extension")
        role = metadata.get("role")
        if role not in {"stock", "candidate"}:
            raise RuntimeError(f"invalid DeepEP overlay role: {role!r}")
        role_source = "overlay_metadata"
    elif extension_sha256 == _PINNED_STOCK_DEEPEP_EXTENSION_SHA256:
        # The first audited stock overlay predates metadata emission. Its exact
        # binary hash remains sufficient to admit it as the stock arm.
        role = "stock"
        role_source = "pinned_legacy_stock_extension_sha256"
    else:
        raise RuntimeError(
            "DeepEP binary has neither audited overlay metadata nor the pinned stock hash"
        )
    return {
        "role": role,
        "role_source": role_source,
        "overlay_root": str(overlay_root),
        "metadata_path": str(metadata_path) if metadata_path.is_file() else None,
        "metadata": metadata,
        "extension_path": str(extension_path),
        "extension_sha256": extension_sha256,
    }


def _load_candidate(path: Optional[str]) -> Optional[ModuleType]:
    if path is None:
        return None
    candidate_path = Path(path).expanduser().resolve()
    if candidate_path.is_dir():
        candidate_path = candidate_path / "candidate.py"
    if not candidate_path.is_file():
        raise FileNotFoundError(f"candidate not found: {candidate_path}")
    spec = importlib.util.spec_from_file_location("serving_native_candidate", candidate_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import candidate: {candidate_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not callable(getattr(module, "run", None)):
        raise TypeError(f"{candidate_path} must export run(inputs, runtime)")
    module.__candidate_path__ = str(candidate_path)
    return module


class Runtime:
    def __init__(self, workload: Workload, candidate_module: Optional[ModuleType] = None):
        import torch

        # A stale side-channel glm52_opt.env must not turn the reference into
        # another candidate.  Apply it once (matching worker startup), then pin
        # this isolated benchmark process to the production OPT0 path.
        from sglang.srt.layers.glm52_opt.config import ensure_glm52_env

        ensure_glm52_env()
        os.environ["SGLANG_GLM52_OPT"] = "0"

        self.torch = torch
        self.workload = workload
        self.rank = int(os.environ.get("RANK", "0"))
        self.local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        self.world_size = int(os.environ.get("WORLD_SIZE", "1"))
        self.tp_group = None
        self.moe_ep_group = None
        self.device_group = None
        self.deep_ep = None
        self.deep_ep_buffer = None
        self._deepep_buffer_facade = None
        self._normal_dispatch_config = None
        self._normal_combine_config = None
        self._candidate_config = (
            getattr(candidate_module, "CONFIG", None)
            if candidate_module is not None
            else None
        )
        self._has_candidate_module = candidate_module is not None
        self._buffer_sizing_configs = None
        self._deep_ep_binary_identity = None
        self._moe_handoff_probe = None
        self._moe_scale_contracts: dict[str, dict[str, Any]] = {}
        self._ep4_region_validation = None
        self._collect_correctness_state = False

        if not torch.cuda.is_available():
            raise RuntimeError("serving-native workloads require CUDA")
        torch.cuda.set_device(self.local_rank)
        self.device = torch.device("cuda", self.local_rank)
        self._deep_gemm_pdl_policy = self._apply_deep_gemm_pdl_policy()

        if workload.distributed:
            self._init_distributed()
        elif self.world_size != 1:
            raise RuntimeError(
                f"local task {workload.name} must not run inside WORLD_SIZE={self.world_size}"
            )

    def _apply_deep_gemm_pdl_policy(self) -> dict[str, Any]:
        """Mirror and observe SGLang's conditional PDL setup before timing."""
        if self.workload.family not in _DEEP_GEMM_FAMILIES:
            return {
                "applicable": False,
                "policy_source": (
                    "sglang.srt.layers.deep_gemm_wrapper.entrypoint."
                    "update_deep_gemm_config"
                ),
                "reason": "workload does not invoke DeepGEMM",
            }

        import deep_gemm

        from sglang.srt.environ import envs

        requested = bool(envs.SGLANG_DEEPGEMM_PDL.get())
        set_pdl = getattr(deep_gemm, "set_pdl", None)
        get_pdl = getattr(deep_gemm, "get_pdl", None)
        setter_called = False
        # This is exactly the conditional side effect in
        # update_deep_gemm_config: disabled means no setter call, not an
        # active set_pdl(False). The getter is optional and provenance-only.
        if requested and callable(set_pdl):
            set_pdl(True)
            setter_called = True
        resolved = bool(get_pdl()) if callable(get_pdl) else None
        try:
            package_version = importlib.metadata.version("sgl-deep-gemm")
        except importlib.metadata.PackageNotFoundError:
            package_version = None
        return {
            "applicable": True,
            "policy_source": (
                "sglang.srt.layers.deep_gemm_wrapper.entrypoint."
                "update_deep_gemm_config"
            ),
            "probe_role": "standalone_conditional_mirror_not_full_compile_config_update",
            "environment_key": "SGLANG_DEEPGEMM_PDL",
            "requested": requested,
            "setter_present": callable(set_pdl),
            "setter_called": setter_called,
            "getter_present": callable(get_pdl),
            "resolved": resolved,
            "module_path": str(Path(deep_gemm.__file__).resolve()),
            "package_version": package_version,
            "applied_before_input_setup_and_timing": True,
            "production_helper_also_updates_compile_config": True,
        }

    def _init_distributed(self) -> None:
        if self.world_size != self.workload.world_size:
            raise RuntimeError(
                f"{self.workload.name} fixes world_size={self.workload.world_size}, "
                f"but torchrun supplied WORLD_SIZE={self.world_size}"
            )

        from sglang.srt.distributed import init_distributed_environment
        from sglang.srt.distributed.parallel_state import (
            get_moe_ep_group,
            get_tp_group,
            initialize_model_parallel,
        )

        init_distributed_environment(
            world_size=self.world_size,
            rank=self.rank,
            local_rank=self.local_rank,
            distributed_init_method="env://",
            backend="nccl",
        )
        # Both fixed lanes use attention TP=1 and full-world MoE EP.  The
        # workload world_size selects TP4/DP4/EP4 or TP8/DP8/EP8.
        initialize_model_parallel(
            tensor_model_parallel_size=self.world_size,
            expert_model_parallel_size=self.world_size,
            attention_data_parallel_size=self.world_size,
        )
        self.tp_group = get_tp_group()
        self.moe_ep_group = get_moe_ep_group()
        # CUDA DeepEP's production dispatcher uses the TP device group.  TP and
        # EP contain the same ranks in these fixed lanes, but the communicator
        # object is part of the buffer ABI and must match as well.
        coordinator = self.tp_group
        self.device_group = coordinator.device_group
        self.torch.distributed.barrier(group=self.device_group)

    def close(self) -> None:
        if self.workload.distributed and self.torch.distributed.is_initialized():
            self.torch.distributed.barrier(group=self.device_group)
            try:
                from sglang.srt.distributed.parallel_state import destroy_model_parallel

                destroy_model_parallel()
            finally:
                self.torch.distributed.destroy_process_group()

    def _generator(self, offset: int = 0):
        generator = self.torch.Generator(device=self.device)
        generator.manual_seed(20260722 + self.rank * 1009 + offset)
        return generator

    def build_inputs(self) -> dict[str, Any]:
        family = self.workload.family
        if family == "packed_fp8_gemm":
            return self._build_packed_fp8_gemm()
        if family == "bf16_linear":
            return self._build_bf16_linear()
        if family == "moe_grouped_masked":
            return self._build_moe_grouped_masked()
        if family == "moe_swiglu_quant":
            return self._build_moe_swiglu_quant()
        if family == "moe_w2_handoff":
            return self._build_moe_w2_handoff()
        if family == "moe_compute_region":
            return self._build_moe_compute_region()
        if family == "dsa_trtllm":
            return self._build_dsa_trtllm()
        if family == "allgather":
            return self._build_allgather()
        if family == "allreduce":
            return self._build_allreduce()
        if family.startswith("deepep_"):
            return self._build_deepep()
        raise NotImplementedError(f"unsupported family: {family}")

    def _build_packed_fp8_gemm(self) -> dict[str, Any]:
        import deep_gemm

        from sglang.kernels.ops.quantization.fp8_kernel import (
            sglang_per_token_group_quant_fp8,
        )
        from sglang.srt.layers.quantization.fp8_utils import transform_scale_ue8m0

        p = self.workload.params
        m, n, k = p["m"], p["n"], p["k"]
        x_bf16 = self.torch.randn(
            (m, k), device=self.device, dtype=self.torch.bfloat16, generator=self._generator(1)
        )
        x_fp8, x_scale = sglang_per_token_group_quant_fp8(
            x_bf16,
            128,
            column_major_scales=True,
            scale_tma_aligned=True,
            scale_ue8m0=True,
        )
        weight_bf16 = self.torch.randn(
            (n, k), device=self.device, dtype=self.torch.bfloat16, generator=self._generator(2)
        )
        weight_fp8, weight_scale_blocks = deep_gemm.utils.math.per_block_cast_to_fp8(
            weight_bf16, use_ue8m0=True, gran_k=128
        )
        weight_scale = transform_scale_ue8m0(weight_scale_blocks, mn=n)
        del x_bf16, weight_bf16, weight_scale_blocks
        if x_scale.dtype != self.torch.int32 or weight_scale.dtype != self.torch.int32:
            raise RuntimeError("B200 production task requires packed int32 UE8M0 scales")
        return {
            "x_fp8": x_fp8,
            "weight_fp8": weight_fp8,
            "x_scale": x_scale,
            "weight_scale": weight_scale,
            "block_size": [128, 128],
        }

    def _build_bf16_linear(self) -> dict[str, Any]:
        p = self.workload.params
        return {
            "x": self.torch.randn(
                (p["m"], p["k"]),
                device=self.device,
                dtype=self.torch.bfloat16,
                generator=self._generator(3),
            ),
            "weight": self.torch.randn(
                (p["n"], p["k"]),
                device=self.device,
                dtype=self.torch.bfloat16,
                generator=self._generator(4),
            ),
        }

    def _fixed_decode_masked_m(self, params: dict[str, Any]):
        experts = params["experts_per_rank"]
        assignments = params["valid_assignments"]
        generator = self.torch.Generator(device="cpu")
        generator.manual_seed(20260722)
        expert_ids = self.torch.randint(
            experts, (assignments,), dtype=self.torch.int64, generator=generator
        )
        counts_cpu = self.torch.bincount(expert_ids, minlength=experts).to(
            dtype=self.torch.int32
        )
        valid_counts = tuple(int(count) for count in counts_cpu.tolist())
        return counts_cpu.to(device=self.device), valid_counts

    def _require_tensor_contract(
        self,
        tensor: Any,
        *,
        shape: tuple[int, ...],
        dtype: Any,
        label: str,
        stride: Optional[tuple[int, ...]] = None,
    ) -> dict[str, Any]:
        """Validate tensor metadata only; this never reads device contents."""
        actual_shape = tuple(tensor.shape)
        if actual_shape != shape or tensor.dtype != dtype:
            raise RuntimeError(
                f"{label} contract mismatch: shape={actual_shape}, dtype={tensor.dtype}; "
                f"expected shape={shape}, dtype={dtype}"
            )
        actual_stride = tuple(tensor.stride())
        if stride is not None and actual_stride != stride:
            raise RuntimeError(
                f"{label} layout mismatch: stride={actual_stride}; expected {stride}"
            )
        return {
            "shape": list(actual_shape),
            "stride": list(actual_stride),
            "dtype": str(tensor.dtype),
        }

    def _require_packed_ue8m0_scale(
        self,
        tensor: Any,
        *,
        groups: int,
        mn: int,
        k: int,
        label: str,
    ) -> dict[str, Any]:
        """Require DeepGEMM's exact grouped MN-major packed UE8M0 ABI."""
        if k % 512:
            raise RuntimeError(f"{label}: K={k} is not divisible by 512")
        packed_k = k // 512
        aligned_mn = ((mn + 3) // 4) * 4
        expected_shape = (groups, mn, packed_k)
        expected_stride = (aligned_mn * packed_k, 1, aligned_mn)
        metadata = self._require_tensor_contract(
            tensor,
            shape=expected_shape,
            dtype=self.torch.int32,
            label=label,
        )
        actual_stride = tuple(tensor.stride())
        if actual_stride != expected_stride:
            raise RuntimeError(
                f"{label} packed layout mismatch: stride={actual_stride}; "
                f"expected {expected_stride}"
            )
        metadata.update(
            {
                "logical_granularity_k": 128,
                "packed_scales_per_int32": 4,
                "aligned_mn": aligned_mn,
            }
        )
        self._moe_scale_contracts[label] = metadata
        return metadata

    def _build_grouped_moe_activation(
        self, *, experts: int, slab: int, k: int
    ) -> tuple[Any, Any]:
        import deep_gemm

        activations_bf16 = self.torch.randn(
            (experts, slab, k),
            device=self.device,
            dtype=self.torch.bfloat16,
            generator=self._generator(5),
        )
        activation_pairs = [
            deep_gemm.utils.math.per_token_cast_to_fp8(
                activations_bf16[expert], use_ue8m0=True
            )
            for expert in range(experts)
        ]
        activation_fp8 = self.torch.stack([pair[0] for pair in activation_pairs])
        activation_scale = self.torch.stack([pair[1] for pair in activation_pairs])
        activation_scale = deep_gemm.transform_sf_into_required_layout(
            activation_scale,
            mn=slab,
            k=k,
            recipe=(1, 128, 128),
            num_groups=experts,
            is_sfa=True,
        )
        del activations_bf16, activation_pairs
        self._require_tensor_contract(
            activation_fp8,
            shape=(experts, slab, k),
            dtype=self.torch.float8_e4m3fn,
            label=f"grouped_activation_E{experts}_M{slab}_K{k}",
            stride=(slab * k, k, 1),
        )
        self._require_packed_ue8m0_scale(
            activation_scale,
            groups=experts,
            mn=slab,
            k=k,
            label=f"grouped_activation_scale_E{experts}_M{slab}_K{k}",
        )
        return activation_fp8, activation_scale

    def _build_grouped_moe_weight(
        self, *, experts: int, n: int, k: int, generator_offset: int
    ) -> tuple[Any, Any]:
        import deep_gemm

        weights_bf16 = self.torch.randn(
            (experts, n, k),
            device=self.device,
            dtype=self.torch.bfloat16,
            generator=self._generator(generator_offset),
        ) * (k**-0.5)
        weight_pairs = [
            deep_gemm.utils.math.per_block_cast_to_fp8(
                weights_bf16[expert], use_ue8m0=True
            )
            for expert in range(experts)
        ]
        weight_fp8 = self.torch.stack([pair[0] for pair in weight_pairs])
        weight_scale = self.torch.stack([pair[1] for pair in weight_pairs])
        weight_scale = deep_gemm.transform_sf_into_required_layout(
            weight_scale,
            mn=n,
            k=k,
            recipe=(1, 128, 128),
            num_groups=experts,
            is_sfa=False,
        )
        del weights_bf16, weight_pairs
        self._require_tensor_contract(
            weight_fp8,
            shape=(experts, n, k),
            dtype=self.torch.float8_e4m3fn,
            label=f"grouped_weight_E{experts}_N{n}_K{k}",
            stride=(n * k, k, 1),
        )
        self._require_packed_ue8m0_scale(
            weight_scale,
            groups=experts,
            mn=n,
            k=k,
            label=f"grouped_weight_scale_E{experts}_N{n}_K{k}",
        )
        return weight_fp8, weight_scale

    def _build_moe_grouped_masked(self) -> dict[str, Any]:
        p = self.workload.params
        experts, slab, k, n = (
            p["experts_per_rank"],
            p["expert_slab"],
            p["k"],
            p["n"],
        )
        masked_m, valid_counts = self._fixed_decode_masked_m(p)
        activation_fp8, activation_scale = self._build_grouped_moe_activation(
            experts=experts, slab=slab, k=k
        )
        weight_fp8, weight_scale = self._build_grouped_moe_weight(
            experts=experts, n=n, k=k, generator_offset=6
        )
        return {
            "activation_fp8": activation_fp8,
            "activation_scale": activation_scale,
            "weight_fp8": weight_fp8,
            "weight_scale": weight_scale,
            "out": self.torch.empty(
                (experts, slab, n), device=self.device, dtype=self.torch.bfloat16
            ),
            "masked_m": masked_m,
            "valid_counts": valid_counts,
            "expected_m": p["expected_m"],
        }

    def _build_moe_swiglu_quant(self) -> dict[str, Any]:
        p = self.workload.params
        experts, slab, gate_up = p["experts_per_rank"], p["expert_slab"], p["gate_up"]
        masked_m, _ = self._fixed_decode_masked_m(p)
        return {
            "gateup_output": self.torch.randn(
                (experts, slab, gate_up),
                device=self.device,
                dtype=self.torch.bfloat16,
                generator=self._generator(5),
            ),
            "masked_m": masked_m,
            "group_size": p["group_size"],
            "topk": p["topk"],
        }

    def _probe_native_moe_handoff_scale(
        self, gateup_output: Any, masked_m: Any, *, group_size: int, topk: int
    ) -> None:
        """Resolve the live fused-activation scale ABI once outside timing."""
        from sglang.srt.layers import deep_gemm_wrapper
        from sglang.srt.layers.moe.moe_runner.deep_gemm import (
            _varlen_deep_gemm_silu_mul_quant,
        )

        probe_data, probe_scale = _varlen_deep_gemm_silu_mul_quant(
            gateup_output,
            masked_m,
            group_size=group_size,
            topk=topk,
        )
        experts, slab, gate_up = tuple(gateup_output.shape)
        down_k = gate_up // 2
        data_contract = self._require_tensor_contract(
            probe_data,
            shape=(experts, slab, down_k),
            dtype=self.torch.float8_e4m3fn,
            label="native_w2_handoff_activation",
            stride=(slab * down_k, down_k, 1),
        )
        scale_contract = self._require_packed_ue8m0_scale(
            probe_scale,
            groups=experts,
            mn=slab,
            k=down_k,
            label="native_w2_handoff_activation_scale",
        )
        self._moe_handoff_probe = {
            "data_dtype": str(probe_data.dtype),
            "data_shape": list(probe_data.shape),
            "scale_dtype_before_w2_adapter": str(probe_scale.dtype),
            "scale_shape_before_w2_adapter": list(probe_scale.shape),
            "scale_stride_before_w2_adapter": list(probe_scale.stride()),
            "native_packed_int32_ue8m0": probe_scale.dtype == self.torch.int32,
            "online_w2_scale_adapter_required": probe_scale.dtype != self.torch.int32,
            "deepgemm_scale_ue8m0": bool(
                deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0
            ),
            "data_contract": data_contract,
            "scale_contract": scale_contract,
            "probe_excluded_from_timing": True,
        }
        if not deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0:
            raise RuntimeError("target B200 handoff requires DEEPGEMM_SCALE_UE8M0")
        if probe_scale.dtype != self.torch.int32:
            raise RuntimeError(
                "target handoff did not produce native packed int32 UE8M0 scales"
            )
        del probe_data, probe_scale

    def _build_moe_w2_handoff(self) -> dict[str, Any]:
        p = self.workload.params
        experts, slab, k, n = (
            p["experts_per_rank"],
            p["expert_slab"],
            p["k"],
            p["n"],
        )
        masked_m, valid_counts = self._fixed_decode_masked_m(p)
        weight_fp8, weight_scale = self._build_grouped_moe_weight(
            experts=experts, n=n, k=k, generator_offset=6
        )
        gateup_output = self.torch.randn(
            (experts, slab, p["gate_up"]),
            device=self.device,
            dtype=self.torch.bfloat16,
            generator=self._generator(5),
        )
        self._probe_native_moe_handoff_scale(
            gateup_output,
            masked_m,
            group_size=p["group_size"],
            topk=p["topk"],
        )
        return {
            "gateup_output": gateup_output,
            "weight_fp8": weight_fp8,
            "weight_scale": weight_scale,
            "masked_m": masked_m,
            "valid_counts": valid_counts,
            "expected_m": p["expected_m"],
            "group_size": p["group_size"],
            "topk": p["topk"],
            "output_n": n,
        }

    def _build_moe_compute_region(self) -> dict[str, Any]:
        p = self.workload.params
        experts, slab = p["experts_per_rank"], p["expert_slab"]
        masked_m, valid_counts = self._fixed_decode_masked_m(p)
        hidden_fp8, hidden_scale = self._build_grouped_moe_activation(
            experts=experts, slab=slab, k=p["w13_k"]
        )
        w13_fp8, w13_scale = self._build_grouped_moe_weight(
            experts=experts,
            n=p["w13_n"],
            k=p["w13_k"],
            generator_offset=6,
        )
        w2_fp8, w2_scale = self._build_grouped_moe_weight(
            experts=experts,
            n=p["w2_n"],
            k=p["w2_k"],
            generator_offset=7,
        )
        probe_gateup = self.torch.randn(
            (experts, slab, p["w13_n"]),
            device=self.device,
            dtype=self.torch.bfloat16,
            generator=self._generator(8),
        )
        self._probe_native_moe_handoff_scale(
            probe_gateup,
            masked_m,
            group_size=p["group_size"],
            topk=p["topk"],
        )
        del probe_gateup
        return {
            "activation_fp8": hidden_fp8,
            "activation_scale": hidden_scale,
            "w13_weight_fp8": w13_fp8,
            "w13_weight_scale": w13_scale,
            "weight_fp8": w2_fp8,
            "weight_scale": w2_scale,
            "masked_m": masked_m,
            "valid_counts": valid_counts,
            "expected_m": p["expected_m"],
            "group_size": p["group_size"],
            "topk": p["topk"],
            "gate_up_n": p["w13_n"],
            "output_n": p["w2_n"],
        }

    def _build_dsa_trtllm(self) -> dict[str, Any]:
        p = self.workload.params
        batch, heads, head_dim = p["batch"], p["heads"], p["head_dim"]
        context, topk, page = p["context"], p["sparse_topk"], p["page_size"]
        tokens_per_seq = ((context + page - 1) // page) * page
        num_pages = batch * tokens_per_seq // page
        query = (
            self.torch.randn(
                (batch, 1, heads, head_dim),
                device=self.device,
                dtype=self.torch.float32,
                generator=self._generator(6),
            )
            * 0.05
        ).to(self.torch.float8_e4m3fn)
        kv_cache = (
            self.torch.randn(
                (num_pages, 1, page, head_dim),
                device=self.device,
                dtype=self.torch.float32,
                generator=self._generator(7),
            )
            * 0.05
        ).to(self.torch.float8_e4m3fn)
        block_tables = self.torch.full(
            (batch, 1, topk), -1, dtype=self.torch.int32, device=self.device
        )
        effective = min(context, topk)
        for batch_idx in range(batch):
            base = batch_idx * tokens_per_seq
            block_tables[batch_idx, 0, :effective] = self.torch.arange(
                base, base + effective, dtype=self.torch.int32, device=self.device
            )
        return {
            "query": query,
            "kv_cache": kv_cache,
            "workspace": self.torch.zeros(
                256 * 1024 * 1024, dtype=self.torch.uint8, device=self.device
            ),
            "block_tables": block_tables,
            "seq_lens": self.torch.full(
                (batch,), context, dtype=self.torch.int32, device=self.device
            ),
            "max_seq_len": context,
            "sparse_topk": topk,
            "bmm1_scale": head_dim**-0.5,
        }

    def _build_allgather(self) -> dict[str, Any]:
        p = self.workload.params
        local = self.torch.randn(
            (p["local_tokens"], p["hidden"]),
            device=self.device,
            dtype=self.torch.bfloat16,
            generator=self._generator(8),
        )
        return {
            "local": local,
            "output": self.torch.empty(
                (p["local_tokens"] * self.world_size, p["hidden"]),
                device=self.device,
                dtype=local.dtype,
            ),
        }

    def _build_allreduce(self) -> dict[str, Any]:
        p = self.workload.params
        source = self.torch.randn(
            (p["local_tokens"], p["hidden"]),
            device=self.device,
            dtype=self.torch.bfloat16,
            generator=self._generator(13),
        )
        return {"source": source, "local": self.torch.empty_like(source)}

    def prepare_inputs(self, inputs: dict[str, Any]) -> None:
        """Restore destructive or reusable outputs outside the timed window."""
        if self.workload.family == "allreduce":
            inputs["local"].copy_(inputs["source"])
        if self.workload.family == "moe_grouped_masked":
            # The grouped component reuses an explicit output allocation.  A
            # candidate no-op must not inherit values written by the previous
            # reference arm; stream order keeps this poison before start.record().
            inputs["out"].fill_(float("nan"))

    def _init_deepep_buffer(self, params: dict[str, Any]) -> None:
        if self.deep_ep_buffer is not None:
            return
        try:
            import deep_ep
        except ImportError as exc:
            raise RuntimeError(
                "DeepEP tasks require the same deep_ep package used by the target SGLang image"
            ) from exc

        from sglang.srt.layers.moe.token_dispatcher.deepep import (
            DeepEPBuffer,
            DeepEPConfig,
        )
        from sglang.srt.layers.moe.utils import DeepEPMode

        hidden = params["hidden"]
        experts = params["experts"]
        max_tokens = params.get("max_dispatch_tokens", params["local_tokens"])
        self.deep_ep = deep_ep
        self._deep_ep_binary_identity = _overlay_identity(deep_ep)
        if (
            self._has_candidate_module
            and self._deep_ep_binary_identity["role"] != "stock"
        ):
            raise RuntimeError(
                "paired CONFIG A/B requires the audited stock DeepEP binary; "
                "source-overlay A/B must use separate fresh processes"
            )
        self._deepep_buffer_facade = DeepEPBuffer
        deepep_config = DeepEPConfig.get_instance()
        if (
            deepep_config.normal_dispatch_config is not None
            or deepep_config.normal_combine_config is not None
            or int(deepep_config.num_sms) != int(deep_ep.Buffer.num_sms)
        ):
            raise RuntimeError(
                "reference requires DeepEP's stock internal Config; remove any "
                "ambient --deepep-config before running this evidence harness"
            )
        # Preserve None here: that is what SGLang passes to DeepEP when no
        # explicit --deepep-config was supplied.  DeepEP selects its stock
        # config internally; explicit candidate dictionaries are still mapped
        # to Config by _config().
        self._normal_dispatch_config = deepep_config.normal_dispatch_config
        self._normal_combine_config = deepep_config.normal_combine_config
        # Use SGLang's facade rather than reconstructing a raw Buffer here. It
        # owns the exact NVL/RDMA sizing, AUTO-mode QP count, MNNVL/fabric
        # flags, and CUDA-version compatibility used by the serving process.
        # An explicit normal Config can require a larger buffer than stock. Size
        # the singleton exactly as a production --deepep-config launch would,
        # then restore None so the paired reference still selects stock kernels.
        original = (
            deepep_config.normal_dispatch_config,
            deepep_config.normal_combine_config,
            deepep_config.num_sms,
        )
        if self._candidate_config is not None and self.workload.family.startswith(
            "deepep_normal_"
        ):
            stock = _source_default_configs(self.world_size)
            candidate = _validated_config(self._candidate_config)
            candidate_num_sms = candidate["num_sms"]
            local_experts = experts // self.world_size
            if candidate_num_sms > local_experts:
                raise ValueError(
                    "paired CONFIG would change AUTO-mode QPs for the stock arm: "
                    f"num_sms={candidate_num_sms} exceeds local_experts={local_experts}"
                )
            candidate_pair = {
                name: {**values, "num_sms": candidate_num_sms}
                for name, values in stock.items()
            }
            target = (
                "normal_dispatch"
                if self.workload.family == "deepep_normal_dispatch"
                else "normal_combine"
            )
            candidate_pair[target] = candidate
            sizing_inputs = [*stock.values(), *candidate_pair.values()]
            envelope = {
                key: max(config[key] for config in sizing_inputs)
                for key in _DEEPEP_CONFIG_KEYS
            }
            # Buffer-size hints are monotone in every Config field. Supplying
            # the component-wise envelope to both facade slots therefore covers
            # the stock dispatch/combine pair and the candidate pair. AUTO QPs
            # remain unchanged because num_sms cannot exceed local_experts.
            envelope_config = deep_ep.Config(**envelope)
            deepep_config.normal_dispatch_config = envelope_config
            deepep_config.normal_combine_config = envelope_config
            deepep_config.num_sms = envelope["num_sms"]
            self._buffer_sizing_configs = {
                "stock": stock,
                "candidate_pair": candidate_pair,
                "allocation_envelope": envelope,
                "auto_qps_unchanged": True,
            }
        try:
            self.deep_ep_buffer = DeepEPBuffer.get_deepep_buffer(
                self.device_group,
                hidden,
                2,  # BF16 input bytes, matching the GLM-5.2 dispatcher.
                DeepEPMode.AUTO,
                max_tokens,
                experts,
            )
        finally:
            (
                deepep_config.normal_dispatch_config,
                deepep_config.normal_combine_config,
                deepep_config.num_sms,
            ) = original

    def _build_deepep(self) -> dict[str, Any]:
        p = self.workload.params
        self._init_deepep_buffer(p)
        actual_group_size = int(self.deep_ep_buffer.group_size)
        if actual_group_size != self.world_size:
            raise RuntimeError(
                "DeepEP buffer group-size mismatch: "
                f"buffer={actual_group_size}, distributed_world={self.world_size}"
            )
        x_bf16 = self.torch.randn(
            (p["local_tokens"], p["hidden"]),
            device=self.device,
            dtype=self.torch.bfloat16,
            generator=self._generator(9),
        )
        scores = self.torch.randn(
            (p["local_tokens"], p["experts"]),
            device=self.device,
            dtype=self.torch.float32,
            generator=self._generator(10),
        )
        topk_idx = scores.topk(p["topk"], dim=-1, sorted=False).indices.to(self.torch.int64)
        topk_weights = self.torch.softmax(
            scores.gather(1, topk_idx), dim=-1, dtype=self.torch.float32
        )
        inputs: dict[str, Any] = {
            "x_bf16": x_bf16,
            "topk_idx": topk_idx,
            "topk_weights": topk_weights,
        }

        if self.workload.family == "deepep_ll_moe_region":
            experts = p["experts_per_rank"]
            expected_slab = p["max_dispatch_tokens"] * actual_group_size
            source_expected_m = (
                p["local_tokens"] * actual_group_size * p["topk"] + p["experts"]
            ) // p["experts"]
            if p["expert_slab"] != expected_slab or p["expected_m"] != source_expected_m:
                raise RuntimeError(
                    "EP4 diagnostic workload drifted from the initialized DeepEP buffer: "
                    f"slab={p['expert_slab']} (expected {expected_slab}), "
                    f"expected_m={p['expected_m']} (current-source {source_expected_m})"
                )
            w13_fp8, w13_scale = self._build_grouped_moe_weight(
                experts=experts,
                n=p["w13_n"],
                k=p["w13_k"],
                generator_offset=13,
            )
            w2_fp8, w2_scale = self._build_grouped_moe_weight(
                experts=experts,
                n=p["w2_n"],
                k=p["w2_k"],
                generator_offset=14,
            )
            probe_gateup = self.torch.randn(
                (experts, p["expert_slab"], p["w13_n"]),
                device=self.device,
                dtype=self.torch.bfloat16,
                generator=self._generator(15),
            )
            self._probe_native_moe_handoff_scale(
                probe_gateup,
                self.torch.ones(
                    experts, device=self.device, dtype=self.torch.int32
                ),
                group_size=p["group_size"],
                topk=p["topk"],
            )
            del probe_gateup
            inputs.update(
                {
                    "w13_weight_fp8": w13_fp8,
                    "w13_weight_scale": w13_scale,
                    "weight_fp8": w2_fp8,
                    "weight_scale": w2_scale,
                    "expected_m": p["expected_m"],
                    "group_size": p["group_size"],
                    "topk": p["topk"],
                    "gate_up_n": p["w13_n"],
                    "output_n": p["w2_n"],
                    "actual_group_size": actual_group_size,
                    # The composed diagnostic returns dense combined output;
                    # this placeholder is never used for correctness slicing.
                    "valid_counts": (0,) * experts,
                }
            )

        if self.workload.family.startswith("deepep_normal"):
            if self.workload.family == "deepep_normal_combine":
                dispatched = self._run_deepep_normal_dispatch(inputs, config=None)
                recv_x = dispatched.state["recv_x"]
                recv_values = recv_x[0] if isinstance(recv_x, tuple) else recv_x
                inputs["combine_x"] = self.torch.randn(
                    recv_values.shape,
                    device=self.device,
                    dtype=self.torch.bfloat16,
                    generator=self._generator(11),
                )
                inputs["handle"] = dispatched.state["handle"]
        elif self.workload.family == "deepep_ll_combine":
            dispatched = self._run_deepep_ll_dispatch(inputs)
            recv_x = dispatched.state["recv_x"]
            recv_values = recv_x[0] if isinstance(recv_x, tuple) else recv_x
            inputs["combine_x"] = self.torch.randn(
                recv_values.shape,
                device=self.device,
                dtype=self.torch.bfloat16,
                generator=self._generator(12),
            )
            inputs["handle"] = dispatched.state["handle"]
        return inputs

    def _config(self, config: Any, fallback: Any) -> Any:
        if config is None:
            return fallback
        if isinstance(config, dict):
            return self.deep_ep.Config(**config)
        return config

    def moe_result(
        self,
        out: Any,
        inputs: dict[str, Any],
        *,
        extra_state: Optional[dict[str, Any]] = None,
    ) -> TaskResult:
        """Wrap raw masked-MoE output without any timed device-to-host read."""
        if not self._collect_correctness_state:
            return TaskResult(out)
        valid_counts = inputs.get("valid_counts")
        if not isinstance(valid_counts, tuple) or len(valid_counts) != out.shape[0]:
            raise RuntimeError("masked-MoE inputs must carry CPU-side valid_counts")
        state = {
            "correctness_kind": _MOE_MASKED_OUTPUT,
            "valid_counts": valid_counts,
        }
        if extra_state:
            state.update(extra_state)
        return TaskResult(out, state)

    def _run_moe_w2_from_gateup(
        self,
        gateup_output: Any,
        inputs: dict[str, Any],
        *,
        masked_m: Any = None,
    ) -> TaskResult:
        """Mirror production's fused activation/pack/allocation/W2 handoff."""
        from sglang.srt.layers import deep_gemm_wrapper
        from sglang.srt.layers.moe.moe_runner.deep_gemm import (
            _varlen_deep_gemm_silu_mul_quant,
        )

        down_input, down_input_scale = _varlen_deep_gemm_silu_mul_quant(
            gateup_output,
            inputs["masked_m"] if masked_m is None else masked_m,
            group_size=inputs["group_size"],
            topk=inputs["topk"],
        )

        # Ordinary GLM block-FP8 does not take production's MXFP8-only rescue
        # pack branch. The exact shape/stride is locked by the untimed native
        # probe and revalidated by the EP4 correctness projection.
        if not deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0:
            raise RuntimeError("B200 W2 requires the packed UE8M0 DeepGEMM ABI")
        if (
            down_input.dtype != self.torch.float8_e4m3fn
            or down_input_scale.dtype != self.torch.int32
        ):
            raise RuntimeError(
                "B200 W2 handoff requires fused packed int32 UE8M0 activation scales"
            )
        if (
            inputs["weight_fp8"].dtype != self.torch.float8_e4m3fn
            or inputs["weight_scale"].dtype != self.torch.int32
        ):
            raise RuntimeError("B200 W2 requires packed int32 UE8M0 weight scales")

        down_output = self.torch.empty(
            (
                gateup_output.shape[0],
                gateup_output.shape[1],
                inputs["output_n"],
            ),
            device=gateup_output.device,
            dtype=self.torch.bfloat16,
        )
        # B200 does not enable SGLang's two-stream down-GEMM overlap. Keep all
        # overlap/recipe keywords explicit so this component cannot silently
        # pretend to validate a different production contract.
        from sglang.srt.layers.glm52_opt.context import op_context

        active_masked_m = inputs["masked_m"] if masked_m is None else masked_m
        with op_context("moe_down_proj"):
            deep_gemm_wrapper.grouped_gemm_nt_f8f8bf16_masked(
                (down_input, down_input_scale),
                (inputs["weight_fp8"], inputs["weight_scale"]),
                down_output,
                active_masked_m,
                inputs["expected_m"],
                overlap_args=None,
                max_block_n=256,
                recipe_a=None,
                recipe_b=None,
            )
        extra_state = None
        if self._collect_correctness_state:
            extra_state = {
                "w2_down_input": down_input,
                "w2_down_scale": down_input_scale,
                "w2_masked_m": active_masked_m,
            }
        return self.moe_result(down_output, inputs, extra_state=extra_state)

    def _run_moe_w2_handoff(self, inputs: dict[str, Any]) -> TaskResult:
        return self._run_moe_w2_from_gateup(inputs["gateup_output"], inputs)

    def _run_moe_compute_region(self, inputs: dict[str, Any]) -> TaskResult:
        """Run stock packed W13 -> fused activation/quant -> stock packed W2."""
        from sglang.srt.layers import deep_gemm_wrapper
        from sglang.srt.layers.glm52_opt.context import op_context

        gateup_output = self.torch.empty(
            (
                inputs["activation_fp8"].shape[0],
                inputs["activation_fp8"].shape[1],
                inputs["gate_up_n"],
            ),
            device=inputs["activation_fp8"].device,
            dtype=self.torch.bfloat16,
        )
        with op_context("moe_gate_proj"):
            deep_gemm_wrapper.grouped_gemm_nt_f8f8bf16_masked(
                (inputs["activation_fp8"], inputs["activation_scale"]),
                (inputs["w13_weight_fp8"], inputs["w13_weight_scale"]),
                gateup_output,
                inputs["masked_m"],
                inputs["expected_m"],
                overlap_args=None,
                max_block_n=256,
                recipe_a=None,
                recipe_b=None,
            )
        return self._run_moe_w2_from_gateup(gateup_output, inputs)

    def _run_deepep_ll_moe_region(self, inputs: dict[str, Any]) -> TaskResult:
        """Run the lower-level eager no-overlap EP4 component composition."""
        from sglang.srt.layers import deep_gemm_wrapper
        from sglang.srt.layers.glm52_opt.context import op_context

        dispatched = self._run_deepep_ll_dispatch(inputs)
        recv_x = dispatched.state["recv_x"]
        if not isinstance(recv_x, tuple) or len(recv_x) != 2:
            raise RuntimeError("DeepEP-LL region requires FP8 values plus scales")
        hidden_states, hidden_scale = recv_x
        if hidden_scale.dtype != self.torch.int32:
            raise RuntimeError("DeepEP-LL region requires packed int32 UE8M0 scales")
        masked_m = dispatched.state["recv_count"]

        gateup_output = self.torch.empty(
            (
                hidden_states.shape[0],
                hidden_states.shape[1],
                inputs["gate_up_n"],
            ),
            device=hidden_states.device,
            dtype=self.torch.bfloat16,
        )
        with op_context("moe_gate_proj"):
            deep_gemm_wrapper.grouped_gemm_nt_f8f8bf16_masked(
                (hidden_states, hidden_scale),
                (inputs["w13_weight_fp8"], inputs["w13_weight_scale"]),
                gateup_output,
                masked_m,
                inputs["expected_m"],
                overlap_args=None,
                max_block_n=256,
                recipe_a=None,
                recipe_b=None,
            )
        down_result = self._run_moe_w2_from_gateup(
            gateup_output, inputs, masked_m=masked_m
        )

        self._deepep_buffer_facade.set_dispatch_mode_as_low_latency()
        combined, event, hook = self.deep_ep_buffer.low_latency_combine(
            x=down_result.observed,
            topk_idx=inputs["topk_idx"],
            topk_weights=inputs["topk_weights"],
            handle=dispatched.state["handle"],
            async_finish=False,
            return_recv_hook=True,
        )
        if not callable(hook):
            raise RuntimeError("production low-latency combine did not return a recv hook")
        hook()
        if not self._collect_correctness_state:
            return TaskResult(combined)
        return TaskResult(
            combined,
            {
                "correctness_kind": _DEEPEP_LL_MOE_REGION,
                "dispatch_values": hidden_states,
                "dispatch_scale": hidden_scale,
                "recv_count": masked_m,
                "handle": dispatched.state["handle"],
                "gateup_output": gateup_output,
                "w2_down_input": down_result.state["w2_down_input"],
                "w2_down_scale": down_result.state["w2_down_scale"],
                "w2_output": down_result.observed,
                "combined": combined,
                "w13_weight_fp8": inputs["w13_weight_fp8"],
                "w13_weight_scale": inputs["w13_weight_scale"],
                "w2_weight_fp8": inputs["weight_fp8"],
                "w2_weight_scale": inputs["weight_scale"],
                "topk_idx": inputs["topk_idx"],
                "local_tokens": self.workload.params["local_tokens"],
                "hidden": self.workload.params["hidden"],
                "experts": self.workload.params["experts"],
                "expert_slab": self.workload.params["expert_slab"],
                "actual_group_size": inputs["actual_group_size"],
                "topk": inputs["topk"],
                "max_dispatch_tokens": self.workload.params["max_dispatch_tokens"],
            },
        )

    def reference(self, inputs: dict[str, Any], *, config: Any = None) -> TaskResult:
        family = self.workload.family
        if family == "packed_fp8_gemm":
            from sglang.kernels.ops.quantization.fp8_kernel import (
                w8a8_block_fp8_matmul_deepgemm,
            )

            out = w8a8_block_fp8_matmul_deepgemm(
                inputs["x_fp8"],
                inputs["weight_fp8"],
                inputs["x_scale"],
                inputs["weight_scale"],
                inputs["block_size"],
                self.torch.bfloat16,
            )
            return TaskResult(out)
        if family == "bf16_linear":
            return TaskResult(self.torch.nn.functional.linear(inputs["x"], inputs["weight"]))
        if family == "moe_grouped_masked":
            from sglang.srt.layers.deep_gemm_wrapper.entrypoint import (
                grouped_gemm_nt_f8f8bf16_masked,
            )
            from sglang.srt.layers.glm52_opt.context import op_context

            context_name = (
                "moe_down_proj"
                if inputs["activation_fp8"].shape[-1] == 2048
                else "moe_gate_proj"
            )
            with op_context(context_name):
                grouped_gemm_nt_f8f8bf16_masked(
                    (inputs["activation_fp8"], inputs["activation_scale"]),
                    (inputs["weight_fp8"], inputs["weight_scale"]),
                    inputs["out"],
                    inputs["masked_m"],
                    inputs["expected_m"],
                )
            return self.moe_result(inputs["out"], inputs)
        if family == "moe_swiglu_quant":
            from sglang.srt.layers.moe.moe_runner.deep_gemm import (
                _varlen_deep_gemm_silu_mul_quant,
            )

            return TaskResult(
                _varlen_deep_gemm_silu_mul_quant(
                    inputs["gateup_output"],
                    inputs["masked_m"],
                    group_size=inputs["group_size"],
                    topk=inputs["topk"],
                )
            )
        if family == "moe_w2_handoff":
            return self._run_moe_w2_handoff(inputs)
        if family == "moe_compute_region":
            return self._run_moe_compute_region(inputs)
        if family == "deepep_ll_moe_region":
            return self._run_deepep_ll_moe_region(inputs)
        if family == "dsa_trtllm":
            import flashinfer.decode

            out = flashinfer.decode.trtllm_batch_decode_with_kv_cache_mla(
                query=inputs["query"],
                kv_cache=inputs["kv_cache"],
                workspace_buffer=inputs["workspace"],
                qk_nope_head_dim=192,
                kv_lora_rank=512,
                qk_rope_head_dim=64,
                block_tables=inputs["block_tables"],
                seq_lens=inputs["seq_lens"],
                max_seq_len=inputs["max_seq_len"],
                sparse_mla_top_k=inputs["sparse_topk"],
                bmm1_scale=inputs["bmm1_scale"],
                backend="trtllm-gen",
            )
            return TaskResult(out.squeeze(1) if out.ndim == 4 and out.shape[1] == 1 else out)
        if family == "allgather":
            self.tp_group.all_gather_into_tensor(inputs["output"], inputs["local"])
            return TaskResult(inputs["output"])
        if family == "allreduce":
            return TaskResult(self.tp_group.all_reduce(inputs["local"]))
        if family == "deepep_normal_dispatch":
            return self._run_deepep_normal_dispatch(inputs, config=config)
        if family == "deepep_normal_combine":
            self._deepep_buffer_facade.set_dispatch_mode_as_normal()
            cfg = self._config(config, self._normal_combine_config)
            previous_event = self.deep_ep.Buffer.capture()
            combined, _, event = self.deep_ep_buffer.combine(
                inputs["combine_x"],
                inputs["handle"],
                config=cfg,
                async_finish=True,
                previous_event=previous_event,
                allocate_on_comm_stream=previous_event is not None,
            )
            if event is not None and hasattr(event, "current_stream_wait"):
                event.current_stream_wait()
            return TaskResult(combined)
        if family == "deepep_ll_dispatch":
            return self._run_deepep_ll_dispatch(inputs)
        if family == "deepep_ll_combine":
            self._deepep_buffer_facade.set_dispatch_mode_as_low_latency()
            combined, event, hook = self.deep_ep_buffer.low_latency_combine(
                x=inputs["combine_x"],
                topk_idx=inputs["topk_idx"],
                topk_weights=inputs["topk_weights"],
                handle=inputs["handle"],
                async_finish=False,
                return_recv_hook=True,
            )
            if not callable(hook):
                raise RuntimeError("production low-latency combine did not return a recv hook")
            hook()
            return TaskResult(combined)
        raise NotImplementedError(family)

    def _run_deepep_normal_dispatch(self, inputs: dict[str, Any], config: Any) -> TaskResult:
        from sglang.kernels.ops.quantization.fp8_kernel import (
            sglang_per_token_group_quant_fp8,
        )
        from sglang.srt.layers import deep_gemm_wrapper

        self._deepep_buffer_facade.set_dispatch_mode_as_normal()
        buffer = self.deep_ep_buffer
        # This is part of production DeepEPDispatcher.dispatch_a, not setup:
        # the caller owns BF16 and the dispatcher creates FP8 + packed UE8M0.
        x_comm = sglang_per_token_group_quant_fp8(
            inputs["x_bf16"],
            128,
            column_major_scales=True,
            scale_tma_aligned=True,
            scale_ue8m0=True,
        )
        if (
            not isinstance(x_comm, tuple)
            or len(x_comm) != 2
            or x_comm[0].dtype != self.torch.float8_e4m3fn
            or x_comm[1].dtype != self.torch.int32
        ):
            raise RuntimeError(
                "normal DeepEP requires FP8 values and packed int32 UE8M0 scales"
            )
        previous_event = self.deep_ep.Buffer.capture()
        (
            num_tokens_per_rank,
            num_tokens_per_rdma_rank,
            num_tokens_per_expert,
            is_token_in_rank,
            previous_event,
        ) = buffer.get_dispatch_layout(
            inputs["topk_idx"],
            self.workload.params["experts"],
            previous_event=previous_event,
            async_finish=True,
            allocate_on_comm_stream=previous_event is not None,
        )
        recv_x, recv_ids, recv_weights, recv_counts, handle, event = buffer.dispatch(
            x_comm,
            topk_idx=inputs["topk_idx"],
            topk_weights=inputs["topk_weights"],
            num_tokens_per_rank=num_tokens_per_rank,
            num_tokens_per_rdma_rank=num_tokens_per_rdma_rank,
            is_token_in_rank=is_token_in_rank,
            num_tokens_per_expert=num_tokens_per_expert,
            previous_event=previous_event,
            async_finish=True,
            allocate_on_comm_stream=previous_event is not None,
            expert_alignment=128 if deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM else 1,
            config=self._config(config, self._normal_dispatch_config),
        )
        if event is not None and hasattr(event, "current_stream_wait"):
            event.current_stream_wait()
        # Keep correctness shaping out of this production call: boolean gathers
        # add CUDA kernels to event timing.  project_correctness() consumes this
        # raw state only for the untimed one-shot checks.
        observed = (recv_x, recv_ids, recv_weights, recv_counts)
        return TaskResult(
            observed,
            {
                "correctness_kind": _DEEPEP_NORMAL_DISPATCH,
                "handle": handle,
                "recv_x": recv_x,
                "recv_ids": recv_ids,
                "recv_weights": recv_weights,
                "recv_counts": recv_counts,
            },
        )

    def _run_deepep_ll_dispatch(self, inputs: dict[str, Any]) -> TaskResult:
        self._deepep_buffer_facade.set_dispatch_mode_as_low_latency()
        p = self.workload.params
        recv_x, recv_count, handle, event, hook = self.deep_ep_buffer.low_latency_dispatch(
            inputs["x_bf16"],
            inputs["topk_idx"],
            p["max_dispatch_tokens"],
            p["experts"],
            use_fp8=True,
            async_finish=False,
            return_recv_hook=True,
            round_scale=True,
            use_ue8m0=True,
        )
        if not callable(hook):
            raise RuntimeError("production low-latency dispatch did not return a recv hook")
        hook()
        # In particular, do not call recv_count.tolist() here: that introduces
        # a device-to-host synchronization into every timed dispatch.
        observed = (recv_x, recv_count)
        return TaskResult(
            observed,
            {
                "correctness_kind": _DEEPEP_LL_DISPATCH,
                "handle": handle,
                "recv_x": recv_x,
                "recv_count": recv_count,
            },
        )

    def project_correctness(self, result: TaskResult) -> Any:
        """Build the valid-token view after, never inside, event timing."""
        state = result.state if isinstance(result.state, dict) else {}
        kind = state.get("correctness_kind")
        if kind == _MOE_MASKED_OUTPUT:
            return [
                result.observed[expert_idx, :count]
                for expert_idx, count in enumerate(state["valid_counts"])
            ]
        if kind == _DEEPEP_NORMAL_DISPATCH:
            recv_x = state["recv_x"]
            recv_ids = state["recv_ids"]
            recv_weights = state["recv_weights"]
            if recv_ids is None or recv_weights is None:
                raise RuntimeError("normal DeepEP dispatch must return top-k ids and weights")
            valid = recv_ids.ne(-1).any(dim=-1)
            if isinstance(recv_x, tuple):
                observed_x = tuple(t[valid] for t in recv_x)
            else:
                observed_x = recv_x[valid]
            return (
                observed_x,
                recv_ids[valid],
                recv_weights[valid],
                tuple(state["recv_counts"]),
            )
        if kind == _DEEPEP_LL_DISPATCH:
            recv_x = state["recv_x"]
            recv_count = state["recv_count"]
            if (
                not isinstance(recv_x, tuple)
                or len(recv_x) != 2
                or recv_x[0].dtype != self.torch.float8_e4m3fn
                or recv_x[1].dtype != self.torch.int32
            ):
                raise RuntimeError(
                    "low-latency DeepEP requires FP8 values and packed int32 UE8M0 scales"
                )
            values = recv_x[0] if isinstance(recv_x, tuple) else recv_x
            scales = recv_x[1] if isinstance(recv_x, tuple) else None
            valid_values = []
            valid_scales = []
            for expert_idx, count in enumerate(recv_count.tolist()):
                valid_values.append(values[expert_idx, :count])
                if scales is not None:
                    valid_scales.append(scales[expert_idx, :count])
            return valid_values, valid_scales, recv_count
        if kind == _DEEPEP_LL_MOE_REGION:
            actual_group_size = int(state["actual_group_size"])
            experts = int(state["experts"])
            groups = experts // actual_group_size
            slab = int(state["expert_slab"])
            local_tokens = int(state["local_tokens"])
            hidden = int(state["hidden"])
            topk = int(state["topk"])

            self._require_tensor_contract(
                state["dispatch_values"],
                shape=(groups, slab, hidden),
                dtype=self.torch.float8_e4m3fn,
                label="ep4_dispatch_values",
                stride=(slab * hidden, hidden, 1),
            )
            dispatch_scale_contract = self._require_packed_ue8m0_scale(
                state["dispatch_scale"],
                groups=groups,
                mn=slab,
                k=hidden,
                label="ep4_dispatch_scale",
            )
            self._require_tensor_contract(
                state["recv_count"],
                shape=(groups,),
                dtype=self.torch.int32,
                label="ep4_recv_count",
                stride=(1,),
            )
            self._require_tensor_contract(
                state["gateup_output"],
                shape=(groups, slab, 4096),
                dtype=self.torch.bfloat16,
                label="ep4_w13_output",
                stride=(slab * 4096, 4096, 1),
            )
            self._require_tensor_contract(
                state["w2_down_input"],
                shape=(groups, slab, 2048),
                dtype=self.torch.float8_e4m3fn,
                label="ep4_w2_activation",
                stride=(slab * 2048, 2048, 1),
            )
            w2_activation_scale_contract = self._require_packed_ue8m0_scale(
                state["w2_down_scale"],
                groups=groups,
                mn=slab,
                k=2048,
                label="ep4_w2_activation_scale",
            )
            self._require_tensor_contract(
                state["w2_output"],
                shape=(groups, slab, hidden),
                dtype=self.torch.bfloat16,
                label="ep4_w2_output",
                stride=(slab * hidden, hidden, 1),
            )
            self._require_tensor_contract(
                state["w13_weight_fp8"],
                shape=(groups, 4096, hidden),
                dtype=self.torch.float8_e4m3fn,
                label="ep4_w13_weight",
                stride=(4096 * hidden, hidden, 1),
            )
            w13_weight_scale_contract = self._require_packed_ue8m0_scale(
                state["w13_weight_scale"],
                groups=groups,
                mn=4096,
                k=hidden,
                label="ep4_w13_weight_scale",
            )
            self._require_tensor_contract(
                state["w2_weight_fp8"],
                shape=(groups, hidden, 2048),
                dtype=self.torch.float8_e4m3fn,
                label="ep4_w2_weight",
                stride=(hidden * 2048, 2048, 1),
            )
            w2_weight_scale_contract = self._require_packed_ue8m0_scale(
                state["w2_weight_scale"],
                groups=groups,
                mn=hidden,
                k=2048,
                label="ep4_w2_weight_scale",
            )
            self._require_tensor_contract(
                state["combined"],
                shape=(local_tokens, hidden),
                dtype=self.torch.bfloat16,
                label="ep4_combined",
                stride=(hidden, 1),
            )
            self._require_tensor_contract(
                state["topk_idx"],
                shape=(local_tokens, topk),
                dtype=self.torch.int64,
                label="ep4_topk_idx",
                stride=(topk, 1),
            )
            handle = state["handle"]
            if not isinstance(handle, tuple) or len(handle) != 5:
                raise RuntimeError(
                    "EP4 low-latency dispatch handle must be a five-element tuple"
                )
            if not all(type(value) is int for value in handle[2:]):
                raise RuntimeError(
                    "EP4 dispatch handle scalar fields must be native Python ints"
                )
            expected_handle_scalars = (
                int(state["max_dispatch_tokens"]),
                hidden,
                experts,
            )
            actual_handle_scalars = tuple(int(value) for value in handle[2:])
            if actual_handle_scalars != expected_handle_scalars:
                raise RuntimeError(
                    "EP4 dispatch handle scalar contract mismatch: "
                    f"{actual_handle_scalars} != {expected_handle_scalars}"
                )

            local_bounds_failure = (
                (state["recv_count"] < 0) | (state["recv_count"] > slab)
            ).any().to(dtype=self.torch.int64)
            token_totals = self.torch.stack(
                (
                    state["topk_idx"].ge(0).sum(dtype=self.torch.int64),
                    state["recv_count"].sum(dtype=self.torch.int64),
                    local_bounds_failure,
                )
            )
            self.torch.distributed.all_reduce(
                token_totals,
                op=self.torch.distributed.ReduceOp.SUM,
                group=self.device_group,
            )
            global_sent, global_received, bounds_failure_ranks = [
                int(value) for value in token_totals.tolist()
            ]
            if bounds_failure_ranks:
                raise RuntimeError(
                    "EP4 receive-count bounds failed collectively on "
                    f"{bounds_failure_ranks} rank(s)"
                )
            recv_counts = [int(value) for value in state["recv_count"].tolist()]
            expected_global = local_tokens * actual_group_size * topk
            if global_sent != expected_global or global_received != expected_global:
                raise RuntimeError(
                    "EP4 token conservation failed: "
                    f"sent={global_sent}, received={global_received}, "
                    f"expected={expected_global}"
                )

            valid_rows = self.torch.arange(slab, device=self.device).unsqueeze(0) < state[
                "recv_count"
            ].unsqueeze(1)
            gateup_finite = (
                self.torch.isfinite(state["gateup_output"]).all(dim=-1) | ~valid_rows
            ).all()
            w2_finite = (
                self.torch.isfinite(state["w2_output"]).all(dim=-1) | ~valid_rows
            ).all()
            combined_finite = self.torch.isfinite(state["combined"]).all()
            local_nonfinite = (
                ~self.torch.stack((gateup_finite, w2_finite, combined_finite)).all()
            ).to(dtype=self.torch.int64)
            self.torch.distributed.all_reduce(
                local_nonfinite,
                op=self.torch.distributed.ReduceOp.SUM,
                group=self.device_group,
            )
            nonfinite_ranks = int(local_nonfinite.item())
            if nonfinite_ranks:
                raise RuntimeError(
                    "EP4 region produced non-finite valid output on "
                    f"{nonfinite_ranks} rank(s)"
                )

            self._ep4_region_validation = {
                "status": "pass",
                "scope": "lower_level_eager_no_overlap_ep4_not_production_graph",
                "actual_group_size": actual_group_size,
                "global_sent_tokens": global_sent,
                "global_received_tokens": global_received,
                "expected_global_tokens": expected_global,
                "handle_non_null": True,
                "handle_arity": 5,
                "handle_scalar_contract": list(actual_handle_scalars),
                "recv_count_bounds": [0, slab],
                "dispatch_scale_contract": dispatch_scale_contract,
                "w13_weight_scale_contract": w13_weight_scale_contract,
                "w2_activation_scale_contract": w2_activation_scale_contract,
                "w2_weight_scale_contract": w2_weight_scale_contract,
                "valid_outputs_finite": True,
                "fresh_repeat_allclose_passed": False,
                "fresh_repeat_rtol": 0.02,
                "fresh_repeat_atol": 0.02,
            }
            return state["combined"]
        return result.observed

    def barrier(self) -> None:
        if self.workload.distributed:
            self.torch.distributed.barrier(group=self.device_group)

    def rank_max(self, latency_ms: float) -> float:
        if not self.workload.distributed:
            return latency_ms
        value = self.torch.tensor([latency_ms], device=self.device, dtype=self.torch.float64)
        self.torch.distributed.all_reduce(
            value, op=self.torch.distributed.ReduceOp.MAX, group=self.device_group
        )
        return float(value.item())

    def gather_rank_samples(self, local_values: list[float]) -> list[list[float]]:
        """Gather untimed local samples in stable rank order for evidence."""
        if not self.workload.distributed:
            return [list(local_values)]
        local = self.torch.tensor(
            local_values, device=self.device, dtype=self.torch.float64
        )
        gathered = [self.torch.empty_like(local) for _ in range(self.world_size)]
        self.torch.distributed.all_gather(gathered, local, group=self.device_group)
        return [list(map(float, rank_values.cpu().tolist())) for rank_values in gathered]

    def capture_provenance(self, candidate_module: Optional[ModuleType]) -> dict[str, Any]:
        """Capture runtime-resolved identity after DeepEP has initialized."""
        props = self.torch.cuda.get_device_properties(self.device)
        resolved_moe_flags = None
        if self.workload.family in _DEEP_GEMM_FAMILIES:
            from sglang.srt.environ import envs
            from sglang.srt.layers import deep_gemm_wrapper
            from sglang.srt.layers.moe.moe_runner import deep_gemm as moe_deep_gemm

            resolved_moe_flags = {
                "enable_jit_deepgemm": bool(deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM),
                "blackwell": bool(deep_gemm_wrapper.DEEPGEMM_BLACKWELL),
                "packed_ue8m0": bool(deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0),
                "need_tma_scale_adapter": bool(
                    deep_gemm_wrapper.DEEPGEMM_NEED_TMA_ALIGNED_SCALES
                ),
                "use_jit_ep_activation": bool(
                    envs.SGLANG_OPT_USE_JIT_EP_ACTIVATION.get()
                ),
                "fix_mega_moe_memory": bool(
                    envs.SGLANG_OPT_FIX_MEGA_MOE_MEMORY.get()
                ),
                "swiglu_clamp_fusion": bool(
                    envs.SGLANG_OPT_SWIGLU_CLAMP_FUSION.get()
                ),
                "masked_gemm_fast_act": bool(
                    getattr(moe_deep_gemm, "_MASKED_GEMM_FAST_ACT")
                ),
                "deepgemm_on_h20": bool(
                    getattr(moe_deep_gemm, "_DEEPGEMM_ON_H20")
                ),
                "blackwell_overlap_shared_experts_outside_sbo": bool(
                    envs.SGLANG_BLACKWELL_OVERLAP_SHARED_EXPERTS_OUTSIDE_SBO.get()
                ),
                "glm52_opt_enabled": bool(envs.SGLANG_GLM52_OPT.get()),
            }
        local: dict[str, Any] = {
            "rank": self.rank,
            "local_rank": self.local_rank,
            "hostname": platform.node(),
            "device_index": self.torch.cuda.current_device(),
            "device_name": props.name,
            "device_capability": list(self.torch.cuda.get_device_capability(self.device)),
            "device_total_memory_bytes": props.total_memory,
            "device_uuid": str(getattr(props, "uuid", "unavailable")),
            "deep_gemm_pdl": self._deep_gemm_pdl_policy,
            "moe_handoff_probe": self._moe_handoff_probe,
            "moe_scale_contracts": self._moe_scale_contracts,
            "ep4_region_validation": self._ep4_region_validation,
            "resolved_moe_runtime_flags": resolved_moe_flags,
        }
        deep_ep_identity = None
        if self.deep_ep_buffer is not None:
            buffer = self.deep_ep_buffer
            runtime = buffer.runtime
            comm_stream = buffer.get_comm_stream()
            try:
                package_version = importlib.metadata.version("deep_ep")
            except importlib.metadata.PackageNotFoundError:
                package_version = getattr(self.deep_ep, "__version__", None)
            deep_ep_identity = {
                "package_version": package_version,
                "python_module": str(Path(self.deep_ep.__file__).resolve()),
                "binary_identity": self._deep_ep_binary_identity,
                "binary_role": self._deep_ep_binary_identity["role"],
                "extension_module": self._deep_ep_binary_identity["extension_path"],
                "extension_sha256": self._deep_ep_binary_identity["extension_sha256"],
                "buffer_rank": buffer.rank,
                "buffer_group_size": buffer.group_size,
                "num_nvl_bytes": buffer.num_nvl_bytes,
                "num_rdma_bytes": buffer.num_rdma_bytes,
                "low_latency_mode": buffer.low_latency_mode,
                "runtime_available": bool(runtime.is_available()),
                "num_rdma_ranks": int(runtime.get_num_rdma_ranks()),
                "rdma_rank": int(runtime.get_rdma_rank()),
                "local_device_id": int(runtime.get_local_device_id()),
                "comm_stream_id": int(comm_stream.cuda_stream),
                "num_qps_per_rank": int(
                    os.environ.get(
                        "NVSHMEM_IBGDA_NUM_RC_PER_PE",
                        max(20, self.workload.params["experts"] // self.world_size),
                    )
                ),
                "normal_num_channels": {
                    "stock": _source_default_configs(self.world_size)[
                        "normal_dispatch"
                    ]["num_sms"]
                    // 2,
                    "candidate": (
                        _validated_config(self._candidate_config)["num_sms"] // 2
                        if self._candidate_config is not None
                        else None
                    ),
                    "allocation_envelope": (
                        self._buffer_sizing_configs["allocation_envelope"]["num_sms"]
                        // 2
                        if self._buffer_sizing_configs is not None
                        else 10
                    ),
                },
                "normal_transport_contract": "intranode_nvl_when_num_rdma_ranks_is_one",
                "low_latency_transport_contract": "nvshmem_ibgda_with_p2p_when_available",
                "source_default_configs": _source_default_configs(self.world_size),
                "active_reference_config": {
                    "normal_dispatch": None,
                    "normal_combine": None,
                    "selection": "DeepEP internal stock default",
                },
                "candidate_config": (
                    getattr(candidate_module, "CONFIG", None)
                    if candidate_module is not None
                    else None
                ),
                "buffer_sizing_configs": self._buffer_sizing_configs,
                "stream_event_hook_contract": {
                    "normal": "capture_previous_event_async_finish_comm_stream_then_current_stream_wait",
                    "low_latency": "return_recv_hook_true_async_finish_false_then_invoke_hook",
                },
            }
            local["deep_ep_runtime"] = {
                key: deep_ep_identity[key]
                for key in (
                    "buffer_rank",
                    "rdma_rank",
                    "local_device_id",
                    "comm_stream_id",
                )
            }

        if self.workload.distributed:
            per_rank: list[Any] = [None] * self.world_size
            self.torch.distributed.all_gather_object(
                per_rank, local, group=self.device_group
            )
        else:
            per_rank = [local]

        candidate_path = (
            Path(candidate_module.__candidate_path__).resolve()
            if candidate_module is not None
            else None
        )
        relevant_environment = {
            key: value
            for key, value in sorted(os.environ.items())
            if key == "CUDA_VISIBLE_DEVICES"
            or key == "PYTHONPATH"
            or key == "LD_LIBRARY_PATH"
            or key.startswith("NVSHMEM_")
            or key.startswith("DEEPEP_")
            or key.startswith("SGLANG_DEEPEP")
            or key == "SGLANG_DEEPGEMM_PDL"
            or key == "SGLANG_ENABLE_JIT_DEEPGEMM"
            or key == "SGLANG_OPT_USE_JIT_EP_ACTIVATION"
            or key == "SGLANG_OPT_SWIGLU_CLAMP_FUSION"
            or key == "SGLANG_MASKED_GEMM_FAST_ACT"
            or key == "SGLANG_OPT_FIX_MEGA_MOE_MEMORY"
            or key == "SGLANG_DEEPGEMM_ON_H20"
            or key == "SGLANG_BLACKWELL_OVERLAP_SHARED_EXPERTS_OUTSIDE_SBO"
            or key.startswith("SGLANG_GLM52")
            or key.startswith("NCCL_")
        }
        return {
            "captured_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "python": sys.version.split()[0],
            "torch": self.torch.__version__,
            "torch_cuda": self.torch.version.cuda,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "world_size": self.world_size,
            "topology_label": self.workload.evidence_scope,
            "deep_gemm_pdl": self._deep_gemm_pdl_policy,
            "moe_handoff_probe": self._moe_handoff_probe,
            "moe_scale_contracts": self._moe_scale_contracts,
            "ep4_region_validation": self._ep4_region_validation,
            "resolved_moe_runtime_flags": resolved_moe_flags,
            "local_experts": (
                self.workload.params.get("experts", 0) // self.world_size
                if self.workload.family.startswith("deepep_")
                else None
            ),
            "per_rank": per_rank,
            "deep_ep": deep_ep_identity,
            "repositories": {
                "kernel_harness": _git_identity(REPO_ROOT),
                "sglang": _git_identity(SGLANG_ROOT),
            },
            "candidate_file": (
                {
                    "path": str(candidate_path),
                    "sha256": _sha256(candidate_path),
                }
                if candidate_path is not None
                else None
            ),
            "candidate_metadata": (
                getattr(candidate_module, "CANDIDATE_METADATA", None)
                if candidate_module is not None
                else None
            ),
            "environment": relevant_environment,
        }


def _iter_pairs(value: Any, prefix: str = "output"):
    if isinstance(value, TaskResult):
        yield from _iter_pairs(value.observed, prefix)
    elif hasattr(value, "shape") and hasattr(value, "dtype"):
        yield prefix, value
    elif isinstance(value, dict):
        for key in sorted(value):
            yield from _iter_pairs(value[key], f"{prefix}.{key}")
    elif isinstance(value, (tuple, list)):
        for index, item in enumerate(value):
            yield from _iter_pairs(item, f"{prefix}[{index}]")
    else:
        yield prefix, value


def _compare(reference: TaskResult, candidate: TaskResult) -> None:
    import torch

    ref_items = list(_iter_pairs(reference))
    cand_items = list(_iter_pairs(candidate))
    if len(ref_items) != len(cand_items):
        raise AssertionError(f"output structure differs: {len(ref_items)} != {len(cand_items)}")
    for (ref_name, ref_value), (cand_name, cand_value) in zip(ref_items, cand_items):
        if ref_name != cand_name:
            raise AssertionError(f"output structure differs: {ref_name} != {cand_name}")
        if torch.is_tensor(ref_value):
            if not torch.is_tensor(cand_value):
                raise AssertionError(f"{ref_name}: candidate is not a tensor")
            if ref_value.shape != cand_value.shape:
                raise AssertionError(
                    f"{ref_name}: shape {tuple(ref_value.shape)} != {tuple(cand_value.shape)}"
                )
            ref_f = ref_value.float() if ref_value.dtype.is_floating_point else ref_value
            cand_f = cand_value.float() if cand_value.dtype.is_floating_point else cand_value
            if ref_value.dtype.is_floating_point:
                if not torch.allclose(ref_f, cand_f, rtol=2e-2, atol=2e-2, equal_nan=False):
                    diff = (ref_f - cand_f).abs().max().item()
                    raise AssertionError(f"{ref_name}: max abs diff {diff}")
            elif not torch.equal(ref_value, cand_value):
                raise AssertionError(f"{ref_name}: integer tensor mismatch")
        elif ref_value != cand_value:
            raise AssertionError(f"{ref_name}: {ref_value!r} != {cand_value!r}")


def _compare_collectively(
    runtime: Runtime,
    reference: TaskResult,
    candidate: TaskResult,
    *,
    label: str,
) -> None:
    """Make distributed correctness mismatches fail on every rank."""
    local_error = None
    try:
        _compare(reference, candidate)
    except AssertionError as exc:
        local_error = str(exc)
    if not runtime.workload.distributed:
        if local_error is not None:
            raise AssertionError(local_error)
        return

    failure = runtime.torch.tensor(
        [local_error is not None], device=runtime.device, dtype=runtime.torch.int32
    )
    runtime.torch.distributed.all_reduce(
        failure,
        op=runtime.torch.distributed.ReduceOp.SUM,
        group=runtime.device_group,
    )
    if int(failure.item()):
        errors: list[Any] = [None] * runtime.world_size
        runtime.torch.distributed.all_gather_object(
            errors, local_error, group=runtime.device_group
        )
        raise AssertionError(f"{label} failed by rank: {errors}")


def _clone_observed(value: Any) -> Any:
    """Freeze correctness output without adding copies to timed calls."""
    if hasattr(value, "clone") and hasattr(value, "shape"):
        return value.clone()
    if isinstance(value, dict):
        return {key: _clone_observed(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_clone_observed(item) for item in value)
    if isinstance(value, list):
        return [_clone_observed(item) for item in value]
    return value


def _correctness_snapshot(
    runtime: Runtime,
    inputs: dict[str, Any],
    fn: Callable[[], TaskResult],
) -> TaskResult:
    """Run and freeze one correctness arm entirely outside event timing."""
    runtime.prepare_inputs(inputs)
    runtime.barrier()
    previous_collect_state = runtime._collect_correctness_state
    runtime._collect_correctness_state = True
    try:
        value = fn()
    finally:
        runtime._collect_correctness_state = previous_collect_state
    if not isinstance(value, TaskResult):
        value = TaskResult(value)
    runtime.torch.cuda.synchronize(runtime.device)
    snapshot = TaskResult(_clone_observed(runtime.project_correctness(value)))
    runtime.torch.cuda.synchronize(runtime.device)
    return snapshot


def _needs_fresh_post_timing_correctness(workload: Workload) -> bool:
    return (
        workload.name.startswith("moe_w2_")
        or workload.family in {"moe_compute_region", "deepep_ll_moe_region"}
    )


def _measure(
    runtime: Runtime,
    inputs: dict[str, Any],
    fn: Callable[[], TaskResult],
    warmup: int,
    repeat: int,
) -> tuple[list[float], list[float]]:
    torch = runtime.torch
    for _ in range(warmup):
        runtime.prepare_inputs(inputs)
        runtime.barrier()
        fn()
        torch.cuda.synchronize(runtime.device)
    local_values: list[float] = []
    rank_max_values: list[float] = []
    for _ in range(repeat):
        runtime.prepare_inputs(inputs)
        runtime.barrier()
        range_name = (
            f"serving_native.measure.{runtime.workload.name}.reference."
            f"sample{len(local_values)}"
        )
        torch.cuda.nvtx.range_push(range_name)
        try:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            fn()
            end.record()
            end.synchronize()
        finally:
            torch.cuda.nvtx.range_pop()
        local_ms = float(start.elapsed_time(end))
        local_values.append(local_ms)
        rank_max_values.append(runtime.rank_max(local_ms))
    return local_values, rank_max_values


def _measure_paired(
    runtime: Runtime,
    inputs: dict[str, Any],
    reference_fn: Callable[[], TaskResult],
    candidate_fn: Callable[[], TaskResult],
    warmup: int,
    repeat: int,
) -> tuple[
    list[float],
    list[float],
    list[float],
    list[float],
    list[list[str]],
]:
    """Interleave A/B samples to reduce clock, cache, and temperature drift."""
    torch = runtime.torch

    def one(
        fn: Callable[[], TaskResult], *, label: str, sample_index: int
    ) -> tuple[float, float]:
        runtime.prepare_inputs(inputs)
        runtime.barrier()
        range_name = (
            f"serving_native.measure.{runtime.workload.name}.{label}."
            f"sample{sample_index}"
        )
        torch.cuda.nvtx.range_push(range_name)
        try:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            fn()
            end.record()
            end.synchronize()
        finally:
            torch.cuda.nvtx.range_pop()
        local_ms = float(start.elapsed_time(end))
        return local_ms, runtime.rank_max(local_ms)

    for index in range(warmup):
        pair = (
            (reference_fn, candidate_fn)
            if index % 2 == 0
            else (candidate_fn, reference_fn)
        )
        for fn in pair:
            runtime.prepare_inputs(inputs)
            runtime.barrier()
            fn()
            torch.cuda.synchronize(runtime.device)

    reference_local_values: list[float] = []
    reference_rank_max_values: list[float] = []
    candidate_local_values: list[float] = []
    candidate_rank_max_values: list[float] = []
    paired_order: list[list[str]] = []

    def append_sample(
        label: str,
        fn: Callable[[], TaskResult],
    ) -> None:
        sample_index = (
            len(reference_local_values)
            if label == "reference"
            else len(candidate_local_values)
        )
        local_ms, rank_max_ms = one(
            fn, label=label, sample_index=sample_index
        )
        if label == "reference":
            reference_local_values.append(local_ms)
            reference_rank_max_values.append(rank_max_ms)
        else:
            candidate_local_values.append(local_ms)
            candidate_rank_max_values.append(rank_max_ms)

    for index in range(repeat):
        if index % 2 == 0:
            order = [("reference", reference_fn), ("candidate", candidate_fn)]
        else:
            order = [("candidate", candidate_fn), ("reference", reference_fn)]
        paired_order.append([label for label, _ in order])
        for label, fn in order:
            append_sample(label, fn)
    return (
        reference_local_values,
        reference_rank_max_values,
        candidate_local_values,
        candidate_rank_max_values,
        paired_order,
    )


def _summary(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)
    p95_index = min(len(ordered) - 1, max(0, int(0.95 * len(ordered)) - 1))
    return {
        "median_ms": statistics.median(values),
        "min_ms": min(values),
        "p95_ms": ordered[p95_index],
    }


def run_task(args: argparse.Namespace) -> int:
    workload = get_workload(args.task)
    candidate_module = _load_candidate(args.candidate)
    runtime = Runtime(workload, candidate_module)
    try:
        inputs = runtime.build_inputs()
        reference_snapshot = _correctness_snapshot(
            runtime, inputs, lambda: runtime.reference(inputs)
        )

        if candidate_module is not None:
            candidate_snapshot = _correctness_snapshot(
                runtime,
                inputs,
                lambda: _candidate_result(candidate_module, inputs, runtime),
            )
            _compare_collectively(
                runtime,
                reference_snapshot,
                candidate_snapshot,
                label="initial candidate correctness",
            )
            del candidate_snapshot
        retain_reference_snapshot = workload.family == "deepep_ll_moe_region"
        if not retain_reference_snapshot:
            del reference_snapshot

        if candidate_module is None:
            reference_local_values, reference_values = _measure(
                runtime,
                inputs,
                lambda: runtime.reference(inputs),
                warmup=args.warmup,
                repeat=args.repeat,
            )
            paired_order = [["reference"] for _ in range(args.repeat)]
            candidate_local_values = None
            candidate_values = None
        else:
            (
                reference_local_values,
                reference_values,
                candidate_local_values,
                candidate_values,
                paired_order,
            ) = _measure_paired(
                runtime,
                inputs,
                lambda: runtime.reference(inputs),
                lambda: _candidate_result(candidate_module, inputs, runtime),
                warmup=args.warmup,
                repeat=args.repeat,
            )

        # The post-timing W2 check deliberately rebuilds inputs. Release the
        # measured arm first so the containing compute-region check does not
        # retain a second full set of E32 W13/W2 weights on B200.
        del inputs
        post_timing_fresh_inputs_checked = False
        if _needs_fresh_post_timing_correctness(workload) and (
            candidate_module is not None or retain_reference_snapshot
        ):
            fresh_inputs = runtime.build_inputs()
            fresh_reference = _correctness_snapshot(
                runtime, fresh_inputs, lambda: runtime.reference(fresh_inputs)
            )
            if retain_reference_snapshot:
                _compare_collectively(
                    runtime,
                    reference_snapshot,
                    fresh_reference,
                    label="fresh EP4 repeat",
                )
                if runtime._ep4_region_validation is None:
                    raise RuntimeError("EP4 fresh correctness validation was not recorded")
                runtime._ep4_region_validation[
                    "fresh_repeat_allclose_passed"
                ] = True
            if candidate_module is not None:
                fresh_candidate = _correctness_snapshot(
                    runtime,
                    fresh_inputs,
                    lambda: _candidate_result(candidate_module, fresh_inputs, runtime),
                )
                _compare_collectively(
                    runtime,
                    fresh_reference,
                    fresh_candidate,
                    label="fresh candidate correctness",
                )
                del fresh_candidate
            post_timing_fresh_inputs_checked = True
            del fresh_inputs, fresh_reference
        if retain_reference_snapshot:
            del reference_snapshot
        reference_by_rank = runtime.gather_rank_samples(reference_local_values)
        candidate_by_rank = (
            runtime.gather_rank_samples(candidate_local_values)
            if candidate_local_values is not None
            else None
        )
        provenance = runtime.capture_provenance(candidate_module)
        deep_ep_provenance = provenance.get("deep_ep")
        if deep_ep_provenance is None:
            reference_policy = (
                "SGLANG_GLM52_OPT=0 stock local compute path; DeepEP is not "
                "part of this workload"
            )
        elif deep_ep_provenance.get("binary_role") == "candidate":
            reference_policy = (
                "SGLANG_GLM52_OPT=0 production ABI with candidate DeepEP "
                "source binary"
            )
        else:
            reference_policy = (
                "SGLANG_GLM52_OPT=0 production path with audited stock "
                "DeepEP binary"
            )
        result: dict[str, Any] = {
            "schema_version": 3,
            "workload": as_dict(workload),
            "evidence_scope": workload.evidence_scope,
            "reference": _summary(reference_values),
            "reference_policy": reference_policy,
            "execution_mode": "eager_cuda_event",
            "timing_contract": (
                "interleaved paired A/B; maximum CUDA-event latency across ranks"
                if candidate_module is not None
                else "maximum CUDA-event latency across ranks"
            ),
            "correctness": {
                "reference_completed": True,
                "candidate_checked": candidate_module is not None,
                "candidate_passed": True if candidate_module is not None else None,
                "valid_token_projection": "untimed_after_device_synchronize",
                "shared_grouped_output_poisoned_before_each_arm": (
                    workload.family == "moe_grouped_masked"
                ),
                "post_timing_fresh_inputs_checked": post_timing_fresh_inputs_checked,
            },
            "provenance": provenance,
            "measurement": {
                "warmup": args.warmup,
                "repeat": args.repeat,
                "rank_order": list(range(runtime.world_size)),
                "sample_order": paired_order,
                "rank_max_definition": "maximum local CUDA-event latency across ranks",
                "reference": {
                    "local_samples_ms_by_rank": reference_by_rank,
                    "rank_max_samples_ms": reference_values,
                },
                "candidate": (
                    {
                        "local_samples_ms_by_rank": candidate_by_rank,
                        "rank_max_samples_ms": candidate_values,
                    }
                    if candidate_values is not None
                    else None
                ),
            },
            "candidate": None,
        }
        if candidate_module is not None:
            assert candidate_values is not None
            candidate_summary = _summary(candidate_values)
            candidate_summary["path"] = candidate_module.__candidate_path__
            candidate_summary["sha256"] = provenance["candidate_file"]["sha256"]
            paired_ratios = [
                ref_ms / cand_ms
                for ref_ms, cand_ms in zip(reference_values, candidate_values)
            ]
            ordered_ratios = sorted(paired_ratios)
            candidate_summary["speedup"] = statistics.median(paired_ratios)
            candidate_summary["passes_3pct_median_gate"] = (
                candidate_summary["speedup"] >= 1.03
            )
            candidate_summary["paired_p10_speedup"] = ordered_ratios[
                min(len(ordered_ratios) - 1, int(0.1 * len(ordered_ratios)))
            ]
            candidate_summary["paired_p90_speedup"] = ordered_ratios[
                min(len(ordered_ratios) - 1, max(0, int(0.9 * len(ordered_ratios)) - 1))
            ]
            result["candidate"] = candidate_summary

        if runtime.rank == 0:
            rendered = json.dumps(result, indent=2, sort_keys=True)
            print(rendered, flush=True)
            if args.output:
                output_path = Path(args.output).expanduser().resolve()
                output_path.parent.mkdir(parents=True, exist_ok=True)
                output_path.write_text(rendered + "\n")
        return 0
    finally:
        runtime.close()


def _candidate_result(module: ModuleType, inputs: dict[str, Any], runtime: Runtime) -> TaskResult:
    value = module.run(inputs, runtime)
    return value if isinstance(value, TaskResult) else TaskResult(value)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=tuple(WORKLOADS))
    parser.add_argument("--candidate")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeat", type=int, default=10)
    parser.add_argument("--output")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--describe")
    args = parser.parse_args()
    if not args.list and args.describe is None and args.task is None:
        parser.error("one of --list, --describe, or --task is required")
    if args.warmup < 0 or args.repeat < 1:
        parser.error("--warmup must be >= 0 and --repeat must be >= 1")
    return args


def main() -> int:
    args = parse_args()
    if args.list:
        for workload in WORKLOADS.values():
            print(
                f"{workload.name:38s} phase={workload.phase:7s} "
                f"world={workload.world_size} family={workload.family}"
            )
        return 0
    if args.describe is not None:
        print(json.dumps(as_dict(get_workload(args.describe)), indent=2, sort_keys=True))
        return 0
    return run_task(args)


if __name__ == "__main__":
    raise SystemExit(main())
