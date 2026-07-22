"""Runner for fixed, serving-native GLM-5.2 workloads.

Local tasks invoke the exact production kernel ABI.  Distributed tasks must be
launched with torchrun; their latency is the maximum CUDA-event latency across
all ranks, which is the value that gates the serving step.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any, Callable, Optional


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
SGLANG_ROOT = Path(os.environ.get("SGLANG_ROOT", "/home/qinhaiyan/sglang")).resolve()
SGLANG_PYTHON = SGLANG_ROOT / "python"
if str(SGLANG_PYTHON) not in sys.path:
    sys.path.insert(0, str(SGLANG_PYTHON))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from serving_native.workloads import WORKLOADS, Workload, as_dict, get_workload


@dataclass
class TaskResult:
    observed: Any
    state: Any = None


_DEEPEP_LL_DISPATCH = "deepep_ll_dispatch"
_DEEPEP_LL_MOE_REGION = "deepep_ll_moe_region"
_PRODUCTION_DEEP_GEMM_PDL_FAMILIES = frozenset(
    {
        "moe_grouped_masked",
        "deepep_ll_moe_region",
    }
)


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
    return module


class Runtime:
    def __init__(self, workload: Workload):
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
        self._collect_correctness_state = False
        self._ep4_region_validation = None
        self._ep4_handoff_contract = None
        self._deep_gemm_pdl_policy: dict[str, Any] = {
            "applicable": False,
            "family": workload.family,
            "reason": "workload does not invoke the target grouped DeepGEMM path",
        }
        self._deep_gemm_pdl_module = None
        self._deep_gemm_pdl_original = None
        self._deep_gemm_pdl_restored = True

        if not torch.cuda.is_available():
            raise RuntimeError("serving-native workloads require CUDA")
        torch.cuda.set_device(self.local_rank)
        self.device = torch.device("cuda", self.local_rank)

        if workload.distributed:
            self._init_distributed()
        elif self.world_size != 1:
            raise RuntimeError(
                f"local task {workload.name} must not run inside WORLD_SIZE={self.world_size}"
            )
        self._apply_production_deep_gemm_pdl()

    def _apply_production_deep_gemm_pdl(self) -> None:
        """Mirror SGLang worker startup's default PDL side effect before setup."""
        if self.workload.family not in _PRODUCTION_DEEP_GEMM_PDL_FAMILIES:
            return

        import deep_gemm

        from sglang.srt.environ import envs

        requested = bool(envs.SGLANG_DEEPGEMM_PDL.get())
        if not requested:
            raise RuntimeError(
                f"{self.workload.name} fixes the current production "
                "SGLANG_DEEPGEMM_PDL=true launch policy"
            )
        get_pdl = getattr(deep_gemm, "get_pdl", None)
        set_pdl = getattr(deep_gemm, "set_pdl", None)
        if not callable(get_pdl) or not callable(set_pdl):
            raise RuntimeError(
                "target grouped DeepGEMM runtime must expose get_pdl/set_pdl"
            )

        original = bool(get_pdl())
        try:
            # This is the PDL portion of
            # deep_gemm_wrapper.entrypoint.update_deep_gemm_config. Runtime
            # construction occurs after torch.cuda.set_device, as in a worker.
            set_pdl(True)
            active = bool(get_pdl())
            if not active:
                raise RuntimeError("DeepGEMM rejected production PDL=true")
        except Exception:
            set_pdl(original)
            raise

        self._deep_gemm_pdl_module = deep_gemm
        self._deep_gemm_pdl_original = original
        self._deep_gemm_pdl_restored = False
        self._deep_gemm_pdl_policy = {
            "applicable": True,
            "family": self.workload.family,
            "policy_source": (
                "sglang.srt.layers.deep_gemm_wrapper.entrypoint."
                "update_deep_gemm_config"
            ),
            "environment_key": "SGLANG_DEEPGEMM_PDL",
            "requested": requested,
            "original": original,
            "active_during_setup_and_measurement": active,
            "setter_called_after_cuda_device_assignment": True,
            "restored": False,
            "module_path": str(Path(deep_gemm.__file__).resolve()),
        }

    def restore_production_deep_gemm_pdl(self) -> dict[str, Any]:
        """Restore process-global PDL after the last measured/correctness call."""
        if self._deep_gemm_pdl_restored:
            return dict(self._deep_gemm_pdl_policy)
        assert self._deep_gemm_pdl_module is not None
        assert self._deep_gemm_pdl_original is not None
        active_before_restore = bool(self._deep_gemm_pdl_module.get_pdl())
        self._deep_gemm_pdl_policy["active_before_restore"] = active_before_restore
        self._deep_gemm_pdl_module.set_pdl(self._deep_gemm_pdl_original)
        restored_value = bool(self._deep_gemm_pdl_module.get_pdl())
        if restored_value != self._deep_gemm_pdl_original:
            raise RuntimeError(
                "DeepGEMM PDL restore failed: "
                f"{restored_value} != {self._deep_gemm_pdl_original}"
            )
        self._deep_gemm_pdl_restored = True
        self._deep_gemm_pdl_policy["restored"] = True
        self._deep_gemm_pdl_policy["restored_value"] = restored_value
        if not active_before_restore:
            raise RuntimeError(
                "DeepGEMM PDL changed before the end of grouped-path measurement"
            )
        return dict(self._deep_gemm_pdl_policy)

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
        # CUDA DeepEP's production dispatcher receives the TP device group.
        # TP and EP have the same ranks in these fixed lanes, but the process
        # group object remains part of the communication-buffer ABI.
        self.device_group = self.tp_group.device_group
        self.torch.distributed.barrier(group=self.device_group)

    def close(self) -> None:
        try:
            if self.workload.distributed and self.torch.distributed.is_initialized():
                self.torch.distributed.barrier(group=self.device_group)
                try:
                    from sglang.srt.distributed.parallel_state import destroy_model_parallel

                    destroy_model_parallel()
                finally:
                    self.torch.distributed.destroy_process_group()
        finally:
            self.restore_production_deep_gemm_pdl()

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
        return self.torch.bincount(expert_ids, minlength=experts).to(
            device=self.device, dtype=self.torch.int32
        )

    def _require_tensor_contract(
        self,
        tensor: Any,
        *,
        shape: tuple[int, ...],
        dtype: Any,
        label: str,
        stride: Optional[tuple[int, ...]] = None,
    ) -> dict[str, Any]:
        """Validate tensor metadata without reading device contents."""
        actual_shape = tuple(tensor.shape)
        actual_stride = tuple(tensor.stride())
        if actual_shape != shape or tensor.dtype != dtype:
            raise RuntimeError(
                f"{label} contract mismatch: shape={actual_shape}, dtype={tensor.dtype}; "
                f"expected shape={shape}, dtype={dtype}"
            )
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
        """Require DeepGEMM's grouped MN-major packed-int32 scale ABI."""
        if k % 512:
            raise RuntimeError(f"{label}: K={k} is not divisible by 512")
        packed_k = k // 512
        aligned_mn = ((mn + 3) // 4) * 4
        metadata = self._require_tensor_contract(
            tensor,
            shape=(groups, mn, packed_k),
            dtype=self.torch.int32,
            label=label,
            stride=(aligned_mn * packed_k, 1, aligned_mn),
        )
        metadata.update(
            {
                "logical_granularity_k": 128,
                "packed_scales_per_int32": 4,
                "aligned_mn": aligned_mn,
            }
        )
        return metadata

    def _build_ep4_region_weight(
        self, *, experts: int, n: int, k: int, generator_offset: int
    ) -> tuple[Any, Any]:
        """Build one packed grouped weight outside the measured region."""
        import deep_gemm

        weights_bf16 = self.torch.randn(
            (experts, n, k),
            device=self.device,
            dtype=self.torch.bfloat16,
            generator=self._generator(generator_offset),
        ) * (k**-0.5)
        weight_pairs = [
            deep_gemm.utils.math.per_block_cast_to_fp8(
                weights_bf16[expert], use_ue8m0=True, gran_k=128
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
            label=f"ep4_grouped_weight_E{experts}_N{n}_K{k}",
            stride=(n * k, k, 1),
        )
        self._require_packed_ue8m0_scale(
            weight_scale,
            groups=experts,
            mn=n,
            k=k,
            label=f"ep4_grouped_weight_scale_E{experts}_N{n}_K{k}",
        )
        return weight_fp8, weight_scale

    def _probe_ep4_region_handoff(
        self,
        gateup_output: Any,
        masked_m: Any,
        *,
        group_size: int,
        topk: int,
    ) -> None:
        """Resolve and JIT the fused activation/quant ABI outside timing."""
        from sglang.srt.layers import deep_gemm_wrapper
        from sglang.srt.layers.moe.moe_runner.deep_gemm import (
            _varlen_deep_gemm_silu_mul_quant,
        )

        down_input, down_scale = _varlen_deep_gemm_silu_mul_quant(
            gateup_output,
            masked_m,
            group_size=group_size,
            topk=topk,
        )
        experts, slab, gate_up = tuple(gateup_output.shape)
        down_k = gate_up // 2
        data_contract = self._require_tensor_contract(
            down_input,
            shape=(experts, slab, down_k),
            dtype=self.torch.float8_e4m3fn,
            label="ep4_native_w2_handoff_activation",
            stride=(slab * down_k, down_k, 1),
        )
        scale_contract = self._require_packed_ue8m0_scale(
            down_scale,
            groups=experts,
            mn=slab,
            k=down_k,
            label="ep4_native_w2_handoff_activation_scale",
        )
        if not deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0:
            raise RuntimeError("EP4 W2 handoff requires packed UE8M0 DeepGEMM scales")
        self._ep4_handoff_contract = {
            "data": data_contract,
            "scale": scale_contract,
            "probe_excluded_from_timing": True,
        }
        del down_input, down_scale

    def _build_moe_grouped_masked(self) -> dict[str, Any]:
        import deep_gemm

        p = self.workload.params
        experts, slab, k, n = (
            p["experts_per_rank"],
            p["expert_slab"],
            p["k"],
            p["n"],
        )
        masked_m = self._fixed_decode_masked_m(p)
        activations_bf16 = self.torch.randn(
            (experts, slab, k),
            device=self.device,
            dtype=self.torch.bfloat16,
            generator=self._generator(5),
        )
        weights_bf16 = self.torch.randn(
            (experts, n, k),
            device=self.device,
            dtype=self.torch.bfloat16,
            generator=self._generator(6),
        ) * (k**-0.5)
        activation_pairs = [
            deep_gemm.utils.math.per_token_cast_to_fp8(
                activations_bf16[expert], use_ue8m0=True
            )
            for expert in range(experts)
        ]
        weight_pairs = [
            deep_gemm.utils.math.per_block_cast_to_fp8(
                weights_bf16[expert], use_ue8m0=True
            )
            for expert in range(experts)
        ]
        activation_fp8 = self.torch.stack([pair[0] for pair in activation_pairs])
        activation_scale = self.torch.stack([pair[1] for pair in activation_pairs])
        weight_fp8 = self.torch.stack([pair[0] for pair in weight_pairs])
        weight_scale = self.torch.stack([pair[1] for pair in weight_pairs])
        activation_scale = deep_gemm.transform_sf_into_required_layout(
            activation_scale,
            mn=slab,
            k=k,
            recipe=(1, 128, 128),
            num_groups=experts,
            is_sfa=True,
        )
        weight_scale = deep_gemm.transform_sf_into_required_layout(
            weight_scale,
            mn=n,
            k=k,
            recipe=(1, 128, 128),
            num_groups=experts,
            is_sfa=False,
        )
        del activations_bf16, weights_bf16, activation_pairs, weight_pairs
        if activation_scale.dtype != self.torch.int32 or weight_scale.dtype != self.torch.int32:
            raise RuntimeError("production MoE task requires packed int32 UE8M0 scales")
        return {
            "activation_fp8": activation_fp8,
            "activation_scale": activation_scale,
            "weight_fp8": weight_fp8,
            "weight_scale": weight_scale,
            "out": self.torch.empty(
                (experts, slab, n), device=self.device, dtype=self.torch.bfloat16
            ),
            "masked_m": masked_m,
            "expected_m": p["expected_m"],
        }

    def _build_moe_swiglu_quant(self) -> dict[str, Any]:
        p = self.workload.params
        experts, slab, gate_up = p["experts_per_rank"], p["expert_slab"], p["gate_up"]
        masked_m = self._fixed_decode_masked_m(p)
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
        """Restore destructive collective inputs outside the timed window."""
        if self.workload.family == "allreduce":
            inputs["local"].copy_(inputs["source"])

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
        self._deepep_buffer_facade = DeepEPBuffer
        deepep_config = DeepEPConfig.get_instance()
        self._normal_dispatch_config = (
            deepep_config.normal_dispatch_config
            or deep_ep.Buffer.get_dispatch_config(self.world_size)
        )
        self._normal_combine_config = (
            deepep_config.normal_combine_config
            or deep_ep.Buffer.get_combine_config(self.world_size)
        )
        # Use SGLang's facade rather than reconstructing a raw Buffer here.  It
        # owns the exact NVL/RDMA sizing, AUTO-mode QP count, MNNVL/fabric
        # flags, and CUDA-version compatibility used by the serving process.
        self.deep_ep_buffer = DeepEPBuffer.get_deepep_buffer(
            self.device_group,
            hidden,
            2,  # BF16 input bytes, matching the GLM-5.2 dispatcher.
            DeepEPMode.AUTO,
            max_tokens,
            experts,
        )

    def _build_deepep(self) -> dict[str, Any]:
        from sglang.kernels.ops.quantization.fp8_kernel import (
            sglang_per_token_group_quant_fp8,
        )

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
                    "EP4 diagnostic geometry drifted from the DeepEP buffer: "
                    f"slab={p['expert_slab']} (expected {expected_slab}), "
                    f"expected_m={p['expected_m']} (current-source {source_expected_m})"
                )
            w13_fp8, w13_scale = self._build_ep4_region_weight(
                experts=experts,
                n=p["w13_n"],
                k=p["w13_k"],
                generator_offset=13,
            )
            w2_fp8, w2_scale = self._build_ep4_region_weight(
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
            self._probe_ep4_region_handoff(
                probe_gateup,
                self.torch.ones(experts, device=self.device, dtype=self.torch.int32),
                group_size=p["group_size"],
                topk=p["topk"],
            )
            del probe_gateup
            inputs.update(
                {
                    "w13_weight_fp8": w13_fp8,
                    "w13_weight_scale": w13_scale,
                    "w2_weight_fp8": w2_fp8,
                    "w2_weight_scale": w2_scale,
                    "expected_m": p["expected_m"],
                    "group_size": p["group_size"],
                    "topk": p["topk"],
                    "gate_up_n": p["w13_n"],
                    "output_n": p["w2_n"],
                    "actual_group_size": actual_group_size,
                }
            )

        if self.workload.family.startswith("deepep_normal"):
            inputs["x_comm"] = sglang_per_token_group_quant_fp8(
                x_bf16,
                128,
                column_major_scales=True,
                scale_tma_aligned=True,
                scale_ue8m0=True,
            )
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

    def _run_deepep_ll_moe_region(self, inputs: dict[str, Any]) -> TaskResult:
        """Run eager EP4 dispatch -> W13 -> activation/quant -> W2 -> combine."""
        from sglang.srt.layers import deep_gemm_wrapper
        from sglang.srt.layers.glm52_opt.context import op_context
        from sglang.srt.layers.moe.moe_runner.deep_gemm import (
            _varlen_deep_gemm_silu_mul_quant,
        )

        dispatched = self._run_deepep_ll_dispatch(inputs)
        recv_x = dispatched.state["recv_x"]
        if not isinstance(recv_x, tuple) or len(recv_x) != 2:
            raise RuntimeError("EP4 region requires FP8 dispatch values plus scales")
        hidden_states, hidden_scale = recv_x
        if (
            hidden_states.dtype != self.torch.float8_e4m3fn
            or hidden_scale.dtype != self.torch.int32
        ):
            raise RuntimeError("EP4 region requires FP8 plus packed-int32 UE8M0")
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
        if self._collect_correctness_state:
            gateup_output.fill_(float("nan"))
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

        down_input, down_scale = _varlen_deep_gemm_silu_mul_quant(
            gateup_output,
            masked_m,
            group_size=inputs["group_size"],
            topk=inputs["topk"],
        )
        if (
            not deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0
            or down_input.dtype != self.torch.float8_e4m3fn
            or down_scale.dtype != self.torch.int32
        ):
            raise RuntimeError("EP4 W2 handoff lost the packed UE8M0 production ABI")

        down_output = self.torch.empty(
            (
                hidden_states.shape[0],
                hidden_states.shape[1],
                inputs["output_n"],
            ),
            device=hidden_states.device,
            dtype=self.torch.bfloat16,
        )
        if self._collect_correctness_state:
            down_output.fill_(float("nan"))
        with op_context("moe_down_proj"):
            deep_gemm_wrapper.grouped_gemm_nt_f8f8bf16_masked(
                (down_input, down_scale),
                (inputs["w2_weight_fp8"], inputs["w2_weight_scale"]),
                down_output,
                masked_m,
                inputs["expected_m"],
                overlap_args=None,
                max_block_n=256,
                recipe_a=None,
                recipe_b=None,
            )

        self._deepep_buffer_facade.set_dispatch_mode_as_low_latency()
        combined, event, hook = self.deep_ep_buffer.low_latency_combine(
            x=down_output,
            topk_idx=inputs["topk_idx"],
            topk_weights=inputs["topk_weights"],
            handle=dispatched.state["handle"],
            async_finish=False,
            return_recv_hook=True,
        )
        if not callable(hook):
            raise RuntimeError("EP4 combine did not return the production recv hook")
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
                "w2_down_input": down_input,
                "w2_down_scale": down_scale,
                "w2_output": down_output,
                "combined": combined,
                "w13_weight_fp8": inputs["w13_weight_fp8"],
                "w13_weight_scale": inputs["w13_weight_scale"],
                "w2_weight_fp8": inputs["w2_weight_fp8"],
                "w2_weight_scale": inputs["w2_weight_scale"],
                "topk_idx": inputs["topk_idx"],
                "actual_group_size": inputs["actual_group_size"],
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

            grouped_gemm_nt_f8f8bf16_masked(
                (inputs["activation_fp8"], inputs["activation_scale"]),
                (inputs["weight_fp8"], inputs["weight_scale"]),
                inputs["out"],
                inputs["masked_m"],
                inputs["expected_m"],
            )
            valid = [
                inputs["out"][expert, : int(count)]
                for expert, count in enumerate(inputs["masked_m"].tolist())
            ]
            return TaskResult(valid)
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
            cfg = self._config(config, self._normal_combine_config)
            combined, _, event = self.deep_ep_buffer.combine(
                inputs["combine_x"], inputs["handle"], config=cfg, async_finish=False
            )
            if event is not None and hasattr(event, "current_stream_wait"):
                event.current_stream_wait()
            return TaskResult(combined)
        if family == "deepep_ll_dispatch":
            return self._run_deepep_ll_dispatch(inputs)
        if family == "deepep_ll_combine":
            combined, event, hook = self.deep_ep_buffer.low_latency_combine(
                x=inputs["combine_x"],
                topk_idx=inputs["topk_idx"],
                topk_weights=inputs["topk_weights"],
                handle=inputs["handle"],
                async_finish=True,
                return_recv_hook=False,
            )
            event.current_stream_wait()
            return TaskResult(combined)
        raise NotImplementedError(family)

    def _run_deepep_normal_dispatch(self, inputs: dict[str, Any], config: Any) -> TaskResult:
        self._deepep_buffer_facade.set_dispatch_mode_as_normal()
        buffer = self.deep_ep_buffer
        (
            num_tokens_per_rank,
            num_tokens_per_rdma_rank,
            num_tokens_per_expert,
            is_token_in_rank,
            previous_event,
        ) = buffer.get_dispatch_layout(inputs["topk_idx"], self.workload.params["experts"])
        recv_x, recv_ids, recv_weights, recv_counts, handle, event = buffer.dispatch(
            inputs["x_comm"],
            topk_idx=inputs["topk_idx"],
            topk_weights=inputs["topk_weights"],
            num_tokens_per_rank=num_tokens_per_rank,
            num_tokens_per_rdma_rank=num_tokens_per_rdma_rank,
            is_token_in_rank=is_token_in_rank,
            num_tokens_per_expert=num_tokens_per_expert,
            previous_event=previous_event,
            async_finish=False,
            expert_alignment=128,
            config=self._config(config, self._normal_dispatch_config),
        )
        if event is not None and hasattr(event, "current_stream_wait"):
            event.current_stream_wait()
        valid = recv_ids.ne(-1).any(dim=-1) if recv_ids is not None else None
        observed_x = recv_x
        if valid is not None:
            if isinstance(recv_x, tuple):
                observed_x = tuple(t[valid] for t in recv_x)
            else:
                observed_x = recv_x[valid]
        observed = (observed_x, recv_ids[valid], recv_weights[valid], tuple(recv_counts))
        return TaskResult(observed, {"handle": handle, "recv_x": recv_x})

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
            raise RuntimeError("low-latency dispatch did not return the production recv hook")
        hook()
        # Keep all count reads and valid-row projection outside event timing.
        return TaskResult(
            (recv_x, recv_count),
            {
                "correctness_kind": _DEEPEP_LL_DISPATCH,
                "handle": handle,
                "recv_x": recv_x,
                "recv_count": recv_count,
            },
        )

    def project_correctness(self, result: TaskResult) -> Any:
        """Project valid outputs only after the measured call has completed."""
        state = result.state if isinstance(result.state, dict) else {}
        kind = state.get("correctness_kind")
        if kind == _DEEPEP_LL_DISPATCH:
            recv_x = state["recv_x"]
            recv_count = state["recv_count"]
            if (
                not isinstance(recv_x, tuple)
                or len(recv_x) != 2
                or recv_x[0].dtype != self.torch.float8_e4m3fn
                or recv_x[1].dtype != self.torch.int32
            ):
                raise RuntimeError("DeepEP dispatch lost the packed UE8M0 ABI")
            valid_values = []
            valid_scales = []
            for expert_idx, count in enumerate(recv_count.tolist()):
                valid_values.append(recv_x[0][expert_idx, :count])
                valid_scales.append(recv_x[1][expert_idx, :count])
            return valid_values, valid_scales, recv_count
        if kind == _DEEPEP_LL_MOE_REGION:
            p = self.workload.params
            groups = p["experts_per_rank"]
            slab = p["expert_slab"]
            hidden = p["hidden"]
            topk = p["topk"]
            local_tokens = p["local_tokens"]

            self._require_tensor_contract(
                state["dispatch_values"],
                shape=(groups, slab, hidden),
                dtype=self.torch.float8_e4m3fn,
                label="ep4_dispatch_values",
                stride=(slab * hidden, hidden, 1),
            )
            dispatch_scale = self._require_packed_ue8m0_scale(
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
                shape=(groups, slab, p["w13_n"]),
                dtype=self.torch.bfloat16,
                label="ep4_w13_output",
                stride=(slab * p["w13_n"], p["w13_n"], 1),
            )
            self._require_tensor_contract(
                state["w2_down_input"],
                shape=(groups, slab, p["w2_k"]),
                dtype=self.torch.float8_e4m3fn,
                label="ep4_w2_activation",
                stride=(slab * p["w2_k"], p["w2_k"], 1),
            )
            w2_activation_scale = self._require_packed_ue8m0_scale(
                state["w2_down_scale"],
                groups=groups,
                mn=slab,
                k=p["w2_k"],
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
            w13_weight_scale = self._require_packed_ue8m0_scale(
                state["w13_weight_scale"],
                groups=groups,
                mn=p["w13_n"],
                k=p["w13_k"],
                label="ep4_w13_weight_scale",
            )
            w2_weight_scale = self._require_packed_ue8m0_scale(
                state["w2_weight_scale"],
                groups=groups,
                mn=p["w2_n"],
                k=p["w2_k"],
                label="ep4_w2_weight_scale",
            )

            handle = state["handle"]
            if not isinstance(handle, tuple) or len(handle) != 5:
                raise RuntimeError("EP4 dispatch handle must contain five fields")
            expected_handle_scalars = (p["max_dispatch_tokens"], hidden, p["experts"])
            actual_handle_scalars = tuple(int(value) for value in handle[2:])
            if actual_handle_scalars != expected_handle_scalars:
                raise RuntimeError(
                    "EP4 dispatch handle scalar mismatch: "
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
            global_sent, global_received, bounds_failures = [
                int(value) for value in token_totals.tolist()
            ]
            expected_global = local_tokens * self.world_size * topk
            if bounds_failures or global_sent != expected_global or global_received != expected_global:
                raise RuntimeError(
                    "EP4 token conservation failed: "
                    f"sent={global_sent}, received={global_received}, "
                    f"bounds_failures={bounds_failures}, expected={expected_global}"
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
                    f"EP4 region produced non-finite valid output on {nonfinite_ranks} rank(s)"
                )

            self._ep4_region_validation = {
                "status": "pass",
                "scope": "lower_level_eager_no_overlap_ep4_not_production_graph",
                "validation_kind": "structural_contract_and_repeatability",
                "independent_math_oracle": False,
                "actual_group_size": state["actual_group_size"],
                "global_sent_tokens": global_sent,
                "global_received_tokens": global_received,
                "expected_global_tokens": expected_global,
                "recv_count_bounds": [0, slab],
                "handle_scalar_contract": list(actual_handle_scalars),
                "dispatch_scale_contract": dispatch_scale,
                "w13_weight_scale_contract": w13_weight_scale,
                "w2_activation_scale_contract": w2_activation_scale,
                "w2_weight_scale_contract": w2_weight_scale,
                "valid_outputs_finite": True,
                "fresh_repeat_allclose_passed": False,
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
    """Propagate a rank-local correctness mismatch to every worker."""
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


def _require_distinct_tensor_storage(
    first: dict[str, Any], second: dict[str, Any], keys: tuple[str, ...]
) -> dict[str, Any]:
    """Prove rebuilt external inputs cannot inherit an old tensor allocation."""
    reused = [key for key in keys if first[key].data_ptr() == second[key].data_ptr()]
    if reused:
        raise AssertionError(f"fresh EP4 inputs reused live tensor storage: {reused}")
    return {
        "checked_keys": list(keys),
        "all_storage_distinct": True,
        "deepep_internal_buffers": "reused_by_library_contract",
    }


def _correctness_snapshot(
    runtime: Runtime,
    inputs: dict[str, Any],
    fn: Callable[[], TaskResult],
) -> TaskResult:
    """Run, validate, and freeze one arm entirely outside event timing."""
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


def _measure(
    runtime: Runtime,
    inputs: dict[str, Any],
    fn: Callable[[], TaskResult],
    warmup: int,
    repeat: int,
) -> list[float]:
    torch = runtime.torch
    for _ in range(warmup):
        runtime.prepare_inputs(inputs)
        runtime.barrier()
        fn()
        torch.cuda.synchronize(runtime.device)
    values: list[float] = []
    for _ in range(repeat):
        runtime.prepare_inputs(inputs)
        runtime.barrier()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        values.append(runtime.rank_max(float(start.elapsed_time(end))))
    return values


def _measure_paired(
    runtime: Runtime,
    inputs: dict[str, Any],
    reference_fn: Callable[[], TaskResult],
    candidate_fn: Callable[[], TaskResult],
    warmup: int,
    repeat: int,
) -> tuple[list[float], list[float]]:
    """Interleave A/B samples to reduce clock, cache, and temperature drift."""
    torch = runtime.torch

    def one(fn: Callable[[], TaskResult]) -> float:
        runtime.prepare_inputs(inputs)
        runtime.barrier()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        return runtime.rank_max(float(start.elapsed_time(end)))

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

    reference_values: list[float] = []
    candidate_values: list[float] = []
    for index in range(repeat):
        if index % 2 == 0:
            reference_values.append(one(reference_fn))
            candidate_values.append(one(candidate_fn))
        else:
            candidate_values.append(one(candidate_fn))
            reference_values.append(one(reference_fn))
    return reference_values, candidate_values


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
    if workload.family == "deepep_ll_moe_region" and candidate_module is not None:
        raise ValueError(
            "EP4 composed-region evidence is a baseline diagnostic; compare source "
            "overlays in separate fresh processes, not with a same-process candidate"
        )
    runtime = Runtime(workload)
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
                label="candidate correctness",
            )
            del candidate_snapshot
        retain_reference_snapshot = workload.family == "deepep_ll_moe_region"
        if not retain_reference_snapshot:
            del reference_snapshot

        if candidate_module is None:
            reference_values = _measure(
                runtime,
                inputs,
                lambda: runtime.reference(inputs),
                warmup=args.warmup,
                repeat=args.repeat,
            )
            candidate_values = None
        else:
            reference_values, candidate_values = _measure_paired(
                runtime,
                inputs,
                lambda: runtime.reference(inputs),
                lambda: _candidate_result(candidate_module, inputs, runtime),
                warmup=args.warmup,
                repeat=args.repeat,
            )

        fresh_post_timing_correctness = False
        fresh_external_storage = None
        if retain_reference_snapshot:
            # Keep the timed inputs live while rebuilding, then prove every
            # externally supplied tensor has distinct backing storage. DeepEP's
            # internal registered buffers are intentionally reused by its API.
            fresh_inputs = runtime.build_inputs()
            fresh_external_storage = _require_distinct_tensor_storage(
                inputs,
                fresh_inputs,
                (
                    "x_bf16",
                    "topk_idx",
                    "topk_weights",
                    "w13_weight_fp8",
                    "w13_weight_scale",
                    "w2_weight_fp8",
                    "w2_weight_scale",
                ),
            )
            fresh_reference = _correctness_snapshot(
                runtime, fresh_inputs, lambda: runtime.reference(fresh_inputs)
            )
            _compare_collectively(
                runtime,
                reference_snapshot,
                fresh_reference,
                label="fresh EP4 region repeat",
            )
            if runtime._ep4_region_validation is None:
                raise RuntimeError("EP4 fresh correctness validation was not recorded")
            runtime._ep4_region_validation["fresh_repeat_allclose_passed"] = True
            fresh_post_timing_correctness = True
            del inputs, fresh_inputs, fresh_reference, reference_snapshot
        else:
            del inputs

        deep_gemm_pdl_policy = runtime.restore_production_deep_gemm_pdl()

        result: dict[str, Any] = {
            "schema_version": 2,
            "workload": as_dict(workload),
            "evidence_scope": workload.evidence_scope,
            "reference": _summary(reference_values),
            "reference_policy": "SGLANG_GLM52_OPT=0 production path",
            "execution_mode": "eager_cuda_event",
            "timing_contract": (
                "interleaved paired A/B; maximum CUDA-event latency across ranks"
                if candidate_module is not None
                else "maximum CUDA-event latency across ranks"
            ),
            "correctness": {
                "reference_completed": True,
                "fresh_post_timing_inputs_checked": fresh_post_timing_correctness,
                "fresh_external_input_storage": fresh_external_storage,
                "ep4_region_validation": runtime._ep4_region_validation,
                "ep4_handoff_contract": runtime._ep4_handoff_contract,
            },
            "deep_gemm_pdl_policy": deep_gemm_pdl_policy,
            "candidate": None,
        }
        if candidate_module is not None:
            assert candidate_values is not None
            candidate_summary = _summary(candidate_values)
            candidate_summary["path"] = str(Path(args.candidate).expanduser().resolve())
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
