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

from serving_native.workloads import (
    WORKLOADS,
    Workload,
    as_dict,
    get_workload,
    with_kv_contexts,
)
from testbench.harness import paired_stats, result_store


@dataclass
class TaskResult:
    observed: Any
    state: Any = None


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
        # another candidate.  Point discovery at the harness-owned OPT0 file
        # before importing config: production checkouts may have an inaccessible
        # host-specific default path, and probing it must not block a leaf gate.
        reference_env = HERE / "reference_glm52_opt.env"
        if not reference_env.is_file():
            raise RuntimeError(f"missing serving-native reference env: {reference_env}")
        os.environ["SGLANG_GLM52_ENV_FILE"] = str(reference_env)

        # Apply it once (matching worker startup), then pin this isolated
        # benchmark process to the production OPT0 path.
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
        self._deepep_wait_recv_cost_stats = None
        self._input_seed_offset = 0

        if not torch.cuda.is_available():
            raise RuntimeError("serving-native workloads require CUDA")
        torch.cuda.set_device(self.local_rank)
        self.device = torch.device("cuda", self.local_rank)
        if workload.required_compute_capability is not None:
            actual_capability = tuple(torch.cuda.get_device_capability(self.device))
            if actual_capability != workload.required_compute_capability:
                raise RuntimeError(
                    f"{workload.name} requires CUDA capability "
                    f"{workload.required_compute_capability}, but cuda:{self.local_rank} "
                    f"reports {actual_capability}"
                )

        if workload.distributed:
            self._init_distributed()
        elif self.world_size != 1:
            raise RuntimeError(
                f"local task {workload.name} must not run inside WORLD_SIZE={self.world_size}"
            )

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
        coordinator = (
            self.moe_ep_group
            if self.workload.family.startswith("deepep_")
            else self.tp_group
        )
        self.device_group = coordinator.device_group
        self.torch.distributed.barrier(group=self.device_group)

    def close(self) -> None:
        if self.workload.distributed and self.torch.distributed.is_initialized():
            try:
                # A failed DeepEP/CUDA initialization can poison the context.
                # Cleanup must still tear down process groups instead of letting
                # a secondary barrier exception mask the original failure.
                try:
                    self.torch.distributed.barrier(group=self.device_group)
                except Exception:
                    pass
                from sglang.srt.distributed.parallel_state import (
                    destroy_model_parallel,
                )

                try:
                    destroy_model_parallel()
                except Exception:
                    pass
            finally:
                if self.torch.distributed.is_initialized():
                    self.torch.distributed.destroy_process_group()

    def _generator(self, offset: int = 0):
        generator = self.torch.Generator(device=self.device)
        generator.manual_seed(
            20260722 + self.rank * 1009 + self._input_seed_offset + offset)
        return generator

    def build_inputs(self, seed_offset: int = 0) -> dict[str, Any]:
        self._input_seed_offset = int(seed_offset)
        family = self.workload.family
        if family == "packed_fp8_gemm":
            return self._build_packed_fp8_gemm()
        if family == "bf16_linear":
            return self._build_bf16_linear()
        if family == "moe_grouped_masked":
            return self._build_moe_grouped_masked()
        if family == "moe_swiglu_quant":
            return self._build_moe_swiglu_quant()
        if family == "moe_w2_deepep_ll_combine":
            return self._build_moe_w2_deepep_ll_combine()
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
            raise RuntimeError("production task requires packed int32 UE8M0 scales")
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
        generator.manual_seed(20260722 + self._input_seed_offset)
        if params.get("route_distribution") == "single_expert":
            counts = self.torch.zeros(experts, dtype=self.torch.int64)
            expert = int(
                self.torch.randint(
                    experts, (1,), dtype=self.torch.int64, generator=generator
                ).item()
            )
            counts[expert] = assignments
            return counts.to(device=self.device, dtype=self.torch.int32)
        expert_ids = self.torch.randint(
            experts, (assignments,), dtype=self.torch.int64, generator=generator
        )
        return self.torch.bincount(expert_ids, minlength=experts).to(
            device=self.device, dtype=self.torch.int32
        )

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
            "masked_m_counts": tuple(int(value) for value in masked_m.cpu().tolist()),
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
            "masked_m_counts": tuple(int(value) for value in masked_m.cpu().tolist()),
            "group_size": p["group_size"],
            "topk": p["topk"],
        }

    def _build_moe_w2_deepep_ll_combine(self) -> dict[str, Any]:
        """Build the exact W2 output -> registered DeepEP combine boundary."""

        import deep_gemm

        p = self.workload.params
        self._init_deepep_buffer(p)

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
        topk_idx = scores.topk(p["topk"], dim=-1, sorted=False).indices.to(
            self.torch.int64
        )
        topk_weights = self.torch.softmax(
            scores.gather(1, topk_idx), dim=-1, dtype=self.torch.float32
        )
        dispatch_inputs = {
            "x_bf16": x_bf16,
            "topk_idx": topk_idx,
            "topk_weights": topk_weights,
        }
        dispatched = self._run_deepep_ll_dispatch(dispatch_inputs)
        masked_m = dispatched.observed[2]

        experts, slab, k, n = (
            p["experts_per_rank"],
            p["expert_slab"],
            p["k"],
            p["n"],
        )
        activations_bf16 = self.torch.randn(
            (experts, slab, k),
            device=self.device,
            dtype=self.torch.bfloat16,
            generator=self._generator(11),
        )
        weights_bf16 = self.torch.randn(
            (experts, n, k),
            device=self.device,
            dtype=self.torch.bfloat16,
            generator=self._generator(12),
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
            raise RuntimeError("W2-combine task requires packed int32 UE8M0 scales")
        return {
            "activation_fp8": activation_fp8,
            "activation_scale": activation_scale,
            "weight_fp8": weight_fp8,
            "weight_scale": weight_scale,
            "out": self.torch.empty(
                (experts, slab, n), device=self.device, dtype=self.torch.bfloat16
            ),
            # DeepEP 1.2.1 validates x.is_contiguous() before branching on
            # zero_copy, even though the registered buffer it exposes has a
            # padded leading dimension.  Keep an independent NaN placeholder
            # for that metadata-only argument.  If DeepEP reads or copies it,
            # correctness must fail instead of inheriting reference W2 data.
            "zero_copy_placeholder": self.torch.full(
                (experts, slab, n),
                float("nan"),
                device=self.device,
                dtype=self.torch.bfloat16,
            ),
            "masked_m": masked_m,
            "expected_m": p["expected_m"],
            "topk_idx": topk_idx,
            "topk_weights": topk_weights,
            "handle": dispatched.state["handle"],
        }

    def _build_dsa_trtllm(self) -> dict[str, Any]:
        p = self.workload.params
        batch, heads, head_dim = p["batch"], p["heads"], p["head_dim"]
        context, topk, page = p["context"], p["sparse_topk"], p["page_size"]
        context_lengths = list(p.get("context_lengths") or [context] * batch)
        if len(context_lengths) != batch:
            raise RuntimeError(
                f"resolved context vector has {len(context_lengths)} rows for batch={batch}"
            )
        rounded_lengths = [((length + page - 1) // page) * page
                           for length in context_lengths]
        num_pages = sum(rounded_lengths) // page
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
        base = 0
        for batch_idx in range(batch):
            effective = min(context_lengths[batch_idx], topk)
            # The production indexer may select tokens anywhere in the logical
            # sequence.  Cover the full allocation deterministically instead of
            # always reading the first top-k rows (which would make long contexts
            # indistinguishable at the sparse-attention leaf).
            logical_indices = (
                self.torch.arange(effective, dtype=self.torch.int64, device=self.device)
                * context_lengths[batch_idx]
                // effective
            ).to(self.torch.int32)
            block_tables[batch_idx, 0, :effective] = base + logical_indices
            base += rounded_lengths[batch_idx]
        return {
            "query": query,
            "kv_cache": kv_cache,
            "workspace": self.torch.zeros(
                256 * 1024 * 1024, dtype=self.torch.uint8, device=self.device
            ),
            "block_tables": block_tables,
            "seq_lens": self.torch.tensor(
                context_lengths, dtype=self.torch.int32, device=self.device
            ),
            "max_seq_len": max(context_lengths),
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
        deepep_config_path = os.environ.get("SGLANG_DEEPEP_CONFIG", "").strip()
        if deepep_config_path:
            config_path = Path(deepep_config_path).expanduser().resolve()
            if not config_path.is_file():
                raise RuntimeError(f"DeepEP config does not exist: {config_path}")
            from sglang.srt.runtime_context import get_flags

            get_flags().moe.deepep_config = str(config_path)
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
                inputs["out"][expert, :count]
                for expert, count in enumerate(inputs["masked_m_counts"])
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
        if family == "moe_w2_deepep_ll_combine":
            return self.run_moe_w2_deepep_ll_combine(inputs, zero_copy=False)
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
                combine_wait_recv_cost_stats=self._deepep_wait_recv_cost_stats,
            )
            event.current_stream_wait()
            return TaskResult(combined)
        raise NotImplementedError(family)

    def run_moe_w2_deepep_ll_combine(
        self, inputs: dict[str, Any], *, zero_copy: bool
    ) -> TaskResult:
        """Run W2 plus DeepEP combine, optionally sharing the registered output."""

        from sglang.srt.layers.deep_gemm_wrapper.entrypoint import (
            grouped_gemm_nt_f8f8bf16_masked,
        )

        if zero_copy:
            out = self.deep_ep_buffer.get_next_low_latency_combine_buffer(
                inputs["handle"]
            )
            expected = inputs["out"]
            row_stride = int(out.stride(-2)) if out.ndim >= 2 else -1
            group_stride = int(out.stride(0)) if out.ndim == 3 else -1
            if (
                out.shape != expected.shape
                or out.dtype != expected.dtype
                or out.ndim != 3
                or int(out.stride(-1)) != 1
                or row_stride < int(out.shape[-1])
                or group_stride != int(out.shape[-2]) * row_stride
            ):
                raise RuntimeError(
                    "DeepEP registered combine buffer does not match W2 output ABI: "
                    f"shape={tuple(out.shape)} dtype={out.dtype} stride={out.stride()}"
                )
        else:
            out = inputs["out"]

        if zero_copy:
            deep_gemm = self._load_padded_output_deep_gemm()
            deep_gemm.m_grouped_fp8_fp4_gemm_nt_masked(
                inputs["activation_fp8"],
                inputs["activation_scale"],
                inputs["weight_fp8"],
                inputs["weight_scale"],
                out,
                inputs["masked_m"],
                inputs["expected_m"],
                None,
                None,
                None,
                "nk",
                False,
            )
        else:
            grouped_gemm_nt_f8f8bf16_masked(
                (inputs["activation_fp8"], inputs["activation_scale"]),
                (inputs["weight_fp8"], inputs["weight_scale"]),
                out,
                inputs["masked_m"],
                inputs["expected_m"],
            )
        combined, event, _ = self.deep_ep_buffer.low_latency_combine(
            # In zero-copy mode the registered buffer is the data source; x is
            # retained only to satisfy DeepEP 1.2.1's unconditional contiguous
            # shape/dtype validation.  The NaN placeholder makes this
            # assumption fail closed if the implementation ever consumes x.
            x=inputs["zero_copy_placeholder"] if zero_copy else out,
            topk_idx=inputs["topk_idx"],
            topk_weights=inputs["topk_weights"],
            handle=inputs["handle"],
            zero_copy=zero_copy,
            async_finish=True,
            return_recv_hook=False,
            combine_wait_recv_cost_stats=self._deepep_wait_recv_cost_stats,
        )
        event.current_stream_wait()
        return TaskResult(combined)

    def _load_padded_output_deep_gemm(self) -> Any:
        """Load the explicitly supplied stride-aware DeepGEMM experiment."""

        cached = getattr(self, "_padded_output_deep_gemm", None)
        if cached is not None:
            return cached

        so_raw = os.environ.get("KERNEL_HARNESS_PADDED_DEEP_GEMM_SO", "").strip()
        package_raw = os.environ.get(
            "KERNEL_HARNESS_PADDED_DEEP_GEMM_PACKAGE", ""
        ).strip()
        if not so_raw or not package_raw:
            raise RuntimeError(
                "zero-copy W2 requires KERNEL_HARNESS_PADDED_DEEP_GEMM_SO and "
                "KERNEL_HARNESS_PADDED_DEEP_GEMM_PACKAGE"
            )
        so_path = Path(so_raw).expanduser().resolve()
        package_path = Path(package_raw).expanduser().resolve()
        if not so_path.is_file() or not package_path.is_dir():
            raise RuntimeError(
                "stride-aware DeepGEMM artifact is missing: "
                f"so={so_path} package={package_path}"
            )

        import tvm_ffi

        module = tvm_ffi.load_module(str(so_path))
        module.init(str(package_path), os.environ.get("CUDA_HOME", "/usr/local/cuda"))
        self._padded_output_deep_gemm = module
        return module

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
            dispatch_wait_recv_cost_stats=self._deepep_wait_recv_cost_stats,
            use_fp8=True,
            async_finish=True,
            return_recv_hook=False,
            round_scale=True,
            use_ue8m0=True,
        )
        event.current_stream_wait()
        values = recv_x[0] if isinstance(recv_x, tuple) else recv_x
        scales = recv_x[1] if isinstance(recv_x, tuple) else None
        # Keep this observation path CUDA-graph safe: recv_count.tolist() would
        # introduce a device-to-host copy during capture.  The fixed prefix is
        # a tight upper bound for any one local expert because every rank owns
        # only local_tokens input rows.  Correctness masks it by recv_count
        # outside capture, while timing pays only for view construction.
        max_observed_tokens = min(
            int(values.shape[1]),
            self.workload.params["local_tokens"] * self.world_size,
        )
        observed_values = values[:, :max_observed_tokens]
        observed_scales = (
            scales[:, :max_observed_tokens] if scales is not None else None
        )
        observed = (observed_values, observed_scales, recv_count)
        return TaskResult(observed, {"handle": handle, "recv_x": recv_x})

    def profile_deepep_wait_recv(
        self, *, warmup: int, repeat: int, seed_offset: int
    ) -> dict[str, Any]:
        """Collect DeepEP's cumulative wait matrix after formal timing.

        The stats tensor is never attached during a formal timing lane.  A fresh
        input/handle is built here, instrumented warmups are discarded, and the
        cumulative counter is then reset immediately before the measured calls.
        """

        if self.workload.family not in {"deepep_ll_dispatch", "deepep_ll_combine"}:
            raise RuntimeError(
                "--deepep-wait-stats supports low-latency DeepEP dispatch/combine only"
            )
        if not self.workload.distributed:
            raise RuntimeError("DeepEP wait-recv statistics require distributed ranks")

        diagnostic_inputs = self.build_inputs(seed_offset=seed_offset)
        route_assignments, unique_token_routes = self._deepep_route_matrices(
            diagnostic_inputs
        )
        # DeepEP 1.2.1 documents a global [num_ranks, num_ranks] tensor, while
        # the installed vendor C++ ABI requires one contiguous [num_ranks]
        # vector per process. Gather those local vectors into the documented
        # global matrix only after collection.
        stats = self.torch.zeros(
            self.world_size,
            device=self.device,
            dtype=self.torch.int64,
        )
        self._deepep_wait_recv_cost_stats = stats
        try:
            for _ in range(max(2, warmup)):
                self.prepare_inputs(diagnostic_inputs)
                self.barrier()
                self.reference(diagnostic_inputs)
                self.torch.cuda.synchronize(self.device)
            stats.zero_()
            self.torch.cuda.synchronize(self.device)
            self.barrier()
            for _ in range(repeat):
                self.prepare_inputs(diagnostic_inputs)
                self.barrier()
                self.reference(diagnostic_inputs)
                self.torch.cuda.synchronize(self.device)
        finally:
            self._deepep_wait_recv_cost_stats = None

        flattened = stats.contiguous().view(-1)
        gathered = self.torch.empty(
            self.world_size * flattened.numel(),
            device=self.device,
            dtype=self.torch.int64,
        )
        self.torch.distributed.all_gather_into_tensor(
            gathered, flattened, group=self.device_group
        )
        matrix = gathered.view(self.world_size, self.world_size).cpu().tolist()
        return _summarize_deepep_wait_recv_matrix(
            matrix,
            repeat,
            route_assignment_matrix=route_assignments,
            unique_token_route_matrix=unique_token_routes,
        )

    def _deepep_route_matrices(
        self, inputs: dict[str, Any]
    ) -> tuple[list[list[int]], list[list[int]]]:
        """Gather fixed per-call routing load for wait-counter normalization."""

        topk_idx = inputs["topk_idx"]
        experts_per_rank = self.workload.params["experts"] // self.world_size
        destination = self.torch.div(
            topk_idx, experts_per_rank, rounding_mode="floor"
        )
        valid = topk_idx.ge(0)
        assignment_counts = self.torch.bincount(
            destination[valid], minlength=self.world_size
        ).to(self.torch.int64)
        unique_counts = self.torch.stack(
            [
                destination.eq(rank).any(dim=-1).sum()
                for rank in range(self.world_size)
            ]
        ).to(self.torch.int64)
        local = self.torch.stack((assignment_counts, unique_counts)).view(-1)
        gathered = self.torch.empty(
            self.world_size * local.numel(),
            device=self.device,
            dtype=self.torch.int64,
        )
        self.torch.distributed.all_gather_into_tensor(
            gathered, local, group=self.device_group
        )
        routed = gathered.view(self.world_size, 2, self.world_size).cpu().tolist()
        return (
            [rank_matrices[0] for rank_matrices in routed],
            [rank_matrices[1] for rank_matrices in routed],
        )

    def barrier(self) -> None:
        if self.workload.distributed:
            self.torch.distributed.barrier(group=self.device_group)

    def rank_latencies(self, latency_ms: float) -> tuple[float, list[float]]:
        """Return the serving-critical maximum and retain every rank sample."""

        if not self.workload.distributed:
            return latency_ms, [latency_ms]
        value = self.torch.tensor([latency_ms], device=self.device, dtype=self.torch.float64)
        gathered = self.torch.empty(
            self.world_size, device=self.device, dtype=self.torch.float64
        )
        self.torch.distributed.all_gather_into_tensor(
            gathered, value, group=self.device_group
        )
        per_rank = [float(item) for item in gathered.cpu().tolist()]
        return max(per_rank), per_rank

    def gather_objects(self, value: Any) -> list[Any]:
        """Gather diagnostic/control-plane objects in logical-rank order."""

        if not self.workload.distributed:
            return [value]
        gathered: list[Any] = [None for _ in range(self.world_size)]
        self.torch.distributed.all_gather_object(
            gathered, value, group=self.device_group
        )
        return gathered

    def rank_device_map(self) -> list[dict[str, Any]]:
        """Record the logical-rank to physical-device identity outside timing."""

        properties = self.torch.cuda.get_device_properties(self.device)
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        visible_tokens = [item.strip() for item in visible.split(",") if item.strip()]
        local = {
            "rank": self.rank,
            "local_rank": self.local_rank,
            "cuda_visible_devices": visible or None,
            "visible_device_token": (
                visible_tokens[self.local_rank]
                if self.local_rank < len(visible_tokens)
                else None
            ),
            "name": properties.name,
            "uuid": str(getattr(properties, "uuid", "")) or None,
            "pci_domain_id": int(getattr(properties, "pci_domain_id", -1)),
            "pci_bus_id": int(getattr(properties, "pci_bus_id", -1)),
            "pci_device_id": int(getattr(properties, "pci_device_id", -1)),
        }
        return self.gather_objects(local)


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


def _masked_swiglu_observable(value: Any, inputs: dict[str, Any]):
    """Return only consumer-visible rows while validating the full raw ABI."""
    import torch

    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise AssertionError(
            "MoE SwiGLU candidate must return (down_input_fp8, packed_ue8m0_scale)"
        )
    values, scales = value
    if not torch.is_tensor(values) or not torch.is_tensor(scales):
        raise AssertionError("both MoE SwiGLU outputs must be tensors")
    experts, slab, gate_up = inputs["gateup_output"].shape
    hidden = gate_up // 2
    packed_groups = hidden // inputs["group_size"] // 4
    if tuple(values.shape) != (experts, slab, hidden):
        raise AssertionError(
            f"down_input shape {tuple(values.shape)} != {(experts, slab, hidden)}"
        )
    if values.dtype != torch.float8_e4m3fn:
        raise AssertionError(f"down_input dtype {values.dtype} != float8_e4m3fn")
    if tuple(scales.shape) != (experts, slab, packed_groups):
        raise AssertionError(
            "packed scale shape "
            f"{tuple(scales.shape)} != {(experts, slab, packed_groups)}"
        )
    if scales.dtype != torch.int32:
        raise AssertionError(f"packed scale dtype {scales.dtype} != int32")
    counts = inputs["masked_m_counts"]
    return (
        [values[expert, :count] for expert, count in enumerate(counts)],
        [scales[expert, :count] for expert, count in enumerate(counts)],
    )


def _masked_deepep_dispatch_observable(value: Any):
    """Canonicalize unordered valid DeepEP rows outside the timed call."""
    import torch

    if not isinstance(value, (tuple, list)) or len(value) != 3:
        raise AssertionError(
            "DeepEP dispatch must return (received values, scales, counts)"
        )
    values, scales, counts = value
    if not torch.is_tensor(values) or not torch.is_tensor(counts):
        raise AssertionError("DeepEP dispatch values/counts must be tensors")
    if scales is not None and not torch.is_tensor(scales):
        raise AssertionError("DeepEP dispatch scales must be a tensor or None")
    if counts.ndim != 1 or values.shape[0] != counts.numel():
        raise AssertionError(
            "DeepEP dispatch expert dimension does not match received counts"
        )
    count_values = tuple(int(count) for count in counts.cpu().tolist())
    if any(count < 0 or count > values.shape[1] for count in count_values):
        raise AssertionError(
            "DeepEP dispatch received count exceeds the graph-safe observed prefix"
        )

    # Low-latency receives may legally complete in a different row order on
    # successive launches.  Compare an exact multiset of quantized value/scale
    # bytes per expert; positional allclose would reject a correct dispatch.
    expert_rows: list[list[tuple[bytes, bytes]]] = []
    for expert, count in enumerate(count_values):
        rows = []
        for row in range(count):
            value_bytes = (
                values[expert, row]
                .detach()
                .contiguous()
                .view(torch.uint8)
                .cpu()
                .numpy()
                .tobytes()
            )
            scale_bytes = (
                scales[expert, row]
                .detach()
                .contiguous()
                .view(torch.uint8)
                .cpu()
                .numpy()
                .tobytes()
                if scales is not None
                else b""
            )
            rows.append((value_bytes, scale_bytes))
        expert_rows.append(sorted(rows))
    return {
        "counts": counts,
        "value_dtype": str(values.dtype),
        "value_tail_shape": tuple(values.shape[2:]),
        "scale_dtype": str(scales.dtype) if scales is not None else None,
        "scale_tail_shape": tuple(scales.shape[2:]) if scales is not None else None,
        "expert_row_multisets": expert_rows,
    }


def _compare(
    reference: TaskResult,
    candidate: TaskResult,
    runtime: Runtime,
    inputs: dict[str, Any],
) -> None:
    import torch

    reference_value = reference.observed
    candidate_value = candidate.observed
    if runtime.workload.family == "moe_swiglu_quant":
        reference_value = _masked_swiglu_observable(reference_value, inputs)
        candidate_value = _masked_swiglu_observable(candidate_value, inputs)
    elif runtime.workload.family == "deepep_ll_dispatch":
        reference_value = _masked_deepep_dispatch_observable(reference_value)
        candidate_value = _masked_deepep_dispatch_observable(candidate_value)
    ref_items = list(_iter_pairs(reference_value))
    cand_items = list(_iter_pairs(candidate_value))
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


def _measure(
    runtime: Runtime,
    inputs: dict[str, Any],
    fn: Callable[[], TaskResult],
    warmup: int,
    repeat: int,
) -> tuple[list[float], list[list[float]]]:
    torch = runtime.torch
    for _ in range(warmup):
        runtime.prepare_inputs(inputs)
        runtime.barrier()
        fn()
        torch.cuda.synchronize(runtime.device)
    values: list[float] = []
    rank_samples: list[list[float]] = []
    # The campaign repeatedly observed the first recorded event sample at 3--5x
    # steady state even after warmup. Keep it out of the estimator.
    runtime.prepare_inputs(inputs)
    runtime.barrier()
    fn()
    torch.cuda.synchronize(runtime.device)
    for _ in range(repeat):
        runtime.prepare_inputs(inputs)
        runtime.barrier()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        rank_max, per_rank = runtime.rank_latencies(float(start.elapsed_time(end)))
        values.append(rank_max)
        rank_samples.append(per_rank)
    return values, rank_samples


def _measure_paired(
    runtime: Runtime,
    inputs: dict[str, Any],
    reference_fn: Callable[[], TaskResult],
    candidate_fn: Callable[[], TaskResult],
    warmup: int,
    repeat: int,
) -> tuple[list[float], list[float], list[list[float]], list[list[float]]]:
    """Interleave A/B samples to reduce clock, cache, and temperature drift."""
    torch = runtime.torch

    def one(fn: Callable[[], TaskResult]) -> tuple[float, list[float]]:
        runtime.prepare_inputs(inputs)
        runtime.barrier()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        return runtime.rank_latencies(float(start.elapsed_time(end)))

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
    reference_rank_samples: list[list[float]] = []
    candidate_rank_samples: list[list[float]] = []
    # Unrecorded first pair: discard the repeatable first-sample spike without
    # changing the requested count or unbalancing the retained R/C,C/R order.
    one(reference_fn)
    one(candidate_fn)
    for index in range(repeat):
        if index % 2 == 0:
            reference_max, reference_ranks = one(reference_fn)
            candidate_max, candidate_ranks = one(candidate_fn)
        else:
            candidate_max, candidate_ranks = one(candidate_fn)
            reference_max, reference_ranks = one(reference_fn)
        reference_values.append(reference_max)
        candidate_values.append(candidate_max)
        reference_rank_samples.append(reference_ranks)
        candidate_rank_samples.append(candidate_ranks)
    return (
        reference_values,
        candidate_values,
        reference_rank_samples,
        candidate_rank_samples,
    )


def _summary(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)
    p95_index = min(len(ordered) - 1, max(0, int(0.95 * len(ordered)) - 1))
    return {
        "median_ms": statistics.median(values),
        "min_ms": min(values),
        "p95_ms": ordered[p95_index],
        "max_ms": max(values),
    }


def _rank_sample_summary(samples: list[list[float]]) -> dict[str, Any]:
    """Summarize local CUDA-event duration imbalance without calling it start skew."""

    if not samples:
        return {}
    rank_count = len(samples[0])
    if rank_count == 0 or any(len(sample) != rank_count for sample in samples):
        raise RuntimeError("rank latency samples have inconsistent widths")
    per_rank_medians = [
        statistics.median(sample[rank] for sample in samples)
        for rank in range(rank_count)
    ]
    spreads = [max(sample) - min(sample) for sample in samples]
    mean_median = statistics.fmean(per_rank_medians)
    slowest_rank = max(range(rank_count), key=per_rank_medians.__getitem__)
    fastest_rank = min(range(rank_count), key=per_rank_medians.__getitem__)
    return {
        "sample_count": len(samples),
        "rank_count": rank_count,
        "per_rank_median_ms": per_rank_medians,
        "rank_median_cv": (
            statistics.pstdev(per_rank_medians) / mean_median
            if mean_median > 0 and rank_count > 1
            else 0.0
        ),
        "slowest_rank": slowest_rank,
        "fastest_rank": fastest_rank,
        "max_over_min_rank_median": (
            per_rank_medians[slowest_rank] / per_rank_medians[fastest_rank]
            if per_rank_medians[fastest_rank] > 0
            else None
        ),
        "median_within_sample_spread_ms": statistics.median(spreads),
        "max_within_sample_spread_ms": max(spreads),
        "interpretation": (
            "local CUDA-event durations only; cross-rank launch/start skew requires "
            "a shared-clock profiler trace"
        ),
    }


def _summarize_deepep_wait_recv_matrix(
    matrix: list[list[int]],
    call_count: int,
    *,
    route_assignment_matrix: Optional[list[list[int]]] = None,
    unique_token_route_matrix: Optional[list[list[int]]] = None,
) -> dict[str, Any]:
    """Preserve raw DeepEP counters and surface the hottest matrix cells."""

    if call_count < 1:
        raise ValueError("DeepEP wait-recv call count must be positive")
    rank_count = len(matrix)
    if rank_count == 0:
        raise ValueError("DeepEP wait-recv matrix must not be empty")
    if any(len(row) != rank_count for row in matrix):
        raise ValueError("DeepEP wait-recv matrix must be square")

    cells = []
    row_sums = [0 for _ in range(rank_count)]
    column_sums = [0 for _ in range(rank_count)]
    for row in range(rank_count):
        for column in range(rank_count):
            value = int(matrix[row][column])
            if value < 0:
                raise ValueError("DeepEP cumulative wait counters must be non-negative")
            row_sums[row] += value
            column_sums[column] += value
            if value:
                cells.append(
                    {
                        "row": row,
                        "column": column,
                        "value": value,
                        "value_per_call": value / call_count,
                    }
                )
    cells.sort(key=lambda item: item["value"], reverse=True)
    summary = {
        "status": "DIAGNOSTIC_ONLY_NOT_IN_TIMED_LANE",
        "call_count": call_count,
        "dtype": "int64",
        "global_matrix_shape": [rank_count, rank_count],
        "vendor_storage_shape_per_rank": [rank_count],
        "counter_unit": (
            "raw cumulative DeepEP API unit; the installed Python API does not "
            "specify a conversion to time"
        ),
        "matrix_axes": (
            "rows are process ranks gathered by the harness; columns preserve "
            "the vendor vector index, whose communication direction is not "
            "named by the installed Python API"
        ),
        "row_sums": row_sums,
        "column_sums": column_sums,
        "matrix": matrix,
        "nonzero_cell_count": len(cells),
        "hottest_cells": cells[:16],
    }
    if route_assignment_matrix is not None or unique_token_route_matrix is not None:
        if route_assignment_matrix is None or unique_token_route_matrix is None:
            raise ValueError("both DeepEP routing matrices must be supplied together")
        if any(
            len(route_matrix) != rank_count
            or any(len(row) != rank_count for row in route_matrix)
            for route_matrix in (route_assignment_matrix, unique_token_route_matrix)
        ):
            raise ValueError("DeepEP routing matrices must match the wait matrix")
        assignment_columns = [
            sum(int(route_assignment_matrix[row][column]) for row in range(rank_count))
            for column in range(rank_count)
        ]
        unique_columns = [
            sum(int(unique_token_route_matrix[row][column]) for row in range(rank_count))
            for column in range(rank_count)
        ]
        summary["routing_load_per_call"] = {
            "expert_assignment_matrix": route_assignment_matrix,
            "expert_assignment_column_sums": assignment_columns,
            "unique_token_route_matrix": unique_token_route_matrix,
            "unique_token_route_column_sums": unique_columns,
            "wait_counter_per_expert_assignment_by_column": [
                (
                    column_sums[column] / call_count / assignment_columns[column]
                    if assignment_columns[column]
                    else None
                )
                for column in range(rank_count)
            ],
            "wait_counter_per_unique_token_route_by_column": [
                (
                    column_sums[column] / call_count / unique_columns[column]
                    if unique_columns[column]
                    else None
                )
                for column in range(rank_count)
            ],
        }
    return summary


def _capture_graph(
    runtime: Runtime,
    inputs: dict[str, Any],
    fn: Callable[[], TaskResult],
    warmup: int,
) -> Callable[[], TaskResult]:
    """Capture the exact callable once and return a static-input replay callable.

    Capture failure is deliberately fatal for the graph lane. Falling back to an
    eager number would erase the production boundary this lane exists to test.
    """
    torch = runtime.torch
    for _ in range(max(3, warmup)):
        runtime.prepare_inputs(inputs)
        runtime.barrier()
        fn()
        torch.cuda.synchronize(runtime.device)
    runtime.prepare_inputs(inputs)
    runtime.barrier()
    torch.cuda.synchronize(runtime.device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_result = fn()
    torch.cuda.synchronize(runtime.device)

    def replay() -> TaskResult:
        graph.replay()
        return static_result

    # The closure owns graph/static_result for the entire timing lane.
    return replay


def _timing_pairs(reference_values: list[float], candidate_values: list[float]) -> list[dict]:
    return [
        {
            "pair": index,
            "order": ("reference,candidate" if index % 2 == 0
                      else "candidate,reference"),
            "reference_ms": ref_ms,
            "candidate_ms": cand_ms,
            "speedup": ref_ms / cand_ms,
        }
        for index, (ref_ms, cand_ms) in enumerate(zip(reference_values, candidate_values))
    ]


def _measure_lane(
    runtime: Runtime,
    inputs: dict[str, Any],
    reference_fn: Callable[[], TaskResult],
    candidate_fn: Optional[Callable[[], TaskResult]],
    *,
    warmup: int,
    repeat: int,
) -> dict[str, Any]:
    telemetry_before = (
        result_store.capture_gpu_telemetry() if runtime.rank == 0 else None)
    if candidate_fn is None:
        reference_values, reference_rank_samples = _measure(
            runtime, inputs, reference_fn, warmup=warmup, repeat=repeat)
        telemetry_after = (
            result_store.capture_gpu_telemetry() if runtime.rank == 0 else None)
        return {
            "reference": _summary(reference_values),
            "reference_samples_ms": reference_values,
            "reference_rank_samples_ms": reference_rank_samples,
            "reference_rank_duration_summary": _rank_sample_summary(
                reference_rank_samples
            ),
            "candidate": None,
            "timing_attempts": 1,
            "gpu_telemetry_before": telemetry_before,
            "gpu_telemetry_after": telemetry_after,
        }

    attempts = []
    effective_repeat = repeat
    while True:
        (
            reference_values,
            candidate_values,
            reference_rank_samples,
            candidate_rank_samples,
        ) = _measure_paired(
            runtime,
            inputs,
            reference_fn,
            candidate_fn,
            warmup=warmup,
            repeat=effective_repeat,
        )
        paired = paired_stats.summarize_pairs(candidate_values, reference_values)
        attempts.append({
            "repeat": effective_repeat,
            "timing_spread": paired["timing_spread"],
            "timing_unstable": paired["timing_unstable"],
            "pairs": _timing_pairs(reference_values, candidate_values),
            "reference_rank_samples_ms": reference_rank_samples,
            "candidate_rank_samples_ms": candidate_rank_samples,
        })
        if paired["timing_unstable"] and len(attempts) == 1:
            effective_repeat = repeat * 3
            continue
        break

    telemetry_after = (
        result_store.capture_gpu_telemetry() if runtime.rank == 0 else None)
    candidate_summary = _summary(candidate_values)
    candidate_summary.update({
        "speedup": paired["speedup_median"],
        "paired_p10_speedup": paired["speedup_conservative"],
        "paired_p90_speedup": paired["speedup_optimistic"],
        "legacy_unpaired_speedup": paired["speedup_unpaired_median"],
        "timing_spread": paired["timing_spread"],
        "timing_unstable": paired["timing_unstable"],
        "effective_repeat": effective_repeat,
        "passes_3pct_paired_gate": (
            not paired["timing_unstable"] and
            paired["speedup_conservative"] >= 1.03
        ),
    })
    return {
        "reference": _summary(reference_values),
        "reference_rank_duration_summary": _rank_sample_summary(
            reference_rank_samples
        ),
        "candidate": candidate_summary,
        "candidate_rank_duration_summary": _rank_sample_summary(
            candidate_rank_samples
        ),
        "timing_pairs": _timing_pairs(reference_values, candidate_values),
        "timing_attempts": attempts,
        "gpu_telemetry_before": telemetry_before,
        "gpu_telemetry_after": telemetry_after,
    }


def _parse_context_vector(value: str) -> list[int]:
    try:
        parsed = [int(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "KV contexts must be comma-separated integers"
        ) from exc
    if not parsed or any(item <= 0 for item in parsed):
        raise argparse.ArgumentTypeError("KV contexts must be positive integers")
    return parsed


def _resolve_workload(name: str, args: argparse.Namespace) -> Workload:
    workload = get_workload(name)
    scalar = getattr(args, "kv_context", None)
    vector = getattr(args, "kv_contexts", None)
    if scalar is not None:
        return with_kv_contexts(workload, [scalar])
    if vector is not None:
        return with_kv_contexts(workload, vector)
    return workload


def _terminal_verdict(
    *,
    wait_recv_error: Optional[str],
    candidate_present: bool,
    pre_correct: bool,
    post_correct: bool,
    protocol_probe_reasons: list[str],
    lane_errors: dict[str, str],
    unstable_modes: list[str],
    leaf_gate_ok: bool,
) -> tuple[int, str]:
    """Resolve a run status without allowing reference failures to pass."""
    if wait_recv_error is not None:
        return 1, "DIAGNOSTIC_FAILED"
    if lane_errors:
        return 1, "EXECUTION_MODE_UNAVAILABLE"
    if not candidate_present:
        return 0, "REFERENCE_MEASUREMENT"
    if not pre_correct or not post_correct:
        return 2, "INCORRECT"
    if protocol_probe_reasons:
        return 1, "PROBE_ONLY_NO_VERDICT"
    if unstable_modes:
        return 1, "UNSTABLE_NO_VERDICT"
    if leaf_gate_ok:
        return 0, "EAGER_GRAPH_LEAF_WIN"
    return 1, "NO_LEAF_WIN_WITH_EVIDENCE"


def _consensus_stage_error(
    runtime: Runtime, stage: str, local_error: Optional[str]
) -> Optional[str]:
    """Make a distributed validation failure visible and identical on all ranks."""

    outcomes = runtime.gather_objects({"rank": runtime.rank, "error": local_error})
    errors = [
        f"rank{outcome['rank']}={outcome['error']}"
        for outcome in outcomes
        if outcome["error"] is not None
    ]
    return f"{stage}: {'; '.join(errors)}" if errors else None


def run_task(args: argparse.Namespace) -> int:
    workload = _resolve_workload(args.task, args)
    candidate_module = _load_candidate(args.candidate)
    runtime = Runtime(workload)
    try:
        inputs = runtime.build_inputs(seed_offset=0)
        runtime.prepare_inputs(inputs)
        runtime.barrier()
        reference_once = runtime.reference(inputs)
        runtime.torch.cuda.synchronize(runtime.device)
        reference_snapshot = TaskResult(_clone_observed(reference_once.observed))

        pre_correct = True
        correctness_error = None
        if candidate_module is not None:
            local_pre_error = None
            try:
                runtime.prepare_inputs(inputs)
                candidate_once = _candidate_result(candidate_module, inputs, runtime)
                runtime.torch.cuda.synchronize(runtime.device)
                _compare(reference_snapshot, candidate_once, runtime, inputs)
            except Exception as exc:
                local_pre_error = f"{type(exc).__name__}: {exc}"[:500]
            correctness_error = _consensus_stage_error(
                runtime, "pre-timing correctness", local_pre_error
            )
            pre_correct = correctness_error is None

        modes = (["eager", "graph"] if args.execution_mode == "both"
                 else [args.execution_mode])
        lanes: dict[str, Any] = {}
        graph_reference_pre_checked = False
        graph_reference_post_checked = False
        graph_output_checked = False
        graph_post_checked = False
        if pre_correct:
            eager_reference = lambda: runtime.reference(inputs)  # noqa: E731
            eager_candidate = (
                (lambda: _candidate_result(candidate_module, inputs, runtime))
                if candidate_module is not None else None)
            for mode in modes:
                try:
                    if mode == "graph":
                        reference_fn = _capture_graph(
                            runtime, inputs, eager_reference, args.warmup)
                        runtime.prepare_inputs(inputs)
                        runtime.barrier()
                        graph_reference_once = reference_fn()
                        runtime.torch.cuda.synchronize(runtime.device)
                        local_graph_reference_error = None
                        try:
                            _compare(
                                reference_snapshot,
                                graph_reference_once,
                                runtime,
                                inputs,
                            )
                        except Exception as exc:
                            local_graph_reference_error = (
                                f"{type(exc).__name__}: {exc}"[:500]
                            )
                        graph_reference_error = _consensus_stage_error(
                            runtime,
                            "graph reference pre-timing correctness",
                            local_graph_reference_error,
                        )
                        if graph_reference_error is not None:
                            raise AssertionError(graph_reference_error)
                        graph_reference_pre_checked = True
                        graph_reference_snapshot = TaskResult(
                            _clone_observed(graph_reference_once.observed))
                        candidate_fn = (
                            _capture_graph(runtime, inputs, eager_candidate, args.warmup)
                            if eager_candidate is not None else None)
                        if candidate_fn is not None:
                            runtime.prepare_inputs(inputs)
                            runtime.barrier()
                            graph_candidate_once = candidate_fn()
                            runtime.torch.cuda.synchronize(runtime.device)
                            local_graph_candidate_error = None
                            try:
                                _compare(
                                    graph_reference_snapshot,
                                    graph_candidate_once,
                                    runtime,
                                    inputs,
                                )
                            except Exception as exc:
                                local_graph_candidate_error = (
                                    f"{type(exc).__name__}: {exc}"[:500]
                                )
                            graph_candidate_error = _consensus_stage_error(
                                runtime,
                                "graph candidate pre-timing correctness",
                                local_graph_candidate_error,
                            )
                            if graph_candidate_error is not None:
                                raise AssertionError(graph_candidate_error)
                            graph_output_checked = True
                    else:
                        reference_fn, candidate_fn = eager_reference, eager_candidate
                    lane = _measure_lane(
                        runtime, inputs, reference_fn, candidate_fn,
                        warmup=args.warmup, repeat=args.repeat)
                    if mode == "graph":
                        runtime.prepare_inputs(inputs)
                        runtime.barrier()
                        graph_reference_after = reference_fn()
                        runtime.torch.cuda.synchronize(runtime.device)
                        local_graph_post_error = None
                        try:
                            _compare(
                                reference_snapshot,
                                graph_reference_after,
                                runtime,
                                inputs,
                            )
                        except Exception as exc:
                            local_graph_post_error = (
                                f"{type(exc).__name__}: {exc}"[:500]
                            )
                        graph_post_error = _consensus_stage_error(
                            runtime,
                            "graph reference post-timing correctness",
                            local_graph_post_error,
                        )
                        if graph_post_error is not None:
                            raise AssertionError(graph_post_error)
                        graph_reference_post_checked = True
                    if lane.get("candidate") is not None:
                        lane["candidate"]["path"] = str(
                            Path(args.candidate).expanduser().resolve())
                    lanes[mode] = lane
                except Exception as exc:
                    lanes[mode] = {
                        "error": f"{type(exc).__name__}: {exc}"[:500],
                        "reference": None,
                        "candidate": None,
                    }

        post_seed_offset = 0x5EED
        post_correct = pre_correct
        post_seed_checked = False
        post_error = None
        if candidate_module is not None and pre_correct:
            try:
                post_inputs = runtime.build_inputs(seed_offset=post_seed_offset)
                runtime.prepare_inputs(post_inputs)
                runtime.barrier()
                post_reference = runtime.reference(post_inputs)
                runtime.torch.cuda.synchronize(runtime.device)
                post_snapshot = TaskResult(_clone_observed(post_reference.observed))
                runtime.prepare_inputs(post_inputs)
                post_candidate = _candidate_result(candidate_module, post_inputs, runtime)
                runtime.torch.cuda.synchronize(runtime.device)
                _compare(post_snapshot, post_candidate, runtime, post_inputs)
                if "graph" in modes:
                    post_reference_call = lambda: runtime.reference(post_inputs)  # noqa: E731
                    post_candidate_call = lambda: _candidate_result(  # noqa: E731
                        candidate_module, post_inputs, runtime)
                    post_graph_reference = _capture_graph(
                        runtime, post_inputs, post_reference_call, args.warmup)
                    runtime.prepare_inputs(post_inputs)
                    runtime.barrier()
                    graph_post_reference_once = post_graph_reference()
                    runtime.torch.cuda.synchronize(runtime.device)
                    graph_post_snapshot = TaskResult(
                        _clone_observed(graph_post_reference_once.observed))
                    post_graph_candidate = _capture_graph(
                        runtime, post_inputs, post_candidate_call, args.warmup)
                    runtime.prepare_inputs(post_inputs)
                    runtime.barrier()
                    graph_post_candidate_once = post_graph_candidate()
                    runtime.torch.cuda.synchronize(runtime.device)
                    _compare(
                        graph_post_snapshot,
                        graph_post_candidate_once,
                        runtime,
                        post_inputs,
                    )
                    graph_post_checked = True
                post_seed_checked = True
            except Exception as exc:
                post_correct = False
                post_error = f"{type(exc).__name__}: {exc}"[:500]

        wait_recv_diagnostic = None
        wait_recv_error = None
        if args.deepep_wait_stats:
            try:
                wait_recv_diagnostic = runtime.profile_deepep_wait_recv(
                    warmup=args.warmup,
                    repeat=args.repeat,
                    seed_offset=0xD33E,
                )
            except Exception as exc:
                wait_recv_error = f"{type(exc).__name__}: {exc}"[:500]

        lane_errors = {mode: lane["error"] for mode, lane in lanes.items()
                       if lane.get("error")}
        unstable_modes = [
            mode for mode, lane in lanes.items()
            if (lane.get("candidate") or {}).get("timing_unstable")
        ]
        rank_outcomes = runtime.gather_objects(
            {
                "rank": runtime.rank,
                "lane_errors": lane_errors,
                "unstable_modes": unstable_modes,
                "pre_correct": pre_correct,
                "post_correct": post_correct,
                "post_seed_checked": post_seed_checked,
                "correctness_error": correctness_error or post_error,
                "wait_recv_error": wait_recv_error,
                "graph_reference_pre_timing": graph_reference_pre_checked,
                "graph_reference_post_timing": graph_reference_post_checked,
                "graph_outputs_checked": graph_output_checked,
                "graph_different_seed_checked": graph_post_checked,
            }
        )
        lane_errors = {
            f"rank{outcome['rank']}.{mode}": error
            for outcome in rank_outcomes
            for mode, error in outcome["lane_errors"].items()
        }
        unstable_modes = sorted(
            {
                mode
                for outcome in rank_outcomes
                for mode in outcome["unstable_modes"]
            }
        )
        pre_correct = all(outcome["pre_correct"] for outcome in rank_outcomes)
        post_correct = all(outcome["post_correct"] for outcome in rank_outcomes)
        post_seed_checked = all(
            outcome["post_seed_checked"] for outcome in rank_outcomes
        )
        graph_reference_pre_checked = all(
            outcome["graph_reference_pre_timing"] for outcome in rank_outcomes
        )
        graph_reference_post_checked = all(
            outcome["graph_reference_post_timing"] for outcome in rank_outcomes
        )
        graph_output_checked = all(
            outcome["graph_outputs_checked"] for outcome in rank_outcomes
        )
        graph_post_checked = all(
            outcome["graph_different_seed_checked"] for outcome in rank_outcomes
        )
        rank_correctness_errors = {
            str(outcome["rank"]): outcome["correctness_error"]
            for outcome in rank_outcomes
            if outcome["correctness_error"] is not None
        }
        rank_wait_errors = {
            str(outcome["rank"]): outcome["wait_recv_error"]
            for outcome in rank_outcomes
            if outcome["wait_recv_error"] is not None
        }
        if rank_wait_errors:
            wait_recv_error = "; ".join(
                f"rank{rank}={error}" for rank, error in rank_wait_errors.items()
            )[:500]
        protocol_probe_reasons = []
        if set(modes) != {"eager", "graph"}:
            protocol_probe_reasons.append(
                "both eager and CUDA-graph lanes are required for a leaf verdict")
        if args.repeat < 10:
            protocol_probe_reasons.append("repeat below 10")
        if args.warmup < 8:
            protocol_probe_reasons.append("warmup below 8")
        gate_eligible = bool(
            candidate_module is not None and pre_correct and post_correct and
            not lane_errors and not unstable_modes and not protocol_probe_reasons and
            wait_recv_error is None)
        leaf_gate_ok = bool(
            gate_eligible and all(
                (lanes[mode].get("candidate") or {}).get("passes_3pct_paired_gate")
                for mode in modes
            )
        )

        exit_code, terminal_state = _terminal_verdict(
            wait_recv_error=wait_recv_error,
            candidate_present=candidate_module is not None,
            pre_correct=pre_correct,
            post_correct=post_correct,
            protocol_probe_reasons=protocol_probe_reasons,
            lane_errors=lane_errors,
            unstable_modes=unstable_modes,
            leaf_gate_ok=leaf_gate_ok,
        )

        primary_lane = lanes.get(modes[0], {})
        context_lengths = workload.params.get("context_lengths")
        if workload.family == "dsa_trtllm" and context_lengths is None:
            context_lengths = [workload.params["context"]] * workload.params["batch"]
        kv_context_coverage = {
            "leaf_dependency": workload.kv_cache_dependency,
            "logical_context_lengths": context_lengths,
            "sparse_selected_tokens_per_request": (
                [min(length, workload.params["sparse_topk"])
                 for length in context_lengths]
                if workload.family == "dsa_trtllm" else None
            ),
            "single_scenario_only": workload.family == "dsa_trtllm",
            "production_distribution_verified": bool(
                workload.context_contract.get("production_distribution_verified")
            ),
            "incremental_prefill_covered": bool(
                workload.context_contract.get("incremental_prefill_covered")
            ),
            "interpretation": (
                "sparse-attention leaf over paged KV only; full-context indexer scoring, "
                "top-k/page-table transform, a production context profile, "
                "incremental-prefill region replay, and end-to-end serving remain required"
                if workload.family == "dsa_trtllm"
                else "KV cache is outside this leaf ABI; its end-to-end share and overlap "
                     "remain context-conditioned"
            ),
        }
        rank_device_map = runtime.rank_device_map()

        result: dict[str, Any] = {
            "schema_version": 2,
            "workload": as_dict(workload),
            # Compatibility projection for readers of schema 1. `lanes` is the
            # authoritative multi-mode record.
            "reference": primary_lane.get("reference"),
            "candidate": primary_lane.get("candidate"),
            "reference_policy": "SGLANG_GLM52_OPT=0 production path",
            "execution_mode": args.execution_mode,
            "rank_device_map": rank_device_map,
            "kv_context_coverage": kv_context_coverage,
            "lanes": lanes,
            "deepep_wait_recv_diagnostic": (
                {
                    "error": wait_recv_error,
                    "status": "FAILED",
                }
                if wait_recv_error is not None
                else wait_recv_diagnostic
            ),
            "timing_contract": (
                "adjacent order-balanced paired R/C,C/R; first pair discarded; "
                "maximum CUDA-event latency across ranks; unstable spread >1.25x "
                "retried once at repeat*3"
            ),
            "run": {
                "warmup": args.warmup,
                "repeat": args.repeat,
                "minimum_gate_warmup": 8,
                "minimum_gate_repeat": 10,
                "pre_seed_offset": 0,
                "post_seed_offset": post_seed_offset,
                "gate_eligible": gate_eligible,
                "probe_reasons": protocol_probe_reasons,
            },
            "correctness": {
                "pre_timing": pre_correct,
                "post_timing_different_seed": post_seed_checked,
                "graph_reference_pre_timing": graph_reference_pre_checked,
                "graph_reference_post_timing": graph_reference_post_checked,
                "graph_outputs_checked": graph_output_checked,
                "graph_different_seed_checked": graph_post_checked,
                "error": (
                    "; ".join(
                        f"rank{rank}={error}"
                        for rank, error in rank_correctness_errors.items()
                    )[:500]
                    if rank_correctness_errors
                    else None
                ),
                "rank_errors": rank_correctness_errors,
            },
            "distributed_rank_outcomes": rank_outcomes,
            "verdict": {
                "leaf_gate_ok": leaf_gate_ok,
                "exit_code": exit_code,
                "terminal_state": terminal_state,
                "lane_errors": lane_errors,
                "unstable_modes": unstable_modes,
                "production_ready": False,
                "next_required": (
                    (
                        "production decode KV-context matrix, incremental-prefill "
                        "containing-region replay, and end-to-end serving confirmation"
                        if workload.family == "dsa_trtllm"
                        else "context-conditioned containing-region eager+graph and "
                             "end-to-end serving confirmation"
                    )
                    if leaf_gate_ok else None
                ),
            },
        }

        if runtime.rank == 0:
            rendered = json.dumps(result, indent=2, sort_keys=True)
            print(rendered, flush=True)
            if args.output:
                output_path = Path(args.output).expanduser().resolve()
                output_path.parent.mkdir(parents=True, exist_ok=True)
                output_path.write_text(rendered + "\n")
        return exit_code
    finally:
        runtime.close()


def _candidate_result(module: ModuleType, inputs: dict[str, Any], runtime: Runtime) -> TaskResult:
    value = module.run(inputs, runtime)
    return value if isinstance(value, TaskResult) else TaskResult(value)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=tuple(WORKLOADS))
    parser.add_argument("--candidate")
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--repeat", type=int, default=10)
    parser.add_argument(
        "--execution-mode", choices=("eager", "graph", "both"), default="eager",
        help="candidate exit 0 requires both eager and CUDA-graph leaf lanes")
    parser.add_argument("--output")
    parser.add_argument(
        "--deepep-wait-stats",
        action="store_true",
        help=(
            "after formal timing, collect reference-only cumulative DeepEP "
            "low-latency wait-recv matrices"
        ),
    )
    context_group = parser.add_mutually_exclusive_group()
    context_group.add_argument(
        "--kv-context",
        type=int,
        help="broadcast one positive logical KV length across a DSA decode batch",
    )
    context_group.add_argument(
        "--kv-contexts",
        type=_parse_context_vector,
        help="comma-separated logical KV lengths (one value or exactly one per request)",
    )
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--describe")
    args = parser.parse_args()
    if not args.list and args.describe is None and args.task is None:
        parser.error("one of --list, --describe, or --task is required")
    if args.warmup < 0 or args.repeat < 1:
        parser.error("--warmup must be >= 0 and --repeat must be >= 1")
    if args.kv_context is not None and args.kv_context <= 0:
        parser.error("--kv-context must be a positive integer")
    if (args.kv_context is not None or args.kv_contexts is not None) and args.list:
        parser.error("KV context overrides require --task or --describe")
    if args.deepep_wait_stats:
        if args.task is None:
            parser.error("--deepep-wait-stats requires --task")
        if get_workload(args.task).family not in {
            "deepep_ll_dispatch",
            "deepep_ll_combine",
        }:
            parser.error(
                "--deepep-wait-stats supports low-latency DeepEP "
                "dispatch/combine tasks only"
            )
    target = args.task or args.describe
    if target and (args.kv_context is not None or args.kv_contexts is not None):
        try:
            _resolve_workload(target, args)
        except ValueError as exc:
            parser.error(str(exc))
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
        print(json.dumps(as_dict(_resolve_workload(args.describe, args)), indent=2,
                         sort_keys=True))
        return 0
    return run_task(args)


if __name__ == "__main__":
    raise SystemExit(main())
