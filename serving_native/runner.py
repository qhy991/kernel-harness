"""Runner for fixed, serving-native GLM-5.2 workloads.

Local tasks invoke the exact production kernel ABI.  Distributed tasks must be
launched with torchrun; their latency is the maximum CUDA-event latency across
all ranks, which is the value that gates the serving step.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import statistics
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, Callable, Optional


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
SGLANG_ROOT = Path(
    os.environ.get("SGLANG_ROOT", str(REPO_ROOT.parent / "sglang"))
).resolve()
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
            enable_symm_mem=False,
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

        if self.workload.family == "dp_sumlen_gather":
            # ModelRunner normally initializes this module state from
            # ServerArgs/ModelConfig.  This isolated benchmark has already
            # established the identical TP=DP=world rank mapping above.
            from sglang.srt.layers import dp_attention

            (
                _,
                _,
                dp_attention._ATTN_DP_RANK,
                dp_attention._ATTN_DP_SIZE,
            ) = dp_attention.compute_dp_attention_world_info(
                True,
                self.rank,
                self.world_size,
                self.world_size,
                1,
            )

    def close(self, *, synchronize: bool = True) -> None:
        if self.workload.distributed and self.torch.distributed.is_initialized():
            if synchronize:
                self.tp_group.barrier()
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
        if family == "dsa_trtllm":
            return self._build_dsa_trtllm()
        if family == "allgather":
            return self._build_allgather()
        if family == "dp_sumlen_gather":
            return self._build_dp_sumlen_gather()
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
        local = self._build_rank_ordered_gather_input(
            p["local_tokens"], p["hidden"]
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

    def _build_dp_sumlen_gather(self) -> dict[str, Any]:
        p = self.workload.params
        local = self._build_rank_ordered_gather_input(
            p["local_tokens"], p["hidden"]
        )
        token_counts = self.torch.full(
            (self.world_size,),
            p["local_tokens"],
            dtype=self.torch.int64,
            device=self.device,
        )
        forward_batch = SimpleNamespace(
            global_num_tokens_gpu=token_counts,
            dp_local_start_pos=None,
            dp_local_num_tokens=None,
        )
        return {
            "local": local,
            "output": self.torch.empty(
                (p["local_tokens"] * self.world_size, p["hidden"]),
                device=self.device,
                dtype=local.dtype,
            ),
            "forward_batch": forward_batch,
        }

    def _build_rank_ordered_gather_input(
        self, local_rows: int, hidden: int
    ) -> Any:
        """Build a BF16-exact pattern that uniquely identifies rank and row."""
        if hidden < 3:
            raise ValueError("rank-order oracle requires hidden >= 3")
        row_ids = self.torch.arange(
            local_rows, device=self.device, dtype=self.torch.int64
        )
        bulk = row_ids.remainder(32).add_(self.rank * 32)
        local = bulk.to(self.torch.bfloat16)[:, None].expand(-1, hidden).clone()
        local[:, 0].fill_(self.rank)
        local[:, 1].copy_(row_ids.remainder(128).to(self.torch.bfloat16))
        local[:, 2].copy_(row_ids.div(128, rounding_mode="floor").to(self.torch.bfloat16))
        return local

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
        if family == "dp_sumlen_gather":
            from sglang.srt.layers.dp_attention import _dp_gather_via_all_reduce

            _dp_gather_via_all_reduce(
                inputs["output"],
                inputs["local"],
                inputs["forward_batch"],
                is_partial=False,
            )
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
            async_finish=True,
            return_recv_hook=False,
            round_scale=True,
            use_ue8m0=True,
        )
        event.current_stream_wait()
        values = recv_x[0] if isinstance(recv_x, tuple) else recv_x
        scales = recv_x[1] if isinstance(recv_x, tuple) else None
        valid_values = []
        valid_scales = []
        for expert_idx, count in enumerate(recv_count.tolist()):
            valid_values.append(values[expert_idx, :count])
            if scales is not None:
                valid_scales.append(scales[expert_idx, :count])
        observed = (valid_values, valid_scales, recv_count)
        return TaskResult(observed, {"handle": handle, "recv_x": recv_x})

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

    def rank_latencies(self, latency_ms: float) -> list[float]:
        """Return one ordered latency per coordinator rank outside timing."""
        if not self.workload.distributed:
            return [latency_ms]
        values: list[Any] = [None] * self.tp_group.world_size
        self.torch.distributed.all_gather_object(
            values, float(latency_ms), group=self.tp_group.cpu_group
        )
        return [float(value) for value in values]

    def gather_metadata(self, value: dict[str, Any]) -> list[dict[str, Any]]:
        if not self.workload.distributed:
            return [value]
        values: list[Any] = [None] * self.tp_group.world_size
        self.torch.distributed.all_gather_object(
            values, value, group=self.tp_group.cpu_group
        )
        return values

    def gather_errors(self, local_error: Optional[str]) -> list[Optional[str]]:
        """Make post-collective validation failures rank-symmetric."""
        if not self.workload.distributed:
            return [local_error]
        values: list[Any] = [None] * self.tp_group.world_size
        self.torch.distributed.all_gather_object(
            values, local_error, group=self.tp_group.cpu_group
        )
        return values


class _Execution:
    """A callable eager invocation or a production-style CUDA graph replay."""

    def __init__(
        self,
        runtime: Runtime,
        inputs: dict[str, Any],
        fn: Callable[[], TaskResult],
        *,
        graph: bool,
        label: str,
    ):
        self.runtime = runtime
        self.inputs = inputs
        self.fn = fn
        self.label = label
        self.graph = None
        self.capture_stream = None
        self.captured_result = None
        self.stream_ordering_replays = 0
        if graph:
            self._capture()

    def _capture(self) -> None:
        torch = self.runtime.torch
        coordinator = self.runtime.tp_group
        if coordinator is None:
            raise RuntimeError("CUDA-graph all-gather requires a TP group")
        pynccl = getattr(coordinator, "pynccl_comm", None)
        if self.label == "reference" and (
            pynccl is None or not bool(getattr(pynccl, "available", False))
        ):
            raise RuntimeError(
                "decode all-gather expects an available PyNCCL communicator "
                "during GroupCoordinator.graph_capture"
            )

        self.runtime.barrier()
        # Match SGLang's decode runner: GroupCoordinator owns the capture stream
        # and temporarily enables PyNCCL before warmup and torch CUDA capture.
        with coordinator.graph_capture() as graph_capture_context:
            self.capture_stream = graph_capture_context.stream
            for _ in range(2):
                torch.cuda.synchronize(self.runtime.device)
                coordinator.barrier()
                self.runtime.prepare_inputs(self.inputs)
                self.fn()
            torch.cuda.synchronize(self.runtime.device)
            coordinator.barrier()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=self.capture_stream):
                self.captured_result = self.fn()
        torch.cuda.synchronize(self.runtime.device)
        self._verify_graph_stream_ordering()

    def _verify_graph_stream_ordering(self) -> None:
        """Capture producer -> collective -> consumer dependencies off-timing."""
        torch = self.runtime.torch
        coordinator = self.runtime.tp_group
        assert coordinator is not None
        producer_source = self.inputs["local"].clone()
        consumer = torch.empty_like(self.inputs["output"])
        captured_result = None

        def ordered_path() -> TaskResult:
            self.inputs["local"].copy_(producer_source)
            observed = self.fn()
            consumer.copy_(self.inputs["output"])
            return observed

        self.runtime.barrier()
        with coordinator.graph_capture() as graph_capture_context:
            for _ in range(2):
                torch.cuda.synchronize(self.runtime.device)
                coordinator.barrier()
                ordered_path()
            torch.cuda.synchronize(self.runtime.device)
            coordinator.barrier()
            ordering_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(
                ordering_graph, stream=graph_capture_context.stream
            ):
                captured_result = ordered_path()
        torch.cuda.synchronize(self.runtime.device)

        assert captured_result is not None
        for replay in range(3):
            self.inputs["local"].zero_()
            self.inputs["output"].fill_(float("nan"))
            consumer.fill_(float("nan"))
            torch.cuda.synchronize(self.runtime.device)
            self.runtime.barrier()
            ordering_graph.replay()
            torch.cuda.synchronize(self.runtime.device)

            def validate() -> None:
                _assert_allgather_alias(self.inputs, captured_result)
                output_result = TaskResult(self.inputs["output"])
                consumer_result = TaskResult(consumer)
                _assert_allgather_rank_order(
                    self.runtime, self.inputs, output_result
                )
                _assert_allgather_rank_order(
                    self.runtime, self.inputs, consumer_result
                )
                _compare(output_result, consumer_result, exact=True)
                _assert_allgather_input_unchanged(
                    self.runtime, self.inputs, producer_source
                )

            _rank_symmetric_validate(
                self.runtime,
                f"{self.label} graph producer/collective/consumer replay {replay}",
                validate,
            )
            self.stream_ordering_replays += 1

    def __call__(self) -> TaskResult:
        if self.graph is None:
            return self.fn()
        self.graph.replay()
        assert self.captured_result is not None
        return self.captured_result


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


def _compare(
    reference: TaskResult, candidate: TaskResult, *, exact: bool = False
) -> None:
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
            if exact and ref_value.dtype != cand_value.dtype:
                raise AssertionError(
                    f"{ref_name}: dtype {ref_value.dtype} != {cand_value.dtype}"
                )
            ref_f = ref_value.float() if ref_value.dtype.is_floating_point else ref_value
            cand_f = cand_value.float() if cand_value.dtype.is_floating_point else cand_value
            if exact:
                if not torch.equal(ref_value, cand_value):
                    raise AssertionError(f"{ref_name}: exact tensor mismatch")
            elif ref_value.dtype.is_floating_point:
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


def _poison_allgather_output(runtime: Runtime, inputs: dict[str, Any]) -> None:
    inputs["output"].fill_(float("nan"))
    runtime.torch.cuda.synchronize(runtime.device)
    runtime.barrier()


def _assert_allgather_alias(inputs: dict[str, Any], result: TaskResult) -> None:
    observed = result.observed
    output = inputs["output"]
    if observed is not output:
        raise AssertionError(
            "all-gather candidate must return the exact caller output tensor object"
        )


def _assert_allgather_input_unchanged(
    runtime: Runtime, inputs: dict[str, Any], local_snapshot: Any
) -> None:
    if not runtime.torch.equal(inputs["local"], local_snapshot):
        raise AssertionError("all-gather candidate modified the caller input tensor")


def _assert_allgather_rank_order(
    runtime: Runtime, inputs: dict[str, Any], result: TaskResult
) -> None:
    if runtime.workload.family != "allgather":
        return
    output = result.observed
    local_rows = inputs["local"].shape[0]
    ranks = list(runtime.tp_group.ranks)
    for chunk_index, global_rank in enumerate(ranks):
        chunk = output[chunk_index * local_rows : (chunk_index + 1) * local_rows]
        if not _rank_pattern_matches(runtime, chunk, global_rank):
            raise AssertionError(
                f"all-gather rank-order mismatch in chunk {chunk_index}: "
                f"expected global rank {global_rank}"
            )


def _assert_sumlen_rank_order(
    runtime: Runtime, inputs: dict[str, Any], result: TaskResult
) -> None:
    if runtime.workload.family != "dp_sumlen_gather":
        return
    output = result.observed
    local_rows = inputs["local"].shape[0]
    ranks = list(runtime.tp_group.ranks)
    for chunk_index, global_rank in enumerate(ranks):
        chunk = output[chunk_index * local_rows : (chunk_index + 1) * local_rows]
        if not _rank_pattern_matches(runtime, chunk, global_rank):
            raise AssertionError(
                f"SUM_LEN gather rank-order mismatch in chunk {chunk_index}: "
                f"expected global rank {global_rank}"
            )


def _rank_pattern_matches(runtime: Runtime, chunk: Any, global_rank: int) -> bool:
    """Check every byte-relevant region plus unique BF16 rank/row markers."""
    torch = runtime.torch
    local_rows, hidden = chunk.shape
    if hidden < 3:
        return False
    row_ids = torch.arange(local_rows, device=runtime.device, dtype=torch.int64)
    rank_column = torch.full(
        (local_rows,), global_rank, device=runtime.device, dtype=torch.bfloat16
    )
    row_low = row_ids.remainder(128).to(torch.bfloat16)
    row_high = row_ids.div(128, rounding_mode="floor").to(torch.bfloat16)
    if not torch.equal(chunk[:, 0], rank_column):
        return False
    if not torch.equal(chunk[:, 1], row_low):
        return False
    if not torch.equal(chunk[:, 2], row_high):
        return False
    if hidden == 3:
        return True
    bulk_rows = row_ids.remainder(32).add_(global_rank * 32).to(torch.bfloat16)
    return torch.equal(chunk[:, 3:], bulk_rows[:, None].expand(-1, hidden - 3))


def _probe_allgather(
    runtime: Runtime,
    inputs: dict[str, Any],
    fn: Callable[[], TaskResult],
    expected: TaskResult,
    local_snapshot: Any,
) -> None:
    def validate() -> None:
        dependent_consumer = runtime.torch.empty_like(inputs["output"])
        _poison_allgather_output(runtime, inputs)
        observed = fn()
        dependent_consumer.copy_(inputs["output"])
        runtime.torch.cuda.synchronize(runtime.device)
        _assert_allgather_alias(inputs, observed)
        caller_output = TaskResult(inputs["output"])
        consumed_output = TaskResult(dependent_consumer)
        _compare(expected, caller_output, exact=True)
        _compare(expected, consumed_output, exact=True)
        _assert_allgather_rank_order(runtime, inputs, caller_output)
        _assert_allgather_rank_order(runtime, inputs, consumed_output)
        _assert_sumlen_rank_order(runtime, inputs, caller_output)
        _assert_sumlen_rank_order(runtime, inputs, consumed_output)
        _assert_allgather_input_unchanged(runtime, inputs, local_snapshot)

    _rank_symmetric_validate(runtime, "gather correctness", validate)


def _rank_symmetric_validate(
    runtime: Runtime, label: str, validate: Callable[[], None]
) -> None:
    """Raise the same post-collective validation result on every rank."""
    local_error = None
    try:
        validate()
    except Exception as error:
        local_error = f"{type(error).__name__}: {error}"
    rank_errors = runtime.gather_errors(local_error)
    if any(error is not None for error in rank_errors):
        ranks = list(
            getattr(runtime.tp_group, "ranks", range(len(rank_errors)))
        )
        rendered = "; ".join(
            f"rank {rank}: {error or 'passed'}"
            for rank, error in zip(ranks, rank_errors)
        )
        raise AssertionError(f"rank-symmetric {label} failure: {rendered}")


def _file_sha256(path: Path) -> Optional[str]:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _import_metadata(expected_path: Path, module_name: str) -> dict[str, Any]:
    module = sys.modules.get(module_name)
    raw_actual = getattr(module, "__file__", None) if module is not None else None
    actual_path = Path(raw_actual).resolve() if raw_actual else None
    expected_path = expected_path.resolve()
    return {
        "module": module_name,
        "loaded": module is not None,
        "expected_path": str(expected_path),
        "expected_sha256": _file_sha256(expected_path),
        "actual_path": str(actual_path) if actual_path is not None else None,
        "actual_sha256": (
            _file_sha256(actual_path) if actual_path is not None else None
        ),
        "matches_expected": (
            actual_path == expected_path if actual_path is not None else None
        ),
    }


def _git_head(path: Path) -> Optional[str]:
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=path,
        check=False,
        text=True,
        capture_output=True,
    )
    return completed.stdout.strip() if completed.returncode == 0 else None


def _git_status(path: Path) -> list[str]:
    completed = subprocess.run(
        ["git", "status", "--short"],
        cwd=path,
        check=False,
        text=True,
        capture_output=True,
    )
    if completed.returncode != 0:
        return [f"git status failed: {completed.stderr.strip()}"]
    return completed.stdout.splitlines()


def _status_snapshot_from_env(env_name: str) -> dict[str, Any]:
    """Read a launcher-captured pre-session status without hiding live dirtiness."""
    raw_path = os.environ.get(env_name)
    if not raw_path:
        return {"configured": False, "path": None, "sha256": None, "lines": None}
    path = Path(raw_path).expanduser().resolve()
    if not path.is_file():
        return {
            "configured": True,
            "path": str(path),
            "sha256": None,
            "lines": None,
            "error": "status snapshot file does not exist",
        }
    return {
        "configured": True,
        "path": str(path),
        "sha256": _file_sha256(path),
        "lines": [line for line in path.read_text().splitlines() if line],
    }


def _file_snapshot_from_env(env_name: str) -> dict[str, Any]:
    """Record a launcher-owned evidence file without embedding its contents."""
    raw_path = os.environ.get(env_name)
    if not raw_path:
        return {"configured": False, "path": None, "sha256": None}
    path = Path(raw_path).expanduser().resolve()
    if not path.is_file():
        return {
            "configured": True,
            "path": str(path),
            "sha256": None,
            "error": "launcher evidence file does not exist",
        }
    return {
        "configured": True,
        "path": str(path),
        "sha256": _file_sha256(path),
    }


def _tensor_metadata(tensor: Any) -> dict[str, Any]:
    return {
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype),
        "stride": list(tensor.stride()),
        "contiguous": bool(tensor.is_contiguous()),
        "data_ptr": int(tensor.data_ptr()),
        "storage_data_ptr": int(tensor.untyped_storage().data_ptr()),
    }


def _rank_runtime_metadata(
    runtime: Runtime,
    inputs: dict[str, Any],
    reference_execution: _Execution,
    candidate_execution: Optional[_Execution],
) -> dict[str, Any]:
    torch = runtime.torch
    coordinator = runtime.tp_group
    current_stream = torch.cuda.current_stream(runtime.device)
    pynccl = getattr(coordinator, "pynccl_comm", None) if coordinator else None
    pynccl_library = (
        getattr(getattr(getattr(pynccl, "nccl", None), "lib", None), "_name", None)
        if pynccl is not None
        else None
    )
    device_backend = (
        str(torch.distributed.get_backend(coordinator.device_group))
        if coordinator is not None
        else None
    )

    def stream_pointer(stream: Any) -> Optional[int]:
        return int(stream.cuda_stream) if stream is not None else None

    return {
        "global_rank": runtime.rank,
        "local_rank": runtime.local_rank,
        "device": str(runtime.device),
        "device_name": torch.cuda.get_device_name(runtime.device),
        "group": {
            "name": getattr(coordinator, "unique_name", None),
            "ranks": list(getattr(coordinator, "ranks", [runtime.rank])),
            "rank_in_group": getattr(coordinator, "rank_in_group", 0),
            "world_size": getattr(coordinator, "world_size", 1),
            "torch_distributed_backend": device_backend,
            "symmetric_memory_enabled": (
                bool(coordinator.is_symmetric_memory_enabled())
                if coordinator is not None
                else False
            ),
        },
        "backend": {
            "expected": runtime.workload.expected_backend,
            "reference_capture_dispatch_expected": (
                "pynccl_nccl_graph"
                if reference_execution.graph is not None
                else (
                    "runtime_selected_group_all_reduce_eager"
                    if runtime.workload.family == "dp_sumlen_gather"
                    else "torch_distributed_nccl_eager"
                )
            ),
            "reference_observed": None,
            "runtime_proof": (
                "requires NCCL/CUPTI kernel trace; graph construction alone is not "
                "reported as backend observation"
            ),
            "pynccl_object_present": pynccl is not None,
            "pynccl_available": (
                bool(getattr(pynccl, "available", False))
                if pynccl is not None
                else False
            ),
            "pynccl_nccl_version": (
                getattr(pynccl, "nccl_version", None)
                if pynccl is not None
                else None
            ),
            "pynccl_library": pynccl_library,
            "pynccl_disabled_outside_capture": (
                bool(getattr(pynccl, "disabled", False)) if pynccl is not None else None
            ),
            "nccl_algo_env": os.environ.get("NCCL_ALGO", "auto"),
            "nccl_proto_env": os.environ.get("NCCL_PROTO", "auto"),
        },
        "streams": {
            "replay_stream": stream_pointer(current_stream),
            "reference_capture_stream": stream_pointer(
                reference_execution.capture_stream
            ),
            "candidate_capture_stream": stream_pointer(
                candidate_execution.capture_stream
                if candidate_execution is not None
                else None
            ),
            "reference_graph_ordering_replays": (
                reference_execution.stream_ordering_replays
            ),
            "candidate_graph_ordering_replays": (
                candidate_execution.stream_ordering_replays
                if candidate_execution is not None
                else None
            ),
        },
        "pointers": {
            key: _tensor_metadata(inputs[key])
            for key in ("local", "output")
            if key in inputs
        },
    }


def _run_metadata(
    runtime: Runtime,
    inputs: dict[str, Any],
    candidate_module: Optional[ModuleType],
    candidate_applicable: Optional[bool],
    reference_execution: _Execution,
    candidate_execution: Optional[_Execution],
) -> dict[str, Any]:
    source_paths = {
        "parallel_state": SGLANG_ROOT
        / "python/sglang/srt/distributed/parallel_state.py",
        "pynccl": SGLANG_ROOT
        / "python/sglang/srt/distributed/device_communicators/pynccl.py",
        "dp_attention": SGLANG_ROOT / "python/sglang/srt/layers/dp_attention.py",
        "communicator": SGLANG_ROOT / "python/sglang/srt/layers/communicator.py",
        "deepseek_v2": SGLANG_ROOT / "python/sglang/srt/models/deepseek_v2.py",
    }
    source_modules = {
        "parallel_state": "sglang.srt.distributed.parallel_state",
        "pynccl": "sglang.srt.distributed.device_communicators.pynccl",
        "dp_attention": "sglang.srt.layers.dp_attention",
        "communicator": "sglang.srt.layers.communicator",
        "deepseek_v2": "sglang.srt.models.deepseek_v2",
    }
    candidate_path = (
        Path(candidate_module.__candidate_path__)
        if candidate_module is not None
        else None
    )
    env_names = (
        "CUDA_VISIBLE_DEVICES",
        "CUDA_DEVICE_MAX_CONNECTIONS",
        "CUDA_MODULE_LOADING",
        "KERNEL_HARNESS_PYTHON",
        "SGLANG_ROOT",
        "SGLANG_GLM52_OPT",
        "SGLANG_DP_USE_GATHERV",
        "SGLANG_NCCL_SO_PATH",
        "NCCL_ALGO",
        "NCCL_PROTO",
        "NCCL_CUMEM_ENABLE",
        "NCCL_NVLS_ENABLE",
        "NCCL_GRAPH_MIXING_SUPPORT",
        "SERVING_NATIVE_KH_STATUS_BEFORE_FILE",
        "SERVING_NATIVE_SGLANG_STATUS_BEFORE_FILE",
        "SERVING_NATIVE_TOPOLOGY_FILE",
        "SERVING_NATIVE_GPU_SNAPSHOT_FILE",
    )
    torch = runtime.torch
    try:
        nccl_version: Any = list(torch.cuda.nccl.version())
    except Exception:
        nccl_version = None
    return {
        "per_rank": runtime.gather_metadata(
            _rank_runtime_metadata(
                runtime,
                inputs,
                reference_execution,
                candidate_execution,
            )
        ),
        "runtime": {
            "python": sys.version,
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "nccl": nccl_version,
        },
        "imports": {
            name: _import_metadata(path, source_modules[name])
            for name, path in source_paths.items()
        },
        "harness_sources": {
            "runner": {
                "path": str(Path(__file__).resolve()),
                "sha256": _file_sha256(Path(__file__).resolve()),
            },
            "workloads": {
                "path": str((HERE / "workloads.py").resolve()),
                "sha256": _file_sha256((HERE / "workloads.py").resolve()),
            },
        },
        "launcher_evidence": {
            "topology": _file_snapshot_from_env("SERVING_NATIVE_TOPOLOGY_FILE"),
            "gpu_snapshot": _file_snapshot_from_env(
                "SERVING_NATIVE_GPU_SNAPSHOT_FILE"
            ),
        },
        "candidate": (
            {
                "path": str(candidate_path),
                "sha256": _file_sha256(candidate_path),
                "declared_backend": getattr(
                    candidate_module, "BACKEND", "unspecified"
                ),
                "declared_supported_families": list(
                    getattr(candidate_module, "SUPPORTED_FAMILIES", ())
                ),
                "applicable": candidate_applicable,
            }
            if candidate_path is not None
            else None
        ),
        "git": {
            "kernel_harness_head": _git_head(REPO_ROOT),
            "kernel_harness_status": _git_status(REPO_ROOT),
            "sglang_head": _git_head(SGLANG_ROOT),
            "sglang_status": _git_status(SGLANG_ROOT),
            "session_start": {
                "kernel_harness": _status_snapshot_from_env(
                    "SERVING_NATIVE_KH_STATUS_BEFORE_FILE"
                ),
                "sglang": _status_snapshot_from_env(
                    "SERVING_NATIVE_SGLANG_STATUS_BEFORE_FILE"
                ),
            },
        },
        "environment": {name: os.environ.get(name) for name in env_names},
    }


def _measure(
    runtime: Runtime,
    inputs: dict[str, Any],
    fn: Callable[[], TaskResult],
    warmup: int,
    repeat: int,
) -> list[dict[str, Any]]:
    torch = runtime.torch
    for _ in range(warmup):
        runtime.prepare_inputs(inputs)
        runtime.barrier()
        fn()
        torch.cuda.synchronize(runtime.device)
    values: list[dict[str, Any]] = []
    for index in range(repeat):
        runtime.prepare_inputs(inputs)
        runtime.barrier()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        with torch.cuda.nvtx.range(f"serving_native:reference:{index}"):
            fn()
        end.record()
        end.synchronize()
        rank_values = runtime.rank_latencies(float(start.elapsed_time(end)))
        ranks = (
            list(runtime.tp_group.ranks)
            if runtime.tp_group is not None
            else [runtime.rank]
        )
        values.append(
            {
                "sequence": index,
                "pair_index": index,
                "position": 0,
                "kind": "reference",
                "per_rank_ms": [
                    {"rank": rank, "latency_ms": latency}
                    for rank, latency in zip(ranks, rank_values)
                ],
                "rank_max_ms": max(rank_values),
            }
        )
    return values


def _measure_paired(
    runtime: Runtime,
    inputs: dict[str, Any],
    reference_fn: Callable[[], TaskResult],
    candidate_fn: Callable[[], TaskResult],
    warmup: int,
    repeat: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Interleave A/B samples to reduce clock, cache, and temperature drift."""
    torch = runtime.torch

    def one(
        fn: Callable[[], TaskResult],
        *,
        kind: str,
        pair_index: int,
        position: int,
        sequence: int,
    ) -> dict[str, Any]:
        runtime.prepare_inputs(inputs)
        runtime.barrier()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        with torch.cuda.nvtx.range(
            f"serving_native:{kind}:pair{pair_index}:position{position}"
        ):
            fn()
        end.record()
        end.synchronize()
        rank_values = runtime.rank_latencies(float(start.elapsed_time(end)))
        ranks = (
            list(runtime.tp_group.ranks)
            if runtime.tp_group is not None
            else [runtime.rank]
        )
        return {
            "sequence": sequence,
            "pair_index": pair_index,
            "position": position,
            "kind": kind,
            "per_rank_ms": [
                {"rank": rank, "latency_ms": latency}
                for rank, latency in zip(ranks, rank_values)
            ],
            "rank_max_ms": max(rank_values),
        }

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

    reference_values: list[dict[str, Any]] = []
    candidate_values: list[dict[str, Any]] = []
    ordered_values: list[dict[str, Any]] = []
    for index in range(repeat):
        order = (
            (("reference", reference_fn), ("candidate", candidate_fn))
            if index % 2 == 0
            else (("candidate", candidate_fn), ("reference", reference_fn))
        )
        for position, (kind, fn) in enumerate(order):
            sample = one(
                fn,
                kind=kind,
                pair_index=index,
                position=position,
                sequence=len(ordered_values),
            )
            ordered_values.append(sample)
            if kind == "reference":
                reference_values.append(sample)
            else:
                candidate_values.append(sample)
    return reference_values, candidate_values, ordered_values


def _nearest_rank(values: list[float], quantile: float) -> float:
    if not values:
        raise ValueError("quantile requires at least one value")
    if not 0.0 <= quantile <= 1.0:
        raise ValueError(f"quantile must be in [0, 1], got {quantile}")
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, math.ceil(quantile * len(ordered)) - 1))
    return ordered[index]


def _summary(samples: list[dict[str, Any]]) -> dict[str, float]:
    values = [float(sample["rank_max_ms"]) for sample in samples]
    return {
        "median_ms": statistics.median(values),
        "min_ms": min(values),
        "p95_ms": _nearest_rank(values, 0.95),
    }


def run_task(args: argparse.Namespace) -> int:
    workload = get_workload(args.task)
    candidate_module = _load_candidate(args.candidate)
    runtime = Runtime(workload)
    success = False
    try:
        inputs = runtime.build_inputs()
        candidate_applicable = (
            _candidate_applicability_consensus(runtime, candidate_module, inputs)
            if candidate_module is not None
            else None
        )
        use_graph = workload.execution_mode == "cuda_graph_replay"
        if use_graph and workload.family != "allgather":
            raise RuntimeError(
                f"unsupported CUDA-graph workload family: {workload.family}"
            )

        local_snapshot = None
        exact_gather = workload.family in ("allgather", "dp_sumlen_gather")
        if exact_gather:
            local_snapshot = inputs["local"].clone()
            _poison_allgather_output(runtime, inputs)
        else:
            runtime.prepare_inputs(inputs)
            runtime.barrier()
        reference_once = runtime.reference(inputs)
        runtime.torch.cuda.synchronize(runtime.device)
        if exact_gather:
            assert local_snapshot is not None
            _rank_symmetric_validate(
                runtime,
                "initial reference validation",
                lambda: (
                    _assert_allgather_alias(inputs, reference_once),
                    _assert_allgather_input_unchanged(
                        runtime, inputs, local_snapshot
                    ),
                ),
            )
        reference_snapshot = TaskResult(_clone_observed(reference_once.observed))

        reference_execution = _Execution(
            runtime,
            inputs,
            lambda: runtime.reference(inputs),
            graph=use_graph,
            label="reference",
        )
        candidate_execution = (
            _Execution(
                runtime,
                inputs,
                lambda: _candidate_result(candidate_module, inputs, runtime),
                graph=use_graph,
                label="candidate",
            )
            if candidate_module is not None
            else None
        )

        if exact_gather:
            assert local_snapshot is not None
            _rank_symmetric_validate(
                runtime,
                "post-capture input validation",
                lambda: _assert_allgather_input_unchanged(
                    runtime, inputs, local_snapshot
                ),
            )
            correctness_replays = 3 if use_graph else 1
            for _ in range(correctness_replays):
                _probe_allgather(
                    runtime,
                    inputs,
                    reference_execution,
                    reference_snapshot,
                    local_snapshot,
                )
                if candidate_execution is not None:
                    _probe_allgather(
                        runtime,
                        inputs,
                        candidate_execution,
                        reference_snapshot,
                        local_snapshot,
                    )
        else:
            correctness_replays = 1
            if candidate_execution is not None:
                runtime.prepare_inputs(inputs)
                candidate_once = candidate_execution()
                runtime.torch.cuda.synchronize(runtime.device)
                _compare(reference_snapshot, candidate_once)

        metadata = _run_metadata(
            runtime,
            inputs,
            candidate_module,
            candidate_applicable,
            reference_execution,
            candidate_execution,
        )

        if candidate_module is None:
            reference_samples = _measure(
                runtime,
                inputs,
                reference_execution,
                warmup=args.warmup,
                repeat=args.repeat,
            )
            candidate_samples = None
            ordered_samples = reference_samples
        else:
            assert candidate_execution is not None
            reference_samples, candidate_samples, ordered_samples = _measure_paired(
                runtime,
                inputs,
                reference_execution,
                candidate_execution,
                warmup=args.warmup,
                repeat=args.repeat,
            )
        result: dict[str, Any] = {
            "schema_version": 2,
            "workload": as_dict(workload),
            "reference": _summary(reference_samples),
            "reference_policy": "SGLANG_GLM52_OPT=0 production path",
            "execution_mode": workload.execution_mode,
            "timing_contract": (
                "interleaved paired A/B; ordered per-rank CUDA-event latency and rank maximum"
                if candidate_module is not None
                else "ordered per-rank CUDA-event latency and rank maximum"
            ),
            "measurement": {
                "warmup": args.warmup,
                "repeat": args.repeat,
                "process_scope": "one independent torchrun initialization",
            },
            "correctness_contract": {
                "exact": exact_gather,
                "caller_output_alias": exact_gather,
                "input_unchanged": exact_gather,
                "output_poisoned_before_each_probe": exact_gather,
                "replays": correctness_replays,
                "graph_stream_ordering": (
                    "captured producer->collective->dependent consumer"
                    if use_graph
                    else "same-stream eager collective validation"
                ),
                "reference_graph_ordering_replays": (
                    reference_execution.stream_ordering_replays
                ),
                "candidate_graph_ordering_replays": (
                    candidate_execution.stream_ordering_replays
                    if candidate_execution is not None
                    else None
                ),
            },
            "raw_samples": ordered_samples,
            "metadata": metadata,
            "candidate": None,
        }
        if candidate_module is not None:
            assert candidate_samples is not None
            candidate_summary = _summary(candidate_samples)
            candidate_summary["path"] = candidate_module.__candidate_path__
            applicable = candidate_applicable
            candidate_summary["applicable"] = applicable
            candidate_summary["declared_backend"] = getattr(
                candidate_module, "BACKEND", "unspecified"
            )
            candidate_summary["effective_backend"] = (
                "stock_reference_fallback"
                if applicable is False
                else candidate_summary["declared_backend"]
            )
            paired_ratios = [
                ref_sample["rank_max_ms"] / cand_sample["rank_max_ms"]
                for ref_sample, cand_sample in zip(
                    reference_samples, candidate_samples
                )
            ]
            ordered_ratios = sorted(paired_ratios)
            candidate_summary["speedup"] = statistics.median(paired_ratios)
            candidate_summary["passes_3pct_median_gate"] = (
                applicable is not False and candidate_summary["speedup"] >= 1.03
            )
            candidate_summary["paired_p10_speedup"] = _nearest_rank(
                ordered_ratios, 0.1
            )
            candidate_summary["paired_p90_speedup"] = _nearest_rank(
                ordered_ratios, 0.9
            )
            result["candidate"] = candidate_summary

        persist_error = None
        if runtime.rank == 0:
            try:
                rendered = json.dumps(result, indent=2, sort_keys=True)
                print(rendered, flush=True)
                if args.output:
                    output_path = Path(args.output).expanduser().resolve()
                    output_path.parent.mkdir(parents=True, exist_ok=True)
                    output_path.write_text(rendered + "\n")
            except Exception as error:
                persist_error = f"{type(error).__name__}: {error}"
        persist_errors = runtime.gather_errors(persist_error)
        if any(error is not None for error in persist_errors):
            raise RuntimeError(f"result persistence failed by rank: {persist_errors}")
        success = True
        return 0
    finally:
        runtime.close(synchronize=success)


def _candidate_result(module: ModuleType, inputs: dict[str, Any], runtime: Runtime) -> TaskResult:
    value = module.run(inputs, runtime)
    return value if isinstance(value, TaskResult) else TaskResult(value)


def _candidate_applicable(
    module: ModuleType, inputs: dict[str, Any], runtime: Runtime
) -> Optional[bool]:
    checker = getattr(module, "is_applicable", None)
    if callable(checker):
        return bool(checker(inputs, runtime))
    supported = getattr(module, "SUPPORTED_FAMILIES", None)
    if supported is not None:
        return runtime.workload.family in supported
    return None


def _candidate_applicability_consensus(
    runtime: Runtime, module: ModuleType, inputs: dict[str, Any]
) -> Optional[bool]:
    local = _candidate_applicable(module, inputs, runtime)
    values = runtime.gather_metadata({"applicable": local})
    agreed = [item.get("applicable") for item in values]
    if any(value != agreed[0] for value in agreed[1:]):
        ranks = list(getattr(runtime.tp_group, "ranks", range(len(agreed))))
        detail = ", ".join(
            f"rank {rank}={value}" for rank, value in zip(ranks, agreed)
        )
        raise RuntimeError(f"candidate applicability differs across ranks: {detail}")
    return agreed[0]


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
