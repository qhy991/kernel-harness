"""Checkpoint-shaped GLM-5.2 DSA Indexer regions for Task 11 evidence.

The host has the public model config but no checkpoint shards or TP8 lane.
This module therefore constructs the exact production classes and tensor ABI
with deterministic synthetic BF16 weights. It executes the real fused K
normalization/RoPE/cache store, fused Q/RoPE/quant/head-gate kernel, DeepGEMM
paged-MQA score kernel, and SGLang top-k kernel. Results are local contract
evidence, not checkpoint-backed acceptance.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any


def tensor_meta(tensor: Any) -> dict[str, Any]:
    return {
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype),
        "stride": list(tensor.stride()),
        "contiguous": bool(tensor.is_contiguous()),
        "storage_offset": int(tensor.storage_offset()),
        "data_ptr": int(tensor.data_ptr()),
        "device": str(tensor.device),
    }


def tensor_sha256(tensor: Any) -> str:
    import torch

    raw = tensor.detach().contiguous().view(-1).view(torch.uint8)
    return hashlib.sha256(raw.cpu().numpy().tobytes()).hexdigest()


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


def tree_exact(left: Any, right: Any) -> bool:
    import torch

    if torch.is_tensor(left):
        return (
            torch.is_tensor(right)
            and left.shape == right.shape
            and left.dtype == right.dtype
            and torch.equal(
                left.contiguous().view(torch.uint8),
                right.contiguous().view(torch.uint8),
            )
        )
    if isinstance(left, dict):
        return (
            isinstance(right, dict)
            and left.keys() == right.keys()
            and all(tree_exact(left[key], right[key]) for key in left)
        )
    if isinstance(left, (tuple, list)):
        return (
            isinstance(right, type(left))
            and len(left) == len(right)
            and all(tree_exact(a, b) for a, b in zip(left, right, strict=True))
        )
    return left == right


class _IndexerKVPool:
    """Minimal page-64 pool exposing production index-K cache methods."""

    def __init__(self, cache: Any):
        self.cache = cache
        self.page_size = 64
        self.index_head_dim = 128
        self.quant_block_size = 128

    def invalidate_index_buffer_for_layer(self, layer_id: int) -> None:
        del layer_id

    def _is_layer_owned(self, layer_id: int) -> bool:
        del layer_id
        return True

    def get_index_k_with_scale_buffer(self, layer_id: int) -> Any:
        del layer_id
        return self.cache


class Task11ProductionRegion:
    """Own the exact local DSA Indexer ABI, kernels, streams, and cache."""

    def __init__(self, m: int):
        if m not in (16, 32):
            raise ValueError("Task 11 supports only decode M16 and M32")

        import deep_gemm
        import torch
        from sglang.srt.layers.attention.dsa.triton_kernel import act_quant
        from sglang.srt.layers.layernorm import LayerNorm
        from sglang.srt.layers.linear import ReplicatedLinear
        from sglang.srt.layers.rotary_embedding import get_rope_wrapper
        from sglang.srt.model_executor.forward_batch_info import ForwardMode
        from sglang.srt.model_executor.forward_context import (
            ForwardContext,
            set_forward_context,
        )
        from sglang.srt.runtime_context import get_context, get_parallel

        self.torch = torch
        self.deep_gemm = deep_gemm
        self.m = m
        self.hidden = 6144
        self.output = 160
        self.q_lora_rank = 2048
        self.q_output = 4096
        self.heads = 32
        self.head_dim = 128
        self.rope_dim = 64
        self.page_size = 64
        self.pages_per_request = 64
        self.context_length = self.pages_per_request * self.page_size
        self.layer_id = 3
        self.prefix = "model.layers.3.self_attn.indexer"
        self.device = torch.device("cuda", 0)
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(2026073000 + m)

        self.x = torch.randn(
            (m, self.hidden),
            dtype=torch.bfloat16,
            device=self.device,
            generator=self.generator,
        )
        self.q_lora = torch.randn(
            (m, self.q_lora_rank),
            dtype=torch.bfloat16,
            device=self.device,
            generator=self.generator,
        )
        self.wk_weight = torch.randn(
            (self.output, self.hidden),
            dtype=torch.bfloat16,
            device=self.device,
            generator=self.generator,
        )
        self.wq_weight = torch.randn(
            (self.q_output, self.q_lora_rank),
            dtype=torch.bfloat16,
            device=self.device,
            generator=self.generator,
        )

        total_pages = m * self.pages_per_request
        key = torch.randn(
            (total_pages, self.page_size, 1, self.head_dim),
            dtype=torch.bfloat16,
            device=self.device,
            generator=self.generator,
        ).to(torch.float8_e4m3fn)
        scales = torch.linspace(
            0.5,
            2.5,
            total_pages * self.page_size,
            dtype=torch.float32,
            device=self.device,
        ).view(total_pages, self.page_size, 1, 1)
        cache = torch.empty(
            (
                total_pages,
                self.page_size * (self.head_dim + 4),
            ),
            dtype=torch.uint8,
            device=self.device,
        )
        scale_offset = self.page_size * self.head_dim
        cache[:, :scale_offset].copy_(
            key.view(torch.uint8).reshape(total_pages, scale_offset)
        )
        cache[:, scale_offset:].copy_(
            scales.view(torch.uint8).reshape(total_pages, self.page_size * 4)
        )
        self.cache = cache
        self.base_cache = cache.clone()
        self.page_table = torch.arange(
            total_pages, dtype=torch.int32, device=self.device
        ).view(m, self.pages_per_request)
        self.seq_lens = torch.full(
            (m,),
            self.context_length,
            dtype=torch.int32,
            device=self.device,
        )
        self.positions = (self.seq_lens - 1).to(torch.int64)
        last_pages = self.page_table[:, -1].to(torch.int64)
        self.out_cache_loc = last_pages * self.page_size + (self.page_size - 1)

        pool = _IndexerKVPool(cache)
        self.attn_backend = SimpleNamespace(
            token_to_kv_pool=pool,
            req_to_token_pool=None,
        )
        self._previous_forward_context = set_forward_context(
            ForwardContext(attn_backend=self.attn_backend)
        )
        self.forward_batch = SimpleNamespace(
            out_cache_loc=self.out_cache_loc,
            attn_cp_metadata=None,
            forward_mode=ForwardMode.DECODE,
        )

        with get_context().override_server_args(device="cuda"):
            rotary_emb = get_rope_wrapper(
                self.rope_dim,
                rotary_dim=self.rope_dim,
                max_position=1_048_576,
                base=8_000_000.0,
                rope_scaling=None,
                is_neox_style=False,
                device="cuda",
            ).to(self.device)
        layer_norm = LayerNorm(self.head_dim, eps=1e-6, dtype=torch.float32).to(
            self.device
        )

        with get_parallel().override(tp_size=1, tp_rank=0):
            wq_b = ReplicatedLinear(
                self.q_lora_rank,
                self.q_output,
                bias=False,
                quant_config=None,
                params_dtype=torch.bfloat16,
                prefix=f"{self.prefix}.wq_b",
            ).to(self.device)
            wk_weights_proj = ReplicatedLinear(
                self.hidden,
                self.output,
                bias=False,
                quant_config=None,
                params_dtype=torch.bfloat16,
                prefix=f"{self.prefix}.wk_weights_proj",
            ).to(self.device)
        wq_b.weight.data.copy_(self.wq_weight)
        wk_weights_proj.weight.data.copy_(self.wk_weight)

        from sglang.srt.layers.attention.dsa.dsa_indexer import Indexer

        indexer = Indexer.__new__(Indexer)
        torch.nn.Module.__init__(indexer)
        indexer.n_heads = self.heads
        indexer.head_dim = self.head_dim
        indexer.rope_head_dim = self.rope_dim
        indexer.block_size = 128
        indexer.scale_fmt = "ue8m0"
        indexer.softmax_scale = self.head_dim**-0.5
        indexer.use_dsa_indexer_fusion = True
        indexer.dsa_enable_prefill_cp = False
        indexer.alt_stream = torch.cuda.Stream(device=self.device)
        indexer.k_norm = layer_norm
        indexer.rotary_emb = rotary_emb
        indexer.wq_b = wq_b
        indexer.wk_weights_proj = wk_weights_proj
        self.indexer = indexer
        self.act_quant = act_quant
        self._q_raw = self.indexer.wq_b(self.q_lora)[0].view(
            -1, self.heads, self.head_dim
        )
        self.schedule_metadata = deep_gemm.get_paged_mqa_logits_metadata(
            self.seq_lens.unsqueeze(-1),
            self.page_size,
            torch.cuda.get_device_properties(self.device).multi_processor_count,
        )
        torch.cuda.synchronize(self.device)

    def close(self) -> None:
        from sglang.srt.model_executor.forward_context import (
            set_forward_context,
        )

        set_forward_context(self._previous_forward_context)

    def reset_cache(self, *, valid_history: bool) -> None:
        if valid_history:
            self.cache.copy_(self.base_cache)
        else:
            self.cache.fill_(0xA5)

    def run_projection(self) -> Any:
        return self.indexer.wk_weights_proj(self.x)[0]

    def run_projection_split(self) -> tuple[Any, Any]:
        kw = self.run_projection()
        return kw.split([self.head_dim, self.heads], dim=-1)

    def run_k_store_gates(self) -> dict[str, Any]:
        from sglang.jit_kernel.dsv4 import (
            fused_q_indexer_rope_first_quant,
        )

        key, weights_raw = self.run_projection_split()
        self.indexer._fused_k_prepare_and_store(
            key,
            self.positions,
            self.forward_batch,
            self.layer_id,
            self.act_quant,
        )
        q_fp8, weights = fused_q_indexer_rope_first_quant(
            self._q_raw.contiguous(),
            weights_raw,
            self.indexer.softmax_scale * self.heads**-0.5,
            self.indexer._indexer_cos_sin_cache,
            self.positions,
        )
        return {
            "q_fp8": q_fp8,
            "weights": weights,
            "index_k_cache": self.cache,
        }

    def run_prepare(self, *, dual_stream: bool) -> dict[str, Any]:
        q_fp8, weights = self.indexer._fused_q_prepare_and_store(
            self.x,
            self.q_lora,
            self.positions,
            self.forward_batch,
            self.layer_id,
            self.act_quant,
            enable_dual_stream=dual_stream,
        )
        return {
            "q_fp8": q_fp8,
            "weights": weights,
            "index_k_cache": self.cache,
        }

    def run_score_topk(self, *, dual_stream: bool) -> dict[str, Any]:
        from sgl_kernel import fast_topk_v2

        prepared = self.run_prepare(dual_stream=dual_stream)
        logits = self.deep_gemm.fp8_paged_mqa_logits(
            prepared["q_fp8"].unsqueeze(1),
            self.cache.view(
                self.cache.shape[0],
                self.page_size,
                1,
                self.head_dim + 4,
            ),
            prepared["weights"].squeeze(2),
            self.seq_lens.unsqueeze(-1),
            self.page_table,
            self.schedule_metadata,
            self.context_length,
            False,
        )
        topk = fast_topk_v2(logits, self.seq_lens, 2048)
        return {
            "q_fp8": prepared["q_fp8"],
            "weights": prepared["weights"],
            "index_k_cache": self.cache,
            "logits": logits,
            "topk": topk,
        }

    def boundary(self, name: str, *, graph_mode: bool) -> Callable[[], Any]:
        functions: dict[str, Callable[[], Any]] = {
            "projection": self.run_projection,
            "projection_split": self.run_projection_split,
            "k_store_gates": self.run_k_store_gates,
            "prepare": lambda: self.run_prepare(dual_stream=not graph_mode),
            "score_topk": lambda: self.run_score_topk(dual_stream=not graph_mode),
        }
        try:
            return functions[name]
        except KeyError as exc:
            raise ValueError(f"unknown Task-11 boundary: {name}") from exc

    def manifest(self) -> dict[str, Any]:
        return {
            "m": self.m,
            "prefix": self.prefix,
            "model": "nvidia/GLM-5.2-NVFP4",
            "model_revision": "aec724e8c7b8ee9db3b48c01c320f63f9cdaf8aa",
            "forward_mode": "DECODE",
            "topology": {
                "tp": 1,
                "dp": 1,
                "ep": 1,
                "cp": 1,
                "local_contract_only": True,
            },
            "fusion_enabled": True,
            "lora_policy": "unsupported/fail-closed for fused wk_weights_proj",
            "graph_policy": (
                "production graph split surface disables dual stream; eager "
                "uses the dual-stream max-gated schedule"
            ),
            "wk_weights_prefix": ("model.layers.3.self_attn.indexer.wk_weights_proj"),
            "wk_weight": tensor_meta(self.indexer.wk_weights_proj.weight),
            "x": tensor_meta(self.x),
            "q_lora": tensor_meta(self.q_lora),
            "positions": tensor_meta(self.positions),
            "cache": tensor_meta(self.cache),
            "cache_page_size": self.page_size,
            "cache_history_tokens": self.context_length,
            "out_cache_loc": tensor_meta(self.out_cache_loc),
            "page_table": tensor_meta(self.page_table),
            "alt_stream": int(self.indexer.alt_stream.cuda_stream),
            "default_stream": int(self.torch.cuda.default_stream().cuda_stream),
            "score_callable": "deep_gemm.fp8_paged_mqa_logits",
            "topk_callable": "sgl_kernel.fast_topk_v2",
            "limitation": (
                "synthetic exact-shape BF16 weights; public config only; "
                "not checkpoint-backed or TP8 acceptance"
            ),
        }
