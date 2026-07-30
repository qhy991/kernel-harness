"""Production-shaped GLM-5.2 indexer WK/weights prefill region.

The local host has the model configuration but not the GLM-5.2 checkpoint
weight shards or the eight-GPU acceptance lane.  This module therefore builds
the current SGLang production classes with deterministic synthetic BF16
weights while preserving the exact rank-local M4096 ABI, ReplicatedLinear host
wrapper, fused Q/K preparation kernels, page-64 cache layout, and eager
dual-stream schedule.

All torch and SGLang imports stay inside the CUDA-only constructor so importing
the module remains safe for the GPU-free structural suite.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any, ClassVar


def tensor_meta(tensor: Any) -> dict[str, Any]:
    """Return the pointer/layout facts needed by the reachability manifest."""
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
    """Hash a tensor byte-for-byte outside a timed region."""
    import torch

    raw = tensor.detach().contiguous().view(torch.uint8)
    return hashlib.sha256(raw.cpu().numpy().tobytes()).hexdigest()


def clone_tree(value: Any) -> Any:
    """Clone tensors recursively without changing the timed call itself."""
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
    """Byte-exact recursive tensor comparison used by graph-liveness checks."""
    import torch

    if torch.is_tensor(left):
        return (
            torch.is_tensor(right)
            and left.shape == right.shape
            and left.dtype == right.dtype
            and torch.equal(left, right)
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


class _BackendLinearMethod:
    """LinearMethod-shaped adapter for one explicit candidate BF16 backend."""

    def __init__(self, torch_module: Any, backend: Callable[[Any, Any], Any]):
        self._torch = torch_module
        self.backend = backend

    def apply(self, layer: Any, x: Any, bias: Any = None) -> Any:
        output = self.backend(x, layer.weight)
        if not self._torch.is_tensor(output):
            raise TypeError("wk backend must return one torch.Tensor")
        expected = (*x.shape[:-1], layer.weight.shape[0])
        if tuple(output.shape) != expected:
            raise ValueError(
                f"wk backend returned shape {tuple(output.shape)}, expected {expected}"
            )
        if output.dtype != x.dtype:
            raise ValueError(f"wk backend returned {output.dtype}, expected input dtype {x.dtype}")
        if output.device != x.device:
            raise ValueError(
                f"wk backend returned {output.device}, expected input device {x.device}"
            )
        if bias is not None:
            output = output + bias
        return output


class _IndexerKVPool:
    """Minimal page-64 pool exposing the production index-K cache methods."""

    def __init__(self, cache: Any, page_size: int):
        self.cache = cache
        self.page_size = page_size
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

    def set_index_k_scale_buffer(
        self,
        layer_id: int,
        loc: Any,
        index_k: Any,
        index_k_scale: Any,
    ) -> None:
        del layer_id
        from sglang.srt.layers.attention.dsa.index_buf_accessor import SetKAndS

        SetKAndS.execute(
            pool=self,
            buf=self.cache,
            loc=loc,
            index_k=index_k,
            index_k_scale=index_k_scale,
        )


class Task13ProductionRegion:
    """Own the exact local prefill ABI, modules, cache, and two CUDA streams."""

    REQUIRED_PARAMS: ClassVar[dict[str, Any]] = {
        "m": 4096,
        "hidden": 6144,
        "q_lora_rank": 2048,
        "wq_output": 4096,
        "wk_weights_output": 160,
        "n_heads": 32,
        "head_dim": 128,
        "rope_head_dim": 64,
        "page_size": 64,
        "max_position_embeddings": 1_048_576,
        "rope_theta": 8_000_000.0,
        "rope_type": "default",
        "rope_scaling": None,
        "is_neox_style": False,
        "index_k_norm_type": "layer",
        "layer_norm_eps": 1e-6,
        "fp8_block_size": [128, 128],
        "input_dtype": "bfloat16",
        "wq_weight_dtype": "bfloat16",
        "wk_weight_dtype": "bfloat16",
        "q_output_dtype": "float8_e4m3fn",
        "weights_output_dtype": "float32",
        "cache_dtype": "uint8",
    }

    def __init__(self, params: dict[str, Any], *, seed: int = 2026073000):
        for key, expected in self.REQUIRED_PARAMS.items():
            actual = params.get(key)
            if actual != expected:
                raise ValueError(f"Task 13 fixes {key}={expected!r}, received {actual!r}")

        import torch
        from sglang.srt.layers.attention.dsa.triton_kernel import act_quant
        from sglang.srt.layers.layernorm import LayerNorm
        from sglang.srt.layers.linear import ReplicatedLinear
        from sglang.srt.layers.rotary_embedding import get_rope_wrapper
        from sglang.srt.model_executor.forward_context import (
            ForwardContext,
            set_forward_context,
        )
        from sglang.srt.runtime_context import get_context, get_parallel

        self.torch = torch
        self.params = dict(params)
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.seed = int(seed)
        self.generation = 0
        self.closed = False
        self._proxy_by_backend: dict[int, tuple[Callable[..., Any], Any]] = {}
        self._reference_backend = lambda x, weight: self.torch.nn.functional.linear(x, weight)

        m = params["m"]
        hidden = params["hidden"]
        q_lora_rank = params["q_lora_rank"]
        wq_output = params["wq_output"]
        wk_output = params["wk_weights_output"]
        heads = params["n_heads"]
        head_dim = params["head_dim"]
        rope_dim = params["rope_head_dim"]
        page_size = params["page_size"]

        if wq_output != heads * head_dim:
            raise ValueError("wq_output must equal n_heads * head_dim")
        if wk_output != head_dim + heads:
            raise ValueError("wk_weights_output must equal head_dim + n_heads")

        self.x = torch.empty((m, hidden), dtype=torch.bfloat16, device=self.device)
        self.q_lora = torch.empty((m, q_lora_rank), dtype=torch.bfloat16, device=self.device)
        self.positions = torch.arange(m, dtype=torch.int64, device=self.device)
        self.out_cache_loc = torch.arange(m, dtype=torch.int64, device=self.device)

        pages = (m + page_size - 1) // page_size
        self.index_k_cache = torch.empty(
            (pages, page_size * (head_dim + 4)),
            dtype=torch.uint8,
            device=self.device,
        )
        self.pool = _IndexerKVPool(self.index_k_cache, page_size)
        attention_backend = SimpleNamespace(token_to_kv_pool=self.pool)
        self._previous_forward_context = set_forward_context(
            ForwardContext(attn_backend=attention_backend)
        )
        self.forward_batch = SimpleNamespace(out_cache_loc=self.out_cache_loc)

        self.k_norm = LayerNorm(
            head_dim,
            eps=params["layer_norm_eps"],
            dtype=torch.float32,
        ).to(self.device)
        with get_context().override_server_args(device="cuda"):
            self.rotary_emb = get_rope_wrapper(
                rope_dim,
                rotary_dim=rope_dim,
                max_position=params["max_position_embeddings"],
                base=params["rope_theta"],
                rope_scaling=params["rope_scaling"],
                is_neox_style=params["is_neox_style"],
                device="cuda",
            ).to(self.device)

        self.alt_stream = torch.cuda.Stream(device=self.device)
        prefix = "model.layers.3.self_attn.indexer"
        with get_parallel().override(tp_size=1, tp_rank=0):
            self.wq_b = ReplicatedLinear(
                q_lora_rank,
                wq_output,
                bias=False,
                params_dtype=torch.bfloat16,
                quant_config=None,
                prefix=f"{prefix}.wq_b",
            ).to(self.device)
            self.wk_weights_proj = ReplicatedLinear(
                hidden,
                wk_output,
                bias=False,
                params_dtype=torch.bfloat16,
                quant_config=None,
                prefix=f"{prefix}.wk_weights_proj",
            ).to(self.device)

        self.act_quant = act_quant
        self.inputs = {
            "x": self.x,
            "q_lora": self.q_lora,
            "wq_weight": self.wq_b.weight,
            "wk_weight": self.wk_weights_proj.weight,
            "positions": self.positions,
            "out_cache_loc": self.out_cache_loc,
            "index_k_cache": self.index_k_cache,
        }
        self.regenerate()

    @property
    def reference_backend(self) -> Callable[[Any, Any], Any]:
        return self._reference_backend

    def _generator(self, offset: int) -> Any:
        generator = self.torch.Generator(device=self.device)
        generator.manual_seed(self.seed + self.generation * 1_000_003 + int(offset))
        return generator

    def regenerate(self) -> dict[str, Any]:
        """Change every floating input in place while preserving all pointers."""
        if self.closed:
            raise RuntimeError("Task 13 region is closed")
        self.generation += 1
        self.x.normal_(generator=self._generator(1))
        self.q_lora.normal_(generator=self._generator(2))
        self.wq_b.weight.data.normal_(generator=self._generator(3))
        self.wk_weights_proj.weight.data.normal_(generator=self._generator(4))
        self.index_k_cache.fill_(0xA5)
        return self.inputs

    def prepare_outputs(self, poison: int = 0xA5) -> None:
        if not 0 <= int(poison) <= 255:
            raise ValueError("cache poison must fit uint8")
        self.index_k_cache.fill_(int(poison))

    def _proxy(self, wk_backend: Callable[[Any, Any], Any]) -> Any:
        if not callable(wk_backend):
            raise TypeError("wk_backend must be callable as wk_backend(x, weight)")
        key = id(wk_backend)
        cached = self._proxy_by_backend.get(key)
        if cached is not None and cached[0] is wk_backend:
            return cached[1]

        from sglang.srt.layers.attention.dsa.dsa_indexer import Indexer
        from sglang.srt.layers.linear import ReplicatedLinear
        from sglang.srt.runtime_context import get_parallel

        indexer = Indexer.__new__(Indexer)
        self.torch.nn.Module.__init__(indexer)
        p = self.params
        indexer.n_heads = p["n_heads"]
        indexer.head_dim = p["head_dim"]
        indexer.rope_head_dim = p["rope_head_dim"]
        indexer.block_size = p["fp8_block_size"][1]
        indexer.scale_fmt = "ue8m0"
        indexer.softmax_scale = p["head_dim"] ** -0.5
        indexer.use_dsa_indexer_fusion = True
        indexer.dsa_enable_prefill_cp = False
        indexer.alt_stream = self.alt_stream
        indexer.k_norm = self.k_norm
        indexer.rotary_emb = self.rotary_emb
        indexer.wq_b = self.wq_b
        if wk_backend is self._reference_backend:
            indexer.wk_weights_proj = self.wk_weights_proj
        else:
            with get_parallel().override(tp_size=1, tp_rank=0):
                projection = ReplicatedLinear(
                    p["hidden"],
                    p["wk_weights_output"],
                    bias=False,
                    params_dtype=self.torch.bfloat16,
                    quant_config=None,
                    prefix=("model.layers.3.self_attn.indexer.wk_weights_proj"),
                ).to(self.device)
            # Share the exact production weight allocation instead of copying or
            # transforming it for the candidate path.
            projection._parameters["weight"] = self.wk_weights_proj.weight
            projection.quant_method = _BackendLinearMethod(self.torch, wk_backend)
            indexer.wk_weights_proj = projection
        self._proxy_by_backend[key] = (wk_backend, indexer)
        return indexer

    def run_leaf(self, wk_backend: Callable[[Any, Any], Any] | None = None) -> Any:
        backend = self._reference_backend if wk_backend is None else wk_backend
        return backend(self.x, self.wk_weights_proj.weight)

    def run(
        self,
        inputs: dict[str, Any],
        *,
        wk_backend: Callable[[Any, Any], Any] | None = None,
        enable_dual_stream: bool = True,
    ) -> dict[str, Any]:
        """Invoke the current unbound production method at the fair boundary."""
        if inputs is not self.inputs:
            raise ValueError("Task 13 region requires its original pointer-stable input dict")
        if self.closed:
            raise RuntimeError("Task 13 region is closed")
        from sglang.srt.layers.attention.dsa.dsa_indexer import Indexer

        backend = self._reference_backend if wk_backend is None else wk_backend
        indexer = self._proxy(backend)
        q_fp8, weights = Indexer._fused_q_prepare_and_store(
            indexer,
            self.x,
            self.q_lora,
            self.positions,
            self.forward_batch,
            0,
            self.act_quant,
            enable_dual_stream=enable_dual_stream,
        )
        return {
            "q_fp8": q_fp8,
            "weights": weights,
            "index_k_cache": self.index_k_cache,
        }

    def input_hashes(self) -> dict[str, str]:
        """Fingerprint every immutable production input for mutation checks."""
        return {
            key: tensor_sha256(value)
            for key, value in self.inputs.items()
            if key != "index_k_cache"
        }

    def manifest(self) -> dict[str, Any]:
        return {
            "shape": {
                "m": self.params["m"],
                "n": self.params["wk_weights_output"],
                "k": self.params["hidden"],
            },
            "source_symbol": (
                "sglang.srt.layers.attention.dsa.dsa_indexer.Indexer._fused_q_prepare_and_store"
            ),
            "leaf_source_symbol": (
                "sglang.srt.layers.quantization.unquant.UnquantizedLinearMethod.apply -> torch.nn.functional.linear"
            ),
            "prefix": self.wk_weights_proj.prefix,
            "input": tensor_meta(self.x),
            "weight": tensor_meta(self.wk_weights_proj.weight),
            "wq_input": tensor_meta(self.q_lora),
            "wq_weight": tensor_meta(self.wq_b.weight),
            "positions": tensor_meta(self.positions),
            "out_cache_loc": tensor_meta(self.out_cache_loc),
            "cache": tensor_meta(self.index_k_cache),
            "cache_page_size": self.params["page_size"],
            "cache_record": "128 FP8 bytes + one FP32 scale per token",
            "key_rows": [0, 128],
            "head_gate_rows": [128, 160],
            "current_stream": int(self.torch.cuda.current_stream(self.device).cuda_stream),
            "alternate_stream": int(self.alt_stream.cuda_stream),
            "default_stream": int(self.torch.cuda.default_stream(self.device).cuda_stream),
            "eager_schedule": (
                "alternate:wq_b || current:wk_weights_proj; current:fused_q || alternate:fused_k_norm_rope_cache_store"
            ),
            "frozen_prefill_graph_backend": "disabled",
            "graph_backend_reason": (
                "TP8/DP8/EP8 uses DP attention and DeepEP MoE A2A; both are "
                "prefill graph auto-disable rules in current ServerArgs"
            ),
            "checkpoint_limitation": (
                "exact current classes and ABI with deterministic synthetic "
                "BF16 weights; checkpoint shards and TP8 lane unavailable"
            ),
        }

    def close(self) -> None:
        if self.closed:
            return
        from sglang.srt.model_executor.forward_context import set_forward_context

        self.torch.cuda.current_stream(self.device).wait_stream(self.alt_stream)
        set_forward_context(self._previous_forward_context)
        self.closed = True
