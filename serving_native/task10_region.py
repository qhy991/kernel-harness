"""Checkpoint-shaped Task 10 C4Indexer region for local B200 evidence.

The host has no GLM-5.2 weight shards or TP8 lane.  This module therefore
constructs the exact production classes and tensor ABI with deterministic
synthetic weights.  It executes the real FP8 activation quantizer, DeepGEMM
leaf, fused query preparation, paged-MQA score kernel, and sparse top-k
transform.  Only the unrelated compressor cache write is represented by a
single deterministic marker kernel; no result using this reconstruction can
be called checkpoint-backed acceptance.
"""

from __future__ import annotations

import hashlib
from types import SimpleNamespace
from typing import Any, Callable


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


class _TokenPool:
    def __init__(self, cache: Any):
        self.cache = cache

    def get_index_k_with_scale_buffer(self, layer_id: int) -> Any:
        if layer_id != 3:
            raise RuntimeError(f"unexpected layer_id={layer_id}")
        return self.cache


def _make_backend(base: type, pool: _TokenPool, metadata: Any, marker: Any) -> Any:
    class Backend(base):
        def __init__(self):
            super().__init__()
            self.token_to_kv_pool = pool
            self.forward_metadata = metadata
            self.hisparse_coordinator = None
            self.route_trace: list[dict[str, Any]] = []

        def forward_indexer_compressor(
            self,
            *,
            x,
            forward_batch,
            layer_id,
            compressor,
        ):
            del forward_batch, compressor
            import torch

            self.route_trace.append(
                {
                    "stage": "forward_indexer_compressor_marker",
                    "layer_id": int(layer_id),
                    "stream": int(torch.cuda.current_stream().cuda_stream),
                    "capture": bool(torch.cuda.is_current_stream_capturing()),
                }
            )
            marker.copy_(x[:, 0].float())

    return Backend()


class Task10ProductionRegion:
    """Own exact C4Indexer modules, ABI tensors, streams, and score metadata.

    ``allow_prefill`` is an additive Task 12 evidence lane.  The default keeps
    the completed Task 10 M16/M32 decode contract unchanged.
    """

    def __init__(self, m: int, *, allow_prefill: bool = False):
        if m not in (16, 32) and not (allow_prefill and m == 4096):
            raise ValueError(
                "C4Indexer evidence supports Task 10 M16/M32 decode and "
                "Task 12 M4096 prefill only"
            )

        import deep_gemm
        import torch

        from sglang.kernels.ops.attention.deepseek_v4_rope import (
            precompute_freqs_cis,
        )
        from sglang.srt.layers.attention.dsv4.indexer import (
            C4Indexer,
            C4IndexerBackendMixin,
        )
        from sglang.srt.layers.attention.dsv4.metadata import (
            PagedIndexerMetadata,
        )
        from sglang.srt.layers.linear import ReplicatedLinear
        from sglang.srt.layers.quantization.fp8 import Fp8Config
        from sglang.srt.layers.quantization.fp8_utils import (
            transform_scale_ue8m0,
        )
        from sglang.srt.model_executor.forward_batch_info import ForwardMode
        from sglang.srt.runtime_context import get_parallel

        self.torch = torch
        self.m = m
        self.phase = "prefill" if allow_prefill else "decode"
        self.n = 4096
        self.k = 2048
        self.hidden = 6144
        self.heads = 32
        self.head_dim = 128
        self.device = torch.device("cuda", 0)
        self.prefix = "model.layers.3.self_attn.indexer"
        self.wq_prefix = f"{self.prefix}.wq_b"
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(2026072900 + m)

        self.x = torch.ones(
            (m, self.hidden),
            dtype=torch.bfloat16,
            device=self.device,
        )
        self.q_lora = torch.randn(
            (m, self.k),
            dtype=torch.bfloat16,
            device=self.device,
            generator=self.generator,
        )
        self.positions = torch.arange(
            m, dtype=torch.int64, device=self.device
        )

        weight_bf16 = torch.randn(
            (self.n, self.k),
            dtype=torch.bfloat16,
            device=self.device,
            generator=self.generator,
        )
        weight_fp8, scale_blocks = deep_gemm.utils.math.per_block_cast_to_fp8(
            weight_bf16, use_ue8m0=True, gran_k=128
        )
        weight_scale = transform_scale_ue8m0(scale_blocks, mn=self.n)
        del weight_bf16, scale_blocks
        if weight_scale.dtype != torch.int32:
            raise RuntimeError("weight scales are not packed int32 UE8M0")

        quant_config = Fp8Config(
            is_checkpoint_fp8_serialized=True,
            activation_scheme="dynamic",
            weight_block_size=[128, 128],
        )

        with get_parallel().override(tp_size=1, tp_rank=0):
            wq_b = ReplicatedLinear(
                self.k,
                self.n,
                bias=False,
                quant_config=quant_config,
                params_dtype=torch.bfloat16,
                prefix=self.wq_prefix,
            ).to(self.device)
            weights_proj = ReplicatedLinear(
                self.hidden,
                self.heads,
                bias=False,
                quant_config=None,
                params_dtype=torch.bfloat16,
                prefix=f"{self.prefix}.weights_proj",
            ).to(self.device)
        wq_b.weight.data.copy_(weight_fp8)
        wq_b.weight_scale_inv = torch.nn.Parameter(
            weight_scale.clone(), requires_grad=False
        )
        # Positive deterministic head weights plus unique cache scales avoid
        # sparse-top-k ties while retaining the exact production kernels.
        weights_proj.weight.data.fill_(1.0 / self.hidden)

        freqs_cis = precompute_freqs_cis(
            dim=64,
            seqlen=4096,
            original_seq_len=4096,
            base=8_000_000,
            factor=1.0,
            beta_fast=32,
            beta_slow=1,
        ).to(self.device)

        c4 = C4Indexer.__new__(C4Indexer)
        torch.nn.Module.__init__(c4)
        c4.layer_id = 3
        c4.dim = self.hidden
        c4.n_heads = self.heads
        c4.n_local_heads = self.heads
        c4.head_dim = self.head_dim
        c4.rope_head_dim = 64
        c4.index_topk = 512
        c4.q_lora_rank = self.k
        c4.softmax_scale = self.head_dim**-0.5
        c4.wq_b = wq_b
        c4.weights_proj = weights_proj
        c4.compressor = SimpleNamespace(
            evidence_only_marker=(
                "complete checkpoint unavailable; unrelated compressor cache "
                "write is represented by one deterministic marker kernel"
            )
        )
        c4.rotary_emb = None
        c4.freqs_cis = freqs_cis
        c4.weight_scale = c4.softmax_scale * self.heads**-0.5
        c4.use_fp4_indexer = False
        self.alt_streams = [
            torch.cuda.Stream(device=self.device),
            torch.cuda.Stream(device=self.device),
        ]
        c4.alt_streams = self.alt_streams
        self.c4 = c4

        # The C4 cache is page-64 after original page-256 compression.
        pages = 32
        # Give every cache position a deterministic distinct FP8 vector plus
        # a unique FP32 scale.  Reusing one key vector makes an entire query
        # row negative together and therefore creates thousands of equal
        # ReLU-zero scores; distinct vectors leave far more than top-k
        # positive, non-tied scores for every synthetic query row.
        key = torch.randn(
            (pages, 64, 1, self.head_dim),
            dtype=torch.bfloat16,
            device=self.device,
            generator=self.generator,
        ).to(torch.float8_e4m3fn)
        scales = torch.linspace(
            0.5,
            2.5,
            pages * 64,
            dtype=torch.float32,
            device=self.device,
        ).view(pages, 64, 1, 1)
        cache = torch.empty(
            (pages, 64 * (self.head_dim + 4)),
            dtype=torch.uint8,
            device=self.device,
        )
        # Production's flattened page ABI stores the complete 64x128 FP8
        # payload first and the 64 FP32 scales afterward.  The public
        # [page,64,1,132] view is an allocation shape, not an interleaved
        # per-token record layout.
        scale_offset = 64 * self.head_dim
        cache[:, :scale_offset].copy_(
            key.view(torch.uint8).reshape(pages, scale_offset)
        )
        cache[:, scale_offset:].copy_(
            scales.view(torch.uint8).reshape(pages, 64 * 4)
        )
        self.cache = cache

        page_table = torch.arange(
            pages, dtype=torch.int32, device=self.device
        ).repeat(m, 1)
        c4_seq_lens = torch.full(
            (m,), pages * 64, dtype=torch.int32, device=self.device
        )
        indexer_metadata = PagedIndexerMetadata(
            page_size=256,
            page_table=page_table,
            c4_seq_lens=c4_seq_lens,
        )
        self.indexer_metadata = indexer_metadata
        self.page_table = page_table
        self.c4_seq_lens = c4_seq_lens
        sparse_page_indices = torch.full(
            (m, 512), -1, dtype=torch.int32, device=self.device
        )
        core_metadata = SimpleNamespace(
            positions=self.positions,
            page_table=page_table,
            c4_sparse_page_indices=sparse_page_indices,
            c4_sparse_raw_indices=None,
        )
        metadata = SimpleNamespace(
            indexer_metadata=indexer_metadata,
            core_metadata=core_metadata,
        )
        self.marker = torch.empty((m,), dtype=torch.float32, device=self.device)
        self.backend = _make_backend(
            C4IndexerBackendMixin,
            _TokenPool(cache),
            metadata,
            self.marker,
        )
        self.forward_batch = SimpleNamespace(
            forward_mode=(
                ForwardMode.EXTEND if allow_prefill else ForwardMode.DECODE
            )
        )
        self.sparse_page_indices = sparse_page_indices
        self.q_lora_ready = torch.cuda.Event()
        self._precomputed_weights = self.c4.compute_weights(
            self.x, skip_scale=True
        )
        self._stock_w8a8_linear = (
            self.c4.wq_b.quant_method.w8a8_block_fp8_linear
        )
        torch.cuda.synchronize(self.device)

    def reset_outputs(self) -> None:
        self.sparse_page_indices.fill_(-1)
        self.marker.fill_(float("nan"))

    def leaf_inputs(self) -> dict[str, Any]:
        from sglang.kernels.ops.quantization.fp8_kernel import (
            sglang_per_token_group_quant_fp8,
        )

        x_fp8, x_scale = sglang_per_token_group_quant_fp8(
            self.q_lora,
            128,
            column_major_scales=True,
            scale_tma_aligned=True,
            scale_ue8m0=True,
        )
        return {
            "x_fp8": x_fp8,
            "x_scale": x_scale,
            "weight_fp8": self.c4.wq_b.weight,
            "weight_scale": self.c4.wq_b.weight_scale_inv,
            "block_size": [128, 128],
        }

    def run_leaf(self) -> Any:
        from sglang.kernels.ops.quantization.fp8_kernel import (
            w8a8_block_fp8_matmul_deepgemm,
        )

        inputs = self.leaf_inputs()
        return w8a8_block_fp8_matmul_deepgemm(
            inputs["x_fp8"],
            inputs["weight_fp8"],
            inputs["x_scale"],
            inputs["weight_scale"],
            inputs["block_size"],
            self.torch.bfloat16,
        )

    def run_apply(self) -> Any:
        return self.c4.wq_b(self.q_lora)[0]

    def run_compute_q(self) -> tuple[Any, Any]:
        return self.c4.compute_q(
            self.q_lora, self.positions, self._precomputed_weights
        )

    def run_prepare_normal(self) -> tuple[Any, Any]:
        return self.backend._forward_prepare_normal(
            x=self.x,
            q_lora=self.q_lora,
            c4_indexer=self.c4,
            positions=self.positions,
            forward_batch=self.forward_batch,
        )

    def run_prepare_multi_stream(self) -> tuple[Any, Any]:
        self.q_lora_ready.record(self.torch.cuda.current_stream())
        return self.backend._forward_prepare_multi_stream(
            x=self.x,
            q_lora=self.q_lora,
            c4_indexer=self.c4,
            positions=self.positions,
            forward_batch=self.forward_batch,
            alt_streams=self.alt_streams,
            q_lora_ready=self.q_lora_ready,
        )

    def run_full_normal(self) -> dict[str, Any]:
        self.backend.forward_c4_indexer(
            x=self.x,
            q_lora=self.q_lora,
            c4_indexer=self.c4,
            forward_batch=self.forward_batch,
            alt_streams=self.alt_streams,
            enable_multi_stream=False,
            q_lora_ready=None,
        )
        return {
            "sparse_page_indices": self.sparse_page_indices,
            "compressor_marker": self.marker,
        }

    def run_full_multi_stream(self) -> dict[str, Any]:
        self.q_lora_ready.record(self.torch.cuda.current_stream())
        self.backend.forward_c4_indexer(
            x=self.x,
            q_lora=self.q_lora,
            c4_indexer=self.c4,
            forward_batch=self.forward_batch,
            alt_streams=self.alt_streams,
            enable_multi_stream=True,
            q_lora_ready=self.q_lora_ready,
        )
        return {
            "sparse_page_indices": self.sparse_page_indices,
            "compressor_marker": self.marker,
        }

    def run_score_from_prepared(
        self, prepared: tuple[Any, Any]
    ) -> Any:
        import deep_gemm

        query, weights = prepared
        cache = self.cache.view(
            self.cache.shape[0], 64, 1, self.head_dim + 4
        )
        return deep_gemm.fp8_paged_mqa_logits(
            query.unsqueeze(1),
            cache,
            weights.squeeze(2),
            self.c4_seq_lens.unsqueeze(-1),
            self.page_table,
            self.indexer_metadata.deep_gemm_metadata,
            self.indexer_metadata.max_c4_seq_len,
            False,
        )

    def run_with_linear(
        self,
        name: str,
        linear: Callable[..., Any],
    ) -> Any:
        """Run one boundary with a layer-private FP8 linear implementation."""
        method = self.c4.wq_b.quant_method
        previous = method.w8a8_block_fp8_linear
        method.w8a8_block_fp8_linear = linear
        try:
            return self.boundary(name)()
        finally:
            method.w8a8_block_fp8_linear = previous

    def run_stock(self, name: str) -> Any:
        return self.run_with_linear(name, self._stock_w8a8_linear)

    def boundary(self, name: str) -> Callable[[], Any]:
        functions = {
            "leaf": self.run_leaf,
            "apply": self.run_apply,
            "compute_q": self.run_compute_q,
            "prepare_normal": self.run_prepare_normal,
            "prepare_multi_stream": self.run_prepare_multi_stream,
            "full_normal": self.run_full_normal,
            "full_multi_stream": self.run_full_multi_stream,
        }
        try:
            return functions[name]
        except KeyError as exc:
            raise ValueError(f"unknown Task 10 boundary: {name}") from exc

    def manifest(self) -> dict[str, Any]:
        leaf = self.leaf_inputs()
        return {
            "m": self.m,
            "n": self.n,
            "k": self.k,
            "phase": self.phase,
            "prefix": self.wq_prefix,
            "fp4_indexer": self.c4.use_fp4_indexer,
            "caller_q_lora": tensor_meta(self.q_lora),
            "weight": tensor_meta(self.c4.wq_b.weight),
            "weight_scale": tensor_meta(self.c4.wq_b.weight_scale_inv),
            "activation": tensor_meta(leaf["x_fp8"]),
            "activation_scale": tensor_meta(leaf["x_scale"]),
            "weights_projection_prefix": self.c4.weights_proj.prefix,
            "alt_streams": [
                int(stream.cuda_stream) for stream in self.alt_streams
            ],
            "default_stream": int(
                self.torch.cuda.default_stream().cuda_stream
            ),
            "score_callable": "deep_gemm.fp8_paged_mqa_logits",
            "topk_policy": (
                "current default SGLANG_OPT_USE_TOPK_V2=1 selects "
                "topk_transform_512_v2 for decode because raw_indices is None"
            ),
            "limitation": (
                "synthetic exact-shape weights; unrelated compressor cache "
                "write represented by deterministic marker; not checkpoint-backed"
            ),
        }
