"""Production-shaped GLM-5.2 FP8 indexer prepare/store region reconstruction."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any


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


class _CandidateWqMethod:
    """Fp8LinearMethod-compatible M16 replacement with stock M32 fallback."""

    def __init__(self, torch_module: Any):
        self.torch = torch_module

    def apply(self, layer: Any, x: Any, bias: Any = None) -> Any:
        from sglang.kernels.ops.quantization.fp8_kernel import (
            sglang_per_token_group_quant_fp8,
            w8a8_block_fp8_matmul_deepgemm,
        )
        from serving_native.candidates.indexer_wq_b_packed import (
            run_indexer_wq_b_packed,
        )

        input_2d = x.view(-1, x.shape[-1])
        q_input, x_scale = sglang_per_token_group_quant_fp8(
            input_2d,
            128,
            column_major_scales=True,
            scale_tma_aligned=True,
            scale_ue8m0=True,
        )
        if input_2d.shape[0] != 16:
            out = w8a8_block_fp8_matmul_deepgemm(
                q_input,
                layer.weight,
                x_scale,
                layer.weight_scale_inv,
                [128, 128],
                self.torch.bfloat16,
            )
            if bias is not None:
                out = out + bias
            return out.view(*x.shape[:-1], layer.weight.shape[0])

        out = self.torch.empty(
            (input_2d.shape[0], layer.weight.shape[0]),
            device=input_2d.device,
            dtype=input_2d.dtype,
        )
        if not run_indexer_wq_b_packed(
            q_input,
            layer.weight,
            x_scale,
            layer.weight_scale_inv,
            out,
        ):
            out = w8a8_block_fp8_matmul_deepgemm(
                q_input,
                layer.weight,
                x_scale,
                layer.weight_scale_inv,
                [128, 128],
                self.torch.bfloat16,
            )
        if bias is not None:
            out = out + bias
        return out.view(*x.shape[:-1], layer.weight.shape[0])


class IndexerRegion:
    """Own the exact modules and tensors consumed by the fused indexer method."""

    def __init__(self, runtime: Any):
        import deep_gemm

        from sglang.srt.layers.attention.dsa.triton_kernel import act_quant
        from sglang.srt.layers.layernorm import LayerNorm
        from sglang.srt.layers.linear import ReplicatedLinear
        from sglang.srt.layers.quantization.fp8 import Fp8Config
        from sglang.srt.layers.quantization.fp8_utils import transform_scale_ue8m0
        from sglang.srt.layers.rotary_embedding import get_rope_wrapper
        from sglang.srt.model_executor.forward_context import (
            ForwardContext,
            set_forward_context,
        )
        from sglang.srt.runtime_context import get_context, get_parallel

        self.runtime = runtime
        self.torch = runtime.torch
        self.params = runtime.workload.params
        p = self.params
        m = p["m"]
        hidden = p["hidden"]
        q_lora_rank = p["q_lora_rank"]
        wq_output = p["wq_output"]
        wk_output = p["wk_weights_output"]
        heads = p["n_heads"]
        head_dim = p["head_dim"]
        page_size = p["page_size"]
        if wq_output != heads * head_dim:
            raise RuntimeError("indexer wq_b output must equal n_heads * head_dim")
        if wk_output != head_dim + heads:
            raise RuntimeError(
                "indexer wk_weights output must equal head_dim + n_heads"
            )
        if page_size != 64 or p["fp8_block_size"] != [128, 128]:
            raise RuntimeError(
                "the CUDA fused indexer path fixes page/block size to 64/128"
            )

        self.inputs: dict[str, Any] = {
            "x": self.torch.randn(
                (m, hidden),
                device=runtime.device,
                dtype=self.torch.bfloat16,
                generator=runtime._generator(14),
            ),
            "q_lora": self.torch.randn(
                (m, q_lora_rank),
                device=runtime.device,
                dtype=self.torch.bfloat16,
                generator=runtime._generator(15),
            ),
            "positions": self.torch.arange(
                m, device=runtime.device, dtype=self.torch.int64
            ),
            "out_cache_loc": self.torch.arange(
                m, device=runtime.device, dtype=self.torch.int64
            ),
        }
        wq_weight_bf16 = self.torch.randn(
            (wq_output, q_lora_rank),
            device=runtime.device,
            dtype=self.torch.bfloat16,
            generator=runtime._generator(16),
        )
        wq_weight, wq_scale_blocks = deep_gemm.utils.math.per_block_cast_to_fp8(
            wq_weight_bf16, use_ue8m0=True, gran_k=128
        )
        wq_scale = transform_scale_ue8m0(wq_scale_blocks, mn=wq_output)
        del wq_weight_bf16, wq_scale_blocks
        if wq_scale.dtype != self.torch.int32:
            raise RuntimeError("indexer wq_b weight requires packed int32 UE8M0")

        wk_weight = self.torch.randn(
            (wk_output, hidden),
            device=runtime.device,
            dtype=self.torch.bfloat16,
            generator=runtime._generator(17),
        )
        num_pages = (m + page_size - 1) // page_size
        index_k_cache = self.torch.empty(
            (num_pages, page_size * (head_dim + 4)),
            device=runtime.device,
            dtype=self.torch.uint8,
        )
        self.inputs["index_k_cache"] = index_k_cache

        pool = _IndexerKVPool(index_k_cache, page_size)
        previous_context = set_forward_context(
            ForwardContext(
                attn_backend=SimpleNamespace(token_to_kv_pool=pool)
            )
        )
        self._previous_forward_context = previous_context
        self._forward_context_installed = True
        self.forward_batch = SimpleNamespace(
            out_cache_loc=self.inputs["out_cache_loc"]
        )
        self.layer_norm = LayerNorm(
            head_dim, eps=p["layer_norm_eps"], dtype=self.torch.float32
        ).to(runtime.device)
        with get_context().override_server_args(device="cuda"):
            self.rotary_emb = get_rope_wrapper(
                p["rope_head_dim"],
                rotary_dim=p["rope_head_dim"],
                max_position=p["max_position_embeddings"],
                base=p["rope_theta"],
                rope_scaling=p["rope_scaling"],
                is_neox_style=p["is_neox_style"],
                device="cuda",
            ).to(runtime.device)
        self.alt_stream = self.torch.cuda.Stream(device=runtime.device)
        self.act_quant = act_quant
        self.sm_count = deep_gemm.get_num_sms()

        def make_wq():
            config = Fp8Config(
                is_checkpoint_fp8_serialized=True,
                activation_scheme="dynamic",
                weight_block_size=[128, 128],
            )
            layer = ReplicatedLinear(
                q_lora_rank,
                wq_output,
                bias=False,
                params_dtype=self.torch.bfloat16,
                quant_config=config,
                prefix="model.layers.3.self_attn.indexer.wq_b",
            ).to(runtime.device)
            layer.weight.data.copy_(wq_weight)
            layer.weight_scale_inv = self.torch.nn.Parameter(
                wq_scale.clone(), requires_grad=False
            )
            return layer

        # A serving worker has initialized TP before constructing these
        # replicated linears. This rank-local workload supplies the equivalent
        # topology through SGLang's scoped test hook.
        with get_parallel().override(tp_size=1, tp_rank=0):
            self.stock_wq = make_wq()
            self.candidate_wq = make_wq()
            self.wk_weights_proj = ReplicatedLinear(
                hidden,
                wk_output,
                bias=False,
                params_dtype=self.torch.bfloat16,
                quant_config=None,
                prefix="model.layers.3.self_attn.indexer.wk_weights_proj",
            ).to(runtime.device)
        self.candidate_wq.quant_method = _CandidateWqMethod(self.torch)

        self.wk_weights_proj.weight.data.copy_(wk_weight)
        self.stock_indexer = self._make_indexer(self.stock_wq)
        self.candidate_indexer = self._make_indexer(self.candidate_wq)

    def _make_indexer(self, wq_b: Any) -> Any:
        from sglang.srt.layers.attention.dsa.dsa_indexer import Indexer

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
        indexer.sm_count = self.sm_count
        indexer.k_norm = self.layer_norm
        indexer.rotary_emb = self.rotary_emb
        indexer.wq_b = wq_b
        indexer.wk_weights_proj = self.wk_weights_proj
        return indexer

    def prepare(self, cache_poison: int = 0xA5) -> None:
        if not 0 <= cache_poison <= 0xFF:
            raise ValueError("cache poison must fit uint8")
        self.inputs["index_k_cache"].fill_(cache_poison)

    def run(self, *, candidate: bool) -> dict[str, Any]:
        from sglang.srt.layers.attention.dsa.dsa_indexer import Indexer

        indexer = self.candidate_indexer if candidate else self.stock_indexer
        q_fp8, weights = Indexer._fused_q_prepare_and_store(
            indexer,
            self.inputs["x"],
            self.inputs["q_lora"],
            self.inputs["positions"],
            self.forward_batch,
            0,
            self.act_quant,
            enable_dual_stream=True,
        )
        cache = self.inputs["index_k_cache"]
        cache_k_bytes = self.params["page_size"] * self.params["head_dim"]
        return {
            "q_fp8": q_fp8,
            "weights": weights,
            # out_cache_loc is the contiguous [0, M) range in this fixed
            # workload. The production page layout stores all K bytes first,
            # then all FP32 scale bytes. Observe exactly the written rows in
            # both planes; unused rows M...63 intentionally retain poison.
            "index_k_cache_written": cache[:, :cache_k_bytes]
            .view(-1, self.params["head_dim"])[: self.params["m"]],
            "index_k_scale_written": cache[:, cache_k_bytes:]
            .view(-1, 4)[: self.params["m"]],
        }

    def close(self) -> None:
        if self._forward_context_installed:
            from sglang.srt.model_executor.forward_context import set_forward_context

            set_forward_context(self._previous_forward_context)
            self._forward_context_installed = False
