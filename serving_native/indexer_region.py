"""Production-shaped GLM-5.2 decode indexer and DSA containing regions."""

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


class IndexerContainingRegion:
    """Own the exact rank-local modules and tensors around score/top-k."""

    def __init__(self, runtime: Any):
        import deep_gemm

        from sglang.jit_kernel.dsv4.topk import plan_topk_v2
        from sglang.srt.layers.attention.dsa.triton_kernel import act_quant
        from sglang.srt.layers.attention.dsa.utils import (
            fp8_mqa_logits_make_fused_kv,
        )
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
        batch = p["batch"]
        hidden = p["hidden"]
        q_lora_rank = p["q_lora_rank"]
        wq_output = p["wq_output"]
        wk_output = p["wk_weights_output"]
        heads = p["index_heads"]
        head_dim = p["index_head_dim"]
        context = p["context"]
        page_size = p["page_size"]
        if wq_output != heads * head_dim:
            raise RuntimeError("indexer wq_b output must equal heads * head_dim")
        if wk_output != head_dim + heads:
            raise RuntimeError(
                "indexer wk_weights output must equal head_dim + heads"
            )
        if context % page_size or page_size != 64:
            raise RuntimeError("the production paged indexer requires page_size=64")
        if p["fp8_block_size"] != [128, 128]:
            raise RuntimeError("the production indexer uses 128x128 FP8 blocks")

        pages_per_sequence = context // page_size
        num_pages = batch * pages_per_sequence
        block_table = self.torch.arange(
            num_pages, device=runtime.device, dtype=self.torch.int32
        ).view(batch, pages_per_sequence)
        context_lens = self.torch.full(
            (batch,), context, device=runtime.device, dtype=self.torch.int32
        )
        out_cache_loc = (
            self.torch.arange(
                batch, device=runtime.device, dtype=self.torch.int64
            )
            * context
            + (context - 1)
        )

        # Reconstruct the long-lived page-64 index-K cache. Values and scales
        # use the exact fused uint8 ABI read by DeepGEMM; the current token in
        # each sequence is overwritten by _fused_q_prepare_and_store.
        kv_seed = self.torch.randn(
            (num_pages, page_size, head_dim),
            device=runtime.device,
            dtype=self.torch.bfloat16,
            generator=runtime._generator(30),
        )
        kv_scale = self.torch.full(
            (num_pages, page_size),
            2.0**-6,
            device=runtime.device,
            dtype=self.torch.float32,
        )
        kv_fp8 = (kv_seed / kv_scale.unsqueeze(-1)).to(
            self.torch.float8_e4m3fn
        )
        kv_fused = fp8_mqa_logits_make_fused_kv(
            kv_fp8, kv_scale, page_size, head_dim
        )
        del kv_seed, kv_fp8, kv_scale
        index_k_cache = kv_fused.view(
            num_pages, page_size * (head_dim + 4)
        )

        self.inputs: dict[str, Any] = {
            "x": self.torch.randn(
                (batch, hidden),
                device=runtime.device,
                dtype=self.torch.bfloat16,
                generator=runtime._generator(31),
            ),
            "q_lora": self.torch.randn(
                (batch, q_lora_rank),
                device=runtime.device,
                dtype=self.torch.bfloat16,
                generator=runtime._generator(32),
            ),
            "positions": self.torch.full(
                (batch,),
                context - 1,
                device=runtime.device,
                dtype=self.torch.int64,
            ),
            "out_cache_loc": out_cache_loc,
            "index_k_cache": index_k_cache,
            "kv_fused": kv_fused.view(
                num_pages, page_size, 1, head_dim + 4
            ),
            "context_lens": context_lens,
            "block_table": block_table,
            "schedule_metadata": deep_gemm.get_paged_mqa_logits_metadata(
                context_lens.unsqueeze(-1),
                page_size,
                deep_gemm.get_num_sms(),
            ),
            "topk_plan": plan_topk_v2(context_lens),
            "max_seq_len": context,
            "topk": p["index_topk"],
            "page_size": page_size,
            "num_sms": deep_gemm.get_num_sms(),
        }

        if p["include_dsa"]:
            dsa_heads = p["dsa_heads"]
            dsa_head_dim = p["dsa_head_dim"]
            self.inputs.update(
                {
                    "dsa_query": (
                        self.torch.randn(
                            (batch, 1, dsa_heads, dsa_head_dim),
                            device=runtime.device,
                            dtype=self.torch.float32,
                            generator=runtime._generator(33),
                        )
                        * 0.05
                    ).to(self.torch.float8_e4m3fn),
                    "dsa_kv_cache": (
                        self.torch.randn(
                            (
                                num_pages,
                                1,
                                page_size,
                                dsa_head_dim,
                            ),
                            device=runtime.device,
                            dtype=self.torch.float32,
                            generator=runtime._generator(34),
                        )
                        * 0.05
                    ).to(self.torch.float8_e4m3fn),
                    "dsa_workspace": self.torch.zeros(
                        256 * 1024 * 1024,
                        dtype=self.torch.uint8,
                        device=runtime.device,
                    ),
                    "dsa_bmm1_scale": dsa_head_dim**-0.5,
                }
            )

        wq_weight_bf16 = self.torch.randn(
            (wq_output, q_lora_rank),
            device=runtime.device,
            dtype=self.torch.bfloat16,
            generator=runtime._generator(35),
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
            generator=runtime._generator(36),
        )

        pool = _IndexerKVPool(index_k_cache, page_size)
        self._previous_forward_context = set_forward_context(
            ForwardContext(attn_backend=SimpleNamespace(token_to_kv_pool=pool))
        )
        self._forward_context_installed = True
        self.forward_batch = SimpleNamespace(out_cache_loc=out_cache_loc)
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

        config = Fp8Config(
            is_checkpoint_fp8_serialized=True,
            activation_scheme="dynamic",
            weight_block_size=[128, 128],
        )
        with get_parallel().override(tp_size=1, tp_rank=0):
            self.wq_b = ReplicatedLinear(
                q_lora_rank,
                wq_output,
                bias=False,
                params_dtype=self.torch.bfloat16,
                quant_config=config,
                prefix="model.layers.3.self_attn.indexer.wq_b",
            ).to(runtime.device)
            self.wk_weights_proj = ReplicatedLinear(
                hidden,
                wk_output,
                bias=False,
                params_dtype=self.torch.bfloat16,
                quant_config=None,
                prefix="model.layers.3.self_attn.indexer.wk_weights_proj",
            ).to(runtime.device)
        self.wq_b.weight.data.copy_(wq_weight)
        self.wq_b.weight_scale_inv = self.torch.nn.Parameter(
            wq_scale.clone(), requires_grad=False
        )
        self.wk_weights_proj.weight.data.copy_(wk_weight)
        self.indexer = self._make_indexer()

    def _make_indexer(self) -> Any:
        from sglang.srt.layers.attention.dsa.dsa_indexer import Indexer

        indexer = Indexer.__new__(Indexer)
        self.torch.nn.Module.__init__(indexer)
        p = self.params
        indexer.n_heads = p["index_heads"]
        indexer.head_dim = p["index_head_dim"]
        indexer.rope_head_dim = p["rope_head_dim"]
        indexer.index_topk = p["index_topk"]
        indexer.block_size = p["fp8_block_size"][1]
        indexer.scale_fmt = "ue8m0"
        indexer.softmax_scale = p["index_head_dim"] ** -0.5
        indexer.use_dsa_indexer_fusion = True
        indexer.dsa_enable_prefill_cp = False
        indexer.alt_stream = self.alt_stream
        indexer.sm_count = self.sm_count
        indexer.k_norm = self.layer_norm
        indexer.rotary_emb = self.rotary_emb
        indexer.wq_b = self.wq_b
        indexer.wk_weights_proj = self.wk_weights_proj
        return indexer

    def prepare(self, cache_poison: int = 0xA5) -> None:
        """Poison only the current-token cache rows outside the timed region."""
        if not 0 <= cache_poison <= 0xFF:
            raise ValueError("cache poison must fit uint8")
        p = self.params
        cache = self.inputs["index_k_cache"]
        pages = self.inputs["out_cache_loc"] // p["page_size"]
        offsets = self.inputs["out_cache_loc"] % p["page_size"]
        k_bytes = p["page_size"] * p["index_head_dim"]
        k_plane = cache[:, :k_bytes].view(
            -1, p["page_size"], p["index_head_dim"]
        )
        scale_plane = cache[:, k_bytes:].view(-1, p["page_size"], 4)
        k_plane[pages, offsets] = cache_poison
        scale_plane[pages, offsets] = cache_poison

    def run(self, *, backend: str) -> Any:
        from sglang.srt.layers.attention.dsa.dsa_indexer import Indexer

        q_fp8, weights = Indexer._fused_q_prepare_and_store(
            self.indexer,
            self.inputs["x"],
            self.inputs["q_lora"],
            self.inputs["positions"],
            self.forward_batch,
            0,
            self.act_quant,
            enable_dual_stream=True,
        )
        score_inputs = dict(self.inputs)
        score_inputs["q_fp8"] = q_fp8
        score_inputs["weights"] = weights.squeeze(-1)
        score_result = self.runtime.run_indexer_score_topk(
            score_inputs, backend=backend
        )
        topk_indices = score_result.observed["topk_indices"]
        observed: dict[str, Any] = {"topk_indices": topk_indices}

        if self.params["include_dsa"]:
            import flashinfer.decode

            attention = flashinfer.decode.trtllm_batch_decode_with_kv_cache_mla(
                query=self.inputs["dsa_query"],
                kv_cache=self.inputs["dsa_kv_cache"],
                workspace_buffer=self.inputs["dsa_workspace"],
                qk_nope_head_dim=192,
                kv_lora_rank=512,
                qk_rope_head_dim=64,
                block_tables=topk_indices.unsqueeze(1),
                seq_lens=self.inputs["context_lens"],
                max_seq_len=self.inputs["max_seq_len"],
                sparse_mla_top_k=self.inputs["topk"],
                bmm1_scale=self.inputs["dsa_bmm1_scale"],
                backend="trtllm-gen",
            )
            observed["attention"] = (
                attention.squeeze(1)
                if attention.ndim == 4 and attention.shape[1] == 1
                else attention
            )
        return observed

    def contract(self) -> dict[str, Any]:
        def tensor_contract(value: Any) -> dict[str, Any]:
            return {
                "shape": list(value.shape),
                "dtype": str(value.dtype),
                "stride": list(value.stride()),
                "device": str(value.device),
            }

        contract = {
            "source_symbol": (
                "Indexer._fused_q_prepare_and_store -> "
                "Indexer._get_topk_paged"
            ),
            "score_backend": "deepgemm",
            "score_mode": "split",
            "topk_transform": "topk_transform_512_v2",
            "graph_mode": "cuda_graph_decode",
            "production_topology": "TP8/DP8/EP8; rank-local M is not divided",
            "batch": self.params["batch"],
            "context": self.params["context"],
            "num_sms": self.inputs["num_sms"],
            "q_lora": tensor_contract(self.inputs["q_lora"]),
            "hidden_states": tensor_contract(self.inputs["x"]),
            "index_k_cache": tensor_contract(self.inputs["kv_fused"]),
            "block_table": tensor_contract(self.inputs["block_table"]),
            "schedule_metadata": tensor_contract(
                self.inputs["schedule_metadata"]
            ),
            "include_dsa": self.params["include_dsa"],
        }
        if self.params["include_dsa"]:
            contract.update(
                {
                    "dsa_backend": "flashinfer TRT-LLM trtllm-gen",
                    "dsa_query": tensor_contract(self.inputs["dsa_query"]),
                    "dsa_kv_cache": tensor_contract(
                        self.inputs["dsa_kv_cache"]
                    ),
                }
            )
        return contract

    def close(self) -> None:
        if self._forward_context_installed:
            from sglang.srt.model_executor.forward_context import set_forward_context

            set_forward_context(self._previous_forward_context)
            self._forward_context_installed = False
