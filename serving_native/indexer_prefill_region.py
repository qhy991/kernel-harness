"""Complete GLM-5.2 prefill indexer and selected-DSA containing fixtures."""

from __future__ import annotations

from typing import Any, Optional

from serving_native.indexer_score_prefill import (
    IndexerScoreFixture,
    build_inputs as build_score_inputs,
    describe as describe_score,
    run as run_score,
)


class IndexerPrefillRegion:
    """Production producer fusion followed by dense score/top-k and optional DSA."""

    def __init__(self, runtime, score_inputs: dict[str, Any]):
        import deep_gemm
        import torch

        from sglang.srt.layers.attention.dsa.triton_kernel import act_quant
        from sglang.srt.layers.layernorm import LayerNorm
        from sglang.srt.layers.linear import ReplicatedLinear
        from sglang.srt.layers.quantization.fp8 import Fp8Config
        from sglang.srt.layers.quantization.fp8_utils import transform_scale_ue8m0
        from sglang.srt.layers.rotary_embedding import get_rope_wrapper
        from sglang.srt.runtime_context import get_context, get_parallel

        self.runtime = runtime
        self.score_inputs = score_inputs
        self.fixture: IndexerScoreFixture = score_inputs["fixture"]
        self.indexer = self.fixture.indexer
        self.params = runtime.workload.params
        self.include_dsa = runtime.workload.family == "indexer_dsa_prefill"

        hidden = int(self.params["hidden"])
        q_lora_rank = int(self.params["q_lora_rank"])
        heads = int(self.params["heads"])
        head_dim = int(self.params["head_dim"])
        wq_output = heads * head_dim
        wk_output = head_dim + heads
        q_offset = self.fixture.q_offset

        wq_weight_bf16 = torch.randn(
            (wq_output, q_lora_rank),
            device=runtime.device,
            dtype=torch.bfloat16,
            generator=runtime._generator(51),
        )
        wq_weight, wq_scale_blocks = deep_gemm.utils.math.per_block_cast_to_fp8(
            wq_weight_bf16, use_ue8m0=True, gran_k=128
        )
        wq_scale = transform_scale_ue8m0(wq_scale_blocks, mn=wq_output)
        del wq_weight_bf16, wq_scale_blocks
        if wq_scale.dtype != torch.int32:
            raise RuntimeError("indexer wq_b requires packed int32 UE8M0 scales")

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
                params_dtype=torch.bfloat16,
                quant_config=config,
                prefix="model.layers.3.self_attn.indexer.wq_b",
            ).to(runtime.device)
            self.wk_weights_proj = ReplicatedLinear(
                hidden,
                wk_output,
                bias=False,
                params_dtype=torch.bfloat16,
                quant_config=None,
                prefix="model.layers.3.self_attn.indexer.wk_weights_proj",
            ).to(runtime.device)
        self.wq_b.weight.data.copy_(wq_weight)
        self.wq_b.weight_scale_inv = torch.nn.Parameter(
            wq_scale.clone(), requires_grad=False
        )
        self.wk_weights_proj.weight.data.copy_(
            torch.randn(
                (wk_output, hidden),
                device=runtime.device,
                dtype=torch.bfloat16,
                generator=runtime._generator(52),
            )
        )

        layer_norm = LayerNorm(
            head_dim, eps=1e-6, dtype=torch.float32
        ).to(runtime.device)
        with get_context().override_server_args(device="cuda"):
            rotary_emb = get_rope_wrapper(
                64,
                rotary_dim=64,
                max_position=max(self.fixture.seq_lens),
                base=10000,
                rope_scaling=None,
                is_neox_style=False,
                device="cuda",
            ).to(runtime.device)

        self.indexer.n_heads = heads
        self.indexer.head_dim = head_dim
        self.indexer.rope_head_dim = 64
        self.indexer.block_size = 128
        self.indexer.scale_fmt = "ue8m0"
        self.indexer.softmax_scale = head_dim**-0.5
        self.indexer.use_dsa_indexer_fusion = True
        self.indexer.dsa_enable_prefill_cp = False
        self.indexer.cp_size = 1
        self.indexer.alt_stream = torch.cuda.Stream(device=runtime.device)
        self.indexer.k_norm = layer_norm
        self.indexer.rotary_emb = rotary_emb
        self.indexer.wq_b = self.wq_b
        self.indexer.wk_weights_proj = self.wk_weights_proj

        k_prefix = [0]
        for seq_len in self.fixture.seq_lens:
            k_prefix.append(k_prefix[-1] + seq_len)
        positions_cpu: list[int] = []
        cache_locations_cpu: list[int] = []
        for seq_len, extend_len, k_start in zip(
            self.fixture.seq_lens,
            self.fixture.extend_lens,
            k_prefix,
        ):
            local_positions = list(range(seq_len - extend_len, seq_len))
            positions_cpu.extend(local_positions)
            cache_locations_cpu.extend(
                k_start + position for position in local_positions
            )

        self.x = torch.randn(
            (q_offset, hidden),
            device=runtime.device,
            dtype=torch.bfloat16,
            generator=runtime._generator(53),
        )
        self.q_lora = torch.randn(
            (q_offset, q_lora_rank),
            device=runtime.device,
            dtype=torch.bfloat16,
            generator=runtime._generator(54),
        )
        self.positions = torch.tensor(
            positions_cpu, device=runtime.device, dtype=torch.int64
        )
        self.out_cache_loc = torch.tensor(
            cache_locations_cpu, device=runtime.device, dtype=torch.int64
        )
        self.fixture.forward_batch.out_cache_loc = self.out_cache_loc
        self.fixture.forward_batch.attn_cp_metadata = None
        self.act_quant = act_quant

        self.dsa_inputs: Optional[dict[str, Any]] = None
        if self.include_dsa:
            dsa_heads = 64
            dsa_head_dim = 576
            num_pages = self.fixture.k_offset // int(self.params["page_size"])
            self.dsa_inputs = {
                "query": (
                    torch.randn(
                        (q_offset, 1, dsa_heads, dsa_head_dim),
                        device=runtime.device,
                        dtype=torch.float32,
                        generator=runtime._generator(55),
                    )
                    * 0.05
                ).to(torch.float8_e4m3fn),
                "kv_cache": (
                    torch.randn(
                        (
                            num_pages,
                            1,
                            int(self.params["page_size"]),
                            dsa_head_dim,
                        ),
                        device=runtime.device,
                        dtype=torch.float32,
                        generator=runtime._generator(56),
                    )
                    * 0.05
                ).to(torch.float8_e4m3fn),
                "workspace": torch.zeros(
                    256 * 1024 * 1024,
                    dtype=torch.uint8,
                    device=runtime.device,
                ),
                "seq_lens": self.fixture.metadata.get_seqlens_expanded(),
                "max_seq_len": max(self.fixture.seq_lens),
                "sparse_topk": int(self.params["sparse_topk"]),
                "bmm1_scale": (192 + 64) ** -0.5,
            }

    def prepare(self, poison: int = 0xA5) -> None:
        """Poison current-token K/scale bytes outside the timed call."""
        if not 0 <= poison <= 0xFF:
            raise ValueError("poison must fit uint8")
        pool = self.fixture.forward_context.attn_backend.token_to_kv_pool
        cache = pool.get_index_k_with_scale_buffer(0)
        page_size = pool.page_size
        pages = self.out_cache_loc // page_size
        offsets = self.out_cache_loc % page_size
        k_bytes = page_size * pool.index_head_dim
        cache[:, :k_bytes].view(-1, page_size, pool.index_head_dim)[
            pages, offsets
        ] = poison
        cache[:, k_bytes:].view(-1, page_size, 4)[pages, offsets] = poison

    def run(self, budget_override_bytes: Optional[int] = None):
        import flashinfer.decode

        from sglang.srt.layers.attention.dsa.dsa_indexer import Indexer
        from sglang.srt.model_executor.forward_context import forward_context

        with forward_context(self.fixture.forward_context):
            q_fp8, weights = Indexer._fused_q_prepare_and_store(
                self.indexer,
                self.x,
                self.q_lora,
                self.positions,
                self.fixture.forward_batch,
                0,
                self.act_quant,
                enable_dual_stream=True,
            )
        original_q = self.fixture.q_fp8
        original_weights = self.fixture.weights
        self.fixture.q_fp8 = q_fp8
        self.fixture.weights = weights
        try:
            topk_indices = run_score(
                self.score_inputs,
                budget_override_bytes=budget_override_bytes,
            )
        finally:
            self.fixture.q_fp8 = original_q
            self.fixture.weights = original_weights

        observed: dict[str, Any] = {"topk_indices": topk_indices}
        if self.dsa_inputs is not None:
            dsa = self.dsa_inputs
            attention = flashinfer.decode.trtllm_batch_decode_with_kv_cache_mla(
                query=dsa["query"],
                kv_cache=dsa["kv_cache"],
                workspace_buffer=dsa["workspace"],
                qk_nope_head_dim=192,
                kv_lora_rank=512,
                qk_rope_head_dim=64,
                block_tables=topk_indices.unsqueeze(1),
                seq_lens=dsa["seq_lens"],
                max_seq_len=dsa["max_seq_len"],
                sparse_mla_top_k=dsa["sparse_topk"],
                bmm1_scale=dsa["bmm1_scale"],
                backend="trtllm-gen",
            )
            observed["attention"] = (
                attention.squeeze(1)
                if attention.ndim == 4 and attention.shape[1] == 1
                else attention
            )
        return observed

    def run_graph_split(self, budget_override_bytes: Optional[int] = None):
        """Invoke the exact PCG split-op mutation surface.

        The dynamic indexer region is an eager split between graph segments;
        it is intentionally not enclosed in a monolithic CUDA graph here.
        """
        import torch

        from sglang.srt.layers.attention.dsa.dsa_indexer import (
            pcg_dsa_indexer_prefill_split,
        )
        from sglang.srt.model_executor.forward_context import forward_context
        from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import (
            enable_tc_piecewise_cuda_graph,
            set_tc_piecewise_forward_context,
        )

        fixture = self.fixture
        original_budget = fixture.indexer._mqa_logits_budget_bytes[
            fixture.device_index
        ]
        if budget_override_bytes is not None:
            if (
                budget_override_bytes <= 0
                or budget_override_bytes > original_budget
            ):
                raise ValueError(
                    "candidate budget must be positive and no larger than stock"
                )
            fixture.indexer._mqa_logits_budget_bytes[fixture.device_index] = int(
                budget_override_bytes
            )
        topk_result = torch.full(
            (fixture.q_offset, fixture.indexer.index_topk),
            -1,
            dtype=torch.int32,
            device=self.runtime.device,
        )
        try:
            with (
                forward_context(fixture.forward_context),
                set_tc_piecewise_forward_context(
                    fixture.forward_batch,
                    attention_layers=[],
                    quant_config=None,
                    moe_layers=[],
                    moe_fusions=[],
                    dsa_indexers=[fixture.indexer],
                    num_tokens=fixture.q_offset,
                    raw_num_tokens=fixture.q_offset,
                ),
                enable_tc_piecewise_cuda_graph(),
            ):
                pcg_dsa_indexer_prefill_split(
                    layer_id=0,
                    x=self.x,
                    q_lora=self.q_lora,
                    positions=self.positions,
                    topk_result=topk_result,
                )
            return {"topk_indices": topk_result}
        finally:
            fixture.indexer._mqa_logits_budget_bytes[
                fixture.device_index
            ] = original_budget

    def describe(self) -> dict[str, Any]:
        result = describe_score(self.score_inputs)
        result.update(
            {
                "containing_region": (
                    "Indexer._fused_q_prepare_and_store -> "
                    "Indexer._get_topk_ragged"
                    + (
                        " -> flashinfer.decode."
                        "trtllm_batch_decode_with_kv_cache_mla"
                        if self.include_dsa
                        else ""
                    )
                ),
                "hidden_shape": [self.fixture.q_offset, self.params["hidden"]],
                "q_lora_shape": [
                    self.fixture.q_offset,
                    self.params["q_lora_rank"],
                ],
                "q_producer": (
                    "packed-UE8M0 wq_b + BF16 wk_weights_proj + "
                    "fused_q_indexer_rope_first_quant"
                ),
                "k_producer": "fused_k_indexer_norm_rope_store",
                "dual_stream_prepare": (
                    self.runtime.workload.family
                    != "indexer_graph_split_prefill"
                ),
                "dsa_consumer": (
                    "flashinfer TRT-LLM trtllm-gen" if self.include_dsa else None
                ),
                "outer_graph_contract": (
                    "prefill PCG/BCG split op executes this dynamic region eagerly"
                ),
                "split_op_surface": (
                    "sglang.pcg_dsa_indexer_prefill_split"
                    if self.runtime.workload.family
                    == "indexer_graph_split_prefill"
                    else None
                ),
                "producer_stream_contract": (
                    "single-stream inside PCG/BCG split op"
                    if self.runtime.workload.family
                    == "indexer_graph_split_prefill"
                    else "production eager dual-stream fused preparation"
                ),
            }
        )
        return result


def build_inputs(runtime) -> dict[str, Any]:
    score_inputs = build_score_inputs(runtime)
    score_inputs["region"] = IndexerPrefillRegion(runtime, score_inputs)
    return score_inputs
