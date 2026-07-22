"""Checkpoint-free GLM-5.2 DSA backend-class production-ABI fixture.

This reaches ``DeepseekSparseAttnBackend.forward_extend`` with the exact raw
FP8 TRTLLM cache layout. It intentionally stops at the backend boundary: model
projections, live indexer score/top-k, collectives, and scheduler behavior still
require a real checkpoint-backed request.
"""

from __future__ import annotations

import os
from dataclasses import dataclass


CTX = 32768
M = 4096
PREFIX = 28672
TOPK = 2048
PAGE = 64


@dataclass
class BackendFixtureState:
    runner: object
    backend: object
    layer: object

    def run(self, inputs):
        return self.backend.forward_extend(
            inputs["q_nope"],
            inputs["k_nope"],
            inputs["k_nope"],  # value is unused before TRTLLM dispatch
            self.layer,
            inputs["forward_batch"],
            q_rope=inputs["q_rope"],
            k_rope=inputs["k_rope"],
            topk_indices=inputs["topk_physical"],
            cos_sin_cache=inputs["cos_sin_cache"],
            is_neox=False,
        )

    def close(self) -> None:
        override = getattr(self.runner, "_server_args_override", None)
        if override is not None:
            override.restore()


def build_backend_fixture(runtime):
    torch = runtime.torch
    device = runtime.device

    # These are fixed parts of this named workload, not ambient deployment
    # knobs. Set them before importing the DSA backend and test-only runner seam.
    os.environ["SGLANG_FLASHINFER_WORKSPACE_SIZE"] = str(384 * 1024 * 1024)
    os.environ["SGLANG_DSA_FUSE_TOPK"] = "1"

    from sglang.srt.layers.attention.attention_registry import ATTENTION_BACKENDS
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode
    from sglang.test.kits.attention_unittest.attention_methods.dsa_attention import (
        DSAAttentionCase,
        DSAMockModelRunner,
        TinyDSAModelConfig,
    )

    case = DSAAttentionCase(
        name="glm52_dsa_trtllm_prefill_m4096_ctx32768_backend_fixture",
        backend="dsa",
        forward_mode=ForwardMode.EXTEND,
        num_heads=64,
        num_kv_heads=1,
        page_size=PAGE,
        prefix_lens=(PREFIX,),
        extend_lens=(M,),
    )
    model_config = TinyDSAModelConfig(
        num_heads=64,
        num_kv_heads=1,
        head_dim=576,
        hidden_size=6144,
        context_len=CTX,
        qk_nope_head_dim=192,
        qk_rope_head_dim=64,
        kv_lora_rank=512,
        index_topk=TOPK,
    )
    model_config.hf_config.architectures = ["GlmMoeDsaForCausalLM"]
    model_config.hf_config.index_n_heads = 32

    # Construct the test-only ModelRunner seam for all production context and
    # server-arg plumbing, then replace its generic BF16 pool with GLM's raw
    # 576-byte FP8 TRTLLM pool before constructing the backend.
    runner = DSAMockModelRunner(
        case=case,
        model_config=model_config,
        dtype=torch.bfloat16,
        device=str(device),
        max_context_len=CTX,
        head_dim=576,
        disable_cuda_graph=True,
        disable_piecewise_cuda_graph=True,
        dsa_prefill_backend="trtllm",
        dsa_decode_backend="trtllm",
        fp8_kv_cache=False,
    )
    old_pool = runner.token_to_kv_pool
    runner.token_to_kv_pool = None
    del old_pool
    torch.cuda.empty_cache()
    runner.kv_cache_dtype = torch.float8_e4m3fn
    runner.token_to_kv_pool = DSATokenToKVPool(
        size=CTX,
        page_size=PAGE,
        kv_lora_rank=512,
        dtype=torch.float8_e4m3fn,
        qk_rope_head_dim=64,
        layer_num=1,
        device=str(device),
        index_head_dim=128,
        enable_memory_saver=False,
        kv_cache_dim=576,
    )
    if runner.token_to_kv_pool.dsa_kv_cache_store_fp8:
        raise RuntimeError("TRTLLM fixture must use raw 576-byte FP8 cache layout")

    layer = RadixAttention(
        num_heads=64,
        head_dim=576,
        scaling=0.0625,
        num_kv_heads=1,
        layer_id=0,
        v_head_dim=512,
    )
    runner.req_to_token_pool.req_to_token[0, :CTX].copy_(
        torch.arange(PAGE, PAGE + CTX, dtype=torch.int32, device=device)
    )
    forward_batch = ForwardBatch(
        forward_mode=ForwardMode.EXTEND,
        batch_size=1,
        input_ids=torch.zeros(M, dtype=torch.int64, device=device),
        req_pool_indices=torch.tensor([0], dtype=torch.int32, device=device),
        seq_lens=torch.tensor([CTX], dtype=torch.int32, device=device),
        seq_lens_cpu=torch.tensor([CTX], dtype=torch.int32),
        out_cache_loc=torch.arange(
            PAGE + PREFIX, PAGE + CTX, dtype=torch.int64, device=device
        ),
        seq_lens_sum=CTX,
        positions=torch.arange(PREFIX, CTX, dtype=torch.int64, device=device),
        extend_prefix_lens=torch.tensor([PREFIX], dtype=torch.int32, device=device),
        extend_prefix_lens_cpu=[PREFIX],
        extend_seq_lens=torch.tensor([M], dtype=torch.int32, device=device),
        extend_seq_lens_cpu=[M],
        extend_num_tokens=M,
    )

    backend = ATTENTION_BACKENDS["dsa"](runner)
    # FlashInfer documents the TRTLLM-gen workspace as a semaphore buffer that
    # must be zero-initialized before its first use.  Keep that one-time API
    # setup outside the timed forward region.
    if backend.workspace_buffer is None:
        raise RuntimeError("TRTLLM backend did not allocate its workspace")
    backend.workspace_buffer.zero_()
    backend.init_forward_metadata(forward_batch)
    if backend.use_mha or not backend.use_fused_topk:
        raise RuntimeError(
            f"unexpected backend mode: use_mha={backend.use_mha}, "
            f"use_fused_topk={backend.use_fused_topk}"
        )

    # Initialize the prefix portion of the real paged cache outside timing.
    prefix_nope = (
        torch.randn(
            (PREFIX, 1, 512),
            dtype=torch.bfloat16,
            device=device,
            generator=runtime._generator(30),
        )
        * 0.05
    )
    prefix_rope = (
        torch.randn(
            (PREFIX, 1, 64),
            dtype=torch.bfloat16,
            device=device,
            generator=runtime._generator(31),
        )
        * 0.05
    )
    runner.token_to_kv_pool.set_mla_kv_buffer(
        layer,
        torch.arange(PAGE, PAGE + PREFIX, dtype=torch.int64, device=device),
        prefix_nope,
        prefix_rope,
    )
    del prefix_nope, prefix_rope

    rows = torch.arange(M, dtype=torch.int32, device=device)[:, None]
    cols = torch.arange(TOPK, dtype=torch.int32, device=device)[None, :]
    permutation = (cols * 2053 + rows) & (TOPK - 1)
    causal_length = PREFIX + rows + 1
    topk_physical = (permutation * causal_length) // TOPK + PAGE

    inv_freq = 10000.0 ** (
        -torch.arange(0, 64, 2, dtype=torch.float32, device=device) / 64
    )
    frequencies = torch.outer(
        torch.arange(CTX, dtype=torch.float32, device=device), inv_freq
    )
    cos_sin_cache = torch.cat((frequencies.cos(), frequencies.sin()), dim=-1)

    def randn(shape, offset):
        return (
            torch.randn(
                shape,
                dtype=torch.bfloat16,
                device=device,
                generator=runtime._generator(offset),
            )
            * 0.05
        )

    state = BackendFixtureState(runner=runner, backend=backend, layer=layer)
    return {
        "fixture": state,
        "forward_batch": forward_batch,
        "q_nope": randn((M, 64, 512), 32),
        "q_rope": randn((M, 64, 64), 33),
        "k_nope": randn((M, 1, 512), 34),
        "k_rope": randn((M, 1, 64), 35),
        "topk_physical": topk_physical,
        "cos_sin_cache": cos_sin_cache,
    }
