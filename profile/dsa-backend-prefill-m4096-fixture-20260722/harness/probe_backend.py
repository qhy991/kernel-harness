#!/usr/bin/env python3
"""Record one checkpoint-free call through the real DSA backend class."""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path

import torch

from serving_native.runner import Runtime
from serving_native.workloads import as_dict, get_workload


WORKLOAD_NAME = "dsa_backend_prefill_m4096_ctx32768_fixture"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def _tensor(tensor: torch.Tensor) -> dict:
    return {
        "shape": list(tensor.shape),
        "stride": list(tensor.stride()),
        "dtype": str(tensor.dtype),
        "device": str(tensor.device),
        "contiguous": tensor.is_contiguous(),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    workload = get_workload(WORKLOAD_NAME)
    runtime = Runtime(workload)
    try:
        inputs = runtime.build_inputs()
        import flashinfer.decode

        stock_call = flashinfer.decode.trtllm_batch_decode_with_kv_cache_mla
        calls: list[dict] = []

        def traced_call(*call_args, **call_kwargs):
            if call_args:
                raise RuntimeError("expected the SGLang backend to use keyword ABI")
            query = call_kwargs["query"]
            kv_cache = call_kwargs["kv_cache"]
            block_tables = call_kwargs["block_tables"]
            seq_lens = call_kwargs["seq_lens"]
            workspace = call_kwargs["workspace_buffer"]
            stack = [
                {"function": frame.function, "file": str(Path(frame.filename).resolve())}
                for frame in inspect.stack()[1:8]
            ]
            calls.append(
                {
                    "query": _tensor(query),
                    "kv_cache": _tensor(kv_cache),
                    "block_tables": _tensor(block_tables),
                    "seq_lens": _tensor(seq_lens),
                    "seq_lens_min": int(seq_lens.min().item()),
                    "seq_lens_max": int(seq_lens.max().item()),
                    "block_tables_min": int(block_tables.min().item()),
                    "block_tables_max": int(block_tables.max().item()),
                    "workspace": _tensor(workspace),
                    "workspace_bytes": workspace.numel() * workspace.element_size(),
                    "qk_nope_head_dim": call_kwargs["qk_nope_head_dim"],
                    "kv_lora_rank": call_kwargs["kv_lora_rank"],
                    "qk_rope_head_dim": call_kwargs["qk_rope_head_dim"],
                    "max_seq_len": call_kwargs["max_seq_len"],
                    "sparse_mla_top_k": call_kwargs["sparse_mla_top_k"],
                    "bmm1_scale": call_kwargs["bmm1_scale"],
                    "backend": call_kwargs["backend"],
                    "capturing": torch.cuda.is_current_stream_capturing(),
                    "stream": int(torch.cuda.current_stream().cuda_stream),
                    "python_stack": stack,
                }
            )
            return stock_call(*call_args, **call_kwargs)

        flashinfer.decode.trtllm_batch_decode_with_kv_cache_mla = traced_call
        try:
            observed = inputs["fixture"].run(inputs)
            torch.cuda.synchronize(runtime.device)
        finally:
            flashinfer.decode.trtllm_batch_decode_with_kv_cache_mla = stock_call

        if len(calls) != 1:
            raise RuntimeError(f"expected exactly one TRTLLM leaf hit, observed {len(calls)}")
        if calls[0]["backend"] != "trtllm-gen":
            raise RuntimeError(f"unexpected leaf backend: {calls[0]['backend']}")
        if calls[0]["capturing"]:
            raise RuntimeError("fixed prefill fixture unexpectedly ran under CUDA graph capture")
        if tuple(observed.shape) != (4096, 1, 64, 512):
            raise RuntimeError(f"unexpected backend output shape: {tuple(observed.shape)}")
        if observed.dtype != torch.bfloat16 or not torch.isfinite(observed).all().item():
            raise RuntimeError("backend output must be finite BF16")

        backend_path = (
            Path(os.environ["SGLANG_ROOT"])
            / "python/sglang/srt/layers/attention/dsa_backend.py"
        ).resolve()
        metadata = inputs["fixture"].backend.forward_metadata
        result = {
            "schema_version": 1,
            "trace_kind": "checkpoint_free_real_backend_class_hit_counter",
            "scope": (
                "DeepseekSparseAttnBackend.forward_extend through fused RoPE/FP8 "
                "conversion, raw paged KV write, fused physical top-k, and TRTLLM-gen; "
                "model projections, live indexer, collectives, scheduler, and server E2E excluded"
            ),
            "workload": as_dict(workload),
            "entry": {
                "class": type(inputs["fixture"].backend).__name__,
                "source": str(backend_path),
                "source_sha256": _sha256(backend_path),
                "method": "forward_extend",
                "dsa_prefill_impl": inputs["fixture"].backend.dsa_prefill_impl,
                "dsa_decode_impl": inputs["fixture"].backend.dsa_decode_impl,
                "use_mha": inputs["fixture"].backend.use_mha,
                "use_fused_topk": inputs["fixture"].backend.use_fused_topk,
                "kv_cache_dtype": str(inputs["fixture"].backend.kv_cache_dtype),
                "raw_fp8_cache": not inputs["fixture"].backend.dsa_kv_cache_store_fp8,
                "forward_mode": str(inputs["forward_batch"].forward_mode),
                "execution_mode": "eager",
            },
            "entry_inputs": {
                key: _tensor(inputs[key])
                for key in ("q_nope", "q_rope", "k_nope", "k_rope", "topk_physical")
            },
            "metadata": {
                "max_seq_len_q": metadata.max_seq_len_q,
                "max_seq_len_k": metadata.max_seq_len_k,
                "cache_seqlens": _tensor(metadata.cache_seqlens_int32),
                "dsa_cache_seqlens": _tensor(metadata.dsa_cache_seqlens_int32),
                "dsa_cache_seqlens_min": int(metadata.dsa_cache_seqlens_int32.min().item()),
                "dsa_cache_seqlens_max": int(metadata.dsa_cache_seqlens_int32.max().item()),
                "real_page_table": _tensor(metadata.real_page_table),
                "page_table_1": _tensor(metadata.page_table_1),
                "extend_seq_lens": metadata.dsa_extend_seq_lens_list,
            },
            "leaf_hit_count": len(calls),
            "leaf": calls[0],
            "output": _tensor(observed),
            "output_finite": True,
            "runtime": {
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "device_name": torch.cuda.get_device_name(runtime.device),
                "device_uuid": str(torch.cuda.get_device_properties(runtime.device).uuid),
                "compute_capability": list(torch.cuda.get_device_capability(runtime.device)),
                "sm_count": torch.cuda.get_device_properties(runtime.device).multi_processor_count,
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
            },
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        print(json.dumps(result, sort_keys=True), flush=True)
    finally:
        runtime.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
