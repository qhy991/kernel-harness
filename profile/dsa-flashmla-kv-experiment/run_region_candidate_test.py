#!/usr/bin/env python3
"""Run SGLang's model-free DSA region test through the custom FlashMLA op."""

from __future__ import annotations

import argparse
import importlib.util
import io
import json
import unittest
from pathlib import Path

import torch


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sglang-root", type=Path, required=True)
    parser.add_argument("--candidate-library", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    torch.ops.load_library(str(args.candidate_library.resolve()))
    import sgl_kernel.flash_mla as flash_mla

    calls = []

    def candidate_flash_mla_with_kvcache(
        q,
        k_cache,
        block_table,
        cache_seqlens,
        head_dim_v,
        tile_scheduler_metadata,
        num_splits,
        softmax_scale=None,
        causal=False,
        descale_q=None,
        descale_k=None,
        is_fp8_kvcache=False,
        indices=None,
        attn_sink=None,
        extra_k_cache=None,
        extra_indices_in_kvcache=None,
        topk_length=None,
        extra_topk_length=None,
    ):
        if descale_q is not None or descale_k is not None:
            raise AssertionError("candidate region test expects BF16 query")
        if softmax_scale is None:
            softmax_scale = q.shape[-1] ** -0.5
        calls.append(
            {
                "q_shape": list(q.shape),
                "k_cache_shape": list(k_cache.shape),
                "indices_shape": list(indices.shape),
                "is_fp8_kvcache": bool(is_fp8_kvcache),
            }
        )
        return torch.ops.sgl_kernel_goal01.fwd_kvcache_mla.default(
            q,
            k_cache,
            head_dim_v,
            cache_seqlens,
            block_table,
            softmax_scale,
            causal,
            tile_scheduler_metadata,
            num_splits,
            is_fp8_kvcache,
            indices,
            attn_sink,
            extra_k_cache,
            extra_indices_in_kvcache,
            topk_length,
            extra_topk_length,
        )

    flash_mla.flash_mla_with_kvcache = candidate_flash_mla_with_kvcache

    test_path = (
        args.sglang_root.resolve()
        / "test/registered/attention/unittests/dsa/test_dsa.py"
    )
    spec = importlib.util.spec_from_file_location("goal01_sglang_test_dsa", test_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {test_path}")
    test_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(test_module)

    suite = unittest.TestSuite(
        [
            test_module.TestDSAAttentionBackendCorrectness(
                "test_sparse_fp8_cuda_graph_decode_case"
            )
        ]
    )
    stream = io.StringIO()
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    payload = {
        "test": (
            "TestDSAAttentionBackendCorrectness."
            "test_sparse_fp8_cuda_graph_decode_case"
        ),
        "success": result.wasSuccessful(),
        "tests_run": result.testsRun,
        "candidate_hit_count": len(calls),
        "observed_calls": calls,
        "runner_output": stream.getvalue(),
        "limitation": (
            "Model-free SGLang cache/projection/backend/metadata lifecycle test; "
            "it synthesizes top-k indices and is not the full GLM-5.2 indexer or "
            "an eight-rank end-to-end serving run."
        ),
    }
    if not calls:
        payload["success"] = False
        payload["candidate_error"] = "custom FlashMLA operator was not reached"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if payload["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
