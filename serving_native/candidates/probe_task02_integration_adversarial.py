#!/usr/bin/env python3
"""Adversarial correctness probe for Task 02's production integration.

This is correctness-only.  It exercises the committed SGLang layer-private
runner on structured BF16 inputs, then exercises the exact compiled-N/K
DeepGEMM kernel with packed exponent-byte boundary scales.  It never changes
the process-global PDL or SM-budget controls.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tensor_report(torch, reference, candidate) -> dict[str, object]:
    mismatch = reference.ne(candidate)
    difference = (reference.float() - candidate.float()).abs()
    finite_positions_match = torch.equal(
        torch.isfinite(reference),
        torch.isfinite(candidate),
    )
    return {
        "bitwise": bool(torch.equal(reference, candidate)),
        "dtype": str(candidate.dtype),
        "shape": list(candidate.shape),
        "mismatch_elements": int(mismatch.sum().item()),
        "elements": int(candidate.numel()),
        "max_abs": float(difference.nan_to_num().max().item()),
        "finite_positions_match": bool(finite_positions_match),
        "n_tail_64_bitwise": bool(
            torch.equal(reference[:, -64:], candidate[:, -64:])
        ),
    }


def _signed_i32(word: int) -> int:
    return word if word < (1 << 31) else word - (1 << 32)


def _packed_word(bytes_le: tuple[int, int, int, int]) -> int:
    word = sum(value << (8 * index) for index, value in enumerate(bytes_le))
    return _signed_i32(word)


def _structured_rows(torch, k: int) -> dict[str, object]:
    column = torch.arange(k, device="cuda", dtype=torch.int64)
    ramp = torch.linspace(-4.0, 4.0, k, device="cuda", dtype=torch.float32)
    extreme = torch.where(
        column.remainder(2).eq(0),
        torch.tensor(448.0, device="cuda"),
        torch.tensor(-448.0, device="cuda"),
    )
    boundary_values = torch.tensor(
        [
            0.0,
            2.0**-8,
            -(2.0**-8),
            2.0**-7,
            -(2.0**-7),
            0.5,
            -0.5,
            1.0,
            -1.0,
            447.0,
            -447.0,
            448.0,
            -448.0,
        ],
        device="cuda",
        dtype=torch.float32,
    )
    boundary = boundary_values[column.remainder(boundary_values.numel())]
    return {
        "zero": torch.zeros(k, device="cuda", dtype=torch.bfloat16),
        "ramp": ramp.to(torch.bfloat16),
        "extreme_finite": extreme.to(torch.bfloat16),
        "quantizer_boundary": boundary.to(torch.bfloat16),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    import deep_gemm
    import torch

    from serving_native.runner import Runtime
    from serving_native.workloads import get_workload
    from sglang.kernels.ops.quantization.fp8_kernel import (
        sglang_per_token_group_quant_fp8,
    )
    from sglang.srt.layers.glm52_opt.context import (
        fused_qkv_a_direct_nk_context,
    )
    from sglang.srt.layers.quantization.fp8 import (
        Fp8Config,
        Fp8LinearMethod,
        configure_glm52_fused_qkv_a_prefill_direct_nk,
    )
    from sglang.srt.layers.quantization.fp8_utils import (
        Glm52FusedQkvADecodeDirectNkRunner,
    )
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    if bool(deep_gemm.get_pdl()):
        raise RuntimeError("Task02 adversarial probe requires stock PDL=false")
    initial_num_sms = int(deep_gemm.get_num_sms())
    initial_tc_util = int(deep_gemm.get_tc_util())

    workload = get_workload(
        "linear_fused_qkv_a_fp8_linear_apply_prefill_m4096"
    )
    runtime = Runtime(workload, "eager")
    try:
        inputs = runtime.build_inputs()
        runtime._active_inputs = inputs
        runtime.prepare_inputs(inputs)
        x_bf16 = inputs["x_bf16"]
        original_random = x_bf16.clone()
        weight = inputs["weight_fp8"]
        weight_scale = inputs["weight_scale"]
        weight_scale_snapshot = weight_scale.clone()
        weight_scale_ptr = int(weight_scale.data_ptr())

        config = Fp8Config(
            is_checkpoint_fp8_serialized=True,
            activation_scheme="dynamic",
            weight_block_size=[128, 128],
        )
        candidate_layer = SimpleNamespace(
            weight=weight,
            weight_scale_inv=weight_scale,
            prefix="model.layers.0.self_attn.fused_qkv_a_proj_with_mqa",
            input_size_per_partition=6144,
            output_size_per_partition=2624,
            quant_method=Fp8LinearMethod(config),
        )
        if not configure_glm52_fused_qkv_a_prefill_direct_nk(candidate_layer):
            raise RuntimeError("Task02 exact candidate layer was rejected")
        if not isinstance(
            candidate_layer.quant_method.w8a8_block_fp8_linear,
            Glm52FusedQkvADecodeDirectNkRunner,
        ):
            raise RuntimeError("Task02 layer-private runner was not bound")

        apply_cases: dict[str, object] = {}
        rows = _structured_rows(torch, 6144)
        for name in (
            "random",
            "zero",
            "ramp",
            "extreme_finite",
            "quantizer_boundary",
        ):
            if name == "random":
                x_bf16.copy_(original_random)
            else:
                x_bf16.copy_(rows[name].view(1, -1).expand(4096, -1))
            input_snapshot = x_bf16.clone()
            runtime.prepare_inputs(inputs)
            reference = runtime.run_fused_qkv_a_boundary(
                inputs,
                inputs["stock_layer"],
            ).observed
            with fused_qkv_a_direct_nk_context(
                ForwardMode.EXTEND,
                4096,
                allow_decode=False,
                allow_prefill=True,
            ):
                candidate = runtime.run_fused_qkv_a_boundary(
                    inputs,
                    candidate_layer,
                ).observed
            torch.cuda.synchronize(runtime.device)
            q_input, x_scale = sglang_per_token_group_quant_fp8(
                x_bf16,
                128,
                column_major_scales=True,
                scale_tma_aligned=True,
                scale_ue8m0=True,
            )
            apply_cases[name] = {
                **_tensor_report(torch, reference, candidate),
                "input_immutable": bool(torch.equal(x_bf16, input_snapshot)),
                "quantized_activation": {
                    "dtype": str(q_input.dtype),
                    "shape": list(q_input.shape),
                    "stride": list(q_input.stride()),
                    "contiguous": bool(q_input.is_contiguous()),
                },
                "packed_activation_scale": {
                    "dtype": str(x_scale.dtype),
                    "shape": list(x_scale.shape),
                    "stride": list(x_scale.stride()),
                },
            }

        # Each int32 word carries four consecutive K128 exponent bytes.  The
        # 12 distinct words below cover all 48 K groups and straddle the
        # 0x7f/0x80 unit-scale boundary while retaining finite BF16 outputs.
        exponent_bytes = (
            (0x70, 0x7E, 0x7F, 0x80),
            (0x71, 0x7D, 0x80, 0x81),
            (0x72, 0x7C, 0x81, 0x82),
            (0x73, 0x7B, 0x82, 0x83),
            (0x74, 0x7A, 0x83, 0x84),
            (0x75, 0x79, 0x84, 0x85),
            (0x76, 0x78, 0x85, 0x86),
            (0x77, 0x77, 0x86, 0x87),
            (0x78, 0x76, 0x87, 0x88),
            (0x79, 0x75, 0x88, 0x89),
            (0x7A, 0x74, 0x89, 0x8A),
            (0x7E, 0x7F, 0x80, 0x8E),
        )
        packed_words = torch.tensor(
            [_packed_word(values) for values in exponent_bytes],
            device="cuda",
            dtype=torch.int32,
        )
        leaf_input = torch.ones(
            (4096, 6144),
            device="cuda",
            dtype=torch.float8_e4m3fn,
        )
        leaf_input[:, 1::2].fill_(-1.0)
        x_scale_boundary = (
            packed_words.view(12, 1).expand(12, 4096).contiguous().t()
        )
        weight_scale_boundary = (
            packed_words.view(12, 1).expand(12, 2624).contiguous().t()
        )
        if tuple(x_scale_boundary.stride()) != (1, 4096):
            raise RuntimeError("Task02 activation packed-scale stride drift")
        if tuple(weight_scale_boundary.stride()) != (1, 2624):
            raise RuntimeError("Task02 weight packed-scale stride drift")

        scale_snapshots = (
            x_scale_boundary.clone(),
            weight_scale_boundary.clone(),
        )
        scale_ptrs = (
            int(x_scale_boundary.data_ptr()),
            int(weight_scale_boundary.data_ptr()),
        )
        stock_out = torch.empty(
            (4096, 2624),
            device="cuda",
            dtype=torch.bfloat16,
        )
        candidate_out = torch.empty_like(stock_out)
        stock_out.fill_(float("nan"))
        candidate_out.fill_(float("nan"))
        stream = torch.cuda.Stream(device=runtime.device)
        with torch.cuda.stream(stream):
            deep_gemm.fp8_gemm_nt(
                (leaf_input, x_scale_boundary),
                (weight, weight_scale_boundary),
                stock_out,
            )
            deep_gemm.fp8_gemm_nt(
                (leaf_input, x_scale_boundary),
                (weight, weight_scale_boundary),
                candidate_out,
                compiled_dims="nk",
            )
        stream.synchronize()
        leaf_boundary = {
            **_tensor_report(torch, stock_out, candidate_out),
            "non_default_stream": int(stream.cuda_stream)
            != int(torch.cuda.default_stream(runtime.device).cuda_stream),
            "stock_full_overwrite": bool(not torch.isnan(stock_out).any().item()),
            "candidate_full_overwrite": bool(
                not torch.isnan(candidate_out).any().item()
            ),
            "all_48_k128_groups_distinctly_exercised": True,
            "packed_words_signed_i32": [
                int(value) for value in packed_words.cpu().tolist()
            ],
            "packed_bytes_le": [list(values) for values in exponent_bytes],
            "scale_shape_stride": {
                "activation": {
                    "shape": list(x_scale_boundary.shape),
                    "stride": list(x_scale_boundary.stride()),
                },
                "weight": {
                    "shape": list(weight_scale_boundary.shape),
                    "stride": list(weight_scale_boundary.stride()),
                },
            },
            "scale_identity_stable": scale_ptrs
            == (
                int(x_scale_boundary.data_ptr()),
                int(weight_scale_boundary.data_ptr()),
            ),
            "scales_immutable": bool(
                torch.equal(x_scale_boundary, scale_snapshots[0])
                and torch.equal(weight_scale_boundary, scale_snapshots[1])
            ),
        }

        before_mutation = candidate_out.clone()
        # Mutate every K128 group.  The v1 probe changed only the first packed
        # word; its contribution was below BF16 significance because later
        # groups deliberately carried much larger exponents.
        x_scale_boundary.fill_(_packed_word((0x7F, 0x7F, 0x7F, 0x7F)))
        mutated_stock = torch.empty_like(stock_out)
        mutated_candidate = torch.empty_like(candidate_out)
        deep_gemm.fp8_gemm_nt(
            (leaf_input, x_scale_boundary),
            (weight, weight_scale_boundary),
            mutated_stock,
        )
        deep_gemm.fp8_gemm_nt(
            (leaf_input, x_scale_boundary),
            (weight, weight_scale_boundary),
            mutated_candidate,
            compiled_dims="nk",
        )
        torch.cuda.synchronize(runtime.device)
        mutation = {
            **_tensor_report(torch, mutated_stock, mutated_candidate),
            "output_changed_after_scale_mutation": bool(
                not torch.equal(before_mutation, mutated_candidate)
            ),
        }

        weight_scale_immutable = bool(
            int(weight_scale.data_ptr()) == weight_scale_ptr
            and torch.equal(weight_scale, weight_scale_snapshot)
        )
        state_unchanged = {
            "pdl_false": bool(not deep_gemm.get_pdl()),
            "num_sms": int(deep_gemm.get_num_sms()),
            "tc_util": int(deep_gemm.get_tc_util()),
            "matches_initial": (
                int(deep_gemm.get_num_sms()) == initial_num_sms
                and int(deep_gemm.get_tc_util()) == initial_tc_util
                and not bool(deep_gemm.get_pdl())
            ),
        }
        passed = (
            all(
                bool(case["bitwise"])
                and bool(case["n_tail_64_bitwise"])
                and bool(case["input_immutable"])
                for case in apply_cases.values()
            )
            and bool(leaf_boundary["bitwise"])
            and bool(leaf_boundary["n_tail_64_bitwise"])
            and bool(leaf_boundary["stock_full_overwrite"])
            and bool(leaf_boundary["candidate_full_overwrite"])
            and bool(leaf_boundary["non_default_stream"])
            and bool(leaf_boundary["scale_identity_stable"])
            and bool(leaf_boundary["scales_immutable"])
            and bool(mutation["bitwise"])
            and bool(mutation["output_changed_after_scale_mutation"])
            and weight_scale_immutable
            and bool(state_unchanged["matches_initial"])
        )
        source = Path(__file__).resolve()
        document = {
            "schema": "task02_integration_adversarial_v2",
            "passed": passed,
            "candidate": (
                "SGLang default-off fused-QKV-A prefill compiled_dims='nk'"
            ),
            "bucket": {"m": 4096, "n": 2624, "k": 6144},
            "apply_cases": apply_cases,
            "packed_exponent_boundary_leaf": leaf_boundary,
            "repeated_scale_mutation": mutation,
            "production_weight_scale_immutable": weight_scale_immutable,
            "deep_gemm_state": state_unchanged,
            "feature_flag_environment": os.environ.get(
                "SGLANG_OPT_GLM52_FUSED_QKV_A_PREFILL_DIRECT_NK"
            ),
            "artifacts": {
                "probe": {
                    "path": str(source),
                    "sha256": _sha256(source),
                },
                "sglang_fp8_utils": {
                    "path": str(
                        Path(
                            __import__(
                                "sglang.srt.layers.quantization.fp8_utils",
                                fromlist=["__file__"],
                            ).__file__
                        ).resolve()
                    ),
                },
            },
        }
        fp8_utils_path = Path(
            document["artifacts"]["sglang_fp8_utils"]["path"]
        )
        document["artifacts"]["sglang_fp8_utils"]["sha256"] = _sha256(
            fp8_utils_path
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(document, indent=2, sort_keys=True) + "\n"
        )
        print(
            json.dumps(
                {
                    "passed": passed,
                    "apply_cases": {
                        name: {
                            "bitwise": value["bitwise"],
                            "n_tail_64_bitwise": value[
                                "n_tail_64_bitwise"
                            ],
                        }
                        for name, value in apply_cases.items()
                    },
                    "packed_exponent_boundary_leaf": {
                        "bitwise": leaf_boundary["bitwise"],
                        "full_overwrite": (
                            leaf_boundary["stock_full_overwrite"]
                            and leaf_boundary["candidate_full_overwrite"]
                        ),
                        "non_default_stream": leaf_boundary[
                            "non_default_stream"
                        ],
                    },
                    "scale_mutation": mutation,
                },
                sort_keys=True,
            )
        )
        return 0 if passed else 2
    finally:
        runtime.close()


if __name__ == "__main__":
    raise SystemExit(main())
