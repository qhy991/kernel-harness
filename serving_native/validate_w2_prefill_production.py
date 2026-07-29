#!/usr/bin/env python3
"""Exercise Task 30 through the real default-off SGLang production route."""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_identity(symbol: Any) -> dict[str, Any]:
    target = inspect.unwrap(symbol)
    path = Path(inspect.getsourcefile(target) or "").resolve()
    lines, start = inspect.getsourcelines(target)
    return {
        "symbol": f"{target.__module__}.{target.__qualname__}",
        "path": str(path),
        "file_sha256": sha256(path),
        "source_sha256": hashlib.sha256("".join(lines).encode()).hexdigest(),
        "start_line": start,
        "line_count": len(lines),
    }


def expect_runtime_error(call: Callable[[], Any], contains: str) -> str:
    try:
        call()
    except RuntimeError as exc:
        if contains not in str(exc):
            raise AssertionError(
                f"expected RuntimeError containing {contains!r}, got {exc!r}"
            ) from exc
        return str(exc)
    raise AssertionError(f"expected RuntimeError containing {contains!r}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--sglang-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    manifest = args.manifest.expanduser().resolve()
    sglang_root = args.sglang_root.expanduser().resolve()
    output = args.output.expanduser().resolve()
    python_root = sglang_root / "python"

    default_env = os.environ.copy()
    default_env["PYTHONPATH"] = str(python_root)
    default_env["CUDA_VISIBLE_DEVICES"] = ""
    for name in (
        "SGLANG_GLM52_W2_PREFILL_VARIANT",
        "SGLANG_GLM52_W2_PREFILL_MANIFEST",
        "SGLANG_GLM52_W13_PREFILL_VARIANT",
        "SGLANG_GLM52_W13_PREFILL_MANIFEST",
        "SGLANG_GLM52_W13_DECODE_VARIANT",
        "SGLANG_GLM52_W13_DECODE_MANIFEST",
        "SGLANG_GLM52_SWIGLU_QUANT_PREFILL_VARIANT",
        "SGLANG_GLM52_OPT_PROFILE",
        "SGLANG_GLM52_OPT_OPS",
    ):
        default_env.pop(name, None)
    default_env["SGLANG_GLM52_OPT"] = "0"
    default_code = r"""
import json
import sys
import torch
from sglang.srt.layers.glm52_opt import (
    swiglu_quant_prefill,
    w13_prefill,
    w2_prefill,
)
print(json.dumps({
    "w2_state": w2_prefill.dispatch_state(),
    "w2_initialization_requested": w2_prefill.initialization_requested(),
    "w13_state": w13_prefill.dispatch_state(),
    "activation_state": swiglu_quant_prefill.dispatch_state(),
    "cuda_initialized": torch.cuda.is_initialized(),
    "candidate_modules_loaded": sorted(
        name for name in sys.modules
        if name.startswith("deep_gemm_w2_prefill_")
    ),
}, sort_keys=True))
"""
    child = subprocess.run(
        [sys.executable, "-c", default_code],
        check=True,
        env=default_env,
        capture_output=True,
        text=True,
    )
    default_off = json.loads(child.stdout.strip().splitlines()[-1])
    if (
        default_off["w2_state"]["enabled"]
        or default_off["w2_initialization_requested"]
        or default_off["w13_state"]["enabled"]
        or default_off["activation_state"]["enabled"]
        or default_off["cuda_initialized"]
        or default_off["candidate_modules_loaded"]
    ):
        raise AssertionError(f"default-off import contract failed: {default_off}")

    os.environ["SGLANG_GLM52_OPT"] = "0"
    os.environ["SGLANG_GLM52_W2_PREFILL_VARIANT"] = "psum"
    os.environ["SGLANG_GLM52_W2_PREFILL_MANIFEST"] = str(manifest)
    for name in (
        "SGLANG_GLM52_W13_PREFILL_VARIANT",
        "SGLANG_GLM52_W13_PREFILL_MANIFEST",
        "SGLANG_GLM52_W13_DECODE_VARIANT",
        "SGLANG_GLM52_W13_DECODE_MANIFEST",
        "SGLANG_GLM52_SWIGLU_QUANT_PREFILL_VARIANT",
        "SGLANG_GLM52_OPT_PROFILE",
        "SGLANG_GLM52_OPT_OPS",
    ):
        os.environ.pop(name, None)
    os.environ["SGLANG_JIT_DEEPGEMM_PRECOMPILE"] = "0"
    os.environ["SGLANG_DEEPGEMM_PDL"] = "1"
    os.environ["SGLANG_OPT_FIX_MEGA_MOE_MEMORY"] = "1"
    os.environ["SGLANG_OPT_USE_JIT_EP_ACTIVATION"] = "1"
    os.environ["DG_JIT_USE_NVRTC"] = "0"
    os.environ["SGLANG_DG_USE_NVRTC"] = "0"
    sys.path.insert(0, str(python_root))

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("production validation requires a leased CUDA device")
    torch.cuda.set_device(0)
    if torch.cuda.get_device_capability(0) != (10, 0):
        raise RuntimeError("Task 30 production validation requires sm_100")
    device = torch.device("cuda", 0)

    from sglang.srt.layers import deep_gemm_wrapper
    from sglang.srt.layers.deep_gemm_wrapper import entrypoint
    from sglang.srt.layers.glm52_opt import (
        swiglu_quant_prefill,
        w2_prefill,
        w13_prefill,
    )
    from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
    from sglang.srt.layers.moe.moe_runner.deep_gemm import (
        DeepGemmMoeQuantInfo,
        DeepGemmRunnerCore,
        DeepGemmRunnerInput,
    )

    server_args = SimpleNamespace(
        chunked_prefill_size=4096,
        base_gpu_id=0,
        **w2_prefill.REQUIRED_TOPOLOGY,
    )
    entrypoint.update_deep_gemm_config(0, server_args)
    state = w2_prefill.dispatch_state()
    if not state["enabled"] or state["variant"] != "psum":
        raise RuntimeError(f"production selector did not initialize: {state}")
    if state["gpu_id"] != 0 or state["jit_use_nvrtc"] is not False:
        raise RuntimeError(f"production selector state is malformed: {state}")
    if (
        w13_prefill.dispatch_state()["enabled"]
        or swiglu_quant_prefill.dispatch_state()["enabled"]
    ):
        raise AssertionError("W13 or Task 29 activation candidate was armed")

    tensors = w2_prefill._allocate_warm_inputs(device)
    candidate = w2_prefill._STATE.candidate_module
    stock = w2_prefill._STATE.stock_module
    if candidate is None or stock is None or candidate is stock:
        raise AssertionError("stock/candidate module isolation is absent")

    candidate_original = candidate.m_grouped_fp8_fp4_gemm_nt_contiguous
    installed_stock_original = deep_gemm_wrapper.grouped_gemm_nt_f8f8bf16_contig
    candidate_calls: list[dict[str, Any]] = []
    candidate_payloads: list[tuple[Any, ...]] = []
    installed_stock_calls: list[dict[str, Any]] = []

    def traced_candidate(*call_args, **call_kwargs):
        layout = call_args[3]
        candidate_payloads.append(call_args)
        candidate_calls.append(
            {
                "layout_shape": list(layout.shape),
                "layout_dtype": str(layout.dtype),
                "layout_stride": list(layout.stride()),
                "layout_data_ptr": int(layout.data_ptr()),
                "activation_shape": list(call_args[0][0].shape),
                "activation_dtype": str(call_args[0][0].dtype),
                "activation_stride": list(call_args[0][0].stride()),
                "activation_scale_shape": list(call_args[0][1].shape),
                "activation_scale_dtype": str(call_args[0][1].dtype),
                "activation_scale_stride": list(call_args[0][1].stride()),
                "activation_scale_storage_offset": int(
                    call_args[0][1].storage_offset()
                ),
                "weight_shape": list(call_args[1][0].shape),
                "weight_scale_shape": list(call_args[1][1].shape),
                "weight_scale_stride": list(call_args[1][1].stride()),
                "out_shape": list(call_args[2].shape),
                "out_dtype": str(call_args[2].dtype),
                "out_stride": list(call_args[2].stride()),
                "out_data_ptr": int(call_args[2].data_ptr()),
                "compiled_dims": call_kwargs.get("compiled_dims"),
                "disable_ue8m0_cast": call_kwargs.get("disable_ue8m0_cast"),
                "use_psum_layout": call_kwargs.get("use_psum_layout"),
                "ensure_zero_padding": call_kwargs.get("ensure_zero_padding"),
                "expected_m_for_psum_layout": call_kwargs.get(
                    "expected_m_for_psum_layout"
                ),
                "stream": int(torch.cuda.current_stream().cuda_stream),
            }
        )
        return candidate_original(*call_args, **call_kwargs)

    def traced_installed_stock(*call_args, **call_kwargs):
        installed_stock_calls.append(
            {
                "activation_shape": list(call_args[0][0].shape),
                "weight_shape": list(call_args[1][0].shape),
                "out_shape": list(call_args[2].shape),
                "layout_shape": list(call_args[3].shape),
                "layout_data_ptr": int(call_args[3].data_ptr()),
                "recipe_a": call_kwargs.get("recipe_a"),
                "recipe_b": call_kwargs.get("recipe_b"),
                "stream": int(torch.cuda.current_stream().cuda_stream),
            }
        )
        return installed_stock_original(*call_args, **call_kwargs)

    candidate.m_grouped_fp8_fp4_gemm_nt_contiguous = traced_candidate
    deep_gemm_wrapper.grouped_gemm_nt_f8f8bf16_contig = traced_installed_stock

    def profile_cuda(call: Callable[[], Any]) -> list[dict[str, Any]]:
        torch.cuda.synchronize()
        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ]
        ) as profiler:
            call()
            torch.cuda.synchronize()
        return [
            {
                "name": event.name,
                "duration_us": float(event.device_time),
            }
            for event in profiler.events()
            if str(event.device_type) == "DeviceType.CUDA"
        ]

    def copies_or_sets(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [
            event
            for event in events
            if "memcpy" in event["name"].lower()
            or "memset" in event["name"].lower()
            or "fill" in event["name"].lower()
        ]

    def selected_leaf() -> None:
        if not w2_prefill.try_dispatch_w2_prefill(
            (tensors["a"], tensors["a_scale"]),
            (tensors["b"], tensors["b_scale"]),
            tensors["out"],
            tensors["rowmap"],
            tensors["endpoint"],
            recipe_a=None,
            recipe_b=None,
        ):
            raise AssertionError("exact selected W2 call fell back")

    try:
        leaf_before = len(candidate_calls)
        leaf_events = profile_cuda(selected_leaf)
        if len(candidate_calls) != leaf_before + 1:
            raise AssertionError("selected W2 did not make exactly one candidate call")
        if len(leaf_events) != 1 or copies_or_sets(leaf_events):
            raise AssertionError(
                f"selected W2 expected one kernel and no helper, got {leaf_events}"
            )
        selected_call = candidate_calls[-1]
        if (
            selected_call["layout_data_ptr"] != tensors["endpoint"].data_ptr()
            or selected_call["layout_shape"] != [32]
            or selected_call["compiled_dims"] != "nk"
            or selected_call["disable_ue8m0_cast"] is not True
            or selected_call["use_psum_layout"] is not True
            or selected_call["ensure_zero_padding"] is not False
            or selected_call["expected_m_for_psum_layout"] != 1024
        ):
            raise AssertionError(f"selected PSUM call ABI changed: {selected_call}")

        before_rejections = len(candidate_calls)
        rejection_errors = {
            "missing_endpoint": expect_runtime_error(
                lambda: w2_prefill.try_dispatch_w2_prefill(
                    (tensors["a"], tensors["a_scale"]),
                    (tensors["b"], tensors["b_scale"]),
                    tensors["out"],
                    tensors["rowmap"],
                    None,
                    recipe_a=None,
                    recipe_b=None,
                ),
                "no Task 28 endpoint",
            ),
            "changed_recipe": expect_runtime_error(
                lambda: w2_prefill.try_dispatch_w2_prefill(
                    (tensors["a"], tensors["a_scale"]),
                    (tensors["b"], tensors["b_scale"]),
                    tensors["out"],
                    tensors["rowmap"],
                    tensors["endpoint"],
                    recipe_a=(1, 128),
                    recipe_b=None,
                ),
                "changed the FP8 recipe",
            ),
            "bad_packed_scale_stride": expect_runtime_error(
                lambda: w2_prefill.try_dispatch_w2_prefill(
                    (tensors["a"], tensors["a_scale"].transpose(0, 1)),
                    (tensors["b"], tensors["b_scale"]),
                    tensors["out"],
                    tensors["rowmap"],
                    tensors["endpoint"],
                    recipe_a=None,
                    recipe_b=None,
                ),
                "violates the packed ABI",
            ),
        }
        unsupported = w2_prefill.try_dispatch_w2_prefill(
            (tensors["a"][:128], tensors["a_scale"][:128]),
            (tensors["b"], tensors["b_scale"]),
            tensors["out"],
            tensors["rowmap"],
            tensors["endpoint"],
            recipe_a=None,
            recipe_b=None,
        )
        if unsupported or len(candidate_calls) != before_rejections:
            raise AssertionError("fallback/rejection path launched the candidate")

        config = MoeRunnerConfig(
            num_experts=32,
            num_local_experts=32,
            hidden_size=6144,
            intermediate_size_per_partition=4096,
            top_k=8,
            activation="silu",
            is_gated=True,
            params_dtype=torch.bfloat16,
        )
        runner = DeepGemmRunnerCore(config)
        quant_info = DeepGemmMoeQuantInfo(
            w13_weight=tensors["w13_b"],
            w2_weight=tensors["b"],
            use_fp8=True,
            w13_scale=tensors["w13_b_scale"],
            w2_scale=tensors["b_scale"],
            block_shape=[128, 128],
            is_fp4_experts=False,
            use_mxfp8=False,
        )
        running_state = {
            "all_tokens": 35200,
            "hidden_states_device": device,
            "hidden_states_dtype": torch.float8_e4m3fn,
            "hidden_states_shape": (35200, 6144),
        }

        def production_region(
            hidden_states: torch.Tensor,
            hidden_states_scale: torch.Tensor,
        ) -> torch.Tensor:
            runner_input = DeepGemmRunnerInput(
                hidden_states=hidden_states,
                hidden_states_scale=hidden_states_scale,
                use_masked_gemm=False,
                m_indices=tensors["rowmap"],
                expert_start_loc=tensors["endpoint"],
            )
            return runner.run(
                runner_input, quant_info, running_state
            ).hidden_states

        # DeepGemmRunnerCore transfers/disposes input ownership. Allocate each
        # independent invocation's inputs before the warm call consumes its
        # tensors; reusing the traced input would fail before reaching W2.
        trace_a = torch.zeros_like(tensors["w13_a"])
        trace_a_scale = torch.zeros_like(tensors["w13_a_scale"])
        failure_a = torch.zeros_like(tensors["w13_a"])
        failure_a_scale = torch.zeros_like(tensors["w13_a_scale"])
        # Materialize stock W13 and stock activation before the audited trace.
        warm_output = production_region(tensors["w13_a"], tensors["w13_a_scale"])
        torch.cuda.synchronize()
        if tuple(warm_output.shape) != (35200, 6144):
            raise AssertionError("production region changed its output ABI")
        del warm_output

        candidate_before_region = len(candidate_calls)
        stock_before_region = len(installed_stock_calls)
        region_holder: list[torch.Tensor] = []
        region_events = profile_cuda(
            lambda: region_holder.append(
                production_region(trace_a, trace_a_scale)
            )
        )
        if (
            len(candidate_calls) != candidate_before_region + 1
            or len(installed_stock_calls) != stock_before_region + 1
        ):
            raise AssertionError(
                "production region did not keep exactly stock W13 and candidate W2"
            )
        if copies_or_sets(region_events) or len(region_events) != 3:
            raise AssertionError(
                f"production region expected three compute kernels: {region_events}"
            )
        names = [event["name"] for event in region_events]
        if (
            "4096u, 6144u" not in names[0]
            or "GemmType)1" not in names[0]
            or "silu_mul_quant_contig_kernel" not in names[1]
            or "6144u, 2048u" not in names[2]
            or "GemmType)5" not in names[2]
        ):
            raise AssertionError(f"production kernel order changed: {names}")
        production_call = candidate_calls[-1]
        if production_call["layout_data_ptr"] != tensors["endpoint"].data_ptr():
            raise AssertionError("production W2 rebuilt or replaced the endpoint")
        if production_call["activation_scale_dtype"] != "torch.int32" or (
            production_call["activation_scale_stride"] != [1, 35200]
        ):
            raise AssertionError("production activation did not emit packed UE8M0")

        production_output = region_holder[-1]
        payload = candidate_payloads[-1]
        stock_check = torch.empty_like(production_output)
        stock_return = stock.m_grouped_fp8_fp4_gemm_nt_contiguous(
            payload[0],
            payload[1],
            stock_check,
            tensors["rowmap"],
            compiled_dims="nk",
            disable_ue8m0_cast=True,
        )
        torch.cuda.synchronize()
        if stock_return is not None:
            raise AssertionError("same-base production check changed stock return ABI")
        max_abs = 0.0
        start = 0
        for raw, aligned in zip(w13_prefill.RAW_COUNTS, w13_prefill.ALIGNED_COUNTS):
            ref = stock_check[start : start + raw].float()
            cand = production_output[start : start + raw].float()
            if not torch.allclose(ref, cand, rtol=2e-2, atol=2e-2):
                raise AssertionError("production W2 output differs from same-base stock")
            if ref.numel():
                max_abs = max(max_abs, float((ref - cand).abs().max().item()))
            start += aligned

        stock_before_failure = len(installed_stock_calls)

        def injected_failure(*_args, **_kwargs):
            raise RuntimeError("injected selected W2 failure")

        candidate.m_grouped_fp8_fp4_gemm_nt_contiguous = injected_failure
        propagated = expect_runtime_error(
            lambda: production_region(failure_a, failure_a_scale),
            "injected selected W2 failure",
        )
        torch.cuda.synchronize()
        if len(installed_stock_calls) != stock_before_failure + 1:
            raise AssertionError(
                "selected W2 failure executed a second installed-stock GEMM"
            )
        candidate.m_grouped_fp8_fp4_gemm_nt_contiguous = traced_candidate
    finally:
        candidate.m_grouped_fp8_fp4_gemm_nt_contiguous = candidate_original
        deep_gemm_wrapper.grouped_gemm_nt_f8f8bf16_contig = (
            installed_stock_original
        )

    result = {
        "schema_version": 1,
        "kind": "task30_w2_prefill_production_validation",
        "manifest": str(manifest),
        "manifest_sha256": sha256(manifest),
        "default_off_import": default_off,
        "selected_dispatch_state": state,
        "device": {
            "name": torch.cuda.get_device_name(0),
            "capability": list(torch.cuda.get_device_capability(0)),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        },
        "selected_w2_leaf": {
            "events": leaf_events,
            "candidate_call": selected_call,
            "exactly_one_candidate_kernel_no_helper_or_copy": True,
        },
        "fallback_and_failure": {
            "unsupported_shape_returned_false_before_candidate": True,
            "exact_target_rejections_before_candidate": rejection_errors,
            "selected_failure": propagated,
            "selected_failure_propagated_without_stock_w2_retry": True,
            "installed_stock_gemm_delta_on_failure": 1,
            "failure_path_stock_gemm_identity": "W13 only",
        },
        "production_compute_region": {
            "events": region_events,
            "installed_stock_w13_call": installed_stock_calls[stock_before_region],
            "candidate_w2_call": production_call,
            "candidate_w2_calls": 1,
            "installed_stock_gemm_calls": 1,
            "activation_and_quant_path": (
                "stock silu_and_mul_contig_post_quant"
            ),
            "task29_selector_state": swiglu_quant_prefill.dispatch_state(),
            "task28_w13_selector_state": w13_prefill.dispatch_state(),
            "extra_helper_copy_set_events": [],
            "output_shape": [35200, 6144],
            "same_base_stock_comparison": {
                "valid_rows": 32982,
                "rtol": 2e-2,
                "atol": 2e-2,
                "max_abs_error": max_abs,
                "passed": True,
            },
        },
        "source_provenance": {
            "startup": source_identity(entrypoint.update_deep_gemm_config),
            "selector": source_identity(w2_prefill.try_dispatch_w2_prefill),
            "production_region": source_identity(
                DeepGemmRunnerCore._run_contiguous_gemm
            ),
            "activation_selector": source_identity(
                swiglu_quant_prefill.maybe_silu_mul_quant_packed
            ),
        },
        "conclusion": {
            "explicit_selection_never_silently_timed_stock": True,
            "endpoint_consumed_directly_without_new_launch_or_copy": True,
            "w13_stock": True,
            "task29_activation_candidate_disabled": True,
            "stock_activation_and_packed_quant": True,
            "candidate_w2_launched_once": True,
            "production_default_enabled": False,
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, output)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
