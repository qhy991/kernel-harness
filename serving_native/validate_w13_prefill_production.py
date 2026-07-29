#!/usr/bin/env python3
"""Exercise Task 28 through the real default-off SGLang production route."""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable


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

    # Default-off proof runs in a clean child before this process explicitly
    # selects the candidate. Importing the selector must not initialize CUDA.
    default_env = os.environ.copy()
    default_env["PYTHONPATH"] = str(python_root)
    # Make this a genuine GPU-free import probe even though the parent command
    # is correctly admitted through the campaign GPU wrapper.
    default_env["CUDA_VISIBLE_DEVICES"] = ""
    for name in (
        "SGLANG_GLM52_W13_PREFILL_VARIANT",
        "SGLANG_GLM52_W13_PREFILL_MANIFEST",
        "SGLANG_GLM52_W13_DECODE_VARIANT",
        "SGLANG_GLM52_W13_DECODE_MANIFEST",
    ):
        default_env.pop(name, None)
    default_code = r"""
import json
import torch
from sglang.srt.layers.glm52_opt import w13_prefill
print(json.dumps({
    "state": w13_prefill.dispatch_state(),
    "initialization_requested": w13_prefill.initialization_requested(),
    "cuda_initialized": torch.cuda.is_initialized(),
    "candidate_modules_loaded": sorted(
        name for name in __import__("sys").modules
        if name.startswith("deep_gemm_w13_prefill_")
    ),
}, sort_keys=True))
"""
    child = subprocess.run(
        [sys.executable, "-c", default_code],
        check=True,
        env=default_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    default_off = json.loads(child.stdout.strip().splitlines()[-1])
    if (
        default_off["state"]["enabled"]
        or default_off["initialization_requested"]
        or default_off["cuda_initialized"]
        or default_off["candidate_modules_loaded"]
    ):
        raise AssertionError(f"default-off import contract failed: {default_off}")

    os.environ["SGLANG_GLM52_OPT"] = "0"
    os.environ["SGLANG_GLM52_W13_PREFILL_VARIANT"] = "psum"
    os.environ["SGLANG_GLM52_W13_PREFILL_MANIFEST"] = str(manifest)
    os.environ.pop("SGLANG_GLM52_W13_DECODE_VARIANT", None)
    os.environ.pop("SGLANG_GLM52_W13_DECODE_MANIFEST", None)
    os.environ["SGLANG_JIT_DEEPGEMM_PRECOMPILE"] = "0"
    os.environ["SGLANG_DEEPGEMM_PDL"] = "1"
    os.environ["DG_JIT_USE_NVRTC"] = "0"
    os.environ["SGLANG_DG_USE_NVRTC"] = "0"
    sys.path.insert(0, str(python_root))

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("production validation requires a leased CUDA device")
    torch.cuda.set_device(0)
    if torch.cuda.get_device_capability(0) != (10, 0):
        raise RuntimeError("Task 28 production validation requires sm_100")
    device = torch.device("cuda", 0)

    from sglang.srt.layers.deep_gemm_wrapper import entrypoint
    from sglang.srt.layers.glm52_opt import w13_prefill
    from sglang.srt.layers.moe.moe_runner.deep_gemm import (
        DeepGemmMoeQuantInfo,
        DeepGemmRunnerCore,
        DeepGemmRunnerInput,
    )
    from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig

    entrypoint.update_deep_gemm_config(
        0,
        SimpleNamespace(
            chunked_prefill_size=4096,
            base_gpu_id=0,
            **w13_prefill.REQUIRED_TOPOLOGY,
        ),
    )
    state = w13_prefill.dispatch_state()
    if not state["enabled"] or state["variant"] != "psum":
        raise RuntimeError(f"production selector did not initialize: {state}")
    if state["gpu_id"] != 0 or state["jit_use_nvrtc"] is not False:
        raise RuntimeError(f"production selector state is malformed: {state}")

    tensors = w13_prefill._allocate_warm_inputs(device)
    candidate = w13_prefill._STATE.candidate_module
    stock = w13_prefill._STATE.stock_module
    if candidate is None or stock is None or candidate is stock:
        raise AssertionError("stock/candidate module isolation is absent")

    candidate_original = candidate.m_grouped_fp8_fp4_gemm_nt_contiguous
    stock_original = stock.m_grouped_fp8_fp4_gemm_nt_contiguous
    candidate_calls: list[dict[str, Any]] = []
    stock_calls: list[dict[str, Any]] = []

    def traced(
        calls: list[dict[str, Any]], original: Callable[..., Any], label: str
    ) -> Callable[..., Any]:
        def invoke(*call_args, **call_kwargs):
            layout = call_args[3]
            calls.append(
                {
                    "label": label,
                    "layout_shape": list(layout.shape),
                    "layout_dtype": str(layout.dtype),
                    "layout_stride": list(layout.stride()),
                    "layout_data_ptr": int(layout.data_ptr()),
                    "out_shape": list(call_args[2].shape),
                    "compiled_dims": call_kwargs.get("compiled_dims"),
                    "disable_ue8m0_cast": call_kwargs.get(
                        "disable_ue8m0_cast"
                    ),
                    "use_psum_layout": call_kwargs.get("use_psum_layout"),
                    "ensure_zero_padding": call_kwargs.get(
                        "ensure_zero_padding"
                    ),
                    "expected_m_for_psum_layout": call_kwargs.get(
                        "expected_m_for_psum_layout"
                    ),
                    "stream": int(torch.cuda.current_stream().cuda_stream),
                }
            )
            return original(*call_args, **call_kwargs)

        return invoke

    candidate.m_grouped_fp8_fp4_gemm_nt_contiguous = traced(
        candidate_calls, candidate_original, "candidate_psum"
    )
    stock.m_grouped_fp8_fp4_gemm_nt_contiguous = traced(
        stock_calls, stock_original, "pinned_stock"
    )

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

    def assert_one_kernel(events: list[dict[str, Any]], label: str) -> None:
        copies = [
            event
            for event in events
            if "memcpy" in event["name"].lower()
            or "memset" in event["name"].lower()
        ]
        if len(events) != 1 or copies:
            raise AssertionError(
                f"{label}: expected exactly one kernel and no copy, got {events}"
            )

    try:
        tensors["w13_out"].fill_(float("nan"))

        def selected_leaf() -> None:
            if not w13_prefill.try_dispatch_w13_prefill(
                (tensors["a"], tensors["a_scale"]),
                (tensors["w13_b"], tensors["w13_b_scale"]),
                tensors["w13_out"],
                tensors["rowmap"],
                tensors["endpoint"],
                recipe_a=None,
                recipe_b=None,
            ):
                raise AssertionError("exact selected W13 call fell back")

        candidate_before = len(candidate_calls)
        stock_before = len(stock_calls)
        leaf_events = profile_cuda(selected_leaf)
        assert_one_kernel(leaf_events, "selected W13 leaf")
        if (
            len(candidate_calls) != candidate_before + 1
            or len(stock_calls) != stock_before
        ):
            raise AssertionError("selected W13 did not make exactly one candidate call")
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

        tensors["w2_out"].fill_(float("nan"))

        def stock_w2_leaf() -> None:
            if not w13_prefill.try_dispatch_w2_prefill_stock(
                (tensors["w2_a"], tensors["w2_a_scale"]),
                (tensors["w2_b"], tensors["w2_b_scale"]),
                tensors["w2_out"],
                tensors["rowmap"],
                recipe_a=None,
                recipe_b=None,
            ):
                raise AssertionError("exact W2 did not use the pinned stock module")

        candidate_before_w2 = len(candidate_calls)
        stock_before_w2 = len(stock_calls)
        w2_events = profile_cuda(stock_w2_leaf)
        assert_one_kernel(w2_events, "pinned stock W2 leaf")
        if (
            len(candidate_calls) != candidate_before_w2
            or len(stock_calls) != stock_before_w2 + 1
        ):
            raise AssertionError("W2 did not make exactly one pinned-stock call")
        w2_call = stock_calls[-1]
        if (
            w2_call["layout_data_ptr"] != tensors["rowmap"].data_ptr()
            or w2_call["layout_shape"] != [35200]
            or w2_call["use_psum_layout"] is not None
        ):
            raise AssertionError(f"pinned stock W2 ABI changed: {w2_call}")

        before_rejections = len(candidate_calls)
        rejection_errors = {
            "missing_endpoint": expect_runtime_error(
                lambda: w13_prefill.try_dispatch_w13_prefill(
                    (tensors["a"], tensors["a_scale"]),
                    (tensors["w13_b"], tensors["w13_b_scale"]),
                    tensors["w13_out"],
                    tensors["rowmap"],
                    None,
                    recipe_a=None,
                    recipe_b=None,
                ),
                "no scatter endpoint",
            ),
            "changed_recipe": expect_runtime_error(
                lambda: w13_prefill.try_dispatch_w13_prefill(
                    (tensors["a"], tensors["a_scale"]),
                    (tensors["w13_b"], tensors["w13_b_scale"]),
                    tensors["w13_out"],
                    tensors["rowmap"],
                    tensors["endpoint"],
                    recipe_a=(1, 128),
                    recipe_b=None,
                ),
                "changed the FP8 recipe",
            ),
            "bad_packed_scale_stride": expect_runtime_error(
                lambda: w13_prefill.try_dispatch_w13_prefill(
                    (tensors["a"], tensors["a_scale"].transpose(0, 1)),
                    (tensors["w13_b"], tensors["w13_b_scale"]),
                    tensors["w13_out"],
                    tensors["rowmap"],
                    tensors["endpoint"],
                    recipe_a=None,
                    recipe_b=None,
                ),
                "violates the packed ABI",
            ),
        }
        unsupported_selected = w13_prefill.try_dispatch_w13_prefill(
            (tensors["a"][:128], tensors["a_scale"][:128]),
            (tensors["w13_b"], tensors["w13_b_scale"]),
            tensors["w13_out"],
            tensors["rowmap"],
            tensors["endpoint"],
            recipe_a=None,
            recipe_b=None,
        )
        if unsupported_selected or len(candidate_calls) != before_rejections:
            raise AssertionError("fallback/rejection path launched the candidate")

        stock_before_error = len(stock_calls)

        def injected_failure(*_args, **_kwargs):
            raise RuntimeError("injected selected prefill failure")

        candidate.m_grouped_fp8_fp4_gemm_nt_contiguous = injected_failure
        propagated = expect_runtime_error(selected_leaf, "injected selected prefill")
        if len(stock_calls) != stock_before_error:
            raise AssertionError("selected-candidate failure retried stock")
        candidate.m_grouped_fp8_fp4_gemm_nt_contiguous = traced(
            candidate_calls, candidate_original, "candidate_psum"
        )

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
            w2_weight=tensors["w2_b"],
            use_fp8=True,
            w13_scale=tensors["w13_b_scale"],
            w2_scale=tensors["w2_b_scale"],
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

        trace_a = torch.empty_strided(
            w13_prefill._A_SHAPE,
            w13_prefill._A_STRIDE,
            dtype=torch.float8_e4m3fn,
            device=device,
        )
        trace_a.zero_()
        trace_a_scale = torch.empty_strided(
            w13_prefill._AS_SHAPE,
            w13_prefill._AS_STRIDE,
            dtype=torch.int32,
            device=device,
        )
        trace_a_scale.zero_()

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
            return runner.run(runner_input, quant_info, running_state).hidden_states

        # Warm activation/quant and allocator state outside the trace.
        warm_output = production_region(tensors["a"], tensors["a_scale"])
        torch.cuda.synchronize()
        if tuple(warm_output.shape) != (35200, 6144):
            raise AssertionError("production region changed its output ABI")
        del warm_output
        candidate_region_before = len(candidate_calls)
        stock_region_before = len(stock_calls)
        region_holder: list[torch.Tensor] = []
        region_events = profile_cuda(
            lambda: region_holder.append(
                production_region(trace_a, trace_a_scale)
            )
        )
        if (
            len(candidate_calls) != candidate_region_before + 1
            or len(stock_calls) != stock_region_before + 1
        ):
            raise AssertionError(
                "production region did not substitute exactly W13 while keeping W2 stock"
            )
        region_candidate = candidate_calls[-1]
        region_stock = stock_calls[-1]
        if (
            region_candidate["layout_data_ptr"] != tensors["endpoint"].data_ptr()
            or region_stock["layout_data_ptr"] != tensors["rowmap"].data_ptr()
        ):
            raise AssertionError("production region changed metadata ownership")
        region_copies = [
            event
            for event in region_events
            if "memcpy" in event["name"].lower()
            or "memset" in event["name"].lower()
        ]
        if region_copies:
            raise AssertionError(
                f"production compute region added a copy/set: {region_copies}"
            )
        del region_holder[:]
    finally:
        candidate.m_grouped_fp8_fp4_gemm_nt_contiguous = candidate_original
        stock.m_grouped_fp8_fp4_gemm_nt_contiguous = stock_original

    result = {
        "schema_version": 1,
        "kind": "task28_w13_prefill_production_validation",
        "manifest": str(manifest),
        "manifest_sha256": sha256(manifest),
        "default_off_import": default_off,
        "selected_dispatch_state": state,
        "device": {
            "name": torch.cuda.get_device_name(0),
            "capability": list(torch.cuda.get_device_capability(0)),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        },
        "selected_w13_leaf": {
            "events": leaf_events,
            "candidate_call": selected_call,
            "exactly_one_candidate_kernel_no_copy": True,
            "stock_call_delta": 0,
        },
        "stock_w2_leaf": {
            "events": w2_events,
            "stock_call": w2_call,
            "exactly_one_pinned_stock_kernel_no_copy": True,
            "candidate_call_delta": 0,
        },
        "fallback_and_failure": {
            "unsupported_shape_returned_false_before_candidate": True,
            "exact_target_rejections_before_candidate": rejection_errors,
            "selected_failure": propagated,
            "selected_failure_propagated_without_stock_retry": True,
        },
        "production_compute_region": {
            "events": region_events,
            "candidate_call": region_candidate,
            "stock_call": region_stock,
            "candidate_w13_calls": 1,
            "pinned_stock_w2_calls": 1,
            "activation_and_quant_path": (
                "unmodified DeepGemmRunnerCore._run_contiguous_gemm"
            ),
            "extra_copy_or_memset_events": [],
            "output_shape": [35200, 6144],
        },
        "source_provenance": {
            "startup": source_identity(entrypoint.update_deep_gemm_config),
            "selector": source_identity(w13_prefill.try_dispatch_w13_prefill),
            "stock_w2": source_identity(w13_prefill.try_dispatch_w2_prefill_stock),
            "production_region": source_identity(
                DeepGemmRunnerCore._run_contiguous_gemm
            ),
        },
        "conclusion": {
            "explicit_selection_never_silently_timed_stock": True,
            "endpoint_consumed_directly_without_new_launch_or_copy": True,
            "activation_quant_unchanged": True,
            "w2_pinned_stock": True,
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
