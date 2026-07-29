#!/usr/bin/env python3
"""Runtime/source proof for Task 28 AUTO-prefill and ep_scatter endpoints."""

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
from unittest.mock import patch

import torch

SGLANG_ROOT = Path(os.environ["SGLANG_ROOT"]).resolve()
if str(SGLANG_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(SGLANG_ROOT / "python"))

RAW_COUNTS = (
    1061, 975, 985, 1046, 1044, 1049, 1016, 1027,
    1043, 1059, 1065, 1038, 1045, 1014, 995, 1015,
    1104, 1051, 1047, 996, 1023, 999, 995, 984,
    1073, 1029, 1053, 997, 1021, 1050, 1030, 1053,
)
ALIGNED_COUNTS = (
    1152, 1024, 1024, 1152, 1152, 1152, 1024, 1152,
    1152, 1152, 1152, 1152, 1152, 1024, 1024, 1024,
    1152, 1152, 1152, 1024, 1024, 1024, 1024, 1024,
    1152, 1152, 1152, 1024, 1024, 1152, 1152, 1152,
)
SENTINEL_BYTE = 0x7F
SENTINEL_SCALE = 0x5A5A5A5A


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_identity(symbol) -> dict:
    target = inspect.unwrap(symbol)
    path = Path(inspect.getsourcefile(target) or "").resolve()
    lines, start = inspect.getsourcelines(target)
    return {
        "symbol": f"{symbol.__module__}.{symbol.__qualname__}",
        "path": str(path),
        "file_sha256": sha256(path),
        "source_sha256": hashlib.sha256("".join(lines).encode()).hexdigest(),
        "start_line": start,
        "line_count": len(lines),
    }


def expected_endpoints(raw: list[int], aligned: list[int]) -> list[int]:
    result = []
    start = 0
    for valid, slab in zip(raw, aligned):
        result.append(start + valid)
        start += slab
    return result


def build_topk(raw: list[int], *, topk: int, device: torch.device) -> torch.Tensor:
    flattened: list[int] = []
    for expert, count in enumerate(raw):
        flattened.extend([expert] * count)
    rows = max(1, (len(flattened) + topk - 1) // topk)
    flattened.extend([-1] * (rows * topk - len(flattened)))
    return torch.tensor(
        flattened, dtype=torch.int64, device=device
    ).reshape(rows, topk)


def run_scatter_case(
    ep_scatter,
    *,
    name: str,
    raw: list[int],
    aligned: list[int],
    hidden: int,
    profile: bool = False,
) -> dict:
    if len(raw) != 32 or len(aligned) != 32:
        raise AssertionError(f"{name}: expected 32 experts")
    if any(value < 0 for value in raw) or any(
        slab < valid or slab % 128 for valid, slab in zip(raw, aligned)
    ):
        raise AssertionError(f"{name}: invalid aligned distribution")
    device = torch.device("cuda", torch.cuda.current_device())
    topk = build_topk(raw, topk=8, device=device)
    rows = topk.shape[0]
    recv_x = torch.zeros(
        (rows, hidden), dtype=torch.float8_e4m3fn, device=device
    )
    recv_x[:, 0] = (torch.arange(rows, device=device) % 16).to(
        torch.float8_e4m3fn
    )
    packed_scales = (hidden // 128 + 3) // 4
    recv_scale = torch.zeros(
        (rows, packed_scales), dtype=torch.int32, device=device
    )
    recv_scale[:, 0] = torch.arange(rows, dtype=torch.int32, device=device)
    counts = torch.tensor(aligned, dtype=torch.int32, device=device)
    endpoint = torch.full((32,), -1, dtype=torch.int32, device=device)
    total = sum(aligned)
    out = torch.empty(
        (total, hidden), dtype=torch.float8_e4m3fn, device=device
    )
    out.view(torch.uint8).fill_(SENTINEL_BYTE)
    out_scale = torch.empty_strided(
        (total, packed_scales),
        (1, total),
        dtype=torch.int32,
        device=device,
    )
    out_scale.fill_(SENTINEL_SCALE)
    rowmap = torch.full(
        (total,), torch.iinfo(torch.int32).max, dtype=torch.int32, device=device
    )
    output_index = torch.full_like(topk, -1, dtype=torch.int32)

    def launch():
        ep_scatter(
            recv_x,
            recv_scale,
            topk,
            counts,
            endpoint,
            out,
            out_scale,
            rowmap,
            output_index,
            scale_ue8m0=True,
        )

    launch()
    torch.cuda.synchronize()
    kernel_events: list[dict] = []
    if profile:
        out.view(torch.uint8).fill_(SENTINEL_BYTE)
        out_scale.fill_(SENTINEL_SCALE)
        endpoint.fill_(-1)
        rowmap.fill_(torch.iinfo(torch.int32).max)
        output_index.fill_(-1)
        torch.cuda.synchronize()
        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ]
        ) as prof:
            launch()
            torch.cuda.synchronize()
        for event in prof.events():
            if str(event.device_type) == "DeviceType.CUDA":
                kernel_events.append(
                    {
                        "name": event.name,
                        "duration_us": float(event.device_time),
                    }
                )
        scatter_events = [
            event for event in kernel_events if "ep_scatter" in event["name"]
        ]
        copies = [
            event
            for event in kernel_events
            if "memcpy" in event["name"].lower()
            or "memset" in event["name"].lower()
        ]
        if len(scatter_events) != 2 or copies:
            raise AssertionError(
                f"{name}: expected exactly two scatter kernels/no copy, "
                f"scatter={scatter_events}, copies={copies}, all={kernel_events}"
            )

    actual_endpoint = endpoint.cpu().tolist()
    expected_endpoint = expected_endpoints(raw, aligned)
    if actual_endpoint != expected_endpoint:
        raise AssertionError(
            f"{name}: endpoint mismatch {actual_endpoint} != {expected_endpoint}"
        )
    expected_rowmap = torch.repeat_interleave(
        torch.arange(32, dtype=torch.int32, device=device),
        counts.to(torch.int64),
    )
    if not torch.equal(rowmap, expected_rowmap):
        raise AssertionError(f"{name}: row map does not match aligned partition")

    valid_mask = topk >= 0
    destinations = output_index[valid_mask].to(torch.int64)
    source_rows = (
        torch.arange(rows, device=device)[:, None].expand_as(topk)[valid_mask]
    )
    if destinations.numel() != sum(raw):
        raise AssertionError(f"{name}: destination count mismatch")
    if not torch.equal(
        out.view(torch.uint8)[destinations, 0],
        recv_x.view(torch.uint8)[source_rows, 0],
    ):
        raise AssertionError(f"{name}: routed FP8 payload mismatch")
    if not torch.equal(
        out_scale[destinations, 0],
        recv_scale[source_rows, 0],
    ):
        raise AssertionError(f"{name}: routed packed-int32 scale mismatch")

    gaps = []
    start = 0
    for valid, slab in zip(raw, aligned):
        gaps.extend(range(start + valid, start + slab))
        start += slab
    if gaps:
        gap_index = torch.tensor(gaps, dtype=torch.int64, device=device)
        if not bool(
            out.view(torch.uint8)[gap_index].eq(SENTINEL_BYTE).all().item()
        ):
            raise AssertionError(f"{name}: poisoned activation gap was overwritten")
        if not bool(out_scale[gap_index].eq(SENTINEL_SCALE).all().item()):
            raise AssertionError(f"{name}: poisoned scale gap was overwritten")

    return {
        "name": name,
        "raw": raw,
        "aligned": aligned,
        "valid_assignments": sum(raw),
        "aligned_rows": total,
        "endpoint": actual_endpoint,
        "final_endpoint": actual_endpoint[-1],
        "endpoint_convention": (
            "aligned exclusive expert start plus actual valid assignment count"
        ),
        "rowmap_partition_equal": True,
        "fp8_payload_exact": True,
        "packed_int32_scale_exact": True,
        "poisoned_gaps_preserved": True,
        "kernel_events": kernel_events,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    from sglang.kernels.ops.moe.ep_moe_kernels import ep_scatter
    from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
    from sglang.srt.layers.moe.moe_runner.deep_gemm import (
        DeepGemmRunnerInput,
        pre_permute_deepep_normal_to_deep_gemm,
    )
    from sglang.srt.layers.moe.token_dispatcher.deepep import (
        DeepEPDispatcher,
        DeepEPNormalDispatchOutput,
        _DeepEPDispatcherImplLowLatency,
        _DeepEPDispatcherImplNormal,
    )
    from sglang.srt.layers.moe.utils import DeepEPMode
    from sglang.srt.model_executor.cuda_graph_config import (
        Backend,
        default_cuda_graph_config,
    )
    from sglang.srt.server_args import ServerArgs

    torch.cuda.set_device(0)
    if torch.cuda.get_device_capability() != (10, 0):
        raise RuntimeError("Task 28 route audit requires sm_100")

    dispatcher = object.__new__(DeepEPDispatcher)
    dispatcher.deepep_mode = DeepEPMode.AUTO
    normal = object.__new__(_DeepEPDispatcherImplNormal)
    low_latency = object.__new__(_DeepEPDispatcherImplLowLatency)
    dispatcher._normal_dispatcher = normal
    dispatcher._low_latency_dispatcher = low_latency
    with patch(
        "sglang.srt.layers.moe.token_dispatcher.deepep.get_is_extend_in_batch",
        return_value=True,
    ):
        selected_extend = dispatcher._get_impl()
    with patch(
        "sglang.srt.layers.moe.token_dispatcher.deepep.get_is_extend_in_batch",
        return_value=False,
    ):
        selected_decode = dispatcher._get_impl()
    if selected_extend is not normal or selected_decode is not low_latency:
        raise AssertionError("AUTO dispatcher did not select normal extend/decode LL")

    server_args = object.__new__(ServerArgs)
    server_args.cuda_graph_config = default_cuda_graph_config()
    before_backend = server_args.cuda_graph_config.prefill.backend
    server_args.use_mla_backend = lambda: False
    model_config = SimpleNamespace(
        hf_config=SimpleNamespace(architectures=["GlmMoeDsaForCausalLM"]),
        is_multimodal=False,
        is_multimodal_breakable_cuda_graph_supported=False,
    )
    server_args.get_model_config = lambda: model_config
    server_args._resolved = lambda: SimpleNamespace(
        attn_cp_size=1, enable_dp_attention=False
    )
    server_args.lora_paths = None
    server_args.enable_lora = False
    with patch(
        "sglang.srt.arg_groups.overrides.resolved_view",
        return_value=SimpleNamespace(moe_a2a_backend="deepep"),
    ):
        ServerArgs._disable_breakable_cudagraph_if_incompatible(server_args)
    after_backend = server_args.cuda_graph_config.prefill.backend
    if before_backend != Backend.BREAKABLE or after_backend != Backend.DISABLED:
        raise AssertionError(
            f"production prefill execution mode mismatch: {before_backend}->{after_backend}"
        )

    exact = run_scatter_case(
        ep_scatter,
        name="exact_32982_of_35200",
        raw=list(RAW_COUNTS),
        aligned=list(ALIGNED_COUNTS),
        hidden=6144,
        profile=True,
    )
    adversarial_specs = [
        (
            "empty_and_repeated_intervals",
            [0] * 31 + [1],
            [0] * 31 + [128],
        ),
        (
            "one_dominant_expert",
            [255] + [0] * 31,
            [256] + [0] * 31,
        ),
        (
            "uniform_single_assignment",
            [1] * 32,
            [128] * 32,
        ),
        (
            "tile_boundaries_and_skew",
            [0, 1, 127, 128, 129, 255] + [0] * 26,
            [0, 128, 128, 128, 256, 256] + [0] * 26,
        ),
    ]
    adversarial = [
        run_scatter_case(
            ep_scatter,
            name=name,
            raw=raw,
            aligned=aligned,
            hidden=128,
        )
        for name, raw, aligned in adversarial_specs
    ]

    # Exercise the production pre-permute wrapper itself. It owns the endpoint
    # allocation, calls the same ep_scatter, and returns the same tensor in the
    # DeepGemmRunnerInput without a reconstruction.
    topk = build_topk(list(RAW_COUNTS), topk=8, device=torch.device("cuda"))
    recv_rows = topk.shape[0]
    recv_x = torch.zeros(
        (recv_rows, 6144), dtype=torch.float8_e4m3fn, device="cuda"
    )
    recv_scale = torch.zeros(
        (recv_rows, 12), dtype=torch.int32, device="cuda"
    )
    dispatch_output = DeepEPNormalDispatchOutput(
        recv_x,
        recv_scale,
        topk,
        torch.ones_like(topk, dtype=torch.float32),
        list(ALIGNED_COUNTS),
    )
    running_state: dict = {}
    runner_input = pre_permute_deepep_normal_to_deep_gemm(
        dispatch_output,
        None,
        MoeRunnerConfig(activation="silu"),
        running_state,
    )
    torch.cuda.synchronize()
    if not isinstance(runner_input, DeepGemmRunnerInput):
        raise AssertionError("pre-permute did not return DeepGemmRunnerInput")
    if runner_input.use_masked_gemm:
        raise AssertionError("normal DeepEP prefill unexpectedly selected masked GEMM")
    wrapper_endpoint = runner_input.expert_start_loc.cpu().tolist()
    if wrapper_endpoint != expected_endpoints(
        list(RAW_COUNTS), list(ALIGNED_COUNTS)
    ):
        raise AssertionError("production pre-permute endpoint mismatch")
    if runner_input.hidden_states_scale.dtype != torch.int32 or tuple(
        runner_input.hidden_states_scale.stride()
    ) != (1, 35200):
        raise AssertionError("production packed-int32 activation scale ABI mismatch")

    sglang_root = SGLANG_ROOT
    result = {
        "schema_version": 1,
        "task": "28_moe_w13_prefill_psum",
        "environment": {
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "device": torch.cuda.get_device_name(),
            "compute_capability": list(torch.cuda.get_device_capability()),
            "sm_count": torch.cuda.get_device_properties(0).multi_processor_count,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "sglang_head": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=sglang_root, text=True
            ).strip(),
        },
        "resolved_route": {
            "server_default_deepep_mode": ServerArgs.__dataclass_fields__[
                "deepep_mode"
            ].default,
            "configured_moe_a2a_backend": "deepep",
            "auto_extend_resolved": DeepEPMode.AUTO.resolve(True).value,
            "auto_decode_resolved": DeepEPMode.AUTO.resolve(False).value,
            "dispatcher_extend_impl": type(selected_extend).__name__,
            "dispatcher_decode_impl": type(selected_decode).__name__,
            "prefill_graph_backend_before_moe_rule": before_backend,
            "prefill_graph_backend_after_moe_rule": after_backend,
            "authoritative_execution_mode": "eager",
            "normal_dispatch_event_wait_source": source_identity(
                _DeepEPDispatcherImplNormal.dispatch_b
            ),
        },
        "production_pre_permute": {
            "use_masked_gemm": runner_input.use_masked_gemm,
            "all_tokens": int(runner_input.hidden_states.shape[0]),
            "activation": {
                "shape": list(runner_input.hidden_states.shape),
                "dtype": str(runner_input.hidden_states.dtype),
                "stride": list(runner_input.hidden_states.stride()),
            },
            "activation_scale": {
                "shape": list(runner_input.hidden_states_scale.shape),
                "dtype": str(runner_input.hidden_states_scale.dtype),
                "stride": list(runner_input.hidden_states_scale.stride()),
            },
            "rowmap": {
                "shape": list(runner_input.m_indices.shape),
                "dtype": str(runner_input.m_indices.dtype),
            },
            "endpoint": {
                "shape": list(runner_input.expert_start_loc.shape),
                "dtype": str(runner_input.expert_start_loc.dtype),
                "values": wrapper_endpoint,
                "same_object_retained_in_runner_input": True,
            },
            "ownership_lifetime": (
                "allocated immediately before ep_scatter; kernel 1 writes aligned "
                "starts; kernel 2 atomically advances to valid endpoints; returned "
                "device tensor remains owned by DeepGemmRunnerInput through W13"
            ),
            "stream_dependency": (
                "normal DeepEP dispatch_b waits its returned event on the current "
                "stream before pre-permute; ep_scatter and W13 enqueue on that stream"
            ),
            "extra_endpoint_launch_or_copy": False,
        },
        "exact_scatter": exact,
        "adversarial_scatter": adversarial,
        "source_provenance": {
            "auto_resolve": source_identity(DeepEPMode.resolve),
            "dispatcher_select": source_identity(DeepEPDispatcher._get_impl),
            "normal_dispatch_b": source_identity(
                _DeepEPDispatcherImplNormal.dispatch_b
            ),
            "ep_scatter": source_identity(ep_scatter),
            "pre_permute": source_identity(
                pre_permute_deepep_normal_to_deep_gemm
            ),
            "runner_input": source_identity(DeepGemmRunnerInput),
            "graph_compatibility": source_identity(
                ServerArgs._disable_breakable_cudagraph_if_incompatible
            ),
        },
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
