#!/usr/bin/env python3
"""Exact stock identity boundaries for GLM-5.2 shared-down prefill.

This is an A0 fairness harness, not a candidate benchmark.  It decomposes the
current SGLang standalone shared-expert route into the packed down leaf,
BF16-caller quantize-plus-down apply, complete shared MLP, and local merge
boundaries.  Both sides invoke the same current-source production operators.
The checkpoint-backed TP8/DP8/EP8 DeepEP overlap itself is deliberately not
fabricated on the four-GPU development host.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
SGLANG_ROOT = Path(
    os.environ.get("SGLANG_ROOT", REPO_ROOT.parent / "sglang")
).resolve(strict=True)
for path in (SGLANG_ROOT / "python", REPO_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from serving_native.task08_performance import (  # noqa: E402
    _initialize_production_pdl,
    _module_record,
    _run_lane,
)
from serving_native.task09_a1_probe import (  # noqa: E402
    _abi_record,
    _git_record,
    _identity_neutral,
    _kernel_dirs,
    _kernel_record,
)

M = 4096
HIDDEN = 6144
INTERMEDIATE = 2048
MERGED_GATE_UP = 2 * INTERMEDIATE
BLOCK_K = 128
PACKED_GATE_UP_WORDS = HIDDEN // BLOCK_K // 4
PACKED_DOWN_WORDS = INTERMEDIATE // BLOCK_K // 4
LANES = ("leaf", "apply", "shared_mlp", "merge")

Fn = Callable[[], None]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _packed_weight(
    torch: Any,
    deep_gemm: Any,
    *,
    rows: int,
    columns: int,
    generator: Any,
) -> tuple[Any, Any]:
    from sglang.srt.layers.quantization.fp8_utils import transform_scale_ue8m0

    bf16 = (
        torch.randn(
            (rows, columns),
            device="cuda",
            dtype=torch.bfloat16,
            generator=generator,
        )
        * (columns**-0.5)
    )
    fp8, scale_blocks = deep_gemm.utils.math.per_block_cast_to_fp8(
        bf16,
        use_ue8m0=True,
        gran_k=BLOCK_K,
    )
    packed = transform_scale_ue8m0(scale_blocks, mn=rows)
    del bf16, scale_blocks
    return fp8, packed


def _quantize(x: Any) -> tuple[Any, Any]:
    from sglang.kernels.ops.quantization.fp8_kernel import (
        sglang_per_token_group_quant_fp8,
    )

    return sglang_per_token_group_quant_fp8(
        x,
        BLOCK_K,
        column_major_scales=True,
        scale_tma_aligned=True,
        scale_ue8m0=True,
    )


def _tensor_record(tensor: Any) -> dict[str, Any]:
    return {
        "dtype": str(tensor.dtype),
        "shape": list(tensor.shape),
        "stride": list(tensor.stride()),
        "storage_offset": int(tensor.storage_offset()),
        "contiguous": bool(tensor.is_contiguous()),
        "pointer": int(tensor.data_ptr()),
    }


def _assert_tensor(
    tensor: Any,
    *,
    dtype: Any,
    shape: tuple[int, ...],
    stride: tuple[int, ...],
    name: str,
) -> None:
    if (
        tensor.dtype != dtype
        or tuple(tensor.shape) != shape
        or tuple(tensor.stride()) != stride
        or tensor.device.type != "cuda"
        or tensor.storage_offset() != 0
    ):
        raise RuntimeError(
            f"Task09 A0 ABI mismatch for {name}: "
            f"{tensor.dtype=} {tuple(tensor.shape)=} "
            f"{tuple(tensor.stride())=} {tensor.storage_offset()=}"
        )


def _source_record(path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "sha256": _sha256(path),
        "bytes": path.stat().st_size,
    }


def _build_inputs(torch: Any, deep_gemm: Any) -> dict[str, Any]:
    generator = torch.Generator(device="cuda")
    generator.manual_seed(20260730090)
    hidden = torch.randn(
        (M, HIDDEN),
        device="cuda",
        dtype=torch.bfloat16,
        generator=generator,
    )
    gate_up_weight, gate_up_scale = _packed_weight(
        torch,
        deep_gemm,
        rows=MERGED_GATE_UP,
        columns=HIDDEN,
        generator=generator,
    )
    down_weight, down_scale = _packed_weight(
        torch,
        deep_gemm,
        rows=HIDDEN,
        columns=INTERMEDIATE,
        generator=generator,
    )
    routed = torch.randn(
        (M, HIDDEN),
        device="cuda",
        dtype=torch.bfloat16,
        generator=generator,
    )
    inputs = {
        "hidden": hidden,
        "gate_up_weight": gate_up_weight,
        "gate_up_scale": gate_up_scale,
        "down_weight": down_weight,
        "down_scale": down_scale,
        "routed": routed,
    }
    _assert_tensor(
        hidden,
        dtype=torch.bfloat16,
        shape=(M, HIDDEN),
        stride=(HIDDEN, 1),
        name="hidden",
    )
    _assert_tensor(
        gate_up_weight,
        dtype=torch.float8_e4m3fn,
        shape=(MERGED_GATE_UP, HIDDEN),
        stride=(HIDDEN, 1),
        name="gate_up_weight",
    )
    _assert_tensor(
        gate_up_scale,
        dtype=torch.int32,
        shape=(MERGED_GATE_UP, PACKED_GATE_UP_WORDS),
        stride=(1, MERGED_GATE_UP),
        name="gate_up_scale",
    )
    _assert_tensor(
        down_weight,
        dtype=torch.float8_e4m3fn,
        shape=(HIDDEN, INTERMEDIATE),
        stride=(INTERMEDIATE, 1),
        name="down_weight",
    )
    _assert_tensor(
        down_scale,
        dtype=torch.int32,
        shape=(HIDDEN, PACKED_DOWN_WORDS),
        stride=(1, HIDDEN),
        name="down_scale",
    )
    _assert_tensor(
        routed,
        dtype=torch.bfloat16,
        shape=(M, HIDDEN),
        stride=(HIDDEN, 1),
        name="routed",
    )
    return inputs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jit-cache", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeat", type=int, default=50)
    args = parser.parse_args()
    if args.warmup < 3 or args.repeat < 50:
        raise ValueError("Task09 A0 requires warmup>=3 and repeat>=50")

    cache = args.jit_cache.resolve(strict=True)
    for name in ("DG_JIT_CACHE_DIR", "SGLANG_DG_CACHE_DIR"):
        configured = Path(os.environ.get(name, "")).resolve(strict=True)
        if configured != cache:
            raise RuntimeError(
                f"--jit-cache {cache} does not match {name} {configured}"
            )
    if _kernel_dirs(cache):
        raise RuntimeError("Task09 A0 requires a fresh bound JIT cache")

    import deep_gemm
    import sgl_kernel
    import torch

    if torch.cuda.device_count() != 1:
        raise RuntimeError("Task09 A0 requires one scheduler-selected B200")
    if torch.cuda.get_device_capability(0) != (10, 0):
        raise RuntimeError("Task09 A0 requires SM100")
    pdl = _initialize_production_pdl(deep_gemm)
    inputs = _build_inputs(torch, deep_gemm)
    rebound = Path(
        os.environ.get("DG_JIT_CACHE_DIR", "")
    ).resolve(strict=True)
    if rebound != cache:
        raise RuntimeError(
            f"SGLang rebound DG_JIT_CACHE_DIR to {rebound}, expected {cache}"
        )

    snapshots = {name: tensor.clone() for name, tensor in inputs.items()}
    stream = torch.cuda.Stream(device="cuda")
    stream.wait_stream(torch.cuda.current_stream())
    calls: dict[str, int] = {}

    def counted(name: str, function: Fn) -> Fn:
        def invoke() -> None:
            calls[name] = calls.get(name, 0) + 1
            function()

        return invoke

    gate_up_ref = torch.empty(
        (M, MERGED_GATE_UP), device="cuda", dtype=torch.bfloat16
    )
    swiglu_ref = torch.empty(
        (M, INTERMEDIATE), device="cuda", dtype=torch.bfloat16
    )
    down_ref = torch.empty(
        (M, HIDDEN), device="cuda", dtype=torch.bfloat16
    )
    hidden_q, hidden_s = _quantize(inputs["hidden"])
    before_gate_up = _kernel_dirs(cache)
    deep_gemm.fp8_gemm_nt(
        (hidden_q, hidden_s),
        (inputs["gate_up_weight"], inputs["gate_up_scale"]),
        gate_up_ref,
        compiled_dims="",
    )
    torch.cuda.synchronize()
    after_gate_up = _kernel_dirs(cache)
    gate_up_delta = after_gate_up - before_gate_up
    if len(gate_up_delta) != 1:
        raise RuntimeError(
            f"Task09 A0 gate-up emitted {len(gate_up_delta)} JIT kernels"
        )
    sgl_kernel.silu_and_mul(gate_up_ref, swiglu_ref)
    swiglu_q, swiglu_s = _quantize(swiglu_ref)
    before_down = _kernel_dirs(cache)
    deep_gemm.fp8_gemm_nt(
        (swiglu_q, swiglu_s),
        (inputs["down_weight"], inputs["down_scale"]),
        down_ref,
        compiled_dims="",
    )
    torch.cuda.synchronize()
    after_down = _kernel_dirs(cache)
    down_delta = after_down - before_down
    if len(down_delta) > 1:
        raise RuntimeError(
            f"Task09 A0 down emitted {len(down_delta)} JIT kernels"
        )
    if down_delta:
        down_directory = next(iter(down_delta))
        down_reused_gate_up_cubin = False
    else:
        # Dynamic dimensions are runtime launch arguments.  DeepGEMM may
        # therefore reuse one compatible tile/stage cubin across the gate-up
        # and down shapes.  Bind that reuse explicitly instead of inventing a
        # second material binary.
        down_directory = next(iter(gate_up_delta))
        if down_directory not in after_down:
            raise RuntimeError("Task09 A0 lost the bound dynamic JIT cubin")
        down_reused_gate_up_cubin = True

    # Freeze the exact packed activation produced by the stock prefix for the
    # leaf lane.  Apply/region lanes re-run the production quantizer.
    leaf_x = swiglu_q
    leaf_scale = swiglu_s
    gate_up_packed = (
        inputs["gate_up_weight"],
        inputs["gate_up_scale"],
    )
    down_packed = (inputs["down_weight"], inputs["down_scale"])

    buffers: dict[str, dict[str, Any]] = {}
    lanes: dict[str, Any] = {}

    def make_boundary(side: str, boundary: str) -> tuple[Fn, Fn, Any]:
        gate = torch.empty_like(gate_up_ref)
        activated = torch.empty_like(swiglu_ref)
        down = torch.empty_like(down_ref)
        buffers[f"{boundary}:{side}"] = {
            "gate_up": gate,
            "swiglu": activated,
            "down": down,
        }

        def prepare() -> None:
            gate.fill_(float("nan"))
            activated.fill_(float("nan"))
            down.fill_(float("nan"))

        if boundary == "leaf":

            def invoke() -> None:
                deep_gemm.fp8_gemm_nt(
                    (leaf_x, leaf_scale),
                    down_packed,
                    down,
                    compiled_dims="",
                )

        elif boundary == "apply":

            def invoke() -> None:
                dynamic_x = _quantize(swiglu_ref)
                deep_gemm.fp8_gemm_nt(
                    dynamic_x, down_packed, down, compiled_dims=""
                )

        elif boundary in ("shared_mlp", "merge"):

            def invoke() -> None:
                dynamic_hidden = _quantize(inputs["hidden"])
                deep_gemm.fp8_gemm_nt(
                    dynamic_hidden,
                    gate_up_packed,
                    gate,
                    compiled_dims="",
                )
                sgl_kernel.silu_and_mul(gate, activated)
                dynamic_down = _quantize(activated)
                deep_gemm.fp8_gemm_nt(
                    dynamic_down,
                    down_packed,
                    down,
                    compiled_dims="",
                )
                if boundary == "merge":
                    down.add_(inputs["routed"])

        else:
            raise AssertionError(boundary)
        return invoke, prepare, down

    metadata = {
        "leaf": {
            "boundary": "packed_shared_down_leaf_eager",
            "shape": [M, HIDDEN, INTERMEDIATE],
            "source": "deep_gemm.fp8_gemm_nt compiled_dims=''",
            "caller_owned_output": True,
            "packed_activation_from_exact_stock_prefix": True,
        },
        "apply": {
            "boundary": "bf16_quantize_plus_shared_down_apply_eager",
            "shape": [M, HIDDEN, INTERMEDIATE],
            "source": (
                "sglang_per_token_group_quant_fp8 packed UE8M0 + "
                "deep_gemm.fp8_gemm_nt compiled_dims=''"
            ),
            "caller_owned_output": True,
        },
        "shared_mlp": {
            "boundary": "complete_standalone_shared_mlp_eager",
            "shape": [M, HIDDEN, INTERMEDIATE],
            "source": (
                "stock gate_up quant/GEMM -> stock unclamped SwiGLU -> "
                "stock down quant/GEMM"
            ),
            "gate_up_shape": [M, MERGED_GATE_UP, HIDDEN],
            "down_shape": [M, HIDDEN, INTERMEDIATE],
        },
        "merge": {
            "boundary": "local_shared_routed_merge_eager",
            "shape": [M, HIDDEN],
            "source": (
                "complete stock shared MLP + current-source DeepEP merge "
                "arithmetic shared_output.add_(routed_output)"
            ),
            "checkpoint_backed_overlap_reached": False,
            "nonpromotional_reason": (
                "TP8/DP8/EP8 checkpoint and eight-GPU allocation unavailable"
            ),
        },
    }
    for boundary in LANES:
        reference, prepare_reference, reference_output = make_boundary(
            "reference", boundary
        )
        candidate, prepare_candidate, candidate_output = make_boundary(
            "candidate", boundary
        )
        result = _run_lane(
            torch,
            lane=f"a0_stock_identity_{boundary}_eager",
            stream=stream,
            reference=counted(f"{boundary}:reference", reference),
            candidate=counted(f"{boundary}:candidate", candidate),
            prepare_reference=prepare_reference,
            prepare_candidate=prepare_candidate,
            reference_output=reference_output,
            candidate_output=candidate_output,
            warmup=args.warmup,
            repeat=args.repeat,
            identity=True,
            metadata={**metadata[boundary], "identity": True},
        )
        if not _identity_neutral(result):
            raise RuntimeError(
                f"Task09 A0 {boundary} identity escaped [0.97,1.03]"
            )
        lanes[boundary] = result

    immutable = {
        name: bool(torch.equal(inputs[name], snapshot))
        for name, snapshot in snapshots.items()
    }
    if not all(immutable.values()):
        raise RuntimeError("Task09 A0 mutated a frozen input or weight")

    source_files = {
        "glm_moe_model": (
            SGLANG_ROOT / "python/sglang/srt/models/glm4_moe.py"
        ),
        "fp8_apply": (
            SGLANG_ROOT
            / "python/sglang/srt/layers/quantization/fp8_utils.py"
        ),
        "fp8_kernel": (
            SGLANG_ROOT
            / "python/sglang/kernels/ops/quantization/fp8_kernel.py"
        ),
        "activation": (
            SGLANG_ROOT / "python/sglang/srt/layers/activation.py"
        ),
    }
    document = {
        "schema": "task09_a0_boundaries_v1",
        "passed": True,
        "identity_neutral": True,
        "production_performance_mode": "eager",
        "graph_performance_promotional": False,
        "dimensions": {
            "m": M,
            "hidden": HIDDEN,
            "intermediate": INTERMEDIATE,
            "merged_gate_up": MERGED_GATE_UP,
        },
        "production_pdl": pdl,
        "inputs": {
            name: _tensor_record(tensor) for name, tensor in inputs.items()
        },
        "packed_down_activation": {
            **_abi_record(
                {
                    "x_fp8": leaf_x,
                    "x_scale": leaf_scale,
                    "weight_fp8": inputs["down_weight"],
                    "weight_scale": inputs["down_scale"],
                }
            ),
            "derived_from_stock_gate_up_and_swiglu": True,
        },
        "identity_lanes": lanes,
        "calls": calls,
        "immutability": {"passed": all(immutable.values()), "tensors": immutable},
        "jit": {
            "gate_up": _kernel_record(next(iter(gate_up_delta))),
            "down": {
                **_kernel_record(down_directory),
                "reused_gate_up_cubin": down_reused_gate_up_cubin,
            },
            "all_directories": [
                _kernel_record(path)
                for path in sorted(after_down, key=lambda item: item.name)
            ],
        },
        "module": _module_record(deep_gemm),
        "source_files": {
            name: _source_record(path.resolve(strict=True))
            for name, path in source_files.items()
        },
        "reachability_limit": {
            "local_exact_operator_sequence_reached": True,
            "local_merge_arithmetic_reached": True,
            "checkpoint_backed_tp8_deepep_overlap_reached": False,
            "reason": (
                "host has four B200s and cached metadata but no checkpoint "
                "weight shards or eight-GPU allocation"
            ),
        },
        "environment": {
            "python": sys.executable,
            "python_version": sys.version,
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "device_name": torch.cuda.get_device_name(0),
            "device_capability": list(torch.cuda.get_device_capability(0)),
            "cuda_visible_devices": os.environ.get(
                "CUDA_VISIBLE_DEVICES", ""
            ),
            "dg_jit_cache_dir": str(cache),
            "kernel_harness": _git_record(REPO_ROOT),
            "sglang": _git_record(SGLANG_ROOT),
            "git_status_after_measurement": subprocess.run(
                ["git", "status", "--short"],
                cwd=REPO_ROOT,
                check=True,
                text=True,
                capture_output=True,
            ).stdout.strip(),
            "timestamp_unix": time.time(),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(document, indent=2, sort_keys=True) + "\n"
    )
    print(
        json.dumps(
            {
                "passed": True,
                "identity_neutral": True,
                "lanes": {
                    name: [
                        series["performance_estimates"]
                        for series in result["series"]
                    ]
                    for name, result in lanes.items()
                },
                "jit": {
                    key: value["jit_key"]
                    for key, value in document["jit"].items()
                    if isinstance(value, dict) and "jit_key" in value
                },
                "output": str(args.output),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
