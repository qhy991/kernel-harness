#!/usr/bin/env python3
"""Exact packed-ABI trace, component, CUDA-graph, and profiler driver.

This uses ``serving_native.Runtime`` to build the same tensors as
``linear_attn_o_decode_m16/m32``.  The layer modes additionally enter the real
SGLang ``Fp8LinearMethod.apply`` path with an ``o_proj`` prefix and decode
forward context, so the trace covers activation quantization, production packed
scale layout, GLM-5.2 dispatch, and the DeepGEMM call.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
from pathlib import Path
from types import SimpleNamespace

# The production server precompiles a broad M sweep at startup.  This focused
# driver has fixed M=16/32 and JIT-compiles only the exact kernels it measures;
# otherwise every fresh profiler cache would spend minutes compiling unrelated
# shapes before the requested launch.
os.environ.setdefault("SGLANG_JIT_DEEPGEMM_PRECOMPILE", "0")


def _summary(values):
    ordered = sorted(values)
    p95_index = min(len(ordered) - 1, max(0, int(0.95 * len(ordered)) - 1))
    return {
        "median_us": statistics.median(values) * 1000.0,
        "min_us": min(values) * 1000.0,
        "p95_us": ordered[p95_index] * 1000.0,
        "samples_us": [value * 1000.0 for value in values],
    }


def _event_measure(torch, fn, warmup, repeat):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    values = []
    for _ in range(repeat):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        values.append(float(start.elapsed_time(end)))
    return _summary(values)


def _set_opt(enabled: bool, m: int) -> None:
    os.environ["SGLANG_GLM52_OPT"] = "1" if enabled else "0"
    os.environ["SGLANG_GLM52_OPT_PROFILE"] = "serving_safe"
    os.environ["SGLANG_GLM52_OPT_OPS"] = "o_proj"
    os.environ["SGLANG_GLM52_OPT_M_BUCKETS"] = f"o_proj:{m}"


class Driver:
    def __init__(self, m: int):
        from serving_native.runner import Runtime
        from serving_native.workloads import get_workload

        self.m = m
        self.runtime = Runtime(get_workload(f"linear_attn_o_decode_m{m}"))
        self.torch = self.runtime.torch
        self.inputs = self.runtime.build_inputs()
        self.preallocated_default = self.inputs["x_fp8"].new_empty(
            (m, self.inputs["weight_fp8"].shape[0]), dtype=self.torch.bfloat16
        )
        self.preallocated_nk = self.torch.empty_like(self.preallocated_default)
        self.x_bf16 = self.torch.randn(
            (m, self.inputs["weight_fp8"].shape[1]),
            device=self.runtime.device,
            dtype=self.torch.bfloat16,
            generator=self.runtime._generator(101),
        )
        self._layer_method = None
        self._layer = None

    def close(self):
        self.runtime.close()

    def stock(self):
        return self.runtime.reference(self.inputs).observed

    def direct_default(self):
        import deep_gemm

        x = self.inputs["x_fp8"]
        weight = self.inputs["weight_fp8"]
        out = x.new_empty((self.m, weight.shape[0]), dtype=self.torch.bfloat16)
        deep_gemm.fp8_gemm_nt(
            (x, self.inputs["x_scale"]),
            (weight, self.inputs["weight_scale"]),
            out,
        )
        return out

    def direct_nk(self):
        import deep_gemm

        x = self.inputs["x_fp8"]
        weight = self.inputs["weight_fp8"]
        out = x.new_empty((self.m, weight.shape[0]), dtype=self.torch.bfloat16)
        deep_gemm.fp8_gemm_nt(
            (x, self.inputs["x_scale"]),
            (weight, self.inputs["weight_scale"]),
            out,
            compiled_dims="nk",
        )
        return out

    def gemm_default_preallocated(self):
        import deep_gemm

        deep_gemm.fp8_gemm_nt(
            (self.inputs["x_fp8"], self.inputs["x_scale"]),
            (self.inputs["weight_fp8"], self.inputs["weight_scale"]),
            self.preallocated_default,
        )
        return self.preallocated_default

    def gemm_nk_preallocated(self):
        import deep_gemm

        deep_gemm.fp8_gemm_nt(
            (self.inputs["x_fp8"], self.inputs["x_scale"]),
            (self.inputs["weight_fp8"], self.inputs["weight_scale"]),
            self.preallocated_nk,
            compiled_dims="nk",
        )
        return self.preallocated_nk

    def glm52_dispatch(self):
        from sglang.srt.layers.glm52_opt.context import op_context
        from sglang.srt.layers.glm52_opt.dispatch import try_dispatch_fp8_gemm

        _set_opt(True, self.m)
        with op_context("o_proj"):
            out = try_dispatch_fp8_gemm(
                self.inputs["x_fp8"],
                self.inputs["weight_fp8"],
                self.inputs["x_scale"],
                self.inputs["weight_scale"],
                self.inputs["block_size"],
                self.torch.bfloat16,
            )
        if out is None:
            raise RuntimeError("o_proj GLM-5.2 dispatch unexpectedly fell back")
        return out

    def _ensure_layer(self):
        if self._layer_method is not None:
            return
        from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8LinearMethod

        config = Fp8Config(
            is_checkpoint_fp8_serialized=True,
            activation_scheme="dynamic",
            weight_block_size=[128, 128],
        )
        self._layer_method = Fp8LinearMethod(config)
        self._layer = SimpleNamespace(
            weight=self.inputs["weight_fp8"],
            weight_scale_inv=self.inputs["weight_scale"],
            prefix="model.layers.0.self_attn.o_proj",
        )

    def layer(self, optimized: bool):
        from sglang.srt.layers.glm52_opt.context import set_forward_mode
        from sglang.srt.model_executor.forward_batch_info import ForwardMode

        self._ensure_layer()
        _set_opt(optimized, self.m)
        set_forward_mode(ForwardMode.DECODE, self.m)
        return self._layer_method.apply(self._layer, self.x_bf16)

    def call(self, variant: str):
        if variant == "stock":
            return self.stock
        if variant == "compiled_nk":
            return self.direct_nk
        if variant == "glm52_dispatch":
            return self.glm52_dispatch
        if variant == "layer_stock":
            return lambda: self.layer(False)
        if variant == "layer_candidate":
            return lambda: self.layer(True)
        raise ValueError(variant)

    def capture(self, fn):
        torch = self.torch
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                fn()
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            static_out = fn()
        return graph, static_out

    def components(self, warmup: int, repeat: int):
        torch = self.torch

        def allocate_only():
            return self.inputs["x_fp8"].new_empty(
                (self.m, self.inputs["weight_fp8"].shape[0]),
                dtype=torch.bfloat16,
            )

        def packed_scale_passthrough():
            if (
                self.inputs["x_scale"].dtype != torch.int32
                or self.inputs["weight_scale"].dtype != torch.int32
            ):
                raise RuntimeError("production scales are not packed int32 UE8M0")
            return self.inputs["x_scale"], self.inputs["weight_scale"]

        def output_conversion_noop():
            return self.preallocated_nk.to(dtype=torch.bfloat16).view(
                self.m, self.inputs["weight_fp8"].shape[0]
            )

        measurements = {}
        for name, fn in (
            ("output_allocation", allocate_only),
            ("scale_layout_passthrough", packed_scale_passthrough),
            ("gemm_preallocated_default", self.gemm_default_preallocated),
            ("gemm_preallocated_nk", self.gemm_nk_preallocated),
            ("stock_total", self.stock),
            ("direct_default_total", self.direct_default),
            ("compiled_nk_total", self.direct_nk),
            ("glm52_dispatch_total", self.glm52_dispatch),
            ("output_conversion_noop", output_conversion_noop),
            ("layer_stock_quant_plus_gemm", lambda: self.layer(False)),
            ("layer_candidate_quant_plus_gemm", lambda: self.layer(True)),
        ):
            measurements[name] = _event_measure(torch, fn, warmup, repeat)

        stock = self.stock()
        candidate = self.direct_nk()
        torch.cuda.synchronize()
        measurements["correctness"] = {
            "low_level_allclose": bool(
                torch.allclose(stock.float(), candidate.float(), rtol=2e-2, atol=2e-2)
            ),
            "low_level_max_abs": float(
                (stock.float() - candidate.float()).abs().max().item()
            ),
        }
        return measurements

    def graph_check(self, repeat: int):
        torch = self.torch
        stock_graph, stock_out = self.capture(lambda: self.layer(False))
        for _ in range(repeat):
            stock_graph.replay()
        torch.cuda.synchronize()
        stock_snapshot = stock_out.clone()

        candidate_graph, candidate_out = self.capture(lambda: self.layer(True))
        for _ in range(repeat):
            candidate_graph.replay()
        torch.cuda.synchronize()

        graph_timing = {
            "stock": _event_measure(torch, stock_graph.replay, 3, repeat),
            "candidate": _event_measure(torch, candidate_graph.replay, 3, repeat),
        }
        graph_timing["paired_speedup_from_medians"] = (
            graph_timing["stock"]["median_us"]
            / graph_timing["candidate"]["median_us"]
        )
        graph_timing["correctness"] = {
            "allclose": bool(
                torch.allclose(
                    stock_snapshot.float(),
                    candidate_out.float(),
                    rtol=2e-2,
                    atol=2e-2,
                )
            ),
            "max_abs": float(
                (stock_snapshot.float() - candidate_out.float()).abs().max().item()
            ),
        }
        return graph_timing


def _profile_range(torch, fn, repeats: int, use_profiler_api: bool):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    if use_profiler_api:
        torch.cuda.cudart().cudaProfilerStart()
    torch.cuda.nvtx.range_push("attn_o_decode_profile")
    for _ in range(repeats):
        fn()
    torch.cuda.nvtx.range_pop()
    torch.cuda.synchronize()
    if use_profiler_api:
        torch.cuda.cudart().cudaProfilerStop()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--m", type=int, choices=(16, 32), required=True)
    parser.add_argument(
        "--variant",
        choices=(
            "stock",
            "compiled_nk",
            "glm52_dispatch",
            "layer_stock",
            "layer_candidate",
        ),
    )
    parser.add_argument("--components", action="store_true")
    parser.add_argument("--graph-check", action="store_true")
    parser.add_argument("--graph-profile", action="store_true")
    parser.add_argument("--cuda-profiler-range", action="store_true")
    parser.add_argument("--profile-repeats", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeat", type=int, default=50)
    parser.add_argument("--output")
    args = parser.parse_args()

    driver = Driver(args.m)
    try:
        payload = {
            "m": args.m,
            "shape": [args.m, 16384, 6144],
            "device": driver.torch.cuda.get_device_name(0),
            "x_scale": {
                "dtype": str(driver.inputs["x_scale"].dtype),
                "shape": list(driver.inputs["x_scale"].shape),
                "stride": list(driver.inputs["x_scale"].stride()),
            },
            "weight_scale": {
                "dtype": str(driver.inputs["weight_scale"].dtype),
                "shape": list(driver.inputs["weight_scale"].shape),
                "stride": list(driver.inputs["weight_scale"].stride()),
            },
        }
        if args.components:
            payload["components"] = driver.components(args.warmup, args.repeat)
        elif args.graph_check:
            payload["graph"] = driver.graph_check(args.repeat)
        elif args.variant:
            fn = driver.call(args.variant)
            if args.graph_profile:
                graph, _ = driver.capture(fn)
                fn = graph.replay
            _profile_range(
                driver.torch,
                fn,
                args.profile_repeats,
                args.cuda_profiler_range,
            )
            payload["profiled_variant"] = args.variant
            payload["graph_profile"] = args.graph_profile
            payload["profile_repeats"] = args.profile_repeats
        else:
            parser.error("select --components, --graph-check, or --variant")

        rendered = json.dumps(payload, indent=2, sort_keys=True)
        print(rendered, flush=True)
        if args.output:
            output = Path(args.output).resolve()
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(rendered + "\n")
        return 0
    finally:
        driver.close()


if __name__ == "__main__":
    raise SystemExit(main())
