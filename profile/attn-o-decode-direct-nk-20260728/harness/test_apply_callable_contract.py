#!/usr/bin/env python3
"""CPU-only adversarial tests for the task-27 serving-native callable."""

from __future__ import annotations

import contextlib
import os
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from serving_native.runner import (
    _graph_mutation_target,
    _load_candidate,
    _pin_glm52_reference_flags,
)
from serving_native.workloads import WORKLOADS, get_workload


class FakeTensor:
    def __init__(self, shape, dtype, *, stride, device="cuda:0"):
        self.shape = shape
        self.dtype = dtype
        self.device = device
        self.is_cuda = True
        self._stride = stride

    def is_contiguous(self):
        return self._stride == (
            self.shape[1],
            1,
        )

    def stride(self):
        return self._stride


class ApplyCallableContractTest(unittest.TestCase):
    candidate_path = HERE / "compiled_nk_apply_candidate.py"

    def _fixture(self, *, m=16, family="fp8_linear_apply", name=None):
        state = {
            "constructors": [],
            "contexts": [],
            "configures": 0,
            "candidate_launches": 0,
        }
        bf16 = object()
        fp8 = object()
        int32 = object()
        fake_torch = SimpleNamespace(
            bfloat16=bf16,
            float8_e4m3fn=fp8,
            int32=int32,
        )

        def stock_runner(*_args, **_kwargs):
            return "stock"

        class CandidateRunner:
            def __init__(self, weight, weight_scale):
                self._weight = weight
                self._weight_scale = weight_scale

            def __call__(
                self,
                input,
                weight,
                block_size,
                weight_scale,
                input_scale=None,
                bias=None,
            ):
                state["candidate_launches"] += 1
                return {
                    "input": input,
                    "weight": weight,
                    "weight_scale": weight_scale,
                    "block_size": block_size,
                    "input_scale": input_scale,
                    "bias": bias,
                }

        class Fp8LinearMethod:
            def __init__(self, config):
                state["constructors"].append(self)
                self.quant_config = config
                self.weight_block_size = [128, 128]
                self.w8a8_block_fp8_linear = stock_runner

            def apply(self, layer, x):
                return self.w8a8_block_fp8_linear(
                    x,
                    layer.weight,
                    self.weight_block_size,
                    layer.weight_scale_inv,
                    input_scale=None,
                    bias=None,
                )

        def configure(layer):
            state["configures"] += 1
            if layer.quant_method.w8a8_block_fp8_linear is not stock_runner:
                return False
            layer.quant_method.w8a8_block_fp8_linear = CandidateRunner(
                layer.weight,
                layer.weight_scale_inv,
            )
            layer._glm52_attn_o_decode_direct_nk = True
            return True

        fp8_utils = types.ModuleType(
            "sglang.srt.layers.quantization.fp8_utils"
        )
        fp8_utils.deepgemm_w8a8_block_fp8_linear_with_fallback = stock_runner
        fp8_utils.Glm52AttnODecodeDirectNkRunner = CandidateRunner
        fp8_utils._is_glm52_attn_o_decode_direct_nk_build_supported = (
            lambda: True
        )
        fp8_module = types.ModuleType("sglang.srt.layers.quantization.fp8")
        fp8_module.Fp8LinearMethod = Fp8LinearMethod
        fp8_module.configure_glm52_attn_o_decode_direct_nk = configure

        class ForwardMode:
            DECODE = object()

        @contextlib.contextmanager
        def task_context(mode, local_m):
            state["contexts"].append((mode, local_m))
            yield

        context_module = types.ModuleType(
            "sglang.srt.layers.glm52_opt.context"
        )
        context_module.attn_o_direct_nk_context = task_context
        forward_module = types.ModuleType(
            "sglang.srt.model_executor.forward_batch_info"
        )
        forward_module.ForwardMode = ForwardMode

        module_names = (
            "sglang",
            "sglang.srt",
            "sglang.srt.layers",
            "sglang.srt.layers.quantization",
            "sglang.srt.layers.glm52_opt",
            "sglang.srt.model_executor",
        )
        modules = {name: types.ModuleType(name) for name in module_names}
        for package in modules.values():
            package.__path__ = []
        modules.update(
            {
                fp8_utils.__name__: fp8_utils,
                fp8_module.__name__: fp8_module,
                context_module.__name__: context_module,
                forward_module.__name__: forward_module,
            }
        )
        modules["sglang.srt.layers.quantization"].fp8_utils = fp8_utils

        config = object()
        stock_method = Fp8LinearMethod(config)
        weight = FakeTensor(
            (6144, 16384),
            fp8,
            stride=(16384, 1),
        )
        weight_scale = FakeTensor(
            (6144, 32),
            int32,
            stride=(1, 6144),
        )
        x_bf16 = FakeTensor(
            (m, 16384),
            bf16,
            stride=(16384, 1),
        )
        stock_layer = SimpleNamespace(
            weight=weight,
            weight_scale_inv=weight_scale,
            prefix="model.layers.0.self_attn.o_proj",
            input_size_per_partition=16384,
            quant_method=stock_method,
        )
        inputs = {
            "x_bf16": x_bf16,
            "weight_fp8": weight,
            "weight_scale": weight_scale,
            "fp8_config": config,
            "stock_layer": stock_layer,
        }

        class Runtime:
            def __init__(self):
                self.torch = fake_torch
                self.workload = SimpleNamespace(
                    name=name or f"linear_attn_o_apply_decode_m{m}",
                    family=family,
                    phase="decode",
                    world_size=1,
                    source_symbol=(
                        "sglang.srt.layers.quantization.fp8."
                        "Fp8LinearMethod.apply"
                    ),
                    params={"m": m, "n": 6144, "k": 16384},
                )
                self.reference_calls = 0

            def reference(self, *_args, **_kwargs):
                self.reference_calls += 1
                raise AssertionError("candidate delegated to runner reference")

        return SimpleNamespace(
            modules=modules,
            inputs=inputs,
            runtime=Runtime(),
            state=state,
            stock_layer=stock_layer,
            ForwardMode=ForwardMode,
        )

    def _load(self):
        module = _load_candidate(str(self.candidate_path))
        self.assertIsNotNone(module)
        return module

    def test_callable_owns_distinct_cached_candidate_without_delegation(self):
        fixture = self._fixture()
        with mock.patch.dict(
            os.environ,
            {
                "SGLANG_GLM52_OPT": "0",
                "SGLANG_OPT_GLM52_ATTN_O_DECODE_DIRECT_NK": "0",
            },
            clear=False,
        ), mock.patch.dict(sys.modules, fixture.modules, clear=False):
            candidate = self._load()
            first = candidate.run(fixture.inputs, fixture.runtime)
            layer = candidate.get_candidate_layer(
                fixture.inputs,
                fixture.runtime,
            )
            second = candidate.run(fixture.inputs, fixture.runtime)

        self.assertIsNot(layer, fixture.stock_layer)
        self.assertIsNot(
            layer.quant_method,
            fixture.stock_layer.quant_method,
        )
        self.assertIs(layer.weight, fixture.inputs["weight_fp8"])
        self.assertIs(
            layer.weight_scale_inv,
            fixture.inputs["weight_scale"],
        )
        self.assertIs(first["input"], fixture.inputs["x_bf16"])
        self.assertIs(second["input"], fixture.inputs["x_bf16"])
        self.assertEqual(len(fixture.state["constructors"]), 2)
        self.assertEqual(fixture.state["configures"], 1)
        self.assertEqual(fixture.state["candidate_launches"], 2)
        self.assertEqual(
            fixture.state["contexts"],
            [
                (fixture.ForwardMode.DECODE, 16),
                (fixture.ForwardMode.DECODE, 16),
            ],
        )
        self.assertEqual(fixture.runtime.reference_calls, 0)

    def test_wrong_m_name_and_family_fail_closed_before_configuration(self):
        cases = (
            self._fixture(m=8),
            self._fixture(name="linear_attn_o_decode_m16"),
            self._fixture(family="packed_fp8_gemm"),
        )
        for fixture in cases:
            with self.subTest(
                family=fixture.runtime.workload.family,
                name=fixture.runtime.workload.name,
            ):
                with mock.patch.dict(
                    os.environ,
                    {
                        "SGLANG_GLM52_OPT": "0",
                        "SGLANG_OPT_GLM52_ATTN_O_DECODE_DIRECT_NK": "0",
                    },
                    clear=False,
                ), mock.patch.dict(sys.modules, fixture.modules, clear=False):
                    candidate = self._load()
                    with self.assertRaises(RuntimeError):
                        candidate.run(fixture.inputs, fixture.runtime)
                self.assertEqual(fixture.state["configures"], 0)
                self.assertEqual(fixture.runtime.reference_calls, 0)

    def test_runner_pins_both_reference_controls_off(self):
        with mock.patch.dict(
            os.environ,
            {
                "SGLANG_GLM52_OPT": "1",
                "SGLANG_OPT_GLM52_ATTN_O_DECODE_DIRECT_NK": "1",
            },
            clear=False,
        ):
            _pin_glm52_reference_flags()
            self.assertEqual(os.environ["SGLANG_GLM52_OPT"], "0")
            self.assertEqual(
                os.environ["SGLANG_OPT_GLM52_ATTN_O_DECODE_DIRECT_NK"],
                "0",
            )

    def test_graph_mutation_target_is_family_exact(self):
        x_bf16 = object()
        x_fp8 = object()
        unrelated_x = object()
        apply_runtime = SimpleNamespace(
            workload=SimpleNamespace(family="fp8_linear_apply")
        )
        packed_runtime = SimpleNamespace(
            workload=SimpleNamespace(family="packed_fp8_gemm")
        )
        self.assertIs(
            _graph_mutation_target(
                apply_runtime,
                {
                    "x_bf16": x_bf16,
                    "x": unrelated_x,
                    "x_fp8": x_fp8,
                },
            ),
            x_bf16,
        )
        self.assertIs(
            _graph_mutation_target(
                packed_runtime,
                {"x_bf16": x_bf16, "x_fp8": x_fp8},
            ),
            x_fp8,
        )
        wrong_runtime = SimpleNamespace(
            workload=SimpleNamespace(family="bf16_linear")
        )
        with self.assertRaises(RuntimeError):
            _graph_mutation_target(
                wrong_runtime,
                {"x_bf16": x_bf16, "x_fp8": x_fp8},
            )

    def test_canonical_workloads_are_new_apply_boundary_not_packed_leaf(self):
        self.assertEqual(len(WORKLOADS), 42)
        for m in (16, 32):
            workload = get_workload(
                f"linear_attn_o_apply_decode_m{m}"
            )
            self.assertEqual(workload.family, "fp8_linear_apply")
            self.assertEqual(workload.phase, "decode")
            self.assertEqual(workload.world_size, 1)
            self.assertEqual(
                workload.source_symbol,
                "sglang.srt.layers.quantization.fp8.Fp8LinearMethod.apply",
            )
            self.assertEqual(workload.execution_modes, ("eager", "cuda_graph"))
            self.assertEqual(
                (workload.params["m"], workload.params["n"], workload.params["k"]),
                (m, 6144, 16384),
            )


if __name__ == "__main__":
    unittest.main()
