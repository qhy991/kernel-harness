#!/usr/bin/env python3
"""CPU-only adversarial tests for the task-27 serving-native callable."""

from __future__ import annotations

import contextlib
import inspect
import os
import subprocess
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

    def _fixture(
        self,
        *,
        m=16,
        family="fp8_linear_apply",
        name=None,
        workload_n=6144,
        workload_k=16384,
        stock_x_shared=True,
        stock_weight_shared=True,
        stock_scale_shared=True,
        configure_runner="dispatch",
        sm100=True,
        jit_deepgemm=True,
        packed_ue8m0=True,
        compiled_dims=True,
    ):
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

        def candidate_dispatch(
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

        def wrong_dispatch(*_args, **_kwargs):
            raise AssertionError("wrong dispatcher must never run")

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
            layer.quant_method.w8a8_block_fp8_linear = {
                "dispatch": candidate_dispatch,
                "stock": stock_runner,
                "wrong": wrong_dispatch,
            }[configure_runner]
            layer._glm52_attn_o_decode_direct_nk = True
            return True

        fp8_utils = types.ModuleType(
            "sglang.srt.layers.quantization.fp8_utils"
        )
        fp8_utils.deepgemm_w8a8_block_fp8_linear_with_fallback = stock_runner
        fp8_utils.deepgemm_w8a8_block_fp8_linear_attn_o_decode_direct_nk_dispatch = (
            candidate_dispatch
        )
        fp8_utils._is_sm100_supported = sm100
        fp8_utils.deep_gemm_wrapper = SimpleNamespace(
            ENABLE_JIT_DEEPGEMM=jit_deepgemm,
            DEEPGEMM_SCALE_UE8M0=packed_ue8m0,
            DEEPGEMM_SUPPORTS_COMPILED_DIMS=compiled_dims,
        )
        fp8_utils._is_glm52_attn_o_decode_direct_nk_build_supported = (
            lambda: sm100
            and jit_deepgemm
            and packed_ue8m0
            and compiled_dims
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
            weight=(
                weight
                if stock_weight_shared
                else FakeTensor(
                    (6144, 16384),
                    fp8,
                    stride=(16384, 1),
                )
            ),
            weight_scale_inv=(
                weight_scale
                if stock_scale_shared
                else FakeTensor(
                    (6144, 32),
                    int32,
                    stride=(1, 6144),
                )
            ),
            prefix="model.layers.0.self_attn.o_proj",
            input_size_per_partition=16384,
            quant_method=stock_method,
            _serving_native_x_bf16=(
                x_bf16 if stock_x_shared else object()
            ),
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
                    params={"m": m, "n": workload_n, "k": workload_k},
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
        self.assertIs(
            layer._serving_native_x_bf16,
            fixture.stock_layer._serving_native_x_bf16,
        )
        self.assertIs(layer.weight, fixture.inputs["weight_fp8"])
        self.assertIs(
            layer.weight_scale_inv,
            fixture.inputs["weight_scale"],
        )
        self.assertIs(
            layer.quant_method.w8a8_block_fp8_linear,
            fixture.modules[
                "sglang.srt.layers.quantization.fp8_utils"
            ].deepgemm_w8a8_block_fp8_linear_attn_o_decode_direct_nk_dispatch,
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

    def test_both_exact_m_buckets_reach_the_dispatcher(self):
        for m in (16, 32):
            fixture = self._fixture(m=m)
            with self.subTest(m=m), mock.patch.dict(
                os.environ,
                {
                    "SGLANG_GLM52_OPT": "0",
                    "SGLANG_OPT_GLM52_ATTN_O_DECODE_DIRECT_NK": "0",
                },
                clear=False,
            ), mock.patch.dict(sys.modules, fixture.modules, clear=False):
                candidate = self._load()
                result = candidate.run(fixture.inputs, fixture.runtime)
            self.assertIs(result["input"], fixture.inputs["x_bf16"])
            self.assertEqual(fixture.state["candidate_launches"], 1)
            self.assertEqual(fixture.runtime.reference_calls, 0)

    def test_wrong_m_name_family_n_and_k_fail_closed_before_configuration(self):
        cases = (
            self._fixture(m=8),
            self._fixture(name="linear_attn_o_decode_m16"),
            self._fixture(family="packed_fp8_gemm"),
            self._fixture(workload_n=6145),
            self._fixture(workload_k=16385),
        )
        for fixture in cases:
            with self.subTest(
                family=fixture.runtime.workload.family,
                name=fixture.runtime.workload.name,
                params=fixture.runtime.workload.params,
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
                self.assertEqual(fixture.state["candidate_launches"], 0)
                self.assertEqual(fixture.runtime.reference_calls, 0)

    def test_stock_candidate_tensor_identity_is_fail_closed(self):
        cases = {
            "x": self._fixture(stock_x_shared=False),
            "weight": self._fixture(stock_weight_shared=False),
            "scale": self._fixture(stock_scale_shared=False),
        }
        for name, fixture in cases.items():
            with self.subTest(tensor=name), mock.patch.dict(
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
            self.assertEqual(fixture.state["candidate_launches"], 0)
            self.assertEqual(fixture.runtime.reference_calls, 0)

    def test_packed_ue8m0_tensor_abi_guards_fail_before_configuration(self):
        cases = {}
        for name in (
            "input_shape",
            "input_stride",
            "input_dtype",
            "input_cuda",
            "weight_shape",
            "weight_stride",
            "weight_dtype",
            "weight_cuda",
            "scale_shape",
            "scale_stride",
            "scale_dtype",
            "scale_cuda",
            "device_identity",
        ):
            fixture = self._fixture()
            x_bf16 = fixture.inputs["x_bf16"]
            weight = fixture.inputs["weight_fp8"]
            scale = fixture.inputs["weight_scale"]
            if name == "input_shape":
                x_bf16.shape = (16, 16383)
            elif name == "input_stride":
                x_bf16._stride = (1, 16)
            elif name == "input_dtype":
                x_bf16.dtype = object()
            elif name == "input_cuda":
                x_bf16.is_cuda = False
            elif name == "weight_shape":
                weight.shape = (6144, 16383)
            elif name == "weight_stride":
                weight._stride = (1, 6144)
            elif name == "weight_dtype":
                weight.dtype = object()
            elif name == "weight_cuda":
                weight.is_cuda = False
            elif name == "scale_shape":
                scale.shape = (6144, 31)
            elif name == "scale_stride":
                scale._stride = (32, 1)
            elif name == "scale_dtype":
                scale.dtype = object()
            elif name == "scale_cuda":
                scale.is_cuda = False
            elif name == "device_identity":
                scale.device = "cuda:1"
            cases[name] = fixture

        for name, fixture in cases.items():
            with self.subTest(abi_guard=name), mock.patch.dict(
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
            self.assertEqual(fixture.state["candidate_launches"], 0)

    def test_candidate_runner_must_be_exact_production_dispatcher(self):
        for runner in ("stock", "wrong"):
            fixture = self._fixture(configure_runner=runner)
            with self.subTest(runner=runner), mock.patch.dict(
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
            self.assertEqual(fixture.state["configures"], 1)
            self.assertEqual(fixture.state["candidate_launches"], 0)
            self.assertEqual(fixture.runtime.reference_calls, 0)

    def test_sm100_packed_ue8m0_and_compiled_dims_are_independent_guards(self):
        cases = {
            "sm100": self._fixture(sm100=False),
            "jit_deepgemm": self._fixture(jit_deepgemm=False),
            "packed_ue8m0": self._fixture(packed_ue8m0=False),
            "compiled_dims": self._fixture(compiled_dims=False),
        }
        for name, fixture in cases.items():
            with self.subTest(build_guard=name), mock.patch.dict(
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
            self.assertEqual(fixture.state["candidate_launches"], 0)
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

    def test_candidate_rejects_either_reference_flag_drift(self):
        for flag in (
            "SGLANG_GLM52_OPT",
            "SGLANG_OPT_GLM52_ATTN_O_DECODE_DIRECT_NK",
        ):
            fixture = self._fixture()
            environment = {
                "SGLANG_GLM52_OPT": "0",
                "SGLANG_OPT_GLM52_ATTN_O_DECODE_DIRECT_NK": "0",
            }
            environment[flag] = "1"
            with self.subTest(flag=flag), mock.patch.dict(
                os.environ,
                environment,
                clear=False,
            ), mock.patch.dict(sys.modules, fixture.modules, clear=False):
                candidate = self._load()
                with self.assertRaises(RuntimeError):
                    candidate.run(fixture.inputs, fixture.runtime)
            self.assertEqual(fixture.state["configures"], 0)
            self.assertEqual(fixture.state["candidate_launches"], 0)

    def test_runner_pins_both_flags_before_candidate_or_runtime_imports(self):
        runner_source = inspect.getsource(
            sys.modules[_pin_glm52_reference_flags.__module__]
        )
        module_pin = runner_source.index(
            "\n_pin_glm52_reference_flags()\n"
        )
        first_serving_import = runner_source.index(
            "\nfrom serving_native.audit_result import"
        )
        self.assertLess(module_pin, first_serving_import)

        runtime_source = inspect.getsource(
            sys.modules[_pin_glm52_reference_flags.__module__].Runtime.__init__
        )
        self.assertLess(
            runtime_source.index("_pin_glm52_reference_flags()"),
            runtime_source.index("import torch"),
        )
        run_task_source = inspect.getsource(
            sys.modules[_pin_glm52_reference_flags.__module__].run_task
        )
        self.assertLess(
            run_task_source.index("_pin_glm52_reference_flags()"),
            run_task_source.index("_load_candidate(candidate_path)"),
        )

        environment = os.environ.copy()
        environment.update(
            {
                "SGLANG_GLM52_OPT": "1",
                "SGLANG_OPT_GLM52_ATTN_O_DECODE_DIRECT_NK": "1",
                "CUDA_VISIBLE_DEVICES": "",
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONPATH": str(REPO_ROOT),
            }
        )
        output = subprocess.check_output(
            [
                sys.executable,
                "-c",
                (
                    "import os; import serving_native.runner; "
                    "print(os.environ['SGLANG_GLM52_OPT'], "
                    "os.environ['SGLANG_OPT_GLM52_ATTN_O_DECODE_DIRECT_NK'])"
                ),
            ],
            cwd=REPO_ROOT,
            env=environment,
            text=True,
        )
        self.assertEqual(output.strip(), "0 0")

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
