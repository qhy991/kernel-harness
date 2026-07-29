"""Leased-GPU owner for same-base contiguous-prefill W2 modules."""

from __future__ import annotations

import importlib
import os
from pathlib import Path
from typing import Any


class W2PrefillRuntime:
    """Bind stock/stage8/stage7 modules and expose fixed-layout launchers."""

    def __init__(
        self,
        torch_module: Any,
        device: Any,
        *,
        manifest_path: Path,
        reference_variant: str,
        reference_layout: str,
        candidate_variant: str,
        candidate_layout: str,
    ) -> None:
        from sglang.srt.layers.glm52_opt import w2_prefill

        self.torch = torch_module
        self.device = device
        self.manifest_path = manifest_path.expanduser().resolve()
        self.reference_variant = reference_variant
        self.reference_layout = reference_layout
        self.candidate_variant = candidate_variant
        self.candidate_layout = candidate_layout
        for variant in (reference_variant, candidate_variant):
            if variant not in ("stock", "psum", "stage7"):
                raise ValueError(f"unsupported prefill W2 variant: {variant}")
        for layout in (reference_layout, candidate_layout):
            if layout not in ("rowmap", "psum"):
                raise ValueError(f"unsupported prefill W2 layout: {layout}")
        gpu_id = int(device.index or 0)
        if int(torch_module.cuda.current_device()) != gpu_id:
            raise RuntimeError(
                "prefill W2 harness initialized before assigned GPU became current"
            )
        if torch_module.cuda.get_device_capability(gpu_id) != (10, 0):
            raise RuntimeError("prefill W2 harness requires an sm_100 B200")

        required_variants = ["stock"]
        for name in (reference_variant, candidate_variant):
            if name not in required_variants:
                required_variants.append(name)
        records = {
            name: w2_prefill._variant_record(self.manifest_path, name)[0]
            for name in required_variants
        }
        cache_roots = {
            name: Path(record["jit_cache"]).resolve()
            for name, record in records.items()
        }
        if len(set(cache_roots.values())) != len(cache_roots):
            raise RuntimeError("prefill W2 variant cache roots alias")

        saved = {
            name: os.environ.get(name)
            for name in (
                "DG_JIT_CACHE_DIR",
                "SGLANG_DG_CACHE_DIR",
                "DG_JIT_USE_NVRTC",
                "SGL_DG_USE_NVRTC",
            )
        }
        tensors = None
        try:
            os.environ["DG_JIT_USE_NVRTC"] = "0"
            os.environ["SGL_DG_USE_NVRTC"] = "0"
            tensors = w2_prefill._allocate_warm_inputs(device)
            self.modules: dict[str, Any] = {}
            snapshots: dict[str, dict[str, str]] = {}
            runtime_states: dict[str, dict[str, Any]] = {}

            layouts_by_variant: dict[str, set[str]] = {
                name: set() for name in required_variants
            }
            layouts_by_variant[reference_variant].add(reference_layout)
            layouts_by_variant[candidate_variant].add(candidate_layout)
            layouts_by_variant["stock"].add("rowmap")

            for name in required_variants:
                self._select_cache(cache_roots[name])
                module, records[name], _ = w2_prefill.load_variant(
                    self.manifest_path,
                    name,
                    module_name=f"deep_gemm_w2_prefill_{name}_harness_{os.getpid()}",
                )
                self.modules[name] = module
                runtime_states[name] = w2_prefill._set_required_runtime_state(
                    module, f"harness {name}"
                )
                if name == "stock":
                    w2_prefill._launch_w13_stock(module, tensors)
                for layout in sorted(layouts_by_variant[name]):
                    w2_prefill._launch_w2(module, tensors, use_psum=(layout == "psum"))
                torch_module.cuda.synchronize(device)
                snapshots[name] = w2_prefill.task28._cache_snapshot(cache_roots[name])
                if not snapshots[name]:
                    raise RuntimeError(f"prefill W2 {name} cache is empty after warmup")

            compile_utils = importlib.import_module(
                "sglang.srt.layers.deep_gemm_wrapper.compile_utils"
            )
            compile_utils._ENABLE_JIT_DEEPGEMM_PRECOMPILE = False
            import deep_gemm

            installed_state = w2_prefill.task28._read_runtime_state(deep_gemm)
            independence: dict[str, Any] = {}
            names = list(self.modules)
            for left_index, left_name in enumerate(names):
                for right_name in names[left_index + 1 :]:
                    independence[f"{left_name}_vs_{right_name}"] = (
                        w2_prefill.task28._prove_runtime_state_independence(
                            self.modules[left_name],
                            self.modules[right_name],
                        )
                    )

            probe_cache = (
                self.manifest_path.parent
                / f"unbound-w2-prefill-harness-cache-probe-{os.getpid()}"
            )
            if probe_cache.exists():
                raise RuntimeError(f"cache-bind probe already exists: {probe_cache}")
            self._select_cache(probe_cache)
            for name, module in self.modules.items():
                if name == "stock":
                    w2_prefill._launch_w13_stock(module, tensors)
                for layout in sorted(layouts_by_variant[name]):
                    w2_prefill._launch_w2(module, tensors, use_psum=(layout == "psum"))
            torch_module.cuda.synchronize(device)
            if probe_cache.exists():
                raise RuntimeError("a prefill W2 compiler escaped its bound cache root")
            for name, cache in cache_roots.items():
                if w2_prefill.task28._cache_snapshot(cache) != snapshots[name]:
                    raise RuntimeError(
                        f"prefill W2 {name} cache changed after freeze probe"
                    )

            self.reference = self.modules[reference_variant]
            self.candidate = self.modules[candidate_variant]
            self.stock = self.modules["stock"]
            self.identity = {
                "manifest": str(self.manifest_path),
                "manifest_sha256": w2_prefill.task28._sha256(self.manifest_path),
                "reference": {
                    "variant": reference_variant,
                    "layout": reference_layout,
                },
                "candidate": {
                    "variant": candidate_variant,
                    "layout": candidate_layout,
                },
                "upstream": {"variant": "stock", "layout": "rowmap"},
                "w13": {"variant": "stock", "layout": "rowmap"},
                "activation": {
                    "variant": "stock_silu_and_mul_contig_post_quant",
                    "task29_selector_enabled": False,
                },
                "fixed_abi": {
                    "experts": w2_prefill.EXPERTS,
                    "valid_rows": w2_prefill.VALID_ROWS,
                    "aligned_rows": w2_prefill.ALIGNED_ROWS,
                    "expected_m": w2_prefill.EXPECTED_M,
                    "n": 6144,
                    "k": 2048,
                },
                "runtime_state": {
                    "installed_activation": installed_state,
                    **runtime_states,
                },
                "state_independence": independence,
                "modules": {
                    name: w2_prefill.task28._module_identity(
                        records[name], snapshots[name]
                    )
                    for name in required_variants
                },
                "broad_precompile_enabled": bool(
                    compile_utils._ENABLE_JIT_DEEPGEMM_PRECOMPILE
                ),
                "jit_use_nvrtc": False,
                "endpoint_owner": (
                    "Task28 DeepGemmRunnerInput.expert_start_loc; "
                    "same input object in both arms"
                ),
            }
        finally:
            if tensors is not None:
                del tensors
            torch_module.cuda.empty_cache()
            for name, value in saved.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value

    @staticmethod
    def _select_cache(path: Path) -> None:
        os.environ["DG_JIT_CACHE_DIR"] = str(path)
        os.environ["SGLANG_DG_CACHE_DIR"] = str(path)

    @staticmethod
    def _launch(module, layout_kind, lhs, rhs, out, rowmap, endpoint):
        use_psum = layout_kind == "psum"
        returned = module.m_grouped_fp8_fp4_gemm_nt_contiguous(
            lhs,
            rhs,
            out,
            endpoint if use_psum else rowmap,
            compiled_dims="nk",
            disable_ue8m0_cast=True,
            use_psum_layout=use_psum,
            ensure_zero_padding=not use_psum,
            expected_m_for_psum_layout=1024 if use_psum else None,
        )
        if returned is not None:
            raise RuntimeError("contiguous W2 launch changed the None return ABI")

    def reference_launcher(self, lhs, rhs, out, rowmap, endpoint):
        return self._launch(
            self.reference,
            self.reference_layout,
            lhs,
            rhs,
            out,
            rowmap,
            endpoint,
        )

    def candidate_launcher(self, lhs, rhs, out, rowmap, endpoint):
        return self._launch(
            self.candidate,
            self.candidate_layout,
            lhs,
            rhs,
            out,
            rowmap,
            endpoint,
        )

    def stock_w13_launcher(self, lhs, rhs, out, rowmap):
        returned = self.stock.m_grouped_fp8_fp4_gemm_nt_contiguous(
            lhs,
            rhs,
            out,
            rowmap,
            compiled_dims="nk",
            disable_ue8m0_cast=True,
        )
        if returned is not None:
            raise RuntimeError(
                "contiguous stock W13 launch changed the None return ABI"
            )
