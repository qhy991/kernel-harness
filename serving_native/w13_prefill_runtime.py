"""Leased-GPU owner for same-base contiguous-prefill W13 modules."""

from __future__ import annotations

import importlib
import os
from pathlib import Path
from typing import Any


class W13PrefillRuntime:
    """Bind stock/PSUM/XOR modules and expose fixed-layout launchers."""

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
        from sglang.srt.layers.glm52_opt import w13_prefill

        self.torch = torch_module
        self.device = device
        self.manifest_path = manifest_path.expanduser().resolve()
        self.reference_variant = reference_variant
        self.reference_layout = reference_layout
        self.candidate_variant = candidate_variant
        self.candidate_layout = candidate_layout
        for variant in (reference_variant, candidate_variant):
            if variant not in ("stock", "psum", "xor"):
                raise ValueError(f"unsupported prefill W13 variant: {variant}")
        for layout in (reference_layout, candidate_layout):
            if layout not in ("rowmap", "psum"):
                raise ValueError(f"unsupported prefill W13 layout: {layout}")
        gpu_id = int(device.index or 0)
        if int(torch_module.cuda.current_device()) != gpu_id:
            raise RuntimeError(
                "prefill W13 harness initialized before assigned GPU became current"
            )
        if torch_module.cuda.get_device_capability(gpu_id) != (10, 0):
            raise RuntimeError("prefill W13 harness requires an sm_100 B200")

        required_variants = ["stock"]
        for name in (reference_variant, candidate_variant):
            if name not in required_variants:
                required_variants.append(name)
        records = {
            name: w13_prefill._variant_record(self.manifest_path, name)[0]
            for name in required_variants
        }
        cache_roots = {
            name: Path(record["jit_cache"]).resolve()
            for name, record in records.items()
        }
        if len(set(cache_roots.values())) != len(cache_roots):
            raise RuntimeError("prefill W13 variant cache roots alias")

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
            tensors = w13_prefill._allocate_warm_inputs(device)
            self.modules: dict[str, Any] = {}
            snapshots: dict[str, dict[str, str]] = {}
            runtime_states: dict[str, dict[str, Any]] = {}

            # Stock owns W2 and is bound before compile_utils can rewrite the
            # process cache environment.
            self._select_cache(cache_roots["stock"])
            stock, records["stock"], _ = w13_prefill.load_variant(
                self.manifest_path,
                "stock",
                module_name=f"deep_gemm_w13_prefill_stock_harness_{os.getpid()}",
            )
            self.modules["stock"] = stock
            runtime_states["stock"] = w13_prefill._set_required_runtime_state(
                stock, "harness stock"
            )
            w13_prefill._launch_w13(stock, tensors, use_psum=False)
            w13_prefill._launch_w2_stock(stock, tensors)
            torch_module.cuda.synchronize(device)
            snapshots["stock"] = w13_prefill._cache_snapshot(cache_roots["stock"])
            if not snapshots["stock"]:
                raise RuntimeError("prefill W13 stock cache is empty after warmup")

            compile_utils = importlib.import_module(
                "sglang.srt.layers.deep_gemm_wrapper.compile_utils"
            )
            compile_utils._ENABLE_JIT_DEEPGEMM_PRECOMPILE = False

            import deep_gemm

            deep_gemm.set_pdl(w13_prefill.REQUIRED_PDL)
            deep_gemm.set_num_sms(w13_prefill.REQUIRED_NUM_SMS)
            deep_gemm.set_tc_util(w13_prefill.REQUIRED_TC_UTIL)
            installed_state = w13_prefill._read_runtime_state(deep_gemm)
            if installed_state != runtime_states["stock"]:
                raise RuntimeError(
                    "installed activation runtime differs from pinned stock: "
                    f"{installed_state} != {runtime_states['stock']}"
                )

            layouts_by_variant: dict[str, set[str]] = {
                name: set() for name in required_variants
            }
            layouts_by_variant[reference_variant].add(reference_layout)
            layouts_by_variant[candidate_variant].add(candidate_layout)
            layouts_by_variant["stock"].add("rowmap")
            for name in required_variants[1:]:
                self._select_cache(cache_roots[name])
                module, records[name], _ = w13_prefill.load_variant(
                    self.manifest_path,
                    name,
                    module_name=(
                        f"deep_gemm_w13_prefill_{name}_harness_{os.getpid()}"
                    ),
                )
                self.modules[name] = module
                runtime_states[name] = w13_prefill._set_required_runtime_state(
                    module, f"harness {name}"
                )
                for layout in sorted(layouts_by_variant[name]):
                    w13_prefill._launch_w13(
                        module, tensors, use_psum=(layout == "psum")
                    )
                torch_module.cuda.synchronize(device)
                snapshots[name] = w13_prefill._cache_snapshot(cache_roots[name])
                if not snapshots[name]:
                    raise RuntimeError(
                        f"prefill W13 {name} cache is empty after warmup"
                    )

            independence: dict[str, Any] = {}
            names = list(self.modules)
            for left_index, left_name in enumerate(names):
                for right_name in names[left_index + 1 :]:
                    independence[f"{left_name}_vs_{right_name}"] = (
                        w13_prefill._prove_runtime_state_independence(
                            self.modules[left_name],
                            self.modules[right_name],
                        )
                    )

            probe_cache = (
                self.manifest_path.parent
                / f"unbound-prefill-harness-cache-probe-{os.getpid()}"
            )
            if probe_cache.exists():
                raise RuntimeError(f"cache-bind probe already exists: {probe_cache}")
            self._select_cache(probe_cache)
            for name, module in self.modules.items():
                for layout in sorted(layouts_by_variant[name]):
                    w13_prefill._launch_w13(
                        module, tensors, use_psum=(layout == "psum")
                    )
            w13_prefill._launch_w2_stock(self.modules["stock"], tensors)
            torch_module.cuda.synchronize(device)
            if probe_cache.exists():
                raise RuntimeError(
                    "a prefill W13 compiler escaped its bound cache root"
                )
            for name, cache in cache_roots.items():
                if w13_prefill._cache_snapshot(cache) != snapshots[name]:
                    raise RuntimeError(
                        f"prefill W13 {name} cache changed after freeze probe"
                    )

            self.reference = self.modules[reference_variant]
            self.candidate = self.modules[candidate_variant]
            self.stock = self.modules["stock"]
            self.identity = {
                "manifest": str(self.manifest_path),
                "manifest_sha256": w13_prefill._sha256(self.manifest_path),
                "reference": {
                    "variant": reference_variant,
                    "layout": reference_layout,
                },
                "candidate": {
                    "variant": candidate_variant,
                    "layout": candidate_layout,
                },
                "w2": {"variant": "stock", "layout": "rowmap"},
                "fixed_abi": {
                    "experts": w13_prefill.EXPERTS,
                    "valid_rows": w13_prefill.VALID_ROWS,
                    "aligned_rows": w13_prefill.ALIGNED_ROWS,
                    "expected_m": w13_prefill.EXPECTED_M,
                },
                "runtime_state": {
                    "installed_activation": installed_state,
                    **runtime_states,
                },
                "state_independence": independence,
                "modules": {
                    name: w13_prefill._module_identity(records[name], snapshots[name])
                    for name in required_variants
                },
                "broad_precompile_enabled": bool(
                    compile_utils._ENABLE_JIT_DEEPGEMM_PRECOMPILE
                ),
                "jit_use_nvrtc": False,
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
            raise RuntimeError("contiguous W13 launch changed the None return ABI")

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

    def stock_w2_launcher(self, lhs, rhs, out, rowmap):
        returned = self.stock.m_grouped_fp8_fp4_gemm_nt_contiguous(
            lhs,
            rhs,
            out,
            rowmap,
            compiled_dims="nk",
            disable_ue8m0_cast=True,
        )
        if returned is not None:
            raise RuntimeError("contiguous stock W2 launch changed the None return ABI")
