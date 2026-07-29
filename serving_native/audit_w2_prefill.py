"""Fail-closed provenance audit for Task 30's post1 W2 variants."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from serving_native.contract_v2 import sha256_file

BASE_COMMIT = "edcf77b276965de8f03cdc47c23f01b08bf7c7ab"
CUTLASS_COMMIT = "f3fde58372d33e9a5650ba7b80fc48b3b49d40c8"
FMT_COMMIT = "553ec11ec06fbe0beebfbb45f9dc3c9eabd83d28"
PATCH_SHA256 = "8cccdd7135a04a532c96605743466471410fac1d5e612067fb1cda10be1bd53e"
STOCK_TREE_SHA256 = "4bfc233540d0478bf88860d924c53e105be29e01ddd039a68a8c5242addb2af5"
STAGE7_TREE_SHA256 = "c02885d8fac2549b34b66a25ed106c7d369cbd5cbbf043465b6c084056ed86f2"
BASE_BLOB_SHA256 = {
    "csrc/apis/gemm.hpp": "0840d64249e2a5a4a994d495e8320a0fff26bad9ca107426a1a1226e7d621186",
    "csrc/jit_kernels/heuristics/sm100.hpp": (
        "487cac2ff19027c781b08e9a0391836e77c03cdffcb7ceb3346d8633c8eb0884"
    ),
    "csrc/jit_kernels/impls/sm100_fp8_fp4_gemm_1d1d.hpp": (
        "cca1ddb5b5787942c31b39a9d5618929ee609c6c3b57b877fe636df39540366b"
    ),
    "csrc/tvm_ffi_api.cpp": (
        "c09aeec8187a2e29a3ebfc61c9ce1168a89fea775040a47bcf73739131ea57c0"
    ),
    "deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_gemm_1d1d.cuh": (
        "9c1e70677ede6ba09ab98e629482da7874182f8227907382efe0a81658da5a37"
    ),
    "sgl_deep_gemm/__init__.py": (
        "b33e89deacdce241f01f5070d321918f5e5480e3e6d3af569678d4192db4f2a7"
    ),
}


def _mapping(value: Any) -> bool:
    return isinstance(value, dict)


def audit_w2_prefill_runtime(
    findings: Any,
    provenance: dict[str, Any],
    *,
    verify_files: bool,
) -> None:
    prefix = "provenance.w2_prefill_runtime"
    runtime = provenance.get("w2_prefill_runtime")
    if not findings.require(_mapping(runtime), f"{prefix} missing"):
        return

    manifest_text = runtime.get("manifest")
    manifest_path = (
        Path(manifest_text).resolve()
        if isinstance(manifest_text, str) and manifest_text
        else None
    )
    findings.require(manifest_path is not None, f"{prefix}.manifest missing")
    manifest_sha = runtime.get("manifest_sha256")
    findings.require(
        isinstance(manifest_sha, str) and len(manifest_sha) == 64,
        f"{prefix}.manifest_sha256 invalid",
    )
    manifest = None
    if (
        verify_files
        and manifest_path is not None
        and findings.require(manifest_path.is_file(), f"{prefix}.manifest not found")
    ):
        findings.require(
            sha256_file(manifest_path) == manifest_sha,
            f"{prefix}.manifest hash mismatch",
        )
        try:
            manifest = json.loads(manifest_path.read_text())
        except (OSError, json.JSONDecodeError):
            findings.errors.append(f"{prefix}.manifest is not valid JSON")
        else:
            expected_source = {
                "commit": BASE_COMMIT,
                "cutlass_commit": CUTLASS_COMMIT,
                "fmt_commit": FMT_COMMIT,
                "base_blob_sha256": BASE_BLOB_SHA256,
                "stock_source_tree_sha256": STOCK_TREE_SHA256,
                "psum_source_tree_sha256": STOCK_TREE_SHA256,
                "stage7_source_tree_sha256": STAGE7_TREE_SHA256,
                "complete_source_diff_sha256": PATCH_SHA256,
            }
            source = manifest.get("source", {})
            findings.require(
                manifest.get("schema_version") == 3
                and manifest.get("task") == "30_moe_w2_prefill_psum",
                f"{prefix}.manifest schema/task mismatch",
            )
            findings.require(
                {key: source.get(key) for key in expected_source} == expected_source,
                f"{prefix}.manifest source identity mismatch",
            )
            required_build = {
                "cuda_arch": "10.0a",
                "variant_command_identical": True,
                "submodule_update": False,
                "compile_api": "tvm_ffi.cpp.build",
                "force_clean_build_directories": True,
                "jit_compiler": "nvcc",
                "max_jobs": "1",
                "cpp_files_template": ["<SOURCE>/csrc/tvm_ffi_api.cpp"],
                "build_directory_template": "<OUTPUT>/compile/<VARIANT>",
                "jit_cache_template": "<OUTPUT>/jit/<VARIANT>",
            }
            build = manifest.get("build", {})
            findings.require(
                {key: build.get(key) for key in required_build} == required_build,
                f"{prefix}.manifest build contract mismatch",
            )
            plan_sha = build.get("normalized_build_plan_sha256")
            findings.require(
                isinstance(plan_sha, str) and len(plan_sha) == 64,
                f"{prefix}.manifest normalized build-plan hash missing",
            )
            for compiler in ("cxx", "nvcc"):
                identity = build.get(f"{compiler}_identity")
                path = (
                    Path(str(identity.get("path", ""))).resolve()
                    if _mapping(identity)
                    else None
                )
                digest = identity.get("sha256") if _mapping(identity) else None
                findings.require(
                    path is not None
                    and path.is_file()
                    and isinstance(digest, str)
                    and sha256_file(path) == digest,
                    f"{prefix}.manifest {compiler} identity mismatch",
                )

    reference = runtime.get("reference")
    candidate = runtime.get("candidate")
    arm = (
        reference.get("variant") if _mapping(reference) else None,
        reference.get("layout") if _mapping(reference) else None,
        candidate.get("variant") if _mapping(candidate) else None,
        candidate.get("layout") if _mapping(candidate) else None,
    )
    allowed_arms = {
        ("stock", "rowmap", "psum", "rowmap"),
        ("stock", "rowmap", "psum", "psum"),
        ("psum", "psum", "stage7", "psum"),
        ("stock", "rowmap", "stage7", "psum"),
    }
    findings.require(arm in allowed_arms, f"{prefix} arm selection is not approved")
    findings.require(
        runtime.get("upstream") == {"variant": "stock", "layout": "rowmap"},
        f"{prefix}.upstream is not stock row-map",
    )
    findings.require(
        runtime.get("w13") == {"variant": "stock", "layout": "rowmap"},
        f"{prefix}.w13 is not stock row-map",
    )
    findings.require(
        runtime.get("activation")
        == {
            "variant": "stock_silu_and_mul_contig_post_quant",
            "task29_selector_enabled": False,
        },
        f"{prefix}.activation is not pinned stock/Task29-off",
    )
    findings.require(
        runtime.get("fixed_abi")
        == {
            "experts": 32,
            "valid_rows": 32982,
            "aligned_rows": 35200,
            "expected_m": 1024,
            "n": 6144,
            "k": 2048,
        },
        f"{prefix}.fixed_abi mismatch",
    )
    findings.require(
        runtime.get("endpoint_owner")
        == (
            "Task28 DeepGemmRunnerInput.expert_start_loc; "
            "same input object in both arms"
        ),
        f"{prefix}.endpoint_owner mismatch",
    )
    findings.require(
        runtime.get("broad_precompile_enabled") is False,
        f"{prefix} broad precompile was not disabled",
    )
    findings.require(
        runtime.get("jit_use_nvrtc") is False,
        f"{prefix} did not freeze the NVCC JIT backend",
    )

    variants = {"stock"}
    if arm in allowed_arms:
        variants.update((str(arm[0]), str(arm[2])))
    required_state = {"pdl": True, "num_sms": 148, "tc_util": 100}
    states = runtime.get("runtime_state")
    if findings.require(_mapping(states), f"{prefix}.runtime_state missing"):
        findings.require(
            set(states) == {"installed_activation", *variants},
            f"{prefix}.runtime_state variant set mismatch",
        )
        for name in sorted(variants):
            findings.require(
                states.get(name) == required_state,
                f"{prefix}.runtime_state.{name} mismatch",
            )
        installed = states.get("installed_activation")
        findings.require(
            _mapping(installed)
            and isinstance(installed.get("pdl"), bool)
            and isinstance(installed.get("num_sms"), int)
            and isinstance(installed.get("tc_util"), int),
            f"{prefix}.runtime_state.installed_activation invalid",
        )

    independence = runtime.get("state_independence")
    if findings.require(_mapping(independence), f"{prefix}.state_independence missing"):
        names = ["stock", *sorted(variants - {"stock"})]
        expected_pairs = {
            f"{left}_vs_{right}"
            for index, left in enumerate(names)
            for right in names[index + 1 :]
        }
        findings.require(
            set(independence) == expected_pairs,
            f"{prefix}.state_independence pair set mismatch",
        )

    modules = runtime.get("modules")
    resolved: dict[str, dict[str, Path]] = {}
    if findings.require(_mapping(modules), f"{prefix}.modules missing"):
        findings.require(set(modules) == variants, f"{prefix}.modules set mismatch")
        for name in sorted(variants):
            item = modules.get(name)
            if not findings.require(_mapping(item), f"{prefix}.modules.{name} missing"):
                continue
            paths = {
                field: Path(str(item.get(field, ""))).resolve()
                for field in ("package", "shared_object", "jit_cache")
            }
            resolved[name] = paths
            artifacts = item.get("jit_artifacts")
            findings.require(
                _mapping(artifacts) and bool(artifacts),
                f"{prefix}.modules.{name}.jit_artifacts empty",
            )
            if verify_files:
                init_py = paths["package"] / "__init__.py"
                findings.require(
                    init_py.is_file()
                    and sha256_file(init_py) == item.get("package_init_sha256"),
                    f"{prefix}.modules.{name} package hash mismatch",
                )
                findings.require(
                    paths["shared_object"].is_file()
                    and sha256_file(paths["shared_object"])
                    == item.get("shared_object_sha256"),
                    f"{prefix}.modules.{name} DSO hash mismatch",
                )
                for relative, digest in (
                    artifacts.items() if _mapping(artifacts) else ()
                ):
                    artifact = paths["jit_cache"] / relative
                    findings.require(
                        artifact.is_file() and sha256_file(artifact) == digest,
                        f"{prefix}.modules.{name} JIT artifact mismatch",
                    )
            if manifest is not None:
                record = manifest.get("variants", {}).get(name, {})
                expected_tree = (
                    STAGE7_TREE_SHA256 if name == "stage7" else STOCK_TREE_SHA256
                )
                expected_record = {
                    "package": item.get("package"),
                    "package_init_sha256": item.get("package_init_sha256"),
                    "shared_object": item.get("shared_object"),
                    "shared_object_sha256": item.get("shared_object_sha256"),
                    "jit_cache": item.get("jit_cache"),
                    "source_tree_sha256": expected_tree,
                    "patched": name == "stage7",
                    "pipeline_stages": 7 if name == "stage7" else 8,
                    "normalized_build_plan_sha256": manifest.get("build", {}).get(
                        "normalized_build_plan_sha256"
                    ),
                }
                findings.require(
                    {key: record.get(key) for key in expected_record}
                    == expected_record,
                    f"{prefix}.modules.{name} does not match manifest",
                )
    for field in ("package", "shared_object", "jit_cache"):
        values = [paths[field] for paths in resolved.values()]
        findings.require(
            len(values) == len(set(values)),
            f"{prefix} module {field} paths alias",
        )
