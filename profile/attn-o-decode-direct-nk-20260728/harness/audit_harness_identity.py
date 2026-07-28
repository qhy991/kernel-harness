#!/usr/bin/env python3
"""Fail-closed audit for task-27 stock/candidate harness identity.

The discarded pre-V2 ``validation_driver.py`` used one stock
``Fp8LinearMethod`` for both labels.  This auditor accepts only the canonical
serving-native V2 path, binds its recorded Python artifacts back to Git blobs,
and requires device-kernel identities that distinguish dynamic stock N/K from
the candidate's fixed N=6144/K=16384 launch.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
FROZEN_V2_COMMIT = "c1c48c3d1e826c243727ed45d52ef8dbfeb3f701"
RUNTIME_SCHEMA = "glm52-goal27-runtime-contract-v2"
RESULT_KIND = "serving_native_v2"
STALE_SCHEMAS = {
    "glm52-goal27-v2-validation-v1",
    "glm52-goal27-v2-graph-profile-v1",
}
STALE_TOKENS = {
    "validation_driver.py",
    "route_and_fallback_audit.py",
    "_should_use_glm52_attn_o_decode_direct_nk",
}
RESULTS = {
    f"apply_m{m}_{mode}": (
        f"apply_m{m}_{mode}.json",
        f"linear_attn_o_apply_decode_m{m}",
        "apply",
        mode,
    )
    for m in (16, 32)
    for mode in ("eager", "graph")
}


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _git_blob(commit: str, relative_path: str) -> bytes:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "show", f"{commit}:{relative_path}"]
    )


def _is_ancestor(ancestor: str, commit: str) -> bool:
    return (
        subprocess.run(
            [
                "git",
                "-C",
                str(REPO_ROOT),
                "merge-base",
                "--is-ancestor",
                ancestor,
                commit,
            ],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ).returncode
        == 0
    )


def _function_source(source: str, class_name: str | None, name: str) -> str:
    tree = ast.parse(source)
    bodies = tree.body
    if class_name is not None:
        classes = [
            node
            for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name == class_name
        ]
        if len(classes) != 1:
            raise AssertionError(f"expected one class {class_name}")
        bodies = classes[0].body
    functions = [
        node
        for node in bodies
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == name
    ]
    if len(functions) != 1:
        owner = "" if class_name is None else f"{class_name}."
        raise AssertionError(f"expected one function {owner}{name}")
    segment = ast.get_source_segment(source, functions[0])
    if segment is None:
        raise AssertionError(f"could not recover source for {name}")
    return segment


def _source_contract(runner_source: str, candidate_source: str) -> dict[str, Any]:
    errors: list[str] = []
    combined = runner_source + "\n" + candidate_source
    for token in sorted(STALE_TOKENS):
        if token in combined:
            errors.append(f"retired token is reachable: {token}")

    try:
        build = _function_source(
            runner_source,
            "Runtime",
            "_build_fp8_linear_apply",
        )
        pin_flags = _function_source(
            runner_source,
            None,
            "_pin_glm52_reference_flags",
        )
        runtime_init = _function_source(
            runner_source,
            "Runtime",
            "__init__",
        )
        run_task = _function_source(
            runner_source,
            None,
            "run_task",
        )
        reference = _function_source(runner_source, "Runtime", "reference")
        candidate_build = _function_source(
            candidate_source,
            None,
            "_build_candidate_layer",
        )
        candidate_run = _function_source(candidate_source, None, "run")
    except (AssertionError, SyntaxError) as exc:
        return {"valid": False, "errors": [str(exc)]}

    required_build = {
        "runner constructs only stock method": (
            build.count("Fp8LinearMethod(config)") == 1
            and "stock_method = Fp8LinearMethod(config)" in build
            and "candidate_method" not in build
        ),
        "runner owns only stock layer": (
            "stock_layer = SimpleNamespace(" in build
            and "quant_method=stock_method" in build
            and "_serving_native_x_bf16=x_bf16" in build
            and "candidate_layer" not in build
        ),
        "runner exports exact shared state": (
            '"x_bf16": x_bf16' in build
            and '"weight_fp8": weight_fp8' in build
            and '"weight_scale": weight_scale' in build
            and '"fp8_config": config' in build
            and '"stock_layer": stock_layer' in build
        ),
        "runner never configures candidate": (
            "configure_glm52_attn_o_decode_direct_nk" not in build
        ),
        "both reference flags pinned off": (
            'os.environ["SGLANG_GLM52_OPT"] = "0"' in pin_flags
            and 'os.environ[GLM52_ATTN_O_DIRECT_NK_FLAG] = "0"' in pin_flags
        ),
        "both flags pinned before imports and runtime setup": (
            0
            <= runner_source.find("\n_pin_glm52_reference_flags()\n")
            < runner_source.find(
                "\nfrom serving_native.audit_result import"
            )
            and 0
            <= runtime_init.find("_pin_glm52_reference_flags()")
            < runtime_init.find("import torch")
            and 0
            <= run_task.find("_pin_glm52_reference_flags()")
            < run_task.find("_load_candidate(candidate_path)")
        ),
    }
    required_reference = {
        "reference selects stock layer": 'inputs["stock_layer"]' in reference,
        "reference consumes BF16 activation": (
            'layer.quant_method.apply(layer, inputs["x_bf16"])' in reference
        ),
        "reference has no candidate state": "candidate_layer" not in reference,
    }
    required_candidate = {
        "candidate constructs distinct method": (
            "candidate_method = Fp8LinearMethod(config)" in candidate_build
            and "candidate_method is not stock_method" in candidate_build
        ),
        "candidate constructs distinct layer": (
            "candidate_layer = SimpleNamespace(" in candidate_build
            and "candidate_layer is not stock_layer" in candidate_build
        ),
        "candidate shares runner tensors": (
            'x_bf16 = inputs["x_bf16"]' in candidate_build
            and "candidate_layer._serving_native_x_bf16" in candidate_build
            and "is stock_layer._serving_native_x_bf16" in candidate_build
            and "candidate_layer.weight is stock_layer.weight is weight"
            in candidate_build
            and "candidate_layer.weight_scale_inv" in candidate_build
            and "is stock_layer.weight_scale_inv" in candidate_build
        ),
        "candidate invokes production configure": (
            "configure_glm52_attn_o_decode_direct_nk(candidate_layer)"
            in candidate_build
            and 0
            <= candidate_build.find(
                "configure_glm52_attn_o_decode_direct_nk(candidate_layer)"
            )
            < candidate_build.find("candidate_layer.weight = weight")
        ),
        "candidate checks exact build and runner identity": (
            "_is_glm52_attn_o_decode_direct_nk_build_supported()"
            in candidate_build
            and "_is_sm100_supported" in candidate_build
            and "ENABLE_JIT_DEEPGEMM" in candidate_build
            and "DEEPGEMM_SCALE_UE8M0" in candidate_build
            and "DEEPGEMM_SUPPORTS_COMPILED_DIMS" in candidate_build
            and (
                "deepgemm_w8a8_block_fp8_linear_attn_o_decode_direct_nk_dispatch"
                in candidate_build
            )
            and "deepgemm_w8a8_block_fp8_linear_with_fallback"
            in candidate_build
        ),
        "candidate checks exact workload": (
            'workload.family == "fp8_linear_apply"' in candidate_build
            and 'workload.phase == "decode"' in candidate_build
            and "_ALLOWED_WORKLOADS.get(m) == workload.name" in candidate_build
            and "(m, 6144, 16384)" in candidate_build
        ),
        "candidate cache owns configured layer": (
            "layer = get_candidate_layer(inputs, runtime)" in candidate_run
        ),
        "private task context": "attn_o_direct_nk_context(" in candidate_run,
        "exact decode mode": "ForwardMode.DECODE" in candidate_run,
        "same BF16 input object": (
            "layer.quant_method.apply(layer, x_bf16)" in candidate_run
        ),
        "no reference delegation": "runtime.reference" not in candidate_source,
        "no legacy context": "set_forward_mode" not in candidate_source,
    }
    checks = {
        **required_build,
        **required_reference,
        **required_candidate,
    }
    errors.extend(name for name, passed in checks.items() if not passed)
    return {
        "valid": not errors,
        "checks": checks,
        "errors": errors,
    }


def _artifact_by_role(result: dict[str, Any], role: str) -> dict[str, Any] | None:
    artifacts = result.get("provenance", {}).get("artifacts", [])
    matches = [artifact for artifact in artifacts if artifact.get("role") == role]
    return matches[0] if len(matches) == 1 else None


def _artifact_contract(
    result: dict[str, Any],
    role: str,
    expected_relative_path: str,
    commit: str,
) -> tuple[dict[str, Any], list[str]]:
    errors: list[str] = []
    artifact = _artifact_by_role(result, role)
    if artifact is None:
        return {}, [f"expected exactly one {role} artifact"]
    if not str(artifact.get("path", "")).endswith(expected_relative_path):
        errors.append(f"{role} artifact path is not {expected_relative_path}")
    try:
        blob = _git_blob(commit, expected_relative_path)
    except subprocess.CalledProcessError:
        errors.append(f"{role} artifact Git blob is unavailable at {commit}")
        return artifact, errors
    if artifact.get("sha256") != _sha256(blob):
        errors.append(f"{role} artifact hash does not match recorded Git commit")
    if artifact.get("size_bytes") != len(blob):
        errors.append(f"{role} artifact size does not match recorded Git commit")
    return artifact, errors


def _kernel_groups(
    result: dict[str, Any],
    implementation: str,
) -> list[list[str]]:
    execution = result["execution"]
    if execution["mode"] == "eager":
        return [
            list(
                execution["kernel_profiles"][implementation][
                    "kernel_identities"
                ]
            )
        ]
    groups: list[list[str]] = []
    for series in result["series"]:
        for capture in series["graph"]["captures"]:
            if capture["implementation"] == implementation:
                groups.append(list(capture["kernel_identities"]))
    return groups


def _is_gemm(kernel: str) -> bool:
    return "sm100_fp8_fp4_gemm_1d1d_impl" in kernel


def _is_fixed_nk(kernel: str) -> bool:
    return (
        "0u, 6144u, 16384u" in kernel
        or "ELj0ELj6144ELj16384E" in kernel
    )


def _is_dynamic_nk(kernel: str) -> bool:
    return "0u, 0u, 0u" in kernel or "ELj0ELj0ELj0E" in kernel


def _kernel_contract(
    result: dict[str, Any],
    boundary: str,
) -> dict[str, Any]:
    errors: list[str] = []
    groups = {
        implementation: _kernel_groups(result, implementation)
        for implementation in ("reference", "candidate")
    }
    for implementation, implementations_groups in groups.items():
        if not implementations_groups:
            errors.append(f"{implementation} has no profiled/captured kernel groups")
            continue
        for index, kernels in enumerate(implementations_groups):
            gemms = [kernel for kernel in kernels if _is_gemm(kernel)]
            if len(gemms) != 1:
                errors.append(
                    f"{implementation} kernel group {index} has {len(gemms)} GEMMs"
                )
                continue
            if boundary == "apply":
                quantizers = [
                    kernel
                    for kernel in kernels
                    if "per_token_group_quant_8bit_v2" in kernel
                ]
                if len(quantizers) != 1 or len(kernels) != 2:
                    errors.append(
                        f"{implementation} apply group {index} is not quantizer+GEMM"
                    )
            elif len(kernels) != 1:
                errors.append(
                    f"{implementation} leaf group {index} has extra kernels"
                )
            if implementation == "reference" and not _is_dynamic_nk(gemms[0]):
                errors.append(
                    f"reference GEMM group {index} is not dynamic-N/K stock"
                )
            if implementation == "candidate" and not _is_fixed_nk(gemms[0]):
                errors.append(
                    f"candidate GEMM group {index} is not fixed N6144/K16384"
                )

    reference_gemms = {
        kernel
        for kernels in groups["reference"]
        for kernel in kernels
        if _is_gemm(kernel)
    }
    candidate_gemms = {
        kernel
        for kernels in groups["candidate"]
        for kernel in kernels
        if _is_gemm(kernel)
    }
    if not reference_gemms or not candidate_gemms:
        errors.append("missing stock/candidate GEMM identities")
    elif reference_gemms == candidate_gemms:
        errors.append("candidate is stock-identical at the GEMM launch")
    return {
        "valid": not errors,
        "reference_gemms": sorted(reference_gemms),
        "candidate_gemms": sorted(candidate_gemms),
        "errors": errors,
    }


def _result_contract(
    result: dict[str, Any],
    expected_workload: str,
    boundary: str,
    mode: str,
) -> dict[str, Any]:
    errors: list[str] = []
    if result.get("schema") in STALE_SCHEMAS:
        errors.append(f"retired custom schema: {result['schema']}")
    if result.get("schema_version") != 2:
        errors.append("result is not schema version 2")
    if result.get("result_kind") != RESULT_KIND:
        errors.append("result is not serving_native_v2")
    if result.get("workload", {}).get("name") != expected_workload:
        errors.append(f"wrong workload; expected {expected_workload}")
    expected_mode = "cuda_graph" if mode == "graph" else "eager"
    if result.get("execution", {}).get("mode") != expected_mode:
        errors.append(f"wrong execution mode; expected {expected_mode}")

    serialized = json.dumps(result, sort_keys=True)
    for token in sorted(STALE_TOKENS):
        if token in serialized:
            errors.append(f"result references retired harness token: {token}")

    command = result.get("run", {}).get("command", [])
    if not any(str(item).endswith("/serving_native/runner.py") for item in command):
        errors.append("run command did not execute serving_native/runner.py")

    implementation = result.get("implementations", {}).get("candidate", {})
    if implementation.get("fallback_count") != 0:
        errors.append("candidate fallback count is not zero")
    if implementation.get("reference_delegations") != 0:
        errors.append("candidate delegated to the reference")

    repositories = result.get("provenance", {}).get("repositories", {})
    kernel_repo = repositories.get("kernel_harness", {})
    commit = kernel_repo.get("head")
    if not isinstance(commit, str) or len(commit) != 40:
        errors.append("missing full Kernel-Harness commit")
        commit = ""
    elif not _is_ancestor(FROZEN_V2_COMMIT, commit):
        errors.append("frozen V2 commit is not an ancestor")
    if kernel_repo.get("dirty") is not False:
        errors.append("Kernel-Harness provenance is dirty")
    if repositories.get("sglang", {}).get("dirty") is not False:
        errors.append("SGLang provenance is dirty")

    artifact_errors: list[str] = []
    if commit:
        _artifact, current = _artifact_contract(
            result,
            "runner",
            "serving_native/runner.py",
            commit,
        )
        artifact_errors.extend(current)
        _artifact, current = _artifact_contract(
            result,
            "workloads",
            "serving_native/workloads.py",
            commit,
        )
        artifact_errors.extend(current)
        candidate_name = f"compiled_nk_{boundary}_candidate.py"
        candidate_relative = (
            "profile/attn-o-decode-direct-nk-20260728/harness/"
            f"{candidate_name}"
        )
        _artifact, current = _artifact_contract(
            result,
            "candidate",
            candidate_relative,
            commit,
        )
        artifact_errors.extend(current)
        if not str(result.get("candidate", {}).get("path", "")).endswith(
            candidate_relative
        ):
            artifact_errors.append("candidate result path is not canonical")
    errors.extend(artifact_errors)

    kernels = _kernel_contract(result, boundary)
    errors.extend(kernels["errors"])
    return {
        "valid": not errors,
        "kernel_harness_commit": commit,
        "kernel_identity": kernels,
        "artifact_errors": artifact_errors,
        "errors": errors,
    }


def _runtime_contract(route: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    if route.get("schema") in STALE_SCHEMAS:
        errors.append(f"retired runtime schema: {route['schema']}")
    if route.get("schema") != RUNTIME_SCHEMA:
        errors.append(f"runtime schema is not {RUNTIME_SCHEMA}")
    if route.get("pass") is not True:
        errors.append("runtime contract did not pass")
    build = route.get("build", {})
    for key in (
        "enable_jit_deepgemm",
        "blackwell",
        "packed_ue8m0",
        "compiled_dims_supported",
    ):
        if build.get(key) is not True:
            errors.append(f"build.{key} is not true")
    cache_identity = route.get("compiled_nk_cache_identity", {})
    expected_cache_identity = {
        "kernel_type": "GEMM_NT_F8F8BF16_COMPILED_NK",
        "distinct_from_stock": True,
        "compiled_dims": "nk",
        "n": 6144,
        "k": 16384,
        "m_buckets": [16, 32],
    }
    for key, expected in expected_cache_identity.items():
        if cache_identity.get(key) != expected:
            errors.append(
                f"compiled_nk_cache_identity.{key} is not {expected!r}"
            )
    if route.get("prewarmed_compiled_nk_buckets") != [16, 32]:
        errors.append("compiled-N/K prewarm buckets are not exact M16/M32")
    bucket_results: dict[str, Any] = {}
    for m in (16, 32):
        bucket = route.get("buckets", {}).get(str(m), {})
        bucket_errors: list[str] = []
        if bucket.get("runner_contract_pass") is not True:
            bucket_errors.append("stock/candidate runner contract did not pass")
        detailed = bucket.get("runner_identity")
        if detailed is not None:
            required = {
                "layers_distinct",
                "methods_distinct",
                "input_shared",
                "weight_shared",
                "weight_scale_shared",
                "stock_runner_is_exact_stock",
                "candidate_runner_is_exact_dispatch",
                "runner_callables_distinct",
                "sm100",
                "packed_ue8m0",
                "compiled_dims_supported",
                "candidate_marker",
                "candidate_callable_cached_layer",
                "candidate_callable_has_no_reference_api",
                "pass",
            }
            for key in sorted(required):
                if detailed.get(key) is not True:
                    bucket_errors.append(f"runner_identity.{key} is not true")
        decode = bucket.get("decode", {})
        if decode.get("direct_hit_count") != 1:
            bucket_errors.append("DECODE did not hit compiled-NK exactly once")
        if decode.get("internal_stock_fallback_count") != 0:
            bucket_errors.append("DECODE dispatcher used internal stock fallback")
        if (
            "compiled_nk_launch_identity" in decode
            and decode.get("compiled_nk_launch_identity") is not True
        ):
            bucket_errors.append("compiled-NK launch identity did not pass")
        for unsupported in ("target_verify", "prefill"):
            if bucket.get(unsupported, {}).get("direct_hit_count") != 0:
                bucket_errors.append(f"{unsupported} reached compiled-NK")
            if (
                bucket.get(unsupported, {}).get(
                    "internal_stock_fallback_count"
                )
                != 1
            ):
                bucket_errors.append(
                    f"{unsupported} did not use exactly one internal stock fallback"
                )
        bucket_results[str(m)] = {
            "valid": not bucket_errors,
            "identity_detail": (
                "explicit"
                if detailed is not None
                else "compact-v2 corroborated by Git source and kernel identity"
            ),
            "errors": bucket_errors,
        }
        errors.extend(f"M{m}: {error}" for error in bucket_errors)
    return {
        "valid": not errors,
        "buckets": bucket_results,
        "errors": errors,
    }


def _scan_retired_artifacts(root: Path) -> dict[str, Any]:
    matches: list[dict[str, str]] = []
    schemas: dict[str, int] = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        relative = str(path.relative_to(root))
        for token in STALE_TOKENS:
            if token in relative:
                matches.append({"path": relative, "reason": token})
        if path.suffix != ".json":
            continue
        try:
            document = json.loads(path.read_text())
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            continue
        if not isinstance(document, dict):
            continue
        schema = document.get("schema")
        if isinstance(schema, str):
            schemas[schema] = schemas.get(schema, 0) + 1
            if schema in STALE_SCHEMAS:
                matches.append({"path": relative, "reason": schema})
        identity_fields = {
            "candidate": document.get("candidate"),
            "provenance": document.get("provenance"),
            "repositories": document.get("repositories"),
            "run": document.get("run"),
        }
        serialized = json.dumps(identity_fields, sort_keys=True)
        for token in STALE_TOKENS:
            if token in serialized:
                matches.append({"path": relative, "reason": token})
    unique = {
        (match["path"], match["reason"]): match
        for match in matches
    }
    return {
        "root": str(root.resolve()),
        "retired_artifacts": sorted(
            unique.values(),
            key=lambda item: (item["path"], item["reason"]),
        ),
        "schemas": dict(sorted(schemas.items())),
        "all_retired_artifacts_rejected": not unique,
    }


def audit_bundle(bundle: Path, scan_root: Path | None = None) -> dict[str, Any]:
    bundle = bundle.resolve()
    errors: list[str] = []
    try:
        route = json.loads((bundle / "runtime_contract.json").read_text())
    except (OSError, json.JSONDecodeError) as exc:
        route = {}
        errors.append(f"runtime contract unreadable: {exc}")
    runtime = _runtime_contract(route)
    errors.extend(runtime["errors"])

    results: dict[str, Any] = {}
    documents: dict[str, dict[str, Any]] = {}
    for name, (filename, workload, boundary, mode) in RESULTS.items():
        try:
            document = json.loads((bundle / filename).read_text())
        except (OSError, json.JSONDecodeError) as exc:
            results[name] = {"valid": False, "errors": [str(exc)]}
            errors.append(f"{name}: unreadable: {exc}")
            continue
        documents[name] = document
        audit = _result_contract(document, workload, boundary, mode)
        results[name] = audit
        errors.extend(f"{name}: {error}" for error in audit["errors"])

    source: dict[str, Any]
    apply = documents.get("apply_m16_eager")
    if apply is None:
        source = {"valid": False, "errors": ["apply_m16_eager is unavailable"]}
    else:
        commit = apply["provenance"]["repositories"]["kernel_harness"]["head"]
        try:
            runner_source = _git_blob(commit, "serving_native/runner.py").decode()
            candidate_source = _git_blob(
                commit,
                (
                    "profile/attn-o-decode-direct-nk-20260728/harness/"
                    "compiled_nk_apply_candidate.py"
                ),
            ).decode()
            source = _source_contract(runner_source, candidate_source)
        except (KeyError, UnicodeDecodeError, subprocess.CalledProcessError) as exc:
            source = {"valid": False, "errors": [str(exc)]}
    errors.extend(f"source: {error}" for error in source["errors"])

    heads = {
        document.get("provenance", {})
        .get("repositories", {})
        .get("kernel_harness", {})
        .get("head")
        for document in documents.values()
    }
    route_head = route.get("repositories", {}).get("kernel_harness", {}).get("head")
    if len(heads) != 1 or route_head not in heads:
        errors.append("runtime and all timed results do not share one harness commit")
    sglang_heads = {
        document.get("provenance", {})
        .get("repositories", {})
        .get("sglang", {})
        .get("head")
        for document in documents.values()
    }
    route_sglang_head = route.get("repositories", {}).get("sglang", {}).get("head")
    if len(sglang_heads) != 1 or route_sglang_head not in sglang_heads:
        errors.append("runtime and all timed results do not share one SGLang commit")

    inventory = (
        None if scan_root is None else _scan_retired_artifacts(scan_root.resolve())
    )
    if inventory is not None and inventory["retired_artifacts"]:
        for match in inventory["retired_artifacts"]:
            errors.append(
                f"retired artifact found: {match['path']}: {match['reason']}"
            )
    return {
        "schema": "glm52-goal27-harness-identity-audit-v1",
        "bundle": str(bundle),
        "retired_schemas": sorted(STALE_SCHEMAS),
        "retired_tokens": sorted(STALE_TOKENS),
        "runtime_contract": runtime,
        "source_contract": source,
        "results": results,
        "inventory": inventory,
        "valid": not errors,
        "errors": errors,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--scan-root", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    result = audit_bundle(args.bundle, args.scan_root)
    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered)
    print(
        json.dumps(
            {
                "errors": len(result["errors"]),
                "valid": result["valid"],
            },
            sort_keys=True,
        )
    )
    return 0 if result["valid"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
