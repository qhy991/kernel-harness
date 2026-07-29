#!/usr/bin/env python3
"""Collect final-binary and launch evidence for Task 30 W2 PSUM stage 8.

Run only under ``with_flexible_gpu.sh``. The collector rebinds the pinned
candidate package to an isolated task-local JIT cache, emits PTX/SASS with
unchanged compiler flags, and binds the regenerated key back to the cubin and
kernel identity recorded by the authoritative eager leaf result.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_text(command: list[str]) -> str:
    completed = subprocess.run(
        command,
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout + completed.stderr


def gzip_copy(source: Path, destination: Path) -> None:
    destination.write_bytes(gzip.compress(source.read_bytes(), mtime=0))


def gzip_text(text: str, destination: Path) -> None:
    destination.write_bytes(gzip.compress(text.encode(), mtime=0))


def count_tokens(text: str, tokens: tuple[str, ...]) -> dict[str, int]:
    upper = text.upper()
    return {token: upper.count(token.upper()) for token in tokens}


def cuda_value(result: tuple[Any, ...], operation: str) -> Any:
    if int(result[0]) != 0:
        raise RuntimeError(f"{operation} failed with CUDA error {int(result[0])}")
    values = result[1:]
    return values[0] if len(values) == 1 else values


def kernel_name(cuda_driver: Any, params: Any) -> str:
    for handle_name, getter_name in (
        ("kern", "cuKernelGetName"),
        ("func", "cuFuncGetName"),
    ):
        handle = getattr(params, handle_name, None)
        getter = getattr(cuda_driver, getter_name, None)
        if handle is None or getter is None or int(handle) == 0:
            continue
        result = getter(handle)
        if int(result[0]) == 0:
            value = result[1]
            return (
                value.decode("utf-8", "replace")
                if isinstance(value, bytes)
                else str(value)
            )
    return f"func:{int(getattr(params, 'func', 0))}"


def capture_launch(torch: Any, launch: Any, device: Any) -> dict[str, Any]:
    """Capture once and query the actual CUDA kernel-node cluster attribute."""
    from cuda.bindings import driver as cuda_driver

    stream = torch.cuda.Stream(device=device)
    current = torch.cuda.current_stream(device)
    stream.wait_stream(current)
    with torch.cuda.stream(stream):
        for _ in range(3):
            launch()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(graph, stream=stream):
        launch()
    stream.synchronize()
    current.wait_stream(stream)

    raw_graph = int(graph.raw_cuda_graph())
    _, count = cuda_value(
        cuda_driver.cuGraphGetNodes(raw_graph, 0),
        "cuGraphGetNodes(count)",
    )
    nodes, _ = cuda_value(
        cuda_driver.cuGraphGetNodes(raw_graph, count),
        "cuGraphGetNodes(nodes)",
    )
    kernel_nodes = []
    for node in nodes:
        node_type = cuda_value(
            cuda_driver.cuGraphNodeGetType(node),
            "cuGraphNodeGetType",
        )
        if "KERNEL" not in node_type.name:
            continue
        params = cuda_value(
            cuda_driver.cuGraphKernelNodeGetParams(node),
            "cuGraphKernelNodeGetParams",
        )
        cluster_attr = cuda_value(
            cuda_driver.cuGraphKernelNodeGetAttribute(
                node,
                cuda_driver.CU_KERNEL_NODE_ATTRIBUTE_CLUSTER_DIMENSION,
            ),
            "cuGraphKernelNodeGetAttribute(cluster dimension)",
        )
        cluster = cluster_attr.clusterDim
        kernel_nodes.append(
            {
                "kernel": kernel_name(cuda_driver, params),
                "grid": [
                    int(params.gridDimX),
                    int(params.gridDimY),
                    int(params.gridDimZ),
                ],
                "block": [
                    int(params.blockDimX),
                    int(params.blockDimY),
                    int(params.blockDimZ),
                ],
                "dynamic_shared_memory_bytes": int(params.sharedMemBytes),
                "cluster_dimension": [
                    int(cluster.x),
                    int(cluster.y),
                    int(cluster.z),
                ],
            }
        )
    if len(kernel_nodes) != 1:
        raise RuntimeError(
            f"expected exactly one W2 graph kernel node, got {kernel_nodes}"
        )
    result = kernel_nodes[0]
    ctas = result["grid"][0] * result["grid"][1] * result["grid"][2]
    ctas_per_cluster = (
        result["cluster_dimension"][0]
        * result["cluster_dimension"][1]
        * result["cluster_dimension"][2]
    )
    if ctas_per_cluster <= 0 or ctas % ctas_per_cluster:
        raise RuntimeError(f"invalid captured cluster geometry: {result}")
    result.update(
        {
            "ctas": ctas,
            "ctas_per_cluster": ctas_per_cluster,
            "clusters": ctas // ctas_per_cluster,
            "raw_graph_handle": raw_graph,
        }
    )
    return result


def parse_resources(text: str) -> dict[str, int]:
    matches = re.findall(
        r"REG:(\d+)\s+STACK:(\d+)\s+SHARED:(\d+)\s+LOCAL:(\d+)",
        text,
    )
    if len(matches) != 1:
        raise RuntimeError(f"expected one kernel resource record, found {matches}")
    registers, stack, shared, local = (int(value) for value in matches[0])
    return {
        "registers_per_thread": registers,
        "stack_bytes": stack,
        "static_shared_memory_bytes": shared,
        "local_bytes": local,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--measured-result", type=Path, required=True)
    parser.add_argument("--fresh-cache", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--reuse-complete-cache",
        action="store_true",
        help="reuse only a complete cache created by an earlier collector attempt",
    )
    args = parser.parse_args()

    manifest_path = args.manifest.expanduser().resolve()
    measured_result_path = args.measured_result.expanduser().resolve()
    fresh_cache = args.fresh_cache.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    cache_preexisted = fresh_cache.exists()
    if cache_preexisted and not args.reuse_complete_cache:
        raise FileExistsError(
            f"refusing a non-empty/reused codegen cache: {fresh_cache}"
        )
    fresh_cache.mkdir(parents=True, exist_ok=args.reuse_complete_cache)
    output_dir.mkdir(parents=True, exist_ok=True)

    measured_result = json.loads(measured_result_path.read_text())
    if (
        measured_result.get("self_audit", {}).get("valid") is not True
        or measured_result.get("aggregate", {}).get("performance_gate_passed")
        is not True
        or measured_result.get("implementations", {})
        .get("candidate", {})
        .get("fallback_count")
        != 0
    ):
        raise RuntimeError("measured eager leaf result is not an audited no-fallback win")
    runtime = measured_result.get("provenance", {}).get("w2_prefill_runtime", {})
    if (
        runtime.get("candidate") != {"variant": "psum", "layout": "psum"}
        or runtime.get("reference") != {"variant": "stock", "layout": "rowmap"}
        or runtime.get("manifest_sha256") != sha256(manifest_path)
    ):
        raise RuntimeError("measured result is not Task 30 Route-A stage 8")
    profile_names = (
        measured_result.get("execution", {})
        .get("kernel_profiles", {})
        .get("candidate", {})
        .get("kernel_identities", [])
    )
    measured_profile = next(
        (
            name
            for name in profile_names
            if "sm100_fp8_fp4_gemm_1d1d_impl" in name
            and "6144u, 2048u" in name
            and "(deep_gemm::GemmType)5" in name
        ),
        None,
    )
    if measured_profile is None or "128u, 8u, 128u" not in measured_profile:
        raise RuntimeError("measured candidate profile is not stage-8 W2 PSUM")

    manifest = json.loads(manifest_path.read_text())
    original_record = manifest["variants"]["psum"]
    original_cache = Path(original_record["jit_cache"]).resolve()
    manifest["variants"]["psum"]["jit_cache"] = str(fresh_cache)
    rebound_manifest = output_dir / "rebound_manifest.json"
    rebound_manifest.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )

    os.environ["DG_JIT_CACHE_DIR"] = str(fresh_cache)
    os.environ["SGLANG_DG_CACHE_DIR"] = str(fresh_cache)
    os.environ["DG_JIT_USE_NVRTC"] = "0"
    os.environ["SGL_DG_USE_NVRTC"] = "0"
    os.environ["DG_JIT_DUMP_PTX"] = "1"
    os.environ["DG_JIT_DUMP_SASS"] = "1"
    for name in (
        "DG_JIT_DEBUG",
        "DG_JIT_PTXAS_VERBOSE",
        "DG_JIT_PTXAS_CHECK",
        "DG_JIT_WITH_LINEINFO",
    ):
        os.environ.pop(name, None)

    sglang_root = Path(os.environ["SGLANG_ROOT"]).resolve()
    sys.path.insert(0, str(sglang_root / "python"))
    import torch
    from sglang.srt.layers.glm52_opt import w2_prefill

    if not torch.cuda.is_available():
        raise RuntimeError("Task 30 codegen collection requires a leased B200")
    torch.cuda.set_device(0)
    if torch.cuda.get_device_capability(0) != (10, 0):
        raise RuntimeError("Task 30 codegen collection requires sm_100")
    device = torch.device("cuda", 0)

    module, record, _ = w2_prefill.load_variant(
        rebound_manifest,
        "psum",
        module_name=f"deep_gemm_task30_codegen_psum_{os.getpid()}",
    )
    w2_prefill._set_required_runtime_state(module, "codegen psum")
    tensors = w2_prefill._allocate_warm_inputs(device)
    launch = lambda: w2_prefill._launch_w2(module, tensors, use_psum=True)
    launch()
    torch.cuda.synchronize()

    cache_dirs = sorted((fresh_cache / "cache").glob("kernel.*"))
    matching = []
    for directory in cache_dirs:
        code = (directory / "kernel.cu").read_text()
        if (
            "MGroupedContiguousWithPsumLayout" in code
            and "0, 6144, 2048" in code
            and "\n        8,\n" in code
        ):
            matching.append(directory)
    if len(matching) != 1:
        raise RuntimeError(
            f"expected one exact W2 PSUM kernel, found {len(matching)}"
        )
    generated_dir = matching[0]
    required = ("kernel.cu", "kernel.cubin", "kernel.ptx", "kernel.sass")
    for name in required:
        if not (generated_dir / name).is_file():
            raise FileNotFoundError(generated_dir / name)

    measured_dir = original_cache / "cache" / generated_dir.name
    measured_cubin = measured_dir / "kernel.cubin"
    measured_cu = measured_dir / "kernel.cu"
    if not measured_cubin.is_file() or not measured_cu.is_file():
        raise FileNotFoundError(
            f"measured-cache counterpart is missing: {measured_dir}"
        )
    if (generated_dir / "kernel.cu").read_bytes() != measured_cu.read_bytes():
        raise RuntimeError("generated and measured-cache kernel.cu differ")
    relative_cu = f"cache/{generated_dir.name}/kernel.cu"
    relative_cubin = f"cache/{generated_dir.name}/kernel.cubin"
    recorded_artifacts = runtime["modules"]["psum"]["jit_artifacts"]
    if (
        recorded_artifacts.get(relative_cu) != sha256(measured_cu)
        or recorded_artifacts.get(relative_cubin) != sha256(measured_cubin)
    ):
        raise RuntimeError("measured result did not bind the selected JIT artifacts")

    launch_geometry = capture_launch(torch, launch, device)
    if (
        launch_geometry["ctas"] != 148
        or launch_geometry["ctas_per_cluster"] != 2
        or launch_geometry["clusters"] != 74
        or launch_geometry["block"] != [256, 1, 1]
        or launch_geometry["dynamic_shared_memory_bytes"] != 213804
    ):
        raise RuntimeError(f"captured two-CTA launch changed: {launch_geometry}")

    cuda_home = Path("/usr/local/cuda-13.2")
    cuobjdump = cuda_home / "bin" / "cuobjdump"
    nvdisasm = cuda_home / "bin" / "nvdisasm"
    nvcc = cuda_home / "bin" / "nvcc"
    resource_usage = run_text(
        [str(cuobjdump), "--dump-resource-usage", str(measured_cubin)]
    )
    generated_resource_usage = run_text(
        [
            str(cuobjdump),
            "--dump-resource-usage",
            str(generated_dir / "kernel.cubin"),
        ]
    )
    measured_sass = run_text(
        [str(cuobjdump), "--dump-sass", str(measured_cubin)]
    )
    measured_elf = run_text(
        [str(cuobjdump), "--dump-elf", str(measured_cubin)]
    )
    nvdisasm_text = run_text(
        [
            str(nvdisasm),
            "--print-code",
            "--print-instruction-encoding",
            "--separate-functions",
            str(measured_cubin),
        ]
    )
    versions = {
        "nvcc": run_text([str(nvcc), "--version"]).strip(),
        "cuobjdump": run_text([str(cuobjdump), "--version"]).strip(),
        "nvdisasm": run_text([str(nvdisasm), "--version"]).strip(),
    }

    ptx = (generated_dir / "kernel.ptx").read_text()
    jit_sass = (generated_dir / "kernel.sass").read_text()
    ptx_counts = count_tokens(
        ptx,
        (
            "tcgen05.mma.cta_group::2",
            "tcgen05.commit.cta_group::2",
            "tcgen05.alloc",
            "tcgen05.dealloc",
            "tcgen05.ld",
            "cp.async.bulk.tensor",
            "mbarrier",
            "barrier.cluster",
            "mapa.shared::cluster",
        ),
    )
    sass_counts = count_tokens(
        measured_sass,
        (
            "UTCQMMA.2CTA",
            "UTCBAR.2CTA",
            "UTCATOMSWS.2CTA",
            "UTMALDG",
            "UTMASTG",
            "UTCCP",
            "LDL",
            "STL",
            "SR_CgaCtaId",
        ),
    )
    elf_counts = count_tokens(
        measured_elf,
        (
            "EIATTR_TCGEN05_2CTA_USED",
            "AT_ENTRY_FRAGMENT_TMEM_CTA2",
            "EIATTR_REGCOUNT",
        ),
    )
    resources = parse_resources(resource_usage)
    resources.update(
        {
            "dynamic_shared_memory_bytes": launch_geometry[
                "dynamic_shared_memory_bytes"
            ],
            "total_shared_memory_bytes": (
                resources["static_shared_memory_bytes"]
                + launch_geometry["dynamic_shared_memory_bytes"]
            ),
        }
    )
    if resources != {
        "registers_per_thread": 50,
        "stack_bytes": 0,
        "static_shared_memory_bytes": 1024,
        "local_bytes": 0,
        "dynamic_shared_memory_bytes": 213804,
        "total_shared_memory_bytes": 214828,
    }:
        raise RuntimeError(f"stage-8 resource contract changed: {resources}")
    if (
        ptx_counts["tcgen05.mma.cta_group::2"] == 0
        or sass_counts["UTCQMMA.2CTA"] == 0
        or elf_counts["EIATTR_TCGEN05_2CTA_USED"] == 0
        or sass_counts["LDL"] != 0
        or sass_counts["STL"] != 0
    ):
        raise RuntimeError("final binary lost required 2CTA or no-spill invariants")

    shutil.copy2(manifest_path, output_dir / "build_manifest.json")
    shutil.copy2(generated_dir / "kernel.cu", output_dir / "kernel.cu")
    shutil.copy2(measured_cubin, output_dir / "kernel.cubin")
    shutil.copy2(
        Path(record["shared_object"]),
        output_dir / "deep_gemm_w2_prefill_psum_C.so",
    )
    (output_dir / "resource_usage.txt").write_text(resource_usage)
    (output_dir / "generated_resource_usage.txt").write_text(
        generated_resource_usage
    )
    gzip_copy(generated_dir / "kernel.ptx", output_dir / "kernel.ptx.gz")
    gzip_copy(generated_dir / "kernel.sass", output_dir / "jit_kernel.sass.gz")
    gzip_text(measured_sass, output_dir / "measured_kernel.sass.gz")
    gzip_text(measured_elf, output_dir / "measured_kernel.elf.txt.gz")
    gzip_text(nvdisasm_text, output_dir / "measured_kernel.nvdisasm.txt.gz")

    source_header = (
        Path(record["source"])
        / "deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_gemm_1d1d.cuh"
    )
    generated_cubin_sha = sha256(generated_dir / "kernel.cubin")
    measured_cubin_sha = sha256(measured_cubin)
    result = {
        "schema_version": 1,
        "kind": "task30_w2_prefill_codegen",
        "variant": "psum_stage8",
        "manifest": str(manifest_path),
        "manifest_sha256": sha256(manifest_path),
        "measured_result": str(measured_result_path),
        "measured_result_sha256": sha256(measured_result_path),
        "measured_run_id": measured_result["run"]["run_id"],
        "measured_profile_kernel": measured_profile,
        "rebound_manifest": str(rebound_manifest),
        "isolated_task_local_cache": str(fresh_cache),
        "cache_preexisted_from_prior_collector_attempt": cache_preexisted,
        "measured_cache": str(original_cache),
        "generated_kernel_dir": str(generated_dir),
        "measured_kernel_dir": str(measured_dir),
        "generated_and_measured_cuda_source_identical": True,
        "generated_and_measured_cubin_bit_identical": (
            generated_cubin_sha == measured_cubin_sha
        ),
        "generated_and_measured_sass_text_identical": (
            jit_sass == measured_sass
        ),
        "generated_and_measured_resource_text_identical": (
            generated_resource_usage == resource_usage
        ),
        "reproducibility_interpretation": (
            "The isolated rebuild used byte-identical generated CUDA, the same "
            "JIT key, source package, compiler and flags. CUBIN bytes may carry "
            "nondeterministic metadata; measured-cache SASS is authoritative."
        ),
        "generated_cubin_sha256": generated_cubin_sha,
        "measured_cubin_sha256": measured_cubin_sha,
        "kernel_cu_sha256": sha256(generated_dir / "kernel.cu"),
        "ptx_sha256": sha256(generated_dir / "kernel.ptx"),
        "jit_sass_sha256": sha256(generated_dir / "kernel.sass"),
        "source_header": str(source_header),
        "source_header_sha256": sha256(source_header),
        "shared_object": record["shared_object"],
        "shared_object_sha256": record["shared_object_sha256"],
        "compiler_mode": {
            "jit_compiler": "nvcc",
            "dump_ptx": True,
            "dump_sass": True,
            "nvrtc": False,
            "flag_changing_debug_verbose_check_lineinfo": False,
        },
        "versions": versions,
        "device": {
            "name": torch.cuda.get_device_name(0),
            "capability": list(torch.cuda.get_device_capability(0)),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
            "multi_processor_count": int(
                torch.cuda.get_device_properties(0).multi_processor_count
            ),
        },
        "launch_geometry": {
            **launch_geometry,
            "wave_interpretation": (
                "148 CTAs / 2 CTAs per cluster = 74 clusters across 148 B200 "
                "SMs, one full-device cluster wave"
            ),
        },
        "resources": resources,
        "ptx_instruction_counts": ptx_counts,
        "sass_instruction_counts": sass_counts,
        "elf_attribute_counts": elf_counts,
        "invariants": {
            "tcgen05_mma_cta_group_2": (
                ptx_counts["tcgen05.mma.cta_group::2"] > 0
            ),
            "utcqmma_2cta": sass_counts["UTCQMMA.2CTA"] > 0,
            "elf_marks_tcgen05_2cta": (
                elf_counts["EIATTR_TCGEN05_2CTA_USED"] > 0
            ),
            "actual_two_cta_cluster": (
                launch_geometry["ctas_per_cluster"] == 2
            ),
            "actual_74_clusters_148_ctas": (
                launch_geometry["clusters"] == 74
                and launch_geometry["ctas"] == 148
            ),
            "tmem_present": all(
                ptx_counts[name] > 0
                for name in ("tcgen05.alloc", "tcgen05.ld", "tcgen05.dealloc")
            ),
            "tma_present": (
                ptx_counts["cp.async.bulk.tensor"] > 0
                and sass_counts["UTMALDG"] > 0
                and sass_counts["UTMASTG"] > 0
            ),
            "mbarrier_present": ptx_counts["mbarrier"] > 0,
            "cluster_sync_present": (
                ptx_counts["barrier.cluster"] > 0
                and ptx_counts["mapa.shared::cluster"] > 0
                and sass_counts["SR_CgaCtaId"] > 0
            ),
            "two_cta_barrier_present": (
                sass_counts["UTCBAR.2CTA"] > 0
                and sass_counts["UTCATOMSWS.2CTA"] > 0
            ),
            "no_stack_local_or_ldl_stl_spill": (
                resources["stack_bytes"] == 0
                and resources["local_bytes"] == 0
                and sass_counts["LDL"] == 0
                and sass_counts["STL"] == 0
            ),
            "stage8_total_shared_memory_214828": (
                resources["total_shared_memory_bytes"] == 214828
            ),
        },
        "compressed_artifacts": {
            "ptx": "kernel.ptx.gz",
            "jit_sass": "jit_kernel.sass.gz",
            "measured_sass": "measured_kernel.sass.gz",
            "measured_elf": "measured_kernel.elf.txt.gz",
            "measured_nvdisasm": "measured_kernel.nvdisasm.txt.gz",
        },
        "retained_rebuild_artifacts": {
            "build_manifest.json": sha256(output_dir / "build_manifest.json"),
            "kernel.cu": sha256(output_dir / "kernel.cu"),
            "kernel.cubin": sha256(output_dir / "kernel.cubin"),
            "deep_gemm_w2_prefill_psum_C.so": sha256(
                output_dir / "deep_gemm_w2_prefill_psum_C.so"
            ),
        },
    }
    (output_dir / "summary.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
