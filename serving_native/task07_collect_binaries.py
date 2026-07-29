#!/usr/bin/env python3
"""Retain and audit the exact Task-07 JIT sources, cubins, PTX, and SASS."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
SGLANG_ROOT = Path(
    os.environ.get("SGLANG_ROOT", REPO_ROOT.parent / "sglang")
).resolve(strict=True)
DEEP_GEMM_ROOT = SGLANG_ROOT / "third_party" / "DeepGEMM-GLM52"
PACKAGE_ROOT = DEEP_GEMM_ROOT / "build" / "deep_gemm"
INCLUDE_ROOT = PACKAGE_ROOT / "include"
PYTHON_PREFIX = Path(sys.executable).resolve().parent.parent
STOCK_PACKAGE_ROOT = (
    PYTHON_PREFIX
    / "lib"
    / f"python{sys.version_info.major}.{sys.version_info.minor}"
    / "site-packages"
    / "deep_gemm"
)
STOCK_INCLUDE_ROOT = STOCK_PACKAGE_ROOT / "include"
CACHE_ROOT = Path(os.environ.get("DG_JIT_CACHE_DIR", ""))

KERNELS = {
    "stock_dynamic": "c7ec055b16cab8705130b74314604a68",
    "a1_fixed_nk": "5e49a9ca57a39655684c4c6b6a43b67c",
    "b1_m16_t128": "342b6f686752fdb95fe6ec01e8fdd4eb",
    "b1_m16_t256_rejected": "4fb7d0be4a76ef8ac54982931c52736f",
    "b1_m32_t128": "a7c10397486ab9a321ce769e1f852497",
    "b1_m32_t256_rejected": "5897e73ceed3335bf9e98a21d2c276f9",
}
VALID_B1 = ("b1_m16_t128", "b1_m32_t128")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _run(command: list[str], *, cwd: Path | None = None) -> str:
    completed = subprocess.run(
        command,
        cwd=cwd,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"command failed ({completed.returncode}): {command}\n"
            f"{completed.stdout}"
        )
    return completed.stdout


def _write_command_output(
    path: Path, command: list[str], *, cwd: Path | None = None
) -> None:
    output = _run(command, cwd=cwd)
    path.write_text(
        "command=" + json.dumps(command) + "\n" + output
    )


def _graph_record(name: str) -> dict[str, Any] | None:
    match = re.fullmatch(r"b1_m(16|32)_t128", name)
    if match is None:
        return None
    m = int(match.group(1))
    path = (
        REPO_ROOT
        / "serving_native"
        / "evidence"
        / "07_dense_down_decode"
        / "performance"
        / "b1"
        / f"shared_down_leaf_decode_m{m}_cuda_graph.json"
    )
    document = json.loads(path.read_text())
    captures = document["series"][0]["graph"]["captures"]
    candidate = next(
        record
        for record in captures
        if record["implementation"] == "candidate"
    )
    return {
        "result_path": str(path.resolve()),
        "result_sha256": _sha256(path),
        "capture_id": candidate["capture_id"],
        "node_count": candidate["node_count"],
        "nodes": candidate["nodes"],
        "kernel_identities": candidate["kernel_identities"],
        "forbidden_nodes": candidate["forbidden_nodes"],
        "non_default_stream": candidate["non_default_stream"],
        "input_mutation_replayed": candidate["input_mutation_replayed"],
        "output_poison_replayed": candidate["output_poison_replayed"],
        "stable_input_pointers": candidate["stable_input_pointers"],
        "stable_output_pointers": candidate["stable_output_pointers"],
    }


def _compile_ptx(
    source: Path, output: Path, log: Path, include_root: Path
) -> None:
    nvcc = Path("/usr/local/cuda/bin/nvcc")
    command = [
        str(nvcc),
        str(source),
        "-ptx",
        "-o",
        str(output),
        "-std=c++20",
        "--diag-suppress=39,161,174,177,186,940",
        "--ptxas-options=--register-usage-level=10",
        f"-I{include_root}",
        "--gpu-architecture=sm_100f",
        "--compiler-options=-fPIC,-O3,-fconcepts,-Wno-deprecated-declarations,-Wno-abi",
        "-O3",
        "--expt-relaxed-constexpr",
        "--expt-extended-lambda",
    ]
    completed = subprocess.run(
        command,
        cwd=output.parent,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    log.write_text(
        "command=" + json.dumps(command) + "\n" + completed.stdout
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"PTX compilation failed ({completed.returncode}): "
            f"{completed.stdout}"
        )


def _record_kernel(name: str, key: str, output_root: Path) -> dict[str, Any]:
    source_dir = (
        CACHE_ROOT
        / "cache"
        / f"kernel.sm100_fp8_fp4_gemm_1d1d.{key}"
    )
    source = source_dir / "kernel.cu"
    cubin = source_dir / "kernel.cubin"
    if not source.is_file() or not cubin.is_file():
        raise FileNotFoundError(f"missing exact JIT artifact: {source_dir}")
    destination = output_root / name
    destination.mkdir(parents=True, exist_ok=False)
    retained_source = destination / "kernel.cu"
    retained_cubin = destination / "kernel.cubin"
    shutil.copy2(source, retained_source)
    shutil.copy2(cubin, retained_cubin)
    (destination / "jit_key.txt").write_text(
        f"jit_key={key}\nsource_directory={source_dir}\n"
    )

    _write_command_output(
        destination / "nvdisasm.txt",
        ["/usr/local/cuda/bin/nvdisasm", "-g", "-hex", str(retained_cubin)],
    )
    _write_command_output(
        destination / "sass.txt",
        ["/usr/local/cuda/bin/cuobjdump", "--dump-sass", str(retained_cubin)],
    )
    _write_command_output(
        destination / "resources.txt",
        [
            "/usr/local/cuda/bin/cuobjdump",
            "--dump-resource-usage",
            str(retained_cubin),
        ],
    )
    _write_command_output(
        destination / "elf.txt",
        ["/usr/local/cuda/bin/cuobjdump", "--dump-elf", str(retained_cubin)],
    )
    _write_command_output(
        destination / "readelf.txt",
        ["/usr/bin/readelf", "-aW", str(retained_cubin)],
    )
    retained_ptx = destination / "kernel.ptx"
    include_root = (
        STOCK_INCLUDE_ROOT
        if name in {"stock_dynamic", "a1_fixed_nk"}
        else INCLUDE_ROOT
    )
    _compile_ptx(
        retained_source,
        retained_ptx,
        destination / "ptx_compile.log",
        include_root,
    )

    ptx = retained_ptx.read_text(errors="replace")
    sass = (destination / "nvdisasm.txt").read_text(errors="replace")
    resources = (destination / "resources.txt").read_text(
        errors="replace"
    )
    elf = (destination / "elf.txt").read_text(errors="replace")
    resource_match = re.search(
        r"REG:(\d+)\s+STACK:(\d+)\s+SHARED:(\d+)\s+LOCAL:(\d+)",
        resources,
    )
    if resource_match is None:
        raise RuntimeError(f"cannot parse resource usage for {name}")
    registers, stack, shared, local = map(int, resource_match.groups())
    graph = _graph_record(name)
    record = {
        "name": name,
        "jit_key": key,
        "source_directory": str(source_dir.resolve()),
        "ptx_include_root": str(include_root.resolve()),
        "directory": str(destination.resolve()),
        "hashes": {
            path.name: _sha256(path)
            for path in sorted(destination.iterdir())
            if path.is_file()
        },
        "resource_usage": {
            "registers": registers,
            "stack_bytes": stack,
            "shared_bytes": shared,
            "local_bytes": local,
        },
        "ptx": {
            "tcgen05_mma_cta_group_1": len(
                re.findall(r"tcgen05\.mma\.cta_group::1", ptx)
            ),
            "tcgen05_mma_cta_group_2": len(
                re.findall(r"tcgen05\.mma\.cta_group::2", ptx)
            ),
            "tcgen05_alloc_cta_group_1": len(
                re.findall(r"tcgen05\.alloc\.cta_group::1", ptx)
            ),
            "tcgen05_dealloc_cta_group_1": len(
                re.findall(r"tcgen05\.dealloc\.cta_group::1", ptx)
            ),
        },
        "sass": {
            "utcqmma": len(re.findall(r"\bUTCQMMA(?:\.2CTA)?\b", sass)),
            "utcqmma_2cta": len(
                re.findall(r"\bUTCQMMA\.2CTA\b", sass)
            ),
            "tmem_operands": len(re.findall(r"\btmem\[", sass)),
            "utmalloc": len(re.findall(r"\bUTMALLOCG\b", sass)),
            "utmaload": len(re.findall(r"\bUTMALDG\b", sass)),
            "utmastore": len(re.findall(r"\bUTMASTG\b", sass)),
            "local_load_or_store": len(
                re.findall(r"\b(?:LDL|STL)\b", sass)
            ),
        },
        "elf": {
            "tcgen05_1cta_attribute": (
                "EIATTR_TCGEN05_1CTA_USED" in elf
            ),
            "tcgen05_2cta_attribute": (
                "EIATTR_TCGEN05_2CTA_USED" in elf
            ),
            "tensor_memory_mentions": [
                line.strip()
                for line in elf.splitlines()
                if "TENSOR" in line.upper() or "TMEM" in line.upper()
            ],
        },
        "graph": graph,
    }
    if name in VALID_B1:
        record["one_sm_topology_passed"] = bool(
            record["ptx"]["tcgen05_mma_cta_group_1"] > 0
            and record["ptx"]["tcgen05_mma_cta_group_2"] == 0
            and record["ptx"]["tcgen05_alloc_cta_group_1"] > 0
            and record["sass"]["utcqmma"] > 0
            and record["sass"]["utcqmma_2cta"] == 0
            and record["sass"]["tmem_operands"] > 0
            and record["sass"]["utmaload"] > 0
            and record["sass"]["utmastore"] > 0
            and record["elf"]["tcgen05_1cta_attribute"]
            and not record["elf"]["tcgen05_2cta_attribute"]
            and record["resource_usage"]["local_bytes"] == 0
            and graph is not None
            and graph["node_count"] == 1
            and not graph["forbidden_nodes"]
        )
    return record


def run(output_root: Path) -> dict[str, Any]:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible not in {"2", "3"}:
        raise RuntimeError(
            "Task 07 binary collection must run through "
            "with_flexible_gpu.sh on physical GPU 2 or 3"
        )
    if "/07_dense_down_decode/" not in str(CACHE_ROOT):
        raise RuntimeError("Task 07 task-local DeepGEMM cache is required")
    if output_root.exists() and any(output_root.iterdir()):
        raise RuntimeError(f"refusing to overwrite non-empty {output_root}")
    output_root.mkdir(parents=True, exist_ok=True)
    records = {
        name: _record_kernel(name, key, output_root)
        for name, key in KERNELS.items()
    }

    launch_source = (
        DEEP_GEMM_ROOT
        / "csrc"
        / "jit_kernels"
        / "impls"
        / "sm100_fp8_fp4_gemm_1d1d.hpp"
    )
    runtime_source = DEEP_GEMM_ROOT / "csrc" / "jit" / "kernel_runtime.hpp"
    handle_source = DEEP_GEMM_ROOT / "csrc" / "jit" / "handle.hpp"
    for source in (launch_source, runtime_source, handle_source):
        shutil.copy2(source, output_root / source.name)
    manifest = {
        "schema": "glm52_task07_final_binary_v1",
        "task": 7,
        "physical_gpu": int(visible),
        "cuda_visible_devices": visible,
        "cutlass_version": "4.2.1",
        "cutlass_commit": "f3fde58372d33e9a5650ba7b80fc48b3b49d40c8",
        "jit_cache_root": str(CACHE_ROOT.resolve()),
        "kernels": records,
        "launch_proof": {
            "source": str(launch_source.resolve()),
            "source_sha256": _sha256(launch_source),
            "task07_cluster_config": [1, 1, 1],
            "cluster_size_argument": 1,
            "implicit_launch_cluster": (
                "KernelRuntime passes cluster_dim=1; handle.hpp emits no "
                "multi-CTA cluster attribute when cluster_dim is one."
            ),
            "one_kernel_no_helper": all(
                records[name]["graph"]["node_count"] == 1
                for name in VALID_B1
            ),
            "stock_include_root": str(STOCK_INCLUDE_ROOT.resolve()),
            "staged_include_root": str(INCLUDE_ROOT.resolve()),
        },
        "valid_b1_one_sm_topology_passed": all(
            records[name]["one_sm_topology_passed"] for name in VALID_B1
        ),
        "production_default": "off",
    }
    manifest_path = output_root / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    manifest = run(args.output_root.expanduser().resolve())
    print(
        json.dumps(
            {
                "valid_b1_one_sm_topology_passed": manifest[
                    "valid_b1_one_sm_topology_passed"
                ],
                "kernels": list(manifest["kernels"]),
            },
            sort_keys=True,
        )
    )
    return 0 if manifest["valid_b1_one_sm_topology_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
