#!/usr/bin/env python3
"""Bind Task 08's current-source stock graph, generated source, PTX, and cubin."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
SGLANG_ROOT = Path(
    os.environ.get("SGLANG_ROOT", REPO_ROOT.parent / "sglang")
).resolve(strict=True)
for path in (SGLANG_ROOT / "python", REPO_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from serving_native.task08_performance import (  # noqa: E402
    K,
    M,
    MERGED_N,
    _build_inputs,
    _compare,
    _initialize_production_pdl,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _run(command: list[str], *, cwd: Path) -> str:
    completed = subprocess.run(
        command,
        cwd=cwd,
        check=True,
        text=True,
        capture_output=True,
    )
    return completed.stdout + completed.stderr


def _count(text: str, pattern: str) -> int:
    return len(re.findall(pattern, text, flags=re.IGNORECASE))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--kernel-dir", type=Path, required=True)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument(
        "--cuda-bin", type=Path, default=Path("/usr/local/cuda/bin")
    )
    args = parser.parse_args()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    kernel_dir = args.kernel_dir.resolve(strict=True)
    package = args.package.resolve(strict=True)
    source = (kernel_dir / "kernel.cu").resolve(strict=True)
    cubin = (kernel_dir / "kernel.cubin").resolve(strict=True)

    import torch
    import deep_gemm

    from serving_native.contract_v2 import inspect_cuda_graph

    if torch.cuda.device_count() != 1:
        raise RuntimeError(
            "Task08 stock identity requires one scheduler-selected logical GPU"
        )
    pdl = _initialize_production_pdl(deep_gemm)
    inputs = _build_inputs(torch, deep_gemm)
    packed_a = (inputs["x_fp8"], inputs["x_scale"])
    packed_b = (inputs["weight_fp8"], inputs["weight_scale"])
    reference = torch.empty(
        (M, MERGED_N), device="cuda", dtype=torch.bfloat16
    )
    output = torch.empty_like(reference)
    deep_gemm.fp8_gemm_nt(
        packed_a, packed_b, reference, compiled_dims="nk"
    )
    torch.cuda.synchronize()
    stream = torch.cuda.Stream(device="cuda")
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(graph, stream=stream):
        deep_gemm.fp8_gemm_nt(
            packed_a, packed_b, output, compiled_dims="nk"
        )
    stream.synchronize()
    inspected = inspect_cuda_graph(int(graph.raw_cuda_graph()))
    kernel_nodes = [
        node for node in inspected["nodes"] if "KERNEL" in node["type"]
    ]
    output.fill_(float("nan"))
    with torch.cuda.stream(stream):
        graph.replay()
    stream.synchronize()
    original = _compare(torch, reference, output)
    original_x = inputs["x_fp8"].clone()
    inputs["x_fp8"].zero_()
    mutated_reference = torch.empty_like(reference)
    deep_gemm.fp8_gemm_nt(
        packed_a, packed_b, mutated_reference, compiled_dims="nk"
    )
    output.fill_(float("nan"))
    with torch.cuda.stream(stream):
        graph.replay()
    stream.synchronize()
    mutated = _compare(torch, mutated_reference, output)
    changed = bool(not torch.equal(reference, mutated_reference))
    inputs["x_fp8"].copy_(original_x)
    output.fill_(float("nan"))
    with torch.cuda.stream(stream):
        graph.replay()
    stream.synchronize()
    restored = _compare(torch, reference, output)

    cuobjdump = str((args.cuda_bin / "cuobjdump").resolve(strict=True))
    nvdisasm = str((args.cuda_bin / "nvdisasm").resolve(strict=True))
    nvcc = str((args.cuda_bin / "nvcc").resolve(strict=True))
    dumps = {}
    for label, command in {
        "sass": [cuobjdump, "--dump-sass", str(cubin)],
        "elf": [cuobjdump, "--dump-elf", str(cubin)],
        "resources": [
            cuobjdump,
            "--dump-resource-usage",
            str(cubin),
        ],
        "nvdisasm": [nvdisasm, str(cubin)],
    }.items():
        text = _run(command, cwd=output_dir)
        (output_dir / f"{label}.txt").write_text(text)
        dumps[label] = text
    ptx = output_dir / "exact_instantiation.ptx"
    compile_command = [
        nvcc,
        "-std=c++17",
        "-O3",
        "-arch=sm_100a",
        "--expt-relaxed-constexpr",
        "--expt-extended-lambda",
        "--ptx",
        "-I",
        str(package / "include"),
        str(source),
        "-o",
        str(ptx),
    ]
    compile_log = _run(compile_command, cwd=output_dir)
    (output_dir / "ptx_compile.txt").write_text(
        " ".join(compile_command) + "\n" + compile_log
    )
    ptx_text = ptx.read_text()
    sass = dumps["sass"] + "\n" + dumps["nvdisasm"]
    elf = dumps["elf"]
    resources = dumps["resources"]
    counts = {
        "ptx_tcgen05_mma_cta_group_2": _count(
            ptx_text, r"tcgen05\.mma[^\s;]*cta_group::2"
        ),
        "ptx_tcgen05_alloc_cta_group_2": _count(
            ptx_text, r"tcgen05\.alloc\.cta_group::2"
        ),
        "sass_utcqmma_2cta": _count(sass, r"UTCQMMA\.2CTA"),
        "elf_tcgen05_2cta_attribute": _count(
            elf, r"EIATTR_TCGEN05_2CTA_USED"
        ),
        "elf_two_sm_tmem_attribute": _count(
            elf, r"TMEM_CTA2|ENTRY_FRAGMENT_TMEM_CTA2"
        ),
        "ptx_tma_markers": _count(
            ptx_text, r"\bcp\.async\.bulk\.tensor"
        ),
        "ptx_mbarrier_markers": _count(ptx_text, r"\bmbarrier\."),
        "sass_tma_markers": _count(sass, r"\bUTMA[A-Z0-9_.]*"),
        "resource_stack_zero": _count(resources, r"STACK:0"),
        "resource_local_zero": _count(resources, r"LOCAL:0"),
    }
    clusters = [node["cluster"] for node in kernel_nodes]
    passed = (
        len(kernel_nodes) == 1
        and clusters in ([[1, 2, 1]], [[2, 1, 1]])
        and original["passed"]
        and mutated["passed"]
        and restored["passed"]
        and changed
        and not inspected["forbidden_nodes"]
        and counts["ptx_tcgen05_mma_cta_group_2"] > 0
        and counts["ptx_tcgen05_alloc_cta_group_2"] > 0
        and counts["sass_utcqmma_2cta"] > 0
        and counts["elf_tcgen05_2cta_attribute"] > 0
        and counts["elf_two_sm_tmem_attribute"] > 0
        and counts["ptx_tma_markers"] > 0
        and counts["ptx_mbarrier_markers"] > 0
    )
    document = {
        "schema": "task08_stock_identity_v1",
        "passed": passed,
        "api": "current-source DeepGEMM fp8_gemm_nt compiled_dims=nk",
        "dimensions": {"m": M, "n": MERGED_N, "k": K},
        "production_pdl": pdl,
        "module": {
            "path": str(Path(deep_gemm.__file__).resolve()),
            "extension": str((package / "_C.so").resolve(strict=True)),
            "extension_sha256": _sha256(
                (package / "_C.so").resolve(strict=True)
            ),
        },
        "generated_source": {
            "path": str(source),
            "sha256": _sha256(source),
        },
        "final_cubin": {
            "path": str(cubin),
            "sha256": _sha256(cubin),
        },
        "exact_instantiation_ptx": {
            "path": str(ptx),
            "sha256": _sha256(ptx),
        },
        "counts": counts,
        "graph": inspected,
        "kernel_node_count": len(kernel_nodes),
        "clusters": clusters,
        "grids": [node["grid"] for node in kernel_nodes],
        "blocks": [node["block"] for node in kernel_nodes],
        "original_replay": original,
        "mutated_replay": mutated,
        "restored_replay": restored,
        "mutation_changed_output": changed,
        "cuda_visible_devices": os.environ.get(
            "CUDA_VISIBLE_DEVICES", ""
        ),
    }
    manifest = output_dir / "stock_identity.json"
    manifest.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "passed": passed,
                "source_sha256": document["generated_source"]["sha256"],
                "cubin_sha256": document["final_cubin"]["sha256"],
                "counts": counts,
                "clusters": clusters,
                "grids": document["grids"],
                "blocks": document["blocks"],
                "graph_liveness": (
                    original["passed"]
                    and mutated["passed"]
                    and restored["passed"]
                    and changed
                ),
            },
            sort_keys=True,
        )
    )
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
