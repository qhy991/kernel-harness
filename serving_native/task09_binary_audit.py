#!/usr/bin/env python3
"""Bind Task 09's measured cubins to PTX, SASS, ELF, and resources."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path
from typing import Any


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


def _capture(
    command: list[str],
    output: Path,
    *,
    cwd: Path,
) -> str:
    text = _run(command, cwd=cwd)
    output.write_text(text)
    return text


def _count(text: str, pattern: str) -> int:
    return len(re.findall(pattern, text, flags=re.IGNORECASE))


def _artifact(path: Path) -> dict[str, Any]:
    resolved = path.resolve(strict=True)
    return {
        "path": str(resolved),
        "sha256": _sha256(resolved),
        "size_bytes": resolved.stat().st_size,
    }


def _audit_binary(
    *,
    name: str,
    artifact: Path,
    output_dir: Path,
    cuobjdump: str,
    nvdisasm: str,
    extract: bool,
) -> dict[str, Any]:
    target = output_dir / name
    target.mkdir(parents=True, exist_ok=True)
    outputs = {}
    for label, option in (
        ("elf", "--dump-elf"),
        ("symbols", "--dump-elf-symbols"),
        ("embedded_ptx", "--dump-ptx"),
        ("sass", "--dump-sass"),
        ("resources", "--dump-resource-usage"),
    ):
        outputs[label] = _capture(
            [cuobjdump, option, str(artifact)],
            target / f"{label}.txt",
            cwd=target,
        )

    extracted = []
    nvdisasm_text = ""
    if extract:
        extract_dir = target / "extracted"
        extract_dir.mkdir(parents=True, exist_ok=True)
        _capture(
            [cuobjdump, "--list-elf", str(artifact)],
            target / "elf_list.txt",
            cwd=extract_dir,
        )
        _capture(
            [cuobjdump, "--list-ptx", str(artifact)],
            target / "ptx_list.txt",
            cwd=extract_dir,
        )
        _run(
            [cuobjdump, "--extract-elf", "all", str(artifact)],
            cwd=extract_dir,
        )
        _run(
            [cuobjdump, "--extract-ptx", "all", str(artifact)],
            cwd=extract_dir,
        )
        for index, cubin in enumerate(
            sorted(extract_dir.glob("*.cubin"))
        ):
            disassembly_path = target / f"nvdisasm_{index:02d}.txt"
            disassembly = _capture(
                [nvdisasm, str(cubin)],
                disassembly_path,
                cwd=target,
            )
            nvdisasm_text += disassembly
            extracted.append(
                {
                    **_artifact(cubin),
                    "nvdisasm": str(disassembly_path),
                }
            )
    else:
        nvdisasm_text = _capture(
            [nvdisasm, str(artifact)],
            target / "nvdisasm_00.txt",
            cwd=target,
        )

    ptx = outputs["embedded_ptx"]
    sass = outputs["sass"] + "\n" + nvdisasm_text
    elf = outputs["elf"]
    resources = outputs["resources"]
    counts = {
        "ptx_tcgen05_mma_cta_group_2": _count(
            ptx, r"tcgen05\.mma[^\s;]*cta_group::2"
        ),
        "ptx_tcgen05_alloc_cta_group_2": _count(
            ptx, r"tcgen05\.alloc\.cta_group::2"
        ),
        "sass_utcqmma_2cta": _count(sass, r"UTCQMMA\.2CTA"),
        "elf_tcgen05_2cta_attribute": _count(
            elf, r"EIATTR_TCGEN05_2CTA_USED"
        ),
        "elf_two_sm_tmem_attribute": _count(
            elf, r"TMEM_CTA2|ENTRY_FRAGMENT_TMEM_CTA2"
        ),
        "ptx_tma_markers": _count(
            ptx, r"\bcp\.async\.bulk\.tensor"
        ),
        "ptx_mbarrier_markers": _count(ptx, r"\bmbarrier\."),
        "ptx_clc_markers": _count(
            ptx, r"\bclusterlaunchcontrol\."
        ),
        "sass_tma_markers": _count(
            sass, r"\bUTMA[A-Z0-9_.]*"
        ),
        "sass_mbarrier_markers": _count(
            sass,
            r"\bUCGABAR_(?:ARV|WAIT)\b|"
            r"\bUTCBAR(?:\.[A-Z0-9_]+)+\b|"
            r"\bBAR\.(?:SYNC|ARV)",
        ),
        "sass_clc_markers": _count(
            sass,
            r"\bUGETNEXTWORKID(?:\.BROADCAST)?\b|"
            r"\bUVIRTCOUNT\.DEALLOC\.SMPOOL\b",
        ),
        "elf_clc_attribute": _count(
            elf, r"EIATTR_CLUSTER_LAUNCH_CONTROL_USED"
        ),
        "resource_stack_zero": _count(resources, r"STACK:0"),
        "resource_local_zero": _count(resources, r"LOCAL:0"),
        "sass_local_load_or_store": _count(
            sass, r"\bLDL(?:\.[A-Z0-9]+)*\b|\bSTL(?:\.[A-Z0-9]+)*\b"
        ),
    }
    return {
        "artifact": _artifact(artifact),
        "extracted": extracted,
        "counts": counts,
        "dump_files": {
            label: str(target / f"{label}.txt")
            for label in outputs
        },
    }


def _verify_record(record: dict[str, Any]) -> tuple[Path, Path]:
    source = Path(record["source"]["path"]).resolve(strict=True)
    cubin = Path(record["cubin"]["path"]).resolve(strict=True)
    if _sha256(source) != record["source"]["sha256"]:
        raise RuntimeError(f"source hash mismatch: {source}")
    if _sha256(cubin) != record["cubin"]["sha256"]:
        raise RuntimeError(f"cubin hash mismatch: {cubin}")
    return source, cubin


def _compile_stock_ptx(
    *,
    name: str,
    source: Path,
    package: Path,
    output_dir: Path,
    nvcc: str,
) -> dict[str, Any]:
    target = output_dir / "stock_ptx" / name
    target.mkdir(parents=True, exist_ok=True)
    ptx = target / "exact_instantiation.ptx"
    command = [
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
    log = _run(command, cwd=target)
    (target / "compile.txt").write_text(
        " ".join(command) + "\n" + log
    )
    text = ptx.read_text()
    return {
        "artifact": _artifact(ptx),
        "source": _artifact(source),
        "command": command,
        "counts": {
            "tcgen05_mma_cta_group_2": _count(
                text, r"tcgen05\.mma[^\s;]*cta_group::2"
            ),
            "tcgen05_alloc_cta_group_2": _count(
                text, r"tcgen05\.alloc\.cta_group::2"
            ),
            "tma_markers": _count(
                text, r"\bcp\.async\.bulk\.tensor"
            ),
            "mbarrier_markers": _count(text, r"\bmbarrier\."),
            "clc_markers": _count(
                text, r"\bclusterlaunchcontrol\."
            ),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a0-result", type=Path, required=True)
    parser.add_argument("--a1-nk-result", type=Path, required=True)
    parser.add_argument("--a1-mnk-result", type=Path, required=True)
    parser.add_argument("--b1-result", type=Path, required=True)
    parser.add_argument("--correctness", type=Path, required=True)
    parser.add_argument("--stock-package", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--cuda-bin", type=Path, default=Path("/usr/local/cuda/bin")
    )
    args = parser.parse_args()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    package = args.stock_package.resolve(strict=True)
    cuobjdump = str(
        (args.cuda_bin / "cuobjdump").resolve(strict=True)
    )
    nvdisasm = str(
        (args.cuda_bin / "nvdisasm").resolve(strict=True)
    )
    nvcc = str((args.cuda_bin / "nvcc").resolve(strict=True))

    documents = {
        "a0": json.loads(args.a0_result.resolve(strict=True).read_text()),
        "a1_nk": json.loads(
            args.a1_nk_result.resolve(strict=True).read_text()
        ),
        "a1_mnk": json.loads(
            args.a1_mnk_result.resolve(strict=True).read_text()
        ),
        "b1": json.loads(args.b1_result.resolve(strict=True).read_text()),
        "correctness": json.loads(
            args.correctness.resolve(strict=True).read_text()
        ),
    }
    if not documents["correctness"].get("passed"):
        raise RuntimeError("Task09 binary audit requires passed correctness")

    measured_records = {
        "a0_dynamic": documents["a0"]["jit"]["down"],
        "a1_nk_dynamic": documents["a1_nk"]["binaries"]["dynamic"],
        "a1_nk": documents["a1_nk"]["binaries"]["nk"],
        "a1_mnk_dynamic": documents["a1_mnk"]["binaries"]["dynamic"],
        "a1_mnk": documents["a1_mnk"]["binaries"]["mnk"],
        "b1_stock_dynamic": documents["b1"]["binaries"][
            "stock_dynamic"
        ],
    }
    stock_binaries = {}
    stock_sources: dict[str, Path] = {}
    for name, record in measured_records.items():
        source, cubin = _verify_record(record)
        stock_sources[name] = source
        stock_binaries[name] = _audit_binary(
            name=name,
            artifact=cubin,
            output_dir=output_dir,
            cuobjdump=cuobjdump,
            nvdisasm=nvdisasm,
            extract=False,
        )
        stock_binaries[name]["jit_key"] = record["jit_key"]
        stock_binaries[name]["measured_record"] = record

    # Compile PTX once per exact generated source hash.  Cubin SASS/resources
    # above remain the executed truth for every measured process.
    stock_ptx_by_source = {}
    for name, source in stock_sources.items():
        digest = _sha256(source)
        if digest not in stock_ptx_by_source:
            stock_ptx_by_source[digest] = _compile_stock_ptx(
                name=f"{name}_{digest[:12]}",
                source=source,
                package=package,
                output_dir=output_dir,
                nvcc=nvcc,
            )

    b1_record = documents["b1"]["binaries"]["cutlass_module"]
    b1_module = Path(b1_record["path"]).resolve(strict=True)
    if _sha256(b1_module) != b1_record["sha256"]:
        raise RuntimeError("Task09 measured B1 module hash mismatch")
    b1 = _audit_binary(
        name="b1_cutlass_measured",
        artifact=b1_module,
        output_dir=output_dir,
        cuobjdump=cuobjdump,
        nvdisasm=nvdisasm,
        extract=True,
    )
    source_path = Path(
        b1_record["build"]["source"]
    ).resolve(strict=True)
    source_text = source_path.read_text()
    source_contract = {
        "artifact": _artifact(source_path),
        "matches_build_manifest": (
            _sha256(source_path)
            == b1_record["build"]["source_sha256"]
        ),
        "packed_uint32_direct_loads": (
            "uint32_t const* packed_sfa" in source_text
            and "uint32_t const* packed_sfb" in source_text
            and "packed_shift" in source_text
        ),
        "no_scale_workspace": "workspace_size == 0" in source_text,
        "direct_bf16_output": (
            "using ElementD = cutlass::bfloat16_t;" in source_text
            and (
                "reinterpret_cast<typename Config::ElementD*>("
                "out.data_ptr())"
            )
            in source_text
        ),
        "cluster_2x1x1": (
            "ClusterShape = cute::Shape<cute::_2, cute::_1, cute::_1>"
            in source_text
        ),
        "logical_shape_exact": all(
            marker in source_text
            for marker in (
                "constexpr int kLogicalM = 6144;",
                "constexpr int kLogicalN = 4096;",
                "constexpr int kLogicalK = 2048;",
            )
        ),
    }
    graph_geometry = {
        name: {
            "passed": record["passed"],
            "kernel_node_count": record["kernel_node_count"],
            "clusters": record["clusters"],
            "nodes": record["graph"]["nodes"],
            "forbidden_nodes": record["graph"]["forbidden_nodes"],
        }
        for name, record in documents["correctness"][
            "leaf_graph_liveness"
        ].items()
    }
    graph_passed = (
        graph_geometry["stock"]["passed"]
        and graph_geometry["stock"]["kernel_node_count"] == 1
        and graph_geometry["b1_128"]["passed"]
        and graph_geometry["b1_128"]["kernel_node_count"] == 1
        and graph_geometry["b1_128"]["clusters"] == [[2, 1, 1]]
        and graph_geometry["b1_256"]["passed"]
        and graph_geometry["b1_256"]["kernel_node_count"] == 1
        and graph_geometry["b1_256"]["clusters"] == [[2, 1, 1]]
    )
    b1_counts = b1["counts"]
    b1_passed = (
        b1_counts["ptx_tcgen05_mma_cta_group_2"] > 0
        and b1_counts["ptx_tcgen05_alloc_cta_group_2"] > 0
        and b1_counts["sass_utcqmma_2cta"] > 0
        and b1_counts["elf_tcgen05_2cta_attribute"] > 0
        and b1_counts["elf_two_sm_tmem_attribute"] > 0
        and b1_counts["ptx_tma_markers"] > 0
        and b1_counts["ptx_mbarrier_markers"] > 0
        and b1_counts["ptx_clc_markers"] > 0
        and b1_counts["sass_mbarrier_markers"] > 0
        and b1_counts["sass_clc_markers"] > 0
        and b1_counts["elf_clc_attribute"] > 0
        and b1_counts["resource_stack_zero"] >= 2
        and b1_counts["resource_local_zero"] >= 2
        and b1_counts["sass_local_load_or_store"] == 0
        and all(
            value is True
            for key, value in source_contract.items()
            if key != "artifact"
        )
        and graph_passed
    )
    stock_passed = all(
        record["counts"]["sass_utcqmma_2cta"] > 0
        and record["counts"]["resource_stack_zero"] > 0
        and record["counts"]["resource_local_zero"] > 0
        and record["counts"]["sass_local_load_or_store"] == 0
        for record in stock_binaries.values()
    ) and all(
        record["counts"]["tcgen05_mma_cta_group_2"] > 0
        and record["counts"]["tma_markers"] > 0
        and record["counts"]["mbarrier_markers"] > 0
        for record in stock_ptx_by_source.values()
    )
    document = {
        "schema": "task09_binary_audit_v1",
        "passed": b1_passed and stock_passed,
        "stock_passed": stock_passed,
        "b1_passed": b1_passed,
        "stock_measured_binaries": stock_binaries,
        "stock_exact_instantiation_ptx_by_source_sha256": (
            stock_ptx_by_source
        ),
        "b1_measured_module": b1,
        "b1_source_contract": source_contract,
        "graph_geometry": graph_geometry,
        "graph_geometry_passed": graph_passed,
        "compiler_intent_and_execution_policy": {
            "ptx": "compiler intent only",
            "sass": "executed truth from each measured cubin/module",
            "promotion": (
                "paired containing-region latency, not instruction presence"
            ),
        },
        "tools": {
            "cuobjdump": _capture(
                [cuobjdump, "--version"],
                output_dir / "cuobjdump_version.txt",
                cwd=output_dir,
            ).strip(),
            "nvdisasm": _capture(
                [nvdisasm, "--version"],
                output_dir / "nvdisasm_version.txt",
                cwd=output_dir,
            ).strip(),
            "nvcc": _capture(
                [nvcc, "--version"],
                output_dir / "nvcc_version.txt",
                cwd=output_dir,
            ).strip(),
        },
    }
    manifest = output_dir / "binary_audit.json"
    manifest.write_text(
        json.dumps(document, indent=2, sort_keys=True) + "\n"
    )
    print(
        json.dumps(
            {
                "passed": document["passed"],
                "stock_passed": stock_passed,
                "b1_passed": b1_passed,
                "b1_counts": b1_counts,
                "graph_geometry_passed": graph_passed,
                "stock_cubins": {
                    name: record["artifact"]["sha256"]
                    for name, record in stock_binaries.items()
                },
                "output": str(manifest),
            },
            sort_keys=True,
        )
    )
    return 0 if document["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
