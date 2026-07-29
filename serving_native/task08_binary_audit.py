#!/usr/bin/env python3
"""Retain PTX, final SASS, resources, and two-SM topology for Task 08."""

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


def _audit_one(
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
        ("ptx", "--dump-ptx"),
        ("sass", "--dump-sass"),
        ("resources", "--dump-resource-usage"),
    ):
        path = target / f"{label}.txt"
        outputs[label] = _capture(
            [cuobjdump, option, str(artifact)],
            path,
            cwd=target,
        )

    extracted = []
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
        for index, cubin in enumerate(sorted(extract_dir.glob("*.cubin"))):
            disassembly = target / f"nvdisasm_{index:02d}.txt"
            outputs[f"nvdisasm_{index:02d}"] = _capture(
                [nvdisasm, str(cubin)],
                disassembly,
                cwd=target,
            )
            extracted.append(
                {
                    "path": str(cubin),
                    "sha256": _sha256(cubin),
                    "size_bytes": cubin.stat().st_size,
                    "nvdisasm": str(disassembly),
                }
            )
    else:
        outputs["nvdisasm_00"] = _capture(
            [nvdisasm, str(artifact)],
            target / "nvdisasm_00.txt",
            cwd=target,
        )

    ptx = outputs["ptx"]
    sass = outputs["sass"] + "\n" + "\n".join(
        text for key, text in outputs.items() if key.startswith("nvdisasm_")
    )
    elf = outputs["elf"]
    resources = outputs["resources"]
    return {
        "artifact": {
            "path": str(artifact),
            "sha256": _sha256(artifact),
            "size_bytes": artifact.stat().st_size,
        },
        "extracted": extracted,
        "counts": {
            "ptx_tcgen05_mma_cta_group_2": _count(
                ptx,
                r"tcgen05\.mma[^\s;]*cta_group::2",
            ),
            "sass_utcqmma_2cta": _count(sass, r"UTCQMMA\.2CTA"),
            "ptx_tcgen05_alloc_cta_group_2": _count(
                ptx,
                r"tcgen05\.alloc\.cta_group::2",
            ),
            "elf_tcgen05_2cta_attribute": _count(
                elf,
                r"EIATTR_TCGEN05_2CTA_USED",
            ),
            "elf_two_sm_tmem_attribute": _count(
                elf,
                r"TMEM_CTA2|ENTRY_FRAGMENT_TMEM_CTA2",
            ),
            "sass_tma_markers": _count(sass, r"\bUTMA[A-Z0-9_.]*"),
            "sass_mbarrier_markers": _count(
                sass,
                r"\bUMBAR[A-Z0-9_.]*|\bMBARRIER",
            ),
            "sass_clc_markers": _count(sass, r"\bUCL[A-Z0-9_.]*|\bCLC"),
            "ptx_tma_markers": _count(ptx, r"\bcp\.async\.bulk\.tensor"),
            "ptx_mbarrier_markers": _count(ptx, r"\bmbarrier\."),
            "ptx_clc_markers": _count(
                ptx,
                r"\bclusterlaunchcontrol\.",
            ),
            "elf_clc_attribute": _count(
                elf,
                r"EIATTR_CLUSTER_LAUNCH_CONTROL_USED",
            ),
            "elf_mbarrier_attribute": _count(
                elf,
                r"EIATTR_MBARRIER_INSTR_OFFSETS",
            ),
            "resource_stack_zero": _count(resources, r"STACK:0"),
            "resource_local_zero": _count(resources, r"LOCAL:0"),
        },
        "output_dir": str(target),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--b1-module", type=Path, required=True)
    parser.add_argument("--b2-cubin", type=Path, required=True)
    parser.add_argument("--b2-source", type=Path, required=True)
    parser.add_argument("--b2-package", type=Path, required=True)
    parser.add_argument("--b1-correctness", type=Path, required=True)
    parser.add_argument("--b2-correctness", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--cuda-bin",
        type=Path,
        default=Path("/usr/local/cuda/bin"),
    )
    args = parser.parse_args()

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    cuobjdump = str((args.cuda_bin / "cuobjdump").resolve(strict=True))
    nvdisasm = str((args.cuda_bin / "nvdisasm").resolve(strict=True))
    nvcc = str((args.cuda_bin / "nvcc").resolve(strict=True))
    b1 = _audit_one(
        name="b1_cutlass",
        artifact=args.b1_module.resolve(strict=True),
        output_dir=output_dir,
        cuobjdump=cuobjdump,
        nvdisasm=nvdisasm,
        extract=True,
    )
    b2 = _audit_one(
        name="b2_gated_dual",
        artifact=args.b2_cubin.resolve(strict=True),
        output_dir=output_dir,
        cuobjdump=cuobjdump,
        nvdisasm=nvdisasm,
        extract=False,
    )

    b2_ptx = output_dir / "b2_gated_dual/exact_instantiation.ptx"
    b2_ptx_compile = [
        nvcc,
        "-std=c++17",
        "-O3",
        "-arch=sm_100a",
        "--expt-relaxed-constexpr",
        "--expt-extended-lambda",
        "--ptx",
        "-I",
        str(args.b2_package.resolve(strict=True) / "include"),
        str(args.b2_source.resolve(strict=True)),
        "-o",
        str(b2_ptx),
    ]
    compile_log = _run(b2_ptx_compile, cwd=b2_ptx.parent)
    (b2_ptx.parent / "ptx_compile.txt").write_text(
        " ".join(b2_ptx_compile) + "\n" + compile_log
    )
    b2_ptx_text = b2_ptx.read_text()
    b2["exact_instantiation_ptx"] = {
        "path": str(b2_ptx),
        "sha256": _sha256(b2_ptx),
        "size_bytes": b2_ptx.stat().st_size,
        "tcgen05_mma_cta_group_2": _count(
            b2_ptx_text,
            r"tcgen05\.mma[^\s;]*cta_group::2",
        ),
        "tcgen05_alloc_cta_group_2": _count(
            b2_ptx_text,
            r"tcgen05\.alloc\.cta_group::2",
        ),
        "tma_markers": _count(b2_ptx_text, r"\bcp\.async\.bulk\.tensor"),
        "mbarrier_markers": _count(b2_ptx_text, r"\bmbarrier\."),
    }

    b1_correctness = json.loads(
        args.b1_correctness.resolve(strict=True).read_text()
    )
    b2_correctness = json.loads(
        args.b2_correctness.resolve(strict=True).read_text()
    )
    geometry = {
        "b1_passed": b1_correctness.get("passed"),
        "b1_clusters": {
            key: value.get("clusters")
            for key, value in b1_correctness.get("variants", {}).items()
        },
        "b1_single_kernel_each": all(
            value.get("kernel_node_count") == 1
            for value in b1_correctness.get("variants", {}).values()
        ),
        "b2_passed": b2_correctness.get("passed"),
        "b2_clusters": b2_correctness.get("clusters"),
        "b2_single_kernel": (
            b2_correctness.get("candidate_graph_kernel_count") == 1
        ),
        "b2_no_bf16_n4096_intermediate": b2_correctness.get(
            "no_bf16_n4096_candidate_argument_or_intermediate"
        ),
    }
    b1_passed = (
        b1["counts"]["ptx_tcgen05_mma_cta_group_2"] > 0
        and b1["counts"]["sass_utcqmma_2cta"] > 0
        and b1["counts"]["elf_tcgen05_2cta_attribute"] > 0
        and b1["counts"]["elf_two_sm_tmem_attribute"] > 0
        and b1["counts"]["ptx_tma_markers"] > 0
        and b1["counts"]["ptx_mbarrier_markers"] > 0
        and b1["counts"]["ptx_clc_markers"] > 0
        and b1["counts"]["elf_clc_attribute"] > 0
        and geometry["b1_passed"] is True
        and geometry["b1_single_kernel_each"]
    )
    b2_passed = (
        b2["exact_instantiation_ptx"]["tcgen05_mma_cta_group_2"] > 0
        and b2["counts"]["sass_utcqmma_2cta"] > 0
        and b2["counts"]["elf_tcgen05_2cta_attribute"] > 0
        and b2["counts"]["elf_two_sm_tmem_attribute"] > 0
        and b2["exact_instantiation_ptx"]["tma_markers"] > 0
        and b2["exact_instantiation_ptx"]["mbarrier_markers"] > 0
        and geometry["b2_passed"] is True
        and geometry["b2_single_kernel"]
        and geometry["b2_no_bf16_n4096_intermediate"] is True
    )
    document = {
        "schema": "task08_binary_audit_v1",
        "passed": b1_passed and b2_passed,
        "b1_passed": b1_passed,
        "b2_passed": b2_passed,
        "b1": b1,
        "b2": b2,
        "geometry": geometry,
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
    manifest.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "passed": document["passed"],
                "b1_passed": b1_passed,
                "b2_passed": b2_passed,
                "b1_counts": b1["counts"],
                "b2_counts": b2["counts"],
                "b2_ptx": b2["exact_instantiation_ptx"],
                "geometry": geometry,
            },
            sort_keys=True,
        )
    )
    return 0 if document["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
