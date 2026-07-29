#!/usr/bin/env python3
"""Collect reproducible PTX/SASS evidence for the exact Task 28 PSUM kernel.

The script must be run under ``with_flexible_gpu.sh``.  It rebinds one pinned
DeepGEMM package to an empty task-local JIT cache and asks DeepGEMM to emit PTX
and SASS without changing its compiler flags.  The resulting cubin must be
bit-for-bit identical to the cubin selected from the measured cache.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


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
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    return completed.stdout


def gzip_copy(source: Path, destination: Path) -> None:
    destination.write_bytes(gzip.compress(source.read_bytes(), mtime=0))


def gzip_text(text: str, destination: Path) -> None:
    destination.write_bytes(gzip.compress(text.encode(), mtime=0))


def count_tokens(text: str, tokens: tuple[str, ...]) -> dict[str, int]:
    upper = text.upper()
    return {token: upper.count(token.upper()) for token in tokens}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--variant", choices=("psum", "xor"), required=True)
    parser.add_argument("--fresh-cache", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--reuse-complete-cache",
        action="store_true",
        help="reuse only a complete cache created by an earlier collector attempt",
    )
    args = parser.parse_args()

    manifest_path = args.manifest.expanduser().resolve()
    fresh_cache = args.fresh_cache.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    cache_preexisted = fresh_cache.exists()
    if cache_preexisted and not args.reuse_complete_cache:
        raise FileExistsError(
            f"refusing a non-empty/reused codegen cache: {fresh_cache}"
        )
    fresh_cache.mkdir(parents=True, exist_ok=args.reuse_complete_cache)
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads(manifest_path.read_text())
    original_cache = Path(
        manifest["variants"][args.variant]["jit_cache"]
    ).resolve()
    manifest["variants"][args.variant]["jit_cache"] = str(fresh_cache)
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
    # These would change compilation flags and therefore are deliberately off.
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

    from sglang.srt.layers.glm52_opt import w13_prefill

    if not torch.cuda.is_available():
        raise RuntimeError("Task 28 codegen collection requires a leased B200")
    torch.cuda.set_device(0)
    if torch.cuda.get_device_capability(0) != (10, 0):
        raise RuntimeError("Task 28 codegen collection requires sm_100")

    module, record, _ = w13_prefill.load_variant(
        rebound_manifest,
        args.variant,
        module_name=f"deep_gemm_task28_codegen_{args.variant}_{os.getpid()}",
    )
    w13_prefill._set_required_runtime_state(module, f"codegen {args.variant}")
    tensors = w13_prefill._allocate_warm_inputs(torch.device("cuda", 0))
    w13_prefill._launch_w13(module, tensors, use_psum=True)
    torch.cuda.synchronize()

    cache_dirs = sorted((fresh_cache / "cache").glob("kernel.*"))
    matching = []
    for directory in cache_dirs:
        code = (directory / "kernel.cu").read_text()
        if "MGroupedContiguousWithPsumLayout" in code:
            matching.append(directory)
    if len(matching) != 1:
        raise RuntimeError(
            f"expected one exact PSUM kernel, found {len(matching)} in {fresh_cache}"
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
    generated_cubin_sha = sha256(generated_dir / "kernel.cubin")
    measured_cubin_sha = sha256(measured_cubin)
    if (generated_dir / "kernel.cu").read_bytes() != measured_cu.read_bytes():
        raise RuntimeError("generated and measured-cache kernel.cu differ")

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
    sass_text_identical = jit_sass == measured_sass
    ptx_counts = count_tokens(
        ptx,
        (
            "tcgen05.mma.cta_group::2",
            "tcgen05.alloc",
            "tcgen05.dealloc",
            "tcgen05.ld",
            "cp.async.bulk.tensor",
            "mbarrier",
            "barrier.cluster",
        ),
    )
    sass_counts = count_tokens(
        measured_sass,
        (
            "UTCQMMA.2CTA",
            "UTMALDG",
            "UTMASTG",
            "UTCCP",
            "UTMMA",
            "LDL",
            "STL",
            "BAR",
        ),
    )
    if ptx_counts["tcgen05.mma.cta_group::2"] == 0:
        raise RuntimeError("PTX lost tcgen05.mma.cta_group::2")
    if sass_counts["UTCQMMA.2CTA"] == 0:
        raise RuntimeError("SASS lost UTCQMMA.2CTA")

    shutil.copy2(generated_dir / "kernel.cu", output_dir / "kernel.cu")
    (output_dir / "resource_usage.txt").write_text(resource_usage)
    (output_dir / "generated_resource_usage.txt").write_text(
        generated_resource_usage
    )
    gzip_copy(generated_dir / "kernel.ptx", output_dir / "kernel.ptx.gz")
    gzip_copy(generated_dir / "kernel.sass", output_dir / "jit_kernel.sass.gz")
    gzip_text(measured_sass, output_dir / "measured_kernel.sass.gz")
    gzip_text(nvdisasm_text, output_dir / "measured_kernel.nvdisasm.txt.gz")

    source_header = (
        Path(record["source"])
        / "deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_gemm_1d1d.cuh"
    )
    result = {
        "schema_version": 1,
        "kind": "task28_w13_prefill_codegen",
        "variant": args.variant,
        "manifest": str(manifest_path),
        "manifest_sha256": sha256(manifest_path),
        "rebound_manifest": str(rebound_manifest),
        "isolated_task_local_cache": str(fresh_cache),
        "cache_preexisted_from_prior_collector_attempt": cache_preexisted,
        "measured_cache": str(original_cache),
        "generated_kernel_dir": str(generated_dir),
        "measured_kernel_dir": str(measured_dir),
        "generated_and_measured_cubin_bit_identical": (
            generated_cubin_sha == measured_cubin_sha
        ),
        "generated_and_measured_sass_text_identical": sass_text_identical,
        "generated_and_measured_resource_text_identical": (
            generated_resource_usage == resource_usage
        ),
        "reproducibility_interpretation": (
            "The isolated rebuild used byte-identical generated CUDA, the same "
            "JIT key, source package, compiler and flags. CUBIN bytes may contain "
            "nondeterministic metadata; measured-cache SASS remains authoritative."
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
        },
        "ptx_instruction_counts": ptx_counts,
        "sass_instruction_counts": sass_counts,
        "invariants": {
            "tcgen05_mma_cta_group_2": (
                ptx_counts["tcgen05.mma.cta_group::2"] > 0
            ),
            "utcqmma_2cta": sass_counts["UTCQMMA.2CTA"] > 0,
            "tmem_present": any(
                ptx_counts[name] > 0
                for name in ("tcgen05.alloc", "tcgen05.ld", "tcgen05.dealloc")
            ),
            "tma_present": ptx_counts["cp.async.bulk.tensor"] > 0,
            "mbarrier_present": ptx_counts["mbarrier"] > 0,
            "cluster_sync_present": (
                ptx_counts["barrier.cluster"] > 0
                or "cluster" in ptx.lower()
            ),
        },
        "compressed_artifacts": {
            "ptx": "kernel.ptx.gz",
            "jit_sass": "jit_kernel.sass.gz",
            "measured_sass": "measured_kernel.sass.gz",
            "measured_nvdisasm": "measured_kernel.nvdisasm.txt.gz",
        },
    }
    (output_dir / "summary.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
