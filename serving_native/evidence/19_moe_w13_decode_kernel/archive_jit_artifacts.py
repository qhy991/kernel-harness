#!/usr/bin/env python3
"""Archive and summarize the exact clean W13 JIT kernels.

This is CPU-only post-processing. It copies the generated CUDA source and
compresses PTX/SASS into the evidence tree, retaining hashes for the cubin and
every archived file without committing an executable binary.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import shutil
from collections import Counter
from pathlib import Path


EVIDENCE_DIR = Path(__file__).resolve().parent
HARNESS_ROOT = EVIDENCE_DIR.parents[2]
SGLANG_ROOT = Path(
    "/home/qinhaiyan/glm52-goal-runs/19-moe_w13_decode_kernel/sglang"
)
SHARED_MANIFEST = (
    SGLANG_ROOT / "third_party" / "deepgemm_glm52" / "manifest.json"
)
STOCK_CACHE = EVIDENCE_DIR / "overlay_stock_jit_cache" / "cache"
ARCHIVE_ROOT = EVIDENCE_DIR / "raw" / "jit_artifacts"

TARGET_RE = re.compile(
    r"Major::K,\s*cute::UMMA::Major::K,\s*128,\s*128,\s*128,"
    r"\s*0,\s*4096,\s*6144,\s*(?P<block_m>\d+),\s*128,\s*128,",
    re.MULTILINE,
)
OPCODE_RE = re.compile(
    r"\s*/\*[0-9a-f]+\*/\s+(?:@!?[A-Z0-9]+\s+)?([A-Z][A-Z0-9_.]*)"
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _kernel_dirs(cache: Path) -> list[Path]:
    found = []
    for source in sorted(
        cache.glob("kernel.sm100_m_grouped_fp8_fp4_gemm_masked_1d1d.*/kernel.cu")
    ):
        text = source.read_text(errors="replace")
        if (
            "cutlass::float_e4m3_t, cutlass::float_e4m3_t" in text
            and TARGET_RE.search(text)
        ):
            found.append(source.parent)
    return found


def _opcode_counts(path: Path) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for line in path.read_text(errors="replace").splitlines():
        match = OPCODE_RE.match(line)
        if match:
            counts[match.group(1)] += 1
    return dict(sorted(counts.items()))


def _archive_one(kind: str, kernel_dir: Path) -> dict:
    source = kernel_dir / "kernel.cu"
    source_text = source.read_text(errors="replace")
    match = TARGET_RE.search(source_text)
    if match is None:
        raise RuntimeError(f"cannot parse W13 template from {source}")

    digest = kernel_dir.name.rsplit(".", 1)[-1]
    destination = ARCHIVE_ROOT / kind / digest
    destination.mkdir(parents=True, exist_ok=True)

    artifacts: dict[str, dict[str, int | str]] = {}
    for name in ("kernel.cu", "kernel.ptx", "kernel.sass", "kernel.cubin"):
        path = kernel_dir / name
        if not path.is_file():
            raise FileNotFoundError(f"missing JIT artifact: {path}")
        facts: dict[str, int | str] = {
            "sha256": _sha256(path),
            "bytes": path.stat().st_size,
        }
        artifacts[name] = facts
        if name == "kernel.cu":
            shutil.copyfile(path, destination / name)
        elif name in ("kernel.ptx", "kernel.sass"):
            with path.open("rb") as source_handle:
                with gzip.GzipFile(
                    filename=str(destination / f"{name}.gz"),
                    mode="wb",
                    compresslevel=9,
                    mtime=0,
                ) as destination_handle:
                    shutil.copyfileobj(source_handle, destination_handle)

    sass = kernel_dir / "kernel.sass"
    counts = _opcode_counts(sass)
    return {
        "kind": kind,
        "jit_key": digest,
        "block_m": int(match.group("block_m")),
        "source_dir": str(kernel_dir),
        "artifacts": artifacts,
        "sass": {
            "instruction_count": sum(counts.values()),
            "opcode_counts": counts,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=EVIDENCE_DIR / "raw" / "jit_artifacts.json",
    )
    args = parser.parse_args()

    manifest = json.loads(SHARED_MANIFEST.read_text())
    overlay_cache = Path(manifest["jit_cache_dir"]) / "cache"
    roots = {"stock": STOCK_CACHE, "overlay": overlay_cache}
    records = []
    for kind, root in roots.items():
        kernels = _kernel_dirs(root)
        if not kernels:
            raise FileNotFoundError(f"no packed-FP8 W13 kernels found in {root}")
        records.extend(_archive_one(kind, kernel) for kernel in kernels)

    block_m = {
        kind: sorted({record["block_m"] for record in records if record["kind"] == kind})
        for kind in roots
    }
    if block_m != {"stock": [128], "overlay": [32]}:
        raise RuntimeError(f"unexpected block-M evidence: {block_m}")

    compile_log = EVIDENCE_DIR / "raw" / "fp8_clean_overlay_semantics.log"
    if not compile_log.is_file():
        raise FileNotFoundError(compile_log)
    ptxas_lines = [
        line
        for line in compile_log.read_text(errors="replace").splitlines()
        if "Running NVCC command:" in line
        or "ptxas info" in line
        or "ptxas warning" in line
    ]
    ptxas_excerpt = ARCHIVE_ROOT / "ptxas_resources.txt"
    ptxas_excerpt.parent.mkdir(parents=True, exist_ok=True)
    ptxas_excerpt.write_text("\n".join(ptxas_lines) + "\n")

    payload = {
        "schema_version": 1,
        "scope": "clean packed-FP8 W13 JIT artifacts",
        "stock_cache": str(STOCK_CACHE),
        "overlay_cache": str(overlay_cache),
        "block_m": block_m,
        "ptxas": {
            "compile_log": str(compile_log),
            "compile_log_sha256": _sha256(compile_log),
            "excerpt": str(ptxas_excerpt),
            "excerpt_sha256": _sha256(ptxas_excerpt),
        },
        "records": records,
    }
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
