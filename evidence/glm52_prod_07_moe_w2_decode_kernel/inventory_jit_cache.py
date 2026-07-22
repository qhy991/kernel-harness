#!/usr/bin/env python3
"""Map each DeepGEMM JIT artifact to its generated template configuration."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
TARGET_PREFIX = "kernel.sm100_fp8_fp4_gemm_1d1d."
TEMPLATE_FIELDS = (
    "major_a",
    "major_b",
    "gran_k_a",
    "gran_k_b",
    "k_alignment",
    "shape_m",
    "shape_n",
    "shape_k",
    "block_m",
    "block_n",
    "block_k",
    "num_groups",
    "swizzle_a",
    "swizzle_b",
    "swizzle_cd",
    "stages",
    "non_epilogue_threads",
    "epilogue_threads",
    "num_multicast",
    "multicast_on_a",
    "num_sms",
    "swap_ab",
    "ensure_zero_padding",
    "gemm_type",
    "with_accumulation",
    "a_dtype",
    "b_dtype",
    "cd_dtype",
    "epilogue",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_template(path: Path) -> dict[str, str]:
    text = path.read_text()
    match = re.search(
        r"sm100_fp8_fp4_gemm_1d1d_impl<(?P<args>.*?)>\s*\);",
        text,
        flags=re.DOTALL,
    )
    if match is None:
        raise RuntimeError(f"template instantiation missing: {path}")
    values = [value.strip() for value in match.group("args").split(",")]
    if len(values) != len(TEMPLATE_FIELDS):
        raise RuntimeError(
            f"unexpected template arity in {path}: {len(values)} != {len(TEMPLATE_FIELDS)}"
        )
    return dict(zip(TEMPLATE_FIELDS, values))


def inventory(run_dir: Path) -> dict:
    cache_root = run_dir / "cache/cache"
    if not cache_root.is_dir():
        raise FileNotFoundError(f"JIT cache missing: {cache_root}")
    kernels = []
    for kernel_dir in sorted(cache_root.glob(f"{TARGET_PREFIX}*")):
        source = kernel_dir / "kernel.cu"
        if not source.is_file():
            raise FileNotFoundError(f"generated source missing: {source}")
        artifacts = {}
        for artifact in sorted(kernel_dir.iterdir()):
            if artifact.is_file():
                artifacts[artifact.name] = {
                    "bytes": artifact.stat().st_size,
                    "sha256": sha256(artifact),
                }
        config = parse_template(source)
        kernels.append(
            {
                "cache_key": kernel_dir.name.removeprefix(TARGET_PREFIX),
                "directory": str(kernel_dir.relative_to(ROOT)),
                "config": config,
                "artifacts": artifacts,
            }
        )
    if not kernels:
        raise RuntimeError(f"no target DeepGEMM kernels in {cache_root}")
    return {
        "schema_version": 1,
        "run_dir": str(run_dir.relative_to(ROOT)),
        "kernels": kernels,
    }


def write_outputs(run_dir: Path, payload: dict) -> None:
    analysis = run_dir / "analysis"
    analysis.mkdir(parents=True, exist_ok=True)
    (analysis / "jit_inventory.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n"
    )
    lines = [
        "# DeepGEMM JIT inventory",
        "",
        "| Cache key | GEMM type | BM | BN | BK | Stages | SMs | Cubin SHA256 | PTX | SASS |",
        "|---|---|---:|---:|---:|---:|---:|---|---|---|",
    ]
    for kernel in payload["kernels"]:
        config = kernel["config"]
        artifacts = kernel["artifacts"]
        cubin = artifacts.get("kernel.cubin", {}).get("sha256", "missing")
        lines.append(
            "| {cache_key} | {gemm_type} | {block_m} | {block_n} | {block_k} | "
            "{stages} | {num_sms} | {cubin} | {ptx} | {sass} |".format(
                cache_key=kernel["cache_key"],
                cubin=cubin,
                ptx="yes" if "kernel.ptx" in artifacts else "no",
                sass="yes" if "kernel.sass" in artifacts else "no",
                **config,
            )
        )
    (analysis / "jit_inventory.md").write_text("\n".join(lines) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dirs", nargs="+", type=Path)
    args = parser.parse_args()
    for raw in args.run_dirs:
        run_dir = raw.resolve()
        if ROOT not in run_dir.parents:
            raise RuntimeError(f"run directory outside isolated worktree: {run_dir}")
        payload = inventory(run_dir)
        write_outputs(run_dir, payload)
        print(f"{run_dir}: {len(payload['kernels'])} target kernels")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
