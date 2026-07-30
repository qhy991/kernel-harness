"""Build the GLM-5.2 dsa_prefill_attn (flashmla_kv) hotspot extensions.

Runs CPU-only: TORCH_CUDA_ARCH_LIST is pinned so torch.utils.cpp_extension never
initializes CUDA to probe the device. Keeping the build off the GPU lease means a
lease is spent on measurement, not on nvcc.

    python3 serving_native/build_dsa_prefill_attn.py --variant identity
    python3 serving_native/build_dsa_prefill_attn.py --variant all

Each variant is a separate torch extension whose global kernel symbol carries the
plan's infini_kernel prefix, so nsys/NCU can tell the arms apart in one process.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

# Pin the arch before importing torch's extension machinery so the build never
# needs a visible device.
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "10.0a")

DEFAULT_SOURCE = Path(
    "/home/qinhaiyan/glm52-hotspot-goal-runs/worktrees/dsa-prefill-attn/flashmla"
)

VARIANT_SOURCES = {
    "identity": "dsa_prefill_identity.cu",
    "p1_consumer_scale": "dsa_prefill_p1_consumer_scale.cu",
    "b3_b5_native_exact": "dsa_prefill_b3_b5_native_exact.cu",
}

# Headers whose bytes change the generated binary. They are hashed into the
# module name so a stale .so can never be silently reused after a source edit.
HASH_EXTRA = (
    "csrc/glm52_hotspot/prefill_api.cpp",
    "csrc/sm100/decode/head64/config.h",
    "csrc/sm100/decode/head64/kernel.cuh",
    "csrc/sm100/decode/head64/kernel.h",
    "csrc/params.h",
    "csrc/smxx/decode/combine/combine.h",
    "csrc/smxx/decode/combine/combine.cu",
)


def source_root() -> Path:
    return Path(
        os.environ.get("GLM52_DSA_PREFILL_SOURCE", str(DEFAULT_SOURCE))
    ).resolve()


def build_id(root: Path, variant: str) -> str:
    digest = hashlib.sha256()
    paths = [f"csrc/glm52_hotspot/{VARIANT_SOURCES[variant]}", *HASH_EXTRA]
    for rel in paths:
        path = root / rel
        if not path.is_file():
            raise SystemExit(f"missing build input: {path}")
        digest.update(rel.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def module_name(root: Path, variant: str) -> str:
    return f"infini_kernel_glm52_dsa_prefill_attn_{variant}_{build_id(root, variant)[:16]}"


def include_dirs(root: Path) -> list[str]:
    return [
        str(root / "csrc"),
        str(root / "csrc/kerutils/include"),
        str(root / "csrc/sm90"),
        str(root / "csrc/cutlass/include"),
        str(root / "csrc/cutlass/tools/util/include"),
        "/usr/local/cuda/targets/x86_64-linux/include/cccl",
    ]


def build_module(variant: str, verbose: bool = False):
    """Build (or reuse) the extension and return (module, provenance)."""
    module, info = _build(variant, verbose)
    return module, info


def build(variant: str, verbose: bool) -> dict[str, object]:
    return _build(variant, verbose)[1]


def _build(variant: str, verbose: bool):
    from torch.utils.cpp_extension import load

    root = source_root()
    name = module_name(root, variant)
    sources = [
        str(root / "csrc/glm52_hotspot/prefill_api.cpp"),
        str(root / "csrc/glm52_hotspot" / VARIANT_SOURCES[variant]),
        str(root / "csrc/smxx/decode/combine/combine.cu"),
    ]
    module = load(
        name=name,
        sources=sources,
        extra_include_paths=include_dirs(root),
        # Flags are copied verbatim from the accepted decode provider
        # (flashmla_sparse_decode_provider.py) so a prefill number is comparable
        # to the recorded decode numbers instead of to a different toolchain.
        extra_cflags=[
            "-O3",
            "-std=c++20",
            "-DNDEBUG",
            "-Wno-deprecated-declarations",
        ],
        extra_cuda_cflags=[
            "-O3",
            "-std=c++20",
            "-DNDEBUG",
            "-D_USE_MATH_DEFINES",
            "-Wno-deprecated-declarations",
            "-U__CUDA_NO_HALF_OPERATORS__",
            "-U__CUDA_NO_HALF_CONVERSIONS__",
            "-U__CUDA_NO_HALF2_OPERATORS__",
            "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
            "--expt-relaxed-constexpr",
            "--expt-extended-lambda",
            "--use_fast_math",
            (
                "--ptxas-options=-v,--register-usage-level=10,"
                "--warn-on-spills,--warn-on-local-memory-usage,"
                "--warn-on-double-precision-use"
            ),
            "-lineinfo",
            "--source-in-ptx",
            "-gencode",
            "arch=compute_100f,code=sm_100f",
            "--threads",
            os.environ.get("NVCC_THREADS", "2"),
        ],
        with_cuda=True,
        verbose=verbose,
    )
    built = Path(module.__file__)
    return module, {
        "variant": variant,
        "module_name": name,
        "so_path": str(built),
        "so_sha256": hashlib.sha256(built.read_bytes()).hexdigest(),
        "build_id": build_id(root, variant),
        "source_root": str(root),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--variant", default="all", choices=[*VARIANT_SOURCES, "all"]
    )
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--output", default="")
    args = parser.parse_args()

    root = source_root()
    wanted = list(VARIANT_SOURCES) if args.variant == "all" else [args.variant]
    wanted = [v for v in wanted if (root / "csrc/glm52_hotspot" / VARIANT_SOURCES[v]).is_file()]
    if not wanted:
        raise SystemExit("no buildable variant found")

    results = [build(variant, args.verbose) for variant in wanted]
    payload = {"built": results}
    text = json.dumps(payload, indent=2)
    if args.output:
        Path(args.output).write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
