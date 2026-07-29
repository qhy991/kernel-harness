"""Build isolated Task 02 DeepGEMM source-control and A3 modules.

The source tree is copied into a content-addressed task-local directory.  The
control copy is byte-for-byte identical to the pinned source.  The A3 copy
changes only the exact Task 02 launch-SM decision.  Both host modules are
linked with ``-Bsymbolic`` so their C++ static state cannot interpose on the
stock DeepGEMM module already loaded in the same process.

JIT compilation is forced once during module materialization while
``DG_JIT_CACHE_DIR`` points at the module-private cache.  The environment is
restored before returning and all later candidate calls reuse the already
constructed private compiler and compiled kernel.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import sysconfig
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

EXPECTED_SOURCE_TREE = {
    "schema_version": 1,
    "tree_sha256": (
        "95d6fd49729ced1cf3589a9888ccc51703991e23720433b551a6901022ab1457"
    ),
    "file_count": 98,
    "total_bytes": 1_285_107,
}
EXPECTED_CRITICAL_FILES = {
    "csrc/tvm_ffi_api.cpp": (
        "f962ddb5cbe5a19ad0087df37d6d8297fa930789e7e031cbcd26d3a651769a70"
    ),
    "csrc/jit/compiler.hpp": (
        "aec70f54bffc693a935ef9775ee9b40bc8857dcb8b464e6732f39a86e3292d62"
    ),
    "csrc/jit_kernels/heuristics/sm100.hpp": (
        "56da45c56d15a551165a11d8f73e357b7a84510120ee75b59d1d6434e3cbe2cf"
    ),
}

CONTROL = "control"
A3_LAUNCH128 = "a3_launch128"
VARIANTS = (CONTROL, A3_LAUNCH128)

_SOURCE_DIRS = ("csrc", "deep_gemm/include")
_PACKAGING_REVISION = "wheel-equivalent-cutlass-cute-fmt-includes-v1"
_A3_OLD = """\
        return {
            num_sms,
            layout.get_cluster_size(),
            256,
            32, 128, 128, 128
        };
"""
_A3_NEW = """\
        // Task 02 prefill source experiment: the selected 128x224x128,
        // cluster-2 layout has 384 work tiles.  NCU showed an imbalanced
        // 148-CTA persistent launch (88 CTAs execute a third tile).  Use 128
        // CTAs only for the exact production-packed compiled-N/K bucket so
        // every CTA owns exactly three tiles.  No PDL, tile, stage, cluster,
        // tensor-core, TMA, or packed-scale behavior changes.
        const bool task02_exact_launch128 =
            desc.gemm_type == GemmType::Normal and
            desc.kernel_type == KernelType::Kernel1D1D and
            desc.m == 4096 and desc.n == 2624 and desc.k == 6144 and
            desc.compiled_dims == "nk" and
            not layout.swap_ab and
            layout.block_m == 128 and layout.block_n == 224 and
            layout.block_k == 128 and
            layout.cluster_m == 2 and layout.cluster_n == 1;
        if (task02_exact_launch128)
            num_sms = 128;

        return {
            num_sms,
            layout.get_cluster_size(),
            256,
            32, 128, 128, 128
        };
"""

_LOADED: dict[str, tuple[Any, dict[str, Any]]] = {}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def source_tree_record(root: Path) -> dict[str, Any]:
    files: list[dict[str, Any]] = []
    for relative_root in _SOURCE_DIRS:
        for path in sorted((root / relative_root).rglob("*")):
            if not path.is_file():
                continue
            metadata = path.stat()
            files.append(
                {
                    "path": path.relative_to(root).as_posix(),
                    "mode": stat.S_IMODE(metadata.st_mode),
                    "size": metadata.st_size,
                    "sha256": _sha256(path),
                }
            )
    payload = {"schema_version": 1, "files": files}
    return {
        "schema_version": 1,
        "tree_sha256": hashlib.sha256(_canonical_json(payload)).hexdigest(),
        "file_count": len(files),
        "total_bytes": sum(item["size"] for item in files),
        "files": files,
    }


def _validate_source(source_root: Path) -> dict[str, Any]:
    record = source_tree_record(source_root)
    summary = {key: record[key] for key in EXPECTED_SOURCE_TREE}
    if summary != EXPECTED_SOURCE_TREE:
        raise RuntimeError(
            "Task02 pinned DeepGEMM source mismatch: "
            f"expected {EXPECTED_SOURCE_TREE}, found {summary}"
        )
    for relative, expected in EXPECTED_CRITICAL_FILES.items():
        actual = _sha256(source_root / relative)
        if actual != expected:
            raise RuntimeError(
                f"Task02 critical source mismatch for {relative}: "
                f"expected {expected}, found {actual}"
            )
    return record


def _source_root() -> Path:
    kernel_harness_root = Path(__file__).resolve().parents[2]
    sglang_root = Path(
        os.environ.get("SGLANG_ROOT", kernel_harness_root.parent / "sglang")
    ).resolve()
    return sglang_root / "third_party" / "DeepGEMM-GLM52"


def _cache_root() -> Path:
    explicit = os.environ.get("TASK02_PRIVATE_DEEPGEMM_ROOT")
    if explicit:
        return Path(explicit).resolve()
    stock_cache = os.environ.get("DG_JIT_CACHE_DIR")
    if not stock_cache:
        raise RuntimeError(
            "TASK02_PRIVATE_DEEPGEMM_ROOT or task-local DG_JIT_CACHE_DIR is required"
        )
    return Path(stock_cache).resolve().parent / "deepgemm_private"


def _variant_fingerprint(variant: str) -> str:
    if variant == CONTROL:
        patch = b"control:unmodified"
    elif variant == A3_LAUNCH128:
        patch = _A3_NEW.encode()
    else:
        raise ValueError(f"unknown Task02 private DeepGEMM variant {variant!r}")
    return hashlib.sha256(
        EXPECTED_SOURCE_TREE["tree_sha256"].encode()
        + b"\0"
        + _PACKAGING_REVISION.encode()
        + b"\0"
        + patch
    ).hexdigest()


def _materialize_source(
    variant: str,
    pinned_source: Path,
    cache_root: Path,
) -> tuple[Path, dict[str, Any]]:
    fingerprint = _variant_fingerprint(variant)
    root = cache_root / "sources" / f"{variant}-{fingerprint[:16]}"
    manifest_path = root / "task02_source_manifest.json"
    if root.exists():
        if not manifest_path.is_file():
            raise RuntimeError(f"unsealed Task02 source cache already exists: {root}")
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("variant_fingerprint") != fingerprint:
            raise RuntimeError(f"Task02 source-cache fingerprint drift: {root}")
        return root, manifest

    root.mkdir(parents=True)
    for relative_root in _SOURCE_DIRS:
        source = pinned_source / relative_root
        target = root / relative_root
        shutil.copytree(source, target, copy_function=shutil.copy2)
    # setup.py installs these dependency headers below deep_gemm/include so
    # generated JIT kernels can include <cutlass/...>, <cute/...>, and
    # <fmt/...> using their sole -I<library-root>/include path.
    bundled_include = root / "deep_gemm/include"
    shutil.copytree(
        pinned_source / "third-party/cutlass/include",
        bundled_include,
        dirs_exist_ok=True,
        copy_function=shutil.copy2,
    )
    shutil.copytree(
        pinned_source / "third-party/fmt/include",
        bundled_include,
        dirs_exist_ok=True,
        copy_function=shutil.copy2,
    )

    patch_record: dict[str, Any] = {
        "kind": "none",
        "relative_path": None,
        "before_sha256": None,
        "after_sha256": None,
    }
    if variant == A3_LAUNCH128:
        relative = Path("csrc/jit_kernels/heuristics/sm100.hpp")
        target = root / relative
        before = target.read_text()
        if before.count(_A3_OLD) != 1:
            raise RuntimeError("Task02 A3 source patch anchor is not unique")
        target.write_text(before.replace(_A3_OLD, _A3_NEW))
        patch_record = {
            "kind": "exact_launch_sm_clamp",
            "relative_path": relative.as_posix(),
            "before_sha256": hashlib.sha256(before.encode()).hexdigest(),
            "after_sha256": _sha256(target),
            "old_text_sha256": hashlib.sha256(_A3_OLD.encode()).hexdigest(),
            "new_text_sha256": hashlib.sha256(_A3_NEW.encode()).hexdigest(),
        }

    materialized = source_tree_record(root)
    manifest = {
        "schema": "task02_private_deep_gemm_source_v1",
        "variant": variant,
        "variant_fingerprint": fingerprint,
        "packaging_revision": _PACKAGING_REVISION,
        "pinned_source_root": str(pinned_source),
        "pinned_source": {
            key: EXPECTED_SOURCE_TREE[key] for key in EXPECTED_SOURCE_TREE
        },
        "materialized_source": {
            key: materialized[key]
            for key in ("schema_version", "tree_sha256", "file_count", "total_bytes")
        },
        "patch": patch_record,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return root, manifest


def _cuda_home() -> Path:
    for key in ("CUDA_HOME", "CUDA_PATH"):
        value = os.environ.get(key)
        if value:
            return Path(value).resolve()
    nvcc = shutil.which("nvcc")
    if nvcc:
        return Path(nvcc).resolve().parent.parent
    fallback = Path("/usr/local/cuda")
    if fallback.exists():
        return fallback
    raise RuntimeError("Task02 private DeepGEMM cannot locate CUDA")


@contextmanager
def _temporary_environment(updates: dict[str, str]) -> Iterator[None]:
    original = {key: os.environ.get(key) for key in updates}
    os.environ.update(updates)
    try:
        yield
    finally:
        for key, value in original.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _build_module(
    variant: str,
    source_root: Path,
    pinned_source: Path,
    cache_root: Path,
) -> tuple[Path, dict[str, Any]]:
    import torch
    import tvm_ffi.cpp

    cuda_home = _cuda_home()
    module_root = cache_root / "modules" / (
        f"{variant}-{_variant_fingerprint(variant)[:16]}"
    )
    build_dir = module_root / "build"
    library_path = module_root / f"task02_deep_gemm_{variant}.so"
    module_root.mkdir(parents=True, exist_ok=True)
    build_dir.mkdir(exist_ok=True)

    torch_dir = Path(torch.__file__).resolve().parent
    torch_include = torch_dir / "include"
    include_paths = [
        cuda_home / "include",
        Path(sysconfig.get_path("include")),
        torch_include,
        torch_include / "torch/csrc/api/include",
        source_root / "deep_gemm/include",
        pinned_source / "third-party/cutlass/include",
        pinned_source / "third-party/fmt/include",
    ]
    cccl = cuda_home / "include/cccl"
    if cccl.exists():
        include_paths.append(cccl)

    cxx_abi = int(torch.compiled_with_cxx11_abi())
    extra_cflags = [
        "-std=c++17",
        "-O3",
        "-fPIC",
        "-Wno-psabi",
        "-Wno-deprecated-declarations",
        f"-D_GLIBCXX_USE_CXX11_ABI={cxx_abi}",
    ]
    if int(os.environ.get("DG_JIT_USE_RUNTIME_API", "0")):
        extra_cflags.append("-DDG_JIT_USE_RUNTIME_API")
    extra_ldflags = [
        f"-L{cuda_home / 'lib64'}",
        f"-L{torch_dir / 'lib'}",
        "-lcudart",
        "-lnvrtc",
        "-lcublasLt",
        "-lcublas",
        "-ltorch",
        "-ltorch_cpu",
        "-lc10",
        "-lc10_cuda",
        "-ltorch_cuda",
        "-Wl,-Bsymbolic",
    ]
    if not library_path.exists():
        built = Path(
            tvm_ffi.cpp.build(
                name=f"task02_deep_gemm_{variant}",
                cpp_files=[str(source_root / "csrc/tvm_ffi_api.cpp")],
                extra_cflags=extra_cflags,
                extra_ldflags=extra_ldflags,
                extra_include_paths=[str(path) for path in include_paths],
                build_directory=str(build_dir),
            )
        )
        shutil.copy2(built, library_path)

    record = {
        "schema": "task02_private_deep_gemm_build_v1",
        "variant": variant,
        "module_path": str(library_path),
        "module_sha256": _sha256(library_path),
        "build_directory": str(build_dir),
        "jit_cache": str(module_root / "jit"),
        "cuda_home": str(cuda_home),
        "cxx11_abi": cxx_abi,
        "extra_cflags": extra_cflags,
        "extra_ldflags": extra_ldflags,
        "include_paths": [str(path) for path in include_paths],
        "source_cpp_sha256": _sha256(source_root / "csrc/tvm_ffi_api.cpp"),
        "link_isolation": "-Wl,-Bsymbolic",
    }
    (module_root / "task02_build_manifest.json").write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n"
    )
    return library_path, record


def _precompile_exact(module: Any) -> None:
    import torch

    device = torch.device("cuda")
    x = torch.zeros((4096, 6144), dtype=torch.float8_e4m3fn, device=device)
    weight = torch.zeros((2624, 6144), dtype=torch.float8_e4m3fn, device=device)
    x_scale = torch.empty((12, 4096), dtype=torch.int32, device=device).t()
    weight_scale = torch.empty((12, 2624), dtype=torch.int32, device=device).t()
    x_scale.fill_(0x7F7F7F7F)
    weight_scale.fill_(0x7F7F7F7F)
    out = torch.empty((4096, 2624), dtype=torch.bfloat16, device=device)
    module.fp8_fp4_gemm_nt(
        x,
        x_scale,
        weight,
        weight_scale,
        out,
        None,
        None,
        None,
        None,
        "nk",
        False,
    )
    torch.cuda.synchronize()


def load_private_module(variant: str) -> tuple[Any, dict[str, Any]]:
    cached = _LOADED.get(variant)
    if cached is not None:
        return cached
    if variant not in VARIANTS:
        raise ValueError(f"unknown Task02 private DeepGEMM variant {variant!r}")

    import tvm_ffi

    pinned_source = _source_root()
    pinned_record = _validate_source(pinned_source)
    cache_root = _cache_root()
    source_root, source_manifest = _materialize_source(
        variant, pinned_source, cache_root
    )
    library_path, build_manifest = _build_module(
        variant,
        source_root,
        pinned_source,
        cache_root,
    )
    module = tvm_ffi.load_module(str(library_path))
    private_jit = Path(build_manifest["jit_cache"])
    private_jit.mkdir(parents=True, exist_ok=True)
    with _temporary_environment({"DG_JIT_CACHE_DIR": str(private_jit)}):
        module.init(str(source_root / "deep_gemm"), str(_cuda_home()))
        _precompile_exact(module)

    record = {
        "schema": "task02_private_deep_gemm_loaded_v1",
        "variant": variant,
        "pinned_source": {
            key: pinned_record[key]
            for key in ("schema_version", "tree_sha256", "file_count", "total_bytes")
        },
        "source_manifest": source_manifest,
        "build_manifest": build_manifest,
        "runtime": {
            "num_sms": int(module.get_num_sms()),
            "tc_util": int(module.get_tc_util()),
            "pdl": bool(module.get_pdl()),
        },
    }
    _LOADED[variant] = (module, record)
    return module, record
