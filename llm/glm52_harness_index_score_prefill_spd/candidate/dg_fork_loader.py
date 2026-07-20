"""Load the DeepGEMM-GLM52 fork as ``deep_gemm_experimental`` with a TASK-LOCAL
overlay that shadows exactly one kernel header — our edited
``sm100_mqa_logits.cuh`` — while every other header symlinks to the stock fork
overlay. Stock ``deep_gemm`` (the reference) is never touched.

Why this works (see round-0 analysis):
  * The harness times reference (stock ``deep_gemm.fp8_mqa_logits``) and candidate
    in the SAME process. DeepGEMM caches a process-global ``static include_hash``
    per kernel type on first use, so re-pointing the stock include path cannot make
    a modified kernel coexist with the stock one. A SEPARATE top-level module
    (``deep_gemm_experimental``, its own ``_C.so`` → its own static include_hash
    and JIT cache) is the only clean way to A/B in one process.
  * The fork never edited ``sm100_mqa_logits.cuh``; the device kernel is JIT-compiled
    at runtime from the include tree, so shadowing that one header with our edit —
    and giving it an isolated ``DG_JIT_CACHE_DIR`` — routes the candidate to our
    kernel while the reference stays on stock. The prebuilt ``_C.so`` (host launch
    config for the mqa dispatch is unchanged) is reused as-is.
"""
from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_TASK_ROOT = _HERE.parent                      # .../glm52_harness_index_score_prefill_spd
_EDITED_KERNEL = _HERE / "kernel" / "sm100_mqa_logits.cuh"
_BUILD_DIR = _TASK_ROOT / ".dg_fork_build"
_OVERLAY_PKG = _BUILD_DIR / "site" / "deep_gemm_experimental"
_JIT_CACHE = _BUILD_DIR / "jit_cache"

# The stock fork overlay we symlink against (its _C.so + full include tree).
_MANIFEST = Path("/home/qinhaiyan/KDA-Pilot-Exp/llm/scripts/deepgemm_glm52/manifest.json")
_BASE_FALLBACK = Path(
    "/home/qinhaiyan/DeepGEMM-GLM52/overlays/"
    "41c62355360c6ce07af1ca54eef612087a48f803/site/deep_gemm_experimental"
)

# The one header our candidate replaces, relative to the package dir.
_SHADOW_REL = "include/deep_gemm/impls/sm100_mqa_logits.cuh"


def _base_pkg_dir() -> Path:
    if _MANIFEST.is_file():
        try:
            pkg = Path(json.loads(_MANIFEST.read_text())["package_dir"]).resolve()
            if (pkg / "__init__.py").is_file() and (pkg / "_C.so").is_file():
                return pkg
        except Exception:
            pass
    if (_BASE_FALLBACK / "__init__.py").is_file():
        return _BASE_FALLBACK
    raise FileNotFoundError("no usable deep_gemm_experimental base overlay found")


def _ensure_stock_deep_gemm():
    mod = sys.modules.get("deep_gemm") or importlib.import_module("deep_gemm")
    path = str(Path(getattr(mod, "__file__", "") or "").resolve())
    if "DeepGEMM-GLM52" in path or "deep_gemm_experimental" in path or ".dg_fork_build" in path:
        raise RuntimeError(f"stock deep_gemm resolved to a fork path: {path}")
    return mod


def _build_overlay(base: Path, dest: Path, shadows: dict[str, Path]) -> None:
    """Mirror ``base`` into ``dest``: real dirs only along each shadow's ancestors,
    symlinks for every other entry, and the replacement file at each shadow leaf."""
    if dest.exists() or dest.is_symlink():
        shutil.rmtree(dest, ignore_errors=True)
    dest.mkdir(parents=True)

    real_dirs: set[str] = set()
    for rel in shadows:
        parts = rel.split("/")
        for i in range(len(parts) - 1):
            real_dirs.add("/".join(parts[: i + 1]))

    def recurse(rel: str) -> None:
        base_here = base / rel if rel else base
        dest_here = dest / rel if rel else dest
        dest_here.mkdir(parents=True, exist_ok=True)
        for entry in os.listdir(base_here):
            if entry == "__pycache__":
                continue  # let Python regenerate; avoids stale bytecode
            child_rel = f"{rel}/{entry}" if rel else entry
            src = base_here / entry
            dst = dest_here / entry
            if child_rel in shadows:
                shutil.copy2(shadows[child_rel], dst)
            elif child_rel in real_dirs:
                recurse(child_rel)
            else:
                os.symlink(src, dst)

    recurse("")


def load_fork():
    """Return the ``deep_gemm_experimental`` module backed by our edited kernel."""
    _ensure_stock_deep_gemm()
    if not _EDITED_KERNEL.is_file():
        raise FileNotFoundError(f"edited kernel missing: {_EDITED_KERNEL}")

    cached = sys.modules.get("deep_gemm_experimental")
    if cached is not None and getattr(cached, "_C", None) is not None:
        return cached

    base = _base_pkg_dir()
    _build_overlay(base, _OVERLAY_PKG, {_SHADOW_REL: _EDITED_KERNEL})

    # Content-address the JIT cache by our kernel's bytes. DeepGEMM's include_hash
    # cache key does not reliably invalidate when only this .cuh changes, so keying
    # the cache DIR on the file hash guarantees any edit compiles fresh (and unchanged
    # kernels still hit their cache). This is the fix for the stale-cubin hazard found
    # in round 0 (a poison edit was silently served the previous cubin otherwise).
    khash = hashlib.sha256(_EDITED_KERNEL.read_bytes()).hexdigest()[:16]
    jit_cache = _JIT_CACHE / khash
    jit_cache.mkdir(parents=True, exist_ok=True)
    # Isolate our JIT cache from stock ~/.deep_gemm and from the base fork cache,
    # so our edited kernel compiles fresh and cannot collide with either.
    os.environ["DG_JIT_CACHE_DIR"] = str(jit_cache)

    init_py = _OVERLAY_PKG / "__init__.py"
    spec = importlib.util.spec_from_file_location(
        "deep_gemm_experimental", init_py,
        submodule_search_locations=[str(_OVERLAY_PKG)],
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot create spec for {init_py}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["deep_gemm_experimental"] = module
    module.__path__ = [str(_OVERLAY_PKG)]          # type: ignore[attr-defined]
    module.__package__ = "deep_gemm_experimental"
    spec.loader.exec_module(module)
    module.__dg_overlay_pkg__ = str(_OVERLAY_PKG)   # type: ignore[attr-defined]
    module.__dg_jit_cache__ = str(jit_cache)        # type: ignore[attr-defined]
    return module
