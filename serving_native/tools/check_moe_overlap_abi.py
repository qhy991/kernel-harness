#!/usr/bin/env python3
"""Run the SGLang masked-MoE overlap/recipe unit tests without pytest."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path


class MonkeyPatch:
    def __init__(self) -> None:
        self._undo = []

    def setattr(self, target, name, value, raising=True) -> None:
        exists = hasattr(target, name)
        if raising and not exists:
            raise AttributeError(name)
        old = getattr(target, name, None)
        self._undo.append((target, name, exists, old))
        setattr(target, name, value)

    def undo(self) -> None:
        while self._undo:
            target, name, existed, old = self._undo.pop()
            if existed:
                setattr(target, name, old)
            else:
                delattr(target, name)


def _assert_all_gpu_lock() -> None:
    expected = {
        8: "all4.intent.lock",
        9: "gpu0.lock",
        10: "gpu1.lock",
        11: "gpu2.lock",
        12: "gpu3.lock",
    }
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0,1,2,3":
        raise RuntimeError("ABI import check requires with_all_gpus_lock.sh")
    for descriptor, basename in expected.items():
        target = os.readlink(f"/proc/self/fd/{descriptor}")
        if Path(target).name != basename:
            raise RuntimeError(
                f"lock descriptor {descriptor} does not identify {basename}: {target}"
            )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    _assert_all_gpu_lock()

    harness_root = Path(__file__).resolve().parents[2]
    sglang_root = Path(
        os.environ.get("SGLANG_ROOT", harness_root.parent / "sglang")
    ).resolve()
    source = (
        sglang_root
        / "test"
        / "registered"
        / "kernels"
        / "test_glm52_opt_registry.py"
    )
    if not source.is_file():
        raise FileNotFoundError(source)
    sys.path.insert(0, str(sglang_root / "python"))

    spec = importlib.util.spec_from_file_location("goal06_overlap_tests", source)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {source}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    tests = (
        "test_moe_swap_preserves_production_overlap_contract",
        "test_masked_wrapper_admits_only_plain_packed_candidate",
        "test_masked_wrapper_forwards_overlap_and_return_unchanged",
        "test_masked_wrapper_forwards_recipes_and_keeps_stock",
    )
    report = {
        "schema_version": 1,
        "check": "sglang_masked_moe_overlap_recipe_return_abi",
        "sglang_root": str(sglang_root),
        "source": str(source),
        "tests": [],
        "status": "pass",
    }
    for name in tests:
        patch = MonkeyPatch()
        try:
            function = getattr(module, name)
            if "monkeypatch" in function.__code__.co_varnames:
                function(patch)
            else:
                function()
            report["tests"].append({"name": name, "status": "pass"})
        except BaseException as exc:
            report["status"] = "fail"
            report["tests"].append(
                {
                    "name": name,
                    "status": "fail",
                    "error": {"type": type(exc).__name__, "message": str(exc)},
                }
            )
        finally:
            patch.undo()

    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(report, indent=2, sort_keys=True)
    output.write_text(rendered + "\n")
    print(rendered, flush=True)
    return 0 if report["status"] == "pass" else 2


if __name__ == "__main__":
    raise SystemExit(main())
