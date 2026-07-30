#!/usr/bin/env python3
"""CPU-only identity gate for the round-2 dsa_decode_attn main-kernel variants.

Two claims have to hold before a GPU lease is worth spending, and both are
decidable without a CUDA context:

1. **The frozen arm is untouched.**  This round edits ``config.h`` and
   ``kernel.cuh`` in place -- the house style for the main kernel, which already
   carries every earlier variant behind a macro.  In-place edits change the
   source hashes, so a build-id match cannot be the identity proof.  The real
   claim is stronger: with ``GLM52_PROLOGUE_OVERLAP`` undefined, every frozen
   variant must compile to **byte-identical SASS**.  This script compiles each
   frozen variant twice -- once against the working tree, once against the two
   headers restored from ``HEAD`` -- and requires the disassembly to match
   exactly.

2. **The candidate delivers the predeclared machine-code shape.**  Registers,
   barriers, spill, stack, local and shared bytes are recorded for every
   variant so the round can state what changed instead of guessing.

Nothing here initializes CUDA; ``nvcc``/``ptxas``/``cuobjdump`` need no device.
The script refuses to run while holding a GPU lease.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SOURCE = Path(
    "/home/qinhaiyan/glm52-hotspot-goal-runs/worktrees/dsa-decode-attn/flashmla"
)

# Headers this round edits in place.  The pristine build restores exactly these
# from HEAD; any other edited file would make the identity claim vacuous, so the
# script cross-checks the worktree's dirty set against this list.
EDITED_HEADERS = (
    "csrc/sm100/decode/head64/config.h",
    "csrc/sm100/decode/head64/kernel.cuh",
)
# Copied verbatim so the pristine headers' relative #includes resolve locally.
SIBLING_HEADERS = ("csrc/sm100/decode/head64/kernel.h",)

FROZEN_VARIANTS = {
    "p1_consumer_scale": "csrc/glm52_hotspot/v32_p1_consumer_scale.cu",
    "identity": "csrc/glm52_hotspot/v32_identity.cu",
    "combine_c2_bucket_stages": (
        "csrc/glm52_hotspot/v32_combine_c2_bucket_stages.cu"
    ),
    "combine_identity": "csrc/glm52_hotspot/v32_combine_identity.cu",
}
CANDIDATE_VARIANTS = {
    "r2a_prologue_overlap": "csrc/glm52_hotspot/v32_r2a_prologue_overlap.cu",
}

CUDA_FLAGS = [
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
    "-gencode",
    "arch=compute_100f,code=sm_100f",
]
# NOTE: -lineinfo/--source-in-ptx are deliberately omitted here.  They embed
# absolute source paths, which differ between the worktree build and the
# pristine build and would defeat a byte-exact disassembly comparison for a
# reason that has nothing to do with generated code.  The measured provider
# keeps them; this gate compares code, not debug metadata.


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workdir", type=Path, default=None)
    return parser.parse_args()


def run(cmd: list[str], **kwargs) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, text=True, capture_output=True, check=False, **kwargs)


def include_dirs(source: Path, prefix: Path | None) -> list[str]:
    dirs = []
    if prefix is not None:
        dirs.append(str(prefix))
    dirs += [
        str(source / "csrc"),
        str(source / "csrc/kerutils/include"),
        str(source / "csrc/sm90"),
        str(source / "csrc/cutlass/include"),
        str(source / "csrc/cutlass/tools/util/include"),
        "/usr/local/cuda/targets/x86_64-linux/include/cccl",
    ]
    return [f"-I{d}" for d in dirs]


PTXAS_RE = re.compile(
    r"ptxas info\s*:\s*Used (\d+) registers"
    r"(?:.*?used (\d+) barriers)?"
    r"(?:.*?(\d+) bytes cumulative stack size)?",
    re.S,
)


def parse_ptxas(stderr: str) -> dict:
    out: dict[str, object] = {"raw": []}
    for line in stderr.splitlines():
        if "ptxas info" in line or "ptxas warning" in line:
            out["raw"].append(line.strip())
    joined = "\n".join(str(x) for x in out["raw"])
    def grab(pattern: str):
        m = re.search(pattern, joined)
        return int(m.group(1)) if m else None
    out["registers"] = grab(r"Used (\d+) registers")
    out["barriers"] = grab(r"used (\d+) barriers")
    out["stack_bytes"] = grab(r"(\d+) bytes stack frame")
    out["spill_stores"] = grab(r"(\d+) bytes spill stores") or 0
    out["spill_loads"] = grab(r"(\d+) bytes spill loads") or 0
    out["smem_bytes"] = grab(r"(\d+) bytes smem")
    out["has_spill_warning"] = "spill" in joined.lower() and (
        (out["spill_stores"] or 0) + (out["spill_loads"] or 0) > 0
    )
    return out


def compile_variant(
    source: Path, rel_cu: str, outdir: Path, prefix: Path | None, tag: str
) -> dict:
    cubin = outdir / f"{tag}.cubin"
    cmd = (
        ["nvcc", "-cubin", str(source / rel_cu), "-o", str(cubin)]
        + CUDA_FLAGS
        + include_dirs(source, prefix)
    )
    proc = run(cmd)
    if proc.returncode != 0:
        raise RuntimeError(
            f"nvcc failed for {rel_cu} ({tag}):\n{proc.stdout}\n{proc.stderr}"
        )
    sass = run(["cuobjdump", "-sass", str(cubin)])
    if sass.returncode != 0:
        raise RuntimeError(f"cuobjdump failed for {cubin}: {sass.stderr}")
    return {
        "cubin": str(cubin),
        "sass": sass.stdout,
        "ptxas": parse_ptxas(proc.stderr),
    }


def sass_kernels(sass_text: str) -> dict[str, list[str]]:
    """Split cuobjdump -sass output into per-kernel instruction lists."""
    kernels: dict[str, list[str]] = {}
    current: str | None = None
    for line in sass_text.splitlines():
        m = re.match(r"\s*Function : (\S+)", line)
        if m:
            current = m.group(1)
            kernels[current] = []
            continue
        if current is None:
            continue
        m = re.search(r"\*/\s+(.*?);", line)
        if m:
            kernels[current].append(re.sub(r"\s+", " ", m.group(1)).strip())
    return kernels


def main() -> int:
    args = parse_args()
    if os.environ.get("GLM52_PHYSICAL_GPU"):
        raise RuntimeError("the CPU identity gate must not hold a GPU lease")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    source = args.source.resolve()

    dirty = run(
        ["git", "-C", str(source), "status", "--porcelain"]
    ).stdout.splitlines()
    tracked_dirty = sorted(
        line[3:].strip() for line in dirty if not line.startswith("??")
    )
    untracked = sorted(line[3:].strip() for line in dirty if line.startswith("??"))

    workdir = Path(
        args.workdir
        or tempfile.mkdtemp(
            prefix="r2_identity_", dir=os.environ.get("GLM52_TASK_BUILD_DIR")
        )
    )
    workdir.mkdir(parents=True, exist_ok=True)
    pristine = workdir / "pristine_include"
    (pristine / "sm100/decode/head64").mkdir(parents=True, exist_ok=True)
    for rel in EDITED_HEADERS:
        blob = run(["git", "-C", str(source), "show", f"HEAD:{rel}"])
        if blob.returncode != 0:
            raise RuntimeError(f"cannot read HEAD:{rel}: {blob.stderr}")
        (pristine / rel[len("csrc/") :]).write_text(blob.stdout)
    for rel in SIBLING_HEADERS:
        shutil.copyfile(source / rel, pristine / rel[len("csrc/") :])

    build = workdir / "obj"
    build.mkdir(parents=True, exist_ok=True)

    results: dict[str, object] = {
        "schema_version": 1,
        "source": str(source),
        "source_head": run(
            ["git", "-C", str(source), "rev-parse", "HEAD"]
        ).stdout.strip(),
        "worktree_tracked_dirty": tracked_dirty,
        "worktree_untracked": untracked,
        "edited_headers_declared": list(EDITED_HEADERS),
        "edited_headers_match_dirty_set": tracked_dirty == sorted(EDITED_HEADERS),
        # Once the round's edits are committed, HEAD *contains* them, so the
        # "pristine" build restores the edited headers and the comparison is
        # vacuously identical.  The meaningful run is the one taken while the
        # edits are still uncommitted; a later re-run must say so rather than
        # report a pass that proves nothing.
        "comparison_is_meaningful": tracked_dirty == sorted(EDITED_HEADERS),
        "nvcc_version": run(["nvcc", "--version"]).stdout.strip().splitlines()[-1],
        "frozen": {},
        "candidates": {},
        "sass_identity_ok": True,
    }

    for name, rel_cu in FROZEN_VARIANTS.items():
        cur = compile_variant(source, rel_cu, build, None, f"{name}_worktree")
        pri = compile_variant(source, rel_cu, build, pristine, f"{name}_pristine")
        cur_k, pri_k = sass_kernels(cur["sass"]), sass_kernels(pri["sass"])
        identical = cur_k == pri_k
        entry = {
            "source": rel_cu,
            "kernels": sorted(cur_k),
            "instruction_counts": {k: len(v) for k, v in sorted(cur_k.items())},
            "ptxas_worktree": cur["ptxas"],
            "ptxas_pristine": pri["ptxas"],
            "sass_identical_to_pristine": identical,
        }
        if not identical:
            diff = []
            for k in sorted(set(cur_k) | set(pri_k)):
                a, b = cur_k.get(k, []), pri_k.get(k, [])
                if a != b:
                    first = next(
                        (
                            i
                            for i in range(max(len(a), len(b)))
                            if (a[i:i + 1] or [None]) != (b[i:i + 1] or [None])
                        ),
                        None,
                    )
                    diff.append(
                        {
                            "kernel": k,
                            "len_worktree": len(a),
                            "len_pristine": len(b),
                            "first_divergence_index": first,
                            "worktree": a[first : first + 3] if first is not None else [],
                            "pristine": b[first : first + 3] if first is not None else [],
                        }
                    )
            entry["divergence"] = diff
            results["sass_identity_ok"] = False
        results["frozen"][name] = entry

    for name, rel_cu in CANDIDATE_VARIANTS.items():
        cur = compile_variant(source, rel_cu, build, None, f"{name}_worktree")
        k = sass_kernels(cur["sass"])
        results["candidates"][name] = {
            "source": rel_cu,
            "kernels": sorted(k),
            "instruction_counts": {a: len(b) for a, b in sorted(k.items())},
            "ptxas": cur["ptxas"],
            "prefixed_symbol_ok": any(
                sym.startswith("_ZN") and "infini_kernel_glm52_flashmla" in sym
                or sym.startswith("infini_kernel_glm52_flashmla")
                for sym in k
            ),
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
    print(json.dumps({
        "sass_identity_ok": results["sass_identity_ok"],
        "edited_headers_match_dirty_set": results["edited_headers_match_dirty_set"],
        "frozen": {
            k: {
                "sass_identical_to_pristine": v["sass_identical_to_pristine"],
                "instruction_counts": v["instruction_counts"],
                "registers": v["ptxas_worktree"]["registers"],
            }
            for k, v in results["frozen"].items()
        },
        "candidates": {
            k: {
                "instruction_counts": v["instruction_counts"],
                "ptxas": {
                    x: v["ptxas"][x]
                    for x in ("registers", "barriers", "stack_bytes",
                              "spill_stores", "spill_loads", "smem_bytes")
                },
            }
            for k, v in results["candidates"].items()
        },
    }, indent=2, sort_keys=True))
    return 0 if results["sass_identity_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
