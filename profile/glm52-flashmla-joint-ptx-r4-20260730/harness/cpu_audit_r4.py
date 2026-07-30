#!/usr/bin/env python3
"""CPU-only environment, source, ABI, and negative-evidence audit for r4.

Runs before any source change and without initializing CUDA, as the joint-PTX
round-4 plan's "Begin with CPU-only environment, source, ABI, and
negative-evidence audits" instruction and the shared GPU-scheduling rule
(source analysis must not hold a GPU) both require.

The r4 denominators are (a) installed stock full chain and (b) the frozen
P1 + combine_c2 stack. This audit proves the frozen stack's three combine build
ids reproduce from the committed FlashMLA a168813 tree, records the frozen ABI
and the goal symbol prefix, and enumerates the closed hypotheses this round must
not reopen together with the prior evidence that closed them.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path


WORKTREES = {
    "kernel_harness": Path(
        "/home/qinhaiyan/glm52-hotspot-goal-runs/worktrees/"
        "flashmla-sparse-decode/kernel-harness"
    ),
    "sglang": Path(
        "/home/qinhaiyan/glm52-hotspot-goal-runs/worktrees/"
        "flashmla-sparse-decode/sglang"
    ),
    "flashmla": Path(
        "/home/qinhaiyan/glm52-hotspot-goal-runs/worktrees/"
        "flashmla-sparse-decode/flashmla"
    ),
}
# r4 frozen stack: P1 main (b5af443) plus combine_c2 (a168813 lineage). Each
# worktree HEAD must be at or after its frozen base.
REQUIRED_BASES = {
    "kernel_harness": "c6a5802",
    "sglang": "d7fe89a71",
    "flashmla": "a168813",
}
TASK_CACHE_PREFIX = (
    "/home/qinhaiyan/glm52-hotspot-goal-runs/cache/flashmla_joint_ptx_r4"
)
FLASHMLA = WORKTREES["flashmla"]

# The provider's build id hashes exactly these inputs, in this order, for a
# combine variant. Replicated verbatim from
# serving_native/candidates/flashmla_combine_decode_provider.py so the audit is
# independent of importing that module (and therefore of importing torch).
CPP = "csrc/glm52_hotspot/api_combine.cpp"
MAIN = "csrc/glm52_hotspot/v32_p1_consumer_scale.cu"
COMMON_TAIL = [
    "csrc/glm52_hotspot/combine.cuh",
    "csrc/glm52_hotspot/combine.h",
    "csrc/sm100/decode/head64/config.h",
    "csrc/sm100/decode/head64/kernel.cuh",
    "csrc/sm100/decode/head64/kernel.h",
    "csrc/sm100/helpers.h",
    "csrc/kerutils/include/kerutils/device/sm100/intrinsics.cuh",
    "csrc/params.h",
]
FROZEN_VARIANTS = {
    "combine_identity": "csrc/glm52_hotspot/v32_combine_identity.cu",
    "combine_c1_stage8": "csrc/glm52_hotspot/v32_combine_c1_stage8.cu",
    "combine_c2_bucket_stages": "csrc/glm52_hotspot/v32_combine_c2_bucket_stages.cu",
}
# Recorded build ids (short) from combine-r1 FINAL_REPORT sec. 11.
RECORDED_BUILD_IDS = {
    "combine_identity": "264037f2c6872c7f",
    "combine_c1_stage8": "430fa79702e17a68",
    "combine_c2_bucket_stages": "ea8c72aac9631a91",
}

# Hypotheses this round must not reopen, and the prior evidence that closed them.
CLOSED_HYPOTHESES = {
    "main_P2_bank_conflict_remap": (
        "shared-memory stalls 10.7% vs 56.3% long-scoreboard+barrier; prior B2 "
        "lost to its own address arithmetic (sass-followup sec.7, graph-only-r3 sec.8)"
    ),
    "main_P3_ptx_scheduling": (
        "ablation bounds further scale-chain shortening at ~1.00; "
        "registers/barriers/stack/local/spill already 168/16/0/0/0 (sass-followup sec.7)"
    ),
    "main_two_sm_rewrite": (
        "one CTA already fills all 148 SMs in a single wave, DRAM 13.7% of peak, "
        "816 free shared bytes vs 106,496 a third KV buffer needs (sass-followup sec.7)"
    ),
    "main_r3a_coord_prefetch": (
        "delivered the predeclared SASS motion but measured 1.00 within the null "
        "(shared load ~30cyc vs P1's global ~600cyc round trip); guarded inert by "
        "GLM52_COORD_PREFETCH_ACROSS_BUF_WAIT (graph-only-r3 sec.3)"
    ),
    "main_tail_partition_imbalance": (
        "tile_scheduler_metadata and num_splits are frozen caller inputs; the kernel "
        "only reads the schedule (graph-only-r3 sec.8)"
    ),
    "combine_oaccum_before_griddepsync": (
        "illegal: griddepcontrol.wait is the acquire making the prerequisite grid's "
        "stores visible; 3.8-4.1us prologue overlap is a hard bound (combine-r1 sec.8)"
    ),
    "combine_ldg_nc_on_oaccum": (
        "non-coherent path invalid under PDL: o_accum lifetime begins before the "
        "producer's stores land (combine-r1 sec.8)"
    ),
    "combine_L1_no_allocate_evict_first": (
        "16.8MB o_accum fits in 126.5MB L2 and was just written by the main kernel, "
        "so reads are L2 hits with no displaced reuse to protect (combine-r1 sec.8)"
    ),
    "combine_reduce_num_sm_parts": (
        "num_sm_parts / tile_scheduler_metadata / num_splits are frozen caller "
        "inputs in plan sec.0.2 (combine-r1 sec.8)"
    ),
}
# r4 bounded hypotheses (<=2 material identities total for the round).
OPEN_HYPOTHESES = {
    "H1_main_on_stack": (
        "a PTX/SASS change to the P1 consumer path improving the full graph chain "
        ">=1.03 vs the frozen P1+combine_c2 stack without breaking bitwise exactness"
    ),
    "H2_combine_on_stack": (
        "a further combine specialization beyond c2 improving the same gates >=1.03 "
        "vs the frozen stack"
    ),
}


def command(*args: str) -> str:
    return subprocess.check_output(args, text=True).strip()


def sha256_bytes(data: bytes) -> str:
    digest = hashlib.sha256()
    digest.update(data)
    return digest.hexdigest()


def repository(name: str, path: Path) -> dict[str, object]:
    head = command("git", "-C", str(path), "rev-parse", "HEAD")
    required = REQUIRED_BASES[name]
    contains = (
        subprocess.run(
            ["git", "-C", str(path), "merge-base", "--is-ancestor", required, head],
            check=False,
        ).returncode
        == 0
    )
    return {
        "path": str(path),
        "head": head,
        "branch": command("git", "-C", str(path), "branch", "--show-current"),
        "status_porcelain": command(
            "git", "-C", str(path), "status", "--porcelain=v1"
        ).splitlines(),
        "required_base": required,
        "head_is_at_or_after_required_base": contains,
    }


def build_id(variant_rel: str) -> str:
    digest = hashlib.sha256()
    for rel in [CPP, MAIN, variant_rel] + COMMON_TAIL:
        path = FLASHMLA / rel
        if not path.is_file():
            raise SystemExit(f"MISSING build input: {path}")
        digest.update(rel.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def toolchain() -> dict[str, str]:
    tools = {}
    for tool in ("nvcc", "ptxas", "cuobjdump", "nvdisasm"):
        exe = f"/usr/local/cuda/bin/{tool}"
        try:
            tools[tool] = command(exe, "--version").splitlines()[-1]
        except Exception as exc:  # noqa: BLE001
            tools[tool] = f"<error: {exc}>"
    tools["g++"] = command("g++", "--version").splitlines()[0]
    return tools


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.expanduser().resolve()
    if output.exists():
        raise RuntimeError(f"refusing to overwrite evidence: {output}")
    if os.environ.get("GLM52_PHYSICAL_GPU"):
        raise RuntimeError("CPU audit must not hold a GPU lease")

    # Frozen-stack build-id reproduction (pure CPU, no torch, no CUDA).
    build_ids = {}
    all_match = True
    for variant, rel in FROZEN_VARIANTS.items():
        full = build_id(rel)
        short = full[:16]
        match = short == RECORDED_BUILD_IDS[variant]
        all_match = all_match and match
        build_ids[variant] = {
            "build_id_full": full,
            "build_id_short": short,
            "recorded_short": RECORDED_BUILD_IDS[variant],
            "reproduces": match,
        }

    # ABI constants and symbol prefix, read straight from the committed sources.
    api_combine = (FLASHMLA / CPP).read_text()
    combine_c2 = (FLASHMLA / FROZEN_VARIANTS["combine_c2_bucket_stages"]).read_text()
    p1_main = (FLASHMLA / MAIN).read_text()
    abi = {
        "prefix_main_symbol": "infini_kernel_glm52_flashmla_sparse_decode"
        in p1_main,
        "prefix_combine_symbol": (
            "infini_kernel_glm52_flashmla_sparse_decode_combine_c2_bucket_stages"
            in combine_c2
        ),
        "kNumSmParts_148": "constexpr int kNumSmParts = 148;" in api_combine,
        "kHeadDimQ_576": "constexpr int kHeadDimQ = 576;" in api_combine,
        "kHeadDimV_512": "constexpr int kHeadDimV = 512;" in api_combine,
        "kNumHeads_64": "constexpr int kNumHeads = 64;" in api_combine,
        "kPageSize_64": "constexpr int kPageSize = 64;" in api_combine,
        "kKvBytesPerToken_656": "constexpr int kKvBytesPerToken = 656;" in api_combine,
        "kTopK_2048": "constexpr int kTopK = 2048;" in api_combine,
        "kSoftmaxScale_0_0625": "constexpr float kSoftmaxScale = 0.0625f;"
        in api_combine,
        "m16_expected_pages_2049": "m == 16 ? 2049" in api_combine,
        "m32_expected_pages_4097": 'm == 32 ? 4097' in api_combine,
    }

    cache_env = {
        name: os.environ.get(name)
        for name in (
            "CUDA_CACHE_PATH",
            "TORCH_EXTENSIONS_DIR",
            "TRITON_CACHE_DIR",
            "XDG_CACHE_HOME",
            "DG_JIT_CACHE_DIR",
            "SGLANG_DG_CACHE_DIR",
            "GLM52_TASK_BUILD_DIR",
            "MAX_JOBS",
            "NVCC_THREADS",
            "CMAKE_BUILD_PARALLEL_LEVEL",
        )
    }
    path_like = {
        name: value
        for name, value in cache_env.items()
        if value and ("DIR" in name or "PATH" in name or name == "XDG_CACHE_HOME")
    }
    caches_task_local = bool(path_like) and all(
        value.startswith(TASK_CACHE_PREFIX) for value in path_like.values()
    )

    free = shutil.disk_usage("/")
    evidence = {
        "schema_version": 1,
        "stage": "P0_cpu_audit",
        "task": "flashmla_joint_ptx_r4",
        "captured_utc": datetime.now(timezone.utc).isoformat(),
        "cuda_initialized": False,
        "toolchain": toolchain(),
        "repositories": {
            name: repository(name, path) for name, path in WORKTREES.items()
        },
        "all_worktrees_clean": all(
            not repository(name, path)["status_porcelain"]
            for name, path in WORKTREES.items()
        ),
        "frozen_stack_build_ids": build_ids,
        "all_frozen_build_ids_reproduce": all_match,
        "frozen_abi_and_symbol_prefix": abi,
        "all_abi_checks_pass": all(abi.values()),
        "task_local_cache_environment": cache_env,
        "caches_are_task_local": caches_task_local,
        "root_filesystem": {
            "free_bytes": free.free,
            "free_gib": free.free / (1024**3),
            "stop_expansion_below_gib": 8,
            "threshold_satisfied": free.free >= 8 * 1024**3,
        },
        "closed_hypotheses_not_to_reopen": CLOSED_HYPOTHESES,
        "open_bounded_hypotheses": OPEN_HYPOTHESES,
        "prior_evidence_read": [
            "profile/glm52-flashmla-ptx-sass-followup-20260730/FINAL_REPORT.md",
            "profile/glm52-flashmla-graph-only-r3-20260730/FINAL_REPORT.md",
            "profile/glm52-flashmla-combine-ptx-r1-20260730/FINAL_REPORT.md",
            "serving_native/prebuilt/flashmla_sparse_decode/README.md",
        ],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "all_frozen_build_ids_reproduce": all_match,
                "all_abi_checks_pass": evidence["all_abi_checks_pass"],
                "all_worktrees_clean": evidence["all_worktrees_clean"],
                "caches_are_task_local": caches_task_local,
                "free_gib": round(evidence["root_filesystem"]["free_gib"], 2),
                "threshold_satisfied": evidence["root_filesystem"][
                    "threshold_satisfied"
                ],
                "bases_ok": all(
                    r["head_is_at_or_after_required_base"]
                    for r in evidence["repositories"].values()
                ),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
