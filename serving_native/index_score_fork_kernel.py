"""Generate the forked index-score core impl from the *installed* DeepGEMM source.

The candidate must differ from production stock by exactly the identities under
test and nothing else.  Rather than hand-copying 460 lines of
``sm100_mqa_logits_core_impl``, this fork is produced mechanically from the
header that actually built the stock kernel
(``site-packages/deep_gemm/include/deep_gemm/impls/sm100_mqa_logits.cuh``), with
an explicit, reviewable edit list.  Every anchor must match exactly once or the
generation fails, so the fork cannot silently drift from stock.

Identity 2 (``kFusedTmemLoad``) is the only device-code change:

    stock   (kNumHeads == 32, the GLM-5.2 decode instantiation)
        tmem_load_no_fence(Int<16>, addr,      accum);
        fence_view_async_tmem_load();
        tmem_load_no_fence(Int<16>, addr + 16, accum + 16);
        fence_view_async_tmem_load();

    candidate
        tmem_load_no_fence(Int<32>, addr, accum);
        fence_view_async_tmem_load();

Both read the same 32 TMEM columns into the same 32 registers, so the reduction
consumes identical values and the result is bit-identical; only the issued
instruction count and the number of TMEM-load fences on the epilogue's critical
path change.

Identity 1 (compile-time ``logits_stride`` / ``block_table_stride`` /
``num_q_tokens_total``) needs no device-source edit at all: the core impl and
the paged scheduler are both fully inlined, so the entry point simply passes
template constants where stock passes kernel arguments.  That lives in
``index_score_candidate.cu``.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

HEADER = "deep_gemm/impls/sm100_mqa_logits.cuh"

BANNER = """// GENERATED -- do not edit by hand.  Regenerate with:
//     python3 serving_native/index_score_fork_kernel.py
//
// Mechanical fork of DeepGEMM {header}
// source sha256: {digest}
//
// Everything lives in namespace `infini_kernel_glm52`, which pulls in
// `deep_gemm` so all shared helpers (math::, ptx::, mma::, layout::, sched::,
// utils::) still resolve to the stock implementations.  Only the symbols this
// fork redefines are distinct from stock, and the kernel entry carries the
// required `infini_kernel` prefix.
//
// Diff vs stock is exactly the edits listed in index_score_fork_kernel.py.
#pragma once

#include <deep_gemm/impls/sm100_mqa_logits.cuh>

namespace infini_kernel_glm52 {{
using namespace deep_gemm;
"""

FOOTER = """
}  // namespace infini_kernel_glm52
"""

# (description, anchor, replacement).  Each anchor must occur exactly once.
EDITS: list[tuple[str, str, str]] = [
    (
        "add the kFusedTmemLoad identity switch to the core impl template",
        """template <bool kIsFP4, uint32_t kNumHeads, uint32_t kHeadDim,
          bool kIsCompressedLogits,
          uint32_t BLOCK_Q, uint32_t SPLIT_KV,
          uint32_t kNumQStages, uint32_t kNumKVStages,
          uint32_t kNumSMs,
          uint32_t kNumSpecializedThreads, uint32_t kNumMathThreads,
          typename logits_dtype_t, typename reduce_dtype_t, typename MakeScheduler,
          uint32_t kNumMathWarpGroups = kNumMathThreads / 128>
CUTLASS_DEVICE void sm100_mqa_logits_core_impl(""",
        """template <bool kIsFP4, uint32_t kNumHeads, uint32_t kHeadDim,
          bool kIsCompressedLogits,
          uint32_t BLOCK_Q, uint32_t SPLIT_KV,
          uint32_t kNumQStages, uint32_t kNumKVStages,
          uint32_t kNumSMs,
          uint32_t kNumSpecializedThreads, uint32_t kNumMathThreads,
          typename logits_dtype_t, typename reduce_dtype_t, typename MakeScheduler,
          bool kFusedTmemLoad,
          uint32_t kNumMathWarpGroups = kNumMathThreads / 128>
CUTLASS_DEVICE void infini_kernel_glm52_index_score_core_impl(""",
    ),
    (
        "identity 2: one 32x TMEM load + one fence instead of 2x16x + two fences",
        """                        } else {
                            tmem_load_no_fence(cute::Int<kNumHeads / 2>{}, tmem_addr, accum);
                            cutlass::arch::fence_view_async_tmem_load();
                            tmem_load_no_fence(cute::Int<kNumHeads / 2>{}, tmem_addr + kNumHeads / 2, accum + kNumHeads / 2);
                            cutlass::arch::fence_view_async_tmem_load();
                        }""",
        """                        } else if constexpr (kFusedTmemLoad and kNumHeads <= 32) {
                            // IDENTITY 2: the same 32 TMEM columns land in the
                            // same 32 registers, so the reduction below sees
                            // identical values; only the issued TMEM-load count
                            // and the epilogue's fence count change.
                            tmem_load_no_fence(cute::Int<kNumHeads>{}, tmem_addr, accum);
                            cutlass::arch::fence_view_async_tmem_load();
                        } else {
                            tmem_load_no_fence(cute::Int<kNumHeads / 2>{}, tmem_addr, accum);
                            cutlass::arch::fence_view_async_tmem_load();
                            tmem_load_no_fence(cute::Int<kNumHeads / 2>{}, tmem_addr + kNumHeads / 2, accum + kNumHeads / 2);
                            cutlass::arch::fence_view_async_tmem_load();
                        }""",
    ),
]

# Stock symbols the fork must not redefine: everything except the core impl is
# reused from the included stock header, so the copied region is trimmed to the
# core impl alone.
REGION_START = "// Shared device core parameterized by dtype and scheduler geometry/addressing"
REGION_END = "// Unified contiguous-KV entry for both FP4 and FP8, selected by `kIsFP4`"


def generate(source: Path, out: Path) -> int:
    text = source.read_text()
    digest = hashlib.sha256(text.encode()).hexdigest()

    start = text.find(REGION_START)
    end = text.find(REGION_END)
    if start < 0 or end < 0 or end <= start:
        print("cannot locate the core-impl region in the stock header", file=sys.stderr)
        return 1
    region = text[start:end]

    for description, anchor, replacement in EDITS:
        count = region.count(anchor)
        if count != 1:
            print(
                f"edit {description!r}: anchor matched {count} times, expected 1",
                file=sys.stderr,
            )
            return 1
        region = region.replace(anchor, replacement)

    out.write_text(BANNER.format(header=HEADER, digest=digest) + region + FOOTER)
    print(f"wrote {out} ({len(region.splitlines())} forked lines)")
    print(f"stock source sha256: {digest}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--deep-gemm-include",
        type=Path,
        default=None,
        help="defaults to the installed deep_gemm include directory",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent
        / "infini_kernel_glm52_index_score_kernel.cuh",
    )
    args = parser.parse_args()

    include = args.deep_gemm_include
    if include is None:
        import importlib.util

        spec = importlib.util.find_spec("deep_gemm")
        if spec is None or not spec.origin:
            print("deep_gemm is not importable", file=sys.stderr)
            return 1
        include = Path(spec.origin).parent / "include"
    return generate(include / HEADER, args.out)


if __name__ == "__main__":
    raise SystemExit(main())
