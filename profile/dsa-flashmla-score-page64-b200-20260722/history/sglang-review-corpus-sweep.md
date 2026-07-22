# SGLang review corpus sweep

- Filters: paths=['python/sglang/srt/layers/attention/dsa_backend.py', 'sgl-kernel', 'csrc/sm100/decode/head64/kernel.cuh'] queries=['cuda graph', 'flashmla', 'sparse attention', 'fp8', 'fallback', 'benchmark'] category=- kind=-
- Scanned **32639** threads in segments of 2000; matched **268** threads across **112** PRs, **465** human comments.

## Aggregate over ALL matches
- By type: inline_review_thread (268)
- By category: gpu-kernel (268), models-quant (174), performance (98), tests-ci (79), correctness (66), memory-cache (61), style-maintainability (50), build-deps (41), docs-examples (35), distributed-concurrency (30), api-compat (10), observability (7)
- Top paths: sgl-kernel/csrc/gemm/per_token_quant_fp8.cu (19), sgl-kernel/csrc/cutlass_extensions/gemm/fp8_gemm_sm90_dispatch.cuh (12), sgl-kernel/CMakeLists.txt (10), sgl-kernel/csrc/cpu/decode.cpp (9), sgl-kernel/csrc/musa/moe_gemv_swiglu.mu (9), sgl-kernel/csrc/gemm/fp8_gemm_kernel.cu (8), sgl-kernel/src/sgl-kernel/csrc/per_token_group_quant_fp8.cu (6), sgl-kernel/src/sgl-kernel/csrc/fp8_gemm_kernel.cu (5), sgl-kernel/benchmark/bench_moe_align_block_size.py (5), sgl-kernel/csrc/moe/fp8_blockwise_moe_kernel.cu (5), sgl-kernel/python/sgl_kernel/gemm.py (5), sgl-kernel/setup.py (4)
- Top reviewers: BBuf (78), mingfeima (39), yuan-luo (38), HydraQYH (37), zhyncs (23), yiakwy-xpu-ml-framework-team (21), hebiao064 (17), alexnails (16), HaiShaw (13), Alcanderian (13), ispobock (10), fzyzcjy (10)
- By PR year: 2025 (212), 2026 (55), 2024 (1)

## Top 20 most relevant review threads (read and summarize these)

### PR #25532: [fp8] SM90 swap-AB scaled_mm dispatch (~1.16x kernel geomean, +5.8-18.5% end-to-end)
- Type: `inline_review_thread` | Path: `sgl-kernel/csrc/cutlass_extensions/gemm/fp8_gemm_sm90_dispatch.cuh`
- Categories: `tests-ci, performance, gpu-kernel, memory-cache, models-quant` | Hit terms: `fp8, fallback, benchmark`
- Link: https://github.com/sgl-project/sglang/pull/25532#discussion_r3269055979
```diff
@@ -0,0 +1,559 @@
+// Adapted from
+// https://github.com/vllm-project/vllm/blob/16bff144be6739c9f773968ace0b9cd239f67f19/csrc/quantization/cutlass_w8a8/c3x/scaled_mm_sm90_fp8_dispatch.cuh
+
+#pragma once
+
+#include "cutlass_extensions/common.hpp"
+#include "cutlass_extensions/epilogue/scaled_mm_epilogues_c3x.hpp"
+#include "cutlass_extensions/gemm/cutlass_gemm_caller.cuh"
+
+using namespace c...
```
- **kaixih**: So, for all m>128, we now use `Cutlass3xGemmDefault`. But main had separate SM90 configs for 128 < m <= 256 and 256 < m <= 1024 with different tile/cluster choices. Is this intentional and do we have benchmark evidence?
- **yuan-luo**: Ran bench_fp8_gemm on Llama-3.3-70B-Instruct shapes ((K, N) = (8192, 10240) / (8192, 8192) / (8192, 57344) / (28672, 8192)) at M ∈ {256, 512, 1024, 2048}, comparing this PR's single Cutlass3xGemmDefault config against main's three sub-bucketed configs. H200, bf16 out, per-token+per-channel scale, triton.do_bench_cud...
- _relevance: 17.4_

### PR #11737: support cutlass fp4 kernel in sm120
- Type: `inline_review_thread` | Path: `sgl-kernel/csrc/gemm/nvfp4_scaled_mm_kernels.cu`
- Categories: `correctness, tests-ci, gpu-kernel, distributed-concurrency, api-compat, models-quant, style-maintainability` | Hit terms: `cuda graph, fp8`
- Link: https://github.com/sgl-project/sglang/pull/11737#discussion_r2443669649
```diff
@@ -267,6 +359,85 @@ void runGemm(
   CUTLASS_CHECK(gemm.run(arguments, workspace.data_ptr(), stream));
 }
 
+// SM120 specific args_from_options function
+template <typename Gemm>
+typename Gemm::Arguments args_from_options_sm120(
+    at::Tensor& D,
+    at::Tensor const& A,
+    at::Tensor const& B,
+    at::Tensor const& A_sf,
+    at::Tensor const& B_sf,
+    torch::Tensor const& alpha,
+...
```
- **HydraQYH**: Is dynamically obtaining the workspace size compatible with CUDA Graph?
- **AichenF**: CUDA graph fails when the batch size is less than or equal to 16. I am not sure if this is related to the workspace, but when the batch size is larger, CUDA graph can be captured normally
- **HydraQYH**: Perhaps we can turn the `workspace` into a parameter passed in by the user. Like this: https://github.com/sgl-project/sglang/blob/da5bde4d161901c2703b2a070e01d92343e9fa76/sgl-kernel/csrc/moe/fp8_blockwise_moe_kernel.cu#L668
Could you please help try to see if this can solve the CUDA Graph problem?
- **AichenF**: I tested using CUDA Graph on this kernel alone, and it works correctly.
- _relevance: 15.3_

### PR #7278: Add CUTLASS FP8 Blockscale MoE kernel for Hopper architecture
- Type: `inline_review_thread` | Path: `sgl-kernel/csrc/moe/fp8_blockwise_moe_kernel.cu`
- Categories: `tests-ci, performance, gpu-kernel, models-quant` | Hit terms: `fp8, benchmark`
- Link: https://github.com/sgl-project/sglang/pull/7278#discussion_r2225518835
```diff
@@ -120,8 +120,10 @@ void launch_sm90_fp8_blockwise_scaled_group_mm(
       reinterpret_cast<typename ScheduleConfig::LayoutSFB*>(layout_sfb.data_ptr())};
 
   cutlass::KernelHardwareInfo hw_info;
+  // TODO(qiyuhang): get device_id by cudaGetDevice
   hw_info.device_id = 0;
-  hw_info.sm_count = 132;
+  // TODO(qiyuhang): get sm_count by cudaGetDeviceProperties
+  hw_info.sm_count = 78;    //...
```
- **yuan-luo**: This kernel sm_count configuration is not good in H800.
```
$python3 sgl-kernel/benchmark/bench_fp8_blockwise_group_gemm.py

Benchmark: expected_m_per_group=128, n=512, k=7168, num_groups=256
deepgemm: 493.7056064605713 us
cutlass: 460.3487968444824 us

Benchmark: expected_m_per_group=256, n=512, k=7168, num...
- **HydraQYH**: @yuan-luo What is the SM Count on H800? It seems that this may be caused by load imbalance. We have some engineers working on optimizing load balancing. Since I lack the H800 machine, could you please provide me with an ncu report?
- **HydraQYH**: @yuan-luo We use SM Count as the number of CTAs. I checked and found that H800 has 144 SM Cores, the same as H100. In the second and fourth configurations, there are only (256/128)*(512/128)*256 = 2048 Output Tiles. 2048 / 144 = 14.22 The last stage may only enable 20% of the SM Cores. I guess this may be the cause...
- **yuan-luo**: @HydraQYH I'm working on a related PR about FP8 MoE kernel for Hopper. Will update and relate with this PR later on.
- _relevance: 14.9_

### PR #3702: [ROCm] Enable per token group quant fp8 in amd
- Type: `inline_review_thread` | Path: `sgl-kernel/benchmark/bench_per_token_group_quant_fp8.py`
- Categories: `correctness, tests-ci, performance, gpu-kernel, models-quant` | Hit terms: `fp8, benchmark`
- Link: https://github.com/sgl-project/sglang/pull/3702#discussion_r1967160518
```diff
@@ -81,7 +81,11 @@ def triton_per_token_group_quant_fp8(
     assert x.is_contiguous(), "`x` is not contiguous"
 
     finfo = torch.finfo(dtype)
-    fp8_max = finfo.max
+
+    if is_hip_:
+        fp8_max = 224
+    else:
+        fp8_max = finfo.max
```
- **HaiShaw**: Can you make an FP8_E4M3_MAX global (outside of functions), and refer to it later?
- **yiakwy-xpu-ml-framework-team**: Sorry for late reply. I have been working on MLA related function since yesterday. 

Sure. I can put it inside "sglang.srt.utils" so that it comes with "_is_hip". 

Does it sounds good ?

Also, can I make it in later PR, since this modification may be out of scope this PR? I will fix it as you suggested
- **yiakwy-xpu-ml-framework-team**: Done.

FYI, https://github.com/sgl-project/sglang/pull/3959
- _relevance: 14.5_

### PR #25532: [fp8] SM90 swap-AB scaled_mm dispatch (~1.16x kernel geomean, +5.8-18.5% end-to-end)
- Type: `inline_review_thread` | Path: `sgl-kernel/csrc/cutlass_extensions/gemm/fp8_gemm_sm90_dispatch.cuh`
- Categories: `correctness, tests-ci, gpu-kernel, models-quant` | Hit terms: `fp8, fallback`
- Link: https://github.com/sgl-project/sglang/pull/25532#discussion_r3266574624
```diff
@@ -0,0 +1,511 @@
+// Adapted from
+// https://github.com/vllm-project/vllm/blob/16bff144be6739c9f773968ace0b9cd239f67f19/csrc/quantization/cutlass_w8a8/c3x/scaled_mm_sm90_fp8_dispatch.cuh
+
+#pragma once
+
+#include "cutlass_extensions/common.hpp"
+#include "cutlass_extensions/epilogue/scaled_mm_epilogues_c3x.hpp"
+#include "cutlass_extensions/gemm/cutlass_gemm_caller.cuh"
+
+using namespace c...
```
- **BBuf**: The argument order `(b_scales, a_scales)` vs `(a_scales, b_scales)` is currently selected at the dispatcher call site based on whether the bucket is a swap-AB bucket. This is a latent footgun — adding a new swap-AB bucket and copy-pasting from a non-swap bucket will silently produce wrong outputs (the test set still...
- **yuan-luo**: Good catch. Thanks. This is fixed now. Added a `cutlass_gemm_caller_sm90_fp8_scaled` wrapper that takes scales in the canonical (a_scales, b_scales) order and applies the swap internally via if constexpr (Gemm::swap_ab).
- _relevance: 14.4_

### PR #25532: [fp8] SM90 swap-AB scaled_mm dispatch (~1.16x kernel geomean, +5.8-18.5% end-to-end)
- Type: `inline_review_thread` | Path: `sgl-kernel/csrc/cutlass_extensions/gemm/fp8_gemm_sm90_dispatch.cuh`
- Categories: `tests-ci, gpu-kernel, models-quant` | Hit terms: `fp8, fallback`
- Link: https://github.com/sgl-project/sglang/pull/25532#discussion_r3266711879
```diff
@@ -0,0 +1,511 @@
+// Adapted from
+// https://github.com/vllm-project/vllm/blob/16bff144be6739c9f773968ace0b9cd239f67f19/csrc/quantization/cutlass_w8a8/c3x/scaled_mm_sm90_fp8_dispatch.cuh
+
+#pragma once
+
+#include "cutlass_extensions/common.hpp"
+#include "cutlass_extensions/epilogue/scaled_mm_epilogues_c3x.hpp"
+#include "cutlass_extensions/gemm/cutlass_gemm_caller.cuh"
+
+using namespace c...
```
- **BBuf**: For `M64_N1280` with `TileN=16` and `ClusterShape<_1, _4, _1>` in swap mode, the number of CTAs along kernel-N is `ceil(M_orig / 16) ∈ {2, 3, 4}` for `M_orig ∈ (16, 64]`. This is not always a multiple of `cluster_n=4`. 

Could you (a) confirm what `gemm_op.can_implement(...)` returns for `M_orig=17, 20, 48` etc., an...
- **yuan-luo**: Good question. Both verified:
(a) gemm_op.can_implement(args) returns Status::kSuccess for M_orig ∈ {17, 20, 33, 48} with N ≤ 1280 routing to M64_N1280 (tile_N=16, cluster_N=4).
 (b) Extended test_accuracy_sm90_swap_ab to include M ∈ {20, 33, 48} × N ∈ {128, 1024, 1280} (9 new shapes × bf16/fp16 × bias/no-bias = 3...
- _relevance: 14.4_

### PR #25532: [fp8] SM90 swap-AB scaled_mm dispatch (~1.16x kernel geomean, +5.8-18.5% end-to-end)
- Type: `inline_review_thread` | Path: `sgl-kernel/csrc/cutlass_extensions/gemm/fp8_gemm_sm90_dispatch.cuh`
- Categories: `gpu-kernel, models-quant, style-maintainability` | Hit terms: `fp8, fallback`
- Link: https://github.com/sgl-project/sglang/pull/25532#discussion_r3266741999
```diff
@@ -0,0 +1,511 @@
+// Adapted from
+// https://github.com/vllm-project/vllm/blob/16bff144be6739c9f773968ace0b9cd239f67f19/csrc/quantization/cutlass_w8a8/c3x/scaled_mm_sm90_fp8_dispatch.cuh
+
+#pragma once
+
+#include "cutlass_extensions/common.hpp"
+#include "cutlass_extensions/epilogue/scaled_mm_epilogues_c3x.hpp"
+#include "cutlass_extensions/gemm/cutlass_gemm_caller.cuh"
+
+using namespace c...
```
- **BBuf**: Nits: `M16_N8192` (and `M32_N8192`, `M64_N8192`) is misleading — the dispatcher routes any `n > 1280` here, not just `n=8192`. Could you rename to `M16_largeN` / `M16_smallN` (or `M16_NgtThr / M16_NleThr` with a static constexpr int `kNThreshold = 1280`;)? Same for the `M128_smallN` / M128` pair (consistent naming w...
- **yuan-luo**: Fine. Updated and renamed.
- _relevance: 14.4_

### PR #25532: [fp8] SM90 swap-AB scaled_mm dispatch (~1.16x kernel geomean, +5.8-18.5% end-to-end)
- Type: `inline_review_thread` | Path: `sgl-kernel/csrc/cutlass_extensions/gemm/fp8_gemm_sm90_dispatch.cuh`
- Categories: `gpu-kernel, models-quant, docs-examples` | Hit terms: `fp8, fallback`
- Link: https://github.com/sgl-project/sglang/pull/25532#discussion_r3266748127
```diff
@@ -0,0 +1,511 @@
+// Adapted from
+// https://github.com/vllm-project/vllm/blob/16bff144be6739c9f773968ace0b9cd239f67f19/csrc/quantization/cutlass_w8a8/c3x/scaled_mm_sm90_fp8_dispatch.cuh
+
+#pragma once
+
+#include "cutlass_extensions/common.hpp"
+#include "cutlass_extensions/epilogue/scaled_mm_epilogues_c3x.hpp"
+#include "cutlass_extensions/gemm/cutlass_gemm_caller.cuh"
+
+using namespace c...
```
- **BBuf**: Why we choose 1280? Any comment can be added?
- **yuan-luo**: Added comment for choosing 1280.
- _relevance: 14.4_

### PR #25532: [fp8] SM90 swap-AB scaled_mm dispatch (~1.16x kernel geomean, +5.8-18.5% end-to-end)
- Type: `inline_review_thread` | Path: `sgl-kernel/benchmark/bench_fp8_gemm_swap_ab.py`
- Categories: `tests-ci, performance, gpu-kernel, models-quant, style-maintainability` | Hit terms: `fp8, benchmark`
- Link: https://github.com/sgl-project/sglang/pull/25532#discussion_r3266784439
```diff
@@ -0,0 +1,100 @@
+"""Targeted benchmark for the SM90 FP8 swap-AB dispatch path.
```
- **BBuf**: Should we match benchmark file's style with sglang sgl-kernel benchmark?
- **yuan-luo**: Done. Rewrote bench_fp8_gemm_swap_ab.py to match bench_fp8_gemm.py's style.
- _relevance: 14.4_

### PR #3047: support w8a8 fp8 kernel with CUTLASS
- Type: `inline_review_thread` | Path: `sgl-kernel/benchmark/bench_fp8_gemm.py`
- Categories: `tests-ci, performance, gpu-kernel, models-quant, build-deps` | Hit terms: `fp8, benchmark`
- Link: https://github.com/sgl-project/sglang/pull/3047#discussion_r1925063068
```diff
@@ -0,0 +1,63 @@
+import torch
+import torch.nn.functional as F
+import triton
+from sgl_kernel import fp8_scaled_mm as sgl_scaled_mm
+from vllm._custom_ops import cutlass_scaled_mm as vllm_scaled_mm
+from vllm._custom_ops import scaled_fp8_quant as vllm_scaled_fp8_quant
+
+
+@triton.testing.perf_report(
```
- **BBuf**: Can we add a CuBlas version to compare, refer to https://github.com/vllm-project/vllm/blob/main/benchmarks/cutlass_benchmarks/w8a8_benchmarks.py .
- **HandH1998**: I didn't find a cublas version in the vllm link. I think it is not easy to add a cuBLAS version from scratch?
- _relevance: 14.1_

### PR #3786: [quant kernel] sgl-kernel support per_tensor_quant fp8
- Type: `inline_review_thread` | Path: `sgl-kernel/benchmark/bench_per_tensor_quant_fp8.py`
- Categories: `tests-ci, performance, gpu-kernel, memory-cache, models-quant` | Hit terms: `fp8, benchmark`
- Link: https://github.com/sgl-project/sglang/pull/3786#discussion_r1982827380
```diff
@@ -0,0 +1,98 @@
+import itertools
+import math
+from typing import Any, Dict, List, Optional, Tuple
+
+import numpy as np
+import torch
+import triton
+import triton.testing
+from sgl_kernel import sgl_per_tensor_quant_fp8
+from vllm import _custom_ops as ops
+
+from sglang.srt.utils import get_device_core_count, get_device_name, is_hip
+
+is_hip_ = is_hip()
+fp8_type_ = torch.float8_e4m3fnuz...
```
- **hebiao064**: I am little bit confused about this.

shouldn't it be `seq_len` and `hidden_size` or `embedding_size`?
- **BBuf**: If both `seq_length` and `hidden_size` are relatively small, the performance of the two kernels is actually quite similar because this is a memory-bound operation. Only when the input size increases can the difference in performance be observed. Therefore, I set `hidden_size=4096` and then varied `seq_length` and `h...
- _relevance: 14.1_

### PR #3786: [quant kernel] sgl-kernel support per_tensor_quant fp8
- Type: `inline_review_thread` | Path: `sgl-kernel/src/sgl-kernel/csrc/gemm/per_tensor_quant_fp8.cu`
- Categories: `correctness, tests-ci, performance, gpu-kernel, models-quant` | Hit terms: `fp8, benchmark`
- Link: https://github.com/sgl-project/sglang/pull/3786#discussion_r1982903235
```diff
@@ -0,0 +1,163 @@
+#include <ATen/cuda/CUDAContext.h>
+#include <c10/util/Float8_e4m3fn.h>
+
+#include <cmath>
+#include <cub/block/block_reduce.cuh>
+#include <flashinfer/vec_dtypes.cuh>
+
+#include "utils.h"
+
+#define WARP_SIZE 32
+
+#ifndef USE_ROCM
+#include <c10/util/Float8_e4m3fn.h>
+using FP8_TYPE = c10::Float8_e4m3fn;
+C10_HOST_DEVICE constexpr auto FP8_E4M3_MAX = std::numeric_limits<F...
```
- **yiakwy-xpu-ml-framework-team**: Great job! But this line may not work in some AMD chip (gfx904), so I suggest add some defensive lines:

```suggestion
#ifdef HIP_FP8_TYPE_FNUZ
  return __hip_cvt_float_to_fp8(fval, __HIP_SATFINITE, __HIP_E4M3_FNUZ);
#else
# error "__hip_cvt_float_to_fp8 is not supported in this processor (arch < gfx942)."
#e...
- **BBuf**: I'm not sure if this is a long-tail requirement, but the cast logic here currently remains consistent with vllm.
- _relevance: 14.1_

### PR #4089: Add sgl_per_token_quant_fp8
- Type: `inline_review_thread` | Path: `sgl-kernel/benchmark/bench_per_token_quant_fp8.py`
- Categories: `tests-ci, performance, gpu-kernel` | Hit terms: `fp8, benchmark`
- Link: https://github.com/sgl-project/sglang/pull/4089#discussion_r1982857783
```diff
@@ -0,0 +1,98 @@
+import itertools
+from typing import Optional, Tuple
+
+import torch
+import triton
+import triton.testing
+from sgl_kernel import sgl_per_token_quant_fp8
+from vllm import _custom_ops as ops
+
+from sglang.srt.utils import is_hip
+
+is_hip_ = is_hip()
+fp8_type_ = torch.float8_e4m3fnuz if is_hip_ else torch.float8_e4m3fn
+
+
+def vllm_dynamic_per_token_quant_fp8(
+    input:...
```
- **BBuf**: Delete `is_static` related lines.
- **hebiao064**: deleted
- _relevance: 14.1_

### PR #6394: feat(kernel): fuse silu_and_mul with group quant fp8
- Type: `inline_review_thread` | Path: `sgl-kernel/benchmark/bench_silu_and_mul_per_token_group_quant_fp8.py`
- Categories: `correctness, tests-ci, performance, gpu-kernel, memory-cache, models-quant` | Hit terms: `fp8, benchmark`
- Link: https://github.com/sgl-project/sglang/pull/6394#discussion_r2098632689
```diff
@@ -0,0 +1,192 @@
+import itertools
+from typing import Optional
+
+import torch
+import triton.testing
+from sgl_kernel import (
+    sgl_per_token_group_quant_fp8,
+    sgl_silu_and_mul_per_token_group_quant_fp8,
+    silu_and_mul,
+)
+
+num_tokens_range = [2**i for i in range(2, 15)]
+hidden_dim_range = [2**i for i in range(7, 14)]
+configs = list(itertools.product(num_tokens_range, hidden_d...
```
- **Alcanderian**: `out` tensor is allocated but unused
- **tanruixiang**: Fixed, thank you very much for your help.
- _relevance: 14.1_

### PR #6545: refactor apply_w8a8_block_fp8_linear in fp
- Type: `inline_review_thread` | Path: `sgl-kernel/benchmark/bench_fp8_blockwise_gemm.py`
- Categories: `correctness, tests-ci, performance, gpu-kernel, models-quant, style-maintainability` | Hit terms: `fp8, benchmark`
- Link: https://github.com/sgl-project/sglang/pull/6545#discussion_r2107755555
```diff
@@ -9,7 +9,9 @@
 from sgl_kernel import fp8_blockwise_scaled_mm
 from vllm._custom_ops import cutlass_scaled_mm as vllm_scaled_mm
 
-from sglang.srt.layers.quantization.fp8_kernel import w8a8_block_fp8_matmul
+from sglang.srt.layers.quantization.fp8_kernel import (
+    w8a8_block_fp8_matmul_gemm as w8a8_block_fp8_matmul,
```
- **Alcanderian**: Is `w8a8_block_fp8_matmul_gemm` typo?
- **ChangyiYang**: sry fix that!
- _relevance: 14.1_

### PR #6545: refactor apply_w8a8_block_fp8_linear in fp
- Type: `inline_review_thread` | Path: `sgl-kernel/benchmark/bench_fp8_blockwise_gemm.py`
- Categories: `tests-ci, performance, gpu-kernel, models-quant, style-maintainability` | Hit terms: `fp8, benchmark`
- Link: https://github.com/sgl-project/sglang/pull/6545#discussion_r2108112572
```diff
@@ -9,7 +9,9 @@
 from sgl_kernel import fp8_blockwise_scaled_mm
 from vllm._custom_ops import cutlass_scaled_mm as vllm_scaled_mm
 
-from sglang.srt.layers.quantization.fp8_kernel import w8a8_block_fp8_matmul
+from sglang.srt.layers.quantization.fp8_kernel import (
+    w8a8_block_fp8_matmul_deepgemm as w8a8_block_fp8_matmul,
```
- **Alcanderian**: ```suggestion
    w8a8_block_fp8_matmul_triton as w8a8_block_fp8_matmul,
```
Ref: [this line](https://github.com/sgl-project/sglang/pull/6545/files#diff-30c0296c13657392b6438f93c0ac211d99b4f18e3aa87a5db4d893b3d667aa40R135)
- _relevance: 13.7_

### PR #3702: [ROCm] Enable per token group quant fp8 in amd
- Type: `inline_review_thread` | Path: `sgl-kernel/benchmark/bench_per_token_group_quant_fp8.py`
- Categories: `correctness, tests-ci, performance, gpu-kernel, models-quant, docs-examples` | Hit terms: `fp8, benchmark`
- Link: https://github.com/sgl-project/sglang/pull/3702#discussion_r1967160899
```diff
@@ -127,7 +131,11 @@ def sglang_per_token_group_quant_fp8(
     assert x.is_contiguous(), "`x` is not contiguous"
 
     finfo = torch.finfo(dtype)
-    fp8_max = finfo.max
+
+    if is_hip_:
+        fp8_max = 224
+    else:
+        fp8_max = finfo.max
```
- **HaiShaw**: Same as previous comment.
- _relevance: 13.2_

### PR #3267: support blockwise fp8 matmul kernel
- Type: `inline_review_thread` | Path: `sgl-kernel/benchmark/bench_fp8_blockwise_gemm.py`
- Categories: `tests-ci, performance, gpu-kernel, models-quant` | Hit terms: `fp8, benchmark`
- Link: https://github.com/sgl-project/sglang/pull/3267#discussion_r1939168732
```diff
@@ -0,0 +1,175 @@
+import argparse
+import copy
+import itertools
+
+import torch
+import triton
+from sgl_kernel import fp8_blockwise_scaled_mm
+from vllm._custom_ops import cutlass_scaled_mm as vllm_scaled_mm
+
+
+def to_int8(tensor: torch.Tensor) -> torch.Tensor:
+    return torch.round(tensor.clamp(min=-128, max=127)).to(dtype=torch.int8)
+
+
+WEIGHT_SHAPES = {
```
- **zhyncs**: I think DeepSeek V3 is sufficient, other models use per-tensor FP8, so we don't need a benchmark in that form.
- _relevance: 12.7_

### PR #4396: [Quant Kernel] refactored per token group quant fp8 to support int8 up-to 2x faster
- Type: `inline_review_thread` | Path: `sgl-kernel/benchmark/bench_per_token_group_quant_8bit.py`
- Categories: `correctness, tests-ci, performance, gpu-kernel, models-quant` | Hit terms: `fp8, benchmark`
- Link: https://github.com/sgl-project/sglang/pull/4396#discussion_r1995689090
```diff
@@ -0,0 +1,116 @@
+import itertools
+
+import torch
+import triton
+from sgl_kernel import sgl_per_token_group_quant_8bit
+
+from sglang.srt.layers.quantization.fp8_kernel import per_token_group_quant_fp8
+from sglang.srt.layers.quantization.int8_kernel import per_token_group_quant_int8
+
+
+def sglang_per_token_group_quant_8bit(
+    x: torch.Tensor,
+    group_size: int,
+    dtype: torch.dty...
```
- **BBuf**: ```suggestion
        print(f"✅ {dtype} implementations match")
```
- **zcnrex**: Thanks updated
- _relevance: 12.6_

### PR #4197: Minor improvement to per_tensor_quant_fp8
- Type: `inline_review_thread` | Path: `sgl-kernel/src/sgl-kernel/csrc/gemm/per_tensor_quant_fp8.cu`
- Categories: `tests-ci, gpu-kernel` | Hit terms: `cuda graph, fp8`
- Link: https://github.com/sgl-project/sglang/pull/4197#discussion_r1986028194
```diff
@@ -125,12 +121,9 @@ void sgl_per_tensor_quant_fp8(torch::Tensor input, torch::Tensor output_q, torch
       per_tensor_absmax_kernel<scalar_t><<<grid, block, 0, stream>>>(
           static_cast<scalar_t*>(input.data_ptr()), static_cast<float*>(output_s.data_ptr()), num_elements);
     }
-
+    float scale_val = 1.0f / (*static_cast<float*>(output_s.data_ptr()));
```
- **yiakwy-xpu-ml-framework-team**: This sentence broken cuda graph. Since it assumes synchronization in host. But synchroniation is not allowed in cuda graph, which leads to broken e2e test.

Corupted data will be read. This is UB.
- _relevance: 12.2_

