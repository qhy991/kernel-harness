# Task 08 bounded attempt ledger

| Attempt | Hypothesis and exact delta | Evidence and outcome | Decision |
| --- | --- | --- | --- |
| Preflight | Exact current bases, B200/toolchain/disk, frozen TP8/DP8/EP8 metadata and standalone shared route | Passed environment/resource and source-mode records; checkpoint/TP8 allocation unavailable | Proceed with exact-ABI local work; external lane retained only as future documentation |
| A1 NK | Current-source DeepGEMM dynamic dimensions versus `compiled_dims="nk"` only | Correct; every series has at least one estimator below 1.03 | Reject |
| A1 MNK | Exact immutable M4096/N4096/K6144 `compiled_dims="mnk"` | Correct; every series fails the four-estimator gate | Reject; no compiled-dimension replacement |
| B1 128 | Genuine CUTLASS 4.2.1 two-SM 128x128x128 per-CTA, packed scales direct | Bitwise correct; one live graph node, cluster 2x1x1, final group-2 binary | Retain as bounded feasibility evidence |
| B1 256 | Genuine CUTLASS 4.2.1 two-SM 128x256x128 per-CTA, packed scales direct | Bitwise correct and selected for final timing; leaf 0.429269–0.454791x pooled | Reject as decisively slower |
| B2 raw FP32 epilogue | Reuse A, disjoint gate/up TMEM, perform SwiGLU directly from FP32 accumulators | One of 8,388,608 elements violated strict result; `calc_diff=6.116e-6` exceeded `5e-6` | Reject and preserve under superseded evidence |
| B2 stock-semantic epilogue | Add only the required in-register BF16 round trip before FP32 SwiGLU; no global intermediate/helper | Bitwise correct, one live clustered kernel, full fault/downstream gate passes; enlarged boundary 0.737638–0.751132x pooled | Reject as slower |
| Initial PDL-false pass | Standalone modules retained library default false | Correct but not production-fidelity because SGLang defaults PDL=true | Archive under `attempts/pdl_false`; never cite for final performance |
| Final production-PDL pass | Initialize stock and candidate once to true; CUTLASS uses `launch_with_pdl=true` | All semantic/binary gates pass; all B1/B2 performance series fail | Authoritative terminal pass |
| B3 refinements | One alternative allowed only if within 3% or profiling identifies a concrete limiter | B1 and B2 are far outside the eligibility window; paired evidence already answers replacement viability | Not eligible; no broad tuning and no NCU |

No candidate-to-candidate improvement was used to rescue a stock-relative
failure. No scale transform, allocation, workspace, copy, physical transpose,
global SM/TC mutation, JIT-policy sweep, faster wrapper, or post-selection
stock fallback was introduced.
