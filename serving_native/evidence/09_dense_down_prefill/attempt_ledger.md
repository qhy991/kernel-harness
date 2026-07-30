# Task 09 attempt ledger

Every attempt is retained, including setup and profiler failures that produced
no citable latency.

| Attempt | Hypothesis or action | Result and decision |
| --- | --- | --- |
| Warm start | Audit Task 07, Task 08, Task 02, Task 30, current source, environment, and `brief.py` before editing. | Valid standalone reachability, fixed-dimension precedent, two-SM proof pattern, and staged-veto rules were continued; grouped W2 evidence was not relabeled. |
| A1 setup 1 | Bind a task-local DeepGEMM cache and compare dynamic with fixed NK. | The first cache resolver assumed a flat JIT cache although DeepGEMM nested it; stopped before timing and fixed by `ffa463d`. |
| A1 setup 2 | Re-run after binding only `DG_JIT_CACHE_DIR`. | SGLang rebound DeepGEMM from `SGLANG_DG_CACHE_DIR`; stopped before timing and made both cache variables fail-closed in `ed3386d`. |
| A1 fixed NK | Compile and bind the exact fixed-NK cubin, then run three 50-pair series. | Correct and identity-neutral, but every series failed the four-estimator 1.03 gate; reject. |
| A1 fixed MNK | After immutable M4096 proof, compile and bind exact fixed-MNK. | Correct and identity-neutral, but every series failed; reject. |
| A1 tile/stage | Consider one resource-justified per-call mutation. | Not compiled: fixed dimensions showed no stable headroom and the generated stock resource model named no justified bounded change. |
| A0 setup | Reuse the production dynamic down cubin across exact boundaries. | Initial probe found no newly generated down directory because gate-up/down shared the same source/key; stopped before timing and explicitly bound verified reuse in `a997dca`. |
| A0 final | Measure leaf, BF16 apply, complete shared MLP, and local merge identity. | All twelve series neutral in `[0.97,1.03]`; harness accepted. External checkpoint overlap remained explicitly unreached. |
| B1 build | Build fixed CUTLASS 4.2.1 two-SM `256x128x128` and `256x256x128` overall tiles. | Both bitwise correct with direct packed-scale/BF16 ABI and genuine two-SM execution. No third material variant was built. |
| B1 preliminary | Run the bounded portfolio before profiler packaging. | Both variants decisively slower; preserved as supporting evidence, not the final paired claim. |
| B1 profiler try 1 | Keep paired timing and Nsys capture in one lock using an NVTX capture trigger. | Paired timing completed, but the trigger produced no report; retain as tooling failure and do not cite profiler output. |
| Nsys try 2 | Run a standalone final capture command. | Probe passed but no `.nsys-rep` appeared; retain as tooling failure. |
| B1 authoritative plus Nsys | Run identity, both three-by-50-pair variants, and process-lifetime Nsys capture in one scheduler wrapper. | Same physical GPU throughout; paired result rejected both variants and Nsys produced a valid qualitative capture. This is the authoritative B1 decision. |
| Correctness expansion | Add all distributions, scale groups/bytes, faults, independent graphs, merge, poison, stream, and immutability checks. | Final matrix passed bitwise for stock/A1/B1 where applicable. |
| Binary audit 1 | Bind PTX/SASS/resources using generic Blackwell marker matching. | Passed basic mechanism checks but undercounted CLC/barrier spellings; superseded after expanding exact SASS recognition in `05c8a83`. |
| Binary audit final | Audit the authoritative A0/A1/B1 cubins and measured CUTLASS module. | Passed PTX, SASS, ELF, resource, symbol, and graph geometry checks. |
| Authoritative re-audit invocation 1 | Rebind the final B1 stock cubin. | Passed `_C.so` instead of the package root, causing `_C.so/include` compilation failure before evidence; rerun in a fresh directory. |
| Authoritative re-audit invocation 2 | Use the verified DeepGEMM package root. | Passed and bound stock cubin `44868f…`, B1 module `f7ef56…`, and all exact SASS/resource evidence. |
| Evidence packaging 1 | Close raw results, source provenance, disassembly, Nsys, and manifests from a clean committed head. | Stopped before copying artifacts because the packager expected singular `cluster` instead of the audit schema's `clusters`; corrected the fail-closed assertion and reran from a new clean commit. |
| B1 refinement / NCU | Consider the one allowed post-correctness refinement. | Not eligible: best pooled B1 result was at most `0.607983x`, far outside the within-3% window; no concrete NCU promotion question remained. |

No failed attempt changed SGLang production dispatch. Cache-only superseded
artifacts remain under the task-local cache and are not promoted by this
bundle.
