# Task 28 attempt ledger

| Attempt | Exact delta / denominator | Correctness | Performance result | Decision and why |
| --- | --- | --- | --- | --- |
| Preflight | Required KH/SGLang bases; pinned DeepGEMM post1; task-local caches; AUTO route and endpoint trace | Pass | Not timed | Continue. Four B200s, sm_100, CUDA 13.2, NCU 2026.1.1, 45.76 GiB free at final audit. |
| Endpoint retention | Retain the endpoint already written by production `ep_scatter` through `DeepGemmRunnerInput` | Exact FP8/int32 payload and poisoned gaps on fixed plus adversarial distributions | No added launch/copy | Productized default-off route. |
| Identity control | Separately loaded stock-source row-map DSO versus stock row-map DSO | Pass | Aggregate 1.00000x pooled / 1.00140x balanced / 1.00000x AB / 1.00280x BA | Fair same-process control; no delegation or silent fallback. |
| Production effect | Pinned stock row map versus separately loaded stock-source PSUM | Pass | Leaf aggregate 1.05237x / 1.05191x / 1.05004x / 1.05378x; every estimator in every series >=1.03 | Advance PSUM to source and region gates. |
| Source attempt | Stock-source PSUM versus XOR-source PSUM; only packed-scale transpose changed | Pass | Aggregate 0.98649x / 0.98655x / 0.98642x / 0.98667x | Reject XOR. It regressed all aggregate estimators and no series passed. |
| Containing region | Stock W13 row map versus PSUM W13; identical activation/packed quant and pinned-stock W2 | Pass | Aggregate 1.03161x / 1.03148x / 1.03057x / 1.03239x, but series 2 AB was 1.02958x | Mandatory per-series gate failed; terminal state becomes `no-replacement`. |
| Graph semantics | Separately captured leaf and region graphs; mutate A/endpoints, poison output, replay deterministically | Pass | Performance non-authoritative because production prefill is eager; short diagnostic series did not all pass | Semantic liveness retained, no promotion claim. |
| NCU/codegen | Exact stock-source PSUM versus XOR PSUM | Pass | NCU 496.608 us versus 500.128 us | XOR reduced total shared conflicts 2.12% but introduced local traffic and worse stalls; confirms rejection. |
| Production integration | Real startup selector and `DeepGemmRunnerCore._run_contiguous_gemm` | Pass | Exactly W13 candidate + unchanged activation/quant + pinned-stock W2, no copy/memset | Route is implementable but remains off because the region gate failed. |
| Persisted-evidence repair | Recursively JSON-stable workload params plus fresh-interpreter audit of a reloaded JSON file | Pass | All seven affected runner JSONs regenerated after the source/hash change and externally audited with zero errors or warnings | Supersede every pre-fix runner result; accept only the regenerated files. |

All performance rows retain raw ordered samples, three independent alternating
series, and the four required finite estimators. NCU replay duration is
diagnostic only and never replaces the unprofiled gate.
