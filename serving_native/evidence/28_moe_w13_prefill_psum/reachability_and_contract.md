# Task 28 production reachability and ABI

## Resolved route

The current SGLang worktree resolves `--moe-a2a-backend deepep
--deepep-mode auto` to normal DeepEP for extend/prefill and low-latency DeepEP
for decode. For the exact prefill route, the MoE A2A compatibility rule
disables the otherwise breakable prefill graph, so eager is the authoritative
execution mode.

The traced route is:

`DeepEP normal dispatch_b -> ep_scatter -> pre_permute_deepep_normal_to_deep_gemm
-> DeepGemmRunnerInput -> W13 -> activation/quant -> W2 -> combine`

`dispatch_b` waits the DeepEP dispatch event on the current stream before
pre-permute. `ep_scatter` allocates and writes the endpoint tensor; the same
device object is retained in `DeepGemmRunnerInput.expert_start_loc` until W13.
No endpoint conversion, D2H scan, reconstructed row map, copy, or extra kernel
was added.

The executable source hashes, selected implementations, event dependency, and
actual scatter launch trace are in [`route_and_endpoint.json`](route_and_endpoint.json).
The explicit production selector trace is in
[`production_validation.json`](production_validation.json).

## Exact endpoint convention

The endpoint for expert `e` is:

`aligned exclusive start of expert e + actual valid count of expert e`.

For the frozen E32 distribution, the values are:

```text
[1061, 2127, 3161, 4246, 5396, 6553, 7672, 8707,
 9875, 11043, 12201, 13326, 14485, 15606, 16611, 17655,
 18768, 19867, 21015, 22116, 23167, 24167, 25187, 26200,
 27313, 28421, 29597, 30693, 31741, 32794, 33926, 35101]
```

The final endpoint is 35,101, not the 35,200 aligned allocation size.
Adversarial empty/repeated, dominant, uniform, boundary, and skewed expert
distributions all preserved the FP8 payload, packed-int32 scale payload, and
poisoned aligned gaps.

## Exact packed ABI

| Tensor | Shape | Dtype | Stride |
| --- | --- | --- | --- |
| activation A | `[35200, 6144]` | FP8 E4M3 | `[6144, 1]` |
| activation scale | `[35200, 12]` | int32 UE8M0 | `[1, 35200]` |
| W13 B | `[32, 4096, 6144]` | FP8 E4M3 | `[25165824, 6144, 1]` |
| W13 scale | `[32, 4096, 12]` | int32 UE8M0 | `[49152, 1, 4096]` |
| stock row map | `[35200]` | int32 | `[1]` |
| PSUM endpoint | `[32]` | int32 | `[1]` |
| W13 output | `[35200, 4096]` | BF16 | `[4096, 1]` |

The selected call fixes expected-M1024, `compiled_dims="nk"`,
`disable_ue8m0_cast=True`, `use_psum_layout=True`, and
`ensure_zero_padding=False`. Recipes remain `None`. W2 remains the separately
loaded pinned-stock row-map path, and activation/quant remains production
SGLang code.

## Fail-closed topology and fallback

Production selection is default off. Explicit startup now requires the exact
TP8/DP8/EP8, DP-attention, DeepEP, AUTO-mode, DeepGEMM-runner topology. A
different topology aborts explicit initialization. Once initialized:

- non-target shapes return to normal stock dispatch before candidate launch;
- missing endpoint, recipe change, dtype/shape/stride/storage/device drift
  abort the exact selected bucket before candidate launch;
- a selected candidate exception propagates and never retries stock;
- exact W2 is routed to the pinned stock DSO.

The audited host has only four B200s and the scheduler wrapper exposes one
leased GPU per allowed command, so TP4/EP4 and TP8/DP8/EP8 were not executed.
The local one-B200 leaf/region attribution and production-call integration are
separate from the unavailable distributed acceptance lane.
