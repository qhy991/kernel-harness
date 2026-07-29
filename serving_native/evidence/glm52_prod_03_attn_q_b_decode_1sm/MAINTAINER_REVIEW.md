# Task 03 maintainer review

## Decision

Do not merge or enable a q_b replacement from this task. There is no candidate
runtime change to review: the session stops at the authoritative stock-topology
precondition and records evidence only.

## Findings

1. **Blocking — the task's stock one-SM premise is false at both buckets.**
   The selected M16 and M32 cubins use two-CTA UMMA, 2-SM TMEM allocation, and
   a 2x1x1 cluster. Continuing into a one-SM CUTLASS comparison would violate
   the explicit plan and would relabel a different experiment as Task 03.

2. **Reachability and ABI are sufficiently identified for the stop decision.**
   Two processes reach the exact q_b apply route with the production
   quantizer, FP8 E4M3 operands, packed-int32 UE8M0 scale strides, and BF16
   output. Graph signatures and outputs reproduce, and the global experimental
   registry is not reached. The N16384 q_b identity is distinct from the
   N4096 indexer up-projection.

3. **Current GLM stream behavior differs from the generic overlap capability.**
   The model creates an alternate stream but does not provide it to attention,
   so q_b and the indexer are serial on the attention stream in this checkout.
   Any later implementation must preserve that reached behavior unless a
   separately reviewed model change intentionally changes it.

4. **The identity timing is non-promotional and has dirty-tree provenance.**
   The result files are internally valid, explicitly identify reference
   delegation, and are forced non-win. The repository was dirty only because
   this new evidence directory was uncommitted. These controls must not be
   quoted as candidate performance.

5. **External acceptance remains unavailable but is not the blocker.**
   This host has four B200s and no GLM-5.2 weight shards. TP8/checkpoint
   acceptance cannot be claimed. Resolving that limitation would still not
   admit a candidate because the local stock-identity gate already terminated
   the route.

## Scope and safety review

- Kernel-Harness changes are task-local evidence, capture/audit scripts, and
  one append-only knowledge entry.
- SGLang changes are documentation only.
- No production source, dispatcher, registration, default profile, quantizer,
  model, generated task, harness oracle, or legacy file is modified.
- No CUDA command bypassed the flexible-GPU wrapper.
- No production rollback action is required; stock is still the only path.

## Required follow-up

If this optimization is revisited, first revise the task contract around the
observed two-SM stock denominator. Only then decide whether a one-SM CUTLASS
candidate is a meaningful comparison and define its acceptance boundary.
