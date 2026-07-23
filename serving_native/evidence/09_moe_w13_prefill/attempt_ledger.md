# Attempt ledger

## A0 — masked synthetic entry

- Hypothesis: tune `grouped_gemm_nt_f8f8bf16_masked` using a fixed expert slab.
- Baseline evidence: the plan named the masked symbol.
- Reachability finding: current normal-DeepEP prefill sets
  `use_masked_gemm=False` after `ep_scatter` and calls the contiguous grouped
  wrapper.
- Decision: rejected before measurement. It is a dead-path substitution for
  this goal and cannot support a production claim.
- Rollback point: none; no source change was made.

## A1 — contiguous PSUM row layout

- Hypothesis: DeepGEMM's existing PSUM layout reduces expert/tail scheduling
  inefficiency for the production contiguous grouped W13 shape.
- Prior evidence: KernelWiki and SGLang PR history identify row layout,
  expert imbalance, and tail scheduling as the relevant grouped-GEMM levers;
  goal 08 observed a component W2 gain from the same upstream control.
- Delta: expose the already-supported `use_psum_layout`,
  `ensure_zero_padding`, `expected_m_for_psum_layout`, and `compiled_dims`
  keywords through SGLang's contiguous wrapper. Existing callers forward no
  new keyword arguments.
- Variants: expected-M 1024 versus none; output-gap zeroing on versus off;
  dynamic `nk` versus diagnostic `mnk` compilation.
- Expected device effect: change the persistent grouped tile ordering and
  expert-tail distribution; no packing, copy, allocation, or D2H dispatch.
- Correctness: fail-closed full ABI preflight plus valid-row W13 output and
  following-SwiGLU checks before timing; every measured variant passed.
- Measurement: the selected expected-M/no-zeroing arm measured 0.646128 ms
  stock versus 0.614240 ms candidate p50, or 1.052746x. Its paired
  p10--p90 interval was 1.047795x--1.057321x. Three identity controls measured
  0.999950x, 1.003516x, and 1.000099x, respectively.
- Variant decisions: the no-expected-M arm's 1.053284x is indistinguishable
  from the selected arm at this noise floor, so retain the explicit M1024
  contract. Output-gap zeroing fell to 1.039054x and `compiled_dims=mnk`
  reached only 1.050259x, so neither adds a justified production delta.
- Risk: a replay-only routing distribution may favor a schedule that is not
  stable under live checkpoint routing; graph and containing-region semantics
  remain separate gates.
- Promotion rule: no component variant is enabled in production without at
  least a 3% paired median gain and all TP8 graph/region/end-to-end gates.
- Decision: advance the expected-M/no-zeroing arm to Nsys/NCU and EP4
  diagnostic validation only. Do not enable it in production.
- Rollback point: SGLang commit immediately before the opt-in wrapper controls;
  stock callers remain byte-for-byte equivalent at runtime.
