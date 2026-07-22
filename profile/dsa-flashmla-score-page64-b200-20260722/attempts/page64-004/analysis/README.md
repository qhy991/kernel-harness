# Authoritative analysis notes

This directory is immutable raw output from the measurement-only wrapped
campaign. In the profiler driver JSONs, `python_symbol` and `torch_op` were
copied from `Runtime.runtime_evidence` and describe the production reference
ABI. The profiled implementation is identified by
`candidate_evidence.operator_namespace=sgl_kernel_goal04_page64` and the Nsys/
NCU kernel records. The driver has since been corrected to label those fields
as `production_reference_*` and emit `candidate_torch_op` for future runs.

`audit_result.json` is the CPU-only integrity audit of artifact binding,
same-GPU identity, alternating pair structure, graph mutation/correctness,
candidate validation and absence of a tracked SGLang custom dispatch.
