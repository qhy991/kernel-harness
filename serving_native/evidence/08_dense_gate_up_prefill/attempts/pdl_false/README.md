# Superseded PDL-false diagnostic pass

This directory preserves the first Task 08 measurement pass. It is not
production evidence and must not be used for a promotion claim.

The standalone probes imported DeepGEMM directly and therefore retained its
library default `get_pdl() == false`. SGLang production instead defaults
`SGLANG_DEEPGEMM_PDL=1` and calls `set_pdl(true)` during worker
initialization. The final Task 08 evidence reruns stock and candidates with
that production setting initialized once before all correctness and timing
work; PDL is not swept or toggled during measurement.
