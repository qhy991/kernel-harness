# Candidate artifacts

The isolated FlashMLA extension is built into this directory and loaded under
the `sgl_kernel_goal04_page64` Torch namespace. The installed stock wheel is
not modified.

`flashmla_goal04_page64_ops.page64-002-preemptable.so` is the preserved
provisional artifact from attempt `page64-002`. Its internal sparse-launcher
relocation was globally preemptable, so it is retained for provenance but must
not be used as candidate evidence. The canonical `.so` is rebuilt with
`-Wl,-Bsymbolic` and accepted only after the campaign's ELF-binding checks.
