# Stock fused FlashMLA-KV score-path campaign

This run freezes the installed `sglang-kernel` reference for the explicit
GLM-5.2 `flashmla_kv` M16 and M32 decode buckets. The single campaign script
collects three alternating identity series, three CUDA-graph identity series,
runtime/graph validation, Nsight Systems traces, and Nsight Compute main and
combine reports for both buckets while one flexible-GPU lock is held.

No result in this directory is a production claim until `REPORT.md` is filled
from the collected artifacts.

