## Mandatory Humanize/KDA-Pilot-Exp Constraints (Kernel-Harness bridge)

- The code under test lives in the sibling Kernel-Harness checkout.
- Edit only the candidate implementation under
  `testbench/tasks/glm52/o_proj_prefill/` (or test an external candidate through
  `run.sh --candidate PATH`). Do not modify the frozen task contract or harness.
- Frozen workload: M in {1024, 2048, 4096}, N=6144, K=16384, float8_e4m3fn
  operands with float32 block scales and bfloat16 output.
- Run the authoritative gate from the task directory with one pinned idle B200:
  `./run.sh` using its default warmup=3, repeat=10, iterations=30 protocol.
- Harness exit 0 is only the minimum promotion gate. The user target requires:
  - M=1024: <=65.4 us and >=70% FP8 roofline utilization
  - M=2048: <=122.2 us and >=75% FP8 roofline utilization
  - M=4096: <=229.1 us and >=80% FP8 roofline utilization
- The supplied speedups (1.38x/1.17x/1.20x) are approximate. Against the live
  2026-07-18 baseline (90.54/141.94/271.35 us), the latency targets imply about
  1.38x/1.16x/1.18x. Preserve both the live denominator and user-stated target
  in reports.
- Treat this as compute-bound. Require NCU/kernel evidence before major custom
  kernel work; use KernelWiki DeepGEMM/SM100 references.
- Existing DeepGEMM specialization and device knobs should be tested first.
  CUDA/CuTe-DSL custom kernels are in scope if those knobs cannot reach target.
- Keep notes in `docs/run_log.md` and `docs/results.md`, maintain a candidate
  attempt ledger/DAG, and vendor the final executable candidate.
- Do not implement long optimization runs before `/humanize:gen-plan` followed
  by `/humanize:start-rlcr-loop`.
