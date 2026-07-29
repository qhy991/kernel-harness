# Task 02 A1 NCU run

This run answers one bounded question for the exact local promotional bucket:
whether the retained packed-UE8M0 DeepGEMM compiled-N/K kernel is limited by
tensor-core/TMA throughput or by its padded final-N work and persistent-wave
schedule.

Both collections use the production-packed `M=4096, N=2624, K=6144` leaf
through the serving-native runtime. `DG_JIT_WITH_LINEINFO=1` creates a
task-local line-info cubin. The NCU regex includes the compiled `N=2624`,
`K=6144`, and selected `block_n=224` template arguments, so dynamic stock
launches are excluded. The one-shot driver intentionally does not invoke the
serving-native eager identity profiler: NCU and `torch.profiler` are both CUPTI
subscribers and cannot coexist in one process. Correctness and event identity
are established by the separately audited A1 runs.

Run each command only under the campaign GPU allocator:

```bash
/home/qinhaiyan/glm52-goal-runs/with_flexible_gpu.sh -- \
  profile/task02-a1-nk-m4096-n2624-k6144-20260729/harness/profile_a1.sh full

/home/qinhaiyan/glm52-goal-runs/with_flexible_gpu.sh -- \
  profile/task02-a1-nk-m4096-n2624-k6144-20260729/harness/profile_a1.sh source
```
