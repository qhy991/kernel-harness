"""Workload inventory for glm52 moe_down_proj_prefill (masked FP8 grouped GEMM).

Dumps per-shape masked_m / expected_m, logical vs capacity FLOPs, and the
BLOCK_M=128 tile-rounding waste. Read-only characterization; builds the frozen
inputs with the harness's own build_inputs (seed=0) so the numbers match the gate.
"""
import os, sys, math
sys.path.insert(0, os.path.join(os.environ["KDA_HARNESS_ROOT"], "testbench", "harness"))
import glm52_ops as ops

E = ops.N_EXPERT
K = ops.MOE_OPS["moe_down"]["K"]   # 2048
N = ops.MOE_OPS["moe_down"]["N"]   # 6144
top_k = ops.EXPERTS_PER_TOK        # 8
BLOCK_M = 128

print(f"E={E} K={K} N={N} top_k={top_k} BLOCK_M={BLOCK_M}")
print(f"{'M':>6} {'expected_m':>11} {'sum_masked':>11} {'max':>6} {'min':>6} "
      f"{'blocks_sched':>12} {'blocks_cap':>10} {'tile_waste%':>11} {'cap_pad%':>9}")
for M in (1024, 2048, 4096):
    inp = ops.build_inputs("moe_down", "prefill", M, device="cuda:0")
    mm = inp["masked_m"].tolist()
    em = int(inp["expected_m"])
    total = sum(mm)
    # DeepGEMM masked scheduler walks ceil(masked_m[e]/BLOCK_M) row-blocks per expert,
    # skipping fully-empty tail tiles. Capacity would be ceil(expected_m/BLOCK_M) per expert.
    blocks_sched = sum(math.ceil(v / BLOCK_M) for v in mm)
    blocks_cap = E * math.ceil(em / BLOCK_M)
    rows_sched = blocks_sched * BLOCK_M          # padded rows actually computed
    # logical rows = total (sum masked_m). tile waste = padded/ actual - 1
    tile_waste = 100.0 * (rows_sched - total) / total
    cap_pad = 100.0 * (blocks_cap * BLOCK_M - total) / total
    print(f"{M:>6} {em:>11} {total:>11} {max(mm):>6} {min(mm):>6} "
          f"{blocks_sched:>12} {blocks_cap:>10} {tile_waste:>10.2f}% {cap_pad:>8.2f}%")
    print(f"       masked_m = {mm}")
    # ideal (unpadded) latency fraction: total / rows_sched  -> MFU headroom from tiles
    print(f"       logical FLOPs = {2*total*K*N:,}  (== 2*M*top_k*K*N = {2*M*top_k*K*N:,})")
    print(f"       tile-padded compute rows = {rows_sched} vs logical {total}  "
          f"-> if MFU scales with useful/padded, ceiling gain ~= {rows_sched/total:.4f}x")
