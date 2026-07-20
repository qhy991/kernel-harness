import sys, json, tempfile, statistics
sys.path.insert(0, "/home/qinhaiyan/KDA-Pilot-Exp/llm/scripts/deepgemm_glm52")
sys.path.insert(0, "/home/qinhaiyan/Kernel-Harness/testbench")
import torch
from harness import glm52_ops as ops
from harness import timing as tb
from loader import load_deep_gemm_experimental
commit = sys.argv[1]
ov = f"/home/qinhaiyan/DeepGEMM-GLM52/overlays/{commit}"
man = {"active_commit": commit, "overlay_dir": ov,
       "package_dir": f"{ov}/site/deep_gemm_experimental",
       "jit_cache_dir": f"{ov}/jit_cache", "import_name": "deep_gemm_experimental",
       "fork_root": "/home/qinhaiyan/DeepGEMM-GLM52", "provenance": f"{ov}/provenance.json"}
tf = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False); json.dump(man, tf); tf.close()
fork = load_deep_gemm_experimental(tf.name)
has_fused = hasattr(fork, "fp8_gemm_nt_fused")
torch.cuda.set_device(0)
HBM=ops.HBM_BYTES_PER_S; BY={16:34120704.0,32:34678784.0}; CEIL={16:12.185966,32:12.385280}
def med(fn):
    ts=sorted(t*1e3 for t in tb.bench_gpu_time_with_cupti(fn,warmup=20,rep=200,cold_l2_cache=True,device="cuda"))
    return statistics.median(ts)
print(f"commit={commit[:8]} has_fused={has_fused}")
for M in (16,32):
    inp=ops.build_inputs("q_b","decode",M); x,w,o=inp["x_fp8"],inp["w_fp8"],inp["out"]; xs,ws=inp["x_scale"],inp["w_scale"]
    fn=(lambda: fork.fp8_gemm_nt_fused((x,xs),(w,ws),o)) if has_fused else None
    if fn is None: continue
    m=med(fn); bw=BY[M]/(m*1e-6*HBM)*100
    print(f"  M={M} fused median={m:.3f}us HBM={bw:.2f}% {'PASS' if m<CEIL[M] else 'FAIL'}")
