import sys
sys.path.insert(0, "/home/qinhaiyan/KDA-Pilot-Exp/llm/scripts/deepgemm_glm52")
sys.path.insert(0, "/home/qinhaiyan/Kernel-Harness/testbench")
import torch
from harness import glm52_ops as ops
from loader import load_deep_gemm_experimental
fork = load_deep_gemm_experimental()
torch.cuda.set_device(0)
inp = ops.build_inputs("q_b","decode",16)
x,w,o = inp["x_fp8"],inp["w_fp8"],inp["out"]; xs,ws = inp["x_scale"],inp["w_scale"]
for _ in range(4): fork.fp8_gemm_nt_fused((x,xs),(w,ws),o)
torch.cuda.synchronize()
for _ in range(2): fork.fp8_gemm_nt_fused((x,xs),(w,ws),o)
torch.cuda.synchronize()
