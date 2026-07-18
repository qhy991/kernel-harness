"""Standalone NCU driver for the index_k_prefill GEMM.

Builds the frozen inputs via glm52_ops.build_inputs, imports the campaign candidate's
run(), warms up (JIT compile happens here, OUTSIDE the profiled region), then executes
a fixed number of profiled iterations. Pass --iters for the count of profiled run()
calls. GPU is selected by CUDA_VISIBLE_DEVICES (physical GPU 2 => cuda:0).
"""
import argparse, importlib.util, sys, os
import torch

HARNESS = os.environ.get("KDA_HARNESS_ROOT", "/home/qinhaiyan/Kernel-Harness")
sys.path.insert(0, os.path.join(HARNESS, "testbench", "harness"))
import glm52_ops  # noqa: E402

def load_run(candidate_path):
    spec = importlib.util.spec_from_file_location("candidate", candidate_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.run

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--M", type=int, default=1024)
    ap.add_argument("--warmup", type=int, default=8)
    ap.add_argument("--iters", type=int, default=2)
    args = ap.parse_args()

    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    run = load_run(args.candidate)
    inputs = glm52_ops.build_inputs("index_k", "prefill", args.M, device=dev)

    # Warmup: trigger JIT compile + any first-call setup OUTSIDE the profiled window.
    for _ in range(args.warmup):
        run(inputs)
    torch.cuda.synchronize()

    torch.cuda.nvtx.range_push("profiled")
    for _ in range(args.iters):
        run(inputs)
    torch.cuda.synchronize()
    torch.cuda.nvtx.range_pop()
    print("driver done", flush=True)

if __name__ == "__main__":
    main()
