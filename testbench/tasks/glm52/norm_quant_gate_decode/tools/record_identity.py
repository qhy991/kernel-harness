#!/usr/bin/env python
"""Gate 5: prove the binary that was timed is the one being claimed.

Records, for every Triton kernel this task compiles, the SHA-256 of the cubin /
PTX / LLIR, the launch geometry, register and smem usage; and for each captured
region graph, the driver-reported node list. Configuration names and source
comments are not proof; these hashes are.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
TASK = HERE.parent
sys.path.insert(0, str(TASK.parents[2] / "harness"))
sys.path.insert(0, str(HERE))
import glm52_ops as ops            # noqa: E402
import graph_region_ab as ab       # noqa: E402


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _sha(b):
    if isinstance(b, str):
        b = b.encode()
    return hashlib.sha256(b).hexdigest()


def kernel_identity(jit_fn):
    out = []
    cache = {}
    if hasattr(jit_fn, "device_caches"):
        for _dev, entry in jit_fn.device_caches.items():
            kcache = entry[0] if isinstance(entry, tuple) else entry
            if hasattr(kcache, "items"):
                cache.update(kcache)
    elif hasattr(jit_fn, "cache"):
        for _dev, kcache in jit_fn.cache.items():
            cache.update(kcache)
    for key, kern in cache.items():
        rec = {"name": getattr(kern, "name", None),
               "num_warps": kern.metadata.num_warps,
               "num_stages": getattr(kern.metadata, "num_stages", None),
               "shared": getattr(kern.metadata, "shared", None),
               "num_regs": getattr(kern.metadata, "num_regs", None),
               "launch_pdl": getattr(kern.metadata, "launch_pdl", None),
               "asm": {}}
        for k, v in kern.asm.items():
            rec["asm"][k] = {"sha256": _sha(v), "bytes": len(v)}
        out.append(rec)
    return out


def main():
    outp = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "identity.json"
    dev = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(dev)
    v1 = load(TASK / "variants" / "nqg_v1_fused_norm_quant.py", "v1")
    v2 = load(TASK / "variants" / "nqg_v2_pdl.py", "v2")

    rep = {"gpu": props.name, "cc": f"{props.major}.{props.minor}",
           "sms": props.multi_processor_count,
           "torch": torch.__version__,
           "sources": {}, "kernels": {}, "graphs": {}}
    for tag, p in (("nqg_v1", TASK / "variants" / "nqg_v1_fused_norm_quant.py"),
                   ("nqg_v2", TASK / "variants" / "nqg_v2_pdl.py")):
        rep["sources"][tag] = {"path": str(p), "sha256": _sha(p.read_bytes())}

    for M in (16, 32):
        inputs = ops.build_inputs("norm_quant_gate", "decode", M, ops.DEFAULT_S,
                                  dev, ops.DEFAULT_SEED)
        h0, r0 = inputs["_hidden0"].clone(), inputs["_residual0"].clone()

        def restore():
            inputs["hidden"].copy_(h0)
            inputs["residual"].copy_(r0)

        restore(); v1.run(inputs)
        restore(); v2.run(inputs)
        torch.cuda.synchronize()
        rep["kernels"][f"M{M}/nqg_v1"] = kernel_identity(
            v1._nqg_fused_norm_quant_kernel)
        rep["kernels"][f"M{M}/nqg_v2"] = kernel_identity(
            v2._nqg_pdl_fused_norm_quant_kernel)

        for tag, fn in (("stock", lambda: ops.reference("norm_quant_gate",
                                                        "decode", inputs)),
                        ("nqg_v1", lambda: v1.run(inputs))):
            r = ab.capture(fn, restore, tag, tag)
            rep["graphs"][f"M{M}/{tag}"] = r.info
            del r
            torch.cuda.synchronize()
        del inputs
        torch.cuda.empty_cache()

    Path(outp).write_text(json.dumps(rep, indent=2))
    print(json.dumps({k: rep[k] for k in ("gpu", "cc", "sms", "sources")}, indent=2))
    for k, v in rep["kernels"].items():
        for e in v:
            print(f"{k:16s} warps={e['num_warps']} regs={e['num_regs']} "
                  f"smem={e['shared']} pdl={e['launch_pdl']} "
                  f"cubin={e['asm'].get('cubin', {}).get('sha256', '?')[:16]} "
                  f"ptx={e['asm'].get('ptx', {}).get('sha256', '?')[:16]}")
    for k, v in rep["graphs"].items():
        print(f"{k:16s} nodes={v.get('node_count')} "
              f"{[ (n.get('type'), n.get('grid'), n.get('block')) for n in v.get('nodes', []) ]}")
    print(f"\nwrote {outp}")


if __name__ == "__main__":
    main()
