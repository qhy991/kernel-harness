"""Workload inventory + reference-only variance baseline (fast device-time probe).

Prints, per shape: expected_m, masked_m, valid vs capacity rows, padding ratios,
and tile-waste under BLOCK_M in {128,256}; then a reference-only p10/p50/p90
device-time band (quick CUDA-event loop, NOT the authoritative gate).
"""
from __future__ import annotations

import json

import torch

import common as C


def main():
    torch.cuda.init()
    dev = torch.cuda.get_device_name(0)
    cap = torch.cuda.get_device_capability(0)
    props = torch.cuda.get_device_properties(0)
    print(f"# device: {dev}  cap={cap}  SMs={props.multi_processor_count}")
    import deep_gemm
    print(f"# deep_gemm get_num_sms()={deep_gemm.get_num_sms()}  get_tc_util()={deep_gemm.get_tc_util()}  get_pdl()={deep_gemm.get_pdl()}")
    print()

    flusher = C.L2Flusher()
    report = {}
    for M in C.SHAPES:
        inv = C.workload_inventory(M)
        ins = C.build(M)
        # reference-only variance band (quick probe)
        band = C.time_device_us(C.reference_fn(ins), iters=50, warmup=8, flusher=flusher)
        inv["ref_probe_us"] = band
        inv["ref_probe_mfu_p50"] = C.mfu(band["p50"], M)
        inv["target_mfu"] = C.target_mfu(M)
        inv["target_latency_us"] = C.target_latency_us(M)
        inv["flops"] = C.flops(M)
        report[M] = inv

        t = inv["tiles"]
        print(f"=== M={M} ===")
        print(f"  expected_m={inv['expected_m']}  E={inv['E']}  masked_m={inv['masked_m']}")
        print(f"  min/max masked = {inv['min_masked']}/{inv['max_masked']}")
        print(f"  valid rows total_m={inv['total_valid_rows']}  capacity=E*expected_m={inv['capacity_rows']}")
        print(f"  capacity padding: {inv['capacity_padding_rows']} rows ({100*inv['capacity_padding_ratio']:.2f}%)")
        for bm in (128, 256):
            tb = t[bm]
            print(f"  BLOCK_M={bm}: valid_tiles(ceil masked)={tb['valid_tiles_ceil_masked']}  "
                  f"full_slab_tiles(ceil expected)={tb['full_slab_tiles_ceil_expected']}  "
                  f"tile_pad={tb['tile_pad_vs_valid']} ({100*tb['tile_waste_ratio_if_full_slab']:.1f}% if full-slab)")
        print(f"  ref probe: p10={band['p10']:.2f}us p50={band['p50']:.2f}us p90={band['p90']:.2f}us  "
              f"MFU(p50)={100*inv['ref_probe_mfu_p50']:.2f}%  (target {100*inv['target_mfu']:.0f}% / <= {inv['target_latency_us']:.2f}us)")
        print()

    with open("inventory_report.json", "w") as f:
        json.dump({str(k): v for k, v in report.items()}, f, indent=2)
    print("# wrote inventory_report.json")


if __name__ == "__main__":
    main()
