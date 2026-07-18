"""Workload inventory + reference-only variance baseline.

Prints, per shape: expected_m, masked_m, valid vs capacity rows, padding ratios,
and tile-waste under BLOCK_M in {128,256}; then a reference-only p10/p50/p90
device-time band measured with the harness CUPTI primitive (via common.time_run_us,
NOT a per-call event timer — see BL-20260718-cupti-timing-not-events). Writes
inventory_report.json. Authoritative latency/MFU come from ./run.sh; this band is
the reference-only noise baseline.
"""
from __future__ import annotations

import json
import os

import torch

import common as C

_REPORT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "inventory_report.json")


def main():
    torch.cuda.init()
    props = torch.cuda.get_device_properties(0)
    print(f"# device: {torch.cuda.get_device_name(0)}  cap={torch.cuda.get_device_capability(0)}  "
          f"SMs={props.multi_processor_count}  CUPTI={C.HAVE_CUPTI}")
    import deep_gemm
    print(f"# deep_gemm {deep_gemm.__version__}  get_num_sms()={deep_gemm.get_num_sms()}  "
          f"get_tc_util()={deep_gemm.get_tc_util()}  get_pdl()={deep_gemm.get_pdl()}\n")

    report = {}
    for M in C.SHAPES:
        inv = C.workload_inventory(M)
        inputs = C.build(M)
        # reference-only variance band via the harness CUPTI device-kernel timer
        band = C.time_run_us(C.reference_run, inputs, repeat=9, warmup=3, iters=30)
        inv["ref_band_us"] = {k: band[k] for k in ("p10", "p50", "p90", "min", "max")}
        inv["ref_mfu_p50"] = C.mfu(band["p50"], M)
        inv["target_mfu"] = C.target_mfu(M)
        inv["target_latency_us"] = C.target_latency_us(M)
        inv["flops"] = C.flops(M)
        report[str(M)] = inv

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
        print(f"  ref band: p10={band['p10']:.2f} p50={band['p50']:.2f} p90={band['p90']:.2f}us "
              f"(min {band['min']:.2f}/max {band['max']:.2f})  MFU(p50)={100*inv['ref_mfu_p50']:.2f}%  "
              f"(target {100*inv['target_mfu']:.0f}% / <= {inv['target_latency_us']:.2f}us)\n")

    with open(_REPORT, "w") as f:
        json.dump(report, f, indent=2)
    print(f"# wrote {_REPORT}")


if __name__ == "__main__":
    main()
