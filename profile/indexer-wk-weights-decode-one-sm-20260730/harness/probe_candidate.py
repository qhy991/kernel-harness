#!/usr/bin/env python3
"""Exact correctness, fail-closed, and launch probe for one Task-11 binary."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
SGLANG = ROOT.parent / "sglang"
sys.path.insert(0, str(SGLANG / "python"))
sys.path.insert(0, str(ROOT))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_candidate(manifest: Path):
    os.environ["TASK11_CUTLASS_MANIFEST"] = str(manifest)
    path = (
        ROOT / "profile/indexer-wk-weights-decode-one-sm-20260730/"
        "candidates/cutlass_bf16_candidate.py"
    )
    spec = importlib.util.spec_from_file_location(f"task11_probe_{manifest.stem}", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load Task-11 candidate")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module, path


def expect_rejected(fn: Callable[[], Any]) -> dict[str, Any]:
    try:
        fn()
    except Exception as exc:  # noqa: BLE001 - evidence records exact rejection
        return {
            "rejected": True,
            "exception_type": type(exc).__name__,
            "message": str(exc),
        }
    return {"rejected": False}


def tensor_digest(tensor: Any) -> str:
    import torch

    raw = tensor.detach().contiguous().view(-1).view(torch.uint8).cpu().numpy()
    return hashlib.sha256(raw.tobytes()).hexdigest()


def one_case(
    torch: Any,
    candidate: Any,
    *,
    m: int,
    seed: int,
    pattern: str,
) -> dict[str, Any]:
    generator = torch.Generator(device="cuda")
    generator.manual_seed(seed)
    if pattern == "random":
        x = torch.randn(
            (m, 6144),
            dtype=torch.bfloat16,
            device="cuda",
            generator=generator,
        )
        weight = torch.randn(
            (160, 6144),
            dtype=torch.bfloat16,
            device="cuda",
            generator=generator,
        )
    elif pattern == "zero":
        x = torch.zeros((m, 6144), dtype=torch.bfloat16, device="cuda")
        weight = torch.randn(
            (160, 6144),
            dtype=torch.bfloat16,
            device="cuda",
            generator=generator,
        )
    elif pattern == "ramp":
        x = torch.linspace(
            -0.5,
            0.5,
            m * 6144,
            dtype=torch.bfloat16,
            device="cuda",
        ).view(m, 6144)
        weight = torch.linspace(
            0.25,
            -0.25,
            160 * 6144,
            dtype=torch.bfloat16,
            device="cuda",
        ).view(160, 6144)
    elif pattern == "extreme":
        x = torch.empty((m, 6144), dtype=torch.bfloat16, device="cuda")
        weight = torch.empty((160, 6144), dtype=torch.bfloat16, device="cuda")
        x.view(-1)[0::2] = 16.0
        x.view(-1)[1::2] = -16.0
        weight.view(-1)[0::2] = 0.0625
        weight.view(-1)[1::2] = -0.0625
    elif pattern == "first_last_rows":
        x = torch.zeros((m, 6144), dtype=torch.bfloat16, device="cuda")
        ramp = torch.linspace(-1.0, 1.0, 6144, dtype=torch.bfloat16, device="cuda")
        x[0].copy_(ramp)
        x[-1].copy_(-ramp)
        x = torch.randn(
            (m, 6144),
            dtype=torch.bfloat16,
            device="cuda",
            generator=generator,
        )
        x[0].copy_(ramp)
        x[-1].copy_(-ramp)
        weight = torch.randn(
            (160, 6144),
            dtype=torch.bfloat16,
            device="cuda",
            generator=generator,
        )
    elif pattern in {"k_only_mutation", "gate_only_mutation"}:
        x = torch.randn(
            (m, 6144),
            dtype=torch.bfloat16,
            device="cuda",
            generator=generator,
        )
        weight = torch.zeros((160, 6144), dtype=torch.bfloat16, device="cuda")
        segment = slice(0, 128) if pattern == "k_only_mutation" else slice(128, 160)
        weight[segment].normal_(generator=generator)
    else:
        raise ValueError(pattern)

    reference = torch.nn.functional.linear(x, weight)
    out = torch.full(
        (m, 160),
        float("nan"),
        dtype=torch.bfloat16,
        device="cuda",
    )
    x_before = tensor_digest(x)
    weight_before = tensor_digest(weight)
    candidate.linear_into(x, weight, out)
    torch.cuda.synchronize()
    mismatch = out.view(torch.int16).ne(reference.view(torch.int16))
    abs_error = (out.float() - reference.float()).abs()
    key_mismatch = int(mismatch[:, :128].sum().item())
    gate_mismatch = int(mismatch[:, 128:].sum().item())
    return {
        "pattern": pattern,
        "seed": seed,
        "exact": not bool(mismatch.any().item()),
        "mismatch_count": int(mismatch.sum().item()),
        "element_count": int(mismatch.numel()),
        "key_mismatch_count": key_mismatch,
        "gate_mismatch_count": gate_mismatch,
        "first_row_mismatch_count": int(mismatch[0].sum().item()),
        "last_row_mismatch_count": int(mismatch[-1].sum().item()),
        "max_abs_error": float(abs_error.max().item()),
        "mean_abs_error": float(abs_error.mean().item()),
        "allclose_rtol_0_atol_0": bool(
            torch.allclose(out, reference, rtol=0.0, atol=0.0)
        ),
        "allclose_runner_tolerance": bool(
            torch.allclose(out, reference, rtol=0.02, atol=0.02)
        ),
        "reference_sha256": tensor_digest(reference),
        "candidate_sha256": tensor_digest(out),
        "nan_poison_overwritten": not bool(torch.isnan(out).any().item()),
        "input_immutable": x_before == tensor_digest(x),
        "weight_immutable": weight_before == tensor_digest(weight),
        "inactive_segment_zero": (
            bool((out[:, 128:] == 0).all().item())
            if pattern == "k_only_mutation"
            else (
                bool((out[:, :128] == 0).all().item())
                if pattern == "gate_only_mutation"
                else None
            )
        ),
        "inputs": {"x": x, "weight": weight, "out": out},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    manifest_path = args.manifest.resolve(strict=True)
    manifest = json.loads(manifest_path.read_text())
    m = int(manifest["bucket_m"])
    candidate, candidate_path = load_candidate(manifest_path)

    import torch

    cases = [
        one_case(
            torch,
            candidate,
            m=m,
            seed=2026073000 + m + index,
            pattern=pattern,
        )
        for index, pattern in enumerate(
            (
                "random",
                "zero",
                "ramp",
                "extreme",
                "first_last_rows",
                "k_only_mutation",
                "gate_only_mutation",
            )
        )
    ]
    inspect_inputs = cases[0].pop("inputs")
    for case in cases[1:]:
        case.pop("inputs")
    launch_values = candidate.inspect(inspect_inputs)
    launch_names = (
        "caller_m",
        "tile_m",
        "tile_n",
        "tile_k",
        "cluster_x",
        "cluster_y",
        "cluster_z",
        "grid_x",
        "grid_y",
        "grid_z",
        "block_x",
        "block_y",
        "block_z",
        "dynamic_shared_memory_bytes",
        "mainloop_stages",
        "workspace_bytes",
        "max_active_blocks_per_sm",
        "mma_cta_group",
        "cta_m",
        "cta_n",
        "cta_k",
        "problem_m",
        "problem_n",
        "problem_k",
    )
    if len(launch_values) != len(launch_names):
        raise RuntimeError("unexpected Task-11 inspect ABI")
    launch = dict(zip(launch_names, map(int, launch_values), strict=True))

    x = inspect_inputs["x"]
    weight = inspect_inputs["weight"]
    fake_c4_runtime = SimpleNamespace(
        world_size=1,
        workload=SimpleNamespace(
            name=f"linear_indexer_wq_b_decode_m{m}",
            family="packed_fp8_gemm",
            phase="decode",
            world_size=1,
            params={"m": m, "n": 4096, "k": 2048},
            source_symbol="C4Indexer.wq_b",
        ),
    )
    target_runtime = SimpleNamespace(
        world_size=1,
        workload=SimpleNamespace(
            name=f"indexer_wk_weights_decode_m{m}",
            family="bf16_linear",
            phase="decode",
            world_size=1,
            params={"m": m, "n": 160, "k": 6144},
            source_symbol=(
                "UnquantizedLinearMethod.apply -> torch.nn.functional.linear"
            ),
        ),
    )
    fail_closed = {
        "wrong_m": expect_rejected(
            lambda: candidate.linear_into(
                x[:-1],
                weight,
                torch.empty((m - 1, 160), dtype=torch.bfloat16, device="cuda"),
            )
        ),
        "wrong_n": expect_rejected(
            lambda: candidate.linear_into(
                x,
                weight[:128],
                torch.empty((m, 128), dtype=torch.bfloat16, device="cuda"),
            )
        ),
        "c4_route": expect_rejected(
            lambda: candidate.run(inspect_inputs, fake_c4_runtime)
        ),
        "prefill": expect_rejected(
            lambda: candidate.run(
                inspect_inputs,
                SimpleNamespace(
                    world_size=1,
                    workload=SimpleNamespace(
                        **{
                            **vars(target_runtime.workload),
                            "phase": "prefill",
                        }
                    ),
                ),
            )
        ),
        "wrong_topology": expect_rejected(
            lambda: candidate.run(
                inspect_inputs,
                SimpleNamespace(
                    world_size=8,
                    workload=target_runtime.workload,
                ),
            )
        ),
        "bias_or_lora_metadata": expect_rejected(
            lambda: candidate.run(
                inspect_inputs,
                SimpleNamespace(
                    world_size=1,
                    workload=SimpleNamespace(
                        **{
                            **vars(target_runtime.workload),
                            "params": {
                                "m": m,
                                "n": 160,
                                "k": 6144,
                                "bias": True,
                                "lora": True,
                            },
                        }
                    ),
                ),
            )
        ),
        "missing_caller_output": expect_rejected(
            lambda: candidate.run(
                {"x": x, "weight": weight},
                target_runtime,
            )
        ),
    }
    exact = all(case["exact"] for case in cases)
    passed = bool(
        exact
        and all(case["nan_poison_overwritten"] for case in cases)
        and all(case["input_immutable"] for case in cases)
        and all(case["weight_immutable"] for case in cases)
        and all(case["inactive_segment_zero"] is not False for case in cases)
        and all(item["rejected"] for item in fail_closed.values())
        and launch["mma_cta_group"] == 1
        and [
            launch["cluster_x"],
            launch["cluster_y"],
            launch["cluster_z"],
        ]
        == [1, 1, 1]
        and launch["workspace_bytes"] == 0
        and [launch["problem_m"], launch["problem_n"], launch["problem_k"]]
        == [160, m, 6144]
    )
    report = {
        "schema": "glm52-task11-cutlass-probe-v1",
        "status": "PASS" if passed else "FAIL",
        "exact_projection": exact,
        "b2_eligible": exact,
        "manifest": {
            "path": str(manifest_path),
            "sha256": sha256(manifest_path),
            "shared_object": manifest["shared_object"],
            "shared_object_sha256": manifest["shared_object_sha256"],
        },
        "candidate": {
            "path": str(candidate_path),
            "sha256": sha256(candidate_path),
            "identity": candidate.CANDIDATE_IDENTITY,
            "extension_hits": candidate.extension_hits(),
        },
        "cases": cases,
        "launch": launch,
        "fail_closed": fail_closed,
    }
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "status": report["status"],
                "exact_projection": exact,
                "b2_eligible": exact,
                "mismatches": [case["mismatch_count"] for case in cases],
                "max_abs_errors": [case["max_abs_error"] for case in cases],
                "launch": launch,
                "fail_closed": {
                    name: value["rejected"] for name, value in fail_closed.items()
                },
            },
            sort_keys=True,
        )
    )
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
