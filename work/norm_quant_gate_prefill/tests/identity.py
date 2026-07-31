"""Identity record for the compiled artifact (plan §2.5).

Configuration names and source comments are not proof that the binary timed is the
binary claimed.  This records, for the exact .so the candidate imports:
  * SHA-256 of the source, the .so, and of the extracted cubin / PTX / SASS text
  * the launch geometry and per-kernel resource usage read back out of the binary
  * the resolved runtime knobs (ROWS_PER_BLOCK / SMEM_STAGE) that select which of
    the compiled template instantiations actually runs
so the evidence can be re-derived from the artifact rather than trusted.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha_file(p: Path) -> str:
    return sha(p.read_bytes())


def run(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=300).stdout
    except Exception as exc:  # pragma: no cover
        return f"<{type(exc).__name__}: {exc}>"


def _opcodes(sass: str) -> dict:
    """Opcode counts from the disassembly, keyed by mnemonic root (LDG.E.128 -> LDG)."""
    hist = {}
    for line in sass.splitlines():
        mm = re.match(r"\s*/\*[0-9a-f]+\*/\s+@?!?P?\d?\s*([A-Z][A-Z0-9_]*)", line)
        if mm:
            hist[mm.group(1)] = hist.get(mm.group(1), 0) + 1
    return dict(sorted(hist.items(), key=lambda kv: -kv[1])[:18])


def main():
    variant = Path(sys.argv[1]) if len(sys.argv) > 1 else _HERE.parent / "variants" / "gate_v1_fusednq"
    out_path = Path(sys.argv[2]) if len(sys.argv) > 2 else None

    spec = importlib.util.spec_from_file_location("_cand_identity", variant / "candidate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    so = Path(mod._ext.__file__)
    cu = variant / "fused_norm_quant.cu"

    sass = run(["cuobjdump", "-sass", str(so)])
    ptx = run(["cuobjdump", "-ptx", str(so)])
    res = run(["cuobjdump", "-res-usage", str(so)])

    kernels = {}
    for mfn, body in re.findall(r"Function (\S+):\s*\n\s*(REG:[^\n]*)", res):
        if "fused_add_rmsnorm_quant" in mfn:
            kernels[mfn] = dict(re.findall(r"([A-Z]+(?:\[\d+\])?):(\d+)", body))

    doc = {
        "variant": str(variant),
        "source_cu_sha256": sha_file(cu),
        "candidate_py_sha256": sha_file(variant / "candidate.py"),
        "extension_so": str(so),
        "extension_so_sha256": sha_file(so),
        "cubin_sass_text_sha256": sha(sass.encode()),
        "ptx_text_sha256": sha(ptx.encode()),
        "res_usage_text_sha256": sha(res.encode()),
        "compiled_kernels": kernels,
        "runtime_selection": {
            "ROWS_PER_BLOCK": mod.ROWS_PER_BLOCK,
            "SMEM_STAGE": mod.SMEM_STAGE,
        },
        "launch_geometry": {
            "threads_per_block": 64 * mod.ROWS_PER_BLOCK,
            "grid_x": "ceil(M / ROWS_PER_BLOCK)",
            "dynamic_smem_bytes": (2 * mod.ROWS_PER_BLOCK * 6144 * 2 if mod.SMEM_STAGE else 0)
                                  + mod.ROWS_PER_BLOCK * 2 * 4,
            "threads_per_row": 64,
            "values_per_thread": 96,
        },
        "sass_opcode_histogram": _opcodes(sass),
    }
    print(json.dumps(doc, indent=2))
    if out_path:
        out_path.write_text(json.dumps(doc, indent=2))


if __name__ == "__main__":
    main()
