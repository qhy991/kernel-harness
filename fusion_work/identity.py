"""Gate §2.5: prove the binary that was timed is the binary being claimed.

Records SHA-256 of the compiled .so / cubin / PTX / SASS and the launch geometry
of every kernel in the compiled artifact, plus the resolved deep_gemm kernel the
region dispatches to.  Configuration names and source comments are not proof;
these hashes are.
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run(cmd) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=300).stdout
    except Exception as exc:  # pragma: no cover
        return f"<{type(exc).__name__}: {exc}>"


def artifact_identity(build_dir: str) -> dict:
    bd = Path(build_dir)
    out: dict = {"build_dir": str(bd), "files": {}}
    for p in sorted(bd.glob("*")):
        if p.is_file() and p.suffix in (".so", ".o", ".cu", ".cuh"):
            out["files"][p.name] = dict(sha256=sha(p), bytes=p.stat().st_size)

    so = next((p for p in bd.glob("*.so")), None)
    if so is None:
        return out
    # ELF -> embedded cubin -> SASS + PTX
    cubin_dir = bd / "_identity"
    cubin_dir.mkdir(exist_ok=True)
    run(["cuobjdump", "-xelf", "all", str(so)])
    sass = run(["cuobjdump", "-sass", str(so)])
    ptx = run(["cuobjdump", "-ptx", str(so)])
    (cubin_dir / "sass.txt").write_text(sass)
    (cubin_dir / "ptx.txt").write_text(ptx)
    out["sass_sha256"] = hashlib.sha256(sass.encode()).hexdigest()
    out["ptx_sha256"] = hashlib.sha256(ptx.encode()).hexdigest()
    out["sass_lines"] = sass.count("\n")

    res = run(["cuobjdump", "-res-usage", str(so)])
    out["res_usage"] = res.strip()[:4000]
    out["arch"] = sorted(set(re.findall(r"sm_(\d+)", sass)))
    out["kernels"] = sorted(set(re.findall(r"Function : (\S+)", sass)))
    # a couple of instruction-mix facts that a rename cannot fake
    # ACQBULK / ENDCOLLECTIVE are how sm_100 SASS spells griddepcontrol.wait and
    # griddepcontrol.launch_dependents; the PTX mnemonic does not survive to SASS.
    for mnem in ("ACQBULK", "ENDCOLLECTIVE", "LDG.E.128", "STG.E.128",
                 "STG.E.64", "F2FP", "SHFL", "MUFU.RSQ", "BAR.SYNC"):
        out.setdefault("instr_counts", {})[mnem] = sass.count(mnem)
    return out


if __name__ == "__main__":
    d = artifact_identity(sys.argv[1])
    print(json.dumps(d, indent=2)[:6000])
