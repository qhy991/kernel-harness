"""Launch one serving-native task locally or with torchrun."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from serving_native.workloads import get_workload


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Accept --dry-run on either side of TASK despite REMAINDER parsing."""
    raw = list(sys.argv[1:] if argv is None else argv)
    dry_run = False
    filtered: list[str] = []
    for item in raw:
        if item == "--dry-run":
            dry_run = True
        else:
            filtered.append(item)

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task")
    parser.add_argument("runner_args", nargs=argparse.REMAINDER)
    args = parser.parse_args(filtered)
    args.dry_run = dry_run
    return args


def main() -> int:
    args = parse_args()
    workload = get_workload(args.task)
    # Keep the venv entry point instead of resolving its symlink to the base
    # interpreter.  ``python -m torch.distributed.run`` then preserves the
    # exact package set used by local tasks on every spawned rank.
    python = Path(sys.executable)
    runner = HERE / "runner.py"
    base = [str(runner), "--task", workload.name, *args.runner_args]

    if workload.world_size == 1:
        command = [str(python), *base]
    else:
        command = [
            str(python),
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc-per-node={workload.world_size}",
            *base,
        ]

    if args.dry_run:
        print(" ".join(command))
        return 0

    if workload.world_size > 1:
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        if visible:
            visible_count = len([item for item in visible.split(",") if item.strip()])
            if visible_count < workload.world_size:
                raise RuntimeError(
                    f"{workload.name} requires {workload.world_size} visible GPUs; "
                    f"CUDA_VISIBLE_DEVICES exposes {visible_count}"
                )
    return subprocess.call(command, cwd=REPO_ROOT)


if __name__ == "__main__":
    raise SystemExit(main())
