#!/usr/bin/env python3
"""Audit a task-27 default-off control artifact."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from default_off_control import audit_result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("result", type=Path)
    parser.add_argument("--no-verify-files", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    document = json.loads(args.result.read_text())
    report = audit_result(document, verify_files=not args.no_verify_files)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    elif report["valid"]:
        print(f"VALID default-off control mode={report['mode']}")
    else:
        print("INVALID default-off control")
        for error in report["errors"]:
            print(f"- {error}")
    return 0 if report["valid"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
