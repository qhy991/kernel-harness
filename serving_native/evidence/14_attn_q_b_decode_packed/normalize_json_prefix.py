#!/usr/bin/env python3
"""Extract and canonically render the first JSON value from a mixed log."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    text = args.source.read_text()
    value, end = json.JSONDecoder().raw_decode(text.lstrip())
    args.output.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    trailing = text.lstrip()[end:].strip()
    print(
        json.dumps(
            {
                "source": str(args.source),
                "output": str(args.output),
                "trailing_bytes_preserved_in_source": len(trailing.encode()),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
