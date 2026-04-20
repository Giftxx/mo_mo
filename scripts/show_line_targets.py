from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Show the latest LINE user/group/room IDs captured by the webhook.")
    parser.add_argument(
        "--latest-targets-json",
        default="artifacts/latest_line_targets.json",
        help="Path to the latest captured LINE targets JSON file.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    path = Path(args.latest_targets_json)
    if not path.exists():
        raise FileNotFoundError(f"Target file not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
