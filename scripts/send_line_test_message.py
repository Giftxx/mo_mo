from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from xm_gold_m5_model.line_messaging import (  # noqa: E402
    build_text_message,
    load_line_config,
    send_push_messages,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Send a test LINE push message.")
    parser.add_argument(
        "--message",
        default="XM GOLD M5 bot test message",
        help="Text to send to LINE.",
    )
    parser.add_argument("--line-token", help="LINE channel access token.")
    parser.add_argument("--line-to", help="LINE target user/group/room ID.")
    parser.add_argument(
        "--line-token-env",
        default="LINE_CHANNEL_ACCESS_TOKEN",
        help="Environment variable name for the LINE channel access token.",
    )
    parser.add_argument(
        "--line-to-env",
        default="LINE_TO_USER_ID",
        help="Environment variable name for the LINE target user/group/room ID.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_line_config(
        token=args.line_token,
        to=args.line_to,
        token_env=args.line_token_env,
        to_env=args.line_to_env,
    )
    result = send_push_messages(config, [build_text_message(args.message)])
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
