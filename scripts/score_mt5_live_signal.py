from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from xm_gold_m5_model.live_signal import fetch_live_signal_payload  # noqa: E402
from xm_gold_m5_model.config import ModelConfig  # noqa: E402
from xm_gold_m5_model.mt5_io import Mt5ConnectionSettings  # noqa: E402
from xm_gold_m5_model.profiles import apply_profile  # noqa: E402
from xm_gold_m5_model.terminal_view import format_terminal_signal  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Score the latest live MT5 signal from recent bars.")
    parser.add_argument("--model", required=True, help="Trained model bundle path.")
    parser.add_argument("--symbol", help="MT5 symbol name. If omitted, auto-detects a gold symbol.")
    parser.add_argument("--timeframe", default="M5", help="Timeframe such as M5, M15, H1.")
    parser.add_argument("--bars", type=int, default=5000, help="How many recent bars to fetch. Default: 5000.")
    parser.add_argument("--terminal-path", help="Optional MT5 terminal executable path.")
    parser.add_argument("--login", type=int, help="Optional MT5 account login.")
    parser.add_argument("--password", help="Optional MT5 account password.")
    parser.add_argument("--server", help="Optional MT5 server name.")
    parser.add_argument(
        "--pretty",
        action="store_true",
        help="Print a human-friendly terminal summary instead of JSON.",
    )
    parser.add_argument(
        "--crypto-mode",
        action="store_true",
        help="Use crypto-friendly candidate and session filters.",
    )
    parser.add_argument(
        "--profile",
        default="balanced",
        choices=["balanced", "active", "aggressive_5_6", "small_port"],
        help="Signal profile: balanced (default), active, aggressive_5_6, small_port.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = Mt5ConnectionSettings(
        terminal_path=args.terminal_path,
        login=args.login,
        password=args.password,
        server=args.server,
    )
    config = apply_profile(ModelConfig(), args.profile)
    if args.crypto_mode:
        config.crypto_mode = True
        config.live_allow_all_sessions = True
        config.live_range_reversion_enabled = True
    payload = fetch_live_signal_payload(
        model_path=args.model,
        symbol=args.symbol,
        timeframe=args.timeframe,
        bars=args.bars,
        mt5_settings=settings,
        config=config,
    )
    if args.pretty:
        print(format_terminal_signal(payload))
    else:
        print(json.dumps(payload, indent=2, default=str))


if __name__ == "__main__":
    main()
