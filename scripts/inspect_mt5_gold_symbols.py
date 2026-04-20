from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from xm_gold_m5_model.mt5_io import (  # noqa: E402
    Mt5ConnectionSettings,
    get_account_snapshot,
    initialize_mt5,
    list_gold_symbols,
    resolve_symbol_name,
    shutdown_mt5,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect MT5 gold symbols available in the current account.")
    parser.add_argument("--terminal-path", help="Optional MT5 terminal executable path.")
    parser.add_argument("--login", type=int, help="Optional MT5 account login.")
    parser.add_argument("--password", help="Optional MT5 account password.")
    parser.add_argument("--server", help="Optional MT5 server name.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = Mt5ConnectionSettings(
        terminal_path=args.terminal_path,
        login=args.login,
        password=args.password,
        server=args.server,
    )

    initialize_mt5(settings)
    try:
        symbols = [item.to_dict() for item in list_gold_symbols()]
        payload = {
            "account": get_account_snapshot(),
            "gold_symbols": symbols,
            "auto_resolved_symbol": resolve_symbol_name() if symbols else None,
        }
        print(json.dumps(payload, indent=2, default=str))
    finally:
        shutdown_mt5()


if __name__ == "__main__":
    main()
