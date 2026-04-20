from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from xm_gold_m5_model.mt5_io import (  # noqa: E402
    Mt5ConnectionSettings,
    export_rates,
    get_account_snapshot,
    initialize_mt5,
    resolve_symbol_name,
    save_frame,
    shutdown_mt5,
)


def parse_datetime(raw: str) -> datetime:
    normalized = raw.strip()
    if len(normalized) == 10:
        return datetime.fromisoformat(normalized).replace(tzinfo=timezone.utc)
    parsed = datetime.fromisoformat(normalized.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export MT5 OHLCV bars for training the M5 model.")
    parser.add_argument("--terminal-path", help="Optional MT5 terminal executable path.")
    parser.add_argument("--login", type=int, help="Optional MT5 account login.")
    parser.add_argument("--password", help="Optional MT5 account password.")
    parser.add_argument("--server", help="Optional MT5 server name.")
    parser.add_argument("--symbol", help="MT5 symbol name. If omitted, auto-detects a gold symbol.")
    parser.add_argument("--timeframe", default="M5", help="Timeframe such as M1, M5, M15, H1.")
    parser.add_argument("--start", help="UTC start datetime, e.g. 2025-01-01 or 2025-01-01T00:00:00Z.")
    parser.add_argument("--end", help="UTC end datetime, defaults to now.")
    parser.add_argument(
        "--days",
        type=int,
        default=365,
        help="How many days back to export if --start is omitted. Default: 365.",
    )
    parser.add_argument(
        "--output",
        default="data/raw/xauusd_m5.parquet",
        help="Output file path, .parquet or .csv.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    end_dt = parse_datetime(args.end) if args.end else datetime.now(timezone.utc)
    start_dt = parse_datetime(args.start) if args.start else end_dt - timedelta(days=args.days)

    settings = Mt5ConnectionSettings(
        terminal_path=args.terminal_path,
        login=args.login,
        password=args.password,
        server=args.server,
    )

    initialize_mt5(settings)
    try:
        symbol = resolve_symbol_name(args.symbol)
        bars = export_rates(symbol=symbol, timeframe=args.timeframe, start=start_dt, end=end_dt)
        output_path = save_frame(bars, args.output)

        payload = {
            "account": get_account_snapshot(),
            "symbol": symbol,
            "timeframe": args.timeframe.upper(),
            "start_utc": start_dt.isoformat(),
            "end_utc": end_dt.isoformat(),
            "rows": int(len(bars)),
            "output": str(output_path),
            "columns": list(bars.columns),
        }
        print(json.dumps(payload, indent=2, default=str))
    finally:
        shutdown_mt5()


if __name__ == "__main__":
    main()
