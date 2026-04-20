from __future__ import annotations

from datetime import datetime, timezone


def signal_is_trade(signal: dict) -> bool:
    return signal.get("signal_state") == "trade"


def build_alert_payload(
    *,
    symbol: str,
    timeframe: str,
    latest_bar_timestamp: str,
    latest_close: float,
    latest_spread: float,
    signal: dict,
) -> dict:
    return {
        "alert_timestamp": datetime.now(timezone.utc).isoformat(),
        "symbol": symbol,
        "timeframe": timeframe,
        "latest_bar_timestamp": latest_bar_timestamp,
        "latest_close": latest_close,
        "latest_spread": latest_spread,
        "signal": signal,
    }


def format_trade_alert(payload: dict) -> str:
    signal = payload["signal"]
    return (
        f"[TRADE ALERT] {payload['symbol']} {payload['timeframe']} "
        f"{signal.get('action', signal['direction'].upper())} "
        f"entry={signal['entry_min']:.2f}-{signal['entry_max']:.2f} "
        f"sl={signal['stop_loss']:.2f} "
        f"tp1={signal['take_profit_1']:.2f} "
        f"tp2={signal['take_profit_2']:.2f} "
        f"p={signal['probability']:.3f} "
        f"expR={signal.get('expected_r', 0.0):.2f}"
    )


def try_beep() -> bool:
    try:
        import winsound

        winsound.MessageBeep(winsound.MB_ICONEXCLAMATION)
        return True
    except Exception:
        return False
