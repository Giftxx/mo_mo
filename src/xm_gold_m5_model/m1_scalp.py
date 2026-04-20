from __future__ import annotations

import pandas as pd


def _atr_like(frame: pd.DataFrame, period: int = 14) -> pd.Series:
    high_low = frame["high"] - frame["low"]
    high_close = (frame["high"] - frame["close"].shift(1)).abs()
    low_close = (frame["low"] - frame["close"].shift(1)).abs()
    return pd.concat([high_low, high_close, low_close], axis=1).max(axis=1).rolling(period).mean()


def _ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def _side_from_forecast(signal: dict) -> str:
    forecast = signal.get("forecast_context") or {}
    action = str(forecast.get("action", "WAIT")).upper()
    if action in {"BUY", "SELL"}:
        return action
    action = str(signal.get("action", "WAIT")).upper()
    return action if action in {"BUY", "SELL"} else "WAIT"


def score_m1_scalp(m1_bars: pd.DataFrame, m5_signal: dict) -> dict:
    if m1_bars.empty or len(m1_bars) < 30:
        return {
            "state": "WAIT",
            "reason": "m1_data_not_enough",
        }

    frame = m1_bars.copy().sort_values("timestamp").reset_index(drop=True)
    frame["ema_9"] = _ema(frame["close"], 9)
    frame["ema_21"] = _ema(frame["close"], 21)
    frame["atr_14"] = _atr_like(frame, 14)
    frame["range"] = frame["high"] - frame["low"]
    frame["body"] = (frame["close"] - frame["open"]).abs()
    frame["close_to_low"] = (frame["close"] - frame["low"]) / frame["range"].replace(0.0, pd.NA)
    frame["close_to_high"] = (frame["high"] - frame["close"]) / frame["range"].replace(0.0, pd.NA)

    latest = frame.iloc[-1]
    prev = frame.iloc[-2]
    atr = float(latest.get("atr_14", 0.0) or 0.0)
    if atr <= 0:
        return {
            "state": "WAIT",
            "reason": "m1_atr_not_ready",
        }

    side = _side_from_forecast(m5_signal)
    forecast = m5_signal.get("forecast_context") or {}
    confidence = float(forecast.get("confidence", 0.0) or 0.0)
    close = float(latest["close"])
    spread = float(latest.get("spread", 0.0) or 0.0)
    body_atr = float(latest["body"] / atr) if atr else 0.0
    ema_gap = float(latest["ema_9"] - latest["ema_21"])
    recent_high = float(frame["high"].tail(12).max())
    recent_low = float(frame["low"].tail(12).min())
    structure_high = float(frame["high"].tail(24).max())
    structure_low = float(frame["low"].tail(24).min())
    prev_high = float(frame["high"].tail(12).iloc[:-1].max())
    prev_low = float(frame["low"].tail(12).iloc[:-1].min())

    bullish_reclaim = (
        side == "BUY"
        and close > float(latest["ema_9"])
        and float(prev["close"]) <= float(prev["ema_9"])
        and float(latest["close_to_low"] or 0.0) > 0.58
    )
    bullish_breakout = side == "BUY" and close > prev_high and body_atr >= 0.35
    bearish_reclaim = (
        side == "SELL"
        and close < float(latest["ema_9"])
        and float(prev["close"]) >= float(prev["ema_9"])
        and float(latest["close_to_high"] or 0.0) > 0.58
    )
    bearish_breakdown = side == "SELL" and close < prev_low and body_atr >= 0.35

    m5_trade_ready = str(m5_signal.get("signal_state", "no-trade")) == "trade"
    enough_confidence = confidence >= 0.30
    spread_ok = spread <= atr * 0.20

    if side == "BUY":
        state = "BUY_NOW" if spread_ok and (m5_trade_ready or enough_confidence) and (bullish_reclaim or bullish_breakout) else "BUY_WATCH"
        entry = close
        stop_loss = min(recent_low, structure_low, close - atr * 1.20) - spread
        take_profit = entry + max((entry - stop_loss) * 1.15, atr * 1.50)
        reason = "m1_buy_trigger_ready" if state == "BUY_NOW" else "m1_wait_buy_trigger"
    elif side == "SELL":
        state = "SELL_NOW" if spread_ok and (m5_trade_ready or enough_confidence) and (bearish_reclaim or bearish_breakdown) else "SELL_WATCH"
        entry = close
        stop_loss = max(recent_high, structure_high, close + atr * 1.20) + spread
        take_profit = entry - max((stop_loss - entry) * 1.15, atr * 1.50)
        reason = "m1_sell_trigger_ready" if state == "SELL_NOW" else "m1_wait_sell_trigger"
    else:
        return {
            "state": "WAIT",
            "side": "WAIT",
            "reason": "m5_forecast_wait",
            "latest_timestamp": latest["timestamp"].isoformat(),
            "confidence": confidence,
            "m1_atr": atr,
            "ema_gap": ema_gap,
            "spread": spread,
        }

    return {
        "state": state,
        "side": side,
        "latest_timestamp": latest["timestamp"].isoformat(),
        "reason": reason,
        "entry": float(entry),
        "stop_loss": float(stop_loss),
        "take_profit": float(take_profit),
        "confidence": confidence,
        "m1_atr": float(atr),
        "ema_gap": float(ema_gap),
        "spread": float(spread),
        "bullish_reclaim": bool(bullish_reclaim),
        "bullish_breakout": bool(bullish_breakout),
        "bearish_reclaim": bool(bearish_reclaim),
        "bearish_breakdown": bool(bearish_breakdown),
    }
