from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .config import ModelConfig


def default_paper_state() -> dict:
    return {
        "next_trade_id": 1,
        "open_trade": None,
        "total_signals": 0,
        "total_entries": 0,
        "closed_trades": 0,
        "wins": 0,
        "losses": 0,
        "total_realized_r": 0.0,
    }


def load_paper_state(path: str | Path) -> dict:
    state_path = Path(path)
    if not state_path.exists():
        return default_paper_state()

    state = json.loads(state_path.read_text(encoding="utf-8"))
    merged = default_paper_state()
    merged.update(state)
    return merged


def save_paper_state(path: str | Path, state: dict) -> Path:
    state_path = Path(path)
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(state, indent=2, default=str), encoding="utf-8")
    return state_path


def summarize_paper_state(state: dict) -> dict:
    closed = int(state.get("closed_trades", 0))
    wins = int(state.get("wins", 0))
    total_entries = int(state.get("total_entries", 0))
    total_signals = max(int(state.get("total_signals", 0)), total_entries)
    total_realized_r = float(state.get("total_realized_r", 0.0))
    return {
        "has_open_trade": state.get("open_trade") is not None,
        "open_trade": state.get("open_trade"),
        "total_signals": total_signals,
        "total_entries": total_entries,
        "closed_trades": closed,
        "wins": wins,
        "losses": int(state.get("losses", 0)),
        "win_rate": float(wins / closed) if closed else 0.0,
        "total_realized_r": total_realized_r,
        "avg_realized_r": float(total_realized_r / closed) if closed else 0.0,
    }


def _side_multiplier(direction: str) -> int:
    return 1 if direction == "long" else -1


def _trade_id(state: dict) -> str:
    trade_id = f"paper-{int(state['next_trade_id'])}"
    state["next_trade_id"] = int(state["next_trade_id"]) + 1
    return trade_id


def _price_with_costs(base_price: float, spread: float, direction: str, config: ModelConfig, *, is_entry: bool) -> float:
    spread_multiplier = config.paper_entry_spread_multiplier if is_entry else config.paper_exit_spread_multiplier
    slippage_multiplier = config.paper_slippage_spread_multiplier
    penalty = (spread * spread_multiplier) + (spread * slippage_multiplier)
    if direction == "long":
        return base_price + penalty if is_entry else base_price - penalty
    return base_price - penalty if is_entry else base_price + penalty


def maybe_open_paper_trade(state: dict, payload: dict, config: ModelConfig) -> dict | None:
    if state.get("open_trade") is not None:
        return None

    signal = payload["signal"]
    if signal.get("signal_state") != "trade":
        return None

    trade = {
        "trade_id": _trade_id(state),
        "symbol": payload["symbol"],
        "timeframe": payload["timeframe"],
        "setup_name": signal["setup_name"],
        "trade_plan_name": signal.get("trade_plan_name"),
        "trade_plan_trigger": signal.get("trade_plan_trigger"),
        "trade_plan_note": signal.get("trade_plan_note"),
        "action": signal["action"],
        "direction": signal["direction"],
        "session_name": signal.get("session_name", "other"),
        "market_bias": signal.get("market_bias", "neutral"),
        "market_regime": signal.get("market_regime", "transition"),
        "regime_phase": signal.get("regime_phase", "breakout"),
        "current_regime": signal.get("current_regime", "TRANSITION"),
        "setup_state": signal.get("setup_state", "WAIT"),
        "setup_state_reason": signal.get("setup_state_reason", "none"),
        "entry_block_reason": signal.get("entry_block_reason", "none"),
        "quality_filter_score": float(signal.get("quality_filter_score", 0.0) or 0.0),
        "timing_layer_score": float(signal.get("timing_layer_score", 0.0) or 0.0),
        "confidence_score": float(signal.get("confidence_score", 0.0) or 0.0),
        "confidence_band": signal.get("confidence_band", "skip"),
        "entry_zone_distance_atr": signal.get("entry_zone_distance_atr"),
        "status": "pending_entry",
        "entry_mode": config.paper_fill_entry_mode,
        "entry_timestamp": payload["latest_bar_timestamp"],
        "last_checked_bar_timestamp": payload["latest_bar_timestamp"],
        "signal_entry_price": float(signal["entry_price"]),
        "entry_price": float(signal["entry_price"]),
        "entry_min": float(signal["entry_min"]),
        "entry_max": float(signal["entry_max"]),
        "stop_loss": float(signal["stop_loss"]),
        "take_profit_1": float(signal["take_profit_1"]),
        "take_profit_2": float(signal["take_profit_2"]),
        "probability": float(signal["probability"]),
        "expected_r": float(signal["expected_r"]),
        "edge_score": float(signal["edge_score"]),
        "reward_to_risk": float(signal["reward_to_risk"]),
        "expiry_bars": int(signal["expiry_bars"]),
        "bars_open": 0,
        "signal_spread": float(payload.get("latest_spread", 0.0)),
    }
    state["open_trade"] = trade
    state["total_signals"] = int(state.get("total_signals", 0)) + 1

    return {
        "event": "paper_signal",
        "event_timestamp": datetime.now(timezone.utc).isoformat(),
        "trade": trade,
    }


def maybe_open_paper_scout_trade(state: dict, payload: dict, config: ModelConfig) -> dict | None:
    if not config.paper_scout_enabled or state.get("open_trade") is not None:
        return None

    signal = payload["signal"]
    if signal.get("signal_state") == "trade":
        return None

    scalp = payload.get("m1_scalp") or {}
    scalp_state = str(scalp.get("state", "WAIT")).upper()
    if scalp_state not in {"BUY_NOW", "SELL_NOW", "BUY_WATCH", "SELL_WATCH"}:
        return None

    confidence = float(scalp.get("confidence", 0.0) or 0.0)
    min_confidence = (
        config.paper_scout_min_confidence
        if scalp_state.endswith("_NOW")
        else config.paper_scout_watch_min_confidence
    )
    if confidence < min_confidence:
        return None

    action = "BUY" if scalp_state.startswith("BUY") else "SELL"
    direction = "long" if action == "BUY" else "short"
    entry_price = float(scalp["entry"])
    stop_loss = float(scalp["stop_loss"])
    take_profit = float(scalp["take_profit"])
    risk_distance = abs(entry_price - stop_loss)
    reward_distance = abs(take_profit - entry_price)
    if risk_distance <= 0 or reward_distance <= 0:
        return None

    trade = {
        "trade_id": _trade_id(state),
        "symbol": payload["symbol"],
        "timeframe": "M1",
        "source_timeframe": payload["timeframe"],
        "setup_name": "m1_scout",
        "source_setup_name": signal.get("setup_name", "none"),
        "action": action,
        "direction": direction,
        "session_name": signal.get("session_name", "other"),
        "market_bias": signal.get("market_bias", "neutral"),
        "market_regime": signal.get("market_regime", "transition"),
        "regime_phase": signal.get("regime_phase", "breakout"),
        "current_regime": signal.get("current_regime", "TRANSITION"),
        "setup_state": signal.get("setup_state", "WAIT"),
        "setup_state_reason": signal.get("setup_state_reason", "none"),
        "entry_block_reason": signal.get("entry_block_reason", "none"),
        "quality_filter_score": float(signal.get("quality_filter_score", 0.0) or 0.0),
        "timing_layer_score": float(signal.get("timing_layer_score", 0.0) or 0.0),
        "confidence_score": float(signal.get("confidence_score", 0.0) or 0.0),
        "confidence_band": signal.get("confidence_band", "skip"),
        "entry_zone_distance_atr": signal.get("entry_zone_distance_atr"),
        "status": "pending_entry",
        "entry_mode": config.paper_fill_entry_mode,
        "entry_timestamp": scalp.get("latest_timestamp") or payload["latest_bar_timestamp"],
        "last_checked_bar_timestamp": scalp.get("latest_timestamp") or payload["latest_bar_timestamp"],
        "signal_entry_price": entry_price,
        "entry_price": entry_price,
        "entry_min": entry_price,
        "entry_max": entry_price,
        "stop_loss": stop_loss,
        "take_profit_1": take_profit,
        "take_profit_2": take_profit,
        "probability": confidence,
        "expected_r": reward_distance / risk_distance,
        "edge_score": confidence * (reward_distance / risk_distance),
        "reward_to_risk": reward_distance / risk_distance,
        "expiry_bars": int(config.paper_scout_expiry_bars),
        "bars_open": 0,
        "signal_spread": float(scalp.get("spread", payload.get("latest_spread", 0.0)) or 0.0),
        "is_scout": True,
        "scout_reason": scalp.get("reason", "m1_scout"),
        "scout_state": scalp_state,
    }
    state["open_trade"] = trade
    state["total_signals"] = int(state.get("total_signals", 0)) + 1

    return {
        "event": "paper_scout_signal",
        "event_timestamp": datetime.now(timezone.utc).isoformat(),
        "trade": trade,
    }


def _close_open_trade(state: dict, trade: dict, event: dict) -> dict:
    realized_r = float(event["realized_r"])
    state["closed_trades"] = int(state.get("closed_trades", 0)) + 1
    state["total_realized_r"] = float(state.get("total_realized_r", 0.0)) + realized_r
    if realized_r > 0:
        state["wins"] = int(state.get("wins", 0)) + 1
    else:
        state["losses"] = int(state.get("losses", 0)) + 1
    state["open_trade"] = None
    return event


def _build_exit_event(trade: dict, bar: pd.Series, exit_reason: str, exit_price: float, realized_r: float) -> dict:
    return {
        "event": "paper_close",
        "event_timestamp": datetime.now(timezone.utc).isoformat(),
        "trade_id": trade["trade_id"],
        "symbol": trade["symbol"],
        "timeframe": trade["timeframe"],
        "setup_name": trade["setup_name"],
        "trade_plan_name": trade.get("trade_plan_name"),
        "trade_plan_trigger": trade.get("trade_plan_trigger"),
        "action": trade["action"],
        "direction": trade["direction"],
        "session_name": trade.get("session_name", "other"),
        "market_bias": trade.get("market_bias", "neutral"),
        "market_regime": trade.get("market_regime", "transition"),
        "regime_phase": trade.get("regime_phase", "breakout"),
        "current_regime": trade.get("current_regime", "TRANSITION"),
        "setup_state": trade.get("setup_state", "WAIT"),
        "setup_state_reason": trade.get("setup_state_reason", "none"),
        "entry_block_reason": trade.get("entry_block_reason", "none"),
        "entry_timestamp": trade["entry_timestamp"],
        "filled_timestamp": trade.get("filled_timestamp"),
        "exit_timestamp": bar["timestamp"].isoformat(),
        "signal_entry_price": float(trade.get("signal_entry_price", trade["entry_price"])),
        "entry_price": float(trade["entry_price"]),
        "exit_price": float(exit_price),
        "stop_loss": float(trade["stop_loss"]),
        "take_profit_1": float(trade["take_profit_1"]),
        "take_profit_2": float(trade["take_profit_2"]),
        "probability": float(trade["probability"]),
        "expected_r": float(trade["expected_r"]),
        "edge_score": float(trade["edge_score"]),
        "quality_filter_score": float(trade.get("quality_filter_score", 0.0) or 0.0),
        "timing_layer_score": float(trade.get("timing_layer_score", 0.0) or 0.0),
        "confidence_score": float(trade.get("confidence_score", 0.0) or 0.0),
        "confidence_band": str(trade.get("confidence_band", "skip")),
        "entry_zone_distance_atr": trade.get("entry_zone_distance_atr"),
        "reward_to_risk": float(trade["reward_to_risk"]),
        "bars_open": int(trade["bars_open"]),
        "exit_reason": exit_reason,
        "realized_r": float(realized_r),
        "is_scout": bool(trade.get("is_scout", False)),
        "source_setup_name": trade.get("source_setup_name"),
        "scout_reason": trade.get("scout_reason"),
    }


def _build_fill_event(trade: dict, bar: pd.Series) -> dict:
    return {
        "event": "paper_open",
        "event_timestamp": datetime.now(timezone.utc).isoformat(),
        "trade": trade.copy(),
        "fill_bar_timestamp": bar["timestamp"].isoformat(),
    }


def process_paper_trade_bars(state: dict, bars: pd.DataFrame, config: ModelConfig) -> list[dict]:
    trade = state.get("open_trade")
    if trade is None or bars.empty:
        return []

    last_checked = pd.to_datetime(trade.get("last_checked_bar_timestamp", trade["entry_timestamp"]), utc=True)
    future_bars = bars[bars["timestamp"] > last_checked].copy()
    if future_bars.empty:
        return []

    events: list[dict] = []
    side = _side_multiplier(str(trade["direction"]))

    for _, bar in future_bars.iterrows():
        if str(trade.get("status", "open")).lower() == "pending_entry":
            base_entry_price = float(bar["open"]) if config.paper_fill_entry_mode == "next_bar_open" else float(
                trade["signal_entry_price"]
            )
            fill_spread = float(bar.get("spread", trade.get("signal_spread", 0.0)) or 0.0)
            filled_entry = _price_with_costs(
                base_entry_price,
                fill_spread,
                str(trade["direction"]),
                config,
                is_entry=True,
            )
            trade["status"] = "open"
            trade["filled_timestamp"] = bar["timestamp"].isoformat()
            trade["entry_price"] = float(filled_entry)
            trade["entry_fill_basis_price"] = float(base_entry_price)
            trade["entry_fill_spread"] = float(fill_spread)
            state["total_entries"] = int(state.get("total_entries", 0)) + 1
            events.append(_build_fill_event(trade, bar))

        trade["last_checked_bar_timestamp"] = bar["timestamp"].isoformat()
        trade["bars_open"] = int(trade.get("bars_open", 0)) + 1

        risk_distance = abs(float(trade["entry_price"]) - float(trade["stop_loss"]))
        if risk_distance <= 0:
            continue

        high = float(bar["high"])
        low = float(bar["low"])
        close = float(bar["close"])
        spread = float(bar.get("spread", trade.get("entry_fill_spread", trade.get("signal_spread", 0.0))) or 0.0)
        hit_stop = low <= float(trade["stop_loss"]) if side == 1 else high >= float(trade["stop_loss"])
        hit_tp1 = high >= float(trade["take_profit_1"]) if side == 1 else low <= float(trade["take_profit_1"])

        stop_exit_price = _price_with_costs(float(trade["stop_loss"]), spread, str(trade["direction"]), config, is_entry=False)
        tp1_exit_price = _price_with_costs(float(trade["take_profit_1"]), spread, str(trade["direction"]), config, is_entry=False)
        timeout_exit_price = _price_with_costs(close, spread, str(trade["direction"]), config, is_entry=False)

        if hit_stop and hit_tp1:
            realized_r = ((stop_exit_price - float(trade["entry_price"])) * side) / risk_distance
            event = _build_exit_event(
                trade,
                bar,
                exit_reason="ambiguous_bar_stop_loss",
                exit_price=stop_exit_price,
                realized_r=realized_r,
            )
            events.append(_close_open_trade(state, trade, event))
            break

        if hit_tp1:
            realized_r = ((tp1_exit_price - float(trade["entry_price"])) * side) / risk_distance
            event = _build_exit_event(
                trade,
                bar,
                exit_reason="tp1",
                exit_price=tp1_exit_price,
                realized_r=realized_r,
            )
            events.append(_close_open_trade(state, trade, event))
            break

        if hit_stop:
            realized_r = ((stop_exit_price - float(trade["entry_price"])) * side) / risk_distance
            event = _build_exit_event(
                trade,
                bar,
                exit_reason="stop_loss",
                exit_price=stop_exit_price,
                realized_r=realized_r,
            )
            events.append(_close_open_trade(state, trade, event))
            break

        if trade["bars_open"] >= int(trade["expiry_bars"]):
            realized_r = ((timeout_exit_price - float(trade["entry_price"])) * side) / risk_distance
            exit_reason = "timeout_positive" if realized_r > 0 else "timeout_negative"
            event = _build_exit_event(
                trade,
                bar,
                exit_reason=exit_reason,
                exit_price=timeout_exit_price,
                realized_r=realized_r,
            )
            events.append(_close_open_trade(state, trade, event))
            break

    return events


def format_paper_event(event: dict) -> str:
    separator = "-" * 80
    if event["event"] in {"paper_signal", "paper_scout_signal"}:
        trade = event["trade"]
        label = "PAPER SCOUT" if event["event"] == "paper_scout_signal" else "PAPER SIGNAL"
        return (
            f"{separator}\n"
            f"[{label}] {trade['trade_id']} {trade['symbol']} {trade['timeframe']} "
            f"{trade['action']} planned={trade['entry_price']:.2f} sl={trade['stop_loss']:.2f} "
            f"tp1={trade['take_profit_1']:.2f} setup={trade['setup_name']}"
        )

    if event["event"] == "paper_open":
        trade = event["trade"]
        return (
            f"{separator}\n"
            f"[PAPER OPEN] {trade['trade_id']} {trade['symbol']} {trade['timeframe']} "
            f"{trade['action']} entry={trade['entry_price']:.2f} sl={trade['stop_loss']:.2f} "
            f"tp1={trade['take_profit_1']:.2f} setup={trade['setup_name']}"
        )

    return (
        f"{separator}\n"
        f"[PAPER CLOSE] {event['trade_id']} {event['symbol']} {event['timeframe']} "
        f"{event['action']} exit={event['exit_price']:.2f} r={event['realized_r']:.2f} "
        f"reason={event['exit_reason']}"
    )
