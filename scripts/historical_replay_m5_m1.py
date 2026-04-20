from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from xm_gold_m5_model.config import ModelConfig
from xm_gold_m5_model.data import load_bars
from xm_gold_m5_model.m1_scalp import score_m1_scalp
from xm_gold_m5_model.profiles import apply_profile
from xm_gold_m5_model.paper_trade import (
    default_paper_state,
    maybe_open_paper_scout_trade,
    maybe_open_paper_trade,
    process_paper_trade_bars,
    summarize_paper_state,
)
from xm_gold_m5_model.signal import (
    _apply_selected_trade_plan,
    _chart_pattern_context,
    _forecast_context,
    _market_structure_context,
    _news_context,
    _recent_activity_summary,
    _regime_context,
    _select_trade_plan,
    _zone_plan_context,
    load_artifacts,
    score_signal_frame,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Replay historical GOLD M5 + M1 timing with the current live paper-trade logic."
    )
    parser.add_argument(
        "--data-m5",
        default="data/raw/GOLD_M5.parquet",
        help="CSV or Parquet file with GOLD M5 bars.",
    )
    parser.add_argument(
        "--data-m1",
        default="data/raw/GOLD_M1.parquet",
        help="CSV or Parquet file with GOLD M1 bars used for timing/scout replay. Required only when --paper-scout is enabled.",
    )
    parser.add_argument(
        "--model",
        default="artifacts/GOLD_M5_meta_model.joblib",
        help="Trained model bundle path.",
    )
    parser.add_argument(
        "--profile",
        default="balanced",
        help="Config profile to use: balanced or active.",
    )
    parser.add_argument("--symbol", default="GOLD", help="Symbol name written into replay outputs.")
    parser.add_argument("--start", help="Optional inclusive UTC start timestamp, e.g. 2026-01-01 or 2026-01-01T00:00:00Z.")
    parser.add_argument("--end", help="Optional inclusive UTC end timestamp.")
    parser.add_argument("--recent", type=int, default=15, help="How many recent closed trades to include in summary.")
    parser.add_argument(
        "--output-trades",
        default="artifacts/GOLD_M5_historical_replay_trades.csv",
        help="CSV path for replay closed trades.",
    )
    parser.add_argument(
        "--output-summary",
        default="artifacts/GOLD_M5_historical_replay_summary.json",
        help="JSON path for replay summary.",
    )
    parser.add_argument(
        "--output-events",
        default="artifacts/GOLD_M5_historical_replay_events.jsonl",
        help="JSONL path for replay events.",
    )
    parser.add_argument(
        "--paper-scout",
        action="store_true",
        help="Enable M1 scout entries during historical replay.",
    )
    return parser.parse_args()


def _parse_optional_timestamp(raw: str | None) -> pd.Timestamp | None:
    if not raw:
        return None
    return pd.Timestamp(raw, tz="UTC") if "Z" in raw or "+" in raw else pd.Timestamp(raw).tz_localize("UTC")


def _filter_by_range(frame: pd.DataFrame, start: pd.Timestamp | None, end: pd.Timestamp | None) -> pd.DataFrame:
    filtered = frame.copy()
    if start is not None:
        filtered = filtered[filtered["timestamp"] >= start]
    if end is not None:
        filtered = filtered[filtered["timestamp"] <= end]
    return filtered.reset_index(drop=True)


def _build_signal_snapshot(latest: pd.Series, recent_scored: pd.DataFrame, config: ModelConfig) -> dict:
    recent_activity = _recent_activity_summary(recent_scored, config)
    regime_context = _regime_context(latest, config)
    news_context = _news_context(latest)
    chart_pattern_context = _chart_pattern_context(latest)
    market_structure_context = _market_structure_context(latest)
    market_bias = str(latest.get("market_bias", "neutral"))
    bias_score = float(latest.get("bias_score", 0.0) or 0.0)
    market_regime = str(regime_context.get("regime", latest.get("market_regime", "transition")))
    forecast_context = _forecast_context(
        latest,
        regime_context,
        chart_pattern_context,
        market_structure_context,
        market_bias,
        bias_score,
    )
    zone_plan_context = _zone_plan_context(
        latest,
        config,
        regime_context,
        chart_pattern_context,
        market_structure_context,
        forecast_context,
        market_bias,
        bias_score,
    )
    selected_trade_plan = _select_trade_plan(
        zone_plan_context,
        str(latest.get("action", "WAIT")),
        str(latest.get("setup_name", "none")),
    )

    if int(latest.get("is_candidate", 0)) != 1:
        reason = "no_valid_candidate"
        if regime_context:
            suggested = str(regime_context.get("suggested_action", "wait_clarity"))
            reason_map = {
                "watch_buy_confirmed": "sideway_buy_confirmation_ready",
                "watch_sell_confirmed": "sideway_sell_confirmation_ready",
                "wait_middle": "sideway_mid_range_wait",
                "watch_buy": "sideway_buy_zone_watch_confirmation",
                "watch_sell": "sideway_sell_zone_watch_confirmation",
                "watch_buy_pullback": "trend_up_wait_pullback",
                "watch_buy_breakout": "trend_up_wait_breakout",
                "watch_sell_pullback": "trend_down_wait_pullback",
                "watch_sell_breakout": "trend_down_wait_breakout",
                "wait_clarity": "transition_wait_clarity",
            }
            reason = reason_map.get(suggested, reason)
        result = {
            "timestamp": latest["timestamp"].isoformat(),
            "signal_state": "no-trade",
            "action": "WAIT",
            "session_name": str(latest.get("session_name", "other")),
            "market_bias": market_bias,
            "bias_score": bias_score,
            "regime_phase": str(latest.get("regime_phase", "breakout")),
            "quality_filter_score": float(latest.get("quality_filter_score", 0.0) or 0.0),
            "timing_layer_score": float(latest.get("timing_layer_score", 0.0) or 0.0),
            "confidence_score": float(latest.get("confidence_score", 0.0) or 0.0),
            "confidence_band": str(latest.get("confidence_band", "skip")),
            "entry_zone_distance_atr": latest.get("entry_zone_distance_atr"),
            "reason": reason,
            "recent_activity": recent_activity,
            "regime_context": regime_context,
            "market_regime": market_regime,
            "news_context": news_context,
            "chart_pattern_context": chart_pattern_context,
            "market_structure_context": market_structure_context,
            "forecast_context": forecast_context,
            "zone_plan_context": zone_plan_context,
        }
        return result

    if str(latest.get("signal_state", "no-trade")) != "trade":
        result = {
            "timestamp": latest["timestamp"].isoformat(),
            "signal_state": "no-trade",
            "action": "WAIT",
            "blocked_action": str(latest.get("action", "WAIT")),
            "session_name": str(latest.get("session_name", "other")),
            "market_bias": market_bias,
            "bias_score": bias_score,
            "regime_phase": str(latest.get("regime_phase", "breakout")),
            "quality_filter_score": float(latest.get("quality_filter_score", 0.0) or 0.0),
            "timing_layer_score": float(latest.get("timing_layer_score", 0.0) or 0.0),
            "confidence_score": float(latest.get("confidence_score", 0.0) or 0.0),
            "confidence_band": str(latest.get("confidence_band", "skip")),
            "entry_zone_distance_atr": latest.get("entry_zone_distance_atr"),
            "reason": str(latest.get("reason", "no-trade")),
            "probability": float(latest["probability"]) if pd.notna(latest.get("probability")) else None,
            "threshold": float(latest["threshold"]) if pd.notna(latest.get("threshold")) else None,
            "expected_r": float(latest["expected_r"]) if pd.notna(latest.get("expected_r")) else None,
            "expected_r_threshold": float(latest["expected_r_threshold"])
            if pd.notna(latest.get("expected_r_threshold"))
            else None,
            "edge_score": float(latest["edge_score"]) if pd.notna(latest.get("edge_score")) else None,
            "setup_name": str(latest.get("setup_name", "none")),
            "direction": str(latest.get("direction", "flat")),
            "active_regime_model": str(latest.get("active_regime_model", "global")),
            "entry_min": float(latest["entry_min"]) if pd.notna(latest.get("entry_min")) else None,
            "entry_max": float(latest["entry_max"]) if pd.notna(latest.get("entry_max")) else None,
            "entry_price": float(latest["entry_price"]) if pd.notna(latest.get("entry_price")) else None,
            "stop_loss": float(latest["stop_loss"]) if pd.notna(latest.get("stop_loss")) else None,
            "take_profit_1": float(latest["take_profit_1"]) if pd.notna(latest.get("take_profit_1")) else None,
            "take_profit_2": float(latest["take_profit_2"]) if pd.notna(latest.get("take_profit_2")) else None,
            "expiry_bars": int(latest.get("expiry_bars", 0) or 0),
            "reward_to_risk": float(latest["reward_to_risk"]) if pd.notna(latest.get("reward_to_risk")) else None,
            "recent_activity": recent_activity,
            "regime_context": regime_context,
            "market_regime": market_regime,
            "news_context": news_context,
            "chart_pattern_context": chart_pattern_context,
            "market_structure_context": market_structure_context,
            "forecast_context": forecast_context,
            "zone_plan_context": zone_plan_context,
        }
        return _apply_selected_trade_plan(result, selected_trade_plan)

    result = {
        "timestamp": latest["timestamp"].isoformat(),
        "signal_state": "trade",
        "action": str(latest["action"]),
        "session_name": str(latest.get("session_name", "other")),
        "market_bias": market_bias,
        "bias_score": bias_score,
        "regime_phase": str(latest.get("regime_phase", "breakout")),
        "quality_filter_score": float(latest.get("quality_filter_score", 0.0) or 0.0),
        "timing_layer_score": float(latest.get("timing_layer_score", 0.0) or 0.0),
        "confidence_score": float(latest.get("confidence_score", 0.0) or 0.0),
        "confidence_band": str(latest.get("confidence_band", "skip")),
        "entry_zone_distance_atr": latest.get("entry_zone_distance_atr"),
        "market_regime": market_regime,
        "active_regime_model": str(latest.get("active_regime_model", "global")),
        "probability": float(latest["probability"]),
        "threshold": float(latest["threshold"]),
        "expected_r": float(latest["expected_r"]),
        "expected_r_threshold": float(latest["expected_r_threshold"]),
        "edge_score": float(latest["edge_score"]),
        "setup_name": str(latest["setup_name"]),
        "direction": str(latest["direction"]),
        "entry_min": float(latest["entry_min"]),
        "entry_max": float(latest["entry_max"]),
        "entry_price": float(latest["entry_price"]),
        "stop_loss": float(latest["stop_loss"]),
        "take_profit_1": float(latest["take_profit_1"]),
        "take_profit_2": float(latest["take_profit_2"]),
        "expiry_bars": int(latest["expiry_bars"]),
        "reward_to_risk": float(latest["reward_to_risk"]),
        "recent_activity": recent_activity,
        "regime_context": regime_context,
        "news_context": news_context,
        "chart_pattern_context": chart_pattern_context,
        "market_structure_context": market_structure_context,
        "forecast_context": forecast_context,
        "zone_plan_context": zone_plan_context,
    }
    return _apply_selected_trade_plan(result, selected_trade_plan)


def summarize_group(frame: pd.DataFrame, group_cols: list[str]) -> list[dict]:
    if frame.empty:
        return []

    grouped = (
        frame.groupby(group_cols, dropna=False)
        .agg(
            trades=("trade_id", "count"),
            wins=("is_win", "sum"),
            total_realized_r=("realized_r", "sum"),
            avg_realized_r=("realized_r", "mean"),
            avg_probability=("probability", "mean"),
            avg_expected_r=("expected_r", "mean"),
            avg_edge_score=("edge_score", "mean"),
        )
        .reset_index()
    )
    grouped["win_rate"] = grouped["wins"] / grouped["trades"].replace(0, np.nan)
    grouped = grouped.sort_values(["total_realized_r", "avg_realized_r", "trades"], ascending=[False, False, False])
    return grouped.to_dict(orient="records")


def _write_events(path: Path, events: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for event in events:
            handle.write(json.dumps(event, default=str, ensure_ascii=False) + "\n")


def main() -> None:
    args = parse_args()
    config = ModelConfig()
    config = apply_profile(config, args.profile)
    config.paper_scout_enabled = bool(args.paper_scout)

    start = _parse_optional_timestamp(args.start)
    end = _parse_optional_timestamp(args.end)

    bars_m5 = _filter_by_range(load_bars(args.data_m5, config), start, end)
    bars_m1 = pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "spread"])
    if args.paper_scout:
        bars_m1 = _filter_by_range(load_bars(args.data_m1, config), start, end)
    if bars_m5.empty:
        raise ValueError("No M5 bars available after applying the selected replay range.")

    artifacts = load_artifacts(args.model)
    scored = score_signal_frame(bars_m5, artifacts, config).reset_index(drop=True)
    bars_m5 = bars_m5.reset_index(drop=True)
    bars_m1 = bars_m1.reset_index(drop=True)

    lookback = max(int(config.recent_activity_lookback_bars), 1)
    paper_state = default_paper_state()
    all_events: list[dict] = []
    m1_timestamps = bars_m1["timestamp"] if not bars_m1.empty else pd.Series(dtype="datetime64[ns, UTC]")

    for position, latest in scored.iterrows():
        current_timestamp = latest["timestamp"]
        recent_scored = scored.iloc[max(0, position - lookback + 1) : position + 1]

        m1_count = int(m1_timestamps.searchsorted(current_timestamp, side="right")) if args.paper_scout and not bars_m1.empty else 0
        m1_history = bars_m1.iloc[:m1_count] if args.paper_scout else pd.DataFrame()
        m1_window = bars_m1.iloc[max(0, m1_count - 240) : m1_count] if args.paper_scout else pd.DataFrame()
        m5_history = bars_m5.iloc[: position + 1]

        open_trade = paper_state.get("open_trade")
        if open_trade is not None:
            if args.paper_scout and str(open_trade.get("timeframe", "M5")).upper() == "M1":
                all_events.extend(process_paper_trade_bars(paper_state, m1_history, config))
            else:
                all_events.extend(process_paper_trade_bars(paper_state, m5_history, config))

        signal_snapshot = _build_signal_snapshot(latest, recent_scored, config)
        payload = {
            "symbol": args.symbol,
            "timeframe": "M5",
            "latest_bar_timestamp": current_timestamp.isoformat(),
            "latest_spread": float(latest.get("spread", 0.0) or 0.0),
            "signal": signal_snapshot,
        }
        if args.paper_scout:
            payload["m1_scalp"] = score_m1_scalp(m1_window, signal_snapshot)

        event = maybe_open_paper_trade(paper_state, payload, config)
        if event is not None:
            all_events.append(event)
        elif config.paper_scout_enabled:
            scout_event = maybe_open_paper_scout_trade(paper_state, payload, config)
            if scout_event is not None:
                all_events.append(scout_event)

    closed_events = [event for event in all_events if event.get("event") == "paper_close"]
    closed_trades = pd.DataFrame(closed_events)
    if closed_trades.empty:
        closed_trades = pd.DataFrame(
            columns=[
                "trade_id",
                "symbol",
                "timeframe",
                "setup_name",
                "source_setup_name",
                "action",
                "direction",
                "session_name",
                "market_bias",
                "entry_timestamp",
                "filled_timestamp",
                "exit_timestamp",
                "entry_price",
                "exit_price",
                "stop_loss",
                "take_profit_1",
                "take_profit_2",
                "probability",
                "expected_r",
                "edge_score",
                "reward_to_risk",
                "bars_open",
                "exit_reason",
                "realized_r",
                "is_scout",
                "scout_reason",
            ]
        )
    else:
        closed_trades["is_win"] = (closed_trades["realized_r"] > 0).astype(int)

    output_trades = Path(args.output_trades)
    output_trades.parent.mkdir(parents=True, exist_ok=True)
    closed_trades.to_csv(output_trades, index=False)

    output_events = Path(args.output_events)
    _write_events(output_events, all_events)

    dashboard = summarize_paper_state(paper_state)
    summary = {
        "range_start": bars_m5["timestamp"].min().isoformat(),
        "range_end": bars_m5["timestamp"].max().isoformat(),
        "bars_m5": int(len(bars_m5)),
        "bars_m1": int(len(bars_m1)),
        "candidate_rows": int(scored["is_candidate"].sum()),
        "model_trade_rows": int((scored["signal_state"] == "trade").sum()),
        "paper_scout_enabled": bool(config.paper_scout_enabled),
        "signals": int(dashboard["total_signals"]),
        "entries": int(dashboard["total_entries"]),
        "closed_trades": int(dashboard["closed_trades"]),
        "open_trade_at_end": bool(dashboard["has_open_trade"]),
        "win_rate": float(dashboard["win_rate"]),
        "total_realized_r": float(dashboard["total_realized_r"]),
        "avg_realized_r": float(dashboard["avg_realized_r"]),
        "m5_main_closed_trades": int((closed_trades["setup_name"] != "m1_scout").sum()) if not closed_trades.empty else 0,
        "m1_scout_closed_trades": int((closed_trades["setup_name"] == "m1_scout").sum()) if not closed_trades.empty else 0,
        "by_setup": summarize_group(closed_trades, ["setup_name"]),
        "by_timeframe": summarize_group(closed_trades, ["timeframe"]),
        "by_action": summarize_group(closed_trades, ["action"]),
        "by_session": summarize_group(closed_trades, ["session_name"]),
        "by_setup_timeframe": summarize_group(closed_trades, ["setup_name", "timeframe"]),
        "recent_closed_trades": closed_trades.tail(args.recent).to_dict(orient="records"),
        "open_trade": dashboard.get("open_trade"),
        "output_trades": str(output_trades),
        "output_events": str(output_events),
    }

    output_summary = Path(args.output_summary)
    output_summary.parent.mkdir(parents=True, exist_ok=True)
    output_summary.write_text(json.dumps(summary, indent=2, default=str, ensure_ascii=False), encoding="utf-8")

    print(json.dumps(summary, indent=2, default=str, ensure_ascii=False))


if __name__ == "__main__":
    main()
