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
from xm_gold_m5_model.features import build_feature_frame
from xm_gold_m5_model.model import (
    FEATURE_COLUMNS,
    aggregate_evaluation_metrics,
    evaluate_split,
    fit_models,
    predict_bundle_outputs,
    prepare_training_frame,
    walkforward_splits,
)
from xm_gold_m5_model.setups import generate_candidate_setups, label_candidates
from xm_gold_m5_model.signal import apply_live_filters


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a walk-forward out-of-sample backtest for the XM gold M5 model.")
    parser.add_argument("--data", required=True, help="CSV or Parquet file with M5 OHLCV bars.")
    parser.add_argument("--folds", type=int, default=3, help="How many walk-forward folds to evaluate.")
    parser.add_argument(
        "--min-train-rows",
        type=int,
        default=400,
        help="Minimum number of candidate rows required in the training window.",
    )
    parser.add_argument(
        "--output-trades",
        default="artifacts/GOLD_M5_walkforward_trades.csv",
        help="CSV path for executed out-of-sample trades.",
    )
    parser.add_argument(
        "--output-summary",
        default="artifacts/GOLD_M5_walkforward_summary.json",
        help="JSON path for the walk-forward summary report.",
    )
    parser.add_argument("--recent", type=int, default=12, help="How many recent executed trades to include in the summary.")
    parser.add_argument("--quality-filter-min", type=float, help="Override live_quality_filter_min_score.")
    parser.add_argument("--timing-layer-min", type=float, help="Override live_timing_layer_min_score.")
    parser.add_argument("--confidence-enter-min", type=float, help="Override live_confidence_enter_threshold.")
    parser.add_argument("--min-atr-regime", type=float, help="Override live_min_atr_regime.")
    parser.add_argument("--max-atr-regime", type=float, help="Override live_max_atr_regime.")
    parser.add_argument("--max-entry-distance-atr", type=float, help="Override live_max_entry_zone_distance_atr.")
    parser.add_argument(
        "--require-reaction",
        action="store_true",
        help="Require reaction confirmation for non-breakout entries.",
    )
    parser.add_argument(
        "--allow-all-sessions",
        action="store_true",
        help="Bypass strict session-regime routing in live filters.",
    )
    parser.add_argument(
        "--blocked-regime-phases",
        default="",
        help="Comma-separated regime phases to block (e.g. breakout,news_spike).",
    )
    parser.add_argument(
        "--blocked-sessions",
        default="",
        help="Comma-separated sessions to block (e.g. asia,new_york).",
    )
    parser.add_argument("--policy-min-trades-phase", type=int, help="Override policy_min_trades_per_phase.")
    parser.add_argument("--policy-block-phase-total-r-below", type=float, help="Override policy_block_if_total_r_below.")
    parser.add_argument("--policy-block-phase-win-rate-below", type=float, help="Override policy_block_if_win_rate_below.")
    parser.add_argument("--policy-min-trades-session", type=int, help="Override policy_min_trades_per_session.")
    parser.add_argument("--policy-block-session-total-r-below", type=float, help="Override policy_session_block_if_total_r_below.")
    parser.add_argument("--policy-block-session-win-rate-below", type=float, help="Override policy_session_block_if_win_rate_below.")
    parser.add_argument(
        "--output-policy",
        default="artifacts/GOLD_M5_walkforward_policy.json",
        help="JSON path for auto-derived policy recommendations.",
    )
    return parser.parse_args()


def apply_runtime_overrides(config: ModelConfig, args: argparse.Namespace) -> ModelConfig:
    if args.quality_filter_min is not None:
        config.live_quality_filter_min_score = float(args.quality_filter_min)
    if args.timing_layer_min is not None:
        config.live_timing_layer_min_score = float(args.timing_layer_min)
    if args.confidence_enter_min is not None:
        config.live_confidence_enter_threshold = float(args.confidence_enter_min)
    if args.min_atr_regime is not None:
        config.live_min_atr_regime = float(args.min_atr_regime)
    if args.max_atr_regime is not None:
        config.live_max_atr_regime = float(args.max_atr_regime)
    if args.max_entry_distance_atr is not None:
        config.live_max_entry_zone_distance_atr = float(args.max_entry_distance_atr)
    if args.require_reaction:
        config.live_require_reaction_for_non_breakout = True
    if args.allow_all_sessions:
        config.live_allow_all_sessions = True
    if args.blocked_regime_phases:
        config.live_blocked_regime_phases_csv = str(args.blocked_regime_phases)
    if args.blocked_sessions:
        config.live_blocked_sessions_csv = str(args.blocked_sessions)
    if args.policy_min_trades_phase is not None:
        config.policy_min_trades_per_phase = max(1, int(args.policy_min_trades_phase))
    if args.policy_block_phase_total_r_below is not None:
        config.policy_block_if_total_r_below = float(args.policy_block_phase_total_r_below)
    if args.policy_block_phase_win_rate_below is not None:
        config.policy_block_if_win_rate_below = float(args.policy_block_phase_win_rate_below)
    if args.policy_min_trades_session is not None:
        config.policy_min_trades_per_session = max(1, int(args.policy_min_trades_session))
    if args.policy_block_session_total_r_below is not None:
        config.policy_session_block_if_total_r_below = float(args.policy_block_session_total_r_below)
    if args.policy_block_session_win_rate_below is not None:
        config.policy_session_block_if_win_rate_below = float(args.policy_block_session_win_rate_below)
    return config


def derive_regime_policy(frame: pd.DataFrame, config: ModelConfig) -> dict:
    if frame.empty or "regime_phase" not in frame.columns:
        return {
            "blocked_regime_phases": [],
            "rows": [],
            "rule": {
                "min_trades": int(config.policy_min_trades_per_phase),
                "block_if_total_r_below": float(config.policy_block_if_total_r_below),
                "block_if_win_rate_below": float(config.policy_block_if_win_rate_below),
            },
        }

    grouped = (
        frame.groupby("regime_phase", dropna=False)
        .agg(
            trades=("timestamp", "count"),
            wins=("is_win", "sum"),
            total_realized_r=("realized_r", "sum"),
            avg_realized_r=("realized_r", "mean"),
        )
        .reset_index()
    )
    grouped["win_rate"] = grouped["wins"] / grouped["trades"].replace(0, np.nan)

    min_trades = int(config.policy_min_trades_per_phase)
    blocked_rows = grouped[
        (grouped["trades"] >= min_trades)
        & (
            (grouped["total_realized_r"] <= float(config.policy_block_if_total_r_below))
            | (grouped["win_rate"] <= float(config.policy_block_if_win_rate_below))
        )
    ].copy()
    blocked_regime_phases = sorted({str(value).lower() for value in blocked_rows["regime_phase"].tolist()})

    return {
        "blocked_regime_phases": blocked_regime_phases,
        "blocked_regime_phases_csv": ",".join(blocked_regime_phases),
        "rows": grouped.sort_values("total_realized_r", ascending=True).to_dict(orient="records"),
        "rule": {
            "min_trades": min_trades,
            "block_if_total_r_below": float(config.policy_block_if_total_r_below),
            "block_if_win_rate_below": float(config.policy_block_if_win_rate_below),
        },
    }


def derive_session_policy(frame: pd.DataFrame, config: ModelConfig) -> dict:
    if frame.empty or "session_name" not in frame.columns:
        return {
            "blocked_sessions": [],
            "rows": [],
            "rule": {
                "min_trades": int(config.policy_min_trades_per_session),
                "block_if_total_r_below": float(config.policy_session_block_if_total_r_below),
                "block_if_win_rate_below": float(config.policy_session_block_if_win_rate_below),
            },
        }

    grouped = (
        frame.groupby("session_name", dropna=False)
        .agg(
            trades=("timestamp", "count"),
            wins=("is_win", "sum"),
            total_realized_r=("realized_r", "sum"),
            avg_realized_r=("realized_r", "mean"),
        )
        .reset_index()
    )
    grouped["win_rate"] = grouped["wins"] / grouped["trades"].replace(0, np.nan)

    min_trades = int(config.policy_min_trades_per_session)
    blocked_rows = grouped[
        (grouped["trades"] >= min_trades)
        & (
            (grouped["total_realized_r"] <= float(config.policy_session_block_if_total_r_below))
            | (grouped["win_rate"] <= float(config.policy_session_block_if_win_rate_below))
        )
    ].copy()
    blocked_sessions = sorted({str(value).lower() for value in blocked_rows["session_name"].tolist()})

    return {
        "blocked_sessions": blocked_sessions,
        "blocked_sessions_csv": ",".join(blocked_sessions),
        "rows": grouped.sort_values("total_realized_r", ascending=True).to_dict(orient="records"),
        "rule": {
            "min_trades": min_trades,
            "block_if_total_r_below": float(config.policy_session_block_if_total_r_below),
            "block_if_win_rate_below": float(config.policy_session_block_if_win_rate_below),
        },
    }


def session_label(frame: pd.DataFrame) -> pd.Series:
    return np.select(
        [frame["is_london"] == 1.0, frame["is_new_york"] == 1.0, frame["is_asia"] == 1.0],
        ["london", "new_york", "asia"],
        default="other",
    )


def market_bias_frame(frame: pd.DataFrame, config: ModelConfig) -> tuple[pd.Series, pd.Series]:
    atr_pct = frame["atr_pct"].replace(0.0, np.nan).abs()
    raw_score = (
        (frame["ema_gap_pct"].fillna(0.0) * 1.5)
        + frame["m15_trend_gap_pct"].fillna(0.0)
        + (frame["h1_trend_gap_pct"].fillna(0.0) * 0.75)
    )
    bias_score = (raw_score / atr_pct).replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-4.0, 4.0)
    market_bias = np.select(
        [bias_score >= config.bias_score_threshold, bias_score <= -config.bias_score_threshold],
        ["bull", "bear"],
        default="neutral",
    )
    return pd.Series(market_bias, index=frame.index), pd.Series(bias_score, index=frame.index)


def summarize_group(frame: pd.DataFrame, group_cols: list[str]) -> list[dict]:
    if frame.empty:
        return []

    grouped = (
        frame.groupby(group_cols, dropna=False)
        .agg(
            trades=("timestamp", "count"),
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


def summarize_loss_clusters(frame: pd.DataFrame) -> list[dict]:
    if frame.empty:
        return []

    cluster_frame = frame.copy()
    cluster_frame["timestamp"] = pd.to_datetime(cluster_frame["timestamp"], utc=True, errors="coerce")
    cluster_frame["hour_utc"] = cluster_frame["timestamp"].dt.hour.fillna(-1).astype(int)
    cluster_frame["chaos_state_label"] = np.where(
        cluster_frame.get("chaos_state", 0.0).fillna(0.0) >= 1.0,
        "chaos",
        "normal",
    )

    grouped = (
        cluster_frame.groupby(["regime_phase", "session_name", "setup_name", "hour_utc", "chaos_state_label"], dropna=False)
        .agg(
            trades=("timestamp", "count"),
            losses=("is_win", lambda x: int((x == 0).sum())),
            total_realized_r=("realized_r", "sum"),
            avg_realized_r=("realized_r", "mean"),
        )
        .reset_index()
    )
    grouped["loss_rate"] = grouped["losses"] / grouped["trades"].replace(0, np.nan)
    grouped = grouped[grouped["trades"] >= 3].copy()
    grouped = grouped.sort_values(["total_realized_r", "avg_realized_r", "loss_rate"], ascending=[True, True, False])
    return grouped.head(20).to_dict(orient="records")


def build_executed_trades(frame: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    candidates = frame[frame["signal_state"] == "trade"].sort_values("timestamp").copy()
    if candidates.empty:
        return candidates, 0

    executed_indices: list[int] = []
    overlap_skipped = 0
    active_until_index = -1

    for row in candidates.itertuples():
        current_index = int(row.Index)
        if current_index <= active_until_index:
            overlap_skipped += 1
            continue

        executed_indices.append(current_index)
        resolved_index = int(row.exit_index) if getattr(row, "exit_index", -1) >= current_index else current_index
        active_until_index = resolved_index

    return candidates.loc[executed_indices].copy(), overlap_skipped


def score_test_window(
    test_frame: pd.DataFrame,
    model_bundle: dict,
    config: ModelConfig,
    fold_number: int,
) -> pd.DataFrame:
    scored = test_frame.copy()
    probabilities, predicted_r, thresholds, expected_r_thresholds, active_regime_model = predict_bundle_outputs(
        model_bundle,
        scored,
    )
    market_bias, bias_score = market_bias_frame(scored, config)

    scored["probability"] = probabilities
    scored["expected_r"] = predicted_r
    scored["edge_score"] = probabilities * np.maximum(predicted_r, 0.0)
    scored["threshold"] = thresholds
    scored["expected_r_threshold"] = expected_r_thresholds
    scored["active_regime_model"] = active_regime_model
    scored["market_bias"] = market_bias
    scored["bias_score"] = bias_score
    scored["direction"] = np.select(
        [scored["setup_side"] == 1, scored["setup_side"] == -1],
        ["long", "short"],
        default="flat",
    )
    scored["action"] = np.select(
        [scored["setup_side"] == 1, scored["setup_side"] == -1],
        ["BUY", "SELL"],
        default="WAIT",
    )
    scored["signal_state"] = np.where(
        (scored["probability"] >= scored["threshold"]) & (scored["expected_r"] >= scored["expected_r_threshold"]),
        "trade",
        "no-trade",
    )
    scored["reason"] = np.where(
        scored["signal_state"] == "trade",
        "trade",
        np.where(
            (scored["probability"] < scored["threshold"]) & (scored["expected_r"] < scored["expected_r_threshold"]),
            "probability_and_expected_r_below_threshold",
            np.where(
                scored["probability"] < scored["threshold"],
                "probability_below_threshold",
                "expected_r_below_threshold",
            ),
        ),
    )
    scored["fold"] = fold_number
    scored["session_name"] = session_label(scored)
    return apply_live_filters(scored, config)


def main() -> None:
    args = parse_args()
    config = apply_runtime_overrides(ModelConfig(), args)
    bars = load_bars(args.data, config)
    feature_frame = build_feature_frame(bars, config)
    candidate_frame = generate_candidate_setups(feature_frame, config)
    labeled_frame = label_candidates(candidate_frame)
    training_frame = prepare_training_frame(labeled_frame)

    splits = walkforward_splits(training_frame, config, folds=args.folds, min_train_rows=args.min_train_rows)
    if not splits:
        raise ValueError("Could not build walk-forward splits from the current dataset and config.")

    fold_summaries = []
    fold_test_metrics = []
    fold_valid_metrics = []
    scored_tests: list[pd.DataFrame] = []

    for fold_number, (train, valid, test) in enumerate(splits, start=1):
        model_bundle = fit_models(train, valid, config)
        probability_threshold = float(model_bundle["threshold"])
        expected_r_threshold = float(model_bundle["expected_r_threshold"])
        valid_metrics = evaluate_split(model_bundle, valid)
        test_metrics = evaluate_split(model_bundle, test)

        fold_valid_metrics.append(valid_metrics)
        fold_test_metrics.append(test_metrics)

        scored_test = score_test_window(
            test,
            model_bundle=model_bundle,
            config=config,
            fold_number=fold_number,
        )
        scored_tests.append(scored_test)

        fold_summaries.append(
            {
                "fold": fold_number,
                "train_rows": int(len(train)),
                "valid_rows": int(len(valid)),
                "test_rows": int(len(test)),
                "probability_threshold": probability_threshold,
                "expected_r_threshold": expected_r_threshold,
                "available_regimes": sorted(model_bundle["regime_models"].keys()),
                "valid_metrics": valid_metrics,
                "test_metrics": test_metrics,
            }
        )

    out_of_sample = pd.concat(scored_tests, axis=0).sort_values("timestamp")
    post_filter_selected = out_of_sample[out_of_sample["signal_state"] == "trade"].copy()
    executed_trades, overlap_skipped = build_executed_trades(out_of_sample)
    executed_trades["is_win"] = (executed_trades["realized_r"] > 0).astype(int)

    output_columns = [
        "timestamp",
        "fold",
        "setup_name",
        "action",
        "direction",
        "market_regime",
        "regime_phase",
        "market_bias",
        "session_name",
        "is_win",
        "entry_price",
        "stop_loss",
        "take_profit_1",
        "take_profit_2",
        "probability",
        "expected_r",
        "edge_score",
        "quality_filter_score",
        "timing_layer_score",
        "confidence_score",
        "confidence_band",
        "entry_zone_distance_atr",
        "chaos_score",
        "chaos_state",
        "reason",
        "live_filter_reason",
        "reward_to_risk",
        "realized_r",
        "exit_timestamp",
        "exit_reason",
    ]
    executed_trades = executed_trades[output_columns].reset_index(drop=True)

    output_trades = Path(args.output_trades)
    output_trades.parent.mkdir(parents=True, exist_ok=True)
    executed_trades.to_csv(output_trades, index=False)

    summary = {
        "bars": int(len(bars)),
        "candidate_rows": int(candidate_frame["is_candidate"].sum()),
        "training_rows": int(len(training_frame)),
        "folds_run": int(len(fold_summaries)),
        "aggregate_valid_metrics": aggregate_evaluation_metrics(fold_valid_metrics),
        "aggregate_test_metrics": aggregate_evaluation_metrics(fold_test_metrics),
        "post_filter_trades": int(len(post_filter_selected)),
        "executed_trades": int(len(executed_trades)),
        "overlap_skipped": int(overlap_skipped),
        "rolling_retrain": True,
        "walkforward_mode": "rolling_window",
        "active_live_filter_config": {
            "live_quality_filter_min_score": float(config.live_quality_filter_min_score),
            "live_timing_layer_min_score": float(config.live_timing_layer_min_score),
            "live_confidence_enter_threshold": float(config.live_confidence_enter_threshold),
            "live_min_atr_regime": float(config.live_min_atr_regime),
            "live_max_atr_regime": float(config.live_max_atr_regime),
            "live_max_entry_zone_distance_atr": float(config.live_max_entry_zone_distance_atr),
            "live_require_reaction_for_non_breakout": bool(config.live_require_reaction_for_non_breakout),
            "live_allow_all_sessions": bool(config.live_allow_all_sessions),
            "live_news_pre_block_minutes": int(config.live_news_pre_block_minutes),
            "live_news_post_block_minutes": int(config.live_news_post_block_minutes),
        },
        "buy_trades": int((executed_trades["action"] == "BUY").sum()) if not executed_trades.empty else 0,
        "sell_trades": int((executed_trades["action"] == "SELL").sum()) if not executed_trades.empty else 0,
        "win_rate": float(executed_trades["is_win"].mean()) if not executed_trades.empty else 0.0,
        "total_realized_r": float(executed_trades["realized_r"].sum()) if not executed_trades.empty else 0.0,
        "avg_realized_r": float(executed_trades["realized_r"].mean()) if not executed_trades.empty else 0.0,
        "avg_probability": float(executed_trades["probability"].mean()) if not executed_trades.empty else 0.0,
        "avg_expected_r": float(executed_trades["expected_r"].mean()) if not executed_trades.empty else 0.0,
        "by_setup": summarize_group(executed_trades, ["setup_name"]),
        "by_action": summarize_group(executed_trades, ["action"]),
        "by_regime_phase": summarize_group(executed_trades, ["regime_phase"]),
        "by_session": summarize_group(executed_trades, ["session_name"]),
        "by_reason": summarize_group(executed_trades, ["live_filter_reason"]),
        "by_hour_utc": summarize_group(
            executed_trades.assign(hour_utc=pd.to_datetime(executed_trades["timestamp"], utc=True, errors="coerce").dt.hour),
            ["hour_utc"],
        ),
        "by_chaos_state": summarize_group(
            executed_trades.assign(
                chaos_state_label=np.where(executed_trades.get("chaos_state", 0.0).fillna(0.0) >= 1.0, "chaos", "normal")
            ),
            ["chaos_state_label"],
        ),
        "loss_clusters": summarize_loss_clusters(executed_trades),
        "auto_regime_policy": derive_regime_policy(executed_trades, config),
        "auto_session_policy": derive_session_policy(executed_trades, config),
        "by_setup_session": summarize_group(executed_trades, ["setup_name", "session_name"]),
        "folds": fold_summaries,
        "recent_trades": executed_trades.tail(args.recent).to_dict(orient="records"),
        "output_trades": str(output_trades),
    }

    output_summary = Path(args.output_summary)
    output_summary.parent.mkdir(parents=True, exist_ok=True)
    output_summary.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")

    output_policy = Path(args.output_policy)
    output_policy.parent.mkdir(parents=True, exist_ok=True)
    output_policy.write_text(
        json.dumps(
            {
                "generated_from": str(output_summary),
                "active_live_filter_config": summary["active_live_filter_config"],
                "auto_regime_policy": summary["auto_regime_policy"],
                "auto_session_policy": summary["auto_session_policy"],
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )

    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
