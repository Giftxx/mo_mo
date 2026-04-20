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
from xm_gold_m5_model.setups import label_candidates
from xm_gold_m5_model.signal import load_artifacts, score_signal_frame


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Review historical model-selected trades on M5 data.")
    parser.add_argument("--data", required=True, help="CSV or Parquet file with M5 OHLCV bars.")
    parser.add_argument("--model", required=True, help="Trained model bundle path.")
    parser.add_argument(
        "--output-trades",
        default="artifacts/GOLD_M5_selected_trades.csv",
        help="CSV path for selected trades.",
    )
    parser.add_argument(
        "--output-summary",
        default="artifacts/GOLD_M5_review_summary.json",
        help="JSON path for the summary report.",
    )
    parser.add_argument("--recent", type=int, default=15, help="How many recent trades to include in the console summary.")
    return parser.parse_args()


def session_label(frame: pd.DataFrame) -> pd.Series:
    return np.select(
        [frame["is_london"] == 1.0, frame["is_new_york"] == 1.0, frame["is_asia"] == 1.0],
        ["london", "new_york", "asia"],
        default="other",
    )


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


def build_executed_trades(frame: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    candidates = frame[frame["signal_state"] == "trade"].copy()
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


def main() -> None:
    args = parse_args()
    config = ModelConfig()
    bars = load_bars(args.data, config)
    artifacts = load_artifacts(args.model)

    scored = score_signal_frame(bars, artifacts, config)
    labeled = label_candidates(scored)
    labeled["session_name"] = session_label(labeled)

    raw_selected = labeled[labeled["signal_state"] == "trade"].copy()
    selected, overlap_skipped = build_executed_trades(labeled)
    selected["is_win"] = (selected["realized_r"] > 0).astype(int)

    selected_columns = [
        "timestamp",
        "setup_name",
        "action",
        "direction",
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
        "reward_to_risk",
        "realized_r",
        "exit_timestamp",
        "exit_reason",
    ]
    selected = selected[selected_columns].sort_values("timestamp").reset_index(drop=True)

    output_trades = Path(args.output_trades)
    output_trades.parent.mkdir(parents=True, exist_ok=True)
    selected.to_csv(output_trades, index=False)

    summary = {
        "bars": int(len(bars)),
        "raw_model_trades": int(len(raw_selected)),
        "executed_trades": int(len(selected)),
        "overlap_skipped": int(overlap_skipped),
        "buy_trades": int((selected["action"] == "BUY").sum()) if not selected.empty else 0,
        "sell_trades": int((selected["action"] == "SELL").sum()) if not selected.empty else 0,
        "win_rate": float(selected["is_win"].mean()) if not selected.empty else 0.0,
        "total_realized_r": float(selected["realized_r"].sum()) if not selected.empty else 0.0,
        "avg_realized_r": float(selected["realized_r"].mean()) if not selected.empty else 0.0,
        "avg_probability": float(selected["probability"].mean()) if not selected.empty else 0.0,
        "avg_expected_r": float(selected["expected_r"].mean()) if not selected.empty else 0.0,
        "by_setup": summarize_group(selected, ["setup_name"]),
        "by_action": summarize_group(selected, ["action"]),
        "by_session": summarize_group(selected, ["session_name"]),
        "by_setup_session": summarize_group(selected, ["setup_name", "session_name"]),
        "recent_trades": selected.tail(args.recent).to_dict(orient="records"),
        "output_trades": str(output_trades),
    }

    output_summary = Path(args.output_summary)
    output_summary.parent.mkdir(parents=True, exist_ok=True)
    output_summary.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")

    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
