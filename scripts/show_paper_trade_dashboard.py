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

from xm_gold_m5_model.paper_trade import load_paper_state, summarize_paper_state


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Show a paper trade dashboard from the saved state and journal.")
    parser.add_argument(
        "--paper-state-file",
        default="artifacts/paper_trade_state.json",
        help="JSON file for the persisted paper trade state.",
    )
    parser.add_argument(
        "--paper-journal-file",
        default="artifacts/paper_trade_journal.jsonl",
        help="JSONL file for paper trade events.",
    )
    parser.add_argument(
        "--output-summary",
        help="Optional JSON path to write the dashboard summary.",
    )
    parser.add_argument(
        "--recent",
        type=int,
        default=10,
        help="How many recent close events to include.",
    )
    parser.add_argument(
        "--pretty",
        action="store_true",
        help="Print a human-friendly dashboard instead of JSON.",
    )
    parser.add_argument(
        "--strict-jsonl",
        action="store_true",
        help="Fail immediately when an invalid JSONL line is found.",
    )
    return parser.parse_args()


def load_jsonl(path: str | Path, strict: bool = False) -> tuple[list[dict], int]:
    journal_path = Path(path)
    if not journal_path.exists():
        return [], 0

    events = []
    skipped = 0
    with journal_path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError as exc:
                if strict:
                    raise ValueError(f"Invalid JSONL at {journal_path}:{line_no}: {exc}") from exc
                skipped += 1
                print(
                    f"[warn] Skip invalid JSONL at {journal_path}:{line_no} ({exc})",
                    file=sys.stderr,
                )
    return events, skipped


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
            avg_bars_open=("bars_open", "mean"),
        )
        .reset_index()
    )
    grouped["win_rate"] = grouped["wins"] / grouped["trades"].replace(0, np.nan)
    grouped = grouped.sort_values(["total_realized_r", "avg_realized_r", "trades"], ascending=[False, False, False])
    return grouped.to_dict(orient="records")


def build_summary(state: dict, events: list[dict], recent: int, skipped_jsonl_lines: int = 0) -> dict:
    state_summary = summarize_paper_state(state)
    closes = pd.DataFrame([event for event in events if event.get("event") == "paper_close"])

    if closes.empty:
        summary = {
            "state": state_summary,
            "journal_events": len(events),
            "skipped_invalid_jsonl_lines": int(skipped_jsonl_lines),
            "close_events": 0,
            "by_setup": [],
            "by_action": [],
            "by_session": [],
            "by_exit_reason": [],
            "recent_closes": [],
        }
        return summary

    closes["realized_r"] = pd.to_numeric(closes["realized_r"], errors="coerce")
    closes["probability"] = pd.to_numeric(closes["probability"], errors="coerce")
    closes["expected_r"] = pd.to_numeric(closes["expected_r"], errors="coerce")
    closes["edge_score"] = pd.to_numeric(closes["edge_score"], errors="coerce")
    closes["bars_open"] = pd.to_numeric(closes["bars_open"], errors="coerce")
    closes["is_win"] = (closes["realized_r"] > 0).astype(int)

    summary = {
        "state": state_summary,
        "journal_events": len(events),
        "skipped_invalid_jsonl_lines": int(skipped_jsonl_lines),
        "close_events": int(len(closes)),
        "journal_total_realized_r": float(closes["realized_r"].sum()),
        "journal_avg_realized_r": float(closes["realized_r"].mean()),
        "journal_win_rate": float(closes["is_win"].mean()),
        "journal_avg_probability": float(closes["probability"].mean()),
        "journal_avg_expected_r": float(closes["expected_r"].mean()),
        "journal_avg_edge_score": float(closes["edge_score"].mean()),
        "journal_avg_bars_open": float(closes["bars_open"].mean()),
        "by_setup": summarize_group(closes, ["setup_name"]),
        "by_action": summarize_group(closes, ["action"]),
        "by_session": summarize_group(closes, ["session_name"]),
        "by_exit_reason": summarize_group(closes, ["exit_reason"]),
        "recent_closes": closes.tail(recent).to_dict(orient="records"),
    }
    return summary


def format_dashboard(summary: dict) -> str:
    state = summary["state"]
    lines = [
        "PAPER TRADE DASHBOARD",
        (
            "State: "
            f"open={'YES' if state['has_open_trade'] else 'NO'} | "
            f"signals={state.get('total_signals', 0)} | "
            f"entries={state['total_entries']} | "
            f"closed={state['closed_trades']} | "
            f"win_rate={state['win_rate']:.1%} | "
            f"total_R={state['total_realized_r']:.2f} | "
            f"avg_R={state['avg_realized_r']:.2f}"
        ),
    ]

    open_trade = state.get("open_trade")
    if open_trade:
        trade_status = str(open_trade.get("status", "open")).lower()
        if trade_status == "pending_entry":
            lines.append(
                f"Pending Trade: {open_trade['action']} {open_trade['setup_name']} "
                f"planned={open_trade['entry_price']:.2f} sl={open_trade['stop_loss']:.2f} "
                f"tp1={open_trade['take_profit_1']:.2f}"
            )
        else:
            lines.append(
                f"Open Trade: {open_trade['action']} {open_trade['setup_name']} "
                f"entry={open_trade['entry_price']:.2f} sl={open_trade['stop_loss']:.2f} "
                f"tp1={open_trade['take_profit_1']:.2f}"
            )

    skipped = int(summary.get("skipped_invalid_jsonl_lines", 0) or 0)
    if skipped > 0:
        lines.append(f"JSONL Warnings: skipped_invalid_lines={skipped}")

    if summary["close_events"] == 0:
        lines.append("No closed paper trades yet.")
        return "\n".join(lines)

    lines.append(
        (
            "Journal: "
            f"closed={summary['close_events']} | "
            f"win_rate={summary['journal_win_rate']:.1%} | "
            f"total_R={summary['journal_total_realized_r']:.2f} | "
            f"avg_R={summary['journal_avg_realized_r']:.2f} | "
            f"avg_bars={summary['journal_avg_bars_open']:.1f}"
        )
    )

    best_setup = summary["by_setup"][0] if summary["by_setup"] else None
    best_session = summary["by_session"][0] if summary["by_session"] else None
    m1_scout = next((item for item in summary["by_setup"] if item.get("setup_name") == "m1_scout"), None)
    if m1_scout:
        lines.append(
            f"M1 Scout: trades={m1_scout['trades']} | win_rate={m1_scout['win_rate']:.1%} | "
            f"total_R={m1_scout['total_realized_r']:.2f} | avg_R={m1_scout['avg_realized_r']:.2f}"
        )
    if best_setup:
        lines.append(
            f"Best Setup: {best_setup['setup_name']} | trades={best_setup['trades']} | "
            f"win_rate={best_setup['win_rate']:.1%} | avg_R={best_setup['avg_realized_r']:.2f}"
        )
    if best_session:
        lines.append(
            f"Best Session: {best_session['session_name']} | trades={best_session['trades']} | "
            f"win_rate={best_session['win_rate']:.1%} | avg_R={best_session['avg_realized_r']:.2f}"
        )

    recent = summary["recent_closes"][-1] if summary["recent_closes"] else None
    if recent:
        lines.append(
            f"Last Close: {recent['trade_id']} {recent['action']} {recent['setup_name']} "
            f"R={recent['realized_r']:.2f} reason={recent['exit_reason']}"
        )

    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    state = load_paper_state(args.paper_state_file)
    events, skipped_jsonl_lines = load_jsonl(args.paper_journal_file, strict=args.strict_jsonl)
    summary = build_summary(state, events, recent=args.recent, skipped_jsonl_lines=skipped_jsonl_lines)

    if args.output_summary:
        output_path = Path(args.output_summary)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")

    if args.pretty:
        print(format_dashboard(summary))
    else:
        print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
