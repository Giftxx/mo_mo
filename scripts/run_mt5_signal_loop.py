from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from xm_gold_m5_model.alerts import (  # noqa: E402
    build_alert_payload,
    format_trade_alert,
    signal_is_trade,
    try_beep,
)
from xm_gold_m5_model.config import ModelConfig  # noqa: E402
from xm_gold_m5_model.line_messaging import (  # noqa: E402
    build_text_message,
    format_line_trade_message,
    load_line_config,
    send_push_messages,
)
from xm_gold_m5_model.mt5_io import (  # noqa: E402
    Mt5ConnectionSettings,
    get_open_positions,
    get_recent_rates,
    initialize_mt5,
    is_demo_account,
    resolve_symbol_name,
    send_market_order,
    shutdown_mt5,
)
from xm_gold_m5_model.m1_scalp import score_m1_scalp  # noqa: E402
from xm_gold_m5_model.paper_trade import (  # noqa: E402
    default_paper_state,
    format_paper_event,
    load_paper_state,
    maybe_open_paper_trade,
    maybe_open_paper_scout_trade,
    process_paper_trade_bars,
    save_paper_state,
    summarize_paper_state,
)
from xm_gold_m5_model.profiles import apply_profile  # noqa: E402
from xm_gold_m5_model.signal import load_artifacts, score_latest_signal  # noqa: E402
from xm_gold_m5_model.terminal_view import format_terminal_signal  # noqa: E402


def append_jsonl(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, default=str) + "\n")


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def _normalize_regime_phase_list(raw_values: list[object]) -> list[str]:
    phases: list[str] = []
    for item in raw_values:
        text = str(item or "").strip().lower()
        if not text:
            continue
        phases.append(text)
    seen: set[str] = set()
    unique: list[str] = []
    for phase in phases:
        if phase in seen:
            continue
        seen.add(phase)
        unique.append(phase)
    return unique


def load_blocked_regime_phases_from_policy(policy_file: str | None) -> list[str]:
    if not policy_file:
        return []
    path = Path(policy_file)
    if not path.exists():
        raise FileNotFoundError(f"Policy file not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    raw = data.get("blocked_regime_phases")
    if raw is None:
        raw = data.get("blocked_phases")
    if raw is None:
        raw = data.get("blocked")
    if isinstance(raw, str):
        return _normalize_regime_phase_list(raw.split(","))
    if isinstance(raw, list):
        return _normalize_regime_phase_list(raw)
    return []


def load_blocked_sessions_from_policy(policy_file: str | None) -> list[str]:
    if not policy_file:
        return []
    path = Path(policy_file)
    if not path.exists():
        raise FileNotFoundError(f"Policy file not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    raw = data.get("blocked_sessions")
    if raw is None:
        raw = data.get("auto_session_policy", {}).get("blocked_sessions")
    if isinstance(raw, str):
        return _normalize_regime_phase_list(raw.split(","))
    if isinstance(raw, list):
        return _normalize_regime_phase_list(raw)
    return []


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a live MT5 signal loop and log one signal per new bar.")
    parser.add_argument("--model", required=True, help="Trained model bundle path.")
    parser.add_argument("--symbol", help="MT5 symbol name. If omitted, auto-detects a gold symbol.")
    parser.add_argument("--timeframe", default="M5", help="Timeframe such as M5, M15, H1.")
    parser.add_argument("--bars", type=int, default=5000, help="How many recent bars to fetch each cycle.")
    parser.add_argument("--poll-seconds", type=int, default=20, help="Polling interval in seconds.")
    parser.add_argument(
        "--log-file",
        default="artifacts/live_signals.jsonl",
        help="JSONL file to append live signal events.",
    )
    parser.add_argument(
        "--alerts-file",
        default="artifacts/trade_alerts.jsonl",
        help="JSONL file to append trade alerts only.",
    )
    parser.add_argument(
        "--trade-alerts-only",
        action="store_true",
        help="Only print and store events when the model emits a trade signal.",
    )
    parser.add_argument(
        "--beep",
        action="store_true",
        help="Play a Windows beep when a trade alert is emitted.",
    )
    parser.add_argument(
        "--line-push",
        action="store_true",
        help="Send trade alerts to LINE Messaging API.",
    )
    parser.add_argument("--line-token", help="LINE channel access token.")
    parser.add_argument("--line-to", help="LINE target user/group/room ID.")
    parser.add_argument(
        "--line-token-env",
        default="LINE_CHANNEL_ACCESS_TOKEN",
        help="Environment variable name for the LINE channel access token.",
    )
    parser.add_argument(
        "--line-to-env",
        default="LINE_TO_USER_ID",
        help="Environment variable name for the LINE target user/group/room ID.",
    )
    parser.add_argument("--max-cycles", type=int, help="Optional number of polling cycles before exit.")
    parser.add_argument(
        "--execute-demo",
        action="store_true",
        help="Place real MT5 orders, but only when account is verified as demo.",
    )
    parser.add_argument(
        "--order-volume",
        type=float,
        default=0.01,
        help="Lot size for demo execution (e.g. 0.01).",
    )
    parser.add_argument(
        "--max-open-positions",
        type=int,
        default=1,
        help="Maximum simultaneous open positions for this symbol/magic.",
    )
    parser.add_argument(
        "--order-deviation-points",
        type=int,
        default=30,
        help="Allowed slippage in points for market execution.",
    )
    parser.add_argument(
        "--magic-number",
        type=int,
        default=900510,
        help="Magic number used for demo orders from this bot.",
    )
    parser.add_argument(
        "--execution-log-file",
        default="artifacts/demo_execution_events.jsonl",
        help="JSONL file to append demo execution events.",
    )
    parser.add_argument("--terminal-path", help="Optional MT5 terminal executable path.")
    parser.add_argument("--login", type=int, help="Optional MT5 account login.")
    parser.add_argument("--password", help="Optional MT5 account password.")
    parser.add_argument("--server", help="Optional MT5 server name.")
    parser.add_argument(
        "--pretty",
        action="store_true",
        help="Print a human-friendly terminal summary instead of JSON for each new bar.",
    )
    parser.add_argument(
        "--paper-trade",
        action="store_true",
        help="Run a one-position-at-a-time paper trading journal alongside live signals.",
    )
    parser.add_argument(
        "--paper-state-file",
        default="artifacts/paper_trade_state.json",
        help="JSON file for persisting paper trade state between runs.",
    )
    parser.add_argument(
        "--paper-journal-file",
        default="artifacts/paper_trade_journal.jsonl",
        help="JSONL file for paper trade open/close events.",
    )
    parser.add_argument(
        "--paper-reset",
        action="store_true",
        help="Start paper trading with a fresh in-memory state before saving to disk.",
    )
    parser.add_argument(
        "--paper-scout",
        action="store_true",
        help="Open lower-confidence M1 timing paper trades for forward testing only.",
    )
    parser.add_argument(
        "--paper-metrics-file",
        default="artifacts/paper_trade_metrics.json",
        help="JSON file to store the latest cumulative paper-test metrics snapshot.",
    )
    parser.add_argument(
        "--paper-metrics-history-file",
        default="artifacts/paper_trade_metrics_history.jsonl",
        help="JSONL file to append cumulative paper-test metrics whenever a trade closes.",
    )
    parser.add_argument(
        "--print-paper-metrics",
        action="store_true",
        help="Print cumulative paper-test metrics whenever a paper trade closes.",
    )
    parser.add_argument(
        "--crypto-mode",
        action="store_true",
        help="Use crypto-friendly candidate and session filters.",
    )
    parser.add_argument(
        "--profile",
        default="balanced",
        choices=[
            "balanced",
            "active",
            "aggressive_5_6",
            "small_port",
            "regime_v2_balanced",
            "policy_balanced",
        ],
        help="Signal profile: balanced (default), active, aggressive_5_6, small_port.",
    )
    parser.add_argument(
        "--policy-file",
        help="Path to policy JSON generated by walk-forward (used to auto-load blocked regime phases).",
    )
    parser.add_argument(
        "--blocked-regime-phases",
        help="Comma-separated regime phases to block explicitly (overrides policy-file when provided).",
    )
    parser.add_argument(
        "--blocked-sessions",
        help="Comma-separated sessions to block explicitly (e.g. asia,new_york).",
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
    policy_blocked_phases = load_blocked_regime_phases_from_policy(args.policy_file)
    policy_blocked_sessions = load_blocked_sessions_from_policy(args.policy_file)
    if policy_blocked_phases:
        config.live_blocked_regime_phases_csv = ",".join(policy_blocked_phases)
    if policy_blocked_sessions:
        config.live_blocked_sessions_csv = ",".join(policy_blocked_sessions)
    if args.blocked_regime_phases is not None:
        explicit_phases = _normalize_regime_phase_list(args.blocked_regime_phases.split(","))
        config.live_blocked_regime_phases_csv = ",".join(explicit_phases)
    if args.blocked_sessions is not None:
        explicit_sessions = _normalize_regime_phase_list(args.blocked_sessions.split(","))
        config.live_blocked_sessions_csv = ",".join(explicit_sessions)
    if args.crypto_mode:
        config.crypto_mode = True
        config.live_allow_all_sessions = True
        config.live_range_reversion_enabled = True
    if args.paper_scout:
        config.paper_scout_enabled = True
    artifacts = load_artifacts(args.model)
    log_path = Path(args.log_file)
    alerts_path = Path(args.alerts_file)
    paper_state_path = Path(args.paper_state_file)
    paper_journal_path = Path(args.paper_journal_file)
    paper_metrics_path = Path(args.paper_metrics_file)
    paper_metrics_history_path = Path(args.paper_metrics_history_file)
    paper_state = None
    if args.paper_trade:
        paper_state = default_paper_state() if args.paper_reset else load_paper_state(paper_state_path)
        if args.paper_reset:
            if paper_state_path.exists():
                paper_state_path.unlink()
            if paper_journal_path.exists():
                paper_journal_path.unlink()
            if paper_metrics_path.exists():
                paper_metrics_path.unlink()
            if paper_metrics_history_path.exists():
                paper_metrics_history_path.unlink()
    line_config = None
    if args.line_push:
        line_config = load_line_config(
            token=args.line_token,
            to=args.line_to,
            token_env=args.line_token_env,
            to_env=args.line_to_env,
        )

    initialize_mt5(settings)
    try:
        symbol = resolve_symbol_name(args.symbol)
        execution_log_path = Path(args.execution_log_file)
        demo_execution_enabled = bool(args.execute_demo)
        if demo_execution_enabled:
            is_demo, snapshot = is_demo_account()
            if not is_demo:
                raise RuntimeError(
                    "Demo execution blocked: connected MT5 account is not recognized as demo. "
                    "Disable --execute-demo or switch to an XM demo account first."
                )
            print(
                f"[DEMO EXECUTION ENABLED] login={snapshot.get('login')} "
                f"server={snapshot.get('server')} volume={args.order_volume:.2f}"
            )
        last_seen_bar: str | None = None
        cycles = 0

        while True:
            bars = get_recent_rates(symbol=symbol, timeframe=args.timeframe, count=args.bars)
            if not bars.empty:
                m1_bars = pd.DataFrame()
                if args.paper_scout:
                    m1_bars = get_recent_rates(symbol=symbol, timeframe="M1", count=240)
                latest_bar = bars.iloc[-1]
                latest_bar_ts = latest_bar["timestamp"].isoformat()

                if paper_state is not None:
                    open_trade = paper_state.get("open_trade") or {}
                    if args.paper_scout and str(open_trade.get("timeframe", "")).upper() == "M1":
                        m1_paper_events = process_paper_trade_bars(paper_state, m1_bars, config)
                        for paper_event in m1_paper_events:
                            print(format_paper_event(paper_event))
                            append_jsonl(paper_journal_path, paper_event)
                        if m1_paper_events:
                            save_paper_state(paper_state_path, paper_state)

                if latest_bar_ts != last_seen_bar:
                    paper_events: list[dict] = []
                    if paper_state is not None:
                        open_trade = paper_state.get("open_trade") or {}
                        if str(open_trade.get("timeframe", args.timeframe)).upper() != "M1":
                            paper_events.extend(process_paper_trade_bars(paper_state, bars, config))

                    signal = score_latest_signal(bars, artifacts, config)
                    payload = {
                        "symbol": symbol,
                        "timeframe": args.timeframe.upper(),
                        "latest_bar_timestamp": latest_bar_ts,
                        "latest_close": float(latest_bar["close"]),
                        "latest_spread": float(latest_bar["spread"]),
                        "signal": signal,
                    }
                    if args.paper_scout:
                        payload["m1_scalp"] = score_m1_scalp(m1_bars, signal)
                    if paper_state is not None:
                        paper_open_event = maybe_open_paper_trade(paper_state, payload, config)
                        if paper_open_event is None and args.paper_scout:
                            paper_open_event = maybe_open_paper_scout_trade(paper_state, payload, config)
                        if paper_open_event is not None:
                            paper_events.append(paper_open_event)
                        payload["paper"] = summarize_paper_state(paper_state)
                        save_paper_state(paper_state_path, paper_state)

                    is_trade = signal_is_trade(signal)

                    if not args.trade_alerts_only or paper_events:
                        if args.pretty:
                            print(format_terminal_signal(payload))
                        else:
                            print(json.dumps(payload, indent=2, default=str))
                        append_jsonl(log_path, payload)

                    for paper_event in paper_events:
                        print(format_paper_event(paper_event))
                        append_jsonl(paper_journal_path, paper_event)

                    if paper_state is not None:
                        base_paper_metrics_payload = {
                            "event": "paper_metrics",
                            "event_timestamp": datetime.now(timezone.utc).isoformat(),
                            "symbol": symbol,
                            "timeframe": args.timeframe.upper(),
                            "latest_bar_timestamp": latest_bar_ts,
                            "profile": args.profile,
                            "metrics": summarize_paper_state(paper_state),
                        }
                        write_json(paper_metrics_path, base_paper_metrics_payload)

                        closed_events = [
                            event
                            for event in paper_events
                            if str(event.get("event", "")).lower() == "paper_close"
                        ]
                        if closed_events:
                            paper_metrics_payload = dict(base_paper_metrics_payload)
                            paper_metrics_payload["last_close"] = closed_events[-1]
                            append_jsonl(paper_metrics_history_path, paper_metrics_payload)
                            if args.print_paper_metrics:
                                metrics = paper_metrics_payload["metrics"]
                                print(
                                    "[PAPER METRICS] "
                                    f"closed={int(metrics.get('closed_trades', 0))} "
                                    f"win_rate={float(metrics.get('win_rate', 0.0)):.1%} "
                                    f"total_R={float(metrics.get('total_realized_r', 0.0)):.2f} "
                                    f"avg_R={float(metrics.get('avg_realized_r', 0.0)):.2f}"
                                )

                    if is_trade:
                        alert_payload = build_alert_payload(
                            symbol=symbol,
                            timeframe=args.timeframe.upper(),
                            latest_bar_timestamp=latest_bar_ts,
                            latest_close=float(latest_bar["close"]),
                            latest_spread=float(latest_bar["spread"]),
                            signal=signal,
                        )
                        print(format_trade_alert(alert_payload))
                        append_jsonl(alerts_path, alert_payload)
                        if args.beep:
                            try_beep()
                        if line_config is not None:
                            text = format_line_trade_message(alert_payload)
                            send_push_messages(line_config, [build_text_message(text)])

                        if demo_execution_enabled:
                            action = str(signal.get("action", "")).upper()
                            open_positions = get_open_positions(symbol=symbol, magic=args.magic_number)
                            if len(open_positions) >= int(args.max_open_positions):
                                execution_event = {
                                    "event": "demo_execution_skipped",
                                    "reason": "max_open_positions_reached",
                                    "symbol": symbol,
                                    "timeframe": args.timeframe.upper(),
                                    "latest_bar_timestamp": latest_bar_ts,
                                    "open_positions": len(open_positions),
                                    "max_open_positions": int(args.max_open_positions),
                                    "magic_number": int(args.magic_number),
                                }
                                append_jsonl(execution_log_path, execution_event)
                                print("[DEMO EXEC] skipped: max_open_positions reached")
                            elif action not in {"BUY", "SELL"}:
                                execution_event = {
                                    "event": "demo_execution_skipped",
                                    "reason": "invalid_action",
                                    "symbol": symbol,
                                    "timeframe": args.timeframe.upper(),
                                    "latest_bar_timestamp": latest_bar_ts,
                                    "action": action,
                                }
                                append_jsonl(execution_log_path, execution_event)
                                print(f"[DEMO EXEC] skipped: invalid action {action}")
                            else:
                                selected_tp = float(signal.get("take_profit_1") or 0.0)
                                if selected_tp <= 0:
                                    selected_tp = float(signal.get("take_profit_2") or 0.0)

                                try:
                                    execution_result = send_market_order(
                                        symbol=symbol,
                                        action=action,
                                        volume=float(args.order_volume),
                                        stop_loss=float(signal["stop_loss"]),
                                        take_profit=selected_tp,
                                        deviation_points=int(args.order_deviation_points),
                                        magic=int(args.magic_number),
                                        comment=f"xm-gold-m5-{args.profile}",
                                    )
                                except Exception as exc:
                                    execution_event = {
                                        "event": "demo_execution_error",
                                        "symbol": symbol,
                                        "timeframe": args.timeframe.upper(),
                                        "latest_bar_timestamp": latest_bar_ts,
                                        "action": action,
                                        "error": str(exc),
                                    }
                                    append_jsonl(execution_log_path, execution_event)
                                    print(f"[DEMO EXEC] error: {exc}")
                                else:
                                    execution_event = {
                                        "event": "demo_execution_result",
                                        "symbol": symbol,
                                        "timeframe": args.timeframe.upper(),
                                        "latest_bar_timestamp": latest_bar_ts,
                                        "profile": args.profile,
                                        "signal": {
                                            "action": action,
                                            "entry_min": float(signal.get("entry_min") or 0.0),
                                            "entry_max": float(signal.get("entry_max") or 0.0),
                                            "stop_loss": float(signal.get("stop_loss") or 0.0),
                                            "take_profit_1": float(signal.get("take_profit_1") or 0.0),
                                            "take_profit_2": float(signal.get("take_profit_2") or 0.0),
                                            "probability": float(signal.get("probability") or 0.0),
                                            "expected_r": float(signal.get("expected_r") or 0.0),
                                        },
                                        "execution": execution_result.to_dict(),
                                    }
                                    append_jsonl(execution_log_path, execution_event)
                                    status = "ok" if execution_result.ok else "failed"
                                    print(
                                        f"[DEMO EXEC] {status} action={action} "
                                        f"ticket={execution_result.order_ticket} retcode={execution_result.retcode}"
                                    )

                    last_seen_bar = latest_bar_ts

            cycles += 1
            if args.max_cycles is not None and cycles >= args.max_cycles:
                break
            time.sleep(args.poll_seconds)
    finally:
        shutdown_mt5()


if __name__ == "__main__":
    main()
