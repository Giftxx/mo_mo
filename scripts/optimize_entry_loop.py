from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class TrialResult:
    trial: int
    params: dict[str, Any]
    summary_path: str
    trades_path: str
    executed_trades: int
    win_rate: float
    total_realized_r: float
    avg_realized_r: float
    aggregate_test_rows: int
    aggregate_test_f1: float
    aggregate_test_accuracy: float
    score: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Iterative walk-forward optimizer for entry filters/policy on XM Gold M5."
    )
    parser.add_argument("--data", required=True, help="Input bars file (Parquet/CSV).")
    parser.add_argument("--trials", type=int, default=8, help="How many optimization trials to run.")
    parser.add_argument("--folds", type=int, default=3, help="Walk-forward folds for each trial.")
    parser.add_argument("--min-train-rows", type=int, default=400, help="Minimum train rows per fold.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible search.")
    parser.add_argument(
        "--target-executed-trades",
        type=int,
        default=20,
        help="Target minimum executed trades for scoring bonus/penalty.",
    )
    parser.add_argument(
        "--output-dir",
        default="artifacts/entry_opt_trials",
        help="Directory for per-trial walkforward outputs.",
    )
    parser.add_argument(
        "--results-path",
        default="artifacts/GOLD_M5_entry_optimization_results.json",
        help="JSON path for optimization results.",
    )
    parser.add_argument(
        "--best-summary-path",
        default="artifacts/GOLD_M5_entry_optimization_best_summary.json",
        help="Where to copy best summary JSON.",
    )
    parser.add_argument(
        "--best-trades-path",
        default="artifacts/GOLD_M5_entry_optimization_best_trades.csv",
        help="Where to copy best trades CSV.",
    )
    return parser.parse_args()


def _score_summary(summary: dict[str, Any], target_executed_trades: int) -> float:
    executed = int(summary.get("executed_trades", 0))
    win_rate = float(summary.get("win_rate", 0.0))
    total_r = float(summary.get("total_realized_r", 0.0))
    avg_r = float(summary.get("avg_realized_r", 0.0))
    f1 = float(summary.get("aggregate_test_metrics", {}).get("f1", 0.0))
    accuracy = float(summary.get("aggregate_test_metrics", {}).get("accuracy", 0.0))

    # Multi-objective: prioritize robust profitability + accuracy, but require enough trades.
    trade_gap = max(0, target_executed_trades - executed)
    trade_bonus = min(executed, target_executed_trades) * 0.10
    trade_penalty = trade_gap * 0.40
    win_component = max(0.0, win_rate - 0.5) * 12.0

    return (
        (total_r * 1.6)
        + (avg_r * 6.0)
        + (f1 * 8.0)
        + (accuracy * 4.0)
        + trade_bonus
        + win_component
        - trade_penalty
    )


def _sample_params(rng: random.Random, trial_index: int) -> dict[str, Any]:
    if trial_index == 1:
        return {
            "quality_filter_min": 0.50,
            "timing_layer_min": 0.44,
            "confidence_enter_min": 0.58,
            "min_atr_regime": 0.60,
            "max_atr_regime": 2.60,
            "max_entry_distance_atr": 1.60,
            "require_reaction": False,
            "allow_all_sessions": True,
            "blocked_regime_phases": "",
            "blocked_sessions": "",
            "policy_min_trades_phase": 2,
            "policy_block_phase_total_r_below": -0.2,
            "policy_block_phase_win_rate_below": 0.30,
            "policy_min_trades_session": 3,
            "policy_block_session_total_r_below": -0.2,
            "policy_block_session_win_rate_below": 0.30,
        }

    return {
        "quality_filter_min": rng.choice([0.42, 0.45, 0.48, 0.50, 0.53]),
        "timing_layer_min": rng.choice([0.34, 0.38, 0.41, 0.44, 0.47]),
        "confidence_enter_min": rng.choice([0.50, 0.54, 0.58, 0.62]),
        "min_atr_regime": rng.choice([0.45, 0.55, 0.60, 0.70]),
        "max_atr_regime": rng.choice([2.20, 2.60, 3.00]),
        "max_entry_distance_atr": rng.choice([1.20, 1.60, 2.00, 2.40]),
        "require_reaction": rng.choice([False, False, True]),
        "allow_all_sessions": rng.choice([True, True, False]),
        "blocked_regime_phases": rng.choice(["", "breakout", "breakout,news_spike"]),
        "blocked_sessions": rng.choice(["", "other"]),
        "policy_min_trades_phase": rng.choice([2, 3, 4]),
        "policy_block_phase_total_r_below": rng.choice([-0.4, -0.2, -0.1, 0.0]),
        "policy_block_phase_win_rate_below": rng.choice([0.25, 0.30, 0.35, 0.40]),
        "policy_min_trades_session": rng.choice([2, 3, 4]),
        "policy_block_session_total_r_below": rng.choice([-0.4, -0.2, -0.1, 0.0]),
        "policy_block_session_win_rate_below": rng.choice([0.25, 0.30, 0.35, 0.40]),
    }


def _build_command(
    python_exe: str,
    data_path: str,
    folds: int,
    min_train_rows: int,
    params: dict[str, Any],
    trial_summary: Path,
    trial_trades: Path,
    trial_policy: Path,
) -> list[str]:
    cmd: list[str] = [
        python_exe,
        "scripts/walkforward_backtest_m5_model.py",
        "--data",
        data_path,
        "--folds",
        str(folds),
        "--min-train-rows",
        str(min_train_rows),
        "--output-summary",
        str(trial_summary),
        "--output-trades",
        str(trial_trades),
        "--output-policy",
        str(trial_policy),
        "--quality-filter-min",
        str(params["quality_filter_min"]),
        "--timing-layer-min",
        str(params["timing_layer_min"]),
        "--confidence-enter-min",
        str(params["confidence_enter_min"]),
        "--min-atr-regime",
        str(params["min_atr_regime"]),
        "--max-atr-regime",
        str(params["max_atr_regime"]),
        "--max-entry-distance-atr",
        str(params["max_entry_distance_atr"]),
        "--policy-min-trades-phase",
        str(params["policy_min_trades_phase"]),
        "--policy-block-phase-total-r-below",
        str(params["policy_block_phase_total_r_below"]),
        "--policy-block-phase-win-rate-below",
        str(params["policy_block_phase_win_rate_below"]),
        "--policy-min-trades-session",
        str(params["policy_min_trades_session"]),
        "--policy-block-session-total-r-below",
        str(params["policy_block_session_total_r_below"]),
        "--policy-block-session-win-rate-below",
        str(params["policy_block_session_win_rate_below"]),
    ]

    if params.get("require_reaction"):
        cmd.append("--require-reaction")
    if params.get("allow_all_sessions"):
        cmd.append("--allow-all-sessions")
    if params.get("blocked_regime_phases"):
        cmd.extend(["--blocked-regime-phases", str(params["blocked_regime_phases"])])
    if params.get("blocked_sessions"):
        cmd.extend(["--blocked-sessions", str(params["blocked_sessions"])])

    return cmd


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results: list[TrialResult] = []
    python_exe = sys.executable

    for trial in range(1, int(args.trials) + 1):
        trial_summary = output_dir / f"trial_{trial:03d}_summary.json"
        trial_trades = output_dir / f"trial_{trial:03d}_trades.csv"
        trial_policy = output_dir / f"trial_{trial:03d}_policy.json"

        params = _sample_params(rng, trial)
        cmd = _build_command(
            python_exe=python_exe,
            data_path=args.data,
            folds=int(args.folds),
            min_train_rows=int(args.min_train_rows),
            params=params,
            trial_summary=trial_summary,
            trial_trades=trial_trades,
            trial_policy=trial_policy,
        )

        try:
            subprocess.run(cmd, check=True, cwd=Path(__file__).resolve().parents[1])
        except subprocess.CalledProcessError as exc:
            print(
                json.dumps(
                    {
                        "trial": trial,
                        "status": "failed",
                        "returncode": exc.returncode,
                        "params": params,
                    }
                )
            )
            continue

        summary = _read_json(trial_summary)
        score = _score_summary(summary, int(args.target_executed_trades))

        trial_result = TrialResult(
            trial=trial,
            params=params,
            summary_path=str(trial_summary),
            trades_path=str(trial_trades),
            executed_trades=int(summary.get("executed_trades", 0)),
            win_rate=float(summary.get("win_rate", 0.0)),
            total_realized_r=float(summary.get("total_realized_r", 0.0)),
            avg_realized_r=float(summary.get("avg_realized_r", 0.0)),
            aggregate_test_rows=int(summary.get("aggregate_test_metrics", {}).get("rows", 0)),
            aggregate_test_f1=float(summary.get("aggregate_test_metrics", {}).get("f1", 0.0)),
            aggregate_test_accuracy=float(summary.get("aggregate_test_metrics", {}).get("accuracy", 0.0)),
            score=float(score),
        )
        results.append(trial_result)

        print(
            json.dumps(
                {
                    "trial": trial,
                    "executed_trades": trial_result.executed_trades,
                    "win_rate": trial_result.win_rate,
                    "total_realized_r": trial_result.total_realized_r,
                    "score": trial_result.score,
                }
            )
        )

    if not results:
        raise RuntimeError("All optimization trials failed. No results to report.")

    ranked = sorted(results, key=lambda item: item.score, reverse=True)
    best = ranked[0]

    best_summary_path = Path(args.best_summary_path)
    best_summary_path.parent.mkdir(parents=True, exist_ok=True)
    best_summary_path.write_text(Path(best.summary_path).read_text(encoding="utf-8"), encoding="utf-8")

    best_trades_path = Path(args.best_trades_path)
    best_trades_path.parent.mkdir(parents=True, exist_ok=True)
    best_trades_path.write_text(Path(best.trades_path).read_text(encoding="utf-8"), encoding="utf-8")

    results_payload = {
        "data": str(args.data),
        "trials_requested": int(args.trials),
        "trials_completed": len(results),
        "folds": int(args.folds),
        "min_train_rows": int(args.min_train_rows),
        "target_executed_trades": int(args.target_executed_trades),
        "best": {
            "trial": best.trial,
            "score": best.score,
            "params": best.params,
            "executed_trades": best.executed_trades,
            "win_rate": best.win_rate,
            "total_realized_r": best.total_realized_r,
            "avg_realized_r": best.avg_realized_r,
            "aggregate_test_rows": best.aggregate_test_rows,
            "aggregate_test_f1": best.aggregate_test_f1,
            "aggregate_test_accuracy": best.aggregate_test_accuracy,
            "summary_path": best.summary_path,
            "trades_path": best.trades_path,
        },
        "top_trials": [
            {
                "trial": item.trial,
                "score": item.score,
                "params": item.params,
                "executed_trades": item.executed_trades,
                "win_rate": item.win_rate,
                "total_realized_r": item.total_realized_r,
                "avg_realized_r": item.avg_realized_r,
                "aggregate_test_rows": item.aggregate_test_rows,
                "aggregate_test_f1": item.aggregate_test_f1,
                "aggregate_test_accuracy": item.aggregate_test_accuracy,
                "summary_path": item.summary_path,
                "trades_path": item.trades_path,
            }
            for item in ranked[: min(10, len(ranked))]
        ],
        "all_trials": [
            {
                "trial": item.trial,
                "score": item.score,
                "params": item.params,
                "executed_trades": item.executed_trades,
                "win_rate": item.win_rate,
                "total_realized_r": item.total_realized_r,
                "avg_realized_r": item.avg_realized_r,
                "aggregate_test_rows": item.aggregate_test_rows,
                "aggregate_test_f1": item.aggregate_test_f1,
                "aggregate_test_accuracy": item.aggregate_test_accuracy,
                "summary_path": item.summary_path,
                "trades_path": item.trades_path,
            }
            for item in ranked
        ],
        "best_summary_copy": str(best_summary_path),
        "best_trades_copy": str(best_trades_path),
    }

    results_path = Path(args.results_path)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(results_payload, indent=2), encoding="utf-8")

    print(
        json.dumps(
            {
                "status": "ok",
                "results_path": str(results_path),
                "best_trial": best.trial,
                "best_score": best.score,
                "best_executed_trades": best.executed_trades,
                "best_win_rate": best.win_rate,
                "best_total_realized_r": best.total_realized_r,
                "best_summary_copy": str(best_summary_path),
                "best_trades_copy": str(best_trades_path),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
