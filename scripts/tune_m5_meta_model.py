from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from xm_gold_m5_model.config import ModelConfig
from xm_gold_m5_model.data import load_bars
from xm_gold_m5_model.features import build_feature_frame
from xm_gold_m5_model.model import (
    evaluate_config_walkforward,
    prepare_training_frame,
    train_meta_model,
)
from xm_gold_m5_model.setups import generate_candidate_setups, label_candidates


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tune the XM gold M5 LightGBM stack with walk-forward evaluation.")
    parser.add_argument("--data", required=True, help="CSV or Parquet file with M5 OHLCV bars.")
    parser.add_argument("--trials", type=int, default=12, help="How many configs to test. Baseline is included.")
    parser.add_argument("--folds", type=int, default=3, help="How many walk-forward folds to evaluate.")
    parser.add_argument(
        "--min-train-rows",
        type=int,
        default=400,
        help="Minimum train rows for each walk-forward fold.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible search.")
    parser.add_argument(
        "--output-model",
        default="artifacts/GOLD_M5_meta_model_tuned.joblib",
        help="Where to save the best tuned model bundle.",
    )
    parser.add_argument(
        "--results-path",
        default="artifacts/GOLD_M5_tuning_results.json",
        help="Where to save the tuning report JSON.",
    )
    parser.add_argument(
        "--objective-profile",
        choices=["f1", "limit_precision", "accuracy"],
        default="f1",
        help="Ranking objective for selecting the best trial.",
    )
    parser.add_argument(
        "--boosting-profile",
        choices=["default", "ts_robust"],
        default="ts_robust",
        help="LightGBM profile: ts_robust uses high-round + low-rate + stronger regularization defaults.",
    )
    parser.add_argument(
        "--early-stopping-rounds",
        type=int,
        help="Override LightGBM early stopping rounds for all trials.",
    )
    return parser.parse_args()


def trial_parameter_grid() -> dict[str, list]:
    return {
        "lightgbm_estimators": [600, 1000, 1500, 2000],
        "lightgbm_learning_rate": [0.02, 0.03, 0.04, 0.05],
        "lightgbm_num_leaves": [15, 31, 63, 95],
        "lightgbm_subsample": [0.70, 0.80, 0.90],
        "lightgbm_colsample_bytree": [0.70, 0.80, 0.90],
        "lightgbm_min_child_samples": [30, 40, 50, 60, 80],
        "lightgbm_reg_alpha": [0.00, 0.05, 0.10, 0.20, 0.40],
        "lightgbm_reg_lambda": [0.00, 0.10, 0.20, 0.40, 0.80],
        "lightgbm_early_stopping_rounds": [50, 75, 100, 150],
        "min_validation_trades": [10, 15, 20, 25, 30],
        "probability_floor": [0.45, 0.50, 0.55, 0.60, 0.65],
        "expected_r_floor": [0.00, 0.05, 0.10, 0.15, 0.20, 0.25],
    }


def sample_overrides(rng: random.Random) -> dict:
    grid = trial_parameter_grid()
    return {name: rng.choice(values) for name, values in grid.items()}


def make_config(base: ModelConfig, overrides: dict) -> ModelConfig:
    merged = base.to_dict()
    merged.update(overrides)
    return ModelConfig(**merged)


def _limit_zone_score(test: dict) -> float:
    precision = float(test.get("precision", 0.0))
    avg_realized_r = float(test.get("avg_realized_r", 0.0))
    total_realized_r = float(test.get("total_realized_r", 0.0))
    selection_rate = float(test.get("selection_rate", 0.0))

    # Prefer conservative limit entries: higher precision/quality, controlled trade density.
    return (
        40.0 * precision
        + 10.0 * avg_realized_r
        + 0.08 * total_realized_r
        - 10.0 * abs(selection_rate - 0.28)
    )


def _accuracy_score(test: dict) -> float:
    accuracy = float(test.get("accuracy", 0.0))
    precision = float(test.get("precision", 0.0))
    avg_realized_r = float(test.get("avg_realized_r", 0.0))
    total_realized_r = float(test.get("total_realized_r", 0.0))
    selection_rate = float(test.get("selection_rate", 0.0))

    return (
        50.0 * accuracy
        + 8.0 * precision
        + 6.0 * avg_realized_r
        + 0.05 * total_realized_r
        - 8.0 * abs(selection_rate - 0.28)
    )


def trial_rank_key(result: dict, profile: str = "f1") -> tuple[float, float, float, float, float]:
    evaluation = result["evaluation"]
    test = result["evaluation"]["test"]
    objective_score = float(evaluation.get("objective_score", test.get("total_realized_r", 0.0)))
    if profile == "limit_precision":
        objective_score = _limit_zone_score(test)
    elif profile == "accuracy":
        objective_score = _accuracy_score(test)
    return (
        objective_score,
        float(test.get("f1", 0.0)),
        float(test.get("precision", 0.0)),
        float(test.get("total_realized_r", 0.0)),
        float(test.get("avg_realized_r", 0.0)),
    )


def build_training_frame(data_path: str, config: ModelConfig) -> tuple:
    bars = load_bars(data_path, config)
    feature_frame = build_feature_frame(bars, config)
    candidate_frame = generate_candidate_setups(feature_frame, config)
    labeled_frame = label_candidates(candidate_frame)
    training_frame = prepare_training_frame(labeled_frame)
    return bars, candidate_frame, training_frame


def threshold_objective_for_profile(profile: str) -> str:
    profile_name = str(profile or "f1").strip().lower()
    if profile_name == "accuracy":
        return "accuracy"
    if profile_name == "limit_precision":
        return "limit_precision"
    return "f1"


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)
    base_config = ModelConfig()
    base_config.threshold_objective = threshold_objective_for_profile(args.objective_profile)
    if args.boosting_profile == "ts_robust":
        base_config.lightgbm_estimators = 2000
        base_config.lightgbm_learning_rate = 0.03
        base_config.lightgbm_num_leaves = 31
        base_config.lightgbm_subsample = 0.80
        base_config.lightgbm_colsample_bytree = 0.80
        base_config.lightgbm_min_child_samples = 50
        base_config.lightgbm_early_stopping_rounds = 100
    if args.early_stopping_rounds is not None:
        base_config.lightgbm_early_stopping_rounds = max(1, int(args.early_stopping_rounds))

    bars, candidate_frame, training_frame = build_training_frame(args.data, base_config)

    if len(training_frame) < 300:
        raise ValueError("Need at least 300 training rows to run tuning.")

    seen = set()
    trials: list[dict] = []
    requested_trials = max(1, args.trials)

    for trial_index in range(requested_trials):
        overrides = {} if trial_index == 0 else sample_overrides(rng)
        while trial_index > 0 and json.dumps(overrides, sort_keys=True) in seen:
            overrides = sample_overrides(rng)
        seen.add(json.dumps(overrides, sort_keys=True))

        config = make_config(base_config, overrides)
        evaluation = evaluate_config_walkforward(
            training_frame,
            config,
            folds=args.folds,
            min_train_rows=max(60, int(args.min_train_rows)),
        )
        result = {
            "trial": trial_index + 1,
            "overrides": overrides,
            "evaluation": evaluation,
        }
        trials.append(result)
        print(
            json.dumps(
                {
                    "trial": result["trial"],
                    "overrides": overrides,
                    "threshold_objective": config.threshold_objective,
                    "rank_score": trial_rank_key(result, args.objective_profile)[0],
                    "objective_score": evaluation["objective_score"],
                    "objective_components": evaluation.get("objective_components", {}),
                    "test": evaluation["test"],
                },
                indent=2,
            )
        )

    best = max(trials, key=lambda item: trial_rank_key(item, args.objective_profile))
    best_config = make_config(base_config, best["overrides"])
    best_artifacts = train_meta_model(training_frame, best_config)

    output_model = Path(args.output_model)
    output_model.parent.mkdir(parents=True, exist_ok=True)
    best_artifacts.save(str(output_model))

    metrics_path = output_model.with_suffix(".metrics.json")
    metrics_path.write_text(json.dumps(best_artifacts.metrics, indent=2), encoding="utf-8")

    ranked_trials = sorted(trials, key=lambda item: trial_rank_key(item, args.objective_profile), reverse=True)
    results_path = Path(args.results_path)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_payload = {
        "data_path": str(Path(args.data)),
        "bars": int(len(bars)),
        "candidate_rows": int(candidate_frame["is_candidate"].sum()),
        "training_rows": int(len(training_frame)),
        "folds": int(args.folds),
        "min_train_rows": int(args.min_train_rows),
        "objective_profile": args.objective_profile,
        "boosting_profile": args.boosting_profile,
        "threshold_objective": base_config.threshold_objective,
        "trials_requested": int(requested_trials),
        "best_trial": {
            "trial": best["trial"],
            "overrides": best["overrides"],
            "walkforward": best["evaluation"],
            "final_train_metrics": best_artifacts.metrics,
            "best_model_path": str(output_model),
            "best_metrics_path": str(metrics_path),
        },
        "top_trials": [
            {
                "trial": item["trial"],
                "overrides": item["overrides"],
                "rank_score": trial_rank_key(item, args.objective_profile)[0],
                "objective_score": item["evaluation"]["objective_score"],
                "objective_components": item["evaluation"].get("objective_components", {}),
                "test": item["evaluation"]["test"],
            }
            for item in ranked_trials[: min(5, len(ranked_trials))]
        ],
        "all_trials": trials,
    }
    results_path.write_text(json.dumps(results_payload, indent=2), encoding="utf-8")

    print(
        json.dumps(
            {
                "objective_profile": args.objective_profile,
                "best_trial": best["trial"],
                "best_overrides": best["overrides"],
                "walkforward_test": best["evaluation"]["test"],
                "final_train_test": best_artifacts.metrics["test"],
                "output_model": str(output_model),
                "results_path": str(results_path),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
