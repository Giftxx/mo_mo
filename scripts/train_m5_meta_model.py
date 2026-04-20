from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from xm_gold_m5_model.config import ModelConfig
from xm_gold_m5_model.data import load_bars
from xm_gold_m5_model.features import build_feature_frame
from xm_gold_m5_model.model import prepare_training_frame, train_meta_model
from xm_gold_m5_model.setups import generate_candidate_setups, label_candidates


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the XM gold M5 meta-model.")
    parser.add_argument("--data", required=True, help="CSV or Parquet file with M5 OHLCV bars.")
    parser.add_argument(
        "--min-training-rows",
        type=int,
        default=300,
        help="Minimum candidate rows required before train/valid/test split.",
    )
    parser.add_argument(
        "--crypto-mode",
        action="store_true",
        help="Use crypto-friendly candidate filters while building training data.",
    )
    parser.add_argument(
        "--output-model",
        default="artifacts/m5_meta_model.joblib",
        help="Path to save the trained model bundle.",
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
        help="Override LightGBM early stopping rounds for both classifier and regressor.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = ModelConfig()
    config.min_training_rows = max(int(args.min_training_rows), 60)
    if args.boosting_profile == "ts_robust":
        config.lightgbm_estimators = 2000
        config.lightgbm_learning_rate = 0.03
        config.lightgbm_num_leaves = 31
        config.lightgbm_subsample = 0.80
        config.lightgbm_colsample_bytree = 0.80
        config.lightgbm_min_child_samples = 50
        config.lightgbm_early_stopping_rounds = 100
    if args.early_stopping_rounds is not None:
        config.lightgbm_early_stopping_rounds = max(1, int(args.early_stopping_rounds))
    if args.crypto_mode:
        config.crypto_mode = True
        config.live_allow_all_sessions = True
        config.live_range_reversion_enabled = True

    bars = load_bars(args.data, config)
    feature_frame = build_feature_frame(bars, config)
    candidate_frame = generate_candidate_setups(feature_frame, config)
    labeled_frame = label_candidates(candidate_frame)
    training_frame = prepare_training_frame(labeled_frame)

    artifacts = train_meta_model(training_frame, config)
    output_path = Path(args.output_model)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    artifacts.save(str(output_path))

    metrics_path = output_path.with_suffix(".metrics.json")
    metrics_path.write_text(json.dumps(artifacts.metrics, indent=2), encoding="utf-8")

    summary = {
        "bars": int(len(bars)),
        "candidate_rows": int(candidate_frame["is_candidate"].sum()),
        "training_rows": int(len(training_frame)),
        "model_path": str(output_path),
        "metrics_path": str(metrics_path),
        "boosting_profile": args.boosting_profile,
        "lightgbm_estimators": int(config.lightgbm_estimators),
        "lightgbm_learning_rate": float(config.lightgbm_learning_rate),
        "lightgbm_early_stopping_rounds": int(config.lightgbm_early_stopping_rounds),
        "probability_threshold": artifacts.threshold,
        "expected_r_threshold": artifacts.expected_r_threshold,
        "test_metrics": artifacts.metrics["test"],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
