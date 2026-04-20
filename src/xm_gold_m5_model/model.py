from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, log_loss, mean_absolute_error, precision_score, recall_score

from .config import ModelConfig


def _sequence_feature_columns(lookback: int) -> list[str]:
    columns: list[str] = []
    prefixes = [
        "body_atr",
        "upper_wick_atr",
        "lower_wick_atr",
        "range_atr",
        "close_delta_atr",
        "high_delta_atr",
        "low_delta_atr",
        "close_to_low",
        "close_to_high",
        "body_to_range",
    ]
    for lag in range(lookback):
        for prefix in prefixes:
            columns.append(f"{prefix}_lag_{lag}")
    return columns


FEATURE_COLUMNS = [
    "return_1",
    "return_3",
    "return_6",
    "return_12",
    "return_24",
    "log_return_1",
    "range_pct",
    "body_to_range",
    "close_to_high",
    "close_to_low",
    "wick_balance",
    "ema_gap_pct",
    "atr_pct",
    "rsi_14",
    "ema_fast_slope_3",
    "ema_slow_slope_3",
    "rsi_delta_3",
    "volatility_12",
    "volatility_24",
    "volatility_48",
    "range_3",
    "range_6",
    "range_12",
    "range_width_24_atr",
    "range_position_24",
    "chart_pattern_code",
    "pattern_upper_slope_atr",
    "pattern_lower_slope_atr",
    "pattern_width_ratio",
    "pattern_boundary_symmetry",
    "pattern_compression",
    "pattern_range_box",
    "pattern_ascending_channel",
    "pattern_descending_channel",
    "pattern_ascending_triangle",
    "pattern_descending_triangle",
    "pattern_compression_triangle",
    "pattern_broadening",
    "pattern_trend_stair_up",
    "pattern_trend_stair_down",
    "long_pattern_alignment_score",
    "short_pattern_alignment_score",
    "range_pattern_alignment_score",
    "distance_to_structure_high_fast_atr",
    "distance_to_structure_low_fast_atr",
    "distance_to_structure_high_slow_atr",
    "distance_to_structure_low_slow_atr",
    "structure_break_up_fast",
    "structure_break_down_fast",
    "structure_break_up_slow",
    "structure_break_down_slow",
    "liquidity_sweep_high_fast",
    "liquidity_sweep_low_fast",
    "equal_high_cluster",
    "equal_low_cluster",
    "distance_to_session_high_atr",
    "distance_to_session_low_atr",
    "session_position",
    "session_breakout_above",
    "session_breakout_below",
    "session_sweep_high",
    "session_sweep_low",
    "distance_to_day_high_atr",
    "distance_to_day_low_atr",
    "day_breakout_above",
    "day_breakout_below",
    "day_sweep_high",
    "day_sweep_low",
    "long_structure_score",
    "short_structure_score",
    "near_range_low_zone",
    "near_range_high_zone",
    "bullish_rejection",
    "bearish_rejection",
    "sweep_low_reclaim",
    "sweep_high_reclaim",
    "bullish_false_breakout",
    "bearish_false_breakout",
    "bullish_engulfing_near_low",
    "bearish_engulfing_near_high",
    "long_sideway_confirmation_count",
    "short_sideway_confirmation_count",
    "long_sideway_confirmation",
    "short_sideway_confirmation",
    "market_regime_code",
    "inside_bar",
    "outside_bar",
    "higher_high",
    "lower_low",
    "pullback_depth_fast",
    "pullback_depth_slow",
    "distance_to_high_12_atr",
    "distance_to_low_12_atr",
    "distance_to_range_low_24_atr",
    "distance_to_range_high_24_atr",
    "distance_to_range_mid_24_atr",
    "spread_to_atr",
    "spread_z_48",
    "spread_ratio_12",
    "high_impact_news_window",
    "medium_impact_news_window",
    "usd_news_window",
    "xau_news_window",
    "news_event_count_window",
    "news_risk_score",
    "minutes_to_next_news",
    "minutes_since_prev_news",
    "volatility_shock_proxy",
    "spread_shock_proxy",
    "news_or_shock_mode",
    "open_gap_atr",
    "gap_abs_atr",
    "gap_up_atr",
    "gap_down_atr",
    "jump_abs_atr",
    "upper_wick_to_body",
    "lower_wick_to_body",
    "wick_to_body_ratio",
    "abnormal_body_flag",
    "abnormal_wick_flag",
    "chaos_score",
    "chaos_state",
    "chaos_level_code",
    "tick_volume_z_48",
    "volume_ratio_12",
    "volume_ratio_48",
    "atr_regime_48",
    "close_vs_prev_high_atr",
    "close_vs_prev_low_atr",
    "impulse_body_atr",
    "displacement_3_atr",
    "bullish_fvg_gap_atr",
    "bearish_fvg_gap_atr",
    "recent_bullish_fvg_6",
    "recent_bearish_fvg_6",
    "bullish_fvg_age",
    "bearish_fvg_age",
    "distance_to_bullish_fvg_mid_atr",
    "distance_to_bearish_fvg_mid_atr",
    "in_bullish_fvg",
    "in_bearish_fvg",
    "m15_trend_gap_pct",
    "m15_return_3",
    "h1_trend_gap_pct",
    "h1_return_3",
    "h4_trend_gap_pct",
    "h4_return_3",
    "d1_trend_gap_pct",
    "d1_return_3",
    "trend_alignment_long",
    "trend_alignment_short",
    "trend_pressure",
    "ema_gap_atr",
    "m15_trend_gap_atr",
    "h1_trend_gap_atr",
    "h4_trend_gap_atr",
    "d1_trend_gap_atr",
    "h4_range_position",
    "d1_range_position",
    "h4_breakout_above",
    "h4_breakout_below",
    "d1_breakout_above",
    "d1_breakout_below",
    "distance_to_h4_high_atr",
    "distance_to_h4_low_atr",
    "distance_to_d1_high_atr",
    "distance_to_d1_low_atr",
    "higher_tf_alignment_long",
    "higher_tf_alignment_short",
    "higher_tf_range_regime",
    "topdown_bull_score",
    "topdown_bear_score",
    "topdown_bias_score",
    "topdown_bias_code",
    "regime_sideway",
    "regime_trend_up",
    "regime_trend_down",
    "regime_transition",
    "is_asia",
    "is_london",
    "is_new_york",
    "is_session_open",
    "setup_side",
    "setup_code",
    "risk_distance",
    "reward_to_risk",
    "spread_to_risk",
    "expiry_bars",
] + _sequence_feature_columns(ModelConfig().pattern_sequence_bars)

REGIME_LABELS = ("sideway", "trend_up", "trend_down", "transition")


@dataclass
class TrainArtifacts:
    model: lgb.LGBMClassifier
    regressor: lgb.LGBMRegressor
    regime_models: dict[str, dict[str, Any]]
    features: list[str]
    threshold: float
    expected_r_threshold: float
    config: dict
    metrics: dict

    def save(self, path: str) -> None:
        joblib.dump(
            {
                "model": self.model,
                "classifier": self.model,
                "regressor": self.regressor,
                "features": self.features,
                "threshold": self.threshold,
                "probability_threshold": self.threshold,
                "expected_r_threshold": self.expected_r_threshold,
                "regime_models": self.regime_models,
                "available_regimes": sorted(self.regime_models.keys()),
                "config": self.config,
                "metrics": self.metrics,
            },
            path,
        )


def prepare_training_frame(labeled_frame: pd.DataFrame) -> pd.DataFrame:
    usable = labeled_frame[labeled_frame["is_candidate"] == 1].copy()
    usable = usable.dropna(subset=["target", "realized_r"])
    usable = usable.replace([np.inf, -np.inf], np.nan)
    usable = usable.dropna(subset=FEATURE_COLUMNS)
    usable["target"] = usable["target"].astype(int)
    return usable


def split_time_series(frame: pd.DataFrame, config: ModelConfig) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    total = len(frame)
    if total < int(config.min_training_rows):
        raise ValueError(
            f"Need at least {int(config.min_training_rows)} candidate rows to train the first-pass model."
        )

    test_size = max(1, int(total * config.test_fraction))
    valid_size = max(1, int(total * config.valid_fraction))
    train_size = total - valid_size - test_size
    if train_size <= 0:
        raise ValueError("Not enough rows for train/validation/test split.")

    train = frame.iloc[:train_size].copy()
    valid = frame.iloc[train_size : train_size + valid_size].copy()
    test = frame.iloc[train_size + valid_size :].copy()
    return train, valid, test


def _threshold_candidates(config: ModelConfig) -> np.ndarray:
    ceiling = config.probability_ceiling + (config.probability_step / 2.0)
    return np.arange(config.probability_floor, ceiling, config.probability_step)


def _expected_r_candidates(config: ModelConfig) -> np.ndarray:
    ceiling = config.expected_r_ceiling + (config.expected_r_step / 2.0)
    return np.arange(config.expected_r_floor, ceiling, config.expected_r_step)


def choose_thresholds(
    probabilities: np.ndarray,
    predicted_r: np.ndarray,
    realized_r: np.ndarray,
    target: np.ndarray,
    config: ModelConfig,
) -> tuple[float, float]:
    best_probability_threshold = config.probability_floor
    best_expected_r_threshold = config.expected_r_floor
    best_score = -np.inf
    best_tiebreak = (-np.inf, -np.inf, -np.inf, -np.inf)
    threshold_objective = str(getattr(config, "threshold_objective", "realized_r")).strip().lower()

    for probability_threshold in _threshold_candidates(config):
        for expected_r_threshold in _expected_r_candidates(config):
            chosen = (probabilities >= probability_threshold) & (predicted_r >= expected_r_threshold)
            count = int(chosen.sum())
            if count < config.min_validation_trades:
                continue

            predictions = chosen.astype(int)
            selection_rate = float(chosen.mean())
            precision = float(precision_score(target, predictions, zero_division=0))
            recall = float(recall_score(target, predictions, zero_division=0))
            f1 = float(f1_score(target, predictions, zero_division=0))
            accuracy = float(accuracy_score(target, predictions))
            avg_realized_r = float(realized_r[chosen].mean()) if count else 0.0
            total_realized_r = float(realized_r[chosen].sum()) if count else 0.0

            if threshold_objective == "accuracy":
                score = accuracy
            elif threshold_objective == "f1":
                score = f1
            elif threshold_objective == "precision":
                score = precision
            elif threshold_objective == "limit_precision":
                score = (
                    8.0 * precision
                    + 2.0 * avg_realized_r
                    + 0.03 * total_realized_r
                    - 1.5 * abs(selection_rate - 0.25)
                )
            else:
                score = total_realized_r

            tiebreak = (f1, precision, total_realized_r, -abs(selection_rate - 0.30))
            if score > best_score or (score == best_score and tiebreak > best_tiebreak):
                best_score = score
                best_tiebreak = tiebreak
                best_probability_threshold = float(probability_threshold)
                best_expected_r_threshold = float(expected_r_threshold)

    return best_probability_threshold, best_expected_r_threshold


def _has_both_classes(frame: pd.DataFrame) -> bool:
    return int(frame["target"].nunique()) >= 2


def _fit_single_bundle(
    train: pd.DataFrame,
    valid: pd.DataFrame,
    config: ModelConfig,
) -> dict[str, Any]:
    if train.empty or valid.empty:
        raise ValueError("Train/valid frames must be non-empty.")
    if not _has_both_classes(train) or not _has_both_classes(valid):
        raise ValueError("Need both target classes in train and validation frames.")

    class_weight = 1.0 + train["realized_r"].clip(lower=0.0, upper=config.realized_r_clip)
    model = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=config.lightgbm_estimators,
        learning_rate=config.lightgbm_learning_rate,
        num_leaves=config.lightgbm_num_leaves,
        subsample=config.lightgbm_subsample,
        colsample_bytree=config.lightgbm_colsample_bytree,
        min_child_samples=config.lightgbm_min_child_samples,
        reg_alpha=config.lightgbm_reg_alpha,
        reg_lambda=config.lightgbm_reg_lambda,
        random_state=config.random_state,
        verbosity=-1,
    )

    early_stopping_rounds = max(1, int(getattr(config, "lightgbm_early_stopping_rounds", 100)))

    model.fit(
        train[FEATURE_COLUMNS],
        train["target"],
        sample_weight=class_weight,
        eval_set=[(valid[FEATURE_COLUMNS], valid["target"])],
        eval_metric="binary_logloss",
        callbacks=[lgb.early_stopping(early_stopping_rounds, verbose=False), lgb.log_evaluation(0)],
    )

    regressor = lgb.LGBMRegressor(
        objective="regression",
        n_estimators=config.lightgbm_estimators,
        learning_rate=config.lightgbm_learning_rate,
        num_leaves=config.lightgbm_num_leaves,
        subsample=config.lightgbm_subsample,
        colsample_bytree=config.lightgbm_colsample_bytree,
        min_child_samples=config.lightgbm_min_child_samples,
        reg_alpha=config.lightgbm_reg_alpha,
        reg_lambda=config.lightgbm_reg_lambda,
        random_state=config.random_state,
        verbosity=-1,
    )
    regressor.fit(
        train[FEATURE_COLUMNS],
        train["realized_r"].clip(lower=-1.0, upper=config.realized_r_clip),
        sample_weight=class_weight,
        eval_set=[(valid[FEATURE_COLUMNS], valid["realized_r"].clip(lower=-1.0, upper=config.realized_r_clip))],
        eval_metric="l1",
        callbacks=[lgb.early_stopping(early_stopping_rounds, verbose=False), lgb.log_evaluation(0)],
    )

    valid_probabilities = model.predict_proba(valid[FEATURE_COLUMNS])[:, 1]
    valid_predicted_r = regressor.predict(valid[FEATURE_COLUMNS])
    probability_threshold, expected_r_threshold = choose_thresholds(
        valid_probabilities,
        valid_predicted_r,
        valid["realized_r"].to_numpy(),
        valid["target"].to_numpy(),
        config,
    )
    return {
        "classifier": model,
        "regressor": regressor,
        "threshold": probability_threshold,
        "expected_r_threshold": expected_r_threshold,
        "train_rows": int(len(train)),
        "valid_rows": int(len(valid)),
    }


def fit_models(
    train: pd.DataFrame,
    valid: pd.DataFrame,
    config: ModelConfig,
) -> dict[str, Any]:
    global_bundle = _fit_single_bundle(train, valid, config)
    regime_models: dict[str, dict[str, Any]] = {}

    for regime in REGIME_LABELS:
        train_subset = train[train["market_regime"] == regime].copy()
        valid_subset = valid[valid["market_regime"] == regime].copy()
        if len(train_subset) < config.min_regime_train_rows or len(valid_subset) < config.min_regime_valid_rows:
            continue
        if not _has_both_classes(train_subset) or not _has_both_classes(valid_subset):
            continue

        regime_config = replace(
            config,
            min_validation_trades=max(
                5,
                min(config.min_regime_validation_trades, int(len(valid_subset) * 0.35)),
            ),
        )
        try:
            regime_models[regime] = _fit_single_bundle(train_subset, valid_subset, regime_config)
        except ValueError:
            continue

    return {
        "classifier": global_bundle["classifier"],
        "regressor": global_bundle["regressor"],
        "threshold": global_bundle["threshold"],
        "expected_r_threshold": global_bundle["expected_r_threshold"],
        "global_bundle": global_bundle,
        "regime_models": regime_models,
    }


def predict_bundle_outputs(
    model_bundle: dict[str, Any],
    frame: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    global_bundle = model_bundle.get("global_bundle") or {
        "classifier": model_bundle["classifier"],
        "regressor": model_bundle["regressor"],
        "threshold": model_bundle["threshold"],
        "expected_r_threshold": model_bundle["expected_r_threshold"],
    }
    regime_models = model_bundle.get("regime_models", {})

    probabilities = global_bundle["classifier"].predict_proba(frame[FEATURE_COLUMNS])[:, 1]
    predicted_r = global_bundle["regressor"].predict(frame[FEATURE_COLUMNS])
    thresholds = np.full(len(frame), float(global_bundle["threshold"]), dtype=float)
    expected_r_thresholds = np.full(len(frame), float(global_bundle["expected_r_threshold"]), dtype=float)
    active_regime_model = np.full(len(frame), "global", dtype=object)

    if regime_models and "market_regime" in frame.columns:
        market_regime = frame["market_regime"].astype(str).to_numpy()
        for regime, bundle in regime_models.items():
            regime_mask = market_regime == regime
            if not regime_mask.any():
                continue
            regime_features = frame.loc[regime_mask, FEATURE_COLUMNS]
            probabilities[regime_mask] = bundle["classifier"].predict_proba(regime_features)[:, 1]
            predicted_r[regime_mask] = bundle["regressor"].predict(regime_features)
            thresholds[regime_mask] = float(bundle["threshold"])
            expected_r_thresholds[regime_mask] = float(bundle["expected_r_threshold"])
            active_regime_model[regime_mask] = regime

    return probabilities, predicted_r, thresholds, expected_r_thresholds, active_regime_model


def evaluate_split(
    model_bundle: dict[str, Any],
    frame: pd.DataFrame,
) -> dict:
    probabilities, predicted_r, thresholds, expected_r_thresholds, active_regime_model = predict_bundle_outputs(
        model_bundle,
        frame,
    )
    predictions = ((probabilities >= thresholds) & (predicted_r >= expected_r_thresholds)).astype(int)
    chosen = predictions.astype(bool)
    chosen_count = int(chosen.sum())

    avg_realized_r = float(frame.loc[chosen, "realized_r"].mean()) if chosen_count else 0.0
    total_realized_r = float(frame.loc[chosen, "realized_r"].sum()) if chosen_count else 0.0
    avg_predicted_r = float(frame.loc[chosen].assign(predicted_r=predicted_r[chosen])["predicted_r"].mean()) if chosen_count else 0.0
    avg_edge_score = float(np.mean(probabilities[chosen] * np.maximum(predicted_r[chosen], 0.0))) if chosen_count else 0.0

    result = {
        "rows": int(len(frame)),
        "chosen_trades": chosen_count,
        "selection_rate": float(chosen.mean()) if len(frame) else 0.0,
        "accuracy": float(accuracy_score(frame["target"], predictions)),
        "precision": float(precision_score(frame["target"], predictions, zero_division=0)),
        "recall": float(recall_score(frame["target"], predictions, zero_division=0)),
        "f1": float(f1_score(frame["target"], predictions, zero_division=0)),
        "log_loss": float(log_loss(frame["target"], probabilities, labels=[0, 1])),
        "realized_r_mae": float(mean_absolute_error(frame["realized_r"], predicted_r)),
        "avg_realized_r": avg_realized_r,
        "avg_predicted_r": avg_predicted_r,
        "avg_edge_score": avg_edge_score,
        "total_realized_r": total_realized_r,
        "regime_model_usage": {
            key: int(value)
            for key, value in pd.Series(active_regime_model).value_counts().sort_index().to_dict().items()
        },
    }

    if "chaos_state" in frame.columns:
        chaos_mask = frame["chaos_state"].fillna(0.0).astype(float) >= 1.0

        def _subset_metrics(mask: pd.Series) -> dict:
            subset_rows = int(mask.sum())
            if subset_rows == 0:
                return {
                    "rows": 0,
                    "chosen_trades": 0,
                    "selection_rate": 0.0,
                    "accuracy": 0.0,
                    "precision": 0.0,
                    "recall": 0.0,
                    "f1": 0.0,
                    "log_loss": 0.0,
                    "realized_r_mae": 0.0,
                    "avg_realized_r": 0.0,
                    "avg_predicted_r": 0.0,
                    "avg_edge_score": 0.0,
                    "total_realized_r": 0.0,
                }

            subset_predictions = predictions[mask.to_numpy()]
            subset_probabilities = probabilities[mask.to_numpy()]
            subset_predicted_r = predicted_r[mask.to_numpy()]
            subset_frame = frame.loc[mask]
            subset_chosen = subset_predictions.astype(bool)
            subset_chosen_count = int(subset_chosen.sum())

            return {
                "rows": subset_rows,
                "chosen_trades": subset_chosen_count,
                "selection_rate": float(subset_chosen.mean()) if subset_rows else 0.0,
                "accuracy": float(accuracy_score(subset_frame["target"], subset_predictions)),
                "precision": float(precision_score(subset_frame["target"], subset_predictions, zero_division=0)),
                "recall": float(recall_score(subset_frame["target"], subset_predictions, zero_division=0)),
                "f1": float(f1_score(subset_frame["target"], subset_predictions, zero_division=0)),
                "log_loss": float(log_loss(subset_frame["target"], subset_probabilities, labels=[0, 1])),
                "realized_r_mae": float(mean_absolute_error(subset_frame["realized_r"], subset_predicted_r)),
                "avg_realized_r": float(subset_frame.loc[subset_chosen, "realized_r"].mean()) if subset_chosen_count else 0.0,
                "avg_predicted_r": float(np.mean(subset_predicted_r[subset_chosen])) if subset_chosen_count else 0.0,
                "avg_edge_score": float(np.mean(subset_probabilities[subset_chosen] * np.maximum(subset_predicted_r[subset_chosen], 0.0)))
                if subset_chosen_count
                else 0.0,
                "total_realized_r": float(subset_frame.loc[subset_chosen, "realized_r"].sum()) if subset_chosen_count else 0.0,
            }

        result["by_chaos_state"] = {
            "normal": _subset_metrics(~chaos_mask),
            "chaos": _subset_metrics(chaos_mask),
        }

    return result


def walkforward_splits(
    frame: pd.DataFrame,
    config: ModelConfig,
    folds: int = 3,
    min_train_rows: int = 400,
) -> list[tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]]:
    total = len(frame)
    valid_size = max(1, int(total * config.valid_fraction))
    test_size = max(1, int(total * config.test_fraction))

    splits: list[tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]] = []
    for fold_index in range(folds):
        remaining_folds = folds - fold_index
        train_end = total - (remaining_folds * (valid_size + test_size))
        valid_end = train_end + valid_size
        test_end = valid_end + test_size

        if train_end < min_train_rows or test_end > total:
            continue

        train = frame.iloc[:train_end].copy()
        valid = frame.iloc[train_end:valid_end].copy()
        test = frame.iloc[valid_end:test_end].copy()
        if train.empty or valid.empty or test.empty:
            continue
        splits.append((train, valid, test))

    return splits


def aggregate_evaluation_metrics(metrics: list[dict]) -> dict:
    if not metrics:
        return {
            "rows": 0,
            "chosen_trades": 0,
            "selection_rate": 0.0,
            "accuracy": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "log_loss": 0.0,
            "realized_r_mae": 0.0,
            "avg_realized_r": 0.0,
            "avg_predicted_r": 0.0,
            "avg_edge_score": 0.0,
            "total_realized_r": 0.0,
        }

    total_rows = int(sum(item["rows"] for item in metrics))
    total_chosen = int(sum(item["chosen_trades"] for item in metrics))
    total_realized_r = float(sum(item["total_realized_r"] for item in metrics))
    chosen_weight = max(total_chosen, 1)

    aggregated = {
        "rows": total_rows,
        "chosen_trades": total_chosen,
        "selection_rate": float(total_chosen / total_rows) if total_rows else 0.0,
        "accuracy": float(np.mean([item["accuracy"] for item in metrics])),
        "precision": float(np.mean([item["precision"] for item in metrics])),
        "recall": float(np.mean([item["recall"] for item in metrics])),
        "f1": float(np.mean([item["f1"] for item in metrics])),
        "log_loss": float(np.mean([item["log_loss"] for item in metrics])),
        "realized_r_mae": float(np.mean([item["realized_r_mae"] for item in metrics])),
        "avg_realized_r": float(total_realized_r / chosen_weight) if total_chosen else 0.0,
        "avg_predicted_r": float(
            sum(item["avg_predicted_r"] * item["chosen_trades"] for item in metrics) / chosen_weight
        )
        if total_chosen
        else 0.0,
        "avg_edge_score": float(
            sum(item["avg_edge_score"] * item["chosen_trades"] for item in metrics) / chosen_weight
        )
        if total_chosen
        else 0.0,
        "total_realized_r": total_realized_r,
    }

    if any("by_chaos_state" in item for item in metrics):
        aggregated["by_chaos_state"] = {
            "normal": aggregate_evaluation_metrics(
                [
                    item["by_chaos_state"]["normal"]
                    for item in metrics
                    if "by_chaos_state" in item and "normal" in item["by_chaos_state"]
                ]
            ),
            "chaos": aggregate_evaluation_metrics(
                [
                    item["by_chaos_state"]["chaos"]
                    for item in metrics
                    if "by_chaos_state" in item and "chaos" in item["by_chaos_state"]
                ]
            ),
        }

    return aggregated


def compute_walkforward_objective(
    aggregate_test: dict,
    aggregate_valid: dict,
    fold_results: list[dict],
    min_validation_trades: int,
) -> tuple[float, dict[str, float]]:
    test_total_realized_r = float(aggregate_test.get("total_realized_r", 0.0))
    test_avg_realized_r = float(aggregate_test.get("avg_realized_r", 0.0))
    test_precision = float(aggregate_test.get("precision", 0.0))
    test_recall = float(aggregate_test.get("recall", 0.0))
    test_f1 = float(aggregate_test.get("f1", 0.0))
    valid_f1 = float(aggregate_valid.get("f1", 0.0))
    test_log_loss = float(aggregate_test.get("log_loss", 0.0))
    test_chosen_trades = int(aggregate_test.get("chosen_trades", 0))
    test_selection_rate = float(aggregate_test.get("selection_rate", 0.0))
    valid_total_realized_r = float(aggregate_valid.get("total_realized_r", 0.0))

    target_trades = max(int(min_validation_trades), 1)
    trade_coverage_score = min(float(test_chosen_trades) / float(target_trades), 1.0)
    low_trade_penalty = max(float(target_trades - test_chosen_trades), 0.0) / float(target_trades)

    fold_realized = [float(item["test_metrics"].get("total_realized_r", 0.0)) for item in fold_results]
    fold_realized_std = float(np.std(fold_realized)) if fold_realized else 0.0

    score_components = {
        "test_f1_weighted": 30.0 * test_f1,
        "valid_f1_weighted": 12.0 * valid_f1,
        "test_precision_weighted": 4.0 * test_precision,
        "test_recall_weighted": 4.0 * test_recall,
        "trade_coverage_bonus": 4.0 * trade_coverage_score,
        "low_trade_penalty": -8.0 * low_trade_penalty,
        "selection_rate_penalty": -4.0 * abs(test_selection_rate - 0.30),
        "test_log_loss_penalty": -2.0 * test_log_loss,
        "test_avg_realized_r_weighted": 2.0 * test_avg_realized_r,
        "test_total_realized_r_scaled": 0.05 * test_total_realized_r,
        "fold_realized_std_penalty": -0.50 * fold_realized_std,
        "generalization_bonus": 0.10 * min(test_total_realized_r, valid_total_realized_r),
    }
    objective_score = float(sum(score_components.values()))
    return objective_score, score_components


def evaluate_config_walkforward(
    training_frame: pd.DataFrame,
    config: ModelConfig,
    folds: int = 3,
    min_train_rows: int = 400,
) -> dict:
    splits = walkforward_splits(training_frame, config, folds=folds, min_train_rows=min_train_rows)
    if not splits:
        raise ValueError("Could not build walk-forward splits from the training frame.")

    fold_results = []
    probability_thresholds = []
    expected_r_thresholds = []
    for fold_number, (train, valid, test) in enumerate(splits, start=1):
        model_bundle = fit_models(train, valid, config)
        probability_threshold = float(model_bundle["threshold"])
        expected_r_threshold = float(model_bundle["expected_r_threshold"])
        probability_thresholds.append(probability_threshold)
        expected_r_thresholds.append(expected_r_threshold)
        test_metrics = evaluate_split(model_bundle, test)
        valid_metrics = evaluate_split(model_bundle, valid)
        fold_results.append(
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

    aggregate_test = aggregate_evaluation_metrics([item["test_metrics"] for item in fold_results])
    aggregate_valid = aggregate_evaluation_metrics([item["valid_metrics"] for item in fold_results])
    objective_score, objective_components = compute_walkforward_objective(
        aggregate_test=aggregate_test,
        aggregate_valid=aggregate_valid,
        fold_results=fold_results,
        min_validation_trades=config.min_validation_trades,
    )
    return {
        "folds_run": int(len(fold_results)),
        "probability_threshold_mean": float(np.mean(probability_thresholds)),
        "expected_r_threshold_mean": float(np.mean(expected_r_thresholds)),
        "objective_score": objective_score,
        "objective_components": objective_components,
        "valid": aggregate_valid,
        "test": aggregate_test,
        "folds": fold_results,
    }


def train_meta_model(training_frame: pd.DataFrame, config: ModelConfig) -> TrainArtifacts:
    train, valid, test = split_time_series(training_frame, config)
    model_bundle = fit_models(train, valid, config)
    model = model_bundle["classifier"]
    regressor = model_bundle["regressor"]
    threshold = float(model_bundle["threshold"])
    expected_r_threshold = float(model_bundle["expected_r_threshold"])
    metrics = {
        "threshold": threshold,
        "expected_r_threshold": expected_r_threshold,
        "available_regimes": sorted(model_bundle["regime_models"].keys()),
        "train": evaluate_split(model_bundle, train),
        "valid": evaluate_split(model_bundle, valid),
        "test": evaluate_split(model_bundle, test),
    }
    return TrainArtifacts(
        model=model,
        regressor=regressor,
        regime_models=model_bundle["regime_models"],
        features=FEATURE_COLUMNS,
        threshold=threshold,
        expected_r_threshold=expected_r_threshold,
        config=config.to_dict(),
        metrics=metrics,
    )
