from __future__ import annotations

import numpy as np
import pandas as pd

from .config import ModelConfig


SETUP_NAME_TO_CODE = {
    "none": 0,
    "trend_pullback": 1,
    "session_breakout": 2,
    "fvg_retest": 3,
    "micro_reclaim": 4,
    "range_reversion": 5,
}


def _entry_zone(close: pd.Series, atr_value: pd.Series, config: ModelConfig) -> tuple[pd.Series, pd.Series]:
    zone = atr_value * config.max_entry_zone_atr
    return close - zone, close + zone


def generate_candidate_setups(feature_frame: pd.DataFrame, config: ModelConfig) -> pd.DataFrame:
    frame = feature_frame.copy()
    atr_value = frame["atr_14"]
    spread = frame["spread"].fillna(0.0)
    if config.crypto_mode:
        london_or_ny = pd.Series(True, index=frame.index)
    else:
        london_or_ny = (frame["is_london"] == 1.0) | (frame["is_new_york"] == 1.0)
    active_sessions = london_or_ny | (frame["is_asia"] == 1.0)
    spread_limit = 0.25 if config.crypto_mode else config.max_spread_to_risk_ratio
    pullback_structure_min = 0.15 if config.crypto_mode else 0.20
    micro_structure_min = 0.60 if config.crypto_mode else 0.75
    breakout_structure_min = 1.05 if config.crypto_mode else 1.25
    breakout_tick_volume_min = -0.30 if config.crypto_mode else 0.20
    breakout_volume_ratio_min = 0.85 if config.crypto_mode else 1.05
    breakout_body_min = 0.45 if config.crypto_mode else 0.55
    breakout_close_edge_min = 0.62 if config.crypto_mode else 0.70
    pullback_volume_ratio_min = 0.50 if config.crypto_mode else 0.65
    micro_volume_ratio_min = 0.50 if config.crypto_mode else 0.65
    fvg_volume_ratio_min = 0.50 if config.crypto_mode else 0.65
    topdown_fvg_min = 0.95 if config.crypto_mode else 1.05
    topdown_pullback_min = 1.15 if config.crypto_mode else 1.30
    topdown_breakout_min = 1.25 if config.crypto_mode else 1.40
    topdown_micro_min = 1.45 if config.crypto_mode else 1.80
    range_low = frame["rolling_low_24"].shift(1)
    range_high = frame["rolling_high_24"].shift(1)
    range_width = (range_high - range_low).replace(0.0, np.nan)
    range_mid = (range_high + range_low) / 2.0
    range_position = (frame["close"] - range_low) / range_width
    range_regime = (
        frame["range_width_24_atr"].between(2.0, 8.5)
        & frame["atr_regime_48"].between(0.65, 1.20)
        & (frame["ema_gap_atr"].abs() < 0.55)
        & (frame["m15_trend_gap_atr"].abs() < 0.85)
        & (frame["trend_pressure"].abs() < 1.10)
    )
    long_sideway_confirmation = frame["long_sideway_confirmation"] == 1.0
    short_sideway_confirmation = frame["short_sideway_confirmation"] == 1.0
    pattern_range_box = frame["pattern_range_box"] == 1.0
    topdown_bull = frame["topdown_bull_score"].fillna(0.0)
    topdown_bear = frame["topdown_bear_score"].fillna(0.0)
    topdown_bias = frame["topdown_bias_score"].fillna(0.0)
    topdown_range_regime = frame["higher_tf_range_regime"] == 1.0

    trend_long_soft = (frame["ema_gap"] > 0.0) & (frame["m15_trend_gap"] > 0.0) & (frame["trend_pressure"] > 0.15)
    trend_short_soft = (frame["ema_gap"] < 0.0) & (frame["m15_trend_gap"] < 0.0) & (frame["trend_pressure"] < -0.15)
    trend_long_micro = (frame["ema_gap"] > 0.0) & (frame["m15_trend_gap"] > (-0.05 * atr_value)) & (frame["trend_pressure"] > 0.05)
    trend_short_micro = (frame["ema_gap"] < 0.0) & (frame["m15_trend_gap"] < (0.05 * atr_value)) & (frame["trend_pressure"] < -0.05)
    long_topdown_soft = (topdown_bull >= topdown_fvg_min) & (topdown_bias > -0.15)
    short_topdown_soft = (topdown_bear >= topdown_fvg_min) & (topdown_bias < 0.15)
    long_topdown_pullback = (topdown_bull >= topdown_pullback_min) & (topdown_bias > 0.10)
    short_topdown_pullback = (topdown_bear >= topdown_pullback_min) & (topdown_bias < -0.10)
    long_topdown_breakout = (topdown_bull >= topdown_breakout_min) & (topdown_bias > 0.15)
    short_topdown_breakout = (topdown_bear >= topdown_breakout_min) & (topdown_bias < -0.15)
    long_topdown_micro = (topdown_bull >= topdown_micro_min) & (topdown_bias > 0.20)
    short_topdown_micro = (topdown_bear >= topdown_micro_min) & (topdown_bias < -0.20)

    long_pullback = (
        trend_long_soft
        & long_topdown_pullback
        & (frame["long_structure_score"] >= pullback_structure_min)
        & (frame["return_3"] < 0.0)
        & (frame["close"] > frame["ema_slow"])
        & (frame["pullback_depth_fast"].between(0.03, 1.50))
        & (frame["rsi_14"].between(40.0, 62.0))
        & (frame["atr_regime_48"] > 0.70)
        & (frame["volume_ratio_12"] > pullback_volume_ratio_min)
        & (frame["spread_to_atr"] < spread_limit)
    )
    short_pullback = (
        trend_short_soft
        & short_topdown_pullback
        & (frame["short_structure_score"] >= pullback_structure_min)
        & (frame["return_3"] > 0.0)
        & (frame["close"] < frame["ema_slow"])
        & (frame["pullback_depth_fast"].between(-1.50, -0.03))
        & (frame["rsi_14"].between(38.0, 60.0))
        & (frame["atr_regime_48"] > 0.70)
        & (frame["volume_ratio_12"] > pullback_volume_ratio_min)
        & (frame["spread_to_atr"] < spread_limit)
    )

    long_fvg_retest = (
        trend_long_soft
        & long_topdown_soft
        & (frame["recent_bullish_fvg_6"] > 0.05)
        & (frame["bullish_fvg_age"] <= 16.0)
        & (frame["distance_to_bullish_fvg_mid_atr"].between(-0.85, 0.85))
        & (frame["rsi_14"].between(42.0, 66.0))
        & (frame["volume_ratio_12"] > fvg_volume_ratio_min)
        & (frame["spread_to_atr"] < spread_limit)
    )
    short_fvg_retest = (
        trend_short_soft
        & short_topdown_soft
        & (frame["recent_bearish_fvg_6"] > 0.05)
        & (frame["bearish_fvg_age"] <= 16.0)
        & (frame["distance_to_bearish_fvg_mid_atr"].between(-0.85, 0.85))
        & (frame["rsi_14"].between(34.0, 58.0))
        & (frame["volume_ratio_12"] > fvg_volume_ratio_min)
        & (frame["spread_to_atr"] < spread_limit)
    )

    long_range_reversion = (
        london_or_ny
        & range_regime
        & (topdown_range_regime | topdown_bias.between(-0.40, 0.40))
        & ((frame["range_pattern_alignment_score"] >= 0.90) | pattern_range_box)
        & frame["near_range_low_zone"].eq(1.0)
        & range_position.between(-0.02, 0.34)
        & long_sideway_confirmation
        & (frame["close_to_low"] > 0.48)
        & (frame["body_to_range"] > 0.16)
        & (frame["rsi_14"].between(32.0, 58.0))
        & (frame["volume_ratio_12"] > 0.40)
        & (frame["spread_to_atr"] < spread_limit)
    )
    short_range_reversion = (
        london_or_ny
        & range_regime
        & (topdown_range_regime | topdown_bias.between(-0.40, 0.40))
        & ((frame["range_pattern_alignment_score"] >= 0.90) | pattern_range_box)
        & frame["near_range_high_zone"].eq(1.0)
        & range_position.between(0.66, 1.02)
        & short_sideway_confirmation
        & (frame["close_to_high"] > 0.48)
        & (frame["body_to_range"] > 0.16)
        & (frame["rsi_14"].between(42.0, 68.0))
        & (frame["volume_ratio_12"] > 0.40)
        & (frame["spread_to_atr"] < spread_limit)
    )

    long_micro_reclaim = (
        london_or_ny
        & trend_long_micro
        & long_topdown_micro
        & (
            (frame["liquidity_sweep_low_fast"] == 1.0)
            | (frame["session_sweep_low"] == 1.0)
            | (frame["day_sweep_low"] == 1.0)
            | (frame["long_structure_score"] >= micro_structure_min)
        )
        & (frame["low"] < frame["low"].shift(1))
        & (frame["close"] > frame["low"].shift(1))
        & (frame["close_to_low"] > 0.58)
        & (frame["wick_balance"] > 0.10)
        & (frame["body_to_range"] > 0.24)
        & (frame["rsi_14"].between(40.0, 66.0))
        & (frame["volume_ratio_12"] > micro_volume_ratio_min)
        & (frame["atr_regime_48"] > 0.65)
        & (frame["spread_to_atr"] < spread_limit)
    )
    short_micro_reclaim = (
        london_or_ny
        & trend_short_micro
        & short_topdown_micro
        & (
            (frame["liquidity_sweep_high_fast"] == 1.0)
            | (frame["session_sweep_high"] == 1.0)
            | (frame["day_sweep_high"] == 1.0)
            | (frame["short_structure_score"] >= micro_structure_min)
        )
        & (frame["high"] > frame["high"].shift(1))
        & (frame["close"] < frame["high"].shift(1))
        & (frame["close_to_high"] > 0.58)
        & (frame["wick_balance"] < -0.10)
        & (frame["body_to_range"] > 0.24)
        & (frame["rsi_14"].between(34.0, 60.0))
        & (frame["volume_ratio_12"] > micro_volume_ratio_min)
        & (frame["atr_regime_48"] > 0.65)
        & (frame["spread_to_atr"] < spread_limit)
    )

    long_breakout = (
        london_or_ny
        & long_topdown_breakout
        & (
            (frame["structure_break_up_fast"] == 1.0)
            | (frame["session_breakout_above"] == 1.0)
            | (frame["day_breakout_above"] == 1.0)
            | (frame["long_structure_score"] >= breakout_structure_min)
        )
        & (frame["breakout_above_12"] == 1.0)
        & (frame["tick_volume_z_48"] > breakout_tick_volume_min)
        & (frame["volume_ratio_12"] > breakout_volume_ratio_min)
        & (frame["body_to_range"] > breakout_body_min)
        & (frame["close_to_low"] > breakout_close_edge_min)
        & (frame["atr_regime_48"] > 0.90)
        & (frame["spread_to_atr"] < spread_limit)
    )
    short_breakout = (
        london_or_ny
        & short_topdown_breakout
        & (
            (frame["structure_break_down_fast"] == 1.0)
            | (frame["session_breakout_below"] == 1.0)
            | (frame["day_breakout_below"] == 1.0)
            | (frame["short_structure_score"] >= breakout_structure_min)
        )
        & (frame["breakout_below_12"] == 1.0)
        & (frame["tick_volume_z_48"] > breakout_tick_volume_min)
        & (frame["volume_ratio_12"] > breakout_volume_ratio_min)
        & (frame["body_to_range"] > breakout_body_min)
        & (frame["close_to_high"] > breakout_close_edge_min)
        & (frame["atr_regime_48"] > 0.90)
        & (frame["spread_to_atr"] < spread_limit)
    )

    side = np.select(
        [
            long_breakout,
            short_breakout,
            long_fvg_retest,
            short_fvg_retest,
            long_range_reversion,
            short_range_reversion,
            long_micro_reclaim,
            short_micro_reclaim,
            long_pullback,
            short_pullback,
        ],
        [1, -1, 1, -1, 1, -1, 1, -1, 1, -1],
        default=0,
    )
    setup_name = np.select(
        [
            long_breakout | short_breakout,
            long_fvg_retest | short_fvg_retest,
            long_range_reversion | short_range_reversion,
            long_micro_reclaim | short_micro_reclaim,
            long_pullback | short_pullback,
        ],
        ["session_breakout", "fvg_retest", "range_reversion", "micro_reclaim", "trend_pullback"],
        default="none",
    )
    frame["setup_side"] = side
    frame["setup_name"] = setup_name
    frame["setup_code"] = pd.Series(setup_name).map(SETUP_NAME_TO_CODE).to_numpy()

    frame["entry_price"] = frame["close"]
    frame["entry_min"], frame["entry_max"] = _entry_zone(frame["close"], atr_value, config)

    recent_low = frame["low"].rolling(4).min().shift(1)
    recent_high = frame["high"].rolling(4).max().shift(1)
    breakout_low = frame["rolling_low_12"].shift(1)
    breakout_high = frame["rolling_high_12"].shift(1)
    micro_low = np.minimum(frame["low"], frame["low"].shift(1))
    micro_high = np.maximum(frame["high"], frame["high"].shift(1))

    long_stop = np.where(
        frame["setup_name"] == "session_breakout",
        breakout_low - atr_value * config.stop_atr_buffer,
        np.where(
            frame["setup_name"] == "fvg_retest",
            frame["last_bullish_fvg_low"] - atr_value * config.stop_atr_buffer,
            np.where(
                frame["setup_name"] == "range_reversion",
                range_low - atr_value * config.range_stop_atr_buffer,
                np.where(
                frame["setup_name"] == "micro_reclaim",
                micro_low - atr_value * config.scalp_stop_atr_buffer,
                recent_low - atr_value * config.stop_atr_buffer,
                ),
            ),
        ),
    )
    short_stop = np.where(
        frame["setup_name"] == "session_breakout",
        breakout_high + atr_value * config.stop_atr_buffer,
        np.where(
            frame["setup_name"] == "fvg_retest",
            frame["last_bearish_fvg_high"] + atr_value * config.stop_atr_buffer,
            np.where(
                frame["setup_name"] == "range_reversion",
                range_high + atr_value * config.range_stop_atr_buffer,
                np.where(
                frame["setup_name"] == "micro_reclaim",
                micro_high + atr_value * config.scalp_stop_atr_buffer,
                recent_high + atr_value * config.stop_atr_buffer,
                ),
            ),
        ),
    )
    frame["stop_loss"] = np.where(
        frame["setup_side"] == 1,
        long_stop,
        np.where(frame["setup_side"] == -1, short_stop, np.nan),
    )

    frame["risk_distance"] = (frame["entry_price"] - frame["stop_loss"]).abs()
    take_profit_rr_1 = np.where(
        frame["setup_name"] == "micro_reclaim",
        config.scalp_take_profit_rr_1,
        np.where(
            frame["setup_name"] == "range_reversion",
            config.range_take_profit_rr_1,
            config.take_profit_rr_1,
        ),
    )
    take_profit_rr_2 = np.where(
        frame["setup_name"] == "micro_reclaim",
        config.scalp_take_profit_rr_2,
        np.where(
            frame["setup_name"] == "range_reversion",
            config.range_take_profit_rr_2,
            config.take_profit_rr_2,
        ),
    )
    range_take_profit_1 = np.where(frame["setup_side"] == 1, range_mid, range_mid)
    range_take_profit_2 = np.where(
        frame["setup_side"] == 1,
        range_high - atr_value * 0.10,
        range_low + atr_value * 0.10,
    )
    frame["take_profit_1"] = np.where(
        frame["setup_name"] == "range_reversion",
        range_take_profit_1,
        np.where(
            frame["setup_side"] == 1,
            frame["entry_price"] + frame["risk_distance"] * take_profit_rr_1,
            np.where(
                frame["setup_side"] == -1,
                frame["entry_price"] - frame["risk_distance"] * take_profit_rr_1,
                np.nan,
            ),
        ),
    )
    frame["take_profit_2"] = np.where(
        frame["setup_name"] == "range_reversion",
        range_take_profit_2,
        np.where(
            frame["setup_side"] == 1,
            frame["entry_price"] + frame["risk_distance"] * take_profit_rr_2,
            np.where(
                frame["setup_side"] == -1,
                frame["entry_price"] - frame["risk_distance"] * take_profit_rr_2,
                np.nan,
            ),
        ),
    )
    frame["reward_to_risk"] = (
        (frame["take_profit_1"] - frame["entry_price"]).abs() / frame["risk_distance"].replace(0.0, np.nan)
    )
    frame["expiry_bars"] = np.where(
        frame["setup_name"] == "session_breakout",
        config.breakout_expiry_bars,
        np.where(
            frame["setup_name"] == "micro_reclaim",
            config.scalp_expiry_bars,
            np.where(
                frame["setup_name"] == "range_reversion",
                config.range_expiry_bars,
                config.default_expiry_bars,
            ),
        ),
    )
    frame["spread_to_risk"] = spread / frame["risk_distance"].replace(0.0, np.nan)
    min_rr_floor = np.where(
        frame["setup_name"] == "micro_reclaim",
        config.scalp_min_reward_to_risk,
        np.where(
            frame["setup_name"] == "range_reversion",
            config.range_min_reward_to_risk,
            config.min_reward_to_risk,
        ),
    )

    valid_candidate = (
        (frame["setup_side"] != 0)
        & (frame["risk_distance"] > 0.0)
        & (frame["reward_to_risk"] >= min_rr_floor)
        & (frame["spread_to_risk"] <= spread_limit)
        & (~frame["is_rollover_window"].astype(bool))
    )
    frame["is_candidate"] = valid_candidate.astype(int)
    frame.loc[frame["is_candidate"] == 0, "setup_side"] = 0
    frame.loc[frame["is_candidate"] == 0, "setup_name"] = "none"
    frame.loc[frame["is_candidate"] == 0, "setup_code"] = 0
    return frame


def label_candidates(candidate_frame: pd.DataFrame) -> pd.DataFrame:
    frame = candidate_frame.copy()
    n_rows = len(frame)
    labels = np.full(n_rows, np.nan)
    realized_r = np.full(n_rows, np.nan)
    exit_reason = np.array(["none"] * n_rows, dtype=object)
    exit_index = np.full(n_rows, -1, dtype=int)

    highs = frame["high"].to_numpy()
    lows = frame["low"].to_numpy()
    closes = frame["close"].to_numpy()
    timestamps = frame["timestamp"].to_numpy()
    sides = frame["setup_side"].to_numpy()
    entry = frame["entry_price"].to_numpy()
    stop = frame["stop_loss"].to_numpy()
    tp1 = frame["take_profit_1"].to_numpy()
    expiry = frame["expiry_bars"].fillna(0).astype(int).to_numpy()
    risk_distance = frame["risk_distance"].to_numpy()

    for idx in range(n_rows):
        if sides[idx] == 0 or not np.isfinite(entry[idx]) or risk_distance[idx] <= 0.0:
            continue

        end_idx = min(n_rows, idx + expiry[idx] + 1)
        label = 0
        realized = -1.0
        reason = "timeout"

        for future_idx in range(idx + 1, end_idx):
            hit_stop = lows[future_idx] <= stop[idx] if sides[idx] == 1 else highs[future_idx] >= stop[idx]
            hit_tp = highs[future_idx] >= tp1[idx] if sides[idx] == 1 else lows[future_idx] <= tp1[idx]

            if hit_stop and hit_tp:
                label = 0
                realized = -1.0
                reason = "ambiguous_bar"
                exit_index[idx] = future_idx
                break
            if hit_tp:
                label = 1
                realized = abs(tp1[idx] - entry[idx]) / risk_distance[idx]
                reason = "tp1"
                exit_index[idx] = future_idx
                break
            if hit_stop:
                label = 0
                realized = -1.0
                reason = "stop_loss"
                exit_index[idx] = future_idx
                break
        else:
            if end_idx > idx + 1:
                final_move = (closes[end_idx - 1] - entry[idx]) * sides[idx]
                realized = final_move / risk_distance[idx]
                label = int(realized > 0.25)
                reason = "timeout_positive" if label == 1 else "timeout_negative"
                exit_index[idx] = end_idx - 1

        labels[idx] = label
        realized_r[idx] = realized
        exit_reason[idx] = reason

    frame["target"] = labels
    frame["realized_r"] = realized_r
    frame["exit_reason"] = exit_reason
    frame["exit_index"] = exit_index
    frame["exit_timestamp"] = np.where(exit_index >= 0, timestamps[np.clip(exit_index, 0, n_rows - 1)], pd.NaT)
    return frame
