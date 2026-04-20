from __future__ import annotations

import numpy as np
import pandas as pd

from .config import ModelConfig
from .news import add_news_features, load_news_calendar


def ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def atr(frame: pd.DataFrame, period: int) -> pd.Series:
    high_low = frame["high"] - frame["low"]
    high_close = (frame["high"] - frame["close"].shift(1)).abs()
    low_close = (frame["low"] - frame["close"].shift(1)).abs()
    true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    return true_range.rolling(period).mean()


def adx_dmi(frame: pd.DataFrame, period: int) -> tuple[pd.Series, pd.Series, pd.Series]:
    up_move = frame["high"].diff()
    down_move = -frame["low"].diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0.0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0.0), down_move, 0.0)

    high_low = frame["high"] - frame["low"]
    high_close = (frame["high"] - frame["close"].shift(1)).abs()
    low_close = (frame["low"] - frame["close"].shift(1)).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)

    tr_n = tr.ewm(alpha=1.0 / period, adjust=False).mean().replace(0.0, np.nan)
    plus_dm_n = pd.Series(plus_dm, index=frame.index).ewm(alpha=1.0 / period, adjust=False).mean()
    minus_dm_n = pd.Series(minus_dm, index=frame.index).ewm(alpha=1.0 / period, adjust=False).mean()

    plus_di = 100.0 * (plus_dm_n / tr_n)
    minus_di = 100.0 * (minus_dm_n / tr_n)
    dx = 100.0 * ((plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan))
    adx = dx.ewm(alpha=1.0 / period, adjust=False).mean()
    return adx, plus_di, minus_di


def rsi(series: pd.Series, period: int) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0.0).rolling(period).mean()
    loss = (-delta.clip(upper=0.0)).rolling(period).mean()
    rs = gain / loss.replace(0.0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def bars_since_event(mask: pd.Series, fill_value: float = 999.0) -> pd.Series:
    positions = pd.Series(np.arange(len(mask), dtype=float), index=mask.index)
    last_seen = positions.where(mask.astype(bool)).ffill()
    age = positions - last_seen
    return age.fillna(fill_value)


def resample_ohlcv(frame: pd.DataFrame, rule: str) -> pd.DataFrame:
    resampled = (
        frame.set_index("timestamp")
        .resample(rule)
        .agg(
            {
                "open": "first",
                "high": "max",
                "low": "min",
                "close": "last",
                "tick_volume": "sum",
                "spread": "mean",
            }
        )
        .dropna(subset=["open", "high", "low", "close"])
    )
    return resampled.reset_index()


def add_context_features(
    base: pd.DataFrame,
    context: pd.DataFrame,
    prefix: str,
    fast: int,
    slow: int,
    structure_bars: int = 8,
) -> pd.DataFrame:
    context = context.copy()
    structure_bars = max(int(structure_bars), 3)
    context[f"{prefix}_ema_fast"] = ema(context["close"], fast)
    context[f"{prefix}_ema_slow"] = ema(context["close"], slow)
    context[f"{prefix}_trend_gap"] = context[f"{prefix}_ema_fast"] - context[f"{prefix}_ema_slow"]
    context[f"{prefix}_trend_gap_pct"] = context[f"{prefix}_trend_gap"] / context["close"].replace(0.0, np.nan)
    context[f"{prefix}_return_3"] = context["close"].pct_change(3)
    context[f"{prefix}_rolling_high"] = context["high"].rolling(structure_bars).max()
    context[f"{prefix}_rolling_low"] = context["low"].rolling(structure_bars).min()
    context[f"{prefix}_range_width"] = context[f"{prefix}_rolling_high"] - context[f"{prefix}_rolling_low"]
    context[f"{prefix}_range_position"] = (
        (context["close"] - context[f"{prefix}_rolling_low"]) / context[f"{prefix}_range_width"].replace(0.0, np.nan)
    )
    context[f"{prefix}_breakout_above"] = (
        context["close"] > context[f"{prefix}_rolling_high"].shift(1)
    ).astype(float)
    context[f"{prefix}_breakout_below"] = (
        context["close"] < context[f"{prefix}_rolling_low"].shift(1)
    ).astype(float)
    context = context[
        [
            "timestamp",
            f"{prefix}_trend_gap",
            f"{prefix}_trend_gap_pct",
            f"{prefix}_return_3",
            f"{prefix}_rolling_high",
            f"{prefix}_rolling_low",
            f"{prefix}_range_position",
            f"{prefix}_breakout_above",
            f"{prefix}_breakout_below",
        ]
    ]
    merged = pd.merge_asof(
        base.sort_values("timestamp"),
        context.sort_values("timestamp"),
        on="timestamp",
        direction="backward",
    )
    return merged


def add_pattern_features(frame: pd.DataFrame) -> pd.DataFrame:
    atr_value = frame["atr_14"].replace(0.0, np.nan)
    bullish_fvg_mask = frame["low"] > frame["high"].shift(2)
    bearish_fvg_mask = frame["high"] < frame["low"].shift(2)

    bullish_fvg_low = frame["high"].shift(2).where(bullish_fvg_mask)
    bullish_fvg_high = frame["low"].where(bullish_fvg_mask)
    bearish_fvg_low = frame["high"].where(bearish_fvg_mask)
    bearish_fvg_high = frame["low"].shift(2).where(bearish_fvg_mask)

    frame["last_bullish_fvg_low"] = bullish_fvg_low.ffill()
    frame["last_bullish_fvg_high"] = bullish_fvg_high.ffill()
    frame["last_bearish_fvg_low"] = bearish_fvg_low.ffill()
    frame["last_bearish_fvg_high"] = bearish_fvg_high.ffill()

    frame["bullish_fvg_gap_atr"] = ((bullish_fvg_high - bullish_fvg_low) / atr_value).fillna(0.0).clip(lower=0.0)
    frame["bearish_fvg_gap_atr"] = ((bearish_fvg_high - bearish_fvg_low) / atr_value).fillna(0.0).clip(lower=0.0)
    frame["recent_bullish_fvg_6"] = frame["bullish_fvg_gap_atr"].rolling(6).max().fillna(0.0)
    frame["recent_bearish_fvg_6"] = frame["bearish_fvg_gap_atr"].rolling(6).max().fillna(0.0)
    frame["bullish_fvg_age"] = bars_since_event(bullish_fvg_mask)
    frame["bearish_fvg_age"] = bars_since_event(bearish_fvg_mask)

    bullish_mid = (frame["last_bullish_fvg_low"] + frame["last_bullish_fvg_high"]) / 2.0
    bearish_mid = (frame["last_bearish_fvg_low"] + frame["last_bearish_fvg_high"]) / 2.0
    frame["distance_to_bullish_fvg_mid_atr"] = (
        (frame["close"] - bullish_mid) / atr_value
    ).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    frame["distance_to_bearish_fvg_mid_atr"] = (
        (frame["close"] - bearish_mid) / atr_value
    ).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    frame["in_bullish_fvg"] = (
        frame["close"].ge(frame["last_bullish_fvg_low"]) & frame["close"].le(frame["last_bullish_fvg_high"])
    ).astype(float)
    frame["in_bearish_fvg"] = (
        frame["close"].ge(frame["last_bearish_fvg_low"]) & frame["close"].le(frame["last_bearish_fvg_high"])
    ).astype(float)
    frame["impulse_body_atr"] = ((frame["close"] - frame["open"]) / atr_value).replace([np.inf, -np.inf], np.nan)
    frame["displacement_3_atr"] = ((frame["close"] - frame["close"].shift(3)) / atr_value).replace(
        [np.inf, -np.inf],
        np.nan,
    )
    return frame


def add_chaos_features(frame: pd.DataFrame) -> pd.DataFrame:
    atr_value = frame["atr_14"].replace(0.0, np.nan)
    prev_close = frame["close"].shift(1)

    frame["open_gap_atr"] = ((frame["open"] - prev_close) / atr_value).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    frame["gap_abs_atr"] = frame["open_gap_atr"].abs()
    frame["gap_up_atr"] = frame["open_gap_atr"].clip(lower=0.0)
    frame["gap_down_atr"] = (-frame["open_gap_atr"]).clip(lower=0.0)
    frame["jump_abs_atr"] = ((frame["close"] - prev_close).abs() / atr_value).replace([np.inf, -np.inf], np.nan).fillna(0.0)

    body_abs = frame["body_abs"].replace(0.0, np.nan)
    wick_total = frame["upper_wick"] + frame["lower_wick"]
    frame["upper_wick_to_body"] = (frame["upper_wick"] / body_abs).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    frame["lower_wick_to_body"] = (frame["lower_wick"] / body_abs).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    frame["wick_to_body_ratio"] = (wick_total / body_abs).replace([np.inf, -np.inf], np.nan).fillna(0.0)

    body_atr_abs = (frame["body_abs"] / atr_value).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    wick_total_atr = (wick_total / atr_value).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    body_baseline = body_atr_abs.rolling(96, min_periods=24).median().fillna(body_atr_abs.expanding().median())
    wick_baseline = wick_total_atr.rolling(96, min_periods=24).median().fillna(wick_total_atr.expanding().median())
    frame["abnormal_body_flag"] = (body_atr_abs > (body_baseline * 1.80)).astype(float)
    frame["abnormal_wick_flag"] = (wick_total_atr > (wick_baseline * 1.80)).astype(float)

    minutes_to_next = frame.get("minutes_to_next_news", pd.Series(9999.0, index=frame.index)).clip(lower=0.0)
    news_proximity = (1.0 - (minutes_to_next / 60.0).clip(lower=0.0, upper=1.0)).fillna(0.0)
    news_component = (
        frame.get("high_impact_news_window", pd.Series(0.0, index=frame.index)).fillna(0.0) * 1.00
        + frame.get("medium_impact_news_window", pd.Series(0.0, index=frame.index)).fillna(0.0) * 0.60
        + (frame.get("news_risk_score", pd.Series(0.0, index=frame.index)).fillna(0.0).clip(lower=0.0, upper=3.0) / 3.0)
        * 0.80
        + news_proximity * 0.40
    )

    volatility_shock = frame.get("volatility_shock_proxy", pd.Series(1.0, index=frame.index)).fillna(1.0)
    spread_shock = frame.get("spread_shock_proxy", pd.Series(1.0, index=frame.index)).fillna(1.0)
    shock_component = (
        (volatility_shock - 1.0).clip(lower=0.0) * 0.70
        + (spread_shock - 1.0).clip(lower=0.0) * 0.70
    )

    candle_component = (
        (body_atr_abs - 1.20).clip(lower=0.0) * 0.45
        + (frame["wick_to_body_ratio"] - 2.00).clip(lower=0.0) * 0.25
        + frame["gap_abs_atr"] * 0.65
        + frame["jump_abs_atr"] * 0.45
        + frame["abnormal_body_flag"] * 0.60
        + frame["abnormal_wick_flag"] * 0.45
    )

    frame["chaos_score"] = (news_component + shock_component + candle_component).clip(lower=0.0)
    frame["chaos_state"] = (frame["chaos_score"] >= 1.50).astype(float)
    frame["chaos_level_code"] = np.select(
        [frame["chaos_score"] >= 2.40, frame["chaos_score"] >= 1.50],
        [2.0, 1.0],
        default=0.0,
    )
    return frame


def add_sideway_confirmation_features(frame: pd.DataFrame) -> pd.DataFrame:
    range_low_prev = frame["rolling_low_24"].shift(1)
    range_high_prev = frame["rolling_high_24"].shift(1)
    range_width_prev = (range_high_prev - range_low_prev).replace(0.0, np.nan)
    lower_zone_ceiling = range_low_prev + (range_width_prev * 0.25)
    upper_zone_floor = range_high_prev - (range_width_prev * 0.25)

    bullish_body = frame["close"] > frame["open"]
    bearish_body = frame["close"] < frame["open"]

    frame["near_range_low_zone"] = (
        (frame["low"] <= lower_zone_ceiling) | (frame["close"] <= lower_zone_ceiling)
    ).astype(float)
    frame["near_range_high_zone"] = (
        (frame["high"] >= upper_zone_floor) | (frame["close"] >= upper_zone_floor)
    ).astype(float)

    frame["bullish_rejection"] = (
        bullish_body
        & (frame["close_to_low"] > 0.62)
        & (frame["lower_wick"] >= frame["body_abs"] * 1.10)
        & (frame["wick_balance"] > 0.12)
        & (frame["body_to_range"] > 0.18)
    ).astype(float)
    frame["bearish_rejection"] = (
        bearish_body
        & (frame["close_to_high"] > 0.62)
        & (frame["upper_wick"] >= frame["body_abs"] * 1.10)
        & (frame["wick_balance"] < -0.12)
        & (frame["body_to_range"] > 0.18)
    ).astype(float)

    frame["sweep_low_reclaim"] = (
        (frame["low"] < range_low_prev)
        & (frame["close"] > range_low_prev)
        & (frame["close_to_low"] > 0.55)
    ).astype(float)
    frame["sweep_high_reclaim"] = (
        (frame["high"] > range_high_prev)
        & (frame["close"] < range_high_prev)
        & (frame["close_to_high"] > 0.55)
    ).astype(float)

    prev_open = frame["open"].shift(1)
    prev_close = frame["close"].shift(1)
    prev_range_low = frame["rolling_low_24"].shift(2)
    prev_range_high = frame["rolling_high_24"].shift(2)

    bullish_engulfing = (
        bullish_body
        & (prev_close < prev_open)
        & (frame["open"] <= prev_close)
        & (frame["close"] >= prev_open)
    )
    bearish_engulfing = (
        bearish_body
        & (prev_close > prev_open)
        & (frame["open"] >= prev_close)
        & (frame["close"] <= prev_open)
    )
    frame["bullish_engulfing_near_low"] = (bullish_engulfing & (frame["near_range_low_zone"] == 1.0)).astype(float)
    frame["bearish_engulfing_near_high"] = (bearish_engulfing & (frame["near_range_high_zone"] == 1.0)).astype(float)

    frame["bullish_false_breakout"] = (
        (prev_close < prev_range_low)
        & (frame["close"] > range_low_prev)
        & bullish_body
        & (frame["close_to_low"] > 0.55)
    ).astype(float)
    frame["bearish_false_breakout"] = (
        (prev_close > prev_range_high)
        & (frame["close"] < range_high_prev)
        & bearish_body
        & (frame["close_to_high"] > 0.55)
    ).astype(float)

    frame["long_sideway_confirmation_count"] = (
        frame["bullish_rejection"]
        + frame["sweep_low_reclaim"]
        + frame["bullish_false_breakout"]
        + frame["bullish_engulfing_near_low"]
    )
    frame["short_sideway_confirmation_count"] = (
        frame["bearish_rejection"]
        + frame["sweep_high_reclaim"]
        + frame["bearish_false_breakout"]
        + frame["bearish_engulfing_near_high"]
    )
    frame["long_sideway_confirmation"] = (frame["long_sideway_confirmation_count"] >= 1.0).astype(float)
    frame["short_sideway_confirmation"] = (frame["short_sideway_confirmation_count"] >= 1.0).astype(float)
    return frame


def add_chart_pattern_features(frame: pd.DataFrame, structure_lookback: int) -> pd.DataFrame:
    lookback = max(int(structure_lookback), 8)
    atr_value = frame["atr_14"].replace(0.0, np.nan)
    upper_now = frame["rolling_high_24"]
    lower_now = frame["rolling_low_24"]
    upper_prev = upper_now.shift(lookback)
    lower_prev = lower_now.shift(lookback)
    width_now = (upper_now - lower_now).replace(0.0, np.nan)
    width_prev = (upper_prev - lower_prev).replace(0.0, np.nan)

    frame["pattern_upper_slope_atr"] = ((upper_now - upper_prev) / (atr_value * lookback)).replace(
        [np.inf, -np.inf],
        np.nan,
    )
    frame["pattern_lower_slope_atr"] = ((lower_now - lower_prev) / (atr_value * lookback)).replace(
        [np.inf, -np.inf],
        np.nan,
    )
    frame["pattern_width_ratio"] = (width_now / width_prev).replace([np.inf, -np.inf], np.nan)
    frame["pattern_boundary_symmetry"] = (
        frame["pattern_upper_slope_atr"] - frame["pattern_lower_slope_atr"]
    ).abs()
    frame["pattern_compression"] = (1.0 - frame["pattern_width_ratio"]).clip(-2.0, 2.0)

    stable_width = frame["pattern_width_ratio"].between(0.78, 1.25)
    shrinking_width = frame["pattern_width_ratio"] < 0.92
    expanding_width = frame["pattern_width_ratio"] > 1.08

    frame["pattern_range_box"] = (
        frame["pattern_upper_slope_atr"].abs().lt(0.04)
        & frame["pattern_lower_slope_atr"].abs().lt(0.04)
        & stable_width
    ).astype(float)
    frame["pattern_ascending_channel"] = (
        frame["pattern_upper_slope_atr"].gt(0.05)
        & frame["pattern_lower_slope_atr"].gt(0.05)
        & frame["pattern_boundary_symmetry"].lt(0.08)
        & stable_width
    ).astype(float)
    frame["pattern_descending_channel"] = (
        frame["pattern_upper_slope_atr"].lt(-0.05)
        & frame["pattern_lower_slope_atr"].lt(-0.05)
        & frame["pattern_boundary_symmetry"].lt(0.08)
        & stable_width
    ).astype(float)
    frame["pattern_ascending_triangle"] = (
        frame["pattern_upper_slope_atr"].abs().lt(0.04)
        & frame["pattern_lower_slope_atr"].gt(0.05)
        & shrinking_width
    ).astype(float)
    frame["pattern_descending_triangle"] = (
        frame["pattern_upper_slope_atr"].lt(-0.05)
        & frame["pattern_lower_slope_atr"].abs().lt(0.04)
        & shrinking_width
    ).astype(float)
    frame["pattern_compression_triangle"] = (
        frame["pattern_upper_slope_atr"].lt(-0.04)
        & frame["pattern_lower_slope_atr"].gt(0.04)
        & shrinking_width
    ).astype(float)
    frame["pattern_broadening"] = (
        frame["pattern_upper_slope_atr"].gt(0.03)
        & frame["pattern_lower_slope_atr"].lt(-0.03)
        & expanding_width
    ).astype(float)
    frame["pattern_trend_stair_up"] = (
        frame["trend_pressure"].gt(1.10)
        & frame["pattern_lower_slope_atr"].gt(0.04)
        & frame["pattern_upper_slope_atr"].gt(0.04)
        & frame["ema_gap_atr"].gt(0.18)
    ).astype(float)
    frame["pattern_trend_stair_down"] = (
        frame["trend_pressure"].lt(-1.10)
        & frame["pattern_lower_slope_atr"].lt(-0.04)
        & frame["pattern_upper_slope_atr"].lt(-0.04)
        & frame["ema_gap_atr"].lt(-0.18)
    ).astype(float)

    frame["chart_pattern"] = np.select(
        [
            frame["pattern_ascending_triangle"] == 1.0,
            frame["pattern_descending_triangle"] == 1.0,
            frame["pattern_compression_triangle"] == 1.0,
            frame["pattern_broadening"] == 1.0,
            frame["pattern_ascending_channel"] == 1.0,
            frame["pattern_descending_channel"] == 1.0,
            frame["pattern_trend_stair_up"] == 1.0,
            frame["pattern_trend_stair_down"] == 1.0,
            frame["pattern_range_box"] == 1.0,
        ],
        [
            "ascending_triangle",
            "descending_triangle",
            "compression_triangle",
            "broadening",
            "ascending_channel",
            "descending_channel",
            "trend_stair_up",
            "trend_stair_down",
            "range_box",
        ],
        default="other",
    )
    frame["chart_pattern_code"] = pd.Series(frame["chart_pattern"]).map(
        {
            "other": 0,
            "range_box": 1,
            "ascending_channel": 2,
            "descending_channel": 3,
            "ascending_triangle": 4,
            "descending_triangle": 5,
            "compression_triangle": 6,
            "broadening": 7,
            "trend_stair_up": 8,
            "trend_stair_down": 9,
        }
    ).fillna(0.0)
    frame["long_pattern_alignment_score"] = (
        (frame["pattern_trend_stair_up"] * 1.20)
        + (frame["pattern_ascending_channel"] * 0.95)
        + (frame["pattern_ascending_triangle"] * 0.90)
        + (frame["pattern_compression_triangle"] * 0.55)
        + (frame["pattern_range_box"] * 0.20)
    )
    frame["short_pattern_alignment_score"] = (
        (frame["pattern_trend_stair_down"] * 1.20)
        + (frame["pattern_descending_channel"] * 0.95)
        + (frame["pattern_descending_triangle"] * 0.90)
        + (frame["pattern_compression_triangle"] * 0.55)
        + (frame["pattern_range_box"] * 0.20)
    )
    frame["range_pattern_alignment_score"] = (
        (frame["pattern_range_box"] * 1.00)
        + (frame["pattern_broadening"] * 0.15)
        + (frame["pattern_compression_triangle"] * 0.10)
    )
    return frame


def add_market_structure_features(frame: pd.DataFrame, config: ModelConfig) -> pd.DataFrame:
    fast = max(int(config.structure_fast_window), 4)
    slow = max(int(config.structure_slow_window), fast + 4)
    atr_value = frame["atr_14"].replace(0.0, np.nan)

    rolling_high_fast = frame["high"].rolling(fast).max()
    rolling_low_fast = frame["low"].rolling(fast).min()
    rolling_high_slow = frame["high"].rolling(slow).max()
    rolling_low_slow = frame["low"].rolling(slow).min()

    prev_fast_high = rolling_high_fast.shift(1)
    prev_fast_low = rolling_low_fast.shift(1)
    prev_slow_high = rolling_high_slow.shift(1)
    prev_slow_low = rolling_low_slow.shift(1)

    frame["distance_to_structure_high_fast_atr"] = (
        (prev_fast_high - frame["close"]) / atr_value
    ).replace([np.inf, -np.inf], np.nan)
    frame["distance_to_structure_low_fast_atr"] = (
        (frame["close"] - prev_fast_low) / atr_value
    ).replace([np.inf, -np.inf], np.nan)
    frame["distance_to_structure_high_slow_atr"] = (
        (prev_slow_high - frame["close"]) / atr_value
    ).replace([np.inf, -np.inf], np.nan)
    frame["distance_to_structure_low_slow_atr"] = (
        (frame["close"] - prev_slow_low) / atr_value
    ).replace([np.inf, -np.inf], np.nan)

    frame["structure_break_up_fast"] = (frame["close"] > prev_fast_high).astype(float)
    frame["structure_break_down_fast"] = (frame["close"] < prev_fast_low).astype(float)
    frame["structure_break_up_slow"] = (frame["close"] > prev_slow_high).astype(float)
    frame["structure_break_down_slow"] = (frame["close"] < prev_slow_low).astype(float)
    frame["liquidity_sweep_high_fast"] = (
        (frame["high"] > prev_fast_high) & (frame["close"] < prev_fast_high)
    ).astype(float)
    frame["liquidity_sweep_low_fast"] = (
        (frame["low"] < prev_fast_low) & (frame["close"] > prev_fast_low)
    ).astype(float)

    equal_tolerance = atr_value * config.structure_liquidity_tolerance_atr
    frame["equal_high_cluster"] = (
        (frame["rolling_high_12"].shift(1) - frame["rolling_high_24"].shift(1)).abs() <= equal_tolerance
    ).astype(float)
    frame["equal_low_cluster"] = (
        (frame["rolling_low_12"].shift(1) - frame["rolling_low_24"].shift(1)).abs() <= equal_tolerance
    ).astype(float)

    session_name = pd.Series(
        np.select(
            [frame["is_london"] == 1.0, frame["is_new_york"] == 1.0, frame["is_asia"] == 1.0],
            ["london", "new_york", "asia"],
            default="other",
        ),
        index=frame.index,
    )
    session_key = frame["timestamp"].dt.strftime("%Y-%m-%d") + "_" + session_name
    session_high_so_far = frame.groupby(session_key, sort=False)["high"].cummax()
    session_low_so_far = frame.groupby(session_key, sort=False)["low"].cummin()
    prev_session_high = session_high_so_far.groupby(session_key, sort=False).shift(1)
    prev_session_low = session_low_so_far.groupby(session_key, sort=False).shift(1)
    session_width_prev = (prev_session_high - prev_session_low).replace(0.0, np.nan)

    frame["distance_to_session_high_atr"] = (
        (prev_session_high - frame["close"]) / atr_value
    ).replace([np.inf, -np.inf], np.nan)
    frame["distance_to_session_low_atr"] = (
        (frame["close"] - prev_session_low) / atr_value
    ).replace([np.inf, -np.inf], np.nan)
    frame["session_position"] = (
        (frame["close"] - prev_session_low) / session_width_prev
    ).replace([np.inf, -np.inf], np.nan)
    frame["session_breakout_above"] = (frame["close"] > prev_session_high).astype(float)
    frame["session_breakout_below"] = (frame["close"] < prev_session_low).astype(float)
    frame["session_sweep_high"] = (
        (frame["high"] > prev_session_high) & (frame["close"] < prev_session_high)
    ).astype(float)
    frame["session_sweep_low"] = (
        (frame["low"] < prev_session_low) & (frame["close"] > prev_session_low)
    ).astype(float)

    day_key = frame["timestamp"].dt.strftime("%Y-%m-%d")
    day_high_so_far = frame.groupby(day_key, sort=False)["high"].cummax()
    day_low_so_far = frame.groupby(day_key, sort=False)["low"].cummin()
    prev_day_high = day_high_so_far.groupby(day_key, sort=False).shift(1)
    prev_day_low = day_low_so_far.groupby(day_key, sort=False).shift(1)

    frame["distance_to_day_high_atr"] = (
        (prev_day_high - frame["close"]) / atr_value
    ).replace([np.inf, -np.inf], np.nan)
    frame["distance_to_day_low_atr"] = (
        (frame["close"] - prev_day_low) / atr_value
    ).replace([np.inf, -np.inf], np.nan)
    frame["day_breakout_above"] = (frame["close"] > prev_day_high).astype(float)
    frame["day_breakout_below"] = (frame["close"] < prev_day_low).astype(float)
    frame["day_sweep_high"] = (
        (frame["high"] > prev_day_high) & (frame["close"] < prev_day_high)
    ).astype(float)
    frame["day_sweep_low"] = (
        (frame["low"] < prev_day_low) & (frame["close"] > prev_day_low)
    ).astype(float)

    frame["long_structure_score"] = (
        (frame["structure_break_up_fast"] * 0.80)
        + (frame["structure_break_up_slow"] * 1.00)
        + (frame["liquidity_sweep_low_fast"] * 0.90)
        + (frame["session_breakout_above"] * 0.55)
        + (frame["session_sweep_low"] * 0.70)
        + (frame["day_sweep_low"] * 0.65)
        + (frame["equal_low_cluster"] * 0.20)
    )
    frame["short_structure_score"] = (
        (frame["structure_break_down_fast"] * 0.80)
        + (frame["structure_break_down_slow"] * 1.00)
        + (frame["liquidity_sweep_high_fast"] * 0.90)
        + (frame["session_breakout_below"] * 0.55)
        + (frame["session_sweep_high"] * 0.70)
        + (frame["day_sweep_high"] * 0.65)
        + (frame["equal_high_cluster"] * 0.20)
    )
    return frame


def add_regime_features(frame: pd.DataFrame) -> pd.DataFrame:
    frame["regime_sideway"] = (
        frame["range_width_24_atr"].between(2.0, 8.5)
        & frame["atr_regime_48"].between(0.65, 1.20)
        & (frame["ema_gap_atr"].abs() < 0.55)
        & (frame["m15_trend_gap_atr"].abs() < 0.85)
        & (frame["h4_trend_gap_atr"].abs() < 1.00)
        & (frame["d1_trend_gap_atr"].abs() < 1.15)
        & (frame["trend_pressure"].abs() < 1.10)
    ).astype(float)
    frame["regime_trend_up"] = (
        (frame["trend_pressure"] > 1.00)
        & (frame["ema_gap_atr"] > 0.20)
        & (frame["m15_trend_gap_atr"] > 0.10)
        & (frame["h1_trend_gap_atr"] > -0.05)
        & (frame["h4_trend_gap_atr"] > -0.05)
        & (frame["d1_trend_gap_atr"] > -0.10)
    ).astype(float)
    frame["regime_trend_down"] = (
        (frame["trend_pressure"] < -1.00)
        & (frame["ema_gap_atr"] < -0.20)
        & (frame["m15_trend_gap_atr"] < -0.10)
        & (frame["h1_trend_gap_atr"] < 0.05)
        & (frame["h4_trend_gap_atr"] < 0.05)
        & (frame["d1_trend_gap_atr"] < 0.10)
    ).astype(float)
    frame["regime_transition"] = (
        (frame["regime_sideway"] == 0.0)
        & (frame["regime_trend_up"] == 0.0)
        & (frame["regime_trend_down"] == 0.0)
    ).astype(float)
    frame["market_regime"] = np.select(
        [
            frame["regime_sideway"] == 1.0,
            frame["regime_trend_up"] == 1.0,
            frame["regime_trend_down"] == 1.0,
        ],
        ["sideway", "trend_up", "trend_down"],
        default="transition",
    )
    frame["market_regime_code"] = pd.Series(frame["market_regime"]).map(
        {"transition": 0, "sideway": 1, "trend_up": 2, "trend_down": 3}
    ).to_numpy()
    return frame


def add_sequence_features(frame: pd.DataFrame, lookback: int) -> pd.DataFrame:
    atr_value = frame["atr_14"].replace(0.0, np.nan)
    candle_body_atr = (frame["close"] - frame["open"]) / atr_value
    upper_wick_atr = frame["upper_wick"] / atr_value
    lower_wick_atr = frame["lower_wick"] / atr_value
    full_range_atr = frame["range_abs"] / atr_value
    close_delta_atr = (frame["close"] - frame["close"].shift(1)) / atr_value
    high_delta_atr = (frame["high"] - frame["high"].shift(1)) / atr_value
    low_delta_atr = (frame["low"] - frame["low"].shift(1)) / atr_value

    sequence_columns: dict[str, pd.Series] = {}
    for lag in range(lookback):
        suffix = f"_lag_{lag}"
        sequence_columns[f"body_atr{suffix}"] = candle_body_atr.shift(lag)
        sequence_columns[f"upper_wick_atr{suffix}"] = upper_wick_atr.shift(lag)
        sequence_columns[f"lower_wick_atr{suffix}"] = lower_wick_atr.shift(lag)
        sequence_columns[f"range_atr{suffix}"] = full_range_atr.shift(lag)
        sequence_columns[f"close_delta_atr{suffix}"] = close_delta_atr.shift(lag)
        sequence_columns[f"high_delta_atr{suffix}"] = high_delta_atr.shift(lag)
        sequence_columns[f"low_delta_atr{suffix}"] = low_delta_atr.shift(lag)
        sequence_columns[f"close_to_low{suffix}"] = frame["close_to_low"].shift(lag)
        sequence_columns[f"close_to_high{suffix}"] = frame["close_to_high"].shift(lag)
        sequence_columns[f"body_to_range{suffix}"] = frame["body_to_range"].shift(lag)

    sequence_columns["inside_bar"] = (
        (frame["high"] <= frame["high"].shift(1)) & (frame["low"] >= frame["low"].shift(1))
    ).astype(float)
    sequence_columns["outside_bar"] = (
        (frame["high"] >= frame["high"].shift(1)) & (frame["low"] <= frame["low"].shift(1))
    ).astype(float)
    sequence_columns["higher_high"] = (frame["high"] > frame["high"].shift(1)).astype(float)
    sequence_columns["lower_low"] = (frame["low"] < frame["low"].shift(1)).astype(float)
    return pd.concat([frame, pd.DataFrame(sequence_columns, index=frame.index)], axis=1)


def build_feature_frame(bars: pd.DataFrame, config: ModelConfig) -> pd.DataFrame:
    frame = bars.copy()
    frame["return_1"] = frame["close"].pct_change(1)
    frame["return_3"] = frame["close"].pct_change(3)
    frame["return_6"] = frame["close"].pct_change(6)
    frame["return_12"] = frame["close"].pct_change(12)
    frame["return_24"] = frame["close"].pct_change(24)
    frame["log_return_1"] = np.log(frame["close"]).diff()
    frame["range_abs"] = frame["high"] - frame["low"]
    frame["body_abs"] = (frame["close"] - frame["open"]).abs()
    frame["upper_wick"] = frame["high"] - frame[["open", "close"]].max(axis=1)
    frame["lower_wick"] = frame[["open", "close"]].min(axis=1) - frame["low"]
    frame["range_pct"] = frame["range_abs"] / frame["close"].replace(0.0, np.nan)
    frame["body_to_range"] = frame["body_abs"] / frame["range_abs"].replace(0.0, np.nan)
    frame["close_to_high"] = (frame["high"] - frame["close"]) / frame["range_abs"].replace(0.0, np.nan)
    frame["close_to_low"] = (frame["close"] - frame["low"]) / frame["range_abs"].replace(0.0, np.nan)
    frame["wick_balance"] = (frame["lower_wick"] - frame["upper_wick"]) / frame["range_abs"].replace(0.0, np.nan)

    frame["ema_fast"] = ema(frame["close"], config.m5_fast_ema)
    frame["ema_slow"] = ema(frame["close"], config.m5_slow_ema)
    frame["ema_gap"] = frame["ema_fast"] - frame["ema_slow"]
    frame["ema_gap_pct"] = frame["ema_gap"] / frame["close"].replace(0.0, np.nan)
    frame["atr_14"] = atr(frame, config.atr_period)
    frame["adx_14"], frame["plus_di_14"], frame["minus_di_14"] = adx_dmi(frame, config.atr_period)
    frame["dmi_spread_14"] = frame["plus_di_14"] - frame["minus_di_14"]
    frame["atr_pct"] = frame["atr_14"] / frame["close"].replace(0.0, np.nan)
    frame["body_abs_atr"] = frame["body_abs"] / frame["atr_14"].replace(0.0, np.nan)
    frame["rsi_14"] = rsi(frame["close"], config.rsi_period)
    frame["ema_fast_slope_3"] = frame["ema_fast"].diff(3) / frame["atr_14"].replace(0.0, np.nan)
    frame["ema_slow_slope_3"] = frame["ema_slow"].diff(3) / frame["atr_14"].replace(0.0, np.nan)
    frame["rsi_delta_3"] = frame["rsi_14"].diff(3)
    frame["volatility_12"] = frame["log_return_1"].rolling(12).std()
    frame["volatility_24"] = frame["log_return_1"].rolling(24).std()
    frame["volatility_48"] = frame["log_return_1"].rolling(48).std()
    frame["range_3"] = frame["range_abs"].rolling(3).sum()
    frame["range_6"] = frame["range_abs"].rolling(6).sum()
    frame["range_12"] = frame["range_abs"].rolling(12).sum()
    frame["rolling_high_12"] = frame["high"].rolling(12).max()
    frame["rolling_low_12"] = frame["low"].rolling(12).min()
    frame["rolling_high_24"] = frame["high"].rolling(config.range_lookback_bars).max()
    frame["rolling_low_24"] = frame["low"].rolling(config.range_lookback_bars).min()
    frame["range_width_24"] = frame["rolling_high_24"] - frame["rolling_low_24"]
    frame["range_mid_24"] = (frame["rolling_high_24"] + frame["rolling_low_24"]) / 2.0
    frame["range_width_24_atr"] = frame["range_width_24"] / frame["atr_14"].replace(0.0, np.nan)
    frame["range_position_24"] = (
        (frame["close"] - frame["rolling_low_24"]) / frame["range_width_24"].replace(0.0, np.nan)
    )
    frame["breakout_above_12"] = (frame["close"] > frame["rolling_high_12"].shift(1)).astype(float)
    frame["breakout_below_12"] = (frame["close"] < frame["rolling_low_12"].shift(1)).astype(float)
    frame["pullback_depth_fast"] = (frame["ema_fast"] - frame["close"]) / frame["atr_14"].replace(0.0, np.nan)
    frame["pullback_depth_slow"] = (frame["ema_slow"] - frame["close"]) / frame["atr_14"].replace(0.0, np.nan)
    frame["distance_to_high_12_atr"] = (
        (frame["rolling_high_12"].shift(1) - frame["close"]) / frame["atr_14"].replace(0.0, np.nan)
    )
    frame["distance_to_low_12_atr"] = (
        (frame["close"] - frame["rolling_low_12"].shift(1)) / frame["atr_14"].replace(0.0, np.nan)
    )
    frame["distance_to_range_low_24_atr"] = (
        (frame["close"] - frame["rolling_low_24"].shift(1)) / frame["atr_14"].replace(0.0, np.nan)
    )
    frame["distance_to_range_high_24_atr"] = (
        (frame["rolling_high_24"].shift(1) - frame["close"]) / frame["atr_14"].replace(0.0, np.nan)
    )
    frame["distance_to_range_mid_24_atr"] = (
        (frame["close"] - frame["range_mid_24"].shift(1)) / frame["atr_14"].replace(0.0, np.nan)
    )
    frame = add_sideway_confirmation_features(frame)
    frame["spread_to_atr"] = (frame["spread"] / frame["atr_14"].replace(0.0, np.nan)).fillna(0.0)
    frame["spread_z_48"] = (
        (frame["spread"] - frame["spread"].rolling(48).mean())
        / frame["spread"].rolling(48).std().replace(0.0, np.nan)
    ).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    frame["spread_ratio_12"] = (
        frame["spread"] / frame["spread"].rolling(12).mean().replace(0.0, np.nan)
    ).replace([np.inf, -np.inf], np.nan).fillna(1.0)
    frame["tick_volume_z_48"] = (
        (frame["tick_volume"] - frame["tick_volume"].rolling(48).mean())
        / frame["tick_volume"].rolling(48).std().replace(0.0, np.nan)
    ).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    frame["volume_ratio_12"] = (
        frame["tick_volume"] / frame["tick_volume"].rolling(12).mean().replace(0.0, np.nan)
    ).replace([np.inf, -np.inf], np.nan).fillna(1.0)
    frame["volume_ratio_48"] = (
        frame["tick_volume"] / frame["tick_volume"].rolling(48).mean().replace(0.0, np.nan)
    ).replace([np.inf, -np.inf], np.nan).fillna(1.0)
    frame["atr_regime_48"] = frame["atr_14"] / frame["atr_14"].rolling(48).mean().replace(0.0, np.nan)
    frame["close_vs_prev_high_atr"] = (frame["close"] - frame["high"].shift(1)) / frame["atr_14"].replace(0.0, np.nan)
    frame["close_vs_prev_low_atr"] = (frame["close"] - frame["low"].shift(1)) / frame["atr_14"].replace(0.0, np.nan)
    frame["close_outside_ema_envelope_atr"] = (
        (frame["close"] - frame[["ema_fast", "ema_slow"]].mean(axis=1)).abs() / frame["atr_14"].replace(0.0, np.nan)
    )
    frame["hour_utc"] = frame["timestamp"].dt.hour
    frame["is_asia"] = frame["hour_utc"].between(0, 6).astype(float)
    frame["is_london"] = frame["hour_utc"].between(7, 11).astype(float)
    frame["is_new_york"] = frame["hour_utc"].between(12, 17).astype(float)
    frame["is_session_open"] = frame["hour_utc"].isin([7, 8, 12, 13]).astype(float)
    frame["is_rollover_window"] = frame["hour_utc"].isin([21, 22, 23]).astype(float)

    news_calendar = load_news_calendar(config.news_calendar_path)
    frame = add_news_features(
        frame,
        news_calendar,
        pre_minutes=config.news_pre_minutes,
        post_minutes=config.news_post_minutes,
    )
    frame["volatility_shock_proxy"] = (
        frame["volatility_12"] / frame["volatility_48"].replace(0.0, np.nan)
    ).replace([np.inf, -np.inf], np.nan)
    frame["spread_shock_proxy"] = frame["spread_ratio_12"]
    frame["news_or_shock_mode"] = (
        (frame["high_impact_news_window"] == 1.0)
        | (frame["medium_impact_news_window"] == 1.0)
        | (frame["volatility_shock_proxy"] > 1.60)
        | (frame["spread_shock_proxy"] > 1.40)
    ).astype(float)

    m15 = resample_ohlcv(frame, "15min")
    h1 = resample_ohlcv(frame, "1h")
    h4 = resample_ohlcv(frame, "4h")
    d1 = resample_ohlcv(frame, "1d")
    frame = add_context_features(frame, m15, "m15", config.m15_fast_ema, config.m15_slow_ema, structure_bars=12)
    frame = add_context_features(frame, h1, "h1", config.h1_fast_ema, config.h1_slow_ema, structure_bars=10)
    frame = add_context_features(frame, h4, "h4", config.h4_fast_ema, config.h4_slow_ema, structure_bars=8)
    frame = add_context_features(frame, d1, "d1", config.d1_fast_ema, config.d1_slow_ema, structure_bars=5)

    frame["trend_alignment_long"] = (
        (frame["ema_gap"] > 0) & (frame["m15_trend_gap"] > 0) & (frame["h1_trend_gap"] > 0)
    ).astype(float)
    frame["trend_alignment_short"] = (
        (frame["ema_gap"] < 0) & (frame["m15_trend_gap"] < 0) & (frame["h1_trend_gap"] < 0)
    ).astype(float)
    frame["trend_pressure"] = (
        (frame["ema_gap_pct"] * 1.5) + frame["m15_trend_gap_pct"] + (frame["h1_trend_gap_pct"] * 0.75)
    ) / frame["atr_pct"].replace(0.0, np.nan)
    frame["ema_gap_atr"] = frame["ema_gap"] / frame["atr_14"].replace(0.0, np.nan)
    frame["m15_trend_gap_atr"] = frame["m15_trend_gap"] / frame["atr_14"].replace(0.0, np.nan)
    frame["h1_trend_gap_atr"] = frame["h1_trend_gap"] / frame["atr_14"].replace(0.0, np.nan)
    frame["h4_trend_gap_atr"] = frame["h4_trend_gap"] / frame["atr_14"].replace(0.0, np.nan)
    frame["d1_trend_gap_atr"] = frame["d1_trend_gap"] / frame["atr_14"].replace(0.0, np.nan)
    frame["distance_to_h4_high_atr"] = (
        (frame["h4_rolling_high"] - frame["close"]) / frame["atr_14"].replace(0.0, np.nan)
    )
    frame["distance_to_h4_low_atr"] = (
        (frame["close"] - frame["h4_rolling_low"]) / frame["atr_14"].replace(0.0, np.nan)
    )
    frame["distance_to_d1_high_atr"] = (
        (frame["d1_rolling_high"] - frame["close"]) / frame["atr_14"].replace(0.0, np.nan)
    )
    frame["distance_to_d1_low_atr"] = (
        (frame["close"] - frame["d1_rolling_low"]) / frame["atr_14"].replace(0.0, np.nan)
    )
    frame["higher_tf_alignment_long"] = (
        (frame["h1_trend_gap"] > 0.0) & (frame["h4_trend_gap"] > 0.0) & (frame["d1_trend_gap"] > 0.0)
    ).astype(float)
    frame["higher_tf_alignment_short"] = (
        (frame["h1_trend_gap"] < 0.0) & (frame["h4_trend_gap"] < 0.0) & (frame["d1_trend_gap"] < 0.0)
    ).astype(float)
    frame["higher_tf_range_regime"] = (
        frame["h4_range_position"].between(0.25, 0.75)
        & frame["d1_range_position"].between(0.25, 0.75)
        & (frame["h4_trend_gap_atr"].abs() < 0.75)
        & (frame["d1_trend_gap_atr"].abs() < 0.95)
    ).astype(float)
    frame["topdown_bull_score"] = (
        (frame["m15_trend_gap"] > 0.0).astype(float) * 0.30
        + (frame["h1_trend_gap"] > 0.0).astype(float) * 0.60
        + (frame["h4_trend_gap"] > 0.0).astype(float) * 1.00
        + (frame["d1_trend_gap"] > 0.0).astype(float) * 1.20
        + frame["h4_breakout_above"].fillna(0.0) * 0.25
        + frame["d1_breakout_above"].fillna(0.0) * 0.35
        + (frame["h4_range_position"] > 0.55).astype(float) * 0.15
        + (frame["d1_range_position"] > 0.55).astype(float) * 0.20
    )
    frame["topdown_bear_score"] = (
        (frame["m15_trend_gap"] < 0.0).astype(float) * 0.30
        + (frame["h1_trend_gap"] < 0.0).astype(float) * 0.60
        + (frame["h4_trend_gap"] < 0.0).astype(float) * 1.00
        + (frame["d1_trend_gap"] < 0.0).astype(float) * 1.20
        + frame["h4_breakout_below"].fillna(0.0) * 0.25
        + frame["d1_breakout_below"].fillna(0.0) * 0.35
        + (frame["h4_range_position"] < 0.45).astype(float) * 0.15
        + (frame["d1_range_position"] < 0.45).astype(float) * 0.20
    )
    frame["topdown_bias_score"] = frame["topdown_bull_score"] - frame["topdown_bear_score"]
    frame["topdown_bias"] = np.select(
        [frame["topdown_bias_score"] >= 0.85, frame["topdown_bias_score"] <= -0.85],
        ["bull", "bear"],
        default="neutral",
    )
    frame["topdown_bias_code"] = pd.Series(frame["topdown_bias"]).map(
        {"neutral": 0, "bull": 1, "bear": -1}
    ).to_numpy()
    frame = add_pattern_features(frame)
    frame = add_chaos_features(frame)
    frame = add_regime_features(frame)
    frame = add_chart_pattern_features(frame, max(12, config.range_lookback_bars // 2))
    frame = add_market_structure_features(frame, config)
    frame = add_sequence_features(frame, config.pattern_sequence_bars)

    return frame
