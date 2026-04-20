from __future__ import annotations

import joblib
import numpy as np
import pandas as pd

from .config import ModelConfig
from .features import build_feature_frame
from .model import FEATURE_COLUMNS, predict_bundle_outputs
from .setups import generate_candidate_setups


SETUP_STATES = {
    "WAIT",
    "WATCH_BREAKOUT",
    "WATCH_PULLBACK",
    "WATCH_RECLAIM",
    "READY_LONG",
    "READY_SHORT",
    "INVALIDATED",
}


def load_artifacts(path: str) -> dict:
    return joblib.load(path)


def _resolve_models(artifacts: dict) -> tuple[object, object | None, float, float, dict]:
    classifier = artifacts.get("classifier") or artifacts.get("model")
    regressor = artifacts.get("regressor")
    if classifier is None:
        raise ValueError("Model bundle is missing the classifier.")

    probability_threshold = float(artifacts.get("probability_threshold", artifacts.get("threshold", 0.5)))
    expected_r_threshold = float(artifacts.get("expected_r_threshold", 0.0))
    regime_models = artifacts.get("regime_models", {})
    return classifier, regressor, probability_threshold, expected_r_threshold, regime_models


def _market_bias(latest: pd.Series, config: ModelConfig) -> tuple[str, float]:
    atr_pct = float(latest.get("atr_pct", 0.0) or 0.0)
    denominator = max(abs(atr_pct), 1e-6)
    raw_score = (
        (float(latest.get("ema_gap_pct", 0.0) or 0.0) * 1.20)
        + (float(latest.get("m15_trend_gap_pct", 0.0) or 0.0) * 0.45)
        + (float(latest.get("h1_trend_gap_pct", 0.0) or 0.0) * 0.75)
        + (float(latest.get("h4_trend_gap_pct", 0.0) or 0.0) * 1.05)
        + (float(latest.get("d1_trend_gap_pct", 0.0) or 0.0) * 1.20)
    )
    topdown_bias = float(latest.get("topdown_bias_score", 0.0) or 0.0)
    bias_score = float(np.clip((raw_score / denominator) + (topdown_bias * 0.35), -4.0, 4.0))
    if bias_score >= config.bias_score_threshold:
        return "bull", bias_score
    if bias_score <= -config.bias_score_threshold:
        return "bear", bias_score
    return "neutral", bias_score


def _market_bias_frame(frame: pd.DataFrame, config: ModelConfig) -> tuple[pd.Series, pd.Series]:
    atr_pct = frame["atr_pct"].replace(0.0, np.nan).abs()
    raw_score = (
        (frame["ema_gap_pct"].fillna(0.0) * 1.20)
        + (frame["m15_trend_gap_pct"].fillna(0.0) * 0.45)
        + (frame["h1_trend_gap_pct"].fillna(0.0) * 0.75)
        + (frame["h4_trend_gap_pct"].fillna(0.0) * 1.05)
        + (frame["d1_trend_gap_pct"].fillna(0.0) * 1.20)
    )
    topdown_bias = frame["topdown_bias_score"].fillna(0.0)
    bias_score = ((raw_score / atr_pct).replace([np.inf, -np.inf], np.nan).fillna(0.0) + (topdown_bias * 0.35)).clip(
        -4.0, 4.0
    )
    market_bias = np.select(
        [bias_score >= config.bias_score_threshold, bias_score <= -config.bias_score_threshold],
        ["bull", "bear"],
        default="neutral",
    )
    return pd.Series(market_bias, index=frame.index), pd.Series(bias_score, index=frame.index)


def _session_name_frame(frame: pd.DataFrame) -> pd.Series:
    session_name = np.select(
        [frame["is_london"] == 1.0, frame["is_new_york"] == 1.0, frame["is_asia"] == 1.0],
        ["london", "new_york", "asia"],
        default="other",
    )
    return pd.Series(session_name, index=frame.index)


def _normalize_01(values: pd.Series, low: float, high: float) -> pd.Series:
    span = max(high - low, 1e-6)
    return ((values - low) / span).replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(0.0, 1.0)


def _infer_regime_phase_frame(frame: pd.DataFrame) -> pd.Series:
    market_regime = frame.get("market_regime", pd.Series("transition", index=frame.index)).astype(str)
    is_breakout = (
        (frame.get("session_breakout_above", 0.0).fillna(0.0) >= 1.0)
        | (frame.get("session_breakout_below", 0.0).fillna(0.0) >= 1.0)
        | (frame.get("body_abs_atr", 0.0).fillna(0.0) >= 0.70)
    )
    is_news_spike = (
        (frame.get("high_impact_news_window", 0.0).fillna(0.0) >= 1.0)
        | (frame.get("news_or_shock_mode", 0.0).fillna(0.0) >= 1.0)
        | (frame.get("chaos_state", 0.0).fillna(0.0) >= 1.0)
    )

    phase = np.select(
        [
            is_news_spike,
            is_breakout,
            market_regime.isin(["trend_up", "trend_down"]),
            market_regime == "sideway",
        ],
        ["news_spike", "breakout", "trend", "sideway"],
        default="breakout",
    )
    return pd.Series(phase, index=frame.index)


def _min_distance_to_zone_frame(frame: pd.DataFrame, is_buy: pd.Series) -> pd.Series:
    buy_dist = pd.concat(
        [
            frame.get("distance_to_session_low_atr", pd.Series(np.nan, index=frame.index)),
            frame.get("distance_to_day_low_atr", pd.Series(np.nan, index=frame.index)),
            frame.get("distance_to_h4_low_atr", pd.Series(np.nan, index=frame.index)),
        ],
        axis=1,
    ).min(axis=1, skipna=True)
    sell_dist = pd.concat(
        [
            frame.get("distance_to_session_high_atr", pd.Series(np.nan, index=frame.index)),
            frame.get("distance_to_day_high_atr", pd.Series(np.nan, index=frame.index)),
            frame.get("distance_to_h4_high_atr", pd.Series(np.nan, index=frame.index)),
        ],
        axis=1,
    ).min(axis=1, skipna=True)
    return pd.Series(np.where(is_buy, buy_dist, sell_dist), index=frame.index).fillna(np.inf)


def _reaction_flags_frame(frame: pd.DataFrame, is_buy: pd.Series) -> pd.Series:
    bullish_reaction = (
        (frame.get("bullish_rejection", 0.0).fillna(0.0) >= 1.0)
        | (frame.get("bullish_engulfing_near_low", 0.0).fillna(0.0) >= 1.0)
        | (frame.get("sweep_low_reclaim", 0.0).fillna(0.0) >= 1.0)
    )
    bearish_reaction = (
        (frame.get("bearish_rejection", 0.0).fillna(0.0) >= 1.0)
        | (frame.get("bearish_engulfing_near_high", 0.0).fillna(0.0) >= 1.0)
        | (frame.get("sweep_high_reclaim", 0.0).fillna(0.0) >= 1.0)
    )
    return pd.Series(np.where(is_buy, bullish_reaction, bearish_reaction), index=frame.index)


def _parse_blocked_regime_phases(raw: str) -> set[str]:
    if not raw:
        return set()
    return {part.strip().lower() for part in str(raw).split(",") if part.strip()}


def _parse_blocked_sessions(raw: str) -> set[str]:
    if not raw:
        return set()
    return {part.strip().lower() for part in str(raw).split(",") if part.strip()}


def apply_live_filters(scored: pd.DataFrame, config: ModelConfig) -> pd.DataFrame:
    filtered = scored.copy()
    filtered["session_name"] = _session_name_frame(filtered)
    filtered["regime_phase"] = _infer_regime_phase_frame(filtered)
    filtered["live_filter_pass"] = False
    filtered["live_filter_reason"] = "not_a_trade"
    filtered["quality_filter_score"] = 0.0
    filtered["timing_layer_score"] = 0.0
    filtered["confidence_score"] = 0.0
    filtered["confidence_band"] = "skip"
    filtered["layer1_filter_pass"] = False
    filtered["layer2_timing_pass"] = False
    filtered["entry_zone_distance_atr"] = np.nan

    trade_mask = filtered["signal_state"] == "trade"
    if not trade_mask.any() or not config.live_filter_enabled:
        filtered.loc[trade_mask, "live_filter_pass"] = True
        filtered.loc[trade_mask, "layer1_filter_pass"] = True
        filtered.loc[trade_mask, "layer2_timing_pass"] = True
        filtered.loc[trade_mask, "live_filter_reason"] = "passed"
        return filtered

    setup_name = filtered["setup_name"].astype(str)
    session_name = filtered["session_name"].astype(str)
    market_regime = filtered["market_regime"].astype(str)
    regime_phase = filtered["regime_phase"].astype(str)
    blocked_regime_phases = _parse_blocked_regime_phases(config.live_blocked_regime_phases_csv)
    blocked_sessions = _parse_blocked_sessions(config.live_blocked_sessions_csv)
    market_bias = filtered["market_bias"].astype(str)
    is_buy = filtered["action"] == "BUY"
    structure_score = np.where(is_buy, filtered["long_structure_score"], filtered["short_structure_score"])
    topdown_score = np.where(is_buy, filtered["topdown_bull_score"], filtered["topdown_bear_score"])
    topdown_bias_score = filtered["topdown_bias_score"].fillna(0.0)

    probability_buffer = np.select(
        [
            setup_name == "fvg_retest",
            setup_name == "trend_pullback",
            setup_name == "session_breakout",
            setup_name == "micro_reclaim",
        ],
        [
            config.live_fvg_probability_buffer,
            config.live_pullback_probability_buffer,
            config.live_breakout_probability_buffer,
            config.live_micro_probability_buffer,
        ],
        default=config.live_probability_buffer,
    )
    expected_r_buffer = np.select(
        [
            setup_name == "fvg_retest",
            setup_name == "trend_pullback",
            setup_name == "session_breakout",
            setup_name == "micro_reclaim",
        ],
        [
            config.live_fvg_expected_r_buffer,
            config.live_pullback_expected_r_buffer,
            config.live_breakout_expected_r_buffer,
            config.live_micro_expected_r_buffer,
        ],
        default=config.live_expected_r_buffer,
    )
    structure_floor = np.select(
        [
            setup_name == "fvg_retest",
            setup_name == "trend_pullback",
            setup_name == "session_breakout",
            setup_name == "micro_reclaim",
        ],
        [
            config.live_fvg_min_structure_score,
            config.live_pullback_min_structure_score,
            config.live_breakout_min_structure_score,
            config.live_micro_min_structure_score,
        ],
        default=0.0,
    )
    topdown_floor = np.select(
        [
            setup_name == "fvg_retest",
            setup_name == "trend_pullback",
            setup_name == "session_breakout",
            setup_name == "micro_reclaim",
        ],
        [
            config.live_fvg_min_topdown_score,
            config.live_pullback_min_topdown_score,
            config.live_breakout_min_topdown_score,
            config.live_micro_min_topdown_score,
        ],
        default=0.0,
    )
    edge_floor = np.where(setup_name == "micro_reclaim", config.live_micro_min_edge_score, config.live_min_edge_score)
    probability_floor = filtered["threshold"] + probability_buffer
    expected_r_floor = filtered["expected_r_threshold"] + expected_r_buffer

    new_york_mask = session_name == "new_york"
    asia_mask = session_name == "asia"
    london_mask = session_name == "london"
    transition_mask = market_regime == "transition"

    probability_floor = probability_floor + np.where(
        new_york_mask,
        config.live_new_york_probability_buffer,
        0.0,
    )
    expected_r_floor = expected_r_floor + np.where(
        new_york_mask,
        config.live_new_york_expected_r_buffer,
        0.0,
    )
    topdown_floor = topdown_floor + np.where(
        new_york_mask,
        config.live_new_york_min_topdown_bonus,
        0.0,
    )

    probability_floor = probability_floor + np.where(
        transition_mask,
        config.live_transition_probability_buffer,
        0.0,
    )
    expected_r_floor = expected_r_floor + np.where(
        transition_mask,
        config.live_transition_expected_r_buffer,
        0.0,
    )

    probability_floor = probability_floor + np.where(
        asia_mask & (regime_phase == "breakout"),
        config.live_asia_breakout_penalty,
        0.0,
    )
    expected_r_floor = expected_r_floor + np.where(
        asia_mask & (regime_phase == "sideway"),
        config.live_asia_sideway_bonus,
        0.0,
    )
    probability_floor = probability_floor + np.where(
        london_mask & (regime_phase == "breakout"),
        config.live_london_breakout_bonus,
        0.0,
    )
    probability_floor = probability_floor + np.where(
        new_york_mask & (regime_phase == "news_spike"),
        config.live_new_york_chaos_penalty,
        0.0,
    )

    topdown_floor = topdown_floor + np.where(
        transition_mask,
        config.live_transition_min_topdown_bonus,
        0.0,
    )
    topdown_floor = topdown_floor + np.where(
        is_buy,
        0.0,
        config.live_short_topdown_bonus,
    )

    setup_enabled = np.where(
        setup_name == "session_breakout",
        bool(config.live_enable_session_breakout),
        True,
    )
    setup_enabled = np.where(
        setup_name == "micro_reclaim",
        bool(config.live_enable_micro_reclaim),
        setup_enabled,
    )
    direction_enabled = np.where(
        is_buy,
        True,
        bool(config.live_enable_shorts),
    )

    if config.live_allow_all_sessions:
        session_ok = pd.Series(True, index=filtered.index)
    else:
        session_ok = (
            ((setup_name == "fvg_retest") & session_name.isin(["london", "new_york"]))
            | ((setup_name == "session_breakout") & (session_name == "london"))
            | ((setup_name == "range_reversion") & session_name.isin(["london", "new_york"]))
            | ((setup_name == "micro_reclaim") & (session_name == "london"))
            | ((setup_name == "trend_pullback") & (session_name == "london"))
        )
    range_reversion_ok = np.where(
        setup_name == "range_reversion",
        bool(config.live_range_reversion_enabled),
        True,
    )
    probability_ok = filtered["probability"] >= probability_floor
    expected_r_ok = filtered["expected_r"] >= expected_r_floor
    edge_ok = filtered["edge_score"] >= edge_floor
    structure_ok = structure_score >= structure_floor
    topdown_ok = topdown_score >= topdown_floor
    atr_regime = filtered["atr_regime_48"].fillna(1.0)
    volatility_ok = (atr_regime >= config.live_min_atr_regime) & (atr_regime <= config.live_max_atr_regime)
    breakout_setup = setup_name == "session_breakout"
    breakout_displacement_ok = np.where(
        breakout_setup,
        filtered["body_abs_atr"].fillna(0.0) >= config.live_breakout_min_body_atr,
        True,
    )
    no_chase_ok = np.where(
        breakout_setup,
        filtered["body_abs_atr"].fillna(0.0) <= config.live_breakout_max_body_atr_chase,
        True,
    )

    entry_zone_distance = _min_distance_to_zone_frame(filtered, is_buy)
    zone_distance_ok = entry_zone_distance <= config.live_max_entry_zone_distance_atr
    filtered["entry_zone_distance_atr"] = entry_zone_distance

    reaction_ok = np.where(
        bool(config.live_require_reaction_for_non_breakout),
        np.where(breakout_setup, True, _reaction_flags_frame(filtered, is_buy)),
        True,
    )

    if config.live_allow_all_sessions:
        strategy_session_ok = pd.Series(True, index=filtered.index)
    else:
        strategy_session_ok = (
            ((regime_phase == "sideway") & session_name.isin(["asia", "london", "new_york"]))
            | ((regime_phase == "trend") & session_name.isin(["asia", "london", "new_york"]))
            | ((regime_phase == "breakout") & session_name.isin(["london", "new_york"]))
            | ((regime_phase == "news_spike") & session_name.isin(["london", "new_york"]))
        )
    regime_policy_ok = ~regime_phase.str.lower().isin(blocked_regime_phases)
    session_policy_ok = ~session_name.str.lower().isin(blocked_sessions)

    structure_component = _normalize_01(pd.Series(structure_score, index=filtered.index), 0.0, 2.0)
    pattern_alignment = np.where(
        is_buy,
        filtered["long_pattern_alignment_score"].fillna(0.0),
        filtered["short_pattern_alignment_score"].fillna(0.0),
    )
    pattern_component = _normalize_01(pd.Series(pattern_alignment, index=filtered.index), 0.0, 1.6)
    trend_component = _normalize_01(topdown_bias_score.abs(), 0.0, 3.0)
    vol_component = _normalize_01(atr_regime, config.live_min_atr_regime * 0.8, config.live_max_atr_regime)

    confidence_score = (
        structure_component * config.live_confidence_structure_weight
        + pattern_component * config.live_confidence_pattern_weight
        + trend_component * config.live_confidence_trend_alignment_weight
        + vol_component * config.live_confidence_volatility_weight
    ).clip(0.0, 1.0)

    quality_filter_score = (
        (_normalize_01(filtered["probability"].fillna(0.0), 0.45, 0.90) * 0.45)
        + (_normalize_01(filtered["expected_r"].fillna(0.0), 0.0, 1.5) * 0.35)
        + (_normalize_01(filtered["edge_score"].fillna(0.0), 0.0, 1.0) * 0.20)
    ).clip(0.0, 1.0)
    timing_layer_score = (
        (structure_component * 0.35)
        + (_normalize_01(pd.Series(topdown_score, index=filtered.index), 0.0, 2.2) * 0.25)
        + (_normalize_01(entry_zone_distance.replace(np.inf, np.nan).fillna(config.live_max_entry_zone_distance_atr), 0.0, config.live_max_entry_zone_distance_atr) * -0.20)
        + (reaction_ok.astype(float) * 0.20)
        + (_normalize_01(filtered["body_abs_atr"].fillna(0.0), 0.0, 1.2) * 0.20)
    ).clip(0.0, 1.0)

    layer1_ok = quality_filter_score >= config.live_quality_filter_min_score
    layer2_ok = timing_layer_score >= config.live_timing_layer_min_score
    confidence_enter_ok = confidence_score >= config.live_confidence_enter_threshold
    confidence_watch_ok = confidence_score >= config.live_confidence_watch_threshold

    filtered["quality_filter_score"] = quality_filter_score
    filtered["timing_layer_score"] = timing_layer_score
    filtered["confidence_score"] = confidence_score
    filtered["confidence_band"] = np.select(
        [confidence_enter_ok, confidence_watch_ok],
        ["enter", "watch"],
        default="skip",
    )
    filtered["layer1_filter_pass"] = layer1_ok
    filtered["layer2_timing_pass"] = layer2_ok

    short_bias_ok = np.where(
        is_buy,
        True,
        (market_regime == "trend_down")
        | (topdown_bias_score <= config.live_short_min_bias_score)
        | (~bool(config.live_short_require_bear_bias)),
    )
    short_bias_ok = np.where(
        is_buy | (~bool(config.live_short_require_bear_bias)),
        short_bias_ok,
        short_bias_ok & (market_bias == "bear"),
    )
    high_impact_news_block = filtered["high_impact_news_window"].fillna(0.0) >= 1.0
    minutes_to_next_news = filtered.get("minutes_to_next_news", pd.Series(np.nan, index=filtered.index)).fillna(9999.0)
    minutes_since_prev_news = filtered.get("minutes_since_prev_news", pd.Series(np.nan, index=filtered.index)).fillna(9999.0)
    pre_news_time_ok = ~(
        (minutes_to_next_news >= 0.0)
        & (minutes_to_next_news <= float(config.live_news_pre_block_minutes))
    )
    post_news_time_ok = ~(
        (minutes_since_prev_news >= 0.0)
        & (minutes_since_prev_news <= float(config.live_news_post_block_minutes))
    )
    news_ok = (~high_impact_news_block) & pre_news_time_ok & post_news_time_ok

    allowed = (
        trade_mask
        & setup_enabled
        & direction_enabled
        & range_reversion_ok
        & session_ok
        & short_bias_ok
        & probability_ok
        & expected_r_ok
        & edge_ok
        & structure_ok
        & topdown_ok
        & volatility_ok
        & breakout_displacement_ok
        & no_chase_ok
        & zone_distance_ok
        & reaction_ok
        & strategy_session_ok
        & regime_policy_ok
        & session_policy_ok
        & layer1_ok
        & layer2_ok
        & confidence_enter_ok
        & news_ok
    )
    blocked = trade_mask & ~allowed

    filtered.loc[allowed, "live_filter_pass"] = True
    filtered.loc[allowed, "live_filter_reason"] = "passed"

    filtered.loc[blocked & high_impact_news_block, "live_filter_reason"] = "high_impact_news_window"
    filtered.loc[blocked & ~high_impact_news_block & ~pre_news_time_ok, "live_filter_reason"] = "pre_news_time_block"
    filtered.loc[
        blocked & ~high_impact_news_block & pre_news_time_ok & ~post_news_time_ok,
        "live_filter_reason",
    ] = "post_news_cooldown_block"
    filtered.loc[blocked & news_ok & ~setup_enabled, "live_filter_reason"] = "setup_pruned_by_replay"
    filtered.loc[blocked & news_ok & setup_enabled & ~direction_enabled, "live_filter_reason"] = "direction_disabled_by_bias_mode"
    filtered.loc[
        blocked & news_ok & setup_enabled & direction_enabled & ~range_reversion_ok,
        "live_filter_reason",
    ] = "setup_watch_only"
    filtered.loc[
        blocked & news_ok & setup_enabled & direction_enabled & range_reversion_ok & ~session_ok,
        "live_filter_reason",
    ] = "session_blocked_by_walkforward"
    filtered.loc[
        blocked & news_ok & setup_enabled & direction_enabled & range_reversion_ok & session_ok & ~short_bias_ok,
        "live_filter_reason",
    ] = "short_bias_not_strong_enough"
    filtered.loc[
        blocked & news_ok & setup_enabled & direction_enabled & range_reversion_ok & session_ok & short_bias_ok & ~topdown_ok,
        "live_filter_reason",
    ] = "live_topdown_bias_too_weak"
    filtered.loc[
        blocked & news_ok & setup_enabled & direction_enabled & range_reversion_ok & session_ok & short_bias_ok & topdown_ok & ~structure_ok,
        "live_filter_reason",
    ] = "live_structure_score_too_low"
    filtered.loc[
        blocked & news_ok & setup_enabled & direction_enabled & range_reversion_ok & session_ok & short_bias_ok & topdown_ok & structure_ok & ~probability_ok,
        "live_filter_reason",
    ] = "live_probability_too_low"
    filtered.loc[
        blocked
        & news_ok
        & setup_enabled
        & direction_enabled
        & range_reversion_ok
        & session_ok
        & short_bias_ok
        & topdown_ok
        & structure_ok
        & probability_ok
        & ~expected_r_ok,
        "live_filter_reason",
    ] = "live_expected_r_too_low"
    filtered.loc[
        blocked
        & news_ok
        & setup_enabled
        & direction_enabled
        & range_reversion_ok
        & session_ok
        & short_bias_ok
        & topdown_ok
        & structure_ok
        & probability_ok
        & expected_r_ok
        & ~edge_ok,
        "live_filter_reason",
    ] = "live_edge_score_too_low"
    filtered.loc[
        blocked
        & news_ok
        & setup_enabled
        & direction_enabled
        & range_reversion_ok
        & session_ok
        & short_bias_ok
        & topdown_ok
        & structure_ok
        & probability_ok
        & expected_r_ok
        & edge_ok
        & ~volatility_ok,
        "live_filter_reason",
    ] = "volatility_regime_out_of_bounds"
    filtered.loc[
        blocked
        & news_ok
        & setup_enabled
        & direction_enabled
        & range_reversion_ok
        & session_ok
        & short_bias_ok
        & topdown_ok
        & structure_ok
        & probability_ok
        & expected_r_ok
        & edge_ok
        & volatility_ok
        & ~breakout_displacement_ok,
        "live_filter_reason",
    ] = "breakout_displacement_too_small"
    filtered.loc[
        blocked
        & news_ok
        & setup_enabled
        & direction_enabled
        & range_reversion_ok
        & session_ok
        & short_bias_ok
        & topdown_ok
        & structure_ok
        & probability_ok
        & expected_r_ok
        & edge_ok
        & volatility_ok
        & breakout_displacement_ok
        & ~no_chase_ok,
        "live_filter_reason",
    ] = "breakout_candle_too_extended"
    filtered.loc[
        blocked
        & news_ok
        & setup_enabled
        & direction_enabled
        & range_reversion_ok
        & session_ok
        & short_bias_ok
        & topdown_ok
        & structure_ok
        & probability_ok
        & expected_r_ok
        & edge_ok
        & volatility_ok
        & breakout_displacement_ok
        & no_chase_ok
        & ~zone_distance_ok,
        "live_filter_reason",
    ] = "entry_too_far_from_zone"
    filtered.loc[
        blocked
        & news_ok
        & setup_enabled
        & direction_enabled
        & range_reversion_ok
        & session_ok
        & short_bias_ok
        & topdown_ok
        & structure_ok
        & probability_ok
        & expected_r_ok
        & edge_ok
        & volatility_ok
        & breakout_displacement_ok
        & no_chase_ok
        & zone_distance_ok
        & ~reaction_ok,
        "live_filter_reason",
    ] = "missing_reaction_confirmation"
    filtered.loc[
        blocked
        & news_ok
        & setup_enabled
        & direction_enabled
        & range_reversion_ok
        & session_ok
        & short_bias_ok
        & topdown_ok
        & structure_ok
        & probability_ok
        & expected_r_ok
        & edge_ok
        & volatility_ok
        & breakout_displacement_ok
        & no_chase_ok
        & zone_distance_ok
        & reaction_ok
        & ~strategy_session_ok,
        "live_filter_reason",
    ] = "session_regime_strategy_mismatch"
    filtered.loc[
        blocked
        & news_ok
        & setup_enabled
        & direction_enabled
        & range_reversion_ok
        & session_ok
        & short_bias_ok
        & topdown_ok
        & structure_ok
        & probability_ok
        & expected_r_ok
        & edge_ok
        & volatility_ok
        & breakout_displacement_ok
        & no_chase_ok
        & zone_distance_ok
        & reaction_ok
        & strategy_session_ok
        & ~regime_policy_ok,
        "live_filter_reason",
    ] = "regime_phase_blocked_by_policy"
    filtered.loc[
        blocked
        & news_ok
        & setup_enabled
        & direction_enabled
        & range_reversion_ok
        & session_ok
        & short_bias_ok
        & topdown_ok
        & structure_ok
        & probability_ok
        & expected_r_ok
        & edge_ok
        & volatility_ok
        & breakout_displacement_ok
        & no_chase_ok
        & zone_distance_ok
        & reaction_ok
        & strategy_session_ok
        & regime_policy_ok
        & ~session_policy_ok,
        "live_filter_reason",
    ] = "session_blocked_by_policy"
    filtered.loc[
        blocked
        & news_ok
        & setup_enabled
        & direction_enabled
        & range_reversion_ok
        & session_ok
        & short_bias_ok
        & topdown_ok
        & structure_ok
        & probability_ok
        & expected_r_ok
        & edge_ok
        & volatility_ok
        & breakout_displacement_ok
        & no_chase_ok
        & zone_distance_ok
        & reaction_ok
        & strategy_session_ok
        & session_policy_ok
        & ~layer1_ok,
        "live_filter_reason",
    ] = "quality_filter_too_low"
    filtered.loc[
        blocked
        & news_ok
        & setup_enabled
        & direction_enabled
        & range_reversion_ok
        & session_ok
        & short_bias_ok
        & topdown_ok
        & structure_ok
        & probability_ok
        & expected_r_ok
        & edge_ok
        & volatility_ok
        & breakout_displacement_ok
        & no_chase_ok
        & zone_distance_ok
        & reaction_ok
        & strategy_session_ok
        & session_policy_ok
        & layer1_ok
        & ~layer2_ok,
        "live_filter_reason",
    ] = "timing_layer_too_low"
    filtered.loc[
        blocked
        & news_ok
        & setup_enabled
        & direction_enabled
        & range_reversion_ok
        & session_ok
        & short_bias_ok
        & topdown_ok
        & structure_ok
        & probability_ok
        & expected_r_ok
        & edge_ok
        & volatility_ok
        & breakout_displacement_ok
        & no_chase_ok
        & zone_distance_ok
        & reaction_ok
        & strategy_session_ok
        & session_policy_ok
        & layer1_ok
        & layer2_ok
        & ~confidence_enter_ok,
        "live_filter_reason",
    ] = "confidence_below_enter_threshold"

    filtered.loc[blocked, "signal_state"] = "no-trade"
    filtered.loc[blocked, "reason"] = filtered.loc[blocked, "live_filter_reason"]
    filtered.loc[blocked, "blocked_action"] = filtered.loc[blocked, "action"]
    return filtered


def _recent_activity_summary(scored: pd.DataFrame, config: ModelConfig) -> dict:
    lookback = max(int(config.recent_activity_lookback_bars), 1)
    recent = scored.tail(lookback).copy()
    candidate_rows = recent[recent["is_candidate"] == 1].copy()
    trade_rows = recent[recent["signal_state"] == "trade"].copy()

    summary: dict[str, object] = {
        "lookback_bars": lookback,
        "candidate_count": int(len(candidate_rows)),
        "trade_count": int(len(trade_rows)),
    }

    if candidate_rows.empty:
        return summary

    latest_candidate = candidate_rows.iloc[-1]
    latest_index = int(scored.index[-1])
    candidate_index = int(latest_candidate.name)
    summary["last_candidate"] = {
        "bars_ago": int(latest_index - candidate_index),
        "timestamp": latest_candidate["timestamp"].isoformat(),
        "setup_name": str(latest_candidate["setup_name"]),
        "action": str(latest_candidate["action"]),
        "session_name": str(latest_candidate.get("session_name", "other")),
        "signal_state": str(latest_candidate["signal_state"]),
        "reason": str(latest_candidate["reason"]),
        "probability": float(latest_candidate["probability"]) if pd.notna(latest_candidate["probability"]) else None,
        "expected_r": float(latest_candidate["expected_r"]) if pd.notna(latest_candidate["expected_r"]) else None,
    }
    return summary


def _news_context(latest: pd.Series) -> dict:
    high_impact = float(latest.get("high_impact_news_window", 0.0) or 0.0)
    medium_impact = float(latest.get("medium_impact_news_window", 0.0) or 0.0)
    usd_news = float(latest.get("usd_news_window", 0.0) or 0.0)
    xau_news = float(latest.get("xau_news_window", 0.0) or 0.0)
    news_risk_score = float(latest.get("news_risk_score", 0.0) or 0.0)
    minutes_to_next = float(latest.get("minutes_to_next_news", 9999.0) or 9999.0)
    minutes_since_prev = float(latest.get("minutes_since_prev_news", 9999.0) or 9999.0)
    volatility_shock = float(latest.get("volatility_shock_proxy", 0.0) or 0.0)
    spread_shock = float(latest.get("spread_shock_proxy", 0.0) or 0.0)
    news_or_shock_mode = float(latest.get("news_or_shock_mode", 0.0) or 0.0)

    if high_impact >= 1.0:
        status = "high_impact_news_window"
    elif medium_impact >= 1.0:
        status = "medium_impact_news_window"
    elif news_or_shock_mode >= 1.0:
        status = "shock_mode"
    else:
        status = "quiet"

    return {
        "status": status,
        "news_risk_score": news_risk_score,
        "usd_news": bool(usd_news >= 1.0),
        "xau_news": bool(xau_news >= 1.0),
        "minutes_to_next_news": minutes_to_next,
        "minutes_since_prev_news": minutes_since_prev,
        "volatility_shock_proxy": volatility_shock,
        "spread_shock_proxy": spread_shock,
    }


def _sideway_confirmations(latest: pd.Series) -> tuple[list[str], list[str]]:
    long_flags = [
        ("rejection", "bullish_rejection"),
        ("sweep_low", "sweep_low_reclaim"),
        ("false_breakout", "bullish_false_breakout"),
        ("engulfing", "bullish_engulfing_near_low"),
    ]
    short_flags = [
        ("rejection", "bearish_rejection"),
        ("sweep_high", "sweep_high_reclaim"),
        ("false_breakout", "bearish_false_breakout"),
        ("engulfing", "bearish_engulfing_near_high"),
    ]
    long_active = [label for label, column in long_flags if float(latest.get(column, 0.0) or 0.0) >= 1.0]
    short_active = [label for label, column in short_flags if float(latest.get(column, 0.0) or 0.0) >= 1.0]
    return long_active, short_active


def _chart_pattern_context(latest: pd.Series) -> dict:
    pattern = str(latest.get("chart_pattern", "other") or "other")
    upper_slope = float(latest.get("pattern_upper_slope_atr", 0.0) or 0.0)
    lower_slope = float(latest.get("pattern_lower_slope_atr", 0.0) or 0.0)
    width_ratio = float(latest.get("pattern_width_ratio", 1.0) or 1.0)

    hint_map = {
        "range_box": "buy_low_sell_high",
        "ascending_channel": "buy_lower_channel_or_breakout",
        "descending_channel": "sell_upper_channel_or_breakdown",
        "ascending_triangle": "watch_buy_breakout",
        "descending_triangle": "watch_sell_breakdown",
        "compression_triangle": "wait_breakout_both_sides",
        "broadening": "trade_light_wait_confirmed_edge",
        "trend_stair_up": "buy_pullback_in_trend",
        "trend_stair_down": "sell_pullback_in_trend",
        "other": "use_regime_context",
    }
    return {
        "pattern": pattern,
        "entry_hint": hint_map.get(pattern, "use_regime_context"),
        "upper_slope_atr": upper_slope,
        "lower_slope_atr": lower_slope,
        "width_ratio": width_ratio,
        "long_alignment_score": float(latest.get("long_pattern_alignment_score", 0.0) or 0.0),
        "short_alignment_score": float(latest.get("short_pattern_alignment_score", 0.0) or 0.0),
        "range_alignment_score": float(latest.get("range_pattern_alignment_score", 0.0) or 0.0),
    }


def _market_structure_context(latest: pd.Series) -> dict:
    structure_events: list[str] = []
    if float(latest.get("structure_break_up_fast", 0.0) or 0.0) >= 1.0:
        structure_events.append("break_up")
    if float(latest.get("structure_break_down_fast", 0.0) or 0.0) >= 1.0:
        structure_events.append("break_down")
    if float(latest.get("liquidity_sweep_low_fast", 0.0) or 0.0) >= 1.0:
        structure_events.append("sweep_low")
    if float(latest.get("liquidity_sweep_high_fast", 0.0) or 0.0) >= 1.0:
        structure_events.append("sweep_high")
    if float(latest.get("session_sweep_low", 0.0) or 0.0) >= 1.0:
        structure_events.append("session_sweep_low")
    if float(latest.get("session_sweep_high", 0.0) or 0.0) >= 1.0:
        structure_events.append("session_sweep_high")

    topdown_bias_raw = str(latest.get("topdown_bias", "neutral") or "neutral").lower()
    if topdown_bias_raw == "bull":
        macro_bias = "bullish"
    elif topdown_bias_raw == "bear":
        macro_bias = "bearish"
    else:
        macro_bias = "neutral"

    break_up_fast = float(latest.get("structure_break_up_fast", 0.0) or 0.0) >= 1.0
    break_down_fast = float(latest.get("structure_break_down_fast", 0.0) or 0.0) >= 1.0
    break_up_slow = float(latest.get("structure_break_up_slow", 0.0) or 0.0) >= 1.0
    break_down_slow = float(latest.get("structure_break_down_slow", 0.0) or 0.0) >= 1.0
    sweep_low = float(latest.get("liquidity_sweep_low_fast", 0.0) or 0.0) >= 1.0
    sweep_high = float(latest.get("liquidity_sweep_high_fast", 0.0) or 0.0) >= 1.0

    micro_structure = "neutral"
    structure_reason = "micro_structure_balanced"
    if break_up_fast or break_up_slow or sweep_low:
        micro_structure = "bullish"
        structure_reason = "micro_shift_up_break_or_sweep_low"
    if break_down_fast or break_down_slow or sweep_high:
        if micro_structure == "bullish":
            micro_structure = "mixed"
            structure_reason = "micro_conflict_up_and_down_signals"
        else:
            micro_structure = "bearish"
            structure_reason = "micro_shift_down_break_or_sweep_high"

    structure_shift = "none"
    if macro_bias == "bullish" and micro_structure in {"bearish", "mixed"}:
        structure_shift = "bull_to_pullback_down"
    elif macro_bias == "bearish" and micro_structure in {"bullish", "mixed"}:
        structure_shift = "bear_to_pullback_up"

    return {
        "events": structure_events,
        "long_score": float(latest.get("long_structure_score", 0.0) or 0.0),
        "short_score": float(latest.get("short_structure_score", 0.0) or 0.0),
        "topdown_long_score": float(latest.get("topdown_bull_score", 0.0) or 0.0),
        "topdown_short_score": float(latest.get("topdown_bear_score", 0.0) or 0.0),
        "topdown_bias_score": float(latest.get("topdown_bias_score", 0.0) or 0.0),
        "topdown_bias": str(latest.get("topdown_bias", "neutral") or "neutral"),
        "macro_bias": macro_bias,
        "micro_structure": micro_structure,
        "structure_shift": structure_shift,
        "structure_reason": structure_reason,
        "higher_tf_range_regime": bool(float(latest.get("higher_tf_range_regime", 0.0) or 0.0) >= 1.0),
        "h4_range_position": float(latest.get("h4_range_position", np.nan))
        if pd.notna(latest.get("h4_range_position"))
        else None,
        "d1_range_position": float(latest.get("d1_range_position", np.nan))
        if pd.notna(latest.get("d1_range_position"))
        else None,
        "session_position": float(latest.get("session_position", np.nan))
        if pd.notna(latest.get("session_position"))
        else None,
        "distance_to_session_high_atr": float(latest.get("distance_to_session_high_atr", np.nan))
        if pd.notna(latest.get("distance_to_session_high_atr"))
        else None,
        "distance_to_session_low_atr": float(latest.get("distance_to_session_low_atr", np.nan))
        if pd.notna(latest.get("distance_to_session_low_atr"))
        else None,
    }


def _safe_float(value: object) -> float | None:
    if value is None or pd.isna(value):
        return None
    return float(value)


def _level_from_distance(close: float, atr_value: float, distance_atr: object, *, direction: str) -> float | None:
    distance = _safe_float(distance_atr)
    if distance is None:
        return None
    if direction == "up":
        return close + (distance * atr_value)
    return close - (distance * atr_value)


def _append_zone(zones: list[dict], label: str, low: float | None, high: float | None, weight: float) -> None:
    if low is None or high is None:
        return
    low_value = float(low)
    high_value = float(high)
    if not np.isfinite(low_value) or not np.isfinite(high_value):
        return
    if high_value < low_value:
        low_value, high_value = high_value, low_value
    zones.append(
        {
            "label": label,
            "min": low_value,
            "max": high_value,
            "mid": (low_value + high_value) / 2.0,
            "weight": float(weight),
        }
    )


def _merge_zone_clusters(zones: list[dict], atr_value: float, merge_atr: float) -> list[dict]:
    if not zones:
        return []

    merge_gap = max(atr_value * merge_atr, 0.01)
    sorted_zones = sorted(zones, key=lambda item: item["mid"])
    merged: list[dict] = []
    for zone in sorted_zones:
        if not merged:
            merged.append(
                {
                    "min": zone["min"],
                    "max": zone["max"],
                    "weight": zone["weight"],
                    "labels": [zone["label"]],
                }
            )
            continue

        previous = merged[-1]
        if zone["min"] <= previous["max"] + merge_gap:
            previous["min"] = min(previous["min"], zone["min"])
            previous["max"] = max(previous["max"], zone["max"])
            previous["weight"] += zone["weight"]
            previous["labels"].append(zone["label"])
        else:
            merged.append(
                {
                    "min": zone["min"],
                    "max": zone["max"],
                    "weight": zone["weight"],
                    "labels": [zone["label"]],
                }
            )

    for cluster in merged:
        cluster["mid"] = (cluster["min"] + cluster["max"]) / 2.0
        cluster["label_text"] = ",".join(cluster["labels"][:3])
    return merged


def _select_zone_cluster(clusters: list[dict], close: float, atr_value: float, *, side: str, near_atr: float) -> dict | None:
    if not clusters:
        return None

    candidates: list[tuple[float, float, dict]] = []
    for cluster in clusters:
        if side == "support":
            if cluster["min"] > close + (atr_value * near_atr):
                continue
            distance = max(0.0, close - cluster["max"])
        else:
            if cluster["max"] < close - (atr_value * near_atr):
                continue
            distance = max(0.0, cluster["min"] - close)
        score = float(cluster["weight"]) - ((distance / max(atr_value, 1e-6)) * 0.18)
        candidates.append((score, -distance, cluster))

    if not candidates:
        fallback = [
            cluster
            for cluster in clusters
            if (cluster["mid"] <= close if side == "support" else cluster["mid"] >= close)
        ]
        if fallback:
            return min(fallback, key=lambda cluster: abs(cluster["mid"] - close))
        return min(clusters, key=lambda cluster: abs(cluster["mid"] - close))

    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return candidates[0][2]


def _build_trade_plan(
    *,
    name: str,
    side: str,
    entry_min: float,
    entry_max: float,
    stop_loss: float,
    take_profit_1: float,
    take_profit_2: float,
    trigger: str,
    note: str,
) -> dict:
    return {
        "name": name,
        "side": side,
        "entry_min": float(entry_min),
        "entry_max": float(entry_max),
        "stop_loss": float(stop_loss),
        "take_profit_1": float(take_profit_1),
        "take_profit_2": float(take_profit_2),
        "trigger": trigger,
        "note": note,
    }


def _entry_type_for_trigger(trigger: str) -> str:
    trigger_key = str(trigger or "").lower()
    if trigger_key in {"breakout", "breakdown"}:
        return "stop"
    if trigger_key in {"breakout_retest", "breakdown_retest", "pullback", "reclaim", "rejection", "zone_reclaim", "zone_reject"}:
        return "limit"
    return "market"


def _compute_plan_rr(entry_min: float, entry_max: float, stop_loss: float, take_profit_1: float) -> float:
    entry_mid = (entry_min + entry_max) / 2.0
    risk_distance = abs(entry_mid - stop_loss)
    if risk_distance <= 1e-9:
        return 0.0
    return abs((take_profit_1 - entry_mid) / risk_distance)


def _validate_trade_plan(plan: dict | None, min_rr: float) -> tuple[dict | None, str | None]:
    if not isinstance(plan, dict):
        return None, "plan_missing"

    side = str(plan.get("side", "")).upper()
    if side not in {"BUY", "SELL"}:
        return None, "plan_side_invalid"

    entry_min = float(plan.get("entry_min", np.nan))
    entry_max = float(plan.get("entry_max", np.nan))
    stop_loss = float(plan.get("stop_loss", np.nan))
    tp1 = float(plan.get("take_profit_1", np.nan))
    tp2 = float(plan.get("take_profit_2", np.nan))
    if any(not np.isfinite(v) for v in [entry_min, entry_max, stop_loss, tp1, tp2]):
        return None, "plan_values_not_finite"

    entry_mid = (entry_min + entry_max) / 2.0
    if side == "BUY":
        if not (stop_loss < entry_mid < tp1 <= tp2):
            return None, "invalid_plan_buy_order"
    else:
        if not (tp2 <= tp1 < entry_mid < stop_loss):
            return None, "invalid_plan_sell_order"

    rr = _compute_plan_rr(entry_min, entry_max, stop_loss, tp1)
    if rr < float(min_rr):
        return None, "plan_rr_below_threshold"

    validated = dict(plan)
    validated["entry_type"] = _entry_type_for_trigger(str(plan.get("trigger", "")))
    validated["plan_rr"] = float(rr)
    return validated, None


def _derive_setup_state(
    latest: pd.Series,
    regime_context: dict,
    forecast_context: dict,
    market_structure_context: dict,
    zone_plan_context: dict,
) -> tuple[str, str]:
    regime = str(regime_context.get("regime", "transition") or "transition")
    suggested = str(regime_context.get("suggested_action", "wait_clarity") or "wait_clarity")
    price_location = str(zone_plan_context.get("price_location", "middle") or "middle")
    confirmation_ready = bool(regime_context.get("long_confirmation_ready", False) or regime_context.get("short_confirmation_ready", False))
    breakout_detected = bool(regime_context.get("breakout_detected", False))
    breakout_side = str(regime_context.get("breakout_side", "none") or "none")
    micro_structure = str(market_structure_context.get("micro_structure", "neutral") or "neutral")
    structure_shift = str(market_structure_context.get("structure_shift", "none") or "none")
    execution_now = str(forecast_context.get("action", "WAIT") or "WAIT").upper()

    if structure_shift != "none" and regime == "transition":
        return "INVALIDATED", "structure_shift_without_regime_confirmation"
    if breakout_detected and breakout_side in {"up", "down"}:
        return "WATCH_BREAKOUT", "breakout_detected_wait_confirmed_entry"
    if suggested in {"watch_buy_pullback", "watch_sell_pullback"}:
        return "WATCH_PULLBACK", "trend_pullback_watch_state"
    if suggested in {"watch_buy", "watch_sell", "watch_buy_confirmed", "watch_sell_confirmed"}:
        if confirmation_ready:
            if execution_now == "BUY":
                return "READY_LONG", "zone_confirmation_ready_for_long"
            if execution_now == "SELL":
                return "READY_SHORT", "zone_confirmation_ready_for_short"
        return "WATCH_RECLAIM", "zone_watch_wait_confirmation"

    if regime == "sideway" and price_location == "middle":
        return "WAIT", "middle_of_range_no_trade"
    if regime == "trend_up" and micro_structure == "bullish":
        return "READY_LONG", "trend_up_structure_aligned"
    if regime == "trend_down" and micro_structure == "bearish":
        return "READY_SHORT", "trend_down_structure_aligned"
    return "WAIT", "insufficient_confirmation"


def _apply_min_stop_distance(entry_mid: float, stop_loss: float, side: str, min_distance: float) -> float:
    current_distance = abs(entry_mid - stop_loss)
    if current_distance >= min_distance:
        return float(stop_loss)
    if side == "BUY":
        return float(entry_mid - min_distance)
    return float(entry_mid + min_distance)


def _normalize_zone_dict(zone: dict | None, fallback_min: float, fallback_max: float) -> dict:
    if not isinstance(zone, dict):
        return {"min": float(fallback_min), "max": float(fallback_max)}

    zone_min = _safe_float(zone.get("min"))
    zone_max = _safe_float(zone.get("max"))
    if zone_min is None or zone_max is None:
        return {"min": float(fallback_min), "max": float(fallback_max)}
    if zone_min > zone_max:
        zone_min, zone_max = zone_max, zone_min
    return {"min": float(zone_min), "max": float(zone_max)}


def _prefer_range_zone(primary_zone: dict, reference_zone: dict, atr_value: float, side: str) -> dict:
    primary = _normalize_zone_dict(primary_zone, primary_zone["min"], primary_zone["max"])
    reference = _normalize_zone_dict(reference_zone, reference_zone["min"], reference_zone["max"])

    bridge_gap = max(atr_value * 0.12, 0.01)
    overlap = (primary["min"] <= (reference["max"] + bridge_gap)) and ((primary["max"] + bridge_gap) >= reference["min"])
    if overlap:
        deep_tail_limit = atr_value * 0.15
        if side == "BUY" and primary["min"] < (reference["min"] - deep_tail_limit):
            return reference
        if side == "SELL" and primary["max"] > (reference["max"] + deep_tail_limit):
            return reference
        return {
            "min": min(primary["min"], reference["min"]),
            "max": max(primary["max"], reference["max"]),
        }

    if side == "BUY":
        # In range mode, avoid anchoring to deep one-off sweep lows that are far below current tradable zone.
        distance_penalty = reference["min"] - primary["max"]
    else:
        distance_penalty = primary["min"] - reference["max"]

    if distance_penalty > (atr_value * 0.28):
        return reference
    return primary


def _zone_plan_context(
    latest: pd.Series,
    config: ModelConfig,
    regime_context: dict,
    chart_pattern_context: dict,
    market_structure_context: dict,
    forecast_context: dict,
    market_bias: str,
    bias_score: float,
) -> dict:
    close = _safe_float(latest.get("close"))
    atr_value = _safe_float(latest.get("atr_14"))
    if close is None or atr_value is None or atr_value <= 0.0:
        return {}

    point_size = max(float(config.planner_point_size), 1e-6)
    min_stop_distance = point_size * float(config.planner_min_stop_points)
    min_target1_distance = point_size * float(config.planner_min_target1_points)
    min_target2_distance = point_size * float(config.planner_min_target2_points)
    pad = atr_value * config.planner_zone_pad_atr
    support_zones: list[dict] = []
    resistance_zones: list[dict] = []

    swing_low = _safe_float(latest.get("rolling_low_12"))
    swing_high = _safe_float(latest.get("rolling_high_12"))
    range_low = _safe_float(latest.get("rolling_low_24"))
    range_high = _safe_float(latest.get("rolling_high_24"))
    session_low = _level_from_distance(close, atr_value, latest.get("distance_to_session_low_atr"), direction="down")
    session_high = _level_from_distance(close, atr_value, latest.get("distance_to_session_high_atr"), direction="up")
    day_low = _level_from_distance(close, atr_value, latest.get("distance_to_day_low_atr"), direction="down")
    day_high = _level_from_distance(close, atr_value, latest.get("distance_to_day_high_atr"), direction="up")
    h4_low = _level_from_distance(close, atr_value, latest.get("distance_to_h4_low_atr"), direction="down")
    h4_high = _level_from_distance(close, atr_value, latest.get("distance_to_h4_high_atr"), direction="up")
    d1_low = _level_from_distance(close, atr_value, latest.get("distance_to_d1_low_atr"), direction="down")
    d1_high = _level_from_distance(close, atr_value, latest.get("distance_to_d1_high_atr"), direction="up")

    _append_zone(support_zones, "swing_low_12", None if swing_low is None else swing_low - pad, None if swing_low is None else swing_low + pad, 0.90)
    _append_zone(support_zones, "range_low_24", None if range_low is None else range_low - (pad * 1.15), None if range_low is None else range_low + (pad * 1.15), 1.10)
    _append_zone(support_zones, "session_low", None if session_low is None else session_low - pad, None if session_low is None else session_low + pad, 0.95)
    _append_zone(support_zones, "day_low", None if day_low is None else day_low - (pad * 1.15), None if day_low is None else day_low + (pad * 1.15), 1.00)
    _append_zone(support_zones, "h4_low", None if h4_low is None else h4_low - pad, None if h4_low is None else h4_low + pad, 1.10)
    _append_zone(support_zones, "d1_low", None if d1_low is None else d1_low - (pad * 1.20), None if d1_low is None else d1_low + (pad * 1.20), 0.90)
    _append_zone(
        support_zones,
        "bullish_fvg",
        _safe_float(latest.get("last_bullish_fvg_low")),
        _safe_float(latest.get("last_bullish_fvg_high")),
        1.25,
    )

    _append_zone(resistance_zones, "swing_high_12", None if swing_high is None else swing_high - pad, None if swing_high is None else swing_high + pad, 0.90)
    _append_zone(resistance_zones, "range_high_24", None if range_high is None else range_high - (pad * 1.15), None if range_high is None else range_high + (pad * 1.15), 1.10)
    _append_zone(resistance_zones, "session_high", None if session_high is None else session_high - pad, None if session_high is None else session_high + pad, 0.95)
    _append_zone(resistance_zones, "day_high", None if day_high is None else day_high - (pad * 1.15), None if day_high is None else day_high + (pad * 1.15), 1.00)
    _append_zone(resistance_zones, "h4_high", None if h4_high is None else h4_high - pad, None if h4_high is None else h4_high + pad, 1.10)
    _append_zone(resistance_zones, "d1_high", None if d1_high is None else d1_high - (pad * 1.20), None if d1_high is None else d1_high + (pad * 1.20), 0.90)
    _append_zone(
        resistance_zones,
        "bearish_fvg",
        _safe_float(latest.get("last_bearish_fvg_low")),
        _safe_float(latest.get("last_bearish_fvg_high")),
        1.25,
    )

    if regime_context.get("regime") == "trend_up":
        buy_zone = regime_context.get("pullback_buy_zone") or []
        if len(buy_zone) == 2:
            _append_zone(support_zones, "ema_pullback", _safe_float(buy_zone[0]), _safe_float(buy_zone[1]), 1.35)
    elif regime_context.get("regime") == "trend_down":
        sell_zone = regime_context.get("pullback_sell_zone") or []
        if len(sell_zone) == 2:
            _append_zone(resistance_zones, "ema_pullback", _safe_float(sell_zone[0]), _safe_float(sell_zone[1]), 1.35)

    support_clusters = _merge_zone_clusters(support_zones, atr_value, config.planner_zone_merge_atr)
    resistance_clusters = _merge_zone_clusters(resistance_zones, atr_value, config.planner_zone_merge_atr)
    main_support = _select_zone_cluster(
        support_clusters,
        close,
        atr_value,
        side="support",
        near_atr=config.planner_near_zone_atr,
    )
    main_resistance = _select_zone_cluster(
        resistance_clusters,
        close,
        atr_value,
        side="resistance",
        near_atr=config.planner_near_zone_atr,
    )

    if main_support and close <= main_support["max"] + (atr_value * 0.20):
        price_location = "near_support"
    elif main_resistance and close >= main_resistance["min"] - (atr_value * 0.20):
        price_location = "near_resistance"
    else:
        price_location = "middle"

    support_floor = (main_support["min"] - (atr_value * config.planner_sl_buffer_atr)) if main_support else close - (atr_value * 1.20)
    resistance_ceiling = (main_resistance["max"] + (atr_value * config.planner_sl_buffer_atr)) if main_resistance else close + (atr_value * 1.20)

    def _rr_targets(entry_low: float, entry_high: float, stop_loss: float, side: str) -> tuple[float, float]:
        entry_mid = (entry_low + entry_high) / 2.0
        risk = max(abs(entry_mid - stop_loss), atr_value * 0.35, min_stop_distance)
        min_gap = max(point_size * 80.0, min_target1_distance * 0.20)
        if side == "BUY":
            target_1 = max(entry_mid + (risk * config.take_profit_rr_1), entry_mid + min_target1_distance)
            target_2 = max(entry_mid + (risk * config.take_profit_rr_2), entry_mid + min_target2_distance)
            target_1 = min(target_1, entry_mid + (atr_value * config.planner_max_target1_atr))
            target_2 = min(target_2, entry_mid + (atr_value * config.planner_max_target2_atr))
            if target_2 <= target_1 + min_gap:
                target_2 = target_1 + min_gap
        else:
            target_1 = min(entry_mid - (risk * config.take_profit_rr_1), entry_mid - min_target1_distance)
            target_2 = min(entry_mid - (risk * config.take_profit_rr_2), entry_mid - min_target2_distance)
            target_1 = max(target_1, entry_mid - (atr_value * config.planner_max_target1_atr))
            target_2 = max(target_2, entry_mid - (atr_value * config.planner_max_target2_atr))
            if target_2 >= target_1 - min_gap:
                target_2 = target_1 - min_gap
        return target_1, target_2

    plan_a: dict | None = None
    plan_b: dict | None = None
    regime = str(regime_context.get("regime", "transition") or "transition")
    forecast_action = str(forecast_context.get("action", "WAIT") or "WAIT").upper()
    pattern = str(chart_pattern_context.get("pattern", "other") or "other")
    strategy_type = "trend_following"
    logic_name = "pullback_or_breakout"

    if regime == "trend_up":
        logic_name = "buy_pullback_only"
        entry_zone = main_support or {"min": close - atr_value * 0.55, "max": close - atr_value * 0.20}
        stop_loss = entry_zone["min"] - (atr_value * config.planner_sl_buffer_atr)
        stop_loss = _apply_min_stop_distance((entry_zone["min"] + entry_zone["max"]) / 2.0, stop_loss, "BUY", min_stop_distance)
        tp1, tp2 = _rr_targets(entry_zone["min"], entry_zone["max"], stop_loss, "BUY")
        plan_a = _build_trade_plan(
            name="PLAN A",
            side="BUY",
            entry_min=entry_zone["min"],
            entry_max=entry_zone["max"],
            stop_loss=stop_loss,
            take_profit_1=tp1,
            take_profit_2=tp2,
            trigger="pullback",
            note="buy pullback at support",
        )

        breakout_level = _safe_float(forecast_context.get("trigger")) or (main_resistance["max"] if main_resistance else close + atr_value * 0.60)
        entry_min = breakout_level + (atr_value * config.planner_breakout_buffer_atr)
        entry_max = entry_min + (atr_value * 0.12)
        breakout_stop = max((main_support["min"] if main_support else close) - (atr_value * 0.10), breakout_level - atr_value * 0.85)
        breakout_stop = _apply_min_stop_distance((entry_min + entry_max) / 2.0, breakout_stop, "BUY", min_stop_distance)
        tp1, tp2 = _rr_targets(entry_min, entry_max, breakout_stop, "BUY")
        plan_b = _build_trade_plan(
            name="PLAN B",
            side="BUY",
            entry_min=entry_min,
            entry_max=entry_max,
            stop_loss=breakout_stop,
            take_profit_1=tp1,
            take_profit_2=tp2,
            trigger="breakout",
            note="buy only after resistance breaks",
        )
        playbook_bias = "buy_today"
    elif regime == "trend_down":
        logic_name = "sell_pullback_only"
        entry_zone = main_resistance or {"min": close + atr_value * 0.20, "max": close + atr_value * 0.55}
        stop_loss = entry_zone["max"] + (atr_value * config.planner_sl_buffer_atr)
        stop_loss = _apply_min_stop_distance((entry_zone["min"] + entry_zone["max"]) / 2.0, stop_loss, "SELL", min_stop_distance)
        tp1, tp2 = _rr_targets(entry_zone["min"], entry_zone["max"], stop_loss, "SELL")
        plan_a = _build_trade_plan(
            name="PLAN A",
            side="SELL",
            entry_min=entry_zone["min"],
            entry_max=entry_zone["max"],
            stop_loss=stop_loss,
            take_profit_1=tp1,
            take_profit_2=tp2,
            trigger="pullback",
            note="sell pullback at resistance",
        )

        breakdown_level = _safe_float(forecast_context.get("trigger")) or (main_support["min"] if main_support else close - atr_value * 0.60)
        entry_max = breakdown_level - (atr_value * config.planner_breakout_buffer_atr)
        entry_min = entry_max - (atr_value * 0.12)
        breakdown_stop = min((main_resistance["max"] if main_resistance else close) + (atr_value * 0.10), breakdown_level + atr_value * 0.85)
        breakdown_stop = _apply_min_stop_distance((entry_min + entry_max) / 2.0, breakdown_stop, "SELL", min_stop_distance)
        tp1, tp2 = _rr_targets(entry_min, entry_max, breakdown_stop, "SELL")
        plan_b = _build_trade_plan(
            name="PLAN B",
            side="SELL",
            entry_min=entry_min,
            entry_max=entry_max,
            stop_loss=breakdown_stop,
            take_profit_1=tp1,
            take_profit_2=tp2,
            trigger="breakdown",
            note="sell only after support breaks",
        )
        playbook_bias = "sell_today"
    elif regime == "sideway":
        strategy_type = "range_trading"
        logic_name = "sell_high_buy_low"
        range_buy_zone = {
            "min": _safe_float(regime_context.get("buy_zone_min")) or close - atr_value,
            "max": _safe_float(regime_context.get("buy_zone_max")) or close - atr_value * 0.35,
        }
        range_sell_zone = {
            "min": _safe_float(regime_context.get("sell_zone_min")) or close + atr_value * 0.35,
            "max": _safe_float(regime_context.get("sell_zone_max")) or close + atr_value,
        }
        if range_buy_zone["min"] > range_buy_zone["max"]:
            range_buy_zone["min"], range_buy_zone["max"] = range_buy_zone["max"], range_buy_zone["min"]
        if range_sell_zone["min"] > range_sell_zone["max"]:
            range_sell_zone["min"], range_sell_zone["max"] = range_sell_zone["max"], range_sell_zone["min"]

        base_buy_zone = _normalize_zone_dict(main_support, range_buy_zone["min"], range_buy_zone["max"]) if main_support else range_buy_zone
        base_sell_zone = _normalize_zone_dict(main_resistance, range_sell_zone["min"], range_sell_zone["max"]) if main_resistance else range_sell_zone
        buy_zone = _prefer_range_zone(base_buy_zone, range_buy_zone, atr_value, "BUY")
        sell_zone = _prefer_range_zone(base_sell_zone, range_sell_zone, atr_value, "SELL")
        breakout_detected = bool(regime_context.get("breakout_detected", False))
        breakout_side = str(regime_context.get("breakout_side", "none"))
        buy_stop = buy_zone["min"] - (atr_value * config.planner_sl_buffer_atr)
        sell_stop = sell_zone["max"] + (atr_value * config.planner_sl_buffer_atr)
        buy_stop = _apply_min_stop_distance((buy_zone["min"] + buy_zone["max"]) / 2.0, buy_stop, "BUY", min_stop_distance)
        sell_stop = _apply_min_stop_distance((sell_zone["min"] + sell_zone["max"]) / 2.0, sell_stop, "SELL", min_stop_distance)
        range_mid = _safe_float(regime_context.get("range_mid")) or ((buy_zone["max"] + sell_zone["min"]) / 2.0)
        if breakout_detected and breakout_side == "up":
            strategy_type = "trend_following"
            logic_name = "breakout_retest_after_range"
            breakout_level = sell_zone["max"]
            entry_min = breakout_level - (atr_value * 0.10)
            entry_max = breakout_level + (atr_value * 0.18)
            stop_loss = breakout_level - (atr_value * 0.55)
            stop_loss = _apply_min_stop_distance((entry_min + entry_max) / 2.0, stop_loss, "BUY", min_stop_distance)
            tp1, tp2 = _rr_targets(entry_min, entry_max, stop_loss, "BUY")
            plan_a = _build_trade_plan(
                name="PLAN A",
                side="BUY",
                entry_min=entry_min,
                entry_max=entry_max,
                stop_loss=stop_loss,
                take_profit_1=tp1,
                take_profit_2=tp2,
                trigger="breakout_retest",
                note="range breakout up, buy retest only",
            )
            playbook_bias = "switch_to_trend_buy"
        elif breakout_detected and breakout_side == "down":
            strategy_type = "trend_following"
            logic_name = "breakdown_retest_after_range"
            breakdown_level = buy_zone["min"]
            entry_min = breakdown_level - (atr_value * 0.18)
            entry_max = breakdown_level + (atr_value * 0.10)
            stop_loss = breakdown_level + (atr_value * 0.55)
            stop_loss = _apply_min_stop_distance((entry_min + entry_max) / 2.0, stop_loss, "SELL", min_stop_distance)
            tp1, tp2 = _rr_targets(entry_min, entry_max, stop_loss, "SELL")
            plan_a = _build_trade_plan(
                name="PLAN A",
                side="SELL",
                entry_min=entry_min,
                entry_max=entry_max,
                stop_loss=stop_loss,
                take_profit_1=tp1,
                take_profit_2=tp2,
                trigger="breakdown_retest",
                note="range breakout down, sell retest only",
            )
            playbook_bias = "switch_to_trend_sell"
        else:
            buy_entry_mid = (buy_zone["min"] + buy_zone["max"]) / 2.0
            sell_entry_mid = (sell_zone["min"] + sell_zone["max"]) / 2.0
            # Keep mean-reversion intent but ensure TP remains on the correct side of entry.
            buy_tp1 = max(range_mid, buy_entry_mid + min_target1_distance)
            buy_tp2 = max(sell_zone["min"], buy_tp1 + min_target2_distance * 0.30)
            sell_tp1 = min(range_mid, sell_entry_mid - min_target1_distance)
            sell_tp2 = min(buy_zone["max"], sell_tp1 - min_target2_distance * 0.30)
            plan_a = _build_trade_plan(
                name="PLAN A",
                side="BUY",
                entry_min=buy_zone["min"],
                entry_max=buy_zone["max"],
                stop_loss=buy_stop,
                take_profit_1=buy_tp1,
                take_profit_2=buy_tp2,
                trigger="zone_reclaim",
                note="buy only when lower zone holds",
            )
            plan_b = _build_trade_plan(
                name="PLAN B",
                side="SELL",
                entry_min=sell_zone["min"],
                entry_max=sell_zone["max"],
                stop_loss=sell_stop,
                take_profit_1=sell_tp1,
                take_profit_2=sell_tp2,
                trigger="zone_reject",
                note="sell only when upper zone rejects",
            )
            playbook_bias = "sideway_two_way"
    else:
        prefer_buy = forecast_action == "BUY" or (forecast_action == "WAIT" and market_bias == "bull" and bias_score > 0.0)
        prefer_sell = forecast_action == "SELL" or (forecast_action == "WAIT" and market_bias == "bear" and bias_score < 0.0)
        if prefer_buy and main_support:
            buy_stop = main_support["min"] - (atr_value * config.planner_sl_buffer_atr)
            buy_stop = _apply_min_stop_distance((main_support["min"] + main_support["max"]) / 2.0, buy_stop, "BUY", min_stop_distance)
            tp1, tp2 = _rr_targets(main_support["min"], main_support["max"], buy_stop, "BUY")
            plan_a = _build_trade_plan(
                name="PLAN A",
                side="BUY",
                entry_min=main_support["min"],
                entry_max=main_support["max"],
                stop_loss=buy_stop,
                take_profit_1=tp1,
                take_profit_2=tp2,
                trigger="reclaim",
                note="buy if support reclaims and structure turns up",
            )
        elif prefer_sell and main_resistance:
            sell_stop = main_resistance["max"] + (atr_value * config.planner_sl_buffer_atr)
            sell_stop = _apply_min_stop_distance((main_resistance["min"] + main_resistance["max"]) / 2.0, sell_stop, "SELL", min_stop_distance)
            tp1, tp2 = _rr_targets(main_resistance["min"], main_resistance["max"], sell_stop, "SELL")
            plan_a = _build_trade_plan(
                name="PLAN A",
                side="SELL",
                entry_min=main_resistance["min"],
                entry_max=main_resistance["max"],
                stop_loss=sell_stop,
                take_profit_1=tp1,
                take_profit_2=tp2,
                trigger="rejection",
                note="sell if resistance rejects and structure rolls over",
            )

        if pattern in {"descending_triangle", "descending_channel"} and main_support:
            breakdown_level = main_support["min"]
            entry_max = breakdown_level - (atr_value * config.planner_breakout_buffer_atr)
            entry_min = entry_max - (atr_value * 0.12)
            stop_loss = (main_resistance["max"] + atr_value * 0.08) if main_resistance else breakdown_level + atr_value * 0.90
            stop_loss = _apply_min_stop_distance((entry_min + entry_max) / 2.0, stop_loss, "SELL", min_stop_distance)
            tp1, tp2 = _rr_targets(entry_min, entry_max, stop_loss, "SELL")
            plan_b = _build_trade_plan(
                name="PLAN B",
                side="SELL",
                entry_min=entry_min,
                entry_max=entry_max,
                stop_loss=stop_loss,
                take_profit_1=tp1,
                take_profit_2=tp2,
                trigger="breakdown",
                note="sell only if support breaks cleanly",
            )
        elif pattern in {"ascending_triangle", "ascending_channel"} and main_resistance:
            breakout_level = main_resistance["max"]
            entry_min = breakout_level + (atr_value * config.planner_breakout_buffer_atr)
            entry_max = entry_min + (atr_value * 0.12)
            stop_loss = (main_support["min"] - atr_value * 0.08) if main_support else breakout_level - atr_value * 0.90
            stop_loss = _apply_min_stop_distance((entry_min + entry_max) / 2.0, stop_loss, "BUY", min_stop_distance)
            tp1, tp2 = _rr_targets(entry_min, entry_max, stop_loss, "BUY")
            plan_b = _build_trade_plan(
                name="PLAN B",
                side="BUY",
                entry_min=entry_min,
                entry_max=entry_max,
                stop_loss=stop_loss,
                take_profit_1=tp1,
                take_profit_2=tp2,
                trigger="breakout",
                note="buy only if resistance breaks cleanly",
            )
        playbook_bias = "buy_today" if prefer_buy else ("sell_today" if prefer_sell else "wait_for_break")

    min_rr = config.range_min_reward_to_risk if regime == "sideway" else config.planner_min_rr_threshold
    plan_a, plan_a_error = _validate_trade_plan(plan_a, min_rr=min_rr) if plan_a else (None, "plan_a_missing")
    plan_b, plan_b_error = _validate_trade_plan(plan_b, min_rr=min_rr) if plan_b else (None, "plan_b_missing")

    if plan_a and plan_b:
        entry_block_reason = "none"
    elif plan_a:
        entry_block_reason = f"plan_b_blocked:{plan_b_error}"
    elif plan_b:
        entry_block_reason = f"plan_a_blocked:{plan_a_error}"
    else:
        entry_block_reason = f"all_plans_blocked:{plan_a_error}|{plan_b_error}"

    confirmation_reason = "confirmation_missing"
    suggested_action = str(regime_context.get("suggested_action", "wait_clarity") or "wait_clarity")
    if suggested_action in {"watch_buy_confirmed", "watch_sell_confirmed"}:
        confirmation_reason = "rejection_or_engulfing_confirmed"
    elif suggested_action in {"watch_buy_breakout", "watch_sell_breakout"}:
        confirmation_reason = "breakout_watch_needs_close_confirmation"
    elif suggested_action in {"watch_buy_pullback", "watch_sell_pullback"}:
        confirmation_reason = "trend_pullback_wait_reclaim"

    strategy_switch_reason = str(regime_context.get("regime_reason", "none") or "none")
    execution_side_now = "WAIT"
    if regime == "trend_up":
        execution_side_now = "BUY"
    elif regime == "trend_down":
        execution_side_now = "SELL"
    elif strategy_type == "range_trading":
        if price_location == "near_support":
            execution_side_now = "BUY"
        elif price_location == "near_resistance":
            execution_side_now = "SELL"

    return {
        "strategy_type": strategy_type,
        "logic": logic_name,
        "playbook_bias": playbook_bias,
        "price_location": price_location,
        "support_zone": main_support,
        "resistance_zone": main_resistance,
        "support_clusters": support_clusters,
        "resistance_clusters": resistance_clusters,
        "plan_a": plan_a,
        "plan_b": plan_b,
        "invalidation_level": support_floor if playbook_bias.startswith("buy") else resistance_ceiling,
        "confirmation_reason": confirmation_reason,
        "entry_block_reason": entry_block_reason,
        "strategy_switch_reason": strategy_switch_reason,
        "execution_side_now": execution_side_now,
        "plan_validation": {
            "plan_a_error": plan_a_error,
            "plan_b_error": plan_b_error,
            "min_rr": float(min_rr),
        },
    }


def _select_trade_plan(zone_plan_context: dict, action: str, setup_name: str) -> dict | None:
    action_upper = str(action or "WAIT").upper()
    if action_upper not in {"BUY", "SELL"}:
        return None

    plans = [
        plan
        for plan in [zone_plan_context.get("plan_a"), zone_plan_context.get("plan_b")]
        if isinstance(plan, dict)
    ]
    plans = [plan for plan in plans if str(plan.get("side", "")).upper() == action_upper]
    if not plans:
        return None

    setup = str(setup_name or "none")
    preferred_triggers = {
        "session_breakout": {"breakout", "breakdown", "breakout_retest", "breakdown_retest"},
        "range_reversion": {"zone_reclaim", "zone_reject", "reclaim", "rejection"},
        "trend_pullback": {"pullback", "reclaim", "rejection", "zone_reclaim", "zone_reject"},
        "fvg_retest": {"pullback", "reclaim", "rejection", "zone_reclaim", "zone_reject"},
    }.get(setup, {"pullback", "reclaim", "rejection", "breakout", "breakdown", "zone_reclaim", "zone_reject"})

    for plan in plans:
        if str(plan.get("trigger", "")).lower() in preferred_triggers:
            return plan
    return plans[0]


def _apply_selected_trade_plan(signal_payload: dict, selected_plan: dict | None) -> dict:
    if not selected_plan:
        return signal_payload

    validated_plan, plan_error = _validate_trade_plan(selected_plan, min_rr=1.0)
    if not validated_plan:
        updated_invalid = dict(signal_payload)
        updated_invalid["signal_state"] = "no-trade"
        updated_invalid["action"] = "WAIT"
        updated_invalid["reason"] = str(plan_error or "selected_plan_invalid")
        return updated_invalid

    updated = dict(signal_payload)
    entry_min = float(validated_plan["entry_min"])
    entry_max = float(validated_plan["entry_max"])
    entry_price = (entry_min + entry_max) / 2.0
    stop_loss = float(validated_plan["stop_loss"])
    take_profit_1 = float(validated_plan["take_profit_1"])
    take_profit_2 = float(validated_plan["take_profit_2"])
    risk_distance = abs(entry_price - stop_loss)
    reward_to_risk = abs((take_profit_1 - entry_price) / risk_distance) if risk_distance > 0 else updated.get("reward_to_risk")

    updated["entry_min"] = entry_min
    updated["entry_max"] = entry_max
    updated["entry_price"] = entry_price
    updated["stop_loss"] = stop_loss
    updated["take_profit_1"] = take_profit_1
    updated["take_profit_2"] = take_profit_2
    if reward_to_risk is not None:
        updated["reward_to_risk"] = float(reward_to_risk)
    updated["trade_plan_name"] = str(validated_plan.get("name", "PLAN"))
    updated["trade_plan_trigger"] = str(validated_plan.get("trigger", "wait"))
    updated["trade_plan_note"] = str(validated_plan.get("note", ""))
    updated["entry_type"] = str(validated_plan.get("entry_type", _entry_type_for_trigger(updated["trade_plan_trigger"])))
    return updated


def _regime_context(latest: pd.Series, config: ModelConfig) -> dict:
    range_low = latest.get("rolling_low_24")
    range_high = latest.get("rolling_high_24")
    range_width_atr = latest.get("range_width_24_atr")
    range_position = latest.get("range_position_24")
    trend_pressure = latest.get("trend_pressure")
    ema_gap_atr = latest.get("ema_gap_atr")
    m15_trend_gap_atr = latest.get("m15_trend_gap_atr")
    adx_14 = latest.get("adx_14")
    plus_di_14 = latest.get("plus_di_14")
    minus_di_14 = latest.get("minus_di_14")
    ema_fast_slope_3 = latest.get("ema_fast_slope_3")
    atr_regime_48 = latest.get("atr_regime_48")
    body_abs_atr = latest.get("body_abs_atr")
    close_outside_ema_envelope_atr = latest.get("close_outside_ema_envelope_atr")

    values = [
        range_low,
        range_high,
        range_width_atr,
        range_position,
        trend_pressure,
        ema_gap_atr,
        m15_trend_gap_atr,
        adx_14,
        plus_di_14,
        minus_di_14,
        ema_fast_slope_3,
        atr_regime_48,
        body_abs_atr,
        close_outside_ema_envelope_atr,
    ]
    if any(pd.isna(value) for value in values):
        return {}

    close = float(latest.get("close", np.nan))
    atr_value = max(float(latest.get("atr_14", 0.0) or 0.0), 1e-6)
    range_low = float(range_low)
    range_high = float(range_high)
    range_width = range_high - range_low
    if range_width <= 0:
        return {}

    range_position = float(range_position)
    trend_pressure = float(trend_pressure)
    ema_gap_atr = float(ema_gap_atr)
    m15_trend_gap_atr = float(m15_trend_gap_atr)
    adx_14 = float(adx_14)
    plus_di_14 = float(plus_di_14)
    minus_di_14 = float(minus_di_14)
    dmi_spread = plus_di_14 - minus_di_14
    ema_fast_slope_3 = float(ema_fast_slope_3)
    atr_regime_48 = float(atr_regime_48)
    body_abs_atr = float(body_abs_atr)
    close_outside_ema_envelope_atr = float(close_outside_ema_envelope_atr)
    volume_ratio_12 = float(latest.get("volume_ratio_12", 0.0) or 0.0)
    close_to_low = float(latest.get("close_to_low", 0.0) or 0.0)
    close_to_high = float(latest.get("close_to_high", 0.0) or 0.0)

    structure_up_score = (
        float(latest.get("structure_break_up_fast", 0.0) or 0.0) * config.regime_structure_shift_fast_weight
        + float(latest.get("structure_break_up_slow", 0.0) or 0.0) * config.regime_structure_shift_slow_weight
        + float(latest.get("liquidity_sweep_low_fast", 0.0) or 0.0) * 0.35
    )
    structure_down_score = (
        float(latest.get("structure_break_down_fast", 0.0) or 0.0) * config.regime_structure_shift_fast_weight
        + float(latest.get("structure_break_down_slow", 0.0) or 0.0) * config.regime_structure_shift_slow_weight
        + float(latest.get("liquidity_sweep_high_fast", 0.0) or 0.0) * 0.35
    )

    trending_strength = (
        adx_14 >= config.regime_adx_trending_min
        or abs(trend_pressure) >= 1.10
        or abs(ema_fast_slope_3) >= config.regime_ema_slope_min_atr
    )
    range_strength = (
        adx_14 <= config.regime_adx_range_max
        and 2.0 <= float(range_width_atr) <= 8.5
        and abs(trend_pressure) < 1.10
        and abs(ema_gap_atr) < 0.55
        and abs(m15_trend_gap_atr) < 0.85
    )

    breakout_up = (
        close > (range_high + (atr_value * config.range_breakout_buffer_atr))
        and body_abs_atr >= config.regime_breakout_displacement_min_atr
        and volume_ratio_12 >= max(config.range_breakout_volume_ratio_min, config.regime_breakout_volume_ratio_min)
        and atr_regime_48 >= config.regime_breakout_atr_expansion_min
        and close_to_low >= max(config.range_breakout_close_edge_min, config.regime_breakout_retain_ratio_min)
    )
    breakout_down = (
        close < (range_low - (atr_value * config.range_breakout_buffer_atr))
        and body_abs_atr >= config.regime_breakout_displacement_min_atr
        and volume_ratio_12 >= max(config.range_breakout_volume_ratio_min, config.regime_breakout_volume_ratio_min)
        and atr_regime_48 >= config.regime_breakout_atr_expansion_min
        and close_to_high >= max(config.range_breakout_close_edge_min, config.regime_breakout_retain_ratio_min)
    )
    breakout_override = bool(breakout_up or breakout_down)

    recalc_triggers: list[str] = []
    if breakout_up or breakout_down:
        recalc_triggers.append("range_breakout")
    if body_abs_atr >= config.regime_recalc_displacement_min_atr:
        recalc_triggers.append("displacement_candle")
    if volume_ratio_12 >= config.regime_recalc_volume_spike_min:
        recalc_triggers.append("volume_spike")
    if atr_regime_48 >= config.regime_recalc_atr_expansion_min:
        recalc_triggers.append("atr_expansion")
    if close_outside_ema_envelope_atr >= 1.00:
        recalc_triggers.append("close_outside_ema_envelope")
    if float(latest.get("session_breakout_above", 0.0) or 0.0) >= 1.0 or float(latest.get("session_breakout_below", 0.0) or 0.0) >= 1.0:
        recalc_triggers.append("session_boundary_break")

    regime_reason = "transition_signals_mixed"
    if breakout_override and breakout_up:
        regime = "trend_up"
        regime_reason = "breakout_override_up_close_above_range_with_momentum"
    elif breakout_override and breakout_down:
        regime = "trend_down"
        regime_reason = "breakout_override_down_close_below_range_with_momentum"
    elif trending_strength and ((trend_pressure > 0.35 and dmi_spread > 0.0) or structure_up_score > structure_down_score + 0.20):
        regime = "trend_up"
        regime_reason = "trend_strength_up_adx_dmi_structure"
    elif trending_strength and ((trend_pressure < -0.35 and dmi_spread < 0.0) or structure_down_score > structure_up_score + 0.20):
        regime = "trend_down"
        regime_reason = "trend_strength_down_adx_dmi_structure"
    elif range_strength:
        regime = "sideway"
        regime_reason = "range_strength_low_adx_and_flat_slope"
    else:
        regime = "transition"

    buy_zone_min = range_low + (range_width * 0.05)
    buy_zone_max = range_low + (range_width * 0.25)
    sell_zone_min = range_high - (range_width * 0.25)
    sell_zone_max = range_high - (range_width * 0.05)
    long_confirmations, short_confirmations = _sideway_confirmations(latest)
    near_low_zone = float(latest.get("near_range_low_zone", 0.0) or 0.0) >= 1.0
    near_high_zone = float(latest.get("near_range_high_zone", 0.0) or 0.0) >= 1.0

    if breakout_up:
        suggested_action = "watch_buy_breakout"
    elif breakout_down:
        suggested_action = "watch_sell_breakout"
    elif regime == "trend_up":
        suggested_action = "watch_buy_pullback" if close <= float(latest.get("ema_fast", close) or close) else "watch_buy_breakout"
    elif regime == "trend_down":
        suggested_action = "watch_sell_pullback" if close >= float(latest.get("ema_fast", close) or close) else "watch_sell_breakout"
    elif near_low_zone and long_confirmations:
        suggested_action = "watch_buy_confirmed"
    elif near_high_zone and short_confirmations:
        suggested_action = "watch_sell_confirmed"
    elif range_position <= 0.30:
        suggested_action = "watch_buy"
    elif range_position >= 0.70:
        suggested_action = "watch_sell"
    else:
        suggested_action = "wait_middle"

    if regime == "trend_up":
        breakout_level = float(latest.get("rolling_high_12", close) or close)
        pullback_buy_zone = [
            min(float(latest.get("ema_fast", close) or close), float(latest.get("ema_slow", close) or close)),
            max(float(latest.get("ema_fast", close) or close), float(latest.get("ema_slow", close) or close)),
        ]
        pullback_sell_zone = None
    elif regime == "trend_down":
        breakout_level = float(latest.get("rolling_low_12", close) or close)
        pullback_sell_zone = [
            min(float(latest.get("ema_fast", close) or close), float(latest.get("ema_slow", close) or close)),
            max(float(latest.get("ema_fast", close) or close), float(latest.get("ema_slow", close) or close)),
        ]
        pullback_buy_zone = None
    else:
        breakout_level = None
        pullback_buy_zone = None
        pullback_sell_zone = None

    return {
        "regime": regime,
        "range_low": range_low,
        "range_high": range_high,
        "range_mid": (range_low + range_high) / 2.0,
        "range_position": range_position,
        "buy_zone_min": buy_zone_min,
        "buy_zone_max": buy_zone_max,
        "sell_zone_min": sell_zone_min,
        "sell_zone_max": sell_zone_max,
        "strategy_type": "range_trading" if regime == "sideway" else "trend_following",
        "logic": "sell_high_buy_low" if regime == "sideway" else ("buy_pullback_only" if regime == "trend_up" else ("sell_pullback_only" if regime == "trend_down" else "wait_clarity")),
        "breakout_detected": breakout_override,
        "breakout_side": "up" if breakout_up else ("down" if breakout_down else "none"),
        "regime_shifted": breakout_override,
        "recalc_triggers": recalc_triggers,
        "regime_reason": regime_reason,
        "suggested_action": suggested_action,
        "long_confirmations": long_confirmations,
        "short_confirmations": short_confirmations,
        "long_confirmation_ready": bool(long_confirmations and near_low_zone),
        "short_confirmation_ready": bool(short_confirmations and near_high_zone),
        "trend_pressure": trend_pressure,
        "adx_14": adx_14,
        "plus_di_14": plus_di_14,
        "minus_di_14": minus_di_14,
        "dmi_spread_14": dmi_spread,
        "ema_fast": float(latest.get("ema_fast", close) or close),
        "ema_slow": float(latest.get("ema_slow", close) or close),
        "ema_fast_slope_3": ema_fast_slope_3,
        "pullback_buy_zone": pullback_buy_zone,
        "pullback_sell_zone": pullback_sell_zone,
        "breakout_level": breakout_level,
        "regime_score": {
            "range": float(1.0 if range_strength else 0.0),
            "trend_up": float(max(0.0, (trend_pressure + max(dmi_spread, 0.0) / 25.0))),
            "trend_down": float(max(0.0, (-trend_pressure + max(-dmi_spread, 0.0) / 25.0))),
        },
    }


def _forecast_context(
    latest: pd.Series,
    regime_context: dict,
    chart_pattern_context: dict,
    market_structure_context: dict,
    market_bias: str,
    bias_score: float,
) -> dict:
    regime = str(regime_context.get("regime", latest.get("market_regime", "transition")) or "transition")
    close = float(latest.get("close", 0.0) or 0.0)
    atr_value = max(float(latest.get("atr_14", 0.0) or 0.0), 1e-6)
    long_structure = float(market_structure_context.get("long_score", 0.0) or 0.0)
    short_structure = float(market_structure_context.get("short_score", 0.0) or 0.0)
    topdown_long = float(market_structure_context.get("topdown_long_score", 0.0) or 0.0)
    topdown_short = float(market_structure_context.get("topdown_short_score", 0.0) or 0.0)
    topdown_bias = float(market_structure_context.get("topdown_bias_score", 0.0) or 0.0)
    higher_tf_range = bool(market_structure_context.get("higher_tf_range_regime", False))
    long_pattern = float(chart_pattern_context.get("long_alignment_score", 0.0) or 0.0)
    short_pattern = float(chart_pattern_context.get("short_alignment_score", 0.0) or 0.0)
    range_pattern = float(chart_pattern_context.get("range_alignment_score", 0.0) or 0.0)

    buy_score = max(bias_score, 0.0) * 0.35 + long_structure * 0.45 + long_pattern * 0.25 + topdown_long * 0.30
    sell_score = max(-bias_score, 0.0) * 0.35 + short_structure * 0.45 + short_pattern * 0.25 + topdown_short * 0.30
    trigger = None
    invalidation = None
    target = None
    plan = "wait for clearer structure"

    if regime == "trend_up":
        buy_score += 0.85
        trigger = float(regime_context.get("breakout_level", close))
        buy_zone = regime_context.get("pullback_buy_zone", [close - atr_value, close])
        invalidation = float(min(buy_zone)) - atr_value * 0.35
        target = trigger + atr_value * 1.2
        plan = "prefer BUY on pullback or breakout continuation"
    elif regime == "trend_down":
        sell_score += 0.85
        trigger = float(regime_context.get("breakout_level", close))
        sell_zone = regime_context.get("pullback_sell_zone", [close, close + atr_value])
        invalidation = float(max(sell_zone)) + atr_value * 0.35
        target = trigger - atr_value * 1.2
        plan = "prefer SELL on pullback or breakdown continuation"
    elif regime == "sideway":
        range_position = float(regime_context.get("range_position", 0.5) or 0.5)
        buy_ready = bool(regime_context.get("long_confirmation_ready", False))
        sell_ready = bool(regime_context.get("short_confirmation_ready", False))
        breakout_detected = bool(regime_context.get("breakout_detected", False))
        breakout_side = str(regime_context.get("breakout_side", "none"))
        if higher_tf_range:
            buy_score += 0.25
            sell_score += 0.25
        buy_score += max(0.0, 0.45 - range_position) * 3.0 + range_pattern * 0.35
        sell_score += max(0.0, range_position - 0.55) * 3.0 + range_pattern * 0.35
        if buy_ready:
            buy_score += 0.80
        if sell_ready:
            sell_score += 0.80
        if breakout_detected and breakout_side == "up":
            buy_score += 1.00
            trigger = float(regime_context.get("range_high", close))
            invalidation = float(regime_context.get("range_high", close)) - atr_value * 0.35
            target = float(regime_context.get("range_high", close)) + atr_value * 1.30
            plan = "range broken up; stop mean reversion and wait breakout retest"
        elif breakout_detected and breakout_side == "down":
            sell_score += 1.00
            trigger = float(regime_context.get("range_low", close))
            invalidation = float(regime_context.get("range_low", close)) + atr_value * 0.35
            target = float(regime_context.get("range_low", close)) - atr_value * 1.30
            plan = "range broken down; stop mean reversion and wait breakdown retest"
        elif range_position <= 0.35:
            buy_score += 0.90
            sell_score = max(0.0, sell_score - 0.35)
            trigger = float(regime_context.get("buy_zone_max", close))
            invalidation = float(regime_context.get("range_low", close)) - atr_value * 0.25
            target = float(regime_context.get("range_mid", close))
            plan = "range BUY watch near lower zone"
        elif range_position >= 0.65:
            sell_score += 0.90
            buy_score = max(0.0, buy_score - 0.35)
            trigger = float(regime_context.get("sell_zone_min", close))
            invalidation = float(regime_context.get("range_high", close)) + atr_value * 0.25
            target = float(regime_context.get("range_mid", close))
            plan = "range SELL watch near upper zone"
        else:
            plan = "range middle is lower edge; wait for upper/lower zone"
    else:
        buy_score += long_structure * 0.20
        sell_score += short_structure * 0.20
        plan = "transition market; forecast is weaker until structure resolves"

    if topdown_bias > 0.60:
        buy_score += 0.30
    elif topdown_bias < -0.60:
        sell_score += 0.30

    diff = buy_score - sell_score
    dominant = max(buy_score, sell_score)
    structure_component = float(np.clip(max(long_structure, short_structure) / 2.0, 0.0, 1.0))
    pattern_component = float(np.clip(max(long_pattern, short_pattern, range_pattern) / 1.6, 0.0, 1.0))
    trend_alignment_component = float(np.clip((abs(topdown_bias) + max(abs(diff), 0.0) * 0.20) / 3.0, 0.0, 1.0))
    volatility_component = float(
        np.clip(
            ((float(latest.get("atr_regime_48", 1.0) or 1.0) - 0.70) / 1.60)
            + ((float(latest.get("volume_ratio_12", 1.0) or 1.0) - 1.0) * 0.20),
            0.0,
            1.0,
        )
    )
    confidence = float(
        np.clip(
            (structure_component * 0.30)
            + (pattern_component * 0.20)
            + (trend_alignment_component * 0.30)
            + (volatility_component * 0.20),
            0.0,
            0.98,
        )
    )
    if abs(diff) < 0.12 or dominant < 0.25:
        forecast_action = "WAIT"
        direction = "neutral"
    elif diff > 0:
        forecast_action = "BUY"
        direction = "bullish"
    else:
        forecast_action = "SELL"
        direction = "bearish"

    if market_bias == "bull" and forecast_action == "SELL":
        plan += "; counter-bias, require stronger rejection"
        confidence = max(0.0, confidence - 0.10)
    elif market_bias == "bear" and forecast_action == "BUY":
        plan += "; counter-bias, require stronger reclaim"
        confidence = max(0.0, confidence - 0.10)

    return {
        "action": forecast_action,
        "direction": direction,
        "confidence": confidence,
        "confidence_components": {
            "structure": structure_component,
            "pattern": pattern_component,
            "trend_alignment": trend_alignment_component,
            "volume_volatility": volatility_component,
        },
        "buy_score": float(buy_score),
        "sell_score": float(sell_score),
        "score_layers": {
            "regime_score": float(max(regime_context.get("regime_score", {}).get("trend_up", 0.0), regime_context.get("regime_score", {}).get("trend_down", 0.0), regime_context.get("regime_score", {}).get("range", 0.0))),
            "structure_score": float(max(long_structure, short_structure)),
            "confirmation_score": float(
                (0.80 if bool(regime_context.get("long_confirmation_ready", False)) else 0.0)
                + (0.80 if bool(regime_context.get("short_confirmation_ready", False)) else 0.0)
                + (1.00 if bool(regime_context.get("breakout_detected", False)) else 0.0)
            ),
            "location_score": float(max(0.0, abs(float(regime_context.get("range_position", 0.5) or 0.5) - 0.5))),
            "volatility_volume_score": float(max(0.0, (float(latest.get("atr_regime_48", 1.0) or 1.0) - 1.0)) + max(0.0, (float(latest.get("volume_ratio_12", 1.0) or 1.0) - 1.0))),
            "rr_score": float(max(buy_score, sell_score) / 3.0),
        },
        "plan": plan,
        "trigger": trigger,
        "invalidation": invalidation,
        "target": target,
        "mode": "scout" if forecast_action != "WAIT" and confidence < 0.35 else ("watch" if forecast_action != "WAIT" else "standby"),
    }


def score_signal_frame(bars: pd.DataFrame, artifacts: dict, config: ModelConfig) -> pd.DataFrame:
    features = build_feature_frame(bars, config)
    candidates = generate_candidate_setups(features, config).copy()
    classifier, regressor, threshold, expected_r_threshold, regime_models = _resolve_models(artifacts)
    threshold_shift = float(config.live_probability_threshold_shift)
    expected_r_shift = float(config.live_expected_r_threshold_shift)
    market_bias, bias_score = _market_bias_frame(candidates, config)

    scored = candidates.copy()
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
    scored["blocked_action"] = np.where(scored["is_candidate"] == 1, scored["action"], "WAIT")
    scored["signal_state"] = "no-trade"
    scored["reason"] = np.where(scored["is_candidate"] == 1, "missing_features", "no_valid_candidate")
    scored["probability"] = np.nan
    scored["expected_r"] = np.nan
    scored["edge_score"] = np.nan
    scored["threshold"] = float(np.clip(threshold + threshold_shift, 0.0, 1.0))
    scored["expected_r_threshold"] = float(expected_r_threshold + expected_r_shift)
    scored["active_regime_model"] = "global"

    usable_mask = (scored["is_candidate"] == 1) & scored[FEATURE_COLUMNS].notna().all(axis=1)
    if usable_mask.any():
        model_bundle = {
            "classifier": classifier,
            "regressor": regressor,
            "threshold": threshold,
            "expected_r_threshold": expected_r_threshold,
            "global_bundle": {
                "classifier": classifier,
                "regressor": regressor,
                "threshold": threshold,
                "expected_r_threshold": expected_r_threshold,
            },
            "regime_models": regime_models,
        }
        usable_frame = scored.loc[usable_mask].copy()
        probabilities, predicted_r, thresholds, expected_r_thresholds, active_regime_model = predict_bundle_outputs(
            model_bundle,
            usable_frame,
        )
        scored.loc[usable_mask, "probability"] = probabilities
        scored.loc[usable_mask, "expected_r"] = predicted_r
        scored.loc[usable_mask, "threshold"] = np.clip(thresholds + threshold_shift, 0.0, 1.0)
        scored.loc[usable_mask, "expected_r_threshold"] = expected_r_thresholds + expected_r_shift
        scored.loc[usable_mask, "active_regime_model"] = active_regime_model
        scored.loc[usable_mask, "edge_score"] = probabilities * np.maximum(predicted_r, 0.0)

        trade_mask = usable_mask & (scored["probability"] >= scored["threshold"]) & (
            scored["expected_r"] >= scored["expected_r_threshold"]
        )
        prob_fail = usable_mask & (scored["probability"] < scored["threshold"])
        expected_r_fail = usable_mask & (scored["expected_r"] < scored["expected_r_threshold"])

        scored.loc[trade_mask, "signal_state"] = "trade"
        scored.loc[trade_mask, "reason"] = "trade"

        scored.loc[prob_fail & expected_r_fail, "reason"] = "probability_and_expected_r_below_threshold"
        scored.loc[prob_fail & ~expected_r_fail, "reason"] = "probability_below_threshold"
        scored.loc[~prob_fail & expected_r_fail, "reason"] = "expected_r_below_threshold"

    return apply_live_filters(scored, config)


def score_latest_signal(bars: pd.DataFrame, artifacts: dict, config: ModelConfig) -> dict:
    scored = score_signal_frame(bars, artifacts, config)
    recent_activity = _recent_activity_summary(scored, config)
    latest = scored.iloc[-1]
    market_bias, bias_score = _market_bias(latest, config)
    regime_context = _regime_context(latest, config)
    news_context = _news_context(latest)
    chart_pattern_context = _chart_pattern_context(latest)
    market_structure_context = _market_structure_context(latest)
    market_regime = str(regime_context.get("regime", latest.get("market_regime", "transition")))
    forecast_context = _forecast_context(
        latest,
        regime_context,
        chart_pattern_context,
        market_structure_context,
        market_bias,
        bias_score,
    )
    zone_plan_context = _zone_plan_context(
        latest,
        config,
        regime_context,
        chart_pattern_context,
        market_structure_context,
        forecast_context,
        market_bias,
        bias_score,
    )
    selected_trade_plan = _select_trade_plan(
        zone_plan_context,
        str(latest.get("action", "WAIT")),
        str(latest.get("setup_name", "none")),
    )

    higher_timeframe_bias = str(market_structure_context.get("macro_bias", "neutral") or "neutral").upper()
    current_regime = str(regime_context.get("regime", market_regime)).upper()
    execution_side_now = str(zone_plan_context.get("execution_side_now", forecast_context.get("action", "WAIT")) or "WAIT").upper()

    aligned_forecast_context = dict(forecast_context)
    trend_forced_side = "WAIT"
    if current_regime == "TREND_UP":
        trend_forced_side = "BUY"
    elif current_regime == "TREND_DOWN":
        trend_forced_side = "SELL"
    if trend_forced_side in {"BUY", "SELL"}:
        if execution_side_now not in {"BUY", "SELL"}:
            execution_side_now = trend_forced_side
        aligned_forecast_context["action"] = execution_side_now

    setup_state, setup_state_reason = _derive_setup_state(
        latest,
        regime_context,
        aligned_forecast_context,
        market_structure_context,
        zone_plan_context,
    )
    if setup_state not in SETUP_STATES:
        setup_state = "INVALIDATED"
        setup_state_reason = "unknown_setup_state"

    shared_context = {
        "market_bias": market_bias,
        "bias_score": bias_score,
        "market_regime": market_regime,
        "regime_phase": str(latest.get("regime_phase", "breakout")),
        "higher_timeframe_bias": higher_timeframe_bias,
        "current_regime": current_regime,
        "execution_side_now": execution_side_now,
        "quality_filter_score": float(latest.get("quality_filter_score", 0.0) or 0.0),
        "timing_layer_score": float(latest.get("timing_layer_score", 0.0) or 0.0),
        "confidence_score": float(latest.get("confidence_score", 0.0) or 0.0),
        "confidence_band": str(latest.get("confidence_band", "skip")),
        "entry_zone_distance_atr": _safe_float(latest.get("entry_zone_distance_atr")),
        "layer1_filter_pass": bool(latest.get("layer1_filter_pass", False)),
        "layer2_timing_pass": bool(latest.get("layer2_timing_pass", False)),
        "setup_state": setup_state,
        "setup_state_reason": setup_state_reason,
        "regime_reason": str(regime_context.get("regime_reason", "none") or "none"),
        "structure_reason": str(market_structure_context.get("structure_reason", "none") or "none"),
        "confirmation_reason": str(zone_plan_context.get("confirmation_reason", "none") or "none"),
        "entry_block_reason": str(zone_plan_context.get("entry_block_reason", "none") or "none"),
        "strategy_switch_reason": str(zone_plan_context.get("strategy_switch_reason", "none") or "none"),
        "regime_context": regime_context,
        "news_context": news_context,
        "chart_pattern_context": chart_pattern_context,
        "market_structure_context": market_structure_context,
        "forecast_context": aligned_forecast_context,
        "zone_plan_context": zone_plan_context,
        "recent_activity": recent_activity,
    }

    if int(latest["is_candidate"]) != 1:
        reason = "no_valid_candidate"
        if regime_context:
            suggested = regime_context["suggested_action"]
            if suggested == "watch_buy_confirmed":
                reason = "sideway_buy_confirmation_ready"
            elif suggested == "watch_sell_confirmed":
                reason = "sideway_sell_confirmation_ready"
            elif suggested == "wait_middle":
                reason = "sideway_mid_range_wait"
            elif suggested == "watch_buy":
                reason = "sideway_buy_zone_watch_confirmation"
            elif suggested == "watch_sell":
                reason = "sideway_sell_zone_watch_confirmation"
            elif suggested == "watch_buy_pullback":
                reason = "trend_up_wait_pullback"
            elif suggested == "watch_buy_breakout":
                reason = "trend_up_wait_breakout"
            elif suggested == "watch_sell_pullback":
                reason = "trend_down_wait_pullback"
            elif suggested == "watch_sell_breakout":
                reason = "trend_down_wait_breakout"
            elif suggested == "wait_clarity":
                reason = "transition_wait_clarity"
        result = {
            "timestamp": latest["timestamp"].isoformat(),
            "signal_state": "no-trade",
            "action": "WAIT",
            "session_name": str(latest.get("session_name", "other")),
            "reason": reason,
            **shared_context,
        }
        return result

    if latest["signal_state"] != "trade":
        result = {
            "timestamp": latest["timestamp"].isoformat(),
            "signal_state": "no-trade",
            "action": "WAIT",
            "blocked_action": latest["action"],
            "session_name": str(latest.get("session_name", "other")),
            "reason": latest["reason"],
            "probability": float(latest["probability"]),
            "threshold": float(latest["threshold"]),
            "expected_r": float(latest["expected_r"]),
            "expected_r_threshold": float(latest["expected_r_threshold"]),
            "edge_score": float(latest["edge_score"]),
            "setup_name": latest["setup_name"],
            "direction": latest["direction"],
            "active_regime_model": str(latest.get("active_regime_model", "global")),
            "entry_min": float(latest["entry_min"]),
            "entry_max": float(latest["entry_max"]),
            "entry_price": float(latest["entry_price"]),
            "stop_loss": float(latest["stop_loss"]),
            "take_profit_1": float(latest["take_profit_1"]),
            "take_profit_2": float(latest["take_profit_2"]),
            "expiry_bars": int(latest["expiry_bars"]),
            "reward_to_risk": float(latest["reward_to_risk"]),
            **shared_context,
        }
        return _apply_selected_trade_plan(result, selected_trade_plan)

    result = {
        "timestamp": latest["timestamp"].isoformat(),
        "signal_state": "trade",
        "action": latest["action"],
        "session_name": str(latest.get("session_name", "other")),
        "active_regime_model": str(latest.get("active_regime_model", "global")),
        "probability": float(latest["probability"]),
        "threshold": float(latest["threshold"]),
        "expected_r": float(latest["expected_r"]),
        "expected_r_threshold": float(latest["expected_r_threshold"]),
        "edge_score": float(latest["edge_score"]),
        "setup_name": latest["setup_name"],
        "direction": latest["direction"],
        "entry_min": float(latest["entry_min"]),
        "entry_max": float(latest["entry_max"]),
        "entry_price": float(latest["entry_price"]),
        "stop_loss": float(latest["stop_loss"]),
        "take_profit_1": float(latest["take_profit_1"]),
        "take_profit_2": float(latest["take_profit_2"]),
        "expiry_bars": int(latest["expiry_bars"]),
        "reward_to_risk": float(latest["reward_to_risk"]),
        **shared_context,
    }
    result = _apply_selected_trade_plan(result, selected_trade_plan)

    # No-trade zone: avoid entries in middle range or missing confirmation despite model pass.
    if result.get("signal_state") == "trade":
        no_trade_middle = (
            result.get("current_regime") == "SIDEWAY"
            and float(regime_context.get("range_position", 0.5) or 0.5) >= config.regime_no_trade_middle_low
            and float(regime_context.get("range_position", 0.5) or 0.5) <= config.regime_no_trade_middle_high
        )
        state_ready = result.get("setup_state") in {"READY_LONG", "READY_SHORT"}
        watch_band = str(result.get("confidence_band", "skip")) == "watch"
        if no_trade_middle:
            result["signal_state"] = "no-trade"
            result["action"] = "WAIT"
            result["reason"] = "middle_of_range_no_trade"
            result["entry_block_reason"] = "price_in_range_middle"
        elif watch_band:
            result["signal_state"] = "no-trade"
            result["action"] = "WAIT"
            result["reason"] = "watch_band_wait_confirmation"
            result["entry_block_reason"] = "confidence_watch_band"
        elif not state_ready and result.get("entry_block_reason") != "none":
            result["signal_state"] = "no-trade"
            result["action"] = "WAIT"
            result["reason"] = "setup_state_not_ready"

    return result
