from __future__ import annotations

from .config import ModelConfig


def apply_profile(config: ModelConfig, profile: str) -> ModelConfig:
    profile_name = str(profile or "balanced").strip().lower()
    if profile_name in {"balanced", "default"}:
        return config

    if profile_name == "active":
        config.min_validation_trades = 80
        config.min_regime_validation_trades = 30
        config.probability_floor = 0.35
        config.probability_ceiling = 0.70
        config.probability_step = 0.01
        config.expected_r_floor = -0.05
        config.expected_r_ceiling = 0.50
        config.expected_r_step = 0.05

        config.default_expiry_bars = 8
        config.breakout_expiry_bars = 6
        config.range_expiry_bars = 4

        config.live_allow_all_sessions = True
        config.live_probability_buffer = 0.00
        config.live_expected_r_buffer = 0.00
        config.live_min_edge_score = 0.00

        config.live_fvg_probability_buffer = 0.00
        config.live_fvg_expected_r_buffer = 0.00
        config.live_fvg_min_structure_score = 0.00
        config.live_fvg_min_topdown_score = 0.30

        config.live_pullback_probability_buffer = 0.00
        config.live_pullback_expected_r_buffer = 0.00
        config.live_pullback_min_structure_score = 0.05
        config.live_pullback_min_topdown_score = 0.40

        config.live_breakout_probability_buffer = 0.00
        config.live_breakout_expected_r_buffer = 0.00
        config.live_breakout_min_structure_score = 0.10
        config.live_breakout_min_topdown_score = 0.30

        config.live_micro_probability_buffer = 0.00
        config.live_micro_expected_r_buffer = 0.00
        config.live_micro_min_structure_score = 0.00
        config.live_micro_min_edge_score = 0.00
        config.live_micro_min_topdown_score = 0.20

        config.live_enable_session_breakout = True
        config.live_enable_micro_reclaim = True
        config.live_enable_shorts = True
        config.live_short_require_bear_bias = False
        config.live_short_min_bias_score = -0.30
        config.live_short_topdown_bonus = 0.00
        config.live_range_reversion_enabled = True

        config.live_new_york_probability_buffer = 0.00
        config.live_new_york_expected_r_buffer = 0.00
        config.live_new_york_min_topdown_bonus = 0.00
        config.live_transition_probability_buffer = 0.00
        config.live_transition_expected_r_buffer = 0.00
        config.live_transition_min_topdown_bonus = 0.00
        return config

    if profile_name in {"aggressive_5_6", "active_5_6", "high_frequency"}:
        config = apply_profile(config, "active")

        # Loosen model gate to increase entry opportunities in live mode.
        config.live_probability_threshold_shift = -0.12
        config.live_expected_r_threshold_shift = -0.10

        # Make live filters permissive so the engine can surface frequent plans.
        config.live_probability_buffer = -0.02
        config.live_expected_r_buffer = -0.04
        config.live_min_edge_score = 0.00

        config.live_fvg_probability_buffer = -0.02
        config.live_fvg_expected_r_buffer = -0.04
        config.live_fvg_min_structure_score = 0.00
        config.live_fvg_min_topdown_score = 0.00

        config.live_pullback_probability_buffer = -0.02
        config.live_pullback_expected_r_buffer = -0.04
        config.live_pullback_min_structure_score = 0.00
        config.live_pullback_min_topdown_score = 0.00

        config.live_breakout_probability_buffer = -0.02
        config.live_breakout_expected_r_buffer = -0.04
        config.live_breakout_min_structure_score = 0.00
        config.live_breakout_min_topdown_score = 0.00

        config.live_micro_probability_buffer = -0.02
        config.live_micro_expected_r_buffer = -0.04
        config.live_micro_min_structure_score = 0.00
        config.live_micro_min_edge_score = 0.00
        config.live_micro_min_topdown_score = 0.00

        config.live_short_require_bear_bias = False
        config.live_short_min_bias_score = -0.20
        config.live_short_topdown_bonus = 0.00

        config.live_new_york_probability_buffer = 0.00
        config.live_new_york_expected_r_buffer = 0.00
        config.live_new_york_min_topdown_bonus = 0.00
        config.live_transition_probability_buffer = 0.00
        config.live_transition_expected_r_buffer = 0.00
        config.live_transition_min_topdown_bonus = 0.00

        config.live_allow_all_sessions = True
        config.live_enable_session_breakout = True
        config.live_enable_micro_reclaim = True
        config.live_range_reversion_enabled = True
        return config

    if profile_name in {"small_port", "small_account", "compact_tp"}:
        config = apply_profile(config, "aggressive_5_6")

        # Smaller account mode: keep entries frequent but tighten exits for faster realization.
        config.take_profit_rr_1 = 1.20
        config.take_profit_rr_2 = 1.70
        config.range_take_profit_rr_1 = 0.80
        config.range_take_profit_rr_2 = 1.20

        config.planner_min_target1_points = 450
        config.planner_min_target2_points = 700
        config.planner_max_target1_atr = 0.90
        config.planner_max_target2_atr = 1.40
        return config

    if profile_name in {"regime_v2_balanced", "policy_balanced"}:
        config = apply_profile(config, "balanced")
        config.live_allow_all_sessions = True
        config.live_blocked_regime_phases_csv = "news_spike"
        return config

    raise ValueError(f"Unsupported profile: {profile}")
