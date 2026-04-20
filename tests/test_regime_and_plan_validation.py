import pandas as pd

from xm_gold_m5_model.config import ModelConfig
from xm_gold_m5_model.signal import _regime_context, _validate_trade_plan


def test_invalid_buy_plan_rejected_when_tp_below_entry() -> None:
    plan = {
        "name": "PLAN A",
        "side": "BUY",
        "entry_min": 100.0,
        "entry_max": 101.0,
        "stop_loss": 98.0,
        "take_profit_1": 99.0,
        "take_profit_2": 102.0,
        "trigger": "zone_reclaim",
        "note": "invalid buy",
    }
    validated, error = _validate_trade_plan(plan, min_rr=1.0)
    assert validated is None
    assert error == "invalid_plan_buy_order"


def test_invalid_sell_plan_rejected_when_sl_below_entry() -> None:
    plan = {
        "name": "PLAN B",
        "side": "SELL",
        "entry_min": 100.0,
        "entry_max": 101.0,
        "stop_loss": 99.5,
        "take_profit_1": 99.0,
        "take_profit_2": 98.0,
        "trigger": "zone_reject",
        "note": "invalid sell",
    }
    validated, error = _validate_trade_plan(plan, min_rr=1.0)
    assert validated is None
    assert error == "invalid_plan_sell_order"


def test_valid_plan_adds_entry_type_and_rr() -> None:
    plan = {
        "name": "PLAN A",
        "side": "BUY",
        "entry_min": 100.0,
        "entry_max": 101.0,
        "stop_loss": 99.0,
        "take_profit_1": 103.0,
        "take_profit_2": 104.0,
        "trigger": "breakout",
        "note": "valid buy",
    }
    validated, error = _validate_trade_plan(plan, min_rr=1.2)
    assert error is None
    assert validated is not None
    assert validated["entry_type"] == "stop"
    assert validated["plan_rr"] >= 1.2


def test_regime_breakout_override_switches_to_trend_up() -> None:
    cfg = ModelConfig()
    latest = pd.Series(
        {
            "rolling_low_24": 100.0,
            "rolling_high_24": 110.0,
            "range_width_24_atr": 4.0,
            "range_position_24": 0.85,
            "trend_pressure": 0.2,
            "ema_gap_atr": 0.1,
            "m15_trend_gap_atr": 0.1,
            "adx_14": 17.0,
            "plus_di_14": 28.0,
            "minus_di_14": 14.0,
            "ema_fast_slope_3": 0.12,
            "atr_regime_48": 1.4,
            "body_abs_atr": 0.8,
            "close_outside_ema_envelope_atr": 1.2,
            "close": 111.2,
            "atr_14": 1.0,
            "volume_ratio_12": 1.5,
            "close_to_low": 0.72,
            "close_to_high": 0.15,
            "structure_break_up_fast": 1.0,
            "structure_break_up_slow": 1.0,
            "liquidity_sweep_low_fast": 0.0,
            "structure_break_down_fast": 0.0,
            "structure_break_down_slow": 0.0,
            "liquidity_sweep_high_fast": 0.0,
            "near_range_low_zone": 0.0,
            "near_range_high_zone": 0.0,
            "rolling_high_12": 110.0,
            "rolling_low_12": 104.0,
            "ema_fast": 109.5,
            "ema_slow": 108.2,
            "session_breakout_above": 1.0,
            "session_breakout_below": 0.0,
        }
    )

    regime = _regime_context(latest, cfg)
    assert regime["regime"] == "trend_up"
    assert regime["breakout_detected"] is True
    assert regime["breakout_side"] == "up"
    assert "breakout_override" in regime["regime_reason"]
