"""
trigger.py — Precision Trigger Confirmation Engine

แยก "context" ออกจาก "trigger" ตามหลักการใน PDF:

  Continuation: Consolidation → Breakout (close-confirmed) → Retest → Execute
  Reversal    : Prior Swing/Session Edge → Sweep → Rejection → CHOCH → Execute

ทุก trigger ต้องผ่านแบบ close-confirmed เท่านั้น (ไม่ใช้แค่ wick แทง)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import ModelConfig

_EPS = 1e-9


# ---------------------------------------------------------------------------
# Data classes (ไม่ใช้ dataclass เพื่อให้ compatible กับ numpy/pandas pipeline)
# ---------------------------------------------------------------------------

def _make_trigger_result(
    *,
    confirmed: bool,
    kind: str,
    score: float,
    entry_min: float,
    entry_max: float,
    stop_loss: float,
    stop_source: str,
    take_profit_1: float,
    take_profit_2: float,
    entry_type: str,
    note: str,
    bars_since_trigger: int = 0,
    trigger_bar_idx: int = -1,
) -> dict:
    """สร้าง trigger result dict มาตรฐาน"""
    return {
        "trigger_confirmed": int(confirmed),
        "trigger_kind": kind,
        "trigger_score": float(np.clip(score, 0.0, 1.0)),
        "entry_min": float(entry_min),
        "entry_max": float(entry_max),
        "stop_loss": float(stop_loss),
        "stop_source": stop_source,
        "take_profit_1": float(take_profit_1),
        "take_profit_2": float(take_profit_2),
        "entry_type": entry_type,
        "bars_since_trigger": bars_since_trigger,
        "trigger_bar_idx": trigger_bar_idx,
        "note": note,
    }


_NO_TRIGGER = _make_trigger_result(
    confirmed=False,
    kind="none",
    score=0.0,
    entry_min=float("nan"),
    entry_max=float("nan"),
    stop_loss=float("nan"),
    stop_source="none",
    take_profit_1=float("nan"),
    take_profit_2=float("nan"),
    entry_type="none",
    note="no_trigger",
)


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def _body(open_: float, close: float) -> float:
    return abs(close - open_)


def _close_location(open_: float, high: float, low: float, close: float) -> float:
    rng = high - low
    if rng < _EPS:
        return 0.5
    return (close - low) / rng


def _upper_wick(open_: float, high: float, close: float) -> float:
    return high - max(open_, close)


def _lower_wick(open_: float, low: float, close: float) -> float:
    return min(open_, close) - low


def _is_confirmed_pivot_high(highs: np.ndarray, idx: int, left: int = 2, right: int = 2) -> bool:
    if idx - left < 0 or idx + right >= len(highs):
        return False
    return bool(
        max(highs[max(0, idx - left): idx]) < highs[idx]
        and highs[idx] >= max(highs[idx + 1: idx + 1 + right])
    )


def _is_confirmed_pivot_low(lows: np.ndarray, idx: int, left: int = 2, right: int = 2) -> bool:
    if idx - left < 0 or idx + right >= len(lows):
        return False
    return bool(
        min(lows[max(0, idx - left): idx]) > lows[idx]
        and lows[idx] <= min(lows[idx + 1: idx + 1 + right])
    )


def _find_last_confirmed_swing_high(highs: np.ndarray, current_idx: int, lookback: int = 20) -> float | None:
    start = max(0, current_idx - lookback)
    for i in range(current_idx - 2, start - 1, -1):
        if _is_confirmed_pivot_high(highs, i):
            return float(highs[i])
    return None


def _find_last_confirmed_swing_low(lows: np.ndarray, current_idx: int, lookback: int = 20) -> float | None:
    start = max(0, current_idx - lookback)
    for i in range(current_idx - 2, start - 1, -1):
        if _is_confirmed_pivot_low(lows, i):
            return float(lows[i])
    return None


def _compute_rr_targets(
    entry_mid: float,
    stop_loss: float,
    side: str,
    rr1: float,
    rr2: float,
) -> tuple[float, float]:
    risk = abs(entry_mid - stop_loss)
    if risk < _EPS:
        return entry_mid, entry_mid
    if side == "BUY":
        return entry_mid + risk * rr1, entry_mid + risk * rr2
    return entry_mid - risk * rr1, entry_mid - risk * rr2


# ---------------------------------------------------------------------------
# Trigger 1: Breakout (close-confirmed)
# ---------------------------------------------------------------------------

def detect_breakout_trigger(
    frame: pd.DataFrame,
    idx: int,
    config: ModelConfig,
) -> dict:
    """
    Continuation — Breakout:
    close > range_high + buf*ATR, body ≥ 0.60*ATR, close_location ≥ 0.70
    หรือ
    close < range_low − buf*ATR, body ≥ 0.60*ATR, close_location ≤ 0.30
    """
    if idx < 1:
        return _NO_TRIGGER.copy()

    row = frame.iloc[idx]
    open_ = float(row["open"])
    high = float(row["high"])
    low = float(row["low"])
    close = float(row["close"])
    atr = float(row.get("atr_14", 0.0) or 0.0)
    if atr < _EPS:
        return _NO_TRIGGER.copy()

    # range จาก lookback bars ก่อนหน้า (ยกเว้นแท่งปัจจุบัน)
    lookback = min(idx, config.structure_fast_window)
    hist = frame.iloc[max(0, idx - lookback): idx]
    if len(hist) < 2:
        return _NO_TRIGGER.copy()

    range_high = float(hist["high"].max())
    range_low = float(hist["low"].min())
    range_width = range_high - range_low

    # prereq: consolidation (range ไม่กว้างเกิน 1.5×ATR → compression)
    if range_width > 1.8 * atr:
        return _NO_TRIGGER.copy()

    b = _body(open_, close)
    clr = _close_location(open_, high, low, close)
    buf_dist = config.trigger_breakout_buf_atr * atr
    body_min = config.trigger_breakout_body_atr_min * atr

    # --- Bullish breakout ---
    if (
        close > range_high + buf_dist
        and b >= body_min
        and clr >= config.trigger_breakout_close_location_min
    ):
        score_parts = [
            min(1.0, b / max(atr, _EPS)),                          # body strength
            min(1.0, (close - range_high) / max(atr * 0.5, _EPS)), # breakout distance
            clr,                                                     # close location
        ]
        score = float(np.mean(score_parts))
        entry_min = range_high - atr * 0.08
        entry_max = range_high + atr * 0.25
        stop_loss = range_low - atr * config.stop_atr_buffer
        entry_mid = (entry_min + entry_max) / 2.0
        tp1, tp2 = _compute_rr_targets(entry_mid, stop_loss, "BUY", config.take_profit_rr_1, config.take_profit_rr_2)
        return _make_trigger_result(
            confirmed=score >= config.trigger_min_score,
            kind="breakout_bull",
            score=score,
            entry_min=entry_min,
            entry_max=entry_max,
            stop_loss=stop_loss,
            stop_source="range_low",
            take_profit_1=tp1,
            take_profit_2=tp2,
            entry_type="market_on_breakout",
            note=f"close-confirmed breakout above {range_high:.2f}, body={b:.2f}, clr={clr:.2f}",
            trigger_bar_idx=idx,
        )

    # --- Bearish breakout ---
    if (
        close < range_low - buf_dist
        and b >= body_min
        and clr <= (1.0 - config.trigger_breakout_close_location_min)
    ):
        score_parts = [
            min(1.0, b / max(atr, _EPS)),
            min(1.0, (range_low - close) / max(atr * 0.5, _EPS)),
            1.0 - clr,
        ]
        score = float(np.mean(score_parts))
        entry_max = range_low + atr * 0.08
        entry_min = range_low - atr * 0.25
        stop_loss = range_high + atr * config.stop_atr_buffer
        entry_mid = (entry_min + entry_max) / 2.0
        tp1, tp2 = _compute_rr_targets(entry_mid, stop_loss, "SELL", config.take_profit_rr_1, config.take_profit_rr_2)
        return _make_trigger_result(
            confirmed=score >= config.trigger_min_score,
            kind="breakout_bear",
            score=score,
            entry_min=entry_min,
            entry_max=entry_max,
            stop_loss=stop_loss,
            stop_source="range_high",
            take_profit_1=tp1,
            take_profit_2=tp2,
            entry_type="market_on_breakout",
            note=f"close-confirmed breakdown below {range_low:.2f}, body={b:.2f}, clr={clr:.2f}",
            trigger_bar_idx=idx,
        )

    return _NO_TRIGGER.copy()


# ---------------------------------------------------------------------------
# Trigger 2: Retest (Continuation — หลัง breakout แล้วกลับมา retest)
# ---------------------------------------------------------------------------

def detect_retest_trigger(
    frame: pd.DataFrame,
    idx: int,
    config: ModelConfig,
    side: str,
    breakout_level: float,
) -> dict:
    """
    Continuation — Retest:
    หลัง breakout แล้วราคา pullback กลับมาใกล้ breakout level + rejection candle
    side: "BUY" หรือ "SELL"
    breakout_level: ระดับ range_high (BUY) หรือ range_low (SELL) ที่ break ไป
    """
    if idx < 1 or not np.isfinite(breakout_level):
        return _NO_TRIGGER.copy()

    row = frame.iloc[idx]
    open_ = float(row["open"])
    high = float(row["high"])
    low = float(row["low"])
    close = float(row["close"])
    atr = float(row.get("atr_14", 0.0) or 0.0)
    if atr < _EPS:
        return _NO_TRIGGER.copy()

    depth_min = config.trigger_retest_depth_atr_min * atr
    depth_max = config.trigger_retest_depth_atr_max * atr
    b = _body(open_, close)
    clr = _close_location(open_, high, low, close)

    if side == "BUY":
        # pullback ลงมาแตะ breakout_level แต่ close กลับขึ้น
        pullback_depth = breakout_level - low
        touched_level = low <= breakout_level + atr * 0.10
        close_reclaimed = close > breakout_level - atr * 0.05
        rejection_candle = (
            _lower_wick(open_, low, close) >= atr * 0.12
            and clr >= 0.55
        )
        if (
            touched_level
            and depth_min <= pullback_depth <= depth_max
            and close_reclaimed
            and rejection_candle
        ):
            score_parts = [
                clr,
                min(1.0, _lower_wick(open_, low, close) / max(atr * 0.25, _EPS)),
                min(1.0, b / max(atr * 0.4, _EPS)),
            ]
            score = float(np.mean(score_parts))
            entry_min = breakout_level - atr * 0.08
            entry_max = breakout_level + atr * 0.18
            stop_loss = low - atr * config.stop_atr_buffer
            entry_mid = (entry_min + entry_max) / 2.0
            tp1, tp2 = _compute_rr_targets(entry_mid, stop_loss, "BUY", config.take_profit_rr_1, config.take_profit_rr_2)
            return _make_trigger_result(
                confirmed=score >= config.trigger_min_score,
                kind="retest_bull",
                score=score,
                entry_min=entry_min,
                entry_max=entry_max,
                stop_loss=stop_loss,
                stop_source="retest_low",
                take_profit_1=tp1,
                take_profit_2=tp2,
                entry_type="limit_at_retest",
                note=f"retest breakout level {breakout_level:.2f}, clr={clr:.2f}",
                trigger_bar_idx=idx,
            )

    elif side == "SELL":
        # pullback ขึ้นมาแตะ breakdown_level แต่ close กลับลง
        pullback_depth = high - breakout_level
        touched_level = high >= breakout_level - atr * 0.10
        close_reclaimed = close < breakout_level + atr * 0.05
        rejection_candle = (
            _upper_wick(open_, high, close) >= atr * 0.12
            and clr <= 0.45
        )
        if (
            touched_level
            and depth_min <= pullback_depth <= depth_max
            and close_reclaimed
            and rejection_candle
        ):
            score_parts = [
                1.0 - clr,
                min(1.0, _upper_wick(open_, high, close) / max(atr * 0.25, _EPS)),
                min(1.0, b / max(atr * 0.4, _EPS)),
            ]
            score = float(np.mean(score_parts))
            entry_max = breakout_level + atr * 0.08
            entry_min = breakout_level - atr * 0.18
            stop_loss = high + atr * config.stop_atr_buffer
            entry_mid = (entry_min + entry_max) / 2.0
            tp1, tp2 = _compute_rr_targets(entry_mid, stop_loss, "SELL", config.take_profit_rr_1, config.take_profit_rr_2)
            return _make_trigger_result(
                confirmed=score >= config.trigger_min_score,
                kind="retest_bear",
                score=score,
                entry_min=entry_min,
                entry_max=entry_max,
                stop_loss=stop_loss,
                stop_source="retest_high",
                take_profit_1=tp1,
                take_profit_2=tp2,
                entry_type="limit_at_retest",
                note=f"retest breakdown level {breakout_level:.2f}, clr={clr:.2f}",
                trigger_bar_idx=idx,
            )

    return _NO_TRIGGER.copy()


# ---------------------------------------------------------------------------
# Trigger 3: Sweep + Rejection (Reversal)
# ---------------------------------------------------------------------------

def detect_sweep_rejection_trigger(
    frame: pd.DataFrame,
    idx: int,
    config: ModelConfig,
    prior_swing_high: float | None,
    prior_swing_low: float | None,
) -> dict:
    """
    Reversal — Sweep + Rejection:
    wick แทงเกิน prior swing แต่ close กลับเข้ามา + wick ≥ 1.5× body
    """
    if idx < 1:
        return _NO_TRIGGER.copy()

    row = frame.iloc[idx]
    open_ = float(row["open"])
    high = float(row["high"])
    low = float(row["low"])
    close = float(row["close"])
    atr = float(row.get("atr_14", 0.0) or 0.0)
    if atr < _EPS:
        return _NO_TRIGGER.copy()

    wick_buf_dist = config.trigger_sweep_wick_buf_atr * atr
    close_buf_dist = config.trigger_sweep_close_buf_atr * atr
    b = _body(open_, close)
    uw = _upper_wick(open_, high, close)
    lw = _lower_wick(open_, low, close)
    clr = _close_location(open_, high, low, close)

    # --- Bearish sweep (sweep above swing high → sell) ---
    if prior_swing_high is not None and np.isfinite(prior_swing_high):
        swept_high = high > prior_swing_high + wick_buf_dist
        closed_back = close < prior_swing_high - close_buf_dist
        big_wick = uw >= config.trigger_sweep_wick_to_body_min * max(b, atr * 0.05)
        if swept_high and closed_back and big_wick:
            stop_loss = high + atr * 0.10
            entry_max = prior_swing_high - atr * 0.02
            entry_min = entry_max - atr * 0.20
            entry_mid = (entry_min + entry_max) / 2.0
            tp1, tp2 = _compute_rr_targets(entry_mid, stop_loss, "SELL", config.take_profit_rr_1, config.take_profit_rr_2)
            wick_ratio = uw / max(b, atr * 0.05, _EPS)
            score_parts = [
                min(1.0, wick_ratio / 3.0),
                min(1.0, (high - prior_swing_high) / max(atr * 0.20, _EPS)),
                1.0 - clr,
            ]
            score = float(np.mean(score_parts))
            return _make_trigger_result(
                confirmed=score >= config.trigger_min_score,
                kind="sweep_rejection_bear",
                score=score,
                entry_min=entry_min,
                entry_max=entry_max,
                stop_loss=stop_loss,
                stop_source="sweep_high",
                take_profit_1=tp1,
                take_profit_2=tp2,
                entry_type="limit_at_rejection",
                note=(
                    f"bearish sweep above swing_high={prior_swing_high:.2f}, "
                    f"wick={uw:.2f}, body={b:.2f}, clr={clr:.2f}"
                ),
                trigger_bar_idx=idx,
            )

    # --- Bullish sweep (sweep below swing low → buy) ---
    if prior_swing_low is not None and np.isfinite(prior_swing_low):
        swept_low = low < prior_swing_low - wick_buf_dist
        closed_back = close > prior_swing_low + close_buf_dist
        big_wick = lw >= config.trigger_sweep_wick_to_body_min * max(b, atr * 0.05)
        if swept_low and closed_back and big_wick:
            stop_loss = low - atr * 0.10
            entry_min = prior_swing_low + atr * 0.02
            entry_max = entry_min + atr * 0.20
            entry_mid = (entry_min + entry_max) / 2.0
            tp1, tp2 = _compute_rr_targets(entry_mid, stop_loss, "BUY", config.take_profit_rr_1, config.take_profit_rr_2)
            wick_ratio = lw / max(b, atr * 0.05, _EPS)
            score_parts = [
                min(1.0, wick_ratio / 3.0),
                min(1.0, (prior_swing_low - low) / max(atr * 0.20, _EPS)),
                clr,
            ]
            score = float(np.mean(score_parts))
            return _make_trigger_result(
                confirmed=score >= config.trigger_min_score,
                kind="sweep_rejection_bull",
                score=score,
                entry_min=entry_min,
                entry_max=entry_max,
                stop_loss=stop_loss,
                stop_source="sweep_low",
                take_profit_1=tp1,
                take_profit_2=tp2,
                entry_type="limit_at_rejection",
                note=(
                    f"bullish sweep below swing_low={prior_swing_low:.2f}, "
                    f"wick={lw:.2f}, body={b:.2f}, clr={clr:.2f}"
                ),
                trigger_bar_idx=idx,
            )

    return _NO_TRIGGER.copy()


# ---------------------------------------------------------------------------
# Trigger 4: CHOCH — Change of Character (Reversal confirmation)
# ---------------------------------------------------------------------------

def detect_choch_trigger(
    frame: pd.DataFrame,
    idx: int,
    config: ModelConfig,
    last_swing_high: float | None,
    last_swing_low: float | None,
    prior_trend: str,
) -> dict:
    """
    Reversal — CHOCH:
    อยู่ใน bearish state แล้ว close > last_lower_high + buf → bullish CHOCH
    อยู่ใน bullish state แล้ว close < last_higher_low + buf → bearish CHOCH
    prior_trend: "bullish" | "bearish"
    """
    if idx < 1:
        return _NO_TRIGGER.copy()

    row = frame.iloc[idx]
    open_ = float(row["open"])
    high = float(row["high"])
    low = float(row["low"])
    close = float(row["close"])
    atr = float(row.get("atr_14", 0.0) or 0.0)
    if atr < _EPS:
        return _NO_TRIGGER.copy()

    buf_dist = config.trigger_choch_buf_atr * atr
    b = _body(open_, close)
    clr = _close_location(open_, high, low, close)

    # --- Bullish CHOCH (หลัง bearish sweep) ---
    if prior_trend == "bearish" and last_swing_high is not None and np.isfinite(last_swing_high):
        if close > last_swing_high + buf_dist and clr >= 0.55:
            score_parts = [
                clr,
                min(1.0, (close - last_swing_high) / max(atr * 0.30, _EPS)),
                min(1.0, b / max(atr * 0.50, _EPS)),
            ]
            score = float(np.mean(score_parts))
            entry_min = last_swing_high - atr * 0.05
            entry_max = close + atr * 0.05
            stop_loss = low - atr * config.stop_atr_buffer
            entry_mid = (entry_min + entry_max) / 2.0
            tp1, tp2 = _compute_rr_targets(entry_mid, stop_loss, "BUY", config.take_profit_rr_1, config.take_profit_rr_2)
            return _make_trigger_result(
                confirmed=score >= config.trigger_min_score,
                kind="choch_bull",
                score=score,
                entry_min=entry_min,
                entry_max=entry_max,
                stop_loss=stop_loss,
                stop_source="choch_bar_low",
                take_profit_1=tp1,
                take_profit_2=tp2,
                entry_type="market_on_choch",
                note=f"bullish CHOCH: close={close:.2f} > last_lower_high={last_swing_high:.2f}+buf",
                trigger_bar_idx=idx,
            )

    # --- Bearish CHOCH (หลัง bullish sweep) ---
    if prior_trend == "bullish" and last_swing_low is not None and np.isfinite(last_swing_low):
        if close < last_swing_low - buf_dist and clr <= 0.45:
            score_parts = [
                1.0 - clr,
                min(1.0, (last_swing_low - close) / max(atr * 0.30, _EPS)),
                min(1.0, b / max(atr * 0.50, _EPS)),
            ]
            score = float(np.mean(score_parts))
            entry_max = last_swing_low + atr * 0.05
            entry_min = close - atr * 0.05
            stop_loss = high + atr * config.stop_atr_buffer
            entry_mid = (entry_min + entry_max) / 2.0
            tp1, tp2 = _compute_rr_targets(entry_mid, stop_loss, "SELL", config.take_profit_rr_1, config.take_profit_rr_2)
            return _make_trigger_result(
                confirmed=score >= config.trigger_min_score,
                kind="choch_bear",
                score=score,
                entry_min=entry_min,
                entry_max=entry_max,
                stop_loss=stop_loss,
                stop_source="choch_bar_high",
                take_profit_1=tp1,
                take_profit_2=tp2,
                entry_type="market_on_choch",
                note=f"bearish CHOCH: close={close:.2f} < last_higher_low={last_swing_low:.2f}-buf",
                trigger_bar_idx=idx,
            )

    return _NO_TRIGGER.copy()


# ---------------------------------------------------------------------------
# Master function: score_trigger_for_setup
# ---------------------------------------------------------------------------

def score_trigger_for_setup(
    frame: pd.DataFrame,
    idx: int,
    config: ModelConfig,
    setup_name: str,
    setup_side: int,
) -> dict:
    """
    เลือก trigger ที่เหมาะสมตาม setup แล้ว return trigger result

    setup_name : "session_breakout" | "trend_pullback" | "fvg_retest"
                 | "micro_reclaim" | "range_reversion"
    setup_side : 1 (BUY) | -1 (SELL) | 0 (none)
    """
    if not config.precision_mode or setup_side == 0 or idx < 4:
        return _NO_TRIGGER.copy()

    highs = frame["high"].to_numpy()
    lows = frame["low"].to_numpy()
    prior_swing_high = _find_last_confirmed_swing_high(highs, idx, lookback=20)
    prior_swing_low = _find_last_confirmed_swing_low(lows, idx, lookback=20)

    # --------------- session_breakout: ต้องการ breakout_confirmed ---------------
    if setup_name == "session_breakout":
        return detect_breakout_trigger(frame, idx, config)

    # --------------- trend_pullback: ต้องการ retest + rejection ---------------
    if setup_name == "trend_pullback":
        if setup_side == 1:
            ema_fast = float(frame.iloc[idx].get("ema_fast", float("nan")))
            ema_slow = float(frame.iloc[idx].get("ema_slow", float("nan")))
            breakout_level = ema_fast if np.isfinite(ema_fast) else (prior_swing_high or float("nan"))
        else:
            ema_fast = float(frame.iloc[idx].get("ema_fast", float("nan")))
            breakout_level = ema_fast if np.isfinite(ema_fast) else (prior_swing_low or float("nan"))

        # ลองหา retest ก่อน ถ้าไม่ได้ใช้ sweep+rejection
        side_str = "BUY" if setup_side == 1 else "SELL"
        retest = detect_retest_trigger(frame, idx, config, side_str, breakout_level)
        if retest["trigger_confirmed"]:
            retest["setup_mode"] = "continuation"
            return retest

        sweep = detect_sweep_rejection_trigger(frame, idx, config, prior_swing_high, prior_swing_low)
        if sweep["trigger_confirmed"]:
            sweep["setup_mode"] = "continuation"
            return sweep

        # ยังไม่ confirmed — return watch state
        result = _NO_TRIGGER.copy()
        result["trigger_kind"] = "retest_pending"
        result["note"] = _build_watch_note("trend_pullback", setup_side, prior_swing_high, prior_swing_low, config)
        return result

    # --------------- fvg_retest: ต้องการ retest ที่ขอบ FVG + rejection ---------------
    if setup_name == "fvg_retest":
        row = frame.iloc[idx]
        if setup_side == 1:
            fvg_low = float(row.get("last_bullish_fvg_low", float("nan")))
            fvg_high = float(row.get("last_bullish_fvg_high", float("nan")))
            breakout_level = (fvg_low + fvg_high) / 2.0 if np.isfinite(fvg_low) and np.isfinite(fvg_high) else float("nan")
            side_str = "BUY"
        else:
            fvg_low = float(row.get("last_bearish_fvg_low", float("nan")))
            fvg_high = float(row.get("last_bearish_fvg_high", float("nan")))
            breakout_level = (fvg_low + fvg_high) / 2.0 if np.isfinite(fvg_low) and np.isfinite(fvg_high) else float("nan")
            side_str = "SELL"

        retest = detect_retest_trigger(frame, idx, config, side_str, breakout_level)
        if retest["trigger_confirmed"]:
            retest["setup_mode"] = "continuation"
            retest["trigger_kind"] = "fvg_retest_confirmed"
            return retest

        result = _NO_TRIGGER.copy()
        result["trigger_kind"] = "fvg_retest_pending"
        result["note"] = _build_watch_note("fvg_retest", setup_side, prior_swing_high, prior_swing_low, config)
        return result

    # --------------- micro_reclaim & range_reversion: sweep + rejection + CHOCH ---------------
    if setup_name in {"micro_reclaim", "range_reversion"}:
        sweep = detect_sweep_rejection_trigger(frame, idx, config, prior_swing_high, prior_swing_low)
        if sweep["trigger_confirmed"]:
            sweep["setup_mode"] = "reversal"
            # ลองหา CHOCH ด้วย (ถ้า sweep ผ่านแล้ว CHOCH มักตามมา)
            prior_trend = "bearish" if setup_side == 1 else "bullish"
            choch = detect_choch_trigger(
                frame, idx, config,
                last_swing_high=prior_swing_high,
                last_swing_low=prior_swing_low,
                prior_trend=prior_trend,
            )
            if choch["trigger_confirmed"]:
                # CHOCH ชนะ — score รวมกัน
                choch["trigger_score"] = float(np.clip(
                    (float(sweep["trigger_score"]) * 0.40 + float(choch["trigger_score"]) * 0.60),
                    0.0, 1.0,
                ))
                choch["trigger_kind"] = f"sweep_choch_{('bull' if setup_side == 1 else 'bear')}"
                choch["setup_mode"] = "reversal"
                choch["note"] = f"[SWEEP→CHOCH] {sweep['note']} | {choch['note']}"
                return choch
            return sweep

        result = _NO_TRIGGER.copy()
        result["trigger_kind"] = "sweep_pending"
        result["note"] = _build_watch_note(setup_name, setup_side, prior_swing_high, prior_swing_low, config)
        return result

    return _NO_TRIGGER.copy()


def _build_watch_note(
    setup_name: str,
    setup_side: int,
    prior_swing_high: float | None,
    prior_swing_low: float | None,
    config: ModelConfig,
) -> str:
    """สร้าง human-readable note สำหรับสัญญาณ watch (รอ trigger)"""
    direction = "BUY" if setup_side == 1 else "SELL"

    if setup_name == "session_breakout":
        return f"⏳ WATCH [{direction}] รอ close-confirmed breakout + body ≥ {config.trigger_breakout_body_atr_min}×ATR"

    if setup_name == "trend_pullback":
        if setup_side == 1:
            level = f"{prior_swing_low:.2f}" if prior_swing_low else "swing_low"
            return f"⏳ WATCH [BUY] รอ retest + bullish rejection ที่ ~{level}"
        level = f"{prior_swing_high:.2f}" if prior_swing_high else "swing_high"
        return f"⏳ WATCH [SELL] รอ retest + bearish rejection ที่ ~{level}"

    if setup_name == "fvg_retest":
        return f"⏳ WATCH [{direction}] รอ retest ที่ FVG zone + rejection candle"

    if setup_name in {"micro_reclaim", "range_reversion"}:
        if setup_side == 1:
            level = f"{prior_swing_low:.2f}" if prior_swing_low else "swing_low"
            return (
                f"⏳ WATCH [BUY] รอ sweep ลง ~{level} + wick ≥ {config.trigger_sweep_wick_to_body_min}×body "
                f"+ close กลับ + CHOCH up"
            )
        level = f"{prior_swing_high:.2f}" if prior_swing_high else "swing_high"
        return (
            f"⏳ WATCH [SELL] รอ sweep ขึ้น ~{level} + wick ≥ {config.trigger_sweep_wick_to_body_min}×body "
            f"+ close กลับ + CHOCH down"
        )

    return f"⏳ WATCH [{direction}] รอ trigger confirmation"


# ---------------------------------------------------------------------------
# Batch scorer — ใช้ใน generate_candidate_setups pipeline
# ---------------------------------------------------------------------------

def score_trigger_column(
    frame: pd.DataFrame,
    config: ModelConfig,
) -> pd.DataFrame:
    """
    เพิ่ม columns trigger_* ให้กับ candidate frame
    ทำงานแบบ row-by-row บน rows ที่เป็น candidate เท่านั้นเพื่อประสิทธิภาพ
    """
    result_frame = frame.copy()

    # เตรียม columns ใหม่
    n = len(result_frame)
    trigger_confirmed = np.zeros(n, dtype=int)
    trigger_kind = np.array(["none"] * n, dtype=object)
    trigger_score = np.zeros(n, dtype=float)
    setup_mode = np.array(["none"] * n, dtype=object)
    trigger_entry_min = np.full(n, np.nan)
    trigger_entry_max = np.full(n, np.nan)
    trigger_stop_loss = np.full(n, np.nan)
    trigger_stop_source = np.array(["none"] * n, dtype=object)
    trigger_tp1 = np.full(n, np.nan)
    trigger_tp2 = np.full(n, np.nan)
    trigger_entry_type = np.array(["none"] * n, dtype=object)
    trigger_note = np.array([""] * n, dtype=object)

    setup_sides = result_frame["setup_side"].to_numpy()
    setup_names = result_frame["setup_name"].to_numpy()

    for i in range(n):
        if setup_sides[i] == 0:
            continue

        t = score_trigger_for_setup(result_frame, i, config, str(setup_names[i]), int(setup_sides[i]))
        trigger_confirmed[i] = int(t["trigger_confirmed"])
        trigger_kind[i] = str(t["trigger_kind"])
        trigger_score[i] = float(t["trigger_score"])
        setup_mode[i] = str(t.get("setup_mode", "none"))
        trigger_entry_min[i] = float(t["entry_min"]) if np.isfinite(float(t["entry_min"])) else np.nan
        trigger_entry_max[i] = float(t["entry_max"]) if np.isfinite(float(t["entry_max"])) else np.nan
        trigger_stop_loss[i] = float(t["stop_loss"]) if np.isfinite(float(t["stop_loss"])) else np.nan
        trigger_stop_source[i] = str(t["stop_source"])
        trigger_tp1[i] = float(t["take_profit_1"]) if np.isfinite(float(t["take_profit_1"])) else np.nan
        trigger_tp2[i] = float(t["take_profit_2"]) if np.isfinite(float(t["take_profit_2"])) else np.nan
        trigger_entry_type[i] = str(t["entry_type"])
        trigger_note[i] = str(t["note"])

    result_frame["trigger_confirmed"] = trigger_confirmed
    result_frame["trigger_kind"] = trigger_kind
    result_frame["trigger_score"] = trigger_score
    result_frame["setup_mode"] = setup_mode
    result_frame["trigger_entry_min"] = trigger_entry_min
    result_frame["trigger_entry_max"] = trigger_entry_max
    result_frame["trigger_stop_loss"] = trigger_stop_loss
    result_frame["trigger_stop_source"] = trigger_stop_source
    result_frame["trigger_tp1"] = trigger_tp1
    result_frame["trigger_tp2"] = trigger_tp2
    result_frame["trigger_entry_type"] = trigger_entry_type
    result_frame["trigger_note"] = trigger_note

    # infer setup_mode สำหรับ rows ที่ยัง "none"
    continuation_names = {"session_breakout", "trend_pullback", "fvg_retest"}
    reversal_names = {"micro_reclaim", "range_reversion"}
    for i in range(n):
        if setup_sides[i] == 0:
            continue
        if setup_mode[i] == "none":
            name = str(setup_names[i])
            if name in continuation_names:
                result_frame.at[result_frame.index[i], "setup_mode"] = "continuation"
            elif name in reversal_names:
                result_frame.at[result_frame.index[i], "setup_mode"] = "reversal"

    return result_frame
