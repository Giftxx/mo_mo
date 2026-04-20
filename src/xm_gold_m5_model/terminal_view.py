from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo


DISPLAY_TIMEZONE = ZoneInfo("Asia/Bangkok")
BOARD_SEPARATOR = "-" * 80

ACTION_TH = {
    "BUY": "ซื้อ",
    "SELL": "ขาย",
    "WAIT": "รอ",
}
BIAS_TH = {
    "BULL": "ขาขึ้น",
    "BEAR": "ขาลง",
    "NEUTRAL": "กลาง",
}
REGIME_TH = {
    "SIDEWAY": "ไซด์เวย์",
    "TREND_UP": "เทรนด์ขึ้น",
    "TREND_DOWN": "เทรนด์ลง",
    "TRANSITION": "ยังไม่ชัด",
}
MODE_TH = {
    "SCOUT": "สแกนทิศทาง",
    "WATCH": "เฝ้ารอจุดเข้า",
    "STANDBY": "รอ",
}
M1_SCALP_TH = {
    "BUY_NOW": "BUY NOW",
    "BUY_WATCH": "BUY WATCH",
    "SELL_NOW": "SELL NOW",
    "SELL_WATCH": "SELL WATCH",
    "WAIT": "WAIT",
}
NEWS_TH = {
    "QUIET": "ปกติ",
    "HIGH_IMPACT_NEWS_WINDOW": "ช่วงข่าวแรง",
    "MEDIUM_IMPACT_NEWS_WINDOW": "ช่วงข่าวกลาง",
    "SHOCK_MODE": "ตลาดกระชาก",
}
HINT_TH = {
    "USE_REGIME_CONTEXT": "ดูภาวะตลาด",
    "WATCH_BUY_BREAKOUT": "เฝ้า BUY เมื่อเบรก",
    "WATCH_BUY_PULLBACK": "เฝ้า BUY ตอนย่อ",
    "WATCH_SELL_BREAKDOWN": "เฝ้า SELL เมื่อหลุด",
    "WATCH_SELL_PULLBACK": "เฝ้า SELL ตอนเด้ง",
    "WAIT_CLARITY": "รอให้ตลาดชัด",
    "WAIT_MIDDLE": "รอก่อน กลางกรอบ",
    "WATCH_BUY": "เฝ้า BUY โซนล่าง",
    "WATCH_SELL": "เฝ้า SELL โซนบน",
    "WATCH_BUY_CONFIRMED": "BUY มีแท่งยืนยัน",
    "WATCH_SELL_CONFIRMED": "SELL มีแท่งยืนยัน",
    "BUY_LOW_SELL_HIGH": "ซื้อขอบล่าง ขายขอบบน",
    "BUY_LOWER_CHANNEL_OR_BREAKOUT": "ซื้อฐาน channel หรือรอเบรก",
    "SELL_UPPER_CHANNEL_OR_BREAKDOWN": "ขายบน channel หรือรอหลุด",
    "WAIT_BREAKOUT_BOTH_SIDES": "รอเบรกเลือกทาง",
    "TRADE_LIGHT_WAIT_CONFIRMED_EDGE": "เล่นเบา รอขอบชัด",
    "BUY_PULLBACK_IN_TREND": "ซื้อจังหวะย่อในเทรนด์",
    "SELL_PULLBACK_IN_TREND": "ขายจังหวะเด้งในเทรนด์",
}
REASON_TH = {
    "no_valid_candidate": "ยังไม่มีแพทเทิร์นเข้าไม้",
    "transition_wait_clarity": "ตลาดยังไม่ชัด รอทิศทาง",
    "trend_up_wait_pullback": "เทรนด์ขึ้น รอราคาย่อ",
    "trend_up_wait_breakout": "เทรนด์ขึ้น รอเบรกต่อ",
    "trend_down_wait_pullback": "เทรนด์ลง รอราคาเด้ง",
    "trend_down_wait_breakout": "เทรนด์ลง รอหลุดต่อ",
    "sideway_mid_range_wait": "ไซด์เวย์ แต่ราคาอยู่กลางกรอบ",
    "sideway_buy_zone_watch_confirmation": "เข้าโซนซื้อ รอแท่งยืนยัน",
    "sideway_sell_zone_watch_confirmation": "เข้าโซนขาย รอแท่งยืนยัน",
    "sideway_buy_confirmation_ready": "โซนซื้อมีแท่งยืนยัน",
    "sideway_sell_confirmation_ready": "โซนขายมีแท่งยืนยัน",
    "probability_and_expected_r_below_threshold": "โอกาสและค่า R ยังต่ำกว่าเกณฑ์",
    "probability_below_threshold": "ความน่าจะเป็นยังต่ำกว่าเกณฑ์",
    "expected_r_below_threshold": "expected R ยังต่ำกว่าเกณฑ์",
    "live_structure_score_too_low": "โครงสร้างตลาดยังไม่สนับสนุนพอ",
    "live_probability_too_low": "ความน่าจะเป็นสดยังต่ำ",
    "live_expected_r_too_low": "expected R สดยังต่ำ",
    "live_edge_score_too_low": "edge score ยังต่ำ",
    "session_blocked_by_walkforward": "ช่วงตลาดนี้ยังไม่ผ่านผลย้อนหลัง",
    "setup_watch_only": "setup นี้ให้เฝ้าดูเท่านั้น",
    "high_impact_news_window": "อยู่ในช่วงข่าวแรง",
    "ml_trade_awaiting_trigger_confirmation": "ML ผ่านแล้ว รอ trigger confirmation",
    "trade": "ผ่านเงื่อนไขเข้าไม้",
}
PLAN_TH = {
    "prefer BUY on pullback or breakout continuation": "เน้น BUY เมื่อย่อหรือเบรกต่อ",
    "prefer SELL on pullback or breakdown continuation": "เน้น SELL เมื่อเด้งหรือหลุดต่อ",
    "range BUY watch near lower zone": "กรอบไซด์เวย์ เฝ้า BUY แถวขอบล่าง",
    "range SELL watch near upper zone": "กรอบไซด์เวย์ เฝ้า SELL แถวขอบบน",
    "range middle is lower edge; wait for upper/lower zone": "ราคาอยู่กลางกรอบ รอขอบบนหรือขอบล่าง",
    "transition market; forecast is weaker until structure resolves": "ตลาดยังไม่ชัด การคาดการณ์ยังเบา รอ structure เลือกทาง",
    "wait for clearer structure": "รอโครงสร้างตลาดชัดขึ้น",
}


def _parse_timestamp(raw_timestamp: str) -> datetime:
    return datetime.fromisoformat(str(raw_timestamp).replace("Z", "+00:00"))


def format_bangkok_timestamp(raw_timestamp: str) -> str:
    parsed = _parse_timestamp(raw_timestamp)
    local = parsed.astimezone(DISPLAY_TIMEZONE)
    return local.strftime("%Y-%m-%d %H:%M:%S")


def format_utc_timestamp(raw_timestamp: str) -> str:
    parsed = _parse_timestamp(raw_timestamp)
    utc = parsed.astimezone(ZoneInfo("UTC"))
    return utc.strftime("%Y-%m-%d %H:%M:%S")


def format_dual_timestamp(raw_timestamp: str) -> str:
    parsed = _parse_timestamp(raw_timestamp)
    local = parsed.astimezone(DISPLAY_TIMEZONE)
    utc = parsed.astimezone(ZoneInfo("UTC"))
    return f"{local.strftime('%Y-%m-%d %H:%M:%S')} ไทย | {utc.strftime('%Y-%m-%d %H:%M:%S')} UTC"


def _label(mapping: dict[str, str], value: object) -> str:
    key = str(value or "").upper()
    translated = mapping.get(key, key)
    return f"{translated} ({key})" if key else translated


def _reason_label(value: object) -> str:
    key = str(value or "unknown")
    return f"{REASON_TH.get(key, key)} ({key})"


def _hint_label(value: object) -> str:
    key = str(value or "wait").upper()
    return f"{HINT_TH.get(key, key)} ({key})"


def _plan_label(value: object) -> str:
    text = str(value or "wait")
    return PLAN_TH.get(text, text)


def _format_optional_price(value: object) -> str:
    return f"{value:.2f}" if isinstance(value, (int, float)) else "n/a"


def _zone_labels_text(zone: dict | None) -> str:
    if not zone:
        return "n/a"
    labels = zone.get("labels") or []
    if not labels:
        return "n/a"
    return ",".join(str(label) for label in labels[:3])


def _format_precision_entry_plan(plan: dict | None) -> list[str]:
    """แปลง precision_entry_plan dict -> list of lines สำหรับ terminal display"""
    if not plan:
        return []
    lines: list[str] = []
    status = str(plan.get("status", "WATCH"))
    setup_mode = str(plan.get("setup_mode", "none")).upper()
    trigger_desc = str(plan.get("trigger_description", "ยังไม่มี trigger"))
    trigger_score = float(plan.get("trigger_score", 0.0))
    entry_type_desc = str(plan.get("entry_type_description", "รอ trigger"))
    note = str(plan.get("note", ""))
    min_score = float(plan.get("min_score_required", 0.60))

    status_icon = "✅" if status == "CONFIRMED" else "⏳"
    separator_inner = "-" * 60
    lines.append(separator_inner)
    lines.append(f"📋 PRECISION ENTRY PLAN  [{status_icon} {status}]")
    lines.append(f"   โหมด     : {setup_mode}")
    lines.append(f"   Trigger  : {trigger_desc}")
    lines.append(f"   คะแนน   : {trigger_score:.3f} (ต้องการ ≥ {min_score:.2f})")
    lines.append(f"   Order    : {entry_type_desc}")
    if note:
        lines.append(f"   หมายเหตุ : {note}")

    if status == "CONFIRMED" and "entry_min" in plan:
        lines.append(f"   Entry    : {plan['entry_min']:.2f} – {plan['entry_max']:.2f}  (mid={plan.get('entry_mid', 0.0):.2f})")
        lines.append(f"   SL       : {plan['stop_loss']:.2f}  [{plan.get('stop_source', 'struct')}]")
        tp2_text = f" | TP2 {plan['take_profit_2']:.2f} (RR={plan.get('reward_to_risk_2', 0.0):.1f}R)" if plan.get("take_profit_2") else ""
        lines.append(f"   TP1      : {plan['take_profit_1']:.2f} (RR={plan.get('reward_to_risk_1', 0.0):.1f}R){tp2_text}")
        lines.append(f"   Expiry   : {plan.get('expiry_bars', 6)} แท่งหลัง trigger")

    lines.append(separator_inner)
    return lines


def _format_trade_plan(plan: dict | None) -> str | None:
    if not plan:
        return None
    return (
        f"{plan.get('name', 'PLAN')} {plan.get('side', 'WAIT')} {plan.get('entry_min', 0.0):.2f}-{plan.get('entry_max', 0.0):.2f} | "
        f"SL {plan.get('stop_loss', 0.0):.2f} | TP1 {plan.get('take_profit_1', 0.0):.2f} | "
        f"TP2 {plan.get('take_profit_2', 0.0):.2f} | {plan.get('trigger', 'wait')} | {plan.get('note', '')}"
    )


def format_terminal_signal(payload: dict) -> str:
    signal = payload["signal"]
    recent_activity = signal.get("recent_activity") or {}
    regime_context = signal.get("regime_context") or {}
    news_context = signal.get("news_context") or {}
    chart_pattern_context = signal.get("chart_pattern_context") or {}
    market_structure_context = signal.get("market_structure_context") or {}
    forecast_context = signal.get("forecast_context") or {}
    zone_plan_context = signal.get("zone_plan_context") or {}
    m1_scalp = payload.get("m1_scalp") or {}
    action = str(signal.get("action", "WAIT")).upper()
    bias = str(signal.get("market_bias", "neutral")).upper()
    session_name = str(signal.get("session_name", "other")).upper()
    market_regime = str(signal.get("market_regime", "transition")).upper()
    bias_score = signal.get("bias_score", 0.0)

    lines = [
        BOARD_SEPARATOR,
        f"กระดานเทรด {payload['symbol']} {payload['timeframe']}",
        f"เวลา: {format_dual_timestamp(payload['latest_bar_timestamp'])}",
        (
            f"ราคา: {payload['latest_close']:.2f} | สเปรด: {payload['latest_spread']:.2f} | "
            f"M5 หลัก/คำสั่งจริง: {_label(ACTION_TH, action)}"
        ),
        (
            f"มุมมอง: {_label(BIAS_TH, bias)} ({bias_score:+.2f}) | "
            f"ภาวะตลาด: {_label(REGIME_TH, market_regime)} | ช่วงตลาด: {session_name}"
        ),
    ]

    if signal.get("higher_timeframe_bias") or signal.get("current_regime") or signal.get("execution_side_now"):
        lines.append(
            "บริบทแยกชั้น: "
            f"HTF={str(signal.get('higher_timeframe_bias', 'NEUTRAL')).upper()} | "
            f"regime_now={str(signal.get('current_regime', market_regime)).upper()} | "
            f"exec_now={str(signal.get('execution_side_now', action)).upper()}"
        )
    if signal.get("setup_state"):
        lines.append(
            "สถานะ setup: "
            f"{str(signal.get('setup_state', 'WAIT')).upper()} | "
            f"เหตุผล={signal.get('setup_state_reason', 'n/a')}"
        )

    if news_context:
        status = str(news_context.get("status", "quiet")).upper()
        lines.append(
            f"ข่าว: {_label(NEWS_TH, status)} | "
            f"risk={news_context.get('news_risk_score', 0.0):.1f} | "
            f"ข่าวถัดไป={news_context.get('minutes_to_next_news', 9999.0):.0f} นาที"
        )

    if chart_pattern_context:
        pattern = str(chart_pattern_context.get("pattern", "other")).upper()
        lines.append(
            f"แพทเทิร์น: {pattern} | คำใบ้: {_hint_label(chart_pattern_context.get('entry_hint', 'use_regime_context'))} | "
            f"คะแนน ซื้อ/ขาย/กรอบ="
            f"{chart_pattern_context.get('long_alignment_score', 0.0):.2f}/"
            f"{chart_pattern_context.get('short_alignment_score', 0.0):.2f}/"
            f"{chart_pattern_context.get('range_alignment_score', 0.0):.2f}"
        )

    if market_structure_context:
        events = market_structure_context.get("events") or []
        session_position = market_structure_context.get("session_position")
        session_pos_text = f"{session_position:.2f}" if isinstance(session_position, (int, float)) else "n/a"
        lines.append(
            "โครงสร้าง: "
            f"event={','.join(events) if events else 'none'} | "
            f"คะแนน ซื้อ/ขาย={market_structure_context.get('long_score', 0.0):.2f}/"
            f"{market_structure_context.get('short_score', 0.0):.2f} | "
            f"ตำแหน่งใน session={session_pos_text}"
        )

    if forecast_context:
        forecast_action = str(forecast_context.get("action", "WAIT")).upper()
        confidence = float(forecast_context.get("confidence", 0.0) or 0.0)
        mode = str(forecast_context.get("mode", "standby")).upper()
        lines.append(
            f"คาดการณ์: {_label(ACTION_TH, forecast_action)} | มั่นใจ={confidence:.0%} | "
            f"คะแนน ซื้อ/ขาย={forecast_context.get('buy_score', 0.0):.2f}/"
            f"{forecast_context.get('sell_score', 0.0):.2f} | "
            f"โหมด={_label(MODE_TH, mode)}"
        )
        trigger = forecast_context.get("trigger")
        invalidation = forecast_context.get("invalidation")
        target = forecast_context.get("target")
        if trigger is not None or invalidation is not None or target is not None:
            lines.append(
                f"ระดับคาดการณ์: trigger={_format_optional_price(trigger)} | "
                f"เสียทรง={_format_optional_price(invalidation)} | "
                f"เป้าแรก={_format_optional_price(target)}"
            )
        lines.append(f"แผนคาดการณ์: {_plan_label(forecast_context.get('plan', 'wait'))}")
        score_layers = forecast_context.get("score_layers") or {}
        if score_layers:
            lines.append(
                "คะแนนแยกชั้น: "
                f"regime={score_layers.get('regime_score', 0.0):.2f} | "
                f"structure={score_layers.get('structure_score', 0.0):.2f} | "
                f"confirm={score_layers.get('confirmation_score', 0.0):.2f} | "
                f"location={score_layers.get('location_score', 0.0):.2f} | "
                f"vol/vol={score_layers.get('volatility_volume_score', 0.0):.2f} | "
                f"rr={score_layers.get('rr_score', 0.0):.2f}"
            )
        plan_validation = zone_plan_context.get("plan_validation") or {}
        if plan_validation:
            lines.append(
                "ตรวจแผน: "
                f"planA={plan_validation.get('plan_a_error', 'n/a')} | "
                f"planB={plan_validation.get('plan_b_error', 'n/a')} | "
                f"minRR={plan_validation.get('min_rr', 0.0):.2f}"
            )

    if signal.get("regime_reason") or signal.get("structure_reason"):
        lines.append(
            "เหตุผลระบบ: "
            f"regime={signal.get('regime_reason', 'n/a')} | "
            f"structure={signal.get('structure_reason', 'n/a')} | "
            f"confirm={signal.get('confirmation_reason', 'n/a')} | "
            f"entry_block={signal.get('entry_block_reason', 'n/a')} | "
            f"switch={signal.get('strategy_switch_reason', 'n/a')}"
        )

    if zone_plan_context:
        support_zone = zone_plan_context.get("support_zone") or {}
        resistance_zone = zone_plan_context.get("resistance_zone") or {}
        lines.append(
            f"กลยุทธ์โซน: {str(zone_plan_context.get('strategy_type', 'trend_following')).upper()} | "
            f"logic={str(zone_plan_context.get('logic', 'pullback_or_breakout')).upper()}"
        )
        lines.append(
            f"โซนแผนวันนี้: {str(zone_plan_context.get('playbook_bias', 'wait_for_break')).upper()} | "
            f"ตำแหน่งราคา: {str(zone_plan_context.get('price_location', 'middle')).upper()}"
        )
        if support_zone:
            lines.append(
                f"แนวรับหลัก: {support_zone.get('min', 0.0):.2f}-{support_zone.get('max', 0.0):.2f} | "
                f"ที่มา={_zone_labels_text(support_zone)}"
            )
        if resistance_zone:
            lines.append(
                f"แนวต้านหลัก: {resistance_zone.get('min', 0.0):.2f}-{resistance_zone.get('max', 0.0):.2f} | "
                f"ที่มา={_zone_labels_text(resistance_zone)}"
            )
        if regime_context.get("regime") == "sideway" and regime_context.get("breakout_detected"):
            lines.append(
                f"สถานะกรอบ: BREAKOUT_{str(regime_context.get('breakout_side', 'none')).upper()} | "
                f"หยุดเล่น mean reversion ชั่วคราว"
            )
        plan_a_text = _format_trade_plan(zone_plan_context.get("plan_a"))
        plan_b_text = _format_trade_plan(zone_plan_context.get("plan_b"))
        if plan_a_text:
            lines.append(f"แผน A: {plan_a_text}")
        if plan_b_text:
            lines.append(f"แผน B: {plan_b_text}")
        invalidation_level = zone_plan_context.get("invalidation_level")
        if isinstance(invalidation_level, (int, float)):
            lines.append(f"ระดับเสียทรงหลัก: {invalidation_level:.2f}")

    if m1_scalp:
        scalp_state = str(m1_scalp.get("state", "WAIT")).upper()
        side = str(m1_scalp.get("side", "WAIT")).upper()
        lines.append(
            f"**** M1 timing เสริม: {M1_SCALP_TH.get(scalp_state, scalp_state)} | "
            f"ฝั่ง={_label(ACTION_TH, side)} | เหตุผล={m1_scalp.get('reason', 'unknown')}"
        )
        if all(key in m1_scalp for key in ["entry", "stop_loss", "take_profit"]):
            lines.append(
                f"**** M1 ระดับเสริม: Entry={m1_scalp['entry']:.2f} | "
                f"SL={m1_scalp['stop_loss']:.2f} | TP scalp={m1_scalp['take_profit']:.2f}"
            )
        if "confidence" in m1_scalp:
            lines.append(
                f"**** M1 รายละเอียดเสริม: conf={float(m1_scalp.get('confidence', 0.0) or 0.0):.0%} | "
                f"ATR={float(m1_scalp.get('m1_atr', 0.0) or 0.0):.2f} | "
                f"spread={float(m1_scalp.get('spread', 0.0) or 0.0):.2f}"
            )

    if signal["signal_state"] == "trade":
        lines.extend(
            [
                f"สัญญาณเข้าไม้: {_label(ACTION_TH, signal['action'])} | Setup: {signal['setup_name']} | ฝั่ง: {signal['direction'].upper()}",
                f"โมเดล regime: {str(signal.get('active_regime_model', 'global')).upper()}",
                f"จุดเข้า: {signal['entry_min']:.2f} - {signal['entry_max']:.2f}",
                f"SL: {signal['stop_loss']:.2f}",
                f"TP1: {signal['take_profit_1']:.2f} | TP2: {signal['take_profit_2']:.2f}",
                (
                    f"โมเดล: p={signal['probability']:.3f}/{signal['threshold']:.3f} "
                    f"| expR={signal['expected_r']:.2f}/{signal['expected_r_threshold']:.2f} "
                    f"| edge={signal['edge_score']:.3f}"
                ),
                f"RR: {signal['reward_to_risk']:.2f} | หมดอายุ: {signal['expiry_bars']} แท่ง",
            ]
        )
        lines.extend(_format_precision_entry_plan(signal.get("precision_entry_plan")))
    elif signal["signal_state"] == "watch":
        lines.append(
            f"⏳ WATCH: {_label(ACTION_TH, signal.get('action', 'WAIT'))} | "
            f"Setup: {signal.get('setup_name', 'none')} | "
            f"Mode: {str(signal.get('setup_mode', 'none')).upper()}"
        )
        lines.extend(_format_precision_entry_plan(signal.get("precision_entry_plan")))
        if "probability" in signal and "threshold" in signal:
            lines.append(
                f"โมเดล: p={signal['probability']:.3f}/{signal['threshold']:.3f} "
                f"| expR={signal.get('expected_r', 0.0):.2f}/{signal.get('expected_r_threshold', 0.0):.2f} "
                f"| edge={signal.get('edge_score', 0.0):.3f}"
            )
    else:
        lines.append(f"เหตุผลที่ยังไม่เข้าไม้: {_reason_label(signal.get('reason', 'unknown'))}")
        
        # เพิ่มการแสดง Plan แม้ ML จะไม่อนุมัติ (เพื่อเป็นแผนให้นักเทรดพิจารณาเอง)
        precision_plan = signal.get("precision_entry_plan")
        if precision_plan and precision_plan.get("setup_mode") != "none":
            direction_th = _label(ACTION_TH, signal.get("blocked_action", "WAIT"))
            lines.append(f"💡 DRAFT PLAN: เล็ง {direction_th} | Setup: {signal.get('setup_name', 'none').upper()}")
            lines.extend(_format_precision_entry_plan(precision_plan))


        regime_name = str(regime_context.get("regime", "")).upper()
        if regime_context.get("regime") == "sideway":
            lines.append(
                f"ภาวะ: {_label(REGIME_TH, regime_name)} | ตำแหน่งกรอบ: {regime_context.get('range_position', 0.0):.2f} | "
                f"คำใบ้: {_hint_label(regime_context.get('suggested_action', 'wait_middle'))}"
            )
            lines.append(
                f"กรอบ: {regime_context.get('range_low', 0.0):.2f} - {regime_context.get('range_high', 0.0):.2f} "
                f"| กลางกรอบ: {regime_context.get('range_mid', 0.0):.2f}"
            )
            lines.append(
                f"โซนซื้อ: {regime_context.get('buy_zone_min', 0.0):.2f} - {regime_context.get('buy_zone_max', 0.0):.2f} "
                f"| โซนขาย: {regime_context.get('sell_zone_min', 0.0):.2f} - {regime_context.get('sell_zone_max', 0.0):.2f}"
            )
            long_confirmations = regime_context.get("long_confirmations") or []
            short_confirmations = regime_context.get("short_confirmations") or []
            lines.append(
                "แท่งยืนยัน: "
                f"ซื้อ={','.join(long_confirmations) if long_confirmations else 'none'} | "
                f"ขาย={','.join(short_confirmations) if short_confirmations else 'none'}"
            )
        elif regime_name.startswith("TREND_"):
            lines.append(
                f"ภาวะ: {_label(REGIME_TH, regime_name)} | แรงเทรนด์: {regime_context.get('trend_pressure', 0.0):+.2f} | "
                f"คำใบ้: {_hint_label(regime_context.get('suggested_action', 'wait'))}"
            )
            if regime_context.get("regime") == "trend_up":
                buy_zone = regime_context.get("pullback_buy_zone", [0.0, 0.0])
                lines.append(
                    f"โซน BUY ตอนย่อ: {buy_zone[0]:.2f}-{buy_zone[1]:.2f} | "
                    f"จุดเบรก: {regime_context.get('breakout_level', 0.0):.2f}"
                )
            if regime_context.get("regime") == "trend_down":
                sell_zone = regime_context.get("pullback_sell_zone", [0.0, 0.0])
                lines.append(
                    f"โซน SELL ตอนเด้ง: {sell_zone[0]:.2f}-{sell_zone[1]:.2f} | "
                    f"จุดหลุด: {regime_context.get('breakout_level', 0.0):.2f}"
                )
        elif regime_context:
            lines.append(
                f"ภาวะ: {_label(REGIME_TH, regime_name)} | คำใบ้: {_hint_label(regime_context.get('suggested_action', 'wait'))}"
            )

        if "blocked_action" in signal:
            lines.append(
                f"พรีวิวไม้ที่ยังไม่ผ่าน: {_label(ACTION_TH, signal['blocked_action'])} | "
                f"Setup: {signal.get('setup_name', 'none')} | Model: {str(signal.get('active_regime_model', 'global')).upper()}"
            )
            lines.append(
                f"จุดเข้า: {signal['entry_min']:.2f}-{signal['entry_max']:.2f} | "
                f"SL: {signal['stop_loss']:.2f} | TP1: {signal['take_profit_1']:.2f}"
            )
        if "probability" in signal and "threshold" in signal:
            lines.append(
                f"โมเดล: p={signal['probability']:.3f}/{signal['threshold']:.3f} "
                f"| expR={signal.get('expected_r', 0.0):.2f}/{signal.get('expected_r_threshold', 0.0):.2f}"
            )
        if recent_activity:
            lines.append(
                f"ย้อนหลัง {recent_activity.get('lookback_bars', 0)} แท่ง: "
                f"candidate={recent_activity.get('candidate_count', 0)} "
                f"| trade={recent_activity.get('trade_count', 0)}"
            )
            last_candidate = recent_activity.get("last_candidate")
            if last_candidate:
                candidate_time = last_candidate.get("timestamp")
                candidate_time_text = format_bangkok_timestamp(candidate_time) if candidate_time else "n/a"
                lines.append(
                    "candidate ล่าสุด: "
                    f"{last_candidate.get('bars_ago', '?')} แท่งก่อน | "
                    f"{candidate_time_text} ไทย | "
                    f"{str(last_candidate.get('setup_name', 'none')).upper()} "
                    f"{last_candidate.get('action', 'WAIT')} | "
                    f"{_reason_label(last_candidate.get('reason', 'unknown'))}"
                )
                probability = last_candidate.get("probability")
                expected_r = last_candidate.get("expected_r")
                if probability is not None and expected_r is not None:
                    lines.append(
                        f"candidate model: p={probability:.3f} | expR={expected_r:.2f} | "
                        f"session={str(last_candidate.get('session_name', 'other')).upper()}"
                    )

    paper = payload.get("paper")
    if paper:
        open_status = "ไม่มีไม้"
        if paper.get("has_open_trade"):
            open_trade_state = str((paper.get("open_trade") or {}).get("status", "open")).lower()
            open_status = "รอ fill" if open_trade_state == "pending_entry" else "ถืออยู่"
        lines.append(
            "Paper: "
            f"สถานะ={open_status} | "
            f"signals={paper.get('total_signals', 0)} | "
            f"entries={paper.get('total_entries', 0)} | "
            f"closed={paper.get('closed_trades', 0)} | "
            f"win_rate={paper.get('win_rate', 0.0):.1%} | "
            f"รวม_R={paper.get('total_realized_r', 0.0):.2f}"
        )
        open_trade = paper.get("open_trade")
        if open_trade:
            trade_status = str(open_trade.get("status", "open")).lower()
            if trade_status == "pending_entry":
                lines.append(
                    f"Paper รอเข้า: {_label(ACTION_TH, open_trade['action'])} {open_trade['setup_name']} "
                    f"planned={open_trade['entry_price']:.2f} sl={open_trade['stop_loss']:.2f} "
                    f"tp1={open_trade['take_profit_1']:.2f}"
                )
            else:
                lines.append(
                    f"Paper ถืออยู่: {_label(ACTION_TH, open_trade['action'])} {open_trade['setup_name']} "
                    f"entry={open_trade['entry_price']:.2f} sl={open_trade['stop_loss']:.2f} "
                    f"tp1={open_trade['take_profit_1']:.2f}"
                )

    return "\n".join(lines)
