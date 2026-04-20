from __future__ import annotations

from pathlib import Path

from .config import ModelConfig
from .mt5_io import (
    Mt5ConnectionSettings,
    get_account_snapshot,
    get_recent_rates,
    initialize_mt5,
    resolve_symbol_name,
    shutdown_mt5,
)
from .m1_scalp import score_m1_scalp
from .signal import load_artifacts, score_latest_signal


def fetch_live_signal_payload(
    *,
    model_path: str | Path,
    symbol: str | None = None,
    timeframe: str = "M5",
    bars: int = 5000,
    mt5_settings: Mt5ConnectionSettings | None = None,
    config: ModelConfig | None = None,
) -> dict:
    resolved_model_path = Path(model_path)
    if not resolved_model_path.exists():
        raise FileNotFoundError(f"Model bundle not found: {resolved_model_path}")

    settings = mt5_settings or Mt5ConnectionSettings()
    model_config = config or ModelConfig()
    artifacts = load_artifacts(str(resolved_model_path))

    initialize_mt5(settings)
    try:
        resolved_symbol = resolve_symbol_name(symbol)
        bars_frame = get_recent_rates(symbol=resolved_symbol, timeframe=timeframe, count=bars)
        if bars_frame.empty:
            raise RuntimeError("MT5 returned no bars for live signal scoring.")

        signal = score_latest_signal(bars_frame, artifacts, model_config)
        latest_bar = bars_frame.iloc[-1]
        payload = {
            "account": get_account_snapshot(),
            "symbol": resolved_symbol,
            "timeframe": timeframe.upper(),
            "bars_loaded": int(len(bars_frame)),
            "latest_bar_timestamp": latest_bar["timestamp"].isoformat(),
            "latest_close": float(latest_bar["close"]),
            "latest_spread": float(latest_bar["spread"]),
            "signal": signal,
        }
        if model_config.paper_scout_enabled:
            m1_bars = get_recent_rates(symbol=resolved_symbol, timeframe="M1", count=240)
            payload["m1_scalp"] = score_m1_scalp(m1_bars, signal)
        return payload
    finally:
        shutdown_mt5()
