from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


IMPACT_SCORE = {
    "low": 1.0,
    "medium": 2.0,
    "high": 3.0,
}


def _empty_calendar() -> pd.DataFrame:
    return pd.DataFrame(columns=["timestamp", "impact", "impact_score", "currency", "title"])


def load_news_calendar(path: str | Path | None) -> pd.DataFrame:
    if not path:
        return _empty_calendar()

    file_path = Path(path)
    if not file_path.exists():
        return _empty_calendar()

    if file_path.suffix.lower() == ".csv":
        frame = pd.read_csv(file_path)
    elif file_path.suffix.lower() in {".parquet", ".pq"}:
        frame = pd.read_parquet(file_path)
    else:
        raise ValueError("Supported news calendar files are .csv and .parquet")

    normalized = frame.rename(columns=str.lower).copy()
    if "timestamp" not in normalized.columns or "impact" not in normalized.columns:
        raise ValueError("News calendar requires at least 'timestamp' and 'impact' columns.")

    normalized["timestamp"] = pd.to_datetime(normalized["timestamp"], utc=True, errors="coerce")
    normalized["impact"] = normalized["impact"].astype(str).str.strip().str.lower()
    normalized["impact_score"] = normalized["impact"].map(IMPACT_SCORE).fillna(0.0)
    if "currency" not in normalized.columns:
        normalized["currency"] = ""
    if "title" not in normalized.columns:
        normalized["title"] = ""
    normalized["currency"] = normalized["currency"].astype(str).str.upper()
    normalized["title"] = normalized["title"].astype(str)
    normalized = normalized.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    return normalized[["timestamp", "impact", "impact_score", "currency", "title"]]


def add_news_features(
    bars: pd.DataFrame,
    calendar: pd.DataFrame,
    *,
    pre_minutes: int,
    post_minutes: int,
) -> pd.DataFrame:
    frame = bars.copy()
    frame["high_impact_news_window"] = 0.0
    frame["medium_impact_news_window"] = 0.0
    frame["usd_news_window"] = 0.0
    frame["xau_news_window"] = 0.0
    frame["news_event_count_window"] = 0.0
    frame["news_risk_score"] = 0.0
    frame["minutes_to_next_news"] = 9999.0
    frame["minutes_since_prev_news"] = 9999.0

    if calendar.empty or frame.empty:
        return frame

    timestamps = frame["timestamp"]
    event_times = calendar["timestamp"].sort_values().reset_index(drop=True)

    next_index = event_times.searchsorted(timestamps, side="left")
    prev_index = event_times.searchsorted(timestamps, side="right") - 1

    next_times = event_times.reindex(next_index).reset_index(drop=True)
    prev_times = event_times.reindex(prev_index.clip(lower=0)).reset_index(drop=True)

    next_delta = (next_times - timestamps.reset_index(drop=True)).dt.total_seconds().div(60.0)
    prev_delta = (timestamps.reset_index(drop=True) - prev_times).dt.total_seconds().div(60.0)

    frame["minutes_to_next_news"] = next_delta.where(next_index < len(event_times), 9999.0).fillna(9999.0).to_numpy()
    frame["minutes_since_prev_news"] = prev_delta.where(prev_index >= 0, 9999.0).fillna(9999.0).to_numpy()

    for event in calendar.itertuples(index=False):
        event_ts = event.timestamp
        impact_score = float(event.impact_score)
        currency = str(event.currency)
        window_start = event_ts - pd.Timedelta(minutes=pre_minutes)
        window_end = event_ts + pd.Timedelta(minutes=post_minutes)
        window_mask = (frame["timestamp"] >= window_start) & (frame["timestamp"] <= window_end)
        if not window_mask.any():
            continue

        frame.loc[window_mask, "news_event_count_window"] += 1.0
        frame.loc[window_mask, "news_risk_score"] = np.maximum(
            frame.loc[window_mask, "news_risk_score"],
            impact_score,
        )
        if impact_score >= 3.0:
            frame.loc[window_mask, "high_impact_news_window"] = 1.0
        elif impact_score >= 2.0:
            frame.loc[window_mask, "medium_impact_news_window"] = 1.0

        if "USD" in currency:
            frame.loc[window_mask, "usd_news_window"] = 1.0
        if "XAU" in currency or "GOLD" in currency:
            frame.loc[window_mask, "xau_news_window"] = 1.0

    return frame
