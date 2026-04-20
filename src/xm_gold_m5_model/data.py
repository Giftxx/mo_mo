from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import ModelConfig


REQUIRED_COLUMNS = {"timestamp", "open", "high", "low", "close"}


def load_bars(path: str | Path, config: ModelConfig) -> pd.DataFrame:
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Data file not found: {file_path}")

    if file_path.suffix.lower() == ".csv":
        frame = pd.read_csv(file_path)
    elif file_path.suffix.lower() in {".parquet", ".pq"}:
        frame = pd.read_parquet(file_path)
    else:
        raise ValueError("Supported data files are .csv and .parquet")

    normalized = frame.rename(
        columns={
            config.timestamp_col: "timestamp",
            config.open_col: "open",
            config.high_col: "high",
            config.low_col: "low",
            config.close_col: "close",
            config.volume_col: "tick_volume",
            config.spread_col: "spread",
        }
    ).copy()

    missing = REQUIRED_COLUMNS - set(normalized.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    normalized["timestamp"] = pd.to_datetime(normalized["timestamp"], utc=True, errors="coerce")
    normalized = normalized.dropna(subset=["timestamp", "open", "high", "low", "close"])
    normalized = normalized.sort_values("timestamp").drop_duplicates(subset=["timestamp"])

    if "tick_volume" not in normalized.columns:
        normalized["tick_volume"] = 0.0
    if "spread" not in normalized.columns:
        normalized["spread"] = 0.0

    numeric_cols = ["open", "high", "low", "close", "tick_volume", "spread"]
    for col in numeric_cols:
        normalized[col] = pd.to_numeric(normalized[col], errors="coerce")

    normalized = normalized.dropna(subset=["open", "high", "low", "close"])
    normalized = normalized.reset_index(drop=True)
    return normalized
