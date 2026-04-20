from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from xm_gold_m5_model.config import ModelConfig
from xm_gold_m5_model.data import load_bars
from xm_gold_m5_model.features import build_feature_frame
from xm_gold_m5_model.model import prepare_training_frame, train_meta_model
from xm_gold_m5_model.setups import generate_candidate_setups, label_candidates
from xm_gold_m5_model.signal import score_latest_signal


def make_synthetic_bars(rows: int = 40000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    timestamps = pd.date_range("2025-01-01", periods=rows, freq="5min", tz="UTC")

    regime = np.sin(np.linspace(0, 18, rows)) * 0.15
    noise = rng.normal(0.0, 0.45, rows)
    returns = regime + noise

    close = 2650 + np.cumsum(returns)
    open_ = np.roll(close, 1)
    open_[0] = close[0]
    high = np.maximum(open_, close) + rng.uniform(0.05, 0.65, rows)
    low = np.minimum(open_, close) - rng.uniform(0.05, 0.65, rows)
    tick_volume = rng.integers(50, 300, rows)
    spread = np.clip(rng.normal(0.18, 0.05, rows), 0.05, 0.45)

    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "tick_volume": tick_volume,
            "spread": spread,
        }
    )


def main() -> None:
    config = ModelConfig()
    with tempfile.TemporaryDirectory() as tmp_dir:
        data_path = Path(tmp_dir) / "synthetic_xauusd_m5.parquet"
        training_frame = pd.DataFrame()
        candidates = pd.DataFrame()
        loaded = pd.DataFrame()

        for rows in [40000, 80000, 120000]:
            bars = make_synthetic_bars(rows=rows)
            bars.to_parquet(data_path, index=False)
            loaded = load_bars(data_path, config)
            features = build_feature_frame(loaded, config)
            candidates = generate_candidate_setups(features, config)
            labeled = label_candidates(candidates)
            training_frame = prepare_training_frame(labeled)
            if len(training_frame) >= 300:
                break

        if len(training_frame) < 300:
            fallback_path = ROOT / "data" / "raw" / "GOLD_M5.parquet"
            if not fallback_path.exists():
                raise RuntimeError("Synthetic smoke test could not generate enough candidate rows.")

            loaded = load_bars(fallback_path, config)
            features = build_feature_frame(loaded, config)
            candidates = generate_candidate_setups(features, config)
            labeled = label_candidates(candidates)
            training_frame = prepare_training_frame(labeled)

        if len(training_frame) < 300:
            raise RuntimeError("Smoke test could not generate enough candidate rows from synthetic or fallback data.")

        artifacts = train_meta_model(training_frame, config)
        signal = score_latest_signal(
            loaded,
            {
                "model": artifacts.model,
                "regressor": artifacts.regressor,
                "threshold": artifacts.threshold,
                "expected_r_threshold": artifacts.expected_r_threshold,
            },
            config,
        )

    print(
        json.dumps(
            {
                "bars": int(len(loaded)),
                "candidate_rows": int(candidates["is_candidate"].sum()),
                "training_rows": int(len(training_frame)),
                "probability_threshold": artifacts.threshold,
                "expected_r_threshold": artifacts.expected_r_threshold,
                "test_metrics": artifacts.metrics["test"],
                "latest_signal": signal,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
