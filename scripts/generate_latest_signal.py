from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from xm_gold_m5_model.config import ModelConfig
from xm_gold_m5_model.data import load_bars
from xm_gold_m5_model.signal import load_artifacts, score_latest_signal


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate the latest M5 signal with entry/SL/TP.")
    parser.add_argument("--data", required=True, help="CSV or Parquet file with M5 OHLCV bars.")
    parser.add_argument("--model", required=True, help="Trained model bundle path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = ModelConfig()
    bars = load_bars(args.data, config)
    artifacts = load_artifacts(args.model)
    signal = score_latest_signal(bars, artifacts, config)
    print(json.dumps(signal, indent=2))


if __name__ == "__main__":
    main()
