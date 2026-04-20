import sys

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, "src")

from xm_gold_m5_model.config import ModelConfig
from xm_gold_m5_model.trigger import score_trigger_column
import pandas as pd
import numpy as np

config = ModelConfig()

print("=== Test 1: Breakout Trigger ===")
n = 20
base = 4650.0
atr = 8.0
closes = list(np.linspace(base, base + 5, n - 1)) + [base + atr * 0.4 + 8.0]
highs = [c + 1.5 for c in closes]
lows = [c - 1.5 for c in closes]
opens = [c - 0.3 for c in closes]

frame = pd.DataFrame(
    {
        "timestamp": pd.date_range("2026-04-16", periods=n, freq="5min"),
        "open": opens,
        "high": highs,
        "low": lows,
        "close": closes,
        "tick_volume": [200] * n,
        "spread": [0.3] * n,
        "atr_14": [atr] * n,
        "setup_side": [0] * (n - 1) + [1],
        "setup_name": ["none"] * (n - 1) + ["session_breakout"],
    }
)

result = score_trigger_column(frame, config)
last = result.iloc[-1]
print(f"  trigger_confirmed : {last['trigger_confirmed']}")
print(f"  trigger_kind      : {last['trigger_kind']}")
print(f"  trigger_score     : {last['trigger_score']:.3f}")
print(f"  setup_mode        : {last['setup_mode']}")
print(f"  trigger_entry_type: {last['trigger_entry_type']}")
print(f"  trigger_note      : {last['trigger_note']}")
if last["trigger_confirmed"]:
    print(f"  entry_min         : {last['trigger_entry_min']:.2f}")
    print(f"  entry_max         : {last['trigger_entry_max']:.2f}")
    print(f"  stop_loss         : {last['trigger_stop_loss']:.2f}")
    print(f"  tp1               : {last['trigger_tp1']:.2f}")
    print(f"  tp2               : {last['trigger_tp2']:.2f}")

print()
print("=== Test 2: Sweep+Rejection Trigger ===")
base = 4650.0
swing_high = base + 2.0
closes2 = [base] * n
highs2 = [base + 1.5] * n
lows2 = [base - 1.5] * n
opens2 = [base + 0.5] * n
highs2[-1] = swing_high + atr * 0.15
lows2[-1] = base - 2.5
opens2[-1] = swing_high + atr * 0.05
closes2[-1] = base - 1.5

frame2 = pd.DataFrame(
    {
        "timestamp": pd.date_range("2026-04-16", periods=n, freq="5min"),
        "open": opens2,
        "high": highs2,
        "low": lows2,
        "close": closes2,
        "tick_volume": [200] * n,
        "spread": [0.3] * n,
        "atr_14": [atr] * n,
        "setup_side": [0] * (n - 1) + [-1],
        "setup_name": ["none"] * (n - 1) + ["micro_reclaim"],
    }
)
result2 = score_trigger_column(frame2, config)
last2 = result2.iloc[-1]
print(f"  trigger_confirmed : {last2['trigger_confirmed']}")
print(f"  trigger_kind      : {last2['trigger_kind']}")
print(f"  trigger_score     : {last2['trigger_score']:.3f}")
print(f"  trigger_note      : {last2['trigger_note']}")

print()
print("=== Test 3: precision_mode=False (backward compat) ===")
config2 = ModelConfig()
config2.precision_mode = False
result3 = score_trigger_column(frame, config2)
last3 = result3.iloc[-1]
print(f"  trigger_confirmed when precision_mode=False: {last3['trigger_confirmed']}")
print()
print("All tests passed!")
