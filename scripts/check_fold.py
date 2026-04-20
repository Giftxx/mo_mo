import json
import pandas as pd

with open('artifacts/GOLD_M5_walkforward_replay_main_only_summary.json', 'r', encoding='utf-8') as f:
    data = json.load(f)

trades = pd.read_csv('artifacts/GOLD_M5_walkforward_replay_main_only_trades.csv')
print("Test period start:", trades['entry_time'].min())
print("Test period end:", trades['entry_time'].max())
print("Total trades in CSV:", len(trades))

import datetime
try:
    start_time = pd.to_datetime(trades['entry_time'].min())
    end_time = pd.to_datetime(trades['entry_time'].max())
    days = (end_time - start_time).days
    print(f"Days covered by trades: {days}")
    if days > 0:
        print(f"Trades per day: {len(trades) / days:.2f}")
except Exception as e:
    print(f"Time parsing error: {e}")
