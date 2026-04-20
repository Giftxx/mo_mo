import json
import pandas as pd
import sys

sys.stdout.reconfigure(encoding='utf-8')

with open('artifacts/GOLD_M5_walkforward_replay_main_only_summary.json', 'r', encoding='utf-8') as f:
    data = json.load(f)
print(f"Win Rate: {data.get('win_rate', 0):.2%}")
print(f"Total Closed Trades: {data.get('closed_trades', 0)}")
print(f"Total Realized R: {data.get('total_realized_r', 0):.2f}")
print(f"Avg Realized R: {data.get('avg_realized_r', 0):.2f}")
print("\n--- By Setup ---")
by_setup = data.get('by_setup', [])
if isinstance(by_setup, dict):
    by_setup = [{"setup": k, **v} for k, v in by_setup.items()]
for v in by_setup:
    print(f"{v.get('setup_name', 'unknown')}: {v.get('closed_trades')} trades, {v.get('win_rate',0):.2%} win rate, {v.get('total_realized_r',0):.2f} R")
    
try:
    trades = pd.read_csv('artifacts/GOLD_M5_walkforward_replay_main_only_trades.csv')
    trigger_counts = trades.get('precision_entry_trigger', pd.Series()).value_counts()
    print('\n--- ENTRY TRIGGERS USED ---')
    if not trigger_counts.empty:
        for k, v in trigger_counts.items():
            print(f'{k}: {v}')
    else:
        print("Column 'precision_entry_trigger' not found or empty.")
except Exception as e:
    print(f"Error reading CSV: {e}")
