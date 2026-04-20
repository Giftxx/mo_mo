"""Analyze backtest trades to find optimization opportunities."""
import json
import pandas as pd
import numpy as np

# Load trades
trades = pd.read_csv('artifacts/GOLD_M5_walkforward_replay_main_only_trades.csv')

print("=" * 70)
print("🔍 DEEP ANALYSIS: Backtest Trades")
print("=" * 70)

print(f"\nTotal trades: {len(trades)}")
print(f"Win rate: {trades['is_win'].mean():.2%}")
print(f"Total R: {trades['realized_r'].sum():.2f}")

# --- By setup ---
print("\n--- BY SETUP TYPE ---")
for setup, grp in trades.groupby('setup_name'):
    wr = grp['is_win'].mean()
    total_r = grp['realized_r'].sum()
    avg_r = grp['realized_r'].mean()
    count = len(grp)
    print(f"  {setup:20s}: {count:3d} trades | WR={wr:.1%} | R={total_r:+.2f} | avgR={avg_r:+.3f}")

# --- By direction ---
print("\n--- BY DIRECTION ---")
for d, grp in trades.groupby('direction'):
    wr = grp['is_win'].mean()
    total_r = grp['realized_r'].sum()
    count = len(grp)
    print(f"  {d:10s}: {count:3d} trades | WR={wr:.1%} | R={total_r:+.2f}")

# --- By session ---
print("\n--- BY SESSION ---")
for s, grp in trades.groupby('session_name'):
    wr = grp['is_win'].mean()
    total_r = grp['realized_r'].sum()
    count = len(grp)
    print(f"  {s:15s}: {count:3d} trades | WR={wr:.1%} | R={total_r:+.2f}")

regime_col = None
for candidate in ["current_regime", "market_regime", "regime"]:
    if candidate in trades.columns:
        regime_col = candidate
        break

if regime_col:
    print("\n--- BY REGIME ---")
    for r, grp in trades.groupby(regime_col):
        wr = grp['is_win'].mean()
        total_r = grp['realized_r'].sum()
        count = len(grp)
        print(f"  {str(r):15s}: {count:3d} trades | WR={wr:.1%} | R={total_r:+.2f}")

print("\n--- EXECUTION TYPE GROUPS ---")
if 'trade_plan_trigger' in trades.columns:
    trigger_group = {
        'breakout': 'breakout_trades',
        'breakdown': 'breakout_trades',
        'breakout_retest': 'breakout_trades',
        'breakdown_retest': 'breakout_trades',
        'pullback': 'pullback_trades',
        'zone_reclaim': 'reclaim_trades',
        'reclaim': 'reclaim_trades',
    }
    temp = trades.copy()
    temp['exec_group'] = temp['trade_plan_trigger'].map(trigger_group).fillna('other_trades')
    for name, grp in temp.groupby('exec_group'):
        wr = grp['is_win'].mean()
        total_r = grp['realized_r'].sum()
        print(f"  {name:18s}: {len(grp):3d} trades | WR={wr:.1%} | R={total_r:+.2f}")

# --- By exit reason ---
print("\n--- BY EXIT REASON ---")
for reason, grp in trades.groupby('exit_reason'):
    avg_r = grp['realized_r'].mean()
    count = len(grp)
    print(f"  {reason:25s}: {count:3d} trades | avgR={avg_r:+.3f}")

# --- Probability distribution for winners vs losers ---
print("\n--- PROBABILITY DISTRIBUTION ---")
winners = trades[trades['is_win'] == True]
losers = trades[trades['is_win'] == False]
print(f"  Winners avg probability: {winners['probability'].mean():.4f}")
print(f"  Losers  avg probability: {losers['probability'].mean():.4f}")
print(f"  Winners avg edge_score:  {winners['edge_score'].mean():.4f}")
print(f"  Losers  avg edge_score:  {losers['edge_score'].mean():.4f}")
print(f"  Winners avg expected_r:  {winners['expected_r'].mean():.4f}")
print(f"  Losers  avg expected_r:  {losers['expected_r'].mean():.4f}")

# --- Find optimal probability threshold ---
print("\n--- OPTIMAL PROBABILITY THRESHOLD SWEEP ---")
for thresh in [0.50, 0.52, 0.54, 0.56, 0.58, 0.60, 0.62, 0.65, 0.68, 0.70, 0.75]:
    subset = trades[trades['probability'] >= thresh]
    if len(subset) < 3:
        continue
    wr = subset['is_win'].mean()
    total_r = subset['realized_r'].sum()
    print(f"  p>={thresh:.2f}: {len(subset):3d} trades | WR={wr:.1%} | R={total_r:+.2f}")

# --- Find optimal edge_score threshold ---
print("\n--- OPTIMAL EDGE_SCORE THRESHOLD SWEEP ---")
for thresh in [0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50]:
    subset = trades[trades['edge_score'] >= thresh]
    if len(subset) < 3:
        continue
    wr = subset['is_win'].mean()
    total_r = subset['realized_r'].sum()
    print(f"  edge>={thresh:.2f}: {len(subset):3d} trades | WR={wr:.1%} | R={total_r:+.2f}")

# --- Find optimal expected_r threshold ---
print("\n--- OPTIMAL EXPECTED_R THRESHOLD SWEEP ---")
for thresh in [0.00, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 1.00]:
    subset = trades[trades['expected_r'] >= thresh]
    if len(subset) < 3:
        continue
    wr = subset['is_win'].mean()
    total_r = subset['realized_r'].sum()
    print(f"  expR>={thresh:.2f}: {len(subset):3d} trades | WR={wr:.1%} | R={total_r:+.2f}")

# --- Reward to risk analysis ---
print("\n--- REWARD TO RISK DISTRIBUTION ---")
for rr_min in [1.0, 1.2, 1.5, 1.8, 2.0, 2.5]:
    subset = trades[trades['reward_to_risk'] >= rr_min]
    if len(subset) < 3:
        continue
    wr = subset['is_win'].mean()
    total_r = subset['realized_r'].sum()
    print(f"  RR>={rr_min:.1f}: {len(subset):3d} trades | WR={wr:.1%} | R={total_r:+.2f}")

# --- Combined filter: best combo sweep ---
print("\n--- COMBINED FILTER SWEEP (Probability + Edge) ---")
best_wr = 0
best_r = -999
best_combo = None
for p_thresh in [0.52, 0.54, 0.56, 0.58, 0.60, 0.62, 0.65]:
    for e_thresh in [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]:
        subset = trades[(trades['probability'] >= p_thresh) & (trades['edge_score'] >= e_thresh)]
        if len(subset) < 5:
            continue
        wr = subset['is_win'].mean()
        total_r = subset['realized_r'].sum()
        if total_r > best_r:
            best_r = total_r
            best_combo = (p_thresh, e_thresh, len(subset), wr, total_r)
        if wr >= 0.65 and total_r > 0:
            print(f"  p>={p_thresh:.2f} + edge>={e_thresh:.2f}: {len(subset):3d} trades | WR={wr:.1%} | R={total_r:+.2f} ✨")

if best_combo:
    print(f"\n  🏆 BEST COMBO: p>={best_combo[0]:.2f} + edge>={best_combo[1]:.2f}")
    print(f"     → {best_combo[2]} trades | WR={best_combo[3]:.1%} | R={best_combo[4]:+.2f}")

# --- Fold analysis ---
print("\n--- BY FOLD ---")
for fold, grp in trades.groupby('fold'):
    wr = grp['is_win'].mean()
    total_r = grp['realized_r'].sum()
    count = len(grp)
    print(f"  Fold {fold}: {count:3d} trades | WR={wr:.1%} | R={total_r:+.2f}")

# --- Session breakout vs others ---
print("\n--- REMOVING SESSION_BREAKOUT ---")
no_sb = trades[trades['setup_name'] != 'session_breakout']
print(f"  Without session_breakout: {len(no_sb)} trades | WR={no_sb['is_win'].mean():.1%} | R={no_sb['realized_r'].sum():+.2f}")

# --- Bars open analysis ---
print("\n--- BARS OPEN (holding time) ---")
print(f"  Winners avg bars: {winners['bars_open'].mean():.1f}")
print(f"  Losers  avg bars: {losers['bars_open'].mean():.1f}")

# --- Market bias alignment ---
if 'market_bias' in trades.columns:
    print("\n--- MARKET BIAS ALIGNMENT ---")
    aligned = trades[
        ((trades['direction'] == 'long') & (trades['market_bias'] == 'bullish')) |
        ((trades['direction'] == 'short') & (trades['market_bias'] == 'bearish'))
    ]
    misaligned = trades[~trades.index.isin(aligned.index)]
    if len(aligned) > 0:
        print(f"  Aligned:    {len(aligned):3d} trades | WR={aligned['is_win'].mean():.1%} | R={aligned['realized_r'].sum():+.2f}")
    if len(misaligned) > 0:
        print(f"  Misaligned: {len(misaligned):3d} trades | WR={misaligned['is_win'].mean():.1%} | R={misaligned['realized_r'].sum():+.2f}")
