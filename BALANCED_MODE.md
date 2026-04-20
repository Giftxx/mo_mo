# Balanced Mode

This profile is the current `precision-first` live mode for `GOLD M5`.

What it does:

- Uses [GOLD_M5_meta_model.joblib](C:/Users/chama/Documents/Playground/money/artifacts/GOLD_M5_meta_model.joblib)
- Favors fewer but cleaner trades
- Requires stronger `structure + probability + expected R` before a live trade is allowed
- Keeps weak setups in `watch` mode instead of forcing entries
- Supports `paper trade` and the headless runner

Current live profile:

- `fvg_retest`: allowed in `London` and `New York`
- `trend_pullback`: allowed in `London`
- `session_breakout`: allowed in `London`
- `micro_reclaim`: allowed only in `London` with stricter thresholds
- `range_reversion`: watch-only for now

Commands:

Score once:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\score_gold_m5_balanced.ps1
```

Run live:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_gold_m5_balanced.ps1
```

Run live with paper trade:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_gold_m5_balanced.ps1 -PaperTrade
```

Start a fresh paper journal:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_gold_m5_balanced.ps1 -PaperTrade -PaperReset
```
