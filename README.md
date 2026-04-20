# XM Gold M5 Model

โปรเจกต์นี้เป็นโครงเริ่มต้นสำหรับเทรดทอง `M5` บน `XM MT5` โดยใช้ `LightGBM meta-model` เพื่อคัด setup ที่ควรเข้าและสร้างผลลัพธ์เป็น `entry / SL / TP`

## ลำดับใช้งานที่แนะนำ

1. เปิด `XM MT5` และล็อกอินบัญชีที่ต้องการใช้
2. ดูว่า symbol ทองจริงในบัญชีชื่ออะไร
3. export ข้อมูล `M5`
4. เทรนโมเดลจากข้อมูลจริง
5. สร้างสัญญาณล่าสุดจากโมเดล
6. รันตัวอ่านสัญญาณสดจาก `MT5`

## คำสั่งหลัก

ดู symbol ทองใน MT5:

```powershell
python scripts\inspect_mt5_gold_symbols.py
```

export ข้อมูล `M5` ย้อนหลัง 365 วัน:

```powershell
python scripts\export_mt5_bars.py --timeframe M5 --days 365 --output data\raw\xauusd_m5.parquet
```

ถ้าจะระบุ symbol เอง:

```powershell
python scripts\export_mt5_bars.py --symbol XAUUSD --timeframe M5 --days 365 --output data\raw\xauusd_m5.parquet
```

เทรนโมเดล:

```powershell
python scripts\train_m5_meta_model.py --data data\raw\xauusd_m5.parquet
```

ขอสัญญาณล่าสุด:

```powershell
python scripts\generate_latest_signal.py --data data\raw\xauusd_m5.parquet --model artifacts\m5_meta_model.joblib
```

ขอสัญญาณสดจาก MT5 โดยตรง:

```powershell
python scripts\score_mt5_live_signal.py --model artifacts\GOLD_M5_meta_model.joblib --symbol GOLD --timeframe M5 --bars 5000
```

ถ้าต้องการให้อ่านง่ายใน terminal:

```powershell
python scripts\score_mt5_live_signal.py --model artifacts\GOLD_M5_meta_model.joblib --symbol GOLD --timeframe M5 --bars 5000 --pretty
```

รัน loop เพื่อรอสัญญาณใหม่ทุกแท่งและ log ลงไฟล์:

```powershell
python scripts\run_mt5_signal_loop.py --model artifacts\GOLD_M5_meta_model.joblib --symbol GOLD --timeframe M5 --bars 5000 --poll-seconds 20 --log-file artifacts\live_signals.jsonl
```

ถ้าต้องการให้แสดงแบบ terminal-friendly ทุกแท่ง:

```powershell
python scripts\run_mt5_signal_loop.py --model artifacts\GOLD_M5_meta_model.joblib --symbol GOLD --timeframe M5 --bars 5000 --poll-seconds 20 --pretty
```

ถ้าต้องการ alert เฉพาะตอนมี `trade`:

```powershell
python scripts\run_mt5_signal_loop.py --model artifacts\GOLD_M5_meta_model.joblib --symbol GOLD --timeframe M5 --bars 5000 --poll-seconds 20 --trade-alerts-only --alerts-file artifacts\trade_alerts.jsonl --beep
```

## LINE Alert

ตั้งค่า environment variables:

```powershell
$env:LINE_CHANNEL_ID="YOUR_CHANNEL_ID"
$env:LINE_CHANNEL_SECRET="YOUR_CHANNEL_SECRET"
$env:LINE_CHANNEL_ACCESS_TOKEN="YOUR_CHANNEL_ACCESS_TOKEN"
$env:LINE_TO_USER_ID="YOUR_LINE_USER_OR_GROUP_ID"
```

ถ้ายังไม่มี `CHANNEL_ACCESS_TOKEN` ให้ออก token ก่อน:

```powershell
python scripts\issue_line_access_token.py
```

จากนั้นเอาค่า `access_token` ที่ได้ไปตั้งเป็น:

```powershell
$env:LINE_CHANNEL_ACCESS_TOKEN="PASTE_ACCESS_TOKEN_HERE"
```

ถ้ายังไม่มี `LINE_TO_USER_ID` ให้เปิดตัวรับ webhook ก่อน:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\start_line_webhook_stack.ps1
```

สคริปต์จะคืน `webhook_url` ให้เอาไปวางในช่อง `Webhook URL` ของ LINE Developers Console

ถ้ามี `LINE_CHANNEL_ACCESS_TOKEN` ตั้งไว้แล้ว stack นี้จะเปิด `auto-reply` ให้เอง เพื่อให้บอทตอบกลับเมื่อมีคนแอดหรือส่งข้อความเข้ามา

จากนั้น:

1. เปิด webhook ใน LINE Console
2. แอด OA/บอทเป็นเพื่อน
3. ส่งข้อความ `help` หรือ `status` หาบอท
4. ดู `userId` ที่จับได้

อ่าน `userId` ที่จับได้:

```powershell
python scripts\show_line_targets.py
```

เมื่อได้แล้วให้ตั้ง:

```powershell
$env:LINE_TO_USER_ID="Uxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"
```

ถ้าจะหยุด webhook stack:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\stop_line_webhook_stack.ps1
```

ส่งข้อความทดสอบไป LINE:

```powershell
python scripts\send_line_test_message.py --message "XM GOLD M5 test"
```

คำสั่งที่บอทรองรับในแชต:

- `status` : ดึงสัญญาณล่าสุดจาก MT5 และสรุป `trade / no-trade`
- `help` : แสดงรายการคำสั่ง

เปิด live runner พร้อมยิง LINE เมื่อมี `trade`:

```powershell
python scripts\run_mt5_signal_loop.py --model artifacts\GOLD_M5_meta_model.joblib --symbol GOLD --timeframe M5 --bars 5000 --poll-seconds 20 --trade-alerts-only --alerts-file artifacts\trade_alerts.jsonl --line-push --beep
```

## คอลัมน์ข้อมูลที่รองรับ

อย่างน้อยต้องมี:

- `timestamp`
- `open`
- `high`
- `low`
- `close`

ถ้ามีเพิ่มจะดี:

- `tick_volume`
- `spread`

## หมายเหตุ

- ตอนนี้ `v1` เป็น `signal engine` ไม่ใช่ auto-trading เต็มรูปแบบ
- ให้ใช้บัญชี demo หรือข้อมูลย้อนหลังจริงตรวจสอบก่อนเสมอ
- ชื่อ symbol ของทองใน XM อาจไม่ใช่ `XAUUSD` ตรง ๆ จึงมีสคริปต์ inspect แยกไว้ให้
- ในบัญชีที่ทดสอบล่าสุด symbol ทองที่ใช้ได้คือ `GOLD`
- `live_signals.jsonl` เก็บทุกแท่งที่ระบบตรวจ
- `trade_alerts.jsonl` เก็บเฉพาะแท่งที่ระบบให้ `trade`
- LINE integration ของโปรเจกต์นี้ใช้ `Messaging API` ไม่ใช้ `LINE Notify`
- `LINE_TO_USER_ID` ต้องเป็น `userId` ของ Messaging API เช่นขึ้นต้นด้วย `U...` ไม่ใช่ LINE ID ในแอป
## Tuning

Run walk-forward tuning for the LightGBM stack:

```powershell
python scripts\tune_m5_meta_model.py --data data\raw\GOLD_M5.parquet --trials 10 --folds 3 --output-model artifacts\GOLD_M5_meta_model_tuned.joblib --results-path artifacts\GOLD_M5_tuning_results.json
```

This writes:

- `artifacts\GOLD_M5_meta_model_tuned.joblib`
- `artifacts\GOLD_M5_meta_model_tuned.metrics.json`
- `artifacts\GOLD_M5_tuning_results.json`

## Review

Review historical model-selected trades:

```powershell
python scripts\review_m5_model_history.py --data data\raw\GOLD_M5.parquet --model artifacts\GOLD_M5_meta_model_tuned.joblib --output-trades artifacts\GOLD_M5_selected_trades.csv --output-summary artifacts\GOLD_M5_review_summary.json --recent 12
```

## Walk-Forward Backtest

Run an out-of-sample walk-forward backtest:

```powershell
python scripts\walkforward_backtest_m5_model.py --data data\raw\GOLD_M5.parquet --folds 3 --min-train-rows 400 --output-trades artifacts\GOLD_M5_walkforward_trades.csv --output-summary artifacts\GOLD_M5_walkforward_summary.json --recent 10
```

## Paper Trade

Run the live loop with a one-position paper trading journal:

```powershell
python scripts\run_mt5_signal_loop.py --model artifacts\GOLD_M5_meta_model.joblib --symbol GOLD --timeframe M5 --bars 5000 --poll-seconds 5 --pretty --paper-trade --paper-reset
```

This writes:

- `artifacts\paper_trade_state.json`
- `artifacts\paper_trade_journal.jsonl`

Show the paper trade dashboard:

```powershell
python scripts\show_paper_trade_dashboard.py --pretty
```

## Historical Replay

Replay the current live paper-trade logic on historical `GOLD M5 + M1` data:

```powershell
python scripts\historical_replay_m5_m1.py --data-m5 data\raw\GOLD_M5.parquet --data-m1 data\raw\GOLD_M1.parquet --model artifacts\GOLD_M5_meta_model.joblib --output-trades artifacts\GOLD_M5_historical_replay_main_only_trades.csv --output-summary artifacts\GOLD_M5_historical_replay_main_only_summary.json --output-events artifacts\GOLD_M5_historical_replay_main_only_events.jsonl
```

Enable `M1 scout` during replay:

```powershell
python scripts\historical_replay_m5_m1.py --data-m5 data\raw\GOLD_M5.parquet --data-m1 data\raw\GOLD_M1.parquet --model artifacts\GOLD_M5_meta_model.joblib --paper-scout --output-trades artifacts\GOLD_M5_historical_replay_trades.csv --output-summary artifacts\GOLD_M5_historical_replay_summary.json --output-events artifacts\GOLD_M5_historical_replay_events.jsonl
```

## Walk-Forward Replay

Run a more realistic train-then-replay evaluation for each fold:

```powershell
python scripts\walkforward_replay_m5_m1.py --data-m5 data\raw\GOLD_M5.parquet --data-m1 data\raw\GOLD_M1.parquet --symbol GOLD --folds 3 --min-train-rows 400 --output-trades artifacts\GOLD_M5_walkforward_replay_main_only_trades.csv --output-summary artifacts\GOLD_M5_walkforward_replay_main_only_summary.json --output-events artifacts\GOLD_M5_walkforward_replay_main_only_events.jsonl
```

Enable `M1 scout` in walk-forward replay:

```powershell
python scripts\walkforward_replay_m5_m1.py --data-m5 data\raw\GOLD_M5.parquet --data-m1 data\raw\GOLD_M1.parquet --symbol GOLD --folds 3 --min-train-rows 400 --paper-scout --output-trades artifacts\GOLD_M5_walkforward_replay_with_scout_trades.csv --output-summary artifacts\GOLD_M5_walkforward_replay_with_scout_summary.json --output-events artifacts\GOLD_M5_walkforward_replay_with_scout_events.jsonl
```
