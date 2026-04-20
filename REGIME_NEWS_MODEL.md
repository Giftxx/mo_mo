# Regime + News Model

เอกสารนี้สรุปสถาปัตยกรรมเวอร์ชันที่ให้ระบบเรียนรู้ `สภาพตลาด`, `sequence ของแท่งเทียน`, และ `บริบทข่าว`

## โครงระบบ

1. `Market Regime Layer`

- `sideway`
- `trend_up`
- `trend_down`
- `transition`

2. `Sequence Candle Layer`

- ใช้ลำดับแท่งย้อนหลัง `8` แท่ง
- ให้โมเดลเห็น `body`, `wick`, `range`, `close_delta`, `high_delta`, `low_delta`

3. `News / Shock Layer`

- รองรับไฟล์ข่าวที่ `data/calendar/economic_events.csv`
- ถ้ายังไม่มีไฟล์ข่าว จะยังมี `shock proxy` จาก volatility / spread ให้

4. `Regime-specific Entry Models`

- global model ใช้เป็น fallback
- regime model แยกตาม `sideway / trend_up / trend_down / transition` เมื่อข้อมูลพอ

## ไฟล์หลัก

- [features.py](</C:/Users/chama/Documents/Playground/money/src/xm_gold_m5_model/features.py:1>)
- [news.py](</C:/Users/chama/Documents/Playground/money/src/xm_gold_m5_model/news.py:1>)
- [model.py](</C:/Users/chama/Documents/Playground/money/src/xm_gold_m5_model/model.py:1>)
- [signal.py](</C:/Users/chama/Documents/Playground/money/src/xm_gold_m5_model/signal.py:1>)

## วิธีเติมข่าวจริง

1. คัดลอกไฟล์ template:

```powershell
Copy-Item data\calendar\economic_events.template.csv data\calendar\economic_events.csv
```

2. เติมข่าวจริงลงไฟล์ `economic_events.csv`

ต้องมีคอลัมน์:

- `timestamp`
- `impact`
- `currency`
- `title`

3. เทรนใหม่:

```powershell
python scripts\train_m5_meta_model.py --data data\raw\GOLD_M5.parquet --output-model artifacts\GOLD_M5_meta_model.joblib
```

4. รัน backtest ใหม่:

```powershell
python scripts\walkforward_backtest_m5_model.py --data data\raw\GOLD_M5.parquet --folds 3 --min-train-rows 400 --output-trades artifacts\GOLD_M5_walkforward_trades.csv --output-summary artifacts\GOLD_M5_walkforward_summary.json --recent 12
```
