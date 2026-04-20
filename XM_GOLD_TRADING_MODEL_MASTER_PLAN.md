# XM Gold Trading Model Master Plan

เอกสารนี้เป็นพิมพ์เขียวสำหรับสร้างระบบเทรดทองคำบน XM แบบใช้งานจริง โดยตั้งเป้าไปที่ความทนทานของระบบ, ความสามารถในการทดสอบย้อนหลังอย่างถูกต้อง, และความพร้อมในการ deploy มากกว่าการไล่หา win rate สูง ๆ แบบหลอกตา

## 1. เป้าหมายของโปรเจกต์

เป้าหมายหลัก:
- สร้างระบบเทรด `XAUUSD` บน `XM MT5` ที่ตัดสินใจได้เป็นระบบ, ทดสอบย้อนหลังได้, และต่อยอดสู่ demo/live ได้จริง
- โฟกัส `intraday short-hold` เป็นหลัก โดยยึด `M5` เป็น timeframe ทำงานหลักให้เหมาะกับสไตล์เทรดและข้อจำกัดเรื่องทุน
- เพิ่มโอกาสทำกำไรหลังหัก spread, slippage, latency, และต้นทุน execution แล้ว
- ลด overfitting และลดโอกาสพังเมื่อ regime ตลาดเปลี่ยน
- ทำระบบให้ “เลือกไม่เทรด” ได้เมื่อ edge ไม่ชัด แทนที่จะบังคับเข้าออเดอร์ตลอด

สิ่งที่เอกสารนี้ไม่สัญญา:
- ไม่มีโมเดลไหน “แม่นที่สุด” หรือการันตีกำไรได้
- เป้าหมายที่ถูกต้องคือ `robust expected value` และ `controlled drawdown` ไม่ใช่ความแม่นเชิงทฤษฎีอย่างเดียว

## 2. Reality Check ที่ต้องยอมรับก่อนเริ่ม

ข้อเท็จจริงสำคัญ:
- ทองคำบน XM ถูกเทรดในรูปแบบ `CFD` ไม่ใช่การถือทองจริง
- เวลาเทรดของโลหะมีค่าดูได้จากบัญชีที่ล็อกอินอยู่ และอาจต่างกันตามสัญลักษณ์/ประเภทบัญชี
- XM รองรับ `MT5` และระบุว่าสามารถใช้งาน `Expert Advisors` ได้
- ฝั่ง MetaTrader 5 มี official Python package ที่รองรับการดึงข้อมูลราคา, symbol info, ตรวจสอบคำสั่ง, และส่งคำสั่งเทรด

ข้อสรุปเชิงวิศวกรรม:
- เราจะไม่ hard-code รายละเอียด symbol เช่น ขนาด lot, margin, จุดทศนิยม, หรือชื่อสัญลักษณ์ตายตัว
- ตัวระบบต้องอ่านข้อมูลจริงจากบัญชี XM ที่เชื่อมต่ออยู่ทุกครั้งผ่าน `symbol_info`, `account_info`, และประวัติคำสั่ง

Inference ที่ใช้ในแผนนี้:
- ชื่อสัญลักษณ์จริงอาจเป็น `XAUUSD`, `GOLD`, `XAUUSDm` หรือรูปแบบใกล้เคียง ขึ้นกับบัญชี XM/เซิร์ฟเวอร์ที่ล็อกอินอยู่
- เพราะฉะนั้น production code ต้อง detect symbol จากบัญชีจริง ไม่เดาชื่อจากอินเทอร์เน็ต

## 3. Objective ที่ถูกต้อง

แทนที่จะถามว่า “โมเดลแม่นที่สุดคืออะไร” โปรเจกต์นี้จะตอบคำถามที่ถูกต้องกว่า:

1. ตลาดทองใน XM ช่วงไหน “ควรเทรด” และช่วงไหน “ไม่ควรแตะ”
2. ถ้าจะเทรด ควรเล่นฝั่ง `long`, `short`, หรือ `flat`
3. ควรเสี่ยงกี่ lot เมื่อ volatility, spread, และ margin เปลี่ยน
4. ถ้า execution แย่ลงจาก backtest จริง ระบบยังรอดไหม
5. ถ้าจะเข้าเทรด ระบบต้องบอก `entry`, `SL`, `TP` ได้แบบมีเหตุผลและวัดผลย้อนหลังได้

ผลลัพธ์หลักของระบบในเวอร์ชันแรก:
- ถ้า `no-trade` ต้องตอบชัดว่าไม่ควรเข้า
- ถ้า `trade` ต้องส่งออกอย่างน้อย:
  `direction`, `entry zone`, `stop loss`, `take profit`, `setup expiry`, `confidence/regime note`

นิยามของระบบสำหรับโปรเจกต์นี้:
- `v1` เน้นเป็น `signal engine` ที่บอกจุดเข้า `SL/TP` อย่างเป็นระบบ
- `v2` ค่อยต่อยอดเป็น `execution engine` สำหรับส่งคำสั่งอัตโนมัติ
- แบบนี้จะ debug, backtest, และเทียบผลกับการใช้งานจริงได้ง่ายกว่ารีบทำ full auto ตั้งแต่วันแรก

## 4. North Star ของระบบ

ระบบที่ดีสำหรับทองบน XM ต้องมีคุณสมบัติแบบนี้:
- ไม่พึ่ง signal ชุดเดียว
- มี regime filter
- มี cost-aware backtest
- มี position sizing ตามความเสี่ยง
- มี hard risk limit
- มี rollout แบบ `research -> backtest -> demo -> micro-live -> scale`

## 5. แนวคิดกลยุทธ์ที่แนะนำ

แนวทางที่ผมแนะนำเป็นหลัก:
- ใช้ `hybrid system` ไม่ใช่ pure black-box model
- ให้ `rule-based signal generator` คัด candidate setup ก่อน
- ใช้ `ML meta-model` เป็นตัวตัดสินว่า setup ไหน “ควรเทรด/ไม่ควรเทรด”
- ใช้ `trade-parameter engine` สำหรับแปลง setup ให้เป็น `entry`, `SL`, `TP`
- ใช้ `risk engine` แยกออกจาก model เสมอ

เหตุผล:
- ทองคำมี noise สูง, spread/latency impact สูง, และ regime เปลี่ยนเร็ว
- pure direction classifier แบบเดาราคา bar ถัดไปมักดูดีใน notebook แต่พอ live แล้วพังง่าย
- meta-labeling บน setup ที่มีความหมายเชิงตลาดมัก robust กว่าในงานเทรดจริง

## 6. Timeframe และ Scope เริ่มต้น

Scope v1 ที่ปรับให้ตรงกับโจทย์นี้:
- Instrument หลัก: `XAUUSD` บน XM
- Trading style: `intraday short-hold`
- Primary decision timeframe: `M5`
- Context timeframe: `M15`, `H1`
- Optional execution refinement: `M1` เฉพาะไว้ช่วย timing เข้า/ออก ไม่ใช้เป็น timeframe หลักของ model
- ใช้ tick data สำหรับจำลอง spread/slippage และตรวจคุณภาพ execution
- ตั้งสมมติฐานว่าดีลส่วนใหญ่ควรจบภายในวัน และไม่ควรลากข้ามช่วง spread ผันผวนถ้า edge ไม่ชัดจริง

เหตุผลที่ใช้ M5 เป็นแกน:
- เหมาะกับทุนเริ่มต้นเล็กกว่าการถือยาว เพราะใช้ stop ที่สั้นลงได้
- มีจำนวนตัวอย่างมากพอสำหรับพัฒนา model และทดสอบซ้ำ
- ยังไม่ noisy เท่า `M1` ถ้าเรายังไม่ได้มี execution infra ที่เร็วมาก

เหตุผลที่ยังต้องดู `M15/H1`:
- ใช้กรองทิศหลักและ regime
- ลดการเข้าเทรดสวนโครงสร้างใหญ่แบบไม่จำเป็น
- ช่วยให้ signal บน `M5` ไม่กลายเป็นการไล่ราคาทุกแท่ง

เหตุผลที่ไม่เริ่มจาก M1:
- noise สูงมาก
- ไวต่อ latency และ slippage เกินไป
- overfit ง่าย

ข้อควรจำเรื่องทุนน้อย:
- ทุนน้อยไม่ได้แปลว่าควรใช้ leverage เต็มตลอด
- บน `M5` ต้นทุนพวก spread และ slippage จะกินสัดส่วนกำไรแรงกว่าการถือยาว
- เป้าหมายของ v1 คือ `อยู่รอด + สม่ำเสมอ` ไม่ใช่เร่งคูณทุนด้วยการ overtrade

## 7. สถาปัตยกรรมระบบ

```mermaid
flowchart LR
    A["XM MT5 Terminal"] --> B["Data Ingestion Layer"]
    B --> C["Raw Data Store (Parquet/DuckDB)"]
    C --> D["Feature Pipeline"]
    D --> E["Labeling + Sample Builder"]
    E --> F["Model Training"]
    F --> G["Walk-Forward Backtest"]
    G --> H["Risk Engine"]
    H --> I["Execution Bridge"]
    I --> A
    G --> J["Reports + Monitoring"]
    I --> J
```

องค์ประกอบหลัก:
- `Data Ingestion`
  ดึง `bars`, `ticks`, `symbol_info`, `account_info`, และ `trade history` จาก MT5
- `Raw Data Store`
  เก็บข้อมูลแบบไม่แปลงเพื่อย้อนตรวจสอบได้
- `Feature Pipeline`
  สร้าง feature จากราคา, volatility, spread, session, regime, market structure
- `Labeling`
  สร้าง label แบบ triple-barrier หรือ horizon-based return
- `Model Training`
  ฝึก baseline model และ meta-model
- `Walk-Forward Backtest`
  ประเมินแบบ out-of-sample และ forward window
- `Risk Engine`
  จำกัด lot size, exposure, daily loss, spread filter, volatility filter
- `Execution Bridge`
  ตรวจ margin ก่อนส่งคำสั่งจริง และเช็ก slippage/latency
- `Monitoring`
  เก็บ execution log, model output, pnl attribution, drift

## 8. Data ที่ต้องใช้

### 8.1 ข้อมูลหลักจาก MT5/XM

ต้องดึงอย่างน้อย:
- OHLCV bars หลาย timeframe
- Tick data
- Bid/ask spread
- Symbol metadata
- Order / deal history
- Account equity / free margin

ฟังก์ชันที่ควรใช้:
- `copy_rates_from`
- `copy_rates_range`
- `copy_ticks_range`
- `symbol_info`
- `symbol_info_tick`
- `order_check`
- `order_send`
- `positions_get`
- `history_deals_get`

### 8.2 ข้อมูลเสริมที่แนะนำ

ข้อมูลเสริม:
- session markers: Asia, London, New York
- high-impact news windows: CPI, NFP, FOMC, Fed speakers
- realized volatility
- rolling spread statistics
- intraday range compression/expansion

ข้อกำหนด:
- ข้อมูลเสริมต้องใช้แบบไม่ก่อ data leakage
- ถ้ายังไม่มี news feed ที่น่าเชื่อถือ ให้เริ่มจาก session + volatility ก่อน

## 9. Feature Engineering ที่ควรทำ

### 9.1 Price/Return Features

- log return หลายช่วง
- rolling momentum
- breakout distance
- distance from session high/low
- ATR-normalized move
- candle body / wick ratio

### 9.2 Volatility Features

- ATR
- realized volatility
- range expansion
- volatility regime percentile
- bar overlap ratio

### 9.3 Microstructure Features

- current spread
- spread z-score
- spread percentile by session
- tick imbalance
- short-term order pressure proxy
- last 3/6/12 bar range บน `M5`
- pullback depth relative to recent impulse
- breakout retest distance
- rejection candle strength

### 9.4 Regime Features

- trend slope บน `M15/H1/H4`
- ADX หรือ trend strength proxy
- mean-reversion score
- breakout regime score
- trend-following allowed / disallowed flag

### 9.5 Session Features

- session one-hot
- London open proximity
- New York open proximity
- rollover avoidance window
- pre-news / post-news cool-down flag

## 10. Labeling Strategy ที่แนะนำ

เริ่มจาก 2 แนวแบบนี้:

### Option A: Triple-Barrier Labeling

เหมาะเมื่อ:
- ต้องการสะท้อน stop / take-profit จริง
- อยากให้ model เห็นความไม่สมมาตรของ reward/risk

Label:
- `+1` = long candidate สำเร็จ
- `-1` = short candidate สำเร็จ
- `0` = ไม่ควรเทรด / ไม่มี edge

### Option B: Meta-Labeling

วิธีทำ:
- baseline strategy สร้าง candidate signal ก่อน
- model ทำหน้าที่ approve / reject

ข้อดี:
- ลดการบังคับให้ model เดาทิศทุกเวลา
- ใช้งานจริงกับตลาด noisy อย่างทองได้ดีกว่าในหลายกรณี

คำแนะนำ:
- เริ่มด้วย `meta-labeling` เป็นแกนหลักของ v1

คำแนะนำเฉพาะสำหรับ `M5`:
- ใช้ holding horizon ประมาณ `3-12 bars` เป็นค่าเริ่มต้นของการทดลอง
- ใช้ dynamic barrier ตาม `ATR(M5)` หรือ rolling range แทนการ fix จุดตายตัว
- บังคับมี `timeout exit` เสมอ เพราะดีลเทรดสั้นที่ไม่ไปต่อมักกลายเป็นต้นทุนจม
- ถ้า spread เกิน threshold ที่กำหนด ให้ label เป็น `no-trade` ได้เลย

### การสร้าง Entry / SL / TP

เพราะระบบนี้ต้อง “บอกจุดเข้าและจุดออก” ไม่ใช่แค่บอกทิศทาง เราจะออกแบบ output แบบนี้:

- `Entry`
  ใช้ได้ทั้งแบบ market, limit-on-pullback, หรือ breakout-stop ตามประเภท setup
- `SL`
  วางจาก invalidation จริงของ setup ไม่ใช่เดาสุ่ม เช่น swing high/low, structure break, หรือ ATR buffer
- `TP`
  เริ่มจาก `TP1/TP2` หรือ target เดียวที่อิง `R multiple`, session range, หรือ liquidity target
- `Expiry`
  ถ้าราคาไม่เข้า entry ภายในจำนวนแท่งที่กำหนด setup ต้องหมดอายุ

กฎออกแบบเบื้องต้น:
- `SL` ต้องมาก่อน `TP` เสมอ
- ห้ามสร้าง setup ที่ stop แคบเกินจริงจนโดน noise บ่อย
- ห้ามส่งสัญญาณถ้า `reward-to-risk` ต่ำกว่าเกณฑ์ขั้นต่ำ
- ถ้า spread กินระยะ stop มากเกินไป ให้ `no-trade`

รูปแบบ output ที่แนะนำ:

```text
timestamp
symbol
setup_type
direction
entry_min
entry_max
stop_loss
take_profit_1
take_profit_2
expiry_bars
confidence_score
regime_tag
```

## 11. ชุดโมเดลที่ควรลองตามลำดับ

ลำดับที่แนะนำ:

1. `Rule-based baseline`
   ใช้เป็น benchmark และตัวสร้าง candidate setup
2. `Logistic Regression / Linear baseline`
   เอาไว้จับสัญญาณว่าปัญหามี signal จริงไหม
3. `LightGBM / XGBoost / CatBoost`
   เป็นตัวหลักของ v1 เพราะเร็ว, ตีความได้พอสมควร, และทำงานกับ tabular feature ดี
4. `Sequence model` เช่น TCN/LSTM/Transformer ขนาดเล็ก
   ค่อยพิจารณาเมื่อ baseline แข็งแรงแล้วเท่านั้น

หลักคิด:
- ถ้า gradient boosting ยังไม่ผ่าน out-of-sample อย่าข้ามไป deep learning
- complexity ต้องมาทีหลัง edge จริง

## 12. Baseline Strategy ที่ต้องมี

ก่อนใช้ ML ต้องมี benchmark ที่ชัด:

### Baseline 1: M5 Trend Pullback Continuation

กติกาคร่าว ๆ:
- `H1` และ `M15` ไปทางเดียวกัน
- รอ pullback บน `M5` แทนการไล่แท่ง breakout
- เข้าเฉพาะเมื่อ spread ปกติและยังไม่ห่างจากโครงสร้างมากเกินไป
- `entry` = โซนรีเทสต์หรือแท่งยืนยันบน `M5`
- `SL` = ใต้/เหนือ swing ล่าสุด + buffer
- `TP` = อย่างน้อย 1 จุดที่อิง `R multiple` หรือ retest high/low ก่อนหน้า
- ออกเมื่อครบ timeout, โดน stop, หรือ momentum หมด

### Baseline 2: M5 Session Breakout

กติกาคร่าว ๆ:
- โฟกัสช่วง `London open` และ `New York open`
- วัด opening range หรือ pre-breakout compression
- เข้าเมื่อ breakout พร้อม volatility expansion
- `entry` = break high/low ของ opening range หรือ retest level
- `SL` = กลับเข้า range พร้อม buffer
- `TP` = measured move, range expansion multiple, หรือ liquidity pool ถัดไป
- ถ้า breakout ไม่ follow-through ภายในไม่กี่แท่ง ให้ cut เร็ว

### Baseline 3: M5 No-Trade Filter

กติกาคร่าว ๆ:
- spread กว้างผิดปกติ
- volatility สูงผิด regime จน stop ต้องกว้างเกิน reward
- ใกล้ rollover
- อยู่ในช่วงข่าวเสี่ยง
- มีสัญญาณซ้อนกันแต่ context `M15/H1` ไม่สนับสนุน

เป้าหมาย:
- ให้ ML เอาชนะ baseline หลังหักต้นทุนจริง

## 13. Backtest Framework ที่ต้องใช้

ข้อบังคับของระบบ backtest:
- ใช้ `walk-forward evaluation`
- มี `purged / embargoed split` ถ้า sample ซ้อนกัน
- จำลอง spread จริง
- จำลอง slippage
- จำลอง execution delay
- รองรับ stop loss / take profit / timeout exit
- แยก in-sample, validation, out-of-sample ชัดเจน
- สรุปผลแยกตาม session สำหรับระบบ `M5`
- แยกผลแบบ `long`, `short`, และ `no-trade`
- ทดสอบ sensitivity ต่อ spread widening เพราะระบบเทรดสั้นจะเปราะกับต้นทุนมาก

สิ่งที่ห้ามทำ:
- random split ธรรมดา
- ใช้ feature ที่รู้อนาคต
- optimize ซ้ำ ๆ จนติดชุดข้อมูลเดียว

## 14. Metrics ที่ต้องวัด

อย่าดูแค่ accuracy

Metrics หลัก:
- net pnl after costs
- expectancy per trade
- average `R multiple`
- profit factor
- max drawdown
- Sharpe / Sortino
- hit rate
- average hold time
- turnover
- slippage sensitivity
- performance by session
- performance by regime
- distribution ของระยะ `SL` และ `TP`
- ค่าเฉลี่ยจริงของ `entry slippage` เทียบกับ setup ที่ระบบแนะนำ

เกณฑ์ผ่านสำหรับ v1 ควรเน้น:
- out-of-sample ยังบวกหลังต้นทุน
- drawdown ไม่เกิน risk budget ที่กำหนด
- ผลลัพธ์ไม่พึ่งเดือนเดียว
- live demo ใกล้เคียง backtest ภายใน tolerance ที่รับได้

## 15. Risk Engine ที่ต้องแยกจากโมเดล

Risk rules ขั้นต่ำ:
- เสี่ยงต่อดีลไม่เกินเปอร์เซ็นต์ที่กำหนดของ equity
- daily loss limit
- weekly drawdown guard
- max concurrent exposure
- spread filter
- abnormal volatility filter
- stop trading after consecutive losses threshold
- cooldown หลังข่าวแรง

Default เชิงวิศวกรรมสำหรับ v1 ที่ค่อนข้าง conservative:
- เริ่มทดสอบที่ความเสี่ยงต่อดีลประมาณ `0.25% - 0.50%` ของ equity
- จำกัดจำนวนดีลต่อ session เพื่อกัน overtrade
- ถ้าเสียติดกันหลายดีลใน session เดียว ให้หยุดระบบชั่วคราว
- ถ้า spread หรือ slippage หลุดจาก percentile ปกติของ session ให้ block order

หมายเหตุ:
- ค่าพวกนี้เป็นค่าเริ่มต้นสำหรับ design/risk testing ไม่ใช่การรับประกันผลตอบแทน
- ค่าจริงต้องปรับจากข้อมูล execution ของบัญชี XM ที่คุณใช้จริง

สิ่งที่ไม่ควรใช้:
- martingale
- grid เพิ่มไม้เฉลี่ยแบบไม่มีขอบเขต
- lot ทบเพื่อไล่ทุน

## 16. Execution Layer บน XM

หลักการ execution:
- ใช้ `MetaTrader5` Python package เชื่อมกับ `XM MT5 terminal`
- ก่อนส่งคำสั่งทุกครั้งต้องเรียก `order_check`
- หลังส่งคำสั่งต้อง log `requested price`, `filled price`, `spread`, `latency`, `retcode`
- ต้องมี `kill switch` ปิดระบบทันทีเมื่อ execution ผิดปกติ
- ถ้าระบบนี้เน้น `M5` ให้มี `max acceptable spread` และ `max acceptable slippage` ชัดเจนก่อนส่งคำสั่งทุกครั้ง

หน้าที่หลักของระบบใน v1:
- สร้าง signal payload ที่มี `entry/SL/TP` ชัดเจน
- log ว่าราคาวิ่งเข้า setup จริงไหม
- log ว่า SL/TP ที่แนะนำถูกแตะอย่างไรเมื่อเทียบกับ backtest

เมื่อไปสู่ v2:
- สามารถ map signal payload นี้ไปเป็นคำสั่งจริงใน MT5 ได้โดยตรง
- แต่ logic การสร้าง `entry/SL/TP` ต้องผ่านการพิสูจน์ใน signal mode ก่อน

สิ่งที่ production ต้องทำ:
- detect symbol จริงจากบัญชี
- ตรวจ `trade_contract_size`, `volume_min`, `volume_step`, `digits`, `point`
- คำนวณ lot จาก risk budget และ margin จริง
- บันทึกทุก order/deal สำหรับ post-trade analysis
- รองรับการปิด position เร็วเมื่อ timeout หมด แม้สัญญาณยังไม่ invalid เต็มรูปแบบ

## 17. Rollout Plan แบบปลอดภัย

ลำดับ rollout:

1. `Research only`
   ยังไม่ส่งคำสั่งจริง
2. `Backtest`
   ทดสอบหลายช่วงตลาด
3. `Forward demo`
   รันบนบัญชี demo อย่างน้อยหลายสัปดาห์
4. `Micro live`
   lot เล็กสุดเท่าที่บัญชีรองรับ
5. `Scale carefully`
   เพิ่มขนาดเมื่อ execution และ risk stable จริง

กฎสำคัญ:
- ห้ามกระโดดจาก notebook ไป live ทันที
- live capital ต้องเริ่มจากจำนวนที่ยอมเสียได้
- ถ้าเป็นสาย `M5` ให้ผ่าน demo ช่วง London/New York หลายสัปดาห์ก่อน เพราะ 2 ช่วงนี้มักเป็นตัวชี้จริงของ execution quality

## 18. Milestone ที่แนะนำ

### Phase 0: Broker Discovery

Deliverables:
- script เชื่อม MT5 สำเร็จ
- รายชื่อ symbol ที่ใช้เทรดทองจริงบนบัญชีนี้
- export symbol/account metadata

Definition of done:
- อ่าน bars, ticks, symbol info ได้ครบ
- ส่ง mock order check ได้

### Phase 1: Data Pipeline

Deliverables:
- data ingestion script
- raw parquet store
- data validation report

Definition of done:
- มีข้อมูลย้อนหลัง usable อย่างน้อยหลายเดือนถึงหลายปีตามที่บัญชี/แหล่งข้อมูลมี
- ตรวจ missing, duplicate, timezone, session mapping แล้ว

### Phase 2: Baseline System

Deliverables:
- baseline strategies
- cost-aware backtest
- first report

Definition of done:
- baseline รันซ้ำได้แบบ reproducible

### Phase 3: ML v1

Deliverables:
- feature pipeline
- labeling pipeline
- training pipeline
- model registry แบบง่าย

Definition of done:
- มี out-of-sample report เปรียบเทียบ baseline vs model

### Phase 4: Forward Demo

Deliverables:
- signal service
- execution logger
- monitoring dashboard/report

Definition of done:
- ระบบรันอัตโนมัติบน demo ได้ต่อเนื่อง

### Phase 5: Micro Live

Deliverables:
- live guardrails
- post-trade review process
- weekly risk review

Definition of done:
- live deviation จาก demo/backtest อยู่ในกรอบที่ยอมรับได้

## 19. โครงสร้างโปรเจกต์ที่แนะนำ

```text
money/
  XM_GOLD_TRADING_MODEL_MASTER_PLAN.md
  config/
    symbols.example.yaml
    risk.example.yaml
    sessions.example.yaml
  data/
    raw/
    staging/
    features/
    reports/
  notebooks/
  src/
    data/
    features/
    labeling/
    models/
    backtest/
    execution/
    risk/
    monitoring/
    utils/
  tests/
  docs/
    research_notes/
    reports/
```

## 20. Tech Stack ที่แนะนำ

สำหรับ v1:
- Python 3.11+
- `MetaTrader5`
- `pandas` หรือ `polars`
- `numpy`
- `scikit-learn`
- `lightgbm` หรือ `xgboost`
- `duckdb`
- `pyarrow`
- `matplotlib` / `plotly`
- `pytest`

เพิ่มเติมภายหลัง:
- `optuna` สำหรับ tuning
- `mlflow` สำหรับ experiment tracking
- `FastAPI` ถ้าจะแยก signal service

## 21. งานสัปดาห์แรกที่ควรทำ

ลำดับงานสัปดาห์แรก:

1. เชื่อม `XM MT5` กับ Python ให้ได้
2. ดึงรายชื่อ symbol และ metadata ของทองจากบัญชีจริง
3. ดาวน์โหลด bars และ ticks ของ symbol ที่ถูกต้อง
4. สร้าง data quality report สำหรับ `M5`, `M15`, `H1`
5. สร้าง baseline backtest v0 สำหรับ `M5 trend pullback` และ `M5 session breakout`
6. กำหนด session filter, spread filter, และ timeout exit
7. ค่อยเริ่ม feature + label pipeline ที่ออกแบบสำหรับ `M5`

ถ้า 7 ข้อนี้ยังไม่เสร็จ อย่าเพิ่งไปทำ deep learning

## 22. Acceptance Criteria สำหรับ “พร้อมเทรดจริง”

ระบบจะถือว่า “พร้อมพิจารณา live” เมื่อ:
- data pipeline เสถียร
- backtest ใช้ต้นทุนจริงใกล้เคียง execution
- out-of-sample เป็นบวกหลายช่วง
- forward demo ไม่หลุดจาก backtest จนผิดปกติ
- risk limits ทำงานจริง
- มี kill switch, logs, และ post-trade review ครบ
- signal ที่ออกมามี `entry/SL/TP` ชัดเจนและตีความตรงกันทุกครั้ง
- ระยะ `SL` ไม่แคบเกินจริงสำหรับ noise ของ `M5`
- `TP` และ `expiry` สอดคล้องกับพฤติกรรมจริงของ session ที่เทรด

## 23. ความเสี่ยงหลักของโปรเจกต์

ความเสี่ยงที่ต้องเฝ้า:
- overfitting กับช่วงตลาดเดียว
- data leakage จาก feature/label
- spread/slippage ต่ำเกินจริงใน backtest
- execution mismatch ระหว่าง demo กับ live
- margin/risk sizing ผิดเพราะ hard-code symbol spec
- model drift เมื่อ volatility regime เปลี่ยน

## 24. หลักการตัดสินใจสำคัญ

ถ้าต้องเลือก direction ของโปรเจกต์ ให้ยึดกฎนี้:

1. `Robustness > Accuracy`
2. `Out-of-sample > In-sample`
3. `Execution realism > Pretty chart`
4. `Risk-adjusted return > Raw return`
5. `Small live proof > Big backtest claim`

## 25. ข้อสรุปเชิงกลยุทธ์

แผนที่ดีที่สุดสำหรับงานนี้ไม่ใช่การเริ่มจาก “หา AI ที่ทายทองให้ตรงที่สุด”

แต่คือการสร้างระบบ 3 ชั้น:
- ชั้นที่ 1: `Baseline strategy + regime filter`
- ชั้นที่ 2: `ML meta-model`
- ชั้นที่ 3: `Risk + execution control`

นี่คือเส้นทางที่มีโอกาสรอดในโลกจริงมากกว่า และเหมาะกับการทำงานบน XM/MT5 มากที่สุด

## 26. งานถัดไปหลังจากเอกสารนี้

หลังจากแผนนี้ ขั้นต่อไปที่ควรลงมือทันทีคือ:

1. scaffold โปรเจกต์จริง
2. เขียนตัวเชื่อม `XM MT5 -> Python`
3. สร้าง data ingestion pipeline
4. สร้าง baseline backtester
5. แล้วค่อยเริ่มฝึก ML v1

## 27. Verified References

เอกสารนี้อิงจากข้อมูลทางการที่ตรวจสอบได้ ณ วันที่ 13 เมษายน 2026:

- XM Precious Metals: https://www.xm.com/tw/precious-metals
- XM MT5: https://www.xm.com/mt5
- MetaTrader 5 Strategy Testing: https://www.metatrader5.com/en/terminal/help/algotrading/testing
- MetaTrader 5 Python Integration: https://www.mql5.com/en/docs/python_metatrader5
- XM Risk Disclosure PDF: https://www.xm.com/assets/pdf/new/docs/XM-Risk-Disclosure.pdf

## 28. Final Recommendation

Recommendation เดียวที่สำคัญที่สุด:

ถ้าคุณเน้นเทรดสั้นและส่วนใหญ่เล่น `M5` ให้เริ่มจาก `M15/H1 context + M5 signal engine ที่ออก entry/SL/TP + cost-aware baseline + meta-labeling` และอย่า deploy live จนกว่าจะผ่าน `walk-forward` และ `forward demo` อย่างมีวินัย
