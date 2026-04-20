# Multi-Stage Trading Intelligence System TODO

เอกสารนี้คือรายการสิ่งที่ต้องทำสำหรับสร้างระบบเทรดแบบลำดับชั้น (hierarchical hybrid) ที่ใช้งานจริงได้, แม่นขึ้น, และอธิบายได้

## เป้าหมายระบบ

- ออกแบบเป็น 5 ชั้นหลัก:
  - Market Regime Model
  - Setup Detection Model
  - Candidate Entry/SL/TP Generator
  - Outcome Ranking / Meta-labeling Model
  - Explanation / Coaching Layer
- ใช้แนวทาง hybrid:
  - Sequence encoder จับ context ตลาด
  - Tabular boosting (LightGBM/CatBoost/XGBoost) ทำ ranking/decision
  - Structured explanation + LLM rewrite เฉพาะชั้นสื่อสาร

## สรุปสถาปัตยกรรมที่ต้องมี

1. Data and Event Layer
2. Regime Encoder
3. Setup Engine
4. Candidate Generator
5. Ranking/Meta-labeling
6. Confirmation Advisor
7. Explanation Coach

## Milestone Plan

## Phase 1 (Baseline ที่ deploy ได้เร็ว)

### 1) Data Layer + Event Sampling
- [ ] สร้าง pipeline รวมข้อมูล OHLCV (M1/M5/M15), spread, slippage, session, news marker
- [ ] เพิ่ม event-based sampling (ไม่ sample ทุกแท่ง)
- [ ] นิยาม event หลัก:
  - [ ] zone touch
  - [ ] liquidity sweep
  - [ ] breakout / retest
  - [ ] volatility compression / expansion
  - [ ] session open impulse
- [ ] สร้าง data contract สำหรับ feature/label schema (versioned)

### 2) Setup Engine (Rule-based candidate)
- [ ] นิยาม setup classes ขั้นต้น:
  - [ ] pullback continuation
  - [ ] breakout retest
  - [ ] sweep + reclaim
  - [ ] support/resistance rejection
  - [ ] failed breakout
  - [ ] exhaustion reversal
- [ ] ทำ rule engine ตรวจจับ setup จาก event + structure
- [ ] บันทึก setup candidates พร้อม reason codes

### 3) Candidate Entry/SL/TP Generator
- [ ] สร้าง candidate entry หลายแบบต่อ setup (เช่น zone top/mid, 0.382/0.5, FVG mid, confirmation entry)
- [ ] สร้าง candidate SL หลายแบบ (signal low, swing low, zone low, ATR-based, invalidation low)
- [ ] สร้าง candidate TP หลายแบบ (RR target, previous/session high, liquidity pool, measured move)
- [ ] รองรับการ generate แผน 20-200 แผนต่อ setup
- [ ] เก็บ geometry features ต่อ plan:
  - [ ] stop distance
  - [ ] RR to target
  - [ ] distance to invalidation
  - [ ] fill-chance proxy
  - [ ] chase flag

### 4) Ranking / Meta-labeling Baseline
- [ ] เทรน Model A: Fill probability (P(fill within N bars))
- [ ] เทรน Model B: TP-before-SL probability (conditional on fill)
- [ ] เทรน Model C: EV/MFE/MAE regression
- [ ] รวม score ด้วย weighted formula และ rank candidate
- [ ] แยก label not-filled ออกจาก losing trade ให้ชัดเจน

### 5) Explanation Templates (ยังไม่ใช้ LLM ตัดสิน)
- [ ] ออกแบบ structured decision state JSON มาตรฐาน
- [ ] map reason codes -> template message
- [ ] บังคับให้ตอบครบ 5 คำถามทุกสัญญาณ:
  - [ ] มุมมองตอนนี้
  - [ ] ควรทำอะไรตอนนี้
  - [ ] ทำไมเข้า/ยังไม่เข้า
  - [ ] ต้องรออะไร
  - [ ] invalidation คืออะไร

### Exit Criteria (Phase 1)
- [ ] มี pipeline end-to-end จาก event -> candidate -> ranking -> recommendation
- [ ] มี metric baseline ที่อ่านได้แยกตาม session
- [ ] มี explanation template ครบสำหรับสัญญาณหลัก

## Phase 2 (ยกระดับความแม่นและความน่าเชื่อถือ)

### 1) Market Regime Model
- [ ] นิยาม regime classes:
  - [ ] trend up
  - [ ] trend down
  - [ ] range
  - [ ] breakout expansion
  - [ ] mean reversion
  - [ ] news spike/abnormal volatility
  - [ ] liquidity sweep/fake breakout state
- [ ] สร้าง regime model (tabular baseline ก่อน, sequence model ตามหลัง)
- [ ] ส่งออก regime probabilities ให้ setup/ranking ใช้ร่วม

### 2) Setup Scoring Model (Hybrid)
- [ ] ให้ rule engine สร้าง setup candidate
- [ ] เทรน model เพื่อ score:
  - [ ] setup quality
  - [ ] invalidation risk
  - [ ] confirmation requirement

### 3) Confirmation Readiness Model
- [ ] นิยาม output actions:
  - [ ] ENTER_LIMIT_NOW
  - [ ] WAIT_BULLISH_CLOSE / WAIT_BEARISH_CLOSE
  - [ ] WAIT_RECLAIM_SIGNAL_HIGH / LOW
  - [ ] WAIT_RETEST
  - [ ] CANCEL_SETUP
- [ ] สร้าง labels จาก winning entries ย้อนหลัง (confirmation patterns)
- [ ] ต่อผลลัพธ์เข้ากับ explanation layer

### 4) Calibration + Thresholding
- [ ] ทดสอบ isotonic regression
- [ ] ทดสอบ Platt scaling
- [ ] ทดสอบ beta calibration
- [ ] เลือก calibrated model ตาม reliability/calibration error

### 5) Validation Framework (ห้าม random split)
- [ ] ทำ walk-forward: train 6 เดือน -> validate 1 เดือน -> test 1 เดือน
- [ ] รันหลาย folds อย่างน้อย 3 folds
- [ ] รายงานแยกตาม regime/session/news

### Exit Criteria (Phase 2)
- [ ] calibration ดีขึ้นอย่างมีนัยสำคัญ
- [ ] confirmation model ลด false entry ได้
- [ ] walk-forward metrics เสถียรกว่า baseline

## Phase 3 (Context backbone + advanced modeling)

### 1) Sequence Encoder
- [ ] ทดลอง TCN
- [ ] ทดลอง Transformer/PatchTST (หรือ TFT หาก covariates เยอะ)
- [ ] input: OHLCV sequence + microstructure + session/news/time
- [ ] output: latent context embedding + regime-related signals

### 2) Latent Fusion with Tabular Ranker
- [ ] รวม latent embedding กับ handcrafted features
- [ ] เทรน ranker แบบ pairwise/LambdaMART หรือ boosting ranking objective
- [ ] ประเมิน precision@top-k และ regret vs best candidate

### 3) Survival Modeling (optional but recommended)
- [ ] ทำ time-to-fill model
- [ ] ทำ time-to-TP/SL model
- [ ] ใช้ผลเพื่อปรับ pending order expiry และ cancel policy

### 4) LLM Rewrite Layer (เฉพาะภาษามนุษย์)
- [ ] คง source of truth เป็น structured decision state
- [ ] ใช้ LLM rewrite เพื่ออ่านง่ายและ coaching tone
- [ ] ตรวจ explanation consistency score เทียบ structured facts

### Exit Criteria (Phase 3)
- [ ] top-k candidate quality ดีขึ้นแบบสม่ำเสมอ
- [ ] ระบบ explanation อ่านง่ายขึ้นโดยไม่หลุดข้อเท็จจริง

## Phase 4 (Research Branch)

- [ ] Imitation learning จาก trader logs/annotations (ถ้ามี)
- [ ] Offline RL (state/action/reward นิยามชัด, coverage เพียงพอ)
- [ ] Uncertainty-aware decisioning
- [ ] Stress test ช่วงข่าวแรง/abnormal regime

## Labeling Checklist (ต้องทำละเอียด)

สำหรับทุก candidate plan ต้องมี labels ต่อไปนี้:
- [ ] filled or not
- [ ] TP first / SL first (conditional on fill)
- [ ] time to fill
- [ ] time to TP/SL
- [ ] MFE
- [ ] MAE
- [ ] realized RR
- [ ] confirmation happened first?
- [ ] invalidation happened before entry?

## Feature Checklist (minimum set)

### Price Structure
- [ ] HH/HL/LH/LL state
- [ ] swing strength
- [ ] distance to last swing high/low
- [ ] BOS / CHoCH
- [ ] trend slope
- [ ] local fractal count

### Candle Behavior
- [ ] body ratio
- [ ] upper/lower wick ratio
- [ ] engulfing flags
- [ ] inside/outside bar
- [ ] rejection candle score
- [ ] impulse score

### Volatility
- [ ] ATR
- [ ] ATR percentile
- [ ] bar range z-score
- [ ] realized volatility windows
- [ ] compression/expansion state

### Liquidity / Zone
- [ ] distance to zone
- [ ] touches count
- [ ] time spent in zone
- [ ] zone penetration depth
- [ ] reclaim score
- [ ] sweep score
- [ ] FVG interaction

### Timing
- [ ] session (Asia/London/NY)
- [ ] minutes from session open
- [ ] day of week
- [ ] minutes to high-impact news
- [ ] post-news elapsed time

### Market Friction
- [ ] spread
- [ ] spread percentile
- [ ] slippage estimate
- [ ] abnormal gap/jump flag

## Metrics Dashboard (ห้ามดูแค่ win rate)

- [ ] precision@top-k candidates
- [ ] expectancy
- [ ] fill precision/recall
- [ ] TP-before-SL accuracy + calibration
- [ ] MAE/MFE prediction error
- [ ] avg adverse excursion after signal
- [ ] regret (chosen vs best candidate)
- [ ] cancel decision precision
- [ ] explanation consistency score
- [ ] regime-wise and session-wise breakdown

## Guardrails (สิ่งที่ห้ามพลาด)

- [ ] ห้ามใช้ random split
- [ ] ห้าม optimize accuracy metric อย่างเดียว
- [ ] ห้ามรวม not-filled กับ losing trade
- [ ] ห้ามใช้หยาบ label แบบแท่งเดียว buy/sell ดีไหม
- [ ] ห้ามให้ LLM เป็น decision maker โดยไม่มี structured facts
- [ ] ห้ามสรุปเฉพาะ aggregate backtest โดยไม่แตก regime/session/news

## Suggested Repository Tasks

- [ ] เพิ่มโฟลเดอร์/โมดูลแยก:
  - [ ] src/data_pipeline/
  - [ ] src/regime/
  - [ ] src/setup_engine/
  - [ ] src/candidate_generator/
  - [ ] src/ranking/
  - [ ] src/confirmation/
  - [ ] src/explanation/
  - [ ] src/evaluation/
- [ ] เพิ่ม config versioning สำหรับ features/labels/models
- [ ] เพิ่ม experiment tracking + artifact naming convention
- [ ] เพิ่ม automated report สำหรับ walk-forward ทุก fold

## Definition of Done (Project)

- [ ] ระบบสามารถ generate candidate plans และเลือก top plan ได้เสถียร
- [ ] คะแนนโมเดลผ่าน walk-forward อย่างน้อย 3 folds
- [ ] มี calibration ที่เชื่อถือได้สำหรับ threshold decision
- [ ] มี confirmation advisor ที่ลด false entry
- [ ] มี explanation ที่อธิบายเหตุผลครบและสอดคล้องกับ structured state
- [ ] มี report แยกตาม regime/session/news สำหรับตัดสิน deploy
