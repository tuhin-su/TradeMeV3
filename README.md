# TradeME — AI-Powered NSE Trading System

Production-ready LightGBM trading system for NSE equities.  
Data → Features → Train → Paper-trade → Live (when ready).

---

## Architecture

```
Yahoo Finance / NSE
       │
       ▼
  NSELiveFeed (data/feed.py)
       │ raw OHLCV bar
       ▼
  Engine (model/engine.py)            ◄── LightGBM clf + reg (models/)
       │ Signal(action, confidence, kelly_fraction, SL, TP)
       ▼
  Executor (services/executor.py)
       │ BUY / COVER / HOLD
       ├──► FakeBroker (adapters/broker.py)   ◄── JSON state (broker_data/)
       ├──► RabbitMQ   (adapters/mq.py)       ◄── topics: signal, trade, alert
       └──► PostgreSQL (adapters/database.py) ◄── trades, signals tables

  Pipeline (services/pipeline.py)  ──► runs nightly
       ├──► DataCollector (data/collector.py) ──► PostgreSQL candles+features
       ├──► Exporter (data/export.py)         ──► exports/data_sheet.csv
       └──► train_model (model/training.py)   ──► models/lgbm_clf.txt + reg.txt

  Health (services/health.py)  ──► GET /health  /ready  /status  (port 8080)
```

---

## Quickstart

### 1. Prerequisites
- Docker + Docker Compose
- Python 3.11+ (for local dev)

### 2. Configure

```bash
cp .env.example .env
# Edit .env — at minimum set DB_PASS and RABBITMQ_PASS
```

### 3. Start infrastructure

```bash
make up
# or: docker compose up -d
```

### 4. Collect data + train (first run)

```bash
make collect    # pulls 3 years of OHLCV from Yahoo Finance into PostgreSQL
make export     # exports features to exports/data_sheet.csv
make train      # trains LightGBM models → models/lgbm_clf.txt + lgbm_reg.txt
```

### 5. Run the executor (paper trading)

```bash
# Replay mode (fast, uses data_sheet.csv)
make executor

# Live mode (polls Yahoo Finance every minute)
docker compose run --rm executor python main.py executor --live
```

---

## Commands

All commands go through `main.py`:

| Command | Description |
|---|---|
| `python main.py executor` | Live paper trading (default) |
| `python main.py executor --replay` | Replay last market day (In-RAM Sandbox) |
| `python main.py executor --replay --date YYYY-MM-DD` | Replay specific historical day |
| `python main.py pipeline` | Run collect + export + train once |
| `python main.py pipeline --schedule` | Daily scheduled pipeline |
| `python main.py train` | Train from existing data_sheet.csv |
| `python main.py collect` | Backfill OHLCV only |
| `python main.py export` | Export DB features to CSV only |
| `python main.py health` | Start health-check server |

---

## Executor flags

```
python main.py executor --help

  --replay          Use historical replay mode (default: live)
  --date YYYY-MM-DD Replay a specific day (default: last market day)
  --speed FLOAT     Replay bars/sec (default: 50)
  --max-bars INT    Stop after N bars (0 = unlimited)
  --balance FLOAT   Starting capital in ₹ (default: from config)
  --symbols SYM...  Override watchlist symbols
  --clf PATH        Classifier model path
  --reg PATH        Regressor model path
  --max-hold INT    Max bars to hold a position
  --fresh           Wipe broker state and start clean
```

---

## High-Fidelity Professional Realism

The system is configured for **High-Fidelity Paper Trading**, ensuring that paper results are a statistically honest representation of live performance on the **NSE** via **Angel One**.

- **Realistic Latency**: Simulated round-trip delay of **200ms – 1000ms** for every order.
- **Slippage Model**: Integrated 0.07% (`0.0007`) one-way slippage to account for bid-ask spreads.
- **Zero Look-Ahead Bias**: Orders are placed based on Bar #X data but are only **FILLED** once the next price bar (#X+1) arrives.
- **Full Statutory Charges**: Automatic deduction of STT, GST, SEBI charges, and Stamp Duty at current Indian rates.
- **Professional Capital Base**: Defaulted to **₹100,000** to ensure realistic position sizing for high-priced stocks (TCS, RELIANCE, etc.).

---

## Configuration

All configuration lives in `.env`.  Key parameters:

| Variable | Default | Description |
|---|---|---|
| `INITIAL_BALANCE` | `100000` | Recommended floor for professional testing |
| `CONFIDENCE_GATE` | `0.40` | Min BUY probability to enter |
| `PRED_RETURN_GATE` | `0.002` | Min predicted 5-bar return (0.2%) |
| `STOP_LOSS` | `-0.03` | Hard stop (-3%) |
| `TAKE_PROFIT` | `0.08` | Take profit (+8%) |
| `KELLY_FRACTION` | `1.0` | Full Kelly (default) |
| `SIM_LATENCY_MIN_MS` | `200` | Min retail bridge round-trip delay |
| `LIVE_TRADE` | `false` | Set `true` only with real credentials |

> **Important:** `CONFIDENCE_GATE` and `PRED_RETURN_GATE` must match the values  
> used during training for backtested performance to carry through to live trading.

---

## RabbitMQ Topics

| Routing Key | Queue | Published by |
|---|---|---|
| `signal.new` | `trademe.signals` | Engine (every bar) |
| `trade.buy_filled` | `trademe.trades` | Executor (on fill) |
| `trade.max_hold` | `trademe.trades` | Executor (on exit) |
| `pipeline.start` | `trademe.pipeline` | Pipeline / Executor |
| `alert.telegram` | `trademe.alerts` | Executor (on fill) |
| `error.*` | `trademe.errors` | Any component |

RabbitMQ management UI: http://localhost:15672

---

## Health API

```
GET http://localhost:8080/health   → 200  {"status": "alive"}
GET http://localhost:8080/ready    → 200/503  {"ready": true/false, "subsystems": {...}}
GET http://localhost:8080/status   → 200  full JSON status
```

---

## Directory Structure

```
trademe/
├── main.py                  # Unified CLI entry point
├── config.py                # All configuration (typed dataclasses)
├── requirements.txt
├── Dockerfile               # Multi-stage production image
├── docker-compose.yml       # All services with health checks
├── .env.example             # Configuration template
├── Makefile                 # Dev shortcuts
├── watchlist.json           # NSE symbols to trade
│
├── adapters/
│   ├── mq.py                # RabbitMQ producer + consumer (topic exchange)
│   ├── database.py          # PostgreSQL (connection pool, migrations)
│   └── broker.py            # FakeBroker paper trading engine
│
├── model/
│   ├── engine.py            # LightGBM inference engine (FIXED gates)
│   └── training.py          # Model training + backtesting
│
├── services/
│   ├── executor.py          # Live trading loop (MQ + DB integrated)
│   ├── pipeline.py          # Data + training scheduler
│   └── health.py            # HTTP health-check server
│
├── data/
│   ├── feed.py              # NSELiveFeed (live + replay modes)
│   ├── collector.py         # OHLCV backfill via Yahoo Finance
│   └── export.py            # DB → CSV exporter
│
├── engine/
│   ├── features.py          # Feature engineering
│   ├── labels.py            # Label generation
│   └── dataset.py           # Dataset builder
│
├── utils/
│   └── logger.py            # Async-safe logger (Rich console + file)
│
├── scripts/
│   ├── export_model.py      # Bundle models into .pkg file
│   └── reset_db.py          # Drop + recreate schema
│
├── models/                  # Generated model files (gitignored)
├── exports/                 # Generated CSVs (gitignored)
├── broker_data/             # FakeBroker state (gitignored)
└── logs/                    # Log files (gitignored)
```

---

## Key Bug Fixes (vs original codebase)

1. **Engine gate mismatch** — original `Engine.__init__` defaulted `confidence_gate=0.30`  
   while `config.py` had `CONFIDENCE_GATE=0.80`.  Executor never passed config values  
   to Engine, so the live gate was 30% — far below the trained 80% threshold.  
   **Fix:** all gates default to `cfg.model.*` and are always consistent.

2. **MQ never called from Executor** — original Executor never published signals or  
   trades to RabbitMQ despite the MQ infrastructure being set up.  
   **Fix:** every signal and trade fill is published via non-blocking `publish()`.

3. **Trades never persisted to DB** — FakeBroker only wrote to local JSON files.  
   **Fix:** `services/executor.py` calls `db.insert_trade()` on every fill.

4. **MQ reconnect spin loop** — original worker retried instantly on connection  
   failure (100% CPU burn).  
   **Fix:** exponential backoff, capped at 60 seconds.

5. **`main.py` was empty** — no entry point existed.  
   **Fix:** unified CLI with subcommands.

6. **`requirement.text`** — wrong file extension; `gunicorn`, `prometheus-client`  
   were missing.  
   **Fix:** `requirements.txt` with correct pinned deps.

7. **Docker had no app service** — original `docker-compose.yml` only defined Postgres and RabbitMQ with no app container.  
   **Fix:** full compose with multi-stage Dockerfile, health checks, named volumes, and isolated network.

8. **Engine Feature Mismatch** — Engine previously crashed if the trained model's feature count didn't match the hardcoded baseline.  
   **Fix:** `AIEngine` now dynamically syncs its feature list directly from the loaded LightGBM model at startup.

9. **Log Noise (Delisted Symbols)** — Symbols like `TATAMOTORS` flooded logs with "Data missing" warnings.  
   **Fix:** Implemented session-level suppression; warnings appear only once per session.

10. **Executor Feedback Loop** — Orders were being falsely reported as "Rejected" when they were actually PENDING fill at the next bar.  
    **Fix:** Refactored execution reporting to differentiate between `FILLED`, `PENDING_QUEUE`, and `REJECTED (with reason)`.

11. **Config Naming Mismatch** — Environment overrides for latency were being ignored due to key name mismatches.  
    **Fix:** Standardized to `SIM_LATENCY_MIN_MS` and `SIM_LATENCY_MAX_MS`.
