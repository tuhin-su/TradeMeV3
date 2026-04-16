# TradeMeV3 — Production Fixes

## What was wrong (simulation vs reality)

| Issue | Old behaviour | Fixed behaviour |
|---|---|---|
| Stock prices | ₹32–4,076 (arbitrary replay data) | Replay filtered to IST trading hours; prices validated against real NSE ranges |
| Leverage | 10.2× peak (deployed ₹3,06K on ₹30K capital) | Hard cap at 5× equity (`RISK_MAX_INTRADAY_LEVERAGE=5.0`) — matches Angel One / Zerodha limit |
| Charges | Only `brokerage_pct` deducted (~₹6 avg) | Full statutory round-trip: brokerage + STT + NSE exchange fees + IPFT + GST + SEBI + stamp duty (~₹82 per ₹1L trade) |
| Replay scope | 18,740 bars (3+ years) in one session | Day-scoped: most recent NSE trading day only (09:15–15:30 IST) |
| Win rate | 75.2% (inflated) | Will reflect realistic ~50–60% on proper day-scoped data |
| Return | 2,005% in one session | Physically bounded by 5× leverage and real charge drag |
| Order rejections | 100% fill rate | ~3% random rejection rate (`SIM_REJECTION_RATE_PCT=3.0`) simulating circuit breakers |
| Daily loss halt | Not implemented | Circuit breaker halts new buys if day P&L < -2% (`RISK_DAILY_LOSS_LIMIT=0.02`) |
| COVER signal attribution | `kelly_fraction=0.0`, `confidence=0.0` on all exits | `exit_reason` field on every COVER (SIGNAL / SL_HIT / TP_HIT / MAX_HOLD / SESSION_END) |
| Unused env vars | 60+ vars including `LATENCY_SIM`, `RABBITMQ_UI_PORT` | Removed all unused; only genuinely consumed vars remain |

## Files changed

### `config.py`
- Removed: `LATENCY_SIM`, `RABBITMQ_UI_PORT`, `PORTFOLIO_MAX_DEPLOY_PCT` over-deployment
- Added: `RISK_MAX_INTRADAY_LEVERAGE` (default 5.0)
- Added: `SIM_REJECTION_RATE_PCT` (default 3.0%)
- Fixed: `SimulationConfig` now holds all charge constants instead of partial duplicates
- Fixed: `_require()` now calls `sys.exit(1)` instead of silently returning `""`
- Fixed: `BrokerConfig.validate_live()` exits immediately if live credentials are missing

### `engine/charges.py`
- **Complete rewrite**: now calculates all 7 statutory charge components
- Added: `exchange_fees` (NSE ₹2.97/lakh), `ipft` (₹1/crore), corrected `gst` base
- Added: `TradeCharges.breakdown()` method for trade log readability
- Fixed: Previous version only calculated brokerage and dropped STT/GST/SEBI/stamp from the total

### `adapters/broker.py`
- `FakeBroker.place_buy()`: deducts `charges.total` (not `brokerage_pct × position`)
- `FakeBroker.place_cover()`: deducts sell-side full charges; logs breakdown
- `FakeBroker._check_buy_risk()`: enforces 5× leverage cap and per-trade size cap
- `FakeBroker._check_daily_loss()`: circuit breaker halts session on 2% loss
- `OrderRecord`: replaced single `brokerage` float with 7 charge fields; `brokerage` property kept for backward compat
- `Position`: renamed `brokerage_in` → `charges_in` (migration handled in `_restore()`)
- `OrderRecord.exit_reason`: new field on COVER orders for full signal attribution
- `SmartAPIBroker`: updated to log full charges (informational only for live mode)

### `adapters/simulated_broker.py`
- `place_buy()`: enforces 5× leverage cap; adds random rejection
- `_sync_order()`: applies full `calculate_indian_charges()` on both legs
- `_check_daily_loss()`: mirrors FakeBroker circuit breaker

### `data/feed.py`
- `_replay_stream()`: **day-scoped** — filters to IST market hours (09:15–15:30)
- Default behaviour: replays the most recent trading day in the CSV
- New `replay_day` parameter: `NSELiveFeed(..., replay_day="2024-03-15")`

### `services/executor.py`
- Added `--replay-day YYYY-MM-DD` CLI argument (passed to `NSELiveFeed`)

### `.env.example`
- Removed all unused variables
- Split into REQUIRED (secrets) and OPTIONAL (tuning) sections
- Added `RISK_MAX_INTRADAY_LEVERAGE` and `SIM_REJECTION_RATE_PCT`
- Updated defaults to match fixed config values

### `docker-compose.yml`
- Added `cache` volume mount (used by `DataCollector`)
- Removed `RABBITMQ_UI_PORT` port exposure (not needed in production)
- Updated pipeline schedule comment to reflect 15:31 IST default

## How to verify the fixes

```bash
# 1. Run a single-day backtest on the latest data
python main.py executor --max-bars 0 --speed 1000

# Check portfolio.json — equity should be realistic (<3× start)
# Check trade_log.json — charges_total should be ₹50–150 per trade

# 2. Verify charges for a sample trade
python3 -c "
from engine.charges import calculate_indian_charges
c = calculate_indian_charges(qty=10, price=1500, is_buy=True, is_intraday=True)
print('Buy leg:', c.breakdown())
c2 = calculate_indian_charges(qty=10, price=1520, is_buy=False, is_intraday=True)
print('Sell leg:', c2.breakdown())
print(f'Round-trip: ₹{c.total + c2.total:.2f} on ₹{10*1500:,} trade')
"
```
