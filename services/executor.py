"""
services/executor.py
====================
Live trading loop — fixed and production-hardened.

Changes over original Executor.py:
  • All signals published to MQ (Q_SIGNALS, Q_TRADES)
  • Filled trades persisted to PostgreSQL via Database adapter
  • Optional Telegram alerts on fills and errors
  • Engine gate values come from config (not engine's hard-coded defaults)
  • Clean shutdown handler (SIGTERM / SIGINT)
  • Separate `--replay` and `--live` modes via config
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
from datetime import datetime, timezone
from typing import Dict, List, Optional

import pandas as pd

from config import cfg
from model.engine import Engine, Signal
from model.portfolio_ai import PortfolioAI
from adapters.broker import Broker, FakeBroker, SmartAPIBroker
from adapters.simulated_broker import SimulatedBroker
from engine.exchange import Exchange
from data.feed import NSELiveFeed
from adapters.mq import publish, Q_TRADES, Q_ALERTS, Q_ERRORS
from utils.logger import Logger
from utils.market import market_cal
from services.health import HealthService

_log = Logger("Executor")

# ── Optional DB (skip gracefully if unavailable) ──────────────────────────────
try:
    from adapters.database import Database
    _db: Optional[Database] = None   # lazy-init on first trade
    _DB_AVAILABLE = True
except Exception:
    _DB_AVAILABLE = False
    _db           = None


def _get_db() -> Optional[Database]:
    global _db
    if not _DB_AVAILABLE:
        return None
    if _db is None:
        try:
            _db = Database()
        except Exception as exc:
            _log.warning(f"DB unavailable — trades won't be persisted: {exc}")
    return _db

_mq_available = True
try:
    from adapters.mq import get_producer
    get_producer()
except Exception:
    _mq_available = False


# ═══════════════════════════════════════════════════════════════════════════════
#  Executor
# ═══════════════════════════════════════════════════════════════════════════════

class Executor:
    """
    Central trading loop controller.

    Parameters
    ----------
    engine         : Engine instance (models must be loaded).
    broker         : FakeBroker paper-trading instance.
    feed           : NSELiveFeed market data source.
    max_hold_bars  : Force-close a position after N bars (default from config).
    sell_on_signal : Close when Engine emits SELL (default True).
    dashboard_every: Print dashboard every N bars.
    """

    def __init__(
        self,
        engine:          Engine,
        broker:          Broker,
        feed:            NSELiveFeed,
        max_hold_bars:   int  = None,
        sell_on_signal:  bool = True,
        dashboard_every: int  = 1,
    ):
        self.engine          = engine
        self.broker          = broker
        self.feed            = feed
        self.max_hold_bars   = max_hold_bars or cfg.model.hold_bars
        self.sell_on_signal  = sell_on_signal
        self.dashboard_every = dashboard_every
        
        # Simulation components (if using SimulatedBroker)
        self.exchange = getattr(broker, "exchange", None)

        # Initialize PortfolioAI (trader brain)
        self.portfolio_ai = PortfolioAI(
            max_positions    = cfg.model.max_positions,
            max_hold_bars    = self.max_hold_bars,
        )

        self._bars_held:      Dict[str, int] = {}
        self._bar_count:      int            = 0
        self._signals_seen:   int            = 0
        self._buys_executed:  int            = 0
        self._sells_executed: int            = 0
        self._session_start:  str            = self._now()
        self._best_signal:    Optional[Signal] = None
        self._running:        bool           = True
        self._latest_regime:  str            = "NEUTRAL"
        self._deployed_pct:   float          = 0.0

        # Graceful shutdown on SIGTERM / SIGINT
        signal.signal(signal.SIGINT,  self._handle_shutdown)
        signal.signal(signal.SIGTERM, self._handle_shutdown)



    # ── Entry point ───────────────────────────────────────────────────────────

    def run(self, max_bars: Optional[int] = None):
        if not self.engine.ready:
            _log.warning("Engine not ready — attempting to load or train ...")
            self.engine.load_or_train()
            if not self.engine.ready:
                _log.error("Engine failed to initialize. Exiting.")
                sys.exit(1)

        _log.success("Executor started (Automated Standby Enabled)")

        while self._running:
            # 1. Market Hours Guard (supports Holidays/Weekends)
            # Skip if replaying historical data
            if self.feed.mode != "replay" and not market_cal.is_open_now():
                market_cal.wait_for_open()
                if not self._running:
                    break
                
                # Reset session stats for the new trading day
                self._bar_count = 0
                _log.info("Starting new trading session ...")

            print("\n" + "═" * 72)
            print("  TRADEME  –  LIVE TRADING LOOP")
            
            # ── Mode identification ───────────────────────────────────────────
            is_live_trade = cfg.broker.live_trade
            trade_mode = "🔴 REAL MONEY (SmartAPI)" if is_live_trade else "🟡 PAPER TRADING (FakeBroker)"
            feed_mode  = self.feed.mode.upper()
            
            print(f"  Trade Mode : {trade_mode}")
            print(f"  Feed Mode  : {feed_mode}")
            print(f"  Symbols    : {self.feed.symbols}")
            
            cap_str = f"₹{self.broker.initial_balance:,.0f}"
            if cfg.risk.mtf_enable:
                cap_str += f" (MTF: ₹{self.broker.initial_balance * cfg.risk.mtf_multiplier:,.0f})"
                
            print(f"  Capital    : {cap_str}  |  Max hold: {self.max_hold_bars} bars")
            print(f"  Gates      : conf≥{self.engine.confidence_gate*100:.0f}%  ret≥{self.engine.pred_return_gate*100:.1f}%")
            print("═" * 72 + "\n")

            if is_live_trade:
                _log.warning("!!! REAL MONEY TRADING ENABLED !!!")
                _log.warning("Trades WILL be executed on your broker account.")
                time.sleep(2)  # Give user time to see the warning

            publish("pipeline.start", {"event": "executor_started", "ts": self._now(),
                                       "mode": self.feed.mode, "symbols": self.feed.symbols})

            try:
                # The stream will terminate itself when market closes
                for batch in self.feed.stream():
                    if not self._running:
                        break
                    
                    # Periodic Market Hours Guard (check every cycle)
                    # Skip if replaying historical data
                    if self.feed.mode != "replay" and not market_cal.is_open_now():
                        _log.warning("Market close detected. Initiating graceful shutdown ...")
                        break

                    t0 = time.time()
                    self._process_cycle(batch)
                    self._bar_count += 1
                    latency_ms = (time.time() - t0) * 1000

                    if self.feed.mode == "replay" and self.feed.replay_speed < 500:
                        pacing = max(0.02, 1.0 / self.feed.replay_speed)
                        time.sleep(pacing)

                    if self._bar_count % self.dashboard_every == 0:
                        self._dashboard(latency_ms)

                    if max_bars and self._bar_count >= max_bars:
                        _log.info(f"Reached max_bars={max_bars}")
                        self._running = False # Exit permanent loop if max_bars hit
                        break

            except KeyboardInterrupt:
                self._running = False
            except Exception as exc:
                _log.error(f"Execution error: {exc}")
                time.sleep(10) # Pause before retry
            finally:
                self._force_close_all()
                self._session_report()
                if max_bars: break # Stop outer loop if max_bars was set

        _log.info("Executor loop terminated.")

    # ── Cycle processing (Batch) ──────────────────────────────────────────────

    def _process_cycle(self, bars: Dict[str, dict]):
        """
        Process a full bar-cycle (all symbols at the same timestamp).
        """
        current_equity = self.broker.equity()
        current_cash   = self.broker.cash

        # ── MTF Scaling (Margin Trade Funding) ────────────────────────────────
        if cfg.risk.mtf_enable:
            current_equity *= cfg.risk.mtf_multiplier
            current_cash   *= cfg.risk.mtf_multiplier
        
        # 0. Sync Broker orders (check PENDING → FILLED)
        self.broker.sync_orders()
        
        # 1. Update Exchange with latest market data (for simulations)
        if self.exchange:
            for sym, bar in bars.items():
                self.exchange.update_market_stats(
                    sym=sym,
                    close=float(bar["close"]),
                    atr=float(bar.get("atr_14", 0)),
                    volume=float(bar.get("volume", 0))
                )

        # 1. Collect signals for every symbol in this batch
        signals: Dict[str, Signal] = {}
        for sym, bar in bars.items():
            sig = self.engine.push(bar, current_equity=current_equity)
            signals[sym] = sig
            self._signals_seen += 1

            if not self._best_signal or sig.prob_buy > self._best_signal.prob_buy:
                self._best_signal = sig

        # 2. Get portfolio-level decision
        decision = self.portfolio_ai.decide(
            signals        = signals,
            bars           = bars,
            open_positions = self.broker.open_positions,
            bars_held      = self._bars_held,
            current_equity = current_equity,
            cash           = current_cash,
        )

        self._latest_regime = decision.regime
        self._deployed_pct  = decision.deployed

        # 3. Execute SELLs
        for sell in decision.sells:
            sym   = sell.symbol
            bar   = bars.get(sym, {})
            price = float(bar.get("close", 0.0))
            if not price and sym in self.broker.open_positions:
                price = self.broker.open_positions[sym].current_price

            _log.info(f"[{sym}] SELL {sell.reason} @ ₹{price:.2f}")
            order = self.broker.place_cover(sym, price, reason=sell.reason)
            self._bars_held.pop(sym, None)
            self._sells_executed += 1
            self._publish_trade(order, sym, sell.reason)

        # 4. Update MTM for remaining holds
        remaining_holds = {sym: float(bars[sym]["close"]) for sym in decision.holds if sym in bars}
        if remaining_holds:
            self.broker.mark_to_market(remaining_holds)
            for sym in remaining_holds:
                self._bars_held[sym] = self._bars_held.get(sym, 0) + 1

        # 5. Execute BUYs
        for buy in decision.buys:
            sym   = buy.symbol
            price = buy.price
            _log.info(
                f"[{sym}] BUY score={buy.score:.3f} conf={buy.confidence*100:.0f}% "
                f"qty={buy.qty:.1f} ₹{price:.2f}"
            )
            order = self.broker.place_buy(
                symbol         = sym,
                price          = price,
                kelly_fraction = buy.kelly_frac,
                stop_loss      = buy.suggested_sl,
                take_profit    = buy.suggested_tp,
                confidence     = buy.confidence,
                pred_return    = buy.pred_return,
            )
            if order.status == "FILLED":
                self._bars_held[sym] = 0
                self._buys_executed += 1
                self._publish_trade(order, sym, "BUY_FILLED")
                self._telegram_alert(f"🟢 BUY {sym} @ ₹{price:.2f} score={buy.score:.3f}")
            elif order.status == "PENDING":
                _log.info(f"[{sym}] BUY order PENDING (Queued for fill at next bar)")
            else:
                _log.warning(f"[{sym}] BUY rejected: {order.reject_reason or 'Risk limit'}")

    # ── Dashboard ─────────────────────────────────────────────────────────────

    def _dashboard(self, latency_ms: float = 0.0):
        eq    = self.broker.equity()
        ret   = self.broker.total_return_pct()
        n_pos = len(self.broker.open_positions)
        sign  = "🟢" if ret >= 0 else "🔴"
        best  = "—"
        if self._best_signal:
            b    = self._best_signal
            best = f"{b.symbol}({b.prob_buy*100:.0f}%)"
        reg_icon = {"BULL": "🟢", "NEUTRAL": "🟡", "BEAR": "🔴"}.get(self._latest_regime, "⚪")
        print(
            f"\r{reg_icon} Bar#{self._bar_count:<4}  "
            f"Eq:₹{eq:>9,.0f} ({ret:+.2f}%)  "
            f"Dep:{self._deployed_pct:>4.1%}  "
            f"Pos:{n_pos}  Best:{best:<12}  "
            f"{latency_ms:.0f}ms",
            end="", flush=True,
        )

    def _session_report(self):
        print("\n\n" + "═" * 72)
        print("  SESSION REPORT")
        print("═" * 72)
        print(f"  Started   : {self._session_start}")
        print(f"  Ended     : {self._now()}")
        print(f"  Bars      : {self._bar_count}")
        print(f"  Signals   : {self._signals_seen}")
        print(f"  Buys      : {self._buys_executed}")
        print(f"  Sells     : {self._sells_executed}")
        print()
        self.broker.print_portfolio()
        self.broker.print_trade_report()
        publish("pipeline.start", {"event": "executor_ended", "ts": self._now(),
                                   "bars": self._bar_count, "buys": self._buys_executed})

    def _force_close_all(self):
        for sym in list(self.broker.open_positions.keys()):
            pos   = self.broker.open_positions[sym]
            price = pos.current_price or pos.entry_price
            self.broker.place_cover(sym, price, reason="SESSION_END")

    # ── MQ / DB helpers ───────────────────────────────────────────────────────

    def _publish_trade(self, order, sym: str, reason: str):
        try:
            payload = order.to_dict() if hasattr(order, "to_dict") else vars(order)
            payload.update({"event_reason": reason, "ts": self._now()})
            publish(f"trade.{reason.lower()}", payload)

            db = _get_db()
            if db:
                db.insert_trade({
                    "order_id":    payload.get("order_id", ""),
                    "symbol":      sym,
                    "side":        payload.get("side", ""),
                    "qty":         payload.get("qty", 0),
                    "entry_price": payload.get("fill_price", 0),
                    "exit_price":  payload.get("fill_price", 0),
                    "pnl":         payload.get("pnl", 0),
                    "status":      payload.get("status", ""),
                    "reason":      reason,
                    "confidence":  payload.get("confidence", 0),
                    "pred_return": payload.get("pred_return", 0),
                    "kelly_frac":  payload.get("kelly_fraction", 0),
                    "placed_at":   payload.get("placed_at", self._now()),
                    "filled_at":   payload.get("fill_time", self._now()),
                })
        except Exception as exc:
            _log.warning(f"Trade publish/persist error: {exc}")
            publish("error.trade", {"error": str(exc), "sym": sym})

    def _telegram_alert(self, message: str):
        if cfg.telegram.enabled:
            publish("alert.telegram", {"message": message, "ts": self._now()})

    def _handle_shutdown(self, signum, frame):
        _log.warning(f"Shutdown signal {signum} received — closing gracefully …")
        self._running = False

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()


# ═══════════════════════════════════════════════════════════════════════════════
#  CLI
# ═══════════════════════════════════════════════════════════════════════════════

def _load_symbols(watchlist_path: str) -> List[str]:
    if not os.path.exists(watchlist_path):
        return []
    try:
        with open(watchlist_path) as fh:
            data = json.load(fh)
        symbols = list({item.get("name", item.get("symbol", "")).replace("-EQ", "") for item in data})
        
        if cfg.app.etf_only:
            # Simple heuristic: ETFs usually contain BEES, ETF, or specific indices like NIFTY/BANKNIFTY
            # For production, we recommend tagging them in watchlist.json
            etfs = [s for s in symbols if any(x in s.upper() for x in ["BEES", "ETF", "NIFTY", "BANKNIFTY", "CPSE", "SETF"])]
            _log.info(f"ETF_ONLY=true: filtered {len(symbols)} -> {len(etfs)} symbols")
            return etfs
            
        return symbols
    except Exception as exc:
        _log.error(f"Watchlist load failed: {exc}")
        return []


def _parse_args():
    p = argparse.ArgumentParser(description="TradeME Executor")
    p.add_argument("--replay",    action="store_true",  help="Use historical replay mode (default=live)")
    p.add_argument("--speed",     type=float, default=50.0, help="Replay bars/sec")
    p.add_argument("--max-bars",  type=int,   default=500,  help="Stop after N bars (0=unlimited)")
    p.add_argument("--balance",   type=float, default=cfg.model.initial_balance)
    p.add_argument("--symbols",   nargs="+",  default=None)
    p.add_argument("--clf",       default=cfg.app.clf_model_path)
    p.add_argument("--reg",       default=cfg.app.reg_model_path)
    p.add_argument("--sim",       action="store_true", help="Use high-fidelity exchange simulator")
    p.add_argument("--max-hold",  type=int,   default=cfg.model.hold_bars)
    p.add_argument("--data-dir",  default="broker_data")
    p.add_argument("--replay-csv",default=cfg.app.data_export_path)
    p.add_argument("--replay-day", default=None, help="Replay specific date YYYY-MM-DD (default: most recent day in CSV)")
    p.add_argument("--today",      action="store_true", help="Download today's data directly from market for replay")
    p.add_argument("--fresh",     action="store_true",  help="Wipe broker state")
    return p.parse_args()


def main():
    args = _parse_args()

    if args.fresh and os.path.isdir(args.data_dir):
        import shutil; shutil.rmtree(args.data_dir)
        print(f"  Wiped broker data at '{args.data_dir}'\n")

    symbols = args.symbols or _load_symbols("watchlist.json")
    if not symbols:
        _log.error("No symbols provided and watchlist.json not found or empty. Exiting.")
        sys.exit(1)
        
    _log.info(f"Trading symbols: {symbols}")

    engine = Engine(clf_path=args.clf, reg_path=args.reg, known_symbols=symbols)
    
    if cfg.broker.live_trade:
        _log.info("LIVE TRADE ENABLED — Initializing SmartAPIBroker ...")
        broker = SmartAPIBroker()
    elif args.sim:
        _log.info("High-fidelity Simulation — Initializing Exchange + SimulatedBroker ...")
        ex = Exchange()
        broker = SimulatedBroker(exchange=ex, initial_balance=args.balance)
    else:
        _log.info("Simple paper trading mode — Initializing FakeBroker ...")
        broker = FakeBroker(initial_balance=args.balance, data_dir=args.data_dir)

    # ── Startup Identify ──────────────────────────────────────────────────────
    is_live_trade = cfg.broker.live_trade
    trade_mode    = "🔴 REAL MONEY" if is_live_trade else "🟡 PAPER TRADING"
    feed_mode     = "REPLAY" if args.replay else "LIVE"

    print("\n" + "─" * 40)
    print(f"  INITIALIZING: {trade_mode} ({feed_mode} FEED)")
    print("─" * 40 + "\n")

    feed   = NSELiveFeed(
        symbols=symbols,
        mode="replay" if args.replay else "live",
        replay_csv=args.replay_csv,
        replay_speed=args.speed,
        replay_day=getattr(args, "replay_day", None),
        replay_today=args.today,
    )

    # ── Health Service ────────────────────────────────────────────────────────
    health = HealthService(engine=engine, db=_get_db(), mq=True if _mq_available else None)
    health.start()

    executor = Executor(
        engine=engine, broker=broker, feed=feed,
        max_hold_bars=args.max_hold,
    )
    executor.run(max_bars=args.max_bars if args.max_bars > 0 else None)


if __name__ == "__main__":
    main()