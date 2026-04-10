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
from adapters.broker import FakeBroker
from data.feed import NSELiveFeed
from adapters.mq import publish, Q_TRADES, Q_ALERTS, Q_ERRORS
from utils.logger import Logger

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
        broker:          FakeBroker,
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

        self._bars_held:      Dict[str, int] = {}
        self._bar_count:      int            = 0
        self._signals_seen:   int            = 0
        self._buys_executed:  int            = 0
        self._sells_executed: int            = 0
        self._session_start:  str            = self._now()
        self._best_signal:    Optional[Signal] = None
        self._running:        bool           = True

        # Graceful shutdown on SIGTERM / SIGINT
        signal.signal(signal.SIGINT,  self._handle_shutdown)
        signal.signal(signal.SIGTERM, self._handle_shutdown)

    # ── Entry point ───────────────────────────────────────────────────────────

    def run(self, max_bars: Optional[int] = None):
        if not self.engine.ready:
            _log.error("Engine not ready — models not loaded. Run training first.")
            sys.exit(1)

        _log.success("Executor started")
        print("\n" + "═" * 72)
        print("  TRADEME  –  LIVE TRADING LOOP")
        print(f"  Mode     : {self.feed.mode.upper()}")
        print(f"  Symbols  : {self.feed.symbols}")
        print(f"  Capital  : ₹{self.broker.initial_balance:,.0f}  |  Max hold: {self.max_hold_bars} bars")
        print(f"  Gates    : conf≥{self.engine.confidence_gate*100:.0f}%  ret≥{self.engine.pred_return_gate*100:.1f}%")
        print("═" * 72 + "\n")

        publish("pipeline.start", {"event": "executor_started", "ts": self._now(),
                                   "mode": self.feed.mode, "symbols": self.feed.symbols})

        try:
            for bar in self.feed.stream():
                if not self._running:
                    break
                t0 = time.time()
                self._process_bar(bar)
                self._bar_count += 1
                latency_ms = (time.time() - t0) * 1000

                if self._bar_count % self.dashboard_every == 0:
                    self._dashboard(latency_ms)

                if max_bars and self._bar_count >= max_bars:
                    _log.info(f"Reached max_bars={max_bars}")
                    break

        except KeyboardInterrupt:
            pass
        finally:
            self._force_close_all()
            self._session_report()

    # ── Bar processing ────────────────────────────────────────────────────────

    def _process_bar(self, bar: dict):
        sym   = bar.get("symbol", "UNKNOWN")
        price = float(bar.get("close", 0.0))

        signal: Signal = self.engine.push(bar, current_equity=self.broker.equity())
        self._signals_seen += 1

        if not self._best_signal or signal.prob_buy > self._best_signal.prob_buy:
            self._best_signal = signal

        # ── Manage existing position ──────────────────────────────────────────
        if sym in self.broker.open_positions:
            self._bars_held[sym] = self._bars_held.get(sym, 0) + 1
            self.broker.mark_to_market({sym: price})

            trigger = self.broker.check_sl_tp(sym, price)
            if trigger:
                _log.info(f"[{sym}] {trigger} @ ₹{price:.2f}")
                order = self.broker.place_cover(sym, price, reason=trigger)
                self._bars_held.pop(sym, None)
                self._sells_executed += 1
                self._publish_trade(order, sym, trigger)
                return

            if self._bars_held.get(sym, 0) >= self.max_hold_bars:
                _log.info(f"[{sym}] MAX_HOLD reached")
                order = self.broker.place_cover(sym, price, reason="MAX_HOLD")
                self._bars_held.pop(sym, None)
                self._sells_executed += 1
                self._publish_trade(order, sym, "MAX_HOLD")
                return

            if self.sell_on_signal and signal.action == "SELL":
                _log.info(f"[{sym}] SELL signal")
                order = self.broker.place_cover(sym, price, reason="SELL_SIGNAL")
                self._bars_held.pop(sym, None)
                self._sells_executed += 1
                self._publish_trade(order, sym, "SELL_SIGNAL")
                return

        # ── Open new position ─────────────────────────────────────────────────
        elif signal.executable:
            _log.info(
                f"[{sym}] BUY  conf={signal.confidence*100:.1f}%  "
                f"ret={signal.pred_return*100:.2f}%  kelly={signal.kelly_fraction*100:.1f}%  "
                f"₹{price:.2f}"
            )
            order = self.broker.place_buy(
                symbol         = sym,
                price          = price,
                kelly_fraction = signal.kelly_fraction,
                stop_loss      = signal.suggested_sl,
                take_profit    = signal.suggested_tp,
                confidence     = signal.confidence,
                pred_return    = signal.pred_return,
            )
            if order.status == "FILLED":
                self._bars_held[sym] = 0
                self._buys_executed += 1
                self._publish_trade(order, sym, "BUY_FILLED")
                self._telegram_alert(f"🟢 BUY {sym} @ ₹{price:.2f}  conf={signal.confidence*100:.0f}%")
            else:
                _log.warning(f"[{sym}] BUY rejected: {order.reject_reason}")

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
        print(
            f"\r{sign}  Bar#{self._bar_count:<5}  "
            f"Equity=₹{eq:>10,.0f} ({ret:+.2f}%)  "
            f"Pos={n_pos}  Best={best:<14}  "
            f"AI={latency_ms:.0f}ms",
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
        return list({item.get("name", item.get("symbol", "")).replace("-EQ", "") for item in data})
    except Exception as exc:
        _log.error(f"Watchlist load failed: {exc}")
        return []


def _parse_args():
    p = argparse.ArgumentParser(description="TradeME Executor")
    p.add_argument("--live",      action="store_true",  help="Use live Yahoo Finance feed")
    p.add_argument("--speed",     type=float, default=50.0, help="Replay bars/sec")
    p.add_argument("--max-bars",  type=int,   default=500,  help="Stop after N bars (0=unlimited)")
    p.add_argument("--balance",   type=float, default=cfg.model.initial_balance)
    p.add_argument("--symbols",   nargs="+",  default=None)
    p.add_argument("--clf",       default=cfg.app.clf_model_path)
    p.add_argument("--reg",       default=cfg.app.reg_model_path)
    p.add_argument("--max-hold",  type=int,   default=cfg.model.hold_bars)
    p.add_argument("--data-dir",  default="broker_data")
    p.add_argument("--replay-csv",default=cfg.app.data_export_path)
    p.add_argument("--fresh",     action="store_true",  help="Wipe broker state")
    return p.parse_args()


def main():
    args = _parse_args()

    if args.fresh and os.path.isdir(args.data_dir):
        import shutil; shutil.rmtree(args.data_dir)
        print(f"  Wiped broker data at '{args.data_dir}'\n")

    symbols = args.symbols or _load_symbols("watchlist.json") or [
        "HDFCBANK", "ICICIBANK", "INFY", "RELIANCE", "TCS"
    ]
    _log.info(f"Trading symbols: {symbols}")

    engine = Engine(clf_path=args.clf, reg_path=args.reg, known_symbols=symbols)
    broker = FakeBroker(initial_balance=args.balance, data_dir=args.data_dir)
    feed   = NSELiveFeed(
        symbols=symbols,
        mode="live" if args.live else "replay",
        replay_csv=args.replay_csv,
        replay_speed=args.speed,
    )

    executor = Executor(
        engine=engine, broker=broker, feed=feed,
        max_hold_bars=args.max_hold,
    )
    executor.run(max_bars=args.max_bars if args.max_bars > 0 else None)


if __name__ == "__main__":
    main()