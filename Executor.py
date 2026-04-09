"""
Executor.py
===========
Live trading loop that connects:

    NSELiveFeed  →  Engine  →  Executor  →  FakeBroker

Responsibilities
----------------
  • Subscribes to the NSELiveFeed (live or replay)
  • Passes each incoming bar to the Engine to get a Signal
  • Decides whether to act on the Signal (BUY / COVER / HOLD)
  • Manages position lifecycle:
      - Opens BUY when Signal is executable and no position exists
      - Closes position on SELL signal or SL/TP breach
      - Enforces max hold bars (close if position held too long)
  • Delegates all order execution to FakeBroker
  • Prints a live dashboard after every bar
  • Saves a full session report at the end

Run modes
---------
  python Executor.py              # replay mode (fast, uses data_sheet.csv)
  python Executor.py --live       # live NSE feed via Yahoo Finance
  python Executor.py --speed 10   # replay at 10 bars/sec
"""

from __future__ import annotations

import argparse
from utils.logger import Logger
import os
import time
import json
from datetime import datetime, timezone
from typing import Dict, List, Optional

import pandas as pd

from model.engine      import Engine, Signal
from addepters.FakeBroker  import FakeBroker
from data.NSELiveFeed import NSELiveFeed

logger = Logger("Executor")


# ═══════════════════════════════════════════════════════════════════════════════
#  Executor
# ═══════════════════════════════════════════════════════════════════════════════

class Executor:
    """
    Central trading loop controller.

    Parameters
    ----------
    engine        : Engine – loaded inference engine.
    broker        : FakeBroker – paper-trading broker.
    feed          : NSELiveFeed – market data source.
    max_hold_bars : int – force-close a position after this many bars (default 5).
    sell_on_signal: bool – close position if Engine emits SELL signal (default True).
    dashboard_every: int – print dashboard every N bars (default 1).
    """

    def __init__(
        self,
        engine:          Engine,
        broker:          FakeBroker,
        feed:            NSELiveFeed,
        max_hold_bars:   int  = 5,
        sell_on_signal:  bool = True,
        dashboard_every: int  = 1,
    ):
        self.engine          = engine
        self.broker          = broker
        self.feed            = feed
        self.max_hold_bars   = max_hold_bars
        self.sell_on_signal  = sell_on_signal
        self.dashboard_every = dashboard_every

        # bar counter per symbol (for max-hold tracking)
        self._bars_held:     Dict[str, int] = {}
        self._bar_count:     int            = 0
        self._session_start: str            = self._now()
        self._signals_seen:  int            = 0
        self._buys_executed: int            = 0
        self._sells_executed:int            = 0
        
        # Dashboard tracking
        self._best_signal: Optional[Signal] = None
        self._last_network_ms: float        = 0.0

    # ── Public entry point ────────────────────────────────────────────────────

    def run(self, max_bars: Optional[int] = None):
        """
        Start the main event loop.

        Parameters
        ----------
        max_bars : int or None
            Stop after this many bars (useful for replay tests).
            None = run forever (live mode).
        """
        logger.info(
            f"Executor started  mode={self.feed.mode}  "
            f"max_bars={max_bars or 'unlimited'}"
        )
        print("\n" + "═" * 70)
        print("  EXECUTOR  –  LIVE TRADING LOOP STARTED")
        print(f"  Mode      : {self.feed.mode.upper()}")
        print(f"  Symbols   : {self.feed.symbols}")
        print(f"  Capital   : ₹{self.broker.initial_balance:,.2f}  (Resumed Equity: ₹{self.broker.equity():,.2f})")
        print(f"  Max hold  : {self.max_hold_bars} bars")
        print("═" * 70 + "\n")

        try:
            for bar in self.feed.stream():
                t_start = time.time()
                self._process_bar(bar)
                self._bar_count += 1
                
                # Latency tracking
                latency_ai = (time.time() - t_start) * 1000  # ms

                if self._bar_count % self.dashboard_every == 0:
                    self._print_dashboard(latency_ai)

                if max_bars and self._bar_count >= max_bars:
                    logger.info(f"Reached max_bars={max_bars}, stopping.")
                    break

        except KeyboardInterrupt:
            logger.info("Executor stopped by user (Ctrl-C).")

        finally:
            self._force_close_all()
            self._print_session_report()

    # ── Bar processing ────────────────────────────────────────────────────────

    def _process_bar(self, bar: dict):
        """
        Handle one incoming market bar:
          1. Get Engine signal
          2. Check SL / TP / max-hold on existing position
          3. Execute BUY if all gates pass
        """
        sym   = bar.get("symbol", "UNKNOWN")
        price = float(bar.get("close", 0.0))

        # ── Step 1: Engine signal ──────────────────────────────────────────────
        signal: Signal = self.engine.push(bar)
        self._signals_seen += 1

        # Dashboard: track best BUY probability (transparency for user)
        if not self._best_signal or signal.prob_buy > self._best_signal.prob_buy:
            self._best_signal = signal

        # ── Step 2: Manage existing position ──────────────────────────────────
        if sym in self.broker.open_positions:
            self._bars_held[sym] = self._bars_held.get(sym, 0) + 1

            # Mark to market
            self.broker.mark_to_market({sym: price})

            # Check SL / TP
            trigger = self.broker.check_sl_tp(sym, price)
            if trigger:
                logger.info(f"  [{sym}] {trigger} triggered at ₹{price:.2f}")
                self.broker.place_cover(sym, price, reason=trigger)
                self._bars_held.pop(sym, None)
                self._sells_executed += 1
                return

            # Check max hold bars
            if self._bars_held.get(sym, 0) >= self.max_hold_bars:
                logger.info(
                    f"  [{sym}] Max hold ({self.max_hold_bars} bars) reached — closing"
                )
                self.broker.place_cover(sym, price, reason="MAX_HOLD")
                self._bars_held.pop(sym, None)
                self._sells_executed += 1
                return

            # Check sell signal
            if self.sell_on_signal and signal.action == "SELL":
                logger.info(f"  [{sym}] SELL signal — closing position")
                self.broker.place_cover(sym, price, reason="SELL_SIGNAL")
                self._bars_held.pop(sym, None)
                self._sells_executed += 1
                return

        # ── Step 3: Open new BUY position ─────────────────────────────────────
        elif signal.executable:
            logger.info(
                f"  [{sym}] BUY signal  conf={signal.confidence*100:.1f}%  "
                f"pred_ret={signal.pred_return*100:.2f}%  "
                f"kelly={signal.kelly_fraction*100:.1f}%  "
                f"close=₹{price:.2f}"
            )
            order = self.broker.place_buy(
                symbol        = sym,
                price         = price,
                kelly_fraction= signal.kelly_fraction,
                stop_loss     = signal.suggested_sl,
                take_profit   = signal.suggested_tp,
                confidence    = signal.confidence,
                pred_return   = signal.pred_return,
            )
            if order.status == "FILLED":
                self._bars_held[sym] = 0
                self._buys_executed += 1
            else:
                logger.warning(f"  [{sym}] BUY rejected: {order.reject_reason}")

    # ── Dashboard ─────────────────────────────────────────────────────────────

    def _print_dashboard(self, latency_ms: float = 0.0):
        """Compact live dashboard printed to console after each bar."""
        eq  = self.broker.equity()
        ret = self.broker.total_return_pct()
        pnl = self.broker.total_pnl()
        n_pos = len(self.broker.open_positions)

        sign = "🟢" if ret >= 0 else "🔴"
        
        # Best opportunity info (BUY centric)
        best_str = "Wait"
        if self._best_signal:
            b = self._best_signal
            best_str = f"{b.symbol}(Buy:{b.prob_buy*100:.0f}%)"

        print(
            f"\r{sign}  Bar#{self._bar_count:<5}  "
            f"Equity=₹{eq:>10,.2f} ({ret:+.2f}%)  "
            f"Pos={n_pos}  "
            f"Best:{best_str:<12}  "
            f"AI:{latency_ms:>2.0f}ms",
            end="", flush=True
        )

    def _print_session_report(self):
        """Full session summary printed at the end of a run."""
        print("\n\n" + "═" * 70)
        print("  EXECUTOR  –  SESSION REPORT")
        print("═" * 70)
        print(f"  Session started   : {self._session_start}")
        print(f"  Session ended     : {self._now()}")
        print(f"  Total bars seen   : {self._bar_count}")
        print(f"  Signals generated : {self._signals_seen}")
        print(f"  BUY orders sent   : {self._buys_executed}")
        print(f"  SELL/COVER orders : {self._sells_executed}")
        print()
        self.broker.print_portfolio()
        self.broker.print_trade_report()

    def _force_close_all(self):
        """Close all open positions at last known price before shutdown."""
        if not self.broker.open_positions:
            return
        logger.info("Force-closing all open positions before shutdown …")
        for sym in list(self.broker.open_positions.keys()):
            pos   = self.broker.open_positions[sym]
            price = pos.current_price or pos.entry_price
            self.broker.place_cover(sym, price, reason="SESSION_END")

    # ── Utility ───────────────────────────────────────────────────────────────
    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()


# ═══════════════════════════════════════════════════════════════════════════════
#  CLI entry point
# ═══════════════════════════════════════════════════════════════════════════════


# Directory of THIS file — used to anchor default relative paths
_EXECUTOR_DIR = os.path.dirname(os.path.abspath(__file__))


def _here(*parts: str) -> str:
    """Build a path relative to Executor.py's directory."""
    return os.path.join(_EXECUTOR_DIR, *parts)


def _load_watchlist_symbols(path: str) -> List[str]:
    """Load symbols from watchlist.json and return the 'name' field for each."""
    if not os.path.exists(path):
        return []
    try:
        with open(path) as f:
            data = json.load(f)
            # Use 'name' if available, otherwise 'symbol'
            symbols = [item.get("name", item.get("symbol")).replace("-EQ", "") for item in data]
            return list(set(symbols)) # Unique list
    except Exception as exc:
        logger.error(f"Failed to load watchlist: {exc}")
        return []


def _parse_args():
    p = argparse.ArgumentParser(
        description="LightGBM Trading Executor",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--live",
                   action="store_true",
                   help="Use live Yahoo Finance feed (default: replay mode)")
    p.add_argument("--speed",
                   type=float, default=50.0,
                   help="Replay speed in bars/sec")
    p.add_argument("--max-bars",
                   type=int, default=500,
                   help="Stop after N bars (0 = unlimited)")
    p.add_argument("--balance",
                   type=float, default=100_000.0,
                   help="Starting balance in Rs")
    p.add_argument("--symbols",
                   nargs="+",
                   default=None,
                   help="NSE symbols to trade (default: loads from watchlist.json if available)")
    p.add_argument("--clf",
                   default=_here("lgbm_highprofit_clf.txt"),
                   help="Classifier model file (absolute or relative to Executor.py)")
    p.add_argument("--reg",
                   default=_here("lgbm_highprofit_reg.txt"),
                   help="Regressor model file (absolute or relative to Executor.py)")
    p.add_argument("--max-hold",
                   type=int, default=5,
                   help="Max bars to hold a position before force-close")
    p.add_argument("--data-dir",
                   default=_here("broker_data"),
                   help="Directory for broker portfolio/log files")
    p.add_argument("--replay-csv",
                   default=_here("exports", "data_sheet.csv"),
                   help=(
                       "Path to the pre-computed CSV for replay mode. "
                       "Absolute path recommended. "
                       "Default: exports/data_sheet.csv next to Executor.py"
                   ))
    p.add_argument("--fresh",
                   action="store_true",
                   help="Wipe existing broker data and start fresh")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()

    # ── Optional: wipe broker state for a clean run ───────────────────────────
    if args.fresh and os.path.isdir(args.data_dir):
        import shutil
        shutil.rmtree(args.data_dir)
        print(f"  Wiped broker data at '{args.data_dir}' for a fresh start.\n")

    # ── Initialise components ─────────────────────────────────────────────────
    # 1. Resolve symbols (CLI arg or watchlist.json)
    trading_symbols = args.symbols
    if not trading_symbols:
        watchlist_path = _here("watchlist.json")
        trading_symbols = _load_watchlist_symbols(watchlist_path)
        if trading_symbols:
            print(f"  Loaded {len(trading_symbols)} symbols from watchlist.json: {trading_symbols}")
        else:
            trading_symbols = ["HDFCBANK", "ICICIBANK", "INFY", "RELIANCE", "TCS"]
            print(f"  Watchlist not found. Using defaults: {trading_symbols}")

    print("  Loading Engine …")
    engine = Engine(
        clf_path = args.clf,
        reg_path = args.reg,
        known_symbols = trading_symbols
    )

    print("  Initialising FakeBroker …")
    broker = FakeBroker(
        initial_balance = args.balance,
        data_dir        = args.data_dir,
    )

    print(f"  Starting NSELiveFeed ({('LIVE' if args.live else 'REPLAY')}) …")
    feed = NSELiveFeed(
        symbols      = trading_symbols,
        mode         = "live" if args.live else "replay",
        replay_csv   = args.replay_csv,
        replay_speed = args.speed,
    )

    max_bars = args.max_bars if args.max_bars > 0 else None

    # ── Start the executor ────────────────────────────────────────────────────
    executor = Executor(
        engine          = engine,
        broker          = broker,
        feed            = feed,
        max_hold_bars   = args.max_hold,
        sell_on_signal  = True,
        dashboard_every = 1,
    )

    executor.run(max_bars=max_bars)