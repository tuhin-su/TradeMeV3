"""
FakeBroker.py
=============
Paper-trading broker that behaves exactly like a real broker.

Capabilities
------------
  • Maintains a live portfolio: cash balance, open positions, realised P&L
  • Accepts BUY / SELL / COVER orders from the Executor
  • Simulates slippage and brokerage on every fill
  • Enforces risk rules: max positions, max position size, margin check
  • Tracks stop-loss and take-profit for every open position
  • Generates detailed trade records, account statements, and P&L reports
  • Persists all data to JSON files so state survives restarts
  • Thread-safe: can be called from a multi-symbol live loop

Portfolio state
---------------
  cash          – free cash available for new trades
  equity        – cash + market value of all open positions
  used_margin   – capital locked in open positions (entry value)
  open_positions – {symbol: Position}
  trade_log     – list of every completed trade (filled OrderRecord)
  order_history – list of every order ever placed (all statuses)

Order lifecycle
---------------
  PENDING → FILLED   (immediate fill at close price + slippage)
           → REJECTED (margin / risk rule violation)

Data files (in BROKER_DATA_DIR)
--------------------------------
  portfolio.json   – live portfolio snapshot (reloaded on restart)
  trade_log.json   – all completed trades
  order_log.json   – all orders (pending + filled + rejected)
  statement.json   – daily account statement snapshots
"""

from __future__ import annotations

import json
from utils.logger import Logger
from config import cfg
import os
import threading
import uuid
import time
import random
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Dict, List, Optional
from abc import ABC, abstractmethod

logger = Logger("Broker")


# ═══════════════════════════════════════════════════════════════════════════════
#  Broker Interface
# ═══════════════════════════════════════════════════════════════════════════════

class Broker(ABC):
    """
    Standard interface for both paper-trading and live-trading brokers.
    """
    @abstractmethod
    def place_buy(self, symbol: str, price: float, kelly_fraction: float, 
                  stop_loss: float, take_profit: float, 
                  confidence: float = 0.0, pred_return: float = 0.0) -> OrderRecord:
        pass

    @abstractmethod
    def place_cover(self, symbol: str, price: float, reason: str = "SIGNAL") -> OrderRecord:
        pass

    @abstractmethod
    def equity(self) -> float:
        pass

    @property
    @abstractmethod
    def open_positions(self) -> Dict[str, Position]:
        pass

    @property
    @abstractmethod
    def cash(self) -> float:
        pass

    @abstractmethod
    def mark_to_market(self, prices: Dict[str, float]):
        pass

    @abstractmethod
    def print_portfolio(self):
        pass

    @abstractmethod
    def print_trade_report(self):
        pass

    @property
    @abstractmethod
    def initial_balance(self) -> float:
        pass

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()

    @staticmethod
    def _new_id() -> str:
        return "ORD-" + uuid.uuid4().hex[:8].upper()


# ═══════════════════════════════════════════════════════════════════════════════
#  Data models
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class Position:
    """A single open position held in the portfolio."""
    symbol:       str
    qty:          float          # number of shares / units
    entry_price:  float          # average fill price
    entry_time:   str            # ISO datetime
    stop_loss:    float          # absolute SL price
    take_profit:  float          # absolute TP price
    entry_value:  float          # qty × entry_price  (locked capital)
    brokerage_in: float          # brokerage paid on entry

    # Updated mark-to-market on each tick
    current_price: float = 0.0
    unrealised_pnl: float = 0.0
    unrealised_pct: float = 0.0

    # Live broker metadata
    broker_token:  str = ""
    broker_symbol: str = ""

    def mark(self, price: float):
        """Update current price and unrealised P&L."""
        self.current_price   = price
        self.unrealised_pnl  = self.qty * (price - self.entry_price)
        self.unrealised_pct  = (price - self.entry_price) / self.entry_price

    def market_value(self) -> float:
        return self.qty * self.current_price

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class OrderRecord:
    """Immutable record of every order placed."""
    order_id:    str
    symbol:      str
    side:        str             # "BUY" | "SELL" | "COVER"
    qty:         float
    order_price: float           # requested price (close price from signal)
    status:      str             # "PENDING" | "FILLED" | "REJECTED"
    placed_at:   str             # ISO datetime

    # Filled fields (set on fill)
    fill_price:  float  = 0.0
    fill_time:   str    = ""
    slippage:    float  = 0.0
    brokerage:   float  = 0.0
    pnl:         float  = 0.0   # realised P&L (for COVER / SELL)
    reject_reason: str  = ""
    kelly_fraction: float = 0.0
    confidence:  float  = 0.0
    pred_return: float  = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class AccountStatement:
    """Daily / per-event account snapshot."""
    timestamp:      str
    event:          str          # "TRADE" | "MTM" | "DAILY_CLOSE"
    cash:           float
    equity:         float
    used_margin:    float
    open_pnl:       float
    realised_pnl:   float
    n_positions:    int
    day_pnl:        float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


# ═══════════════════════════════════════════════════════════════════════════════
#  FakeBroker
# ═══════════════════════════════════════════════════════════════════════════════

class FakeBroker(Broker):
    """
    Paper-trading broker with full portfolio management.

    Parameters
    ----------
    initial_balance : float
        Starting cash (e.g. 100_000.0).
    slippage_pct : float
        One-way slippage applied to every fill (e.g. 0.0003 = 0.03%).
    brokerage_pct : float
        One-way brokerage applied to every fill (e.g. 0.0002 = 0.02%).
    max_positions : int
        Maximum simultaneous open positions.
    data_dir : str
        Directory to persist portfolio and log files.
    """

    SLIPPAGE_PCT   = cfg.model.slippage
    BROKERAGE_PCT  = cfg.model.brokerage
    MAX_POSITIONS  = cfg.model.max_positions
    DATA_DIR       = "broker_data"

    TICK_SIZE      = cfg.model.tick_size
    LATENCY_SIM    = cfg.model.latency_sim
    LATENCY_MIN    = cfg.model.latency_min_ms
    LATENCY_MAX    = cfg.model.latency_max_ms

    def __init__(
        self,
        initial_balance: float = 100_000.0,
        slippage_pct:    float  = SLIPPAGE_PCT,
        brokerage_pct:   float  = BROKERAGE_PCT,
        max_positions:   int    = MAX_POSITIONS,
        data_dir:        str    = DATA_DIR,
    ):
        self._initial_balance = initial_balance
        self.slippage_pct    = slippage_pct
        self.brokerage_pct   = brokerage_pct
        self.max_positions   = max_positions
        self.data_dir        = data_dir

        # ── Thread safety ─────────────────────────────────────────────────────
        self._lock = threading.Lock()

        # ── Live portfolio state ──────────────────────────────────────────────
        self._cash:          float               = initial_balance
        self.realised_pnl:  float               = 0.0
        self._open_positions: Dict[str, Position] = {}
        self.trade_log:     List[OrderRecord]   = []
        self.order_history: List[OrderRecord]   = []
        self.statements:    List[AccountStatement] = []

        # ── Day tracking ──────────────────────────────────────────────────────
        self._day_start_equity: float = initial_balance
        self._today:            str   = Broker._now()[:10]

        # ── Background Saver ─────────────────────────────────────────────────
        self._save_executor = ThreadPoolExecutor(max_workers=1)
        self._save_pending  = False

        # ── Persist / restore ─────────────────────────────────────────────────
        os.makedirs(data_dir, exist_ok=True)
        self._restore()

        logger.info(
            f"FakeBroker ready (Fast Executor) — balance: \u20b9{self._cash:,.2f}  "
            f"positions: {len(self._open_positions)}  "
            f"data_dir: '{data_dir}'"
        )

    # ═══════════════════════════════════════════════════════════════════════════
    #  Public Order API
    # ═══════════════════════════════════════════════════════════════════════════

    def place_buy(
        self,
        symbol:        str,
        price:         float,
        kelly_fraction: float,
        stop_loss:     float,
        take_profit:   float,
        confidence:    float = 0.0,
        pred_return:   float = 0.0,
    ) -> OrderRecord:
        """
        Open a new long position.

        Parameters
        ----------
        symbol        : Ticker string.
        price         : Current close price (fill reference).
        kelly_fraction: Position size as fraction of current equity.
        stop_loss     : Absolute SL price.
        take_profit   : Absolute TP price.
        confidence    : Model confidence (stored for reference).
        pred_return   : Model predicted return (stored for reference).

        Returns
        -------
        OrderRecord with status FILLED or REJECTED.
        """
        with self._lock:
            order = OrderRecord(
                order_id    = Broker._new_id(),
                symbol      = symbol,
                side        = "BUY",
                qty         = 0.0,
                order_price = price,
                status      = "PENDING",
                placed_at   = Broker._now(),
                kelly_fraction = kelly_fraction,
                confidence  = confidence,
                pred_return = pred_return,
            )
            self.order_history.append(order)

            # ── Reality Guard: Simulate order transmission latency ────────────
            self._simulate_latency()

            # ── Risk checks ───────────────────────────────────────────────────
            reject = self._check_buy_risk(symbol, price, kelly_fraction)
            if reject:
                order.status        = "REJECTED"
                order.reject_reason = reject
                logger.warning(f"ORDER REJECTED [{symbol}] {reject}")
                self._save()
                return order

            # ── Reality Guard: Simulate processing drift ──────────────────────
            # Price might move slightly while the broker processes the request
            sim_drift = 1 + random.gauss(0, 0.0001)
            raw_price = price * sim_drift

            # ── Compute fill ──────────────────────────────────────────────────
            equity       = self.equity()
            position_val = equity * kelly_fraction
            fill_price   = self._round_to_tick(raw_price * (1 + self.slippage_pct))
            brokerage    = position_val * self.brokerage_pct
            qty          = int(position_val / fill_price) # FORCE INTEGER QTY

            if qty <= 0:
                order.status = "REJECTED"
                order.reject_reason = "Qty rounded to zero (position too small)"
                logger.warning(f"ORDER REJECTED [{symbol}] {order.reject_reason}")
                return order

            # Recalculate value after integer rounding
            final_value = qty * fill_price

            # Deduct cash
            total_cost        = final_value + brokerage
            if total_cost > self._cash:
                order.status = "REJECTED"
                order.reject_reason = f"Insufficient cash after qty rounding (needed \u20b9{total_cost:,.2f})"
                return order

            self._cash        -= total_cost

            # Open position
            pos = Position(
                symbol       = symbol,
                qty          = float(qty),
                entry_price  = fill_price,
                entry_time   = Broker._now(),
                stop_loss    = self._round_to_tick(stop_loss),
                take_profit  = self._round_to_tick(take_profit),
                entry_value  = final_value,
                brokerage_in = brokerage,
                current_price= fill_price,
            )
            self._open_positions[symbol] = pos

            # Finalise order record
            order.status     = "FILLED"
            order.qty        = float(qty)
            order.fill_price = fill_price
            order.fill_time  = Broker._now()
            order.slippage   = price * self.slippage_pct * qty
            order.brokerage  = brokerage

            # ── Reality Guard: Simulate response latency ──────────────────────
            self._simulate_latency()

            logger.info(
                f"BUY FILLED  {symbol:<12}  qty={qty}  "
                f"fill=\u20b9{fill_price:.2f}  value=\u20b9{final_value:,.2f}  "
                f"brok=\u20b9{brokerage:.2f}  cash_left=\u20b9{self._cash:,.2f}"
            )

            self._snapshot("TRADE")
            self._save()
            return order

    def place_cover(
        self,
        symbol: str,
        price:  float,
        reason: str = "SIGNAL",
    ) -> OrderRecord:
        """
        Close an open long position (cover / sell).

        Parameters
        ----------
        symbol : Ticker to close.
        price  : Current close price (fill reference).
        reason : Why we're closing — "SIGNAL" | "SL_HIT" | "TP_HIT" | "FORCED"
        """
        with self._lock:
            order = OrderRecord(
                order_id    = Broker._new_id(),
                symbol      = symbol,
                side        = "COVER",
                qty         = 0.0,
                order_price = price,
                status      = "PENDING",
                placed_at   = Broker._now(),
            )
            self.order_history.append(order)

            # ── Reality Guard: Simulate latency ───────────────────────────────
            self._simulate_latency()

            if symbol not in self._open_positions:
                order.status        = "REJECTED"
                order.reject_reason = f"No open position for {symbol}"
                logger.warning(f"COVER REJECTED: no position for {symbol}")
                self._save()
                return order

            pos        = self._open_positions.pop(symbol)

            # ── Reality Guard: Simulate drift during exit ─────────────────────
            sim_drift = 1 + random.gauss(0, 0.0001)
            raw_price = price * sim_drift

            fill_price = self._round_to_tick(raw_price * (1 - self.slippage_pct))
            brokerage  = pos.entry_value * self.brokerage_pct
            gross_pnl  = pos.qty * (fill_price - pos.entry_price)
            net_pnl    = gross_pnl - brokerage - pos.brokerage_in
            proceeds   = pos.qty * fill_price - brokerage

            self._cash         += proceeds
            self.realised_pnl += net_pnl

            order.status     = "FILLED"
            order.qty        = pos.qty
            order.fill_price = fill_price
            order.fill_time  = Broker._now()
            order.slippage   = price * self.slippage_pct * pos.qty
            order.brokerage  = brokerage
            order.pnl        = net_pnl

            self.trade_log.append(order)

            # ── Reality Guard: Simulate response latency ──────────────────────
            self._simulate_latency()

            pnl_sign = "\U0001f7e2" if net_pnl >= 0 else "\U0001f534"
            logger.info(
                f"COVER FILLED {symbol:<12}  qty={pos.qty}  "
                f"fill=\u20b9{fill_price:.2f}  net_pnl={pnl_sign}\u20b9{net_pnl:+,.2f}  "
                f"reason={reason}  cash=\u20b9{self._cash:,.2f}"
            )

            self._snapshot("TRADE")
            self._save()
            return order

    def check_sl_tp(self, symbol: str, current_price: float) -> Optional[str]:
        """
        Check whether a position has hit its SL or TP.
        Returns "SL_HIT" | "TP_HIT" | None.
        Does NOT close the position – call place_cover() after.
        """
        if symbol not in self._open_positions:
            return None
        pos = self._open_positions[symbol]
        pos.mark(current_price)
        if current_price <= pos.stop_loss:
            return "SL_HIT"
        if current_price >= pos.take_profit:
            return "TP_HIT"
        return None

    def mark_to_market(self, prices: dict[str, float]):
        """
        Update all open positions with current prices.

        Parameters
        ----------
        prices : {symbol: current_price}
        """
        with self._lock:
            for sym, price in prices.items():
                if sym in self._open_positions:
                    self._open_positions[sym].mark(price)

    # ═══════════════════════════════════════════════════════════════════════════
    #  Portfolio metrics
    # ═══════════════════════════════════════════════════════════════════════════

    def equity(self) -> float:
        """Total account value = cash + market value of all open positions."""
        return self._cash + sum(
            p.market_value() for p in self._open_positions.values()
        )

    def used_margin(self) -> float:
        """Capital locked in open positions."""
        return sum(p.entry_value for p in self._open_positions.values())

    def open_pnl(self) -> float:
        """Unrealised P&L across all open positions."""
        return sum(p.unrealised_pnl for p in self._open_positions.values())

    def total_pnl(self) -> float:
        return self.realised_pnl + self.open_pnl()

    def total_return_pct(self) -> float:
        return (self.equity() - self.initial_balance) / self.initial_balance * 100

    def portfolio_summary(self) -> dict:
        eq = self.equity()
        return {
            "initial_balance":  self.initial_balance,
            "cash":             round(self.cash, 2),
            "equity":           round(eq, 2),
            "used_margin":      round(self.used_margin(), 2),
            "open_pnl":         round(self.open_pnl(), 2),
            "realised_pnl":     round(self.realised_pnl, 2),
            "total_pnl":        round(self.total_pnl(), 2),
            "total_return_pct": round(self.total_return_pct(), 4),
            "n_open_positions": len(self._open_positions),
            "n_trades":         len(self.trade_log),
            "n_orders":         len(self.order_history),
            "open_positions":   {
                sym: {
                    "qty":           round(p.qty, 4),
                    "entry_price":   round(p.entry_price, 2),
                    "current_price": round(p.current_price, 2),
                    "unrealised_pnl": round(p.unrealised_pnl, 2),
                    "unrealised_pct": round(p.unrealised_pct * 100, 2),
                    "stop_loss":     round(p.stop_loss, 2),
                    "take_profit":   round(p.take_profit, 2),
                    "entry_time":    p.entry_time,
                }
                for sym, p in self._open_positions.items()
            },
        }

    def trade_report(self) -> dict:
        """Summarise all completed trades."""
        if not self.trade_log:
            return {"message": "No completed trades yet."}

        pnls    = [t.pnl for t in self.trade_log]
        wins    = [p for p in pnls if p > 0]
        losses  = [p for p in pnls if p <= 0]
        gp      = sum(wins)
        gl      = abs(sum(losses))

        return {
            "total_trades":    len(self.trade_log),
            "winning_trades":  len(wins),
            "losing_trades":   len(losses),
            "win_rate_pct":    round(len(wins) / len(pnls) * 100, 2),
            "gross_profit":    round(gp, 2),
            "gross_loss":      round(gl, 2),
            "net_pnl":         round(self.realised_pnl, 2),
            "profit_factor":   round(gp / gl, 4) if gl > 0 else float("inf"),
            "avg_win":         round(sum(wins)   / len(wins),   2) if wins   else 0,
            "avg_loss":        round(sum(losses) / len(losses), 2) if losses else 0,
            "best_trade":      round(max(pnls), 2),
            "worst_trade":     round(min(pnls), 2),
            "trades": [t.to_dict() for t in self.trade_log[-20:]],   # last 20
        }

    def print_portfolio(self):
        """Pretty-print current portfolio state to console."""
        s  = self.portfolio_summary()
        eq = s["equity"]

        print("\n" + "\u2550" * 62)
        print("  FAKE BROKER  \u2013  PORTFOLIO SNAPSHOT")
        print("\u2550" * 62)
        print(f"  Initial Balance  : \u20b9{s['initial_balance']:>12,.2f}")
        print(f"  Cash Available   : \u20b9{s['cash']:>12,.2f}")
        print(f"  Open Positions   : \u20b9{s['used_margin']:>12,.2f}")
        print(f"  Total Equity     : \u20b9{eq:>12,.2f}  ({s['total_return_pct']:+.2f}%)")
        print(f"  Unrealised P&L   : \u20b9{s['open_pnl']:>+12,.2f}")
        print(f"  Realised P&L     : \u20b9{s['realised_pnl']:>+12,.2f}")
        print(f"  Total P&L        : \u20b9{s['total_pnl']:>+12,.2f}")
        print("\u2500" * 62)
        if s["open_positions"]:
            print(f"  {'Symbol':<12} {'Qty':>8} {'Entry':>8} {'LTP':>8} "
                  f"{'Unreal P&L':>12} {'SL':>8} {'TP':>8}")
            print("  " + "-" * 60)
            for sym, p in s["open_positions"].items():
                sign = "+" if p["unrealised_pnl"] >= 0 else ""
                print(f"  {sym:<12} {p['qty']:>8.2f} {p['entry_price']:>8.2f} "
                      f"{p['current_price']:>8.2f} "
                      f"{sign}{p['unrealised_pnl']:>11,.2f} "
                      f"{p['stop_loss']:>8.2f} {p['take_profit']:>8.2f}")
        else:
            print("  No open positions.")
        print("\u2500" * 62)
        print(f"  Completed trades : {s['n_trades']}   "
              f"Orders placed : {s['n_orders']}")
        print("\u2550" * 62)

    def print_trade_report(self):
        """Pretty-print trade performance report."""
        r = self.trade_report()
        if "message" in r:
            print(f"\n  {r['message']}")
            return

        print("\n" + "\u2550" * 62)
        print("  FAKE BROKER  \u2013  TRADE PERFORMANCE REPORT")
        print("\u2550" * 62)
        print(f"  Total Trades     : {r['total_trades']}")
        print(f"  Winning Trades   : {r['winning_trades']} "
              f"({r['win_rate_pct']:.1f}% win rate)")
        print(f"  Losing Trades    : {r['losing_trades']}")
        print(f"  Gross Profit     : \u20b9{r['gross_profit']:>10,.2f}")
        print(f"  Gross Loss       : \u20b9{r['gross_loss']:>10,.2f}")
        print(f"  Net Realised P&L : \u20b9{r['net_pnl']:>+10,.2f}")
        print(f"  Profit Factor    : {r['profit_factor']:.4f}")
        print(f"  Avg Win          : \u20b9{r['avg_win']:>10,.2f}")
        print(f"  Avg Loss         : \u20b9{r['avg_loss']:>10,.2f}")
        print(f"  Best Trade       : \u20b9{r['best_trade']:>+10,.2f}")
        print(f"  Worst Trade      : \u20b9{r['worst_trade']:>+10,.2f}")
        print("\u2500" * 62)
        if r["trades"]:
            print(f"  {'Symbol':<12} {'Side':<6} {'Qty':>8} {'Fill':>8} "
                  f"{'P&L':>10} {'Time'}")
            print("  " + "-" * 60)
            for t in r["trades"]:
                sign = "+" if t["pnl"] >= 0 else ""
                print(f"  {t['symbol']:<12} {t['side']:<6} {t['qty']:>8.2f} "
                      f"{t['fill_price']:>8.2f} "
                      f"{sign}{t['pnl']:>9,.2f}  {t['fill_time'][:19]}")
        print("\u2550" * 62)

    # ═══════════════════════════════════════════════════════════════════════════
    #  Persistence
    # ═══════════════════════════════════════════════════════════════════════════

    def _save(self):
        """Schedule a background save if not already pending."""
        if not self._save_pending:
            self._save_pending = True
            self._save_executor.submit(self._do_save)

    def _do_save(self):
        """Actual disk I/O performed in a background thread."""
        try:
            with self._lock:
                port = {
                    "initial_balance": self.initial_balance,
                    "cash":            self.cash,
                    "realised_pnl":    self.realised_pnl,
                    "day_start_equity": self._day_start_equity,
                    "today":           self._today,
                    "open_positions":  {
                        sym: p.to_dict()
                        for sym, p in self._open_positions.items()
                    },
                }
                trade_log = [t.to_dict() for t in self.trade_log]
                order_history = [o.to_dict() for o in self.order_history]
                statements = [s.to_dict() for s in self.statements]

            # Write outside the lock as much as possible, though the data is now copied
            self._write_json("portfolio.json", port)
            self._write_json("trade_log.json", trade_log)
            self._write_json("order_log.json", order_history)
            self._write_json("statement.json", statements)
        except PermissionError as exc:
            logger.error(
                f"FATAL: Permission denied writing to '{self.data_dir}'. "
                f"Run: 'sudo chmod -R 777 {self.data_dir}' on host. | {exc}"
            )
        except Exception as exc:
            logger.error(f"Background save failed: {exc}")
        finally:
            self._save_pending = False

    def _restore(self):
        """Reload broker state from JSON files if they exist."""
        port_path = os.path.join(self.data_dir, "portfolio.json")
        if not os.path.exists(port_path):
            return
        try:
            port             = self._read_json("portfolio.json")
            self.initial_balance = port.get("initial_balance", self.initial_balance)
            self.cash           = port.get("cash", self.initial_balance)
            self.realised_pnl   = port.get("realised_pnl", 0.0)
            self._day_start_equity = port.get("day_start_equity", self.initial_balance)
            self._today         = port.get("today", self._today)

            for sym, pd_ in port.get("open_positions", {}).items():
                self._open_positions[sym] = Position(**pd_)

            trades = self._read_json("trade_log.json") or []
            self.trade_log = [OrderRecord(**t) for t in trades]

            orders = self._read_json("order_log.json") or []
            self.order_history = [OrderRecord(**o) for o in orders]

            stmts = self._read_json("statement.json") or []
            self.statements = [AccountStatement(**s) for s in stmts]

            logger.success(
                f"[RESUMED] State restored \u2014 balance: \u20b9{self.cash:,.2f}  "
                f"equity: \u20b9{self.equity():,.2f}  "
                f"trades: {len(self.trade_log)}"
            )
        except Exception as exc:
            logger.error(f"Restore failed (starting fresh): {exc}")

    @property
    def open_positions(self) -> Dict[str, Position]:
        return self._open_positions

    @property
    def cash(self) -> float:
        return self._cash

    @cash.setter
    def cash(self, value: float):
        self._cash = value


    @property
    def initial_balance(self) -> float:
        return self._initial_balance

    @initial_balance.setter
    def initial_balance(self, value: float):
        self._initial_balance = value


    def _snapshot(self, event: str):
        eq  = self.equity()
        day = self._now()[:10]

        if day != self._today:
            self._day_start_equity = eq
            self._today = day

        stmt = AccountStatement(
            timestamp    = Broker._now(),
            event        = event,
            cash         = self._cash,
            equity       = eq,
            used_margin  = self.used_margin(),
            open_pnl     = self.open_pnl(),
            realised_pnl = self.realised_pnl,
            n_positions  = len(self._open_positions),
            day_pnl      = eq - self._day_start_equity,
        )
        self.statements.append(stmt)

    def _write_json(self, filename: str, data):
        path = os.path.join(self.data_dir, filename)
        with open(path, "w") as f:
            json.dump(data, f, indent=2, default=str)

    def _read_json(self, filename: str):
        path = os.path.join(self.data_dir, filename)
        if not os.path.exists(path):
            return None
        with open(path) as f:
            return json.load(f)

    def _check_buy_risk(
        self, symbol: str, price: float, kelly_fraction: float
    ) -> Optional[str]:
        """Return rejection reason string, or None if all checks pass."""
        if symbol in self._open_positions:
            return f"Already holding position in {symbol}"
        if len(self._open_positions) >= self.max_positions:
            return f"Max positions reached ({self.max_positions})"
        eq  = self.equity()
        pos = eq * kelly_fraction
        if pos > self._cash:
            return (
                f"Insufficient cash \u20b9{self._cash:,.2f} for "
                f"position \u20b9{pos:,.2f}"
            )
        if pos <= 0:
            return "Position size is zero or negative"
        return None

    def _round_to_tick(self, price: float) -> float:
        """Round price to the nearest tick size (e.g. 0.05)."""
        if not price or self.TICK_SIZE <= 0:
            return price
        return round(round(price / self.TICK_SIZE) * self.TICK_SIZE, 2)

    def _simulate_latency(self):
        """Sleep for a random amount of time to simulate API latency."""
        if self.LATENCY_SIM:
            ms = random.randint(self.LATENCY_MIN, self.LATENCY_MAX)
            time.sleep(ms / 1000.0)


# ═══════════════════════════════════════════════════════════════════════════════
#  SmartAPIBroker (Angel One / SmartAPI)
# ═══════════════════════════════════════════════════════════════════════════════

class SmartAPIBroker(Broker):
    """
    Live trading broker using Angel One SmartAPI.
    
    Implements the full Broker interface with real authentication and
    order placement.
    """

    def __init__(self):
        self._cash:          float               = 0.0
        self._initial_balance: float             = 0.0
        self._open_positions: Dict[str, Position] = {}
        self._token_map:      Dict[str, str]      = {}
        self._smart_connect = None
        self._authenticated = False

        self._connect()
        self._fetch_tokens()
        self._sync_portfolio()

        logger.success(f"SmartAPIBroker initialized for client {cfg.broker.client_id}")

    def _fetch_tokens(self):
        """Pre-fetch symbol tokens for all watchlist symbols."""
        if not self._authenticated: return
        
        try:
            # We fetch tokens for everything in our watchlist
            from data.feed import NSELiveFeed # circular import hazard check
            symbols = NSELiveFeed.resolve_watchlist()
            
            logger.info(f"Fetching SmartAPI tokens for {len(symbols)} symbols...")
            for sym in symbols:
                # Angel one uses -EQ suffix for equity
                tsym = f"{sym}-EQ"
                res = self._smart_connect.searchScrip(exchange="NSE", searchscrip=tsym)
                if res['status'] and res['data']:
                    # Take the first exact match
                    for item in res['data']:
                        if item['symbol'] == tsym:
                            self._token_map[sym] = item['symboltoken']
                            break
            
            logger.debug(f"Token map ready: {self._token_map}")
        except Exception as exc:
            logger.error(f"Token fetch failed: {exc}")

    def _connect(self):
        """Perform TOTP login and session generation."""
        try:
            import pyotp
            from SmartApi import SmartConnect
            
            self._smart_connect = SmartConnect(api_key=cfg.broker.api_key)
            totp = pyotp.TOTP(cfg.broker.totp_secret).now()
            
            data = self._smart_connect.generateSession(
                cfg.broker.client_id, 
                cfg.broker.password, 
                totp
            )
            
            if data['status']:
                self._authenticated = True
                logger.info("SmartAPI session generated successfully.")
            else:
                raise RuntimeError(f"SmartAPI login failed: {data['message']}")
                
        except ImportError:
            logger.error("smartapi-python or pyotp not installed. Run: pip install -r requirements.txt")
            raise
        except Exception as exc:
            logger.error(f"SmartAPI connection failed: {exc}")
            raise

    def _sync_portfolio(self):
        """Fetch real account balance and positions from Angel One."""
        if not self._authenticated: return

        try:
            # 1. Fetch Balance (RMS)
            rms = self._smart_connect.rmsLimit()
            if rms['status']:
                self._cash = float(rms['data']['net'])
                if self._initial_balance == 0:
                    self._initial_balance = self._cash

            # 2. Fetch Positions
            pos_data = self._smart_connect.position()
            if pos_data['status']:
                new_positions = {}
                for p in pos_data['data'] or []:
                    if int(p['netqty']) != 0:
                        symbol = p['tradingsymbol'].replace("-EQ", "")
                        new_positions[symbol] = Position(
                            symbol      = symbol,
                            qty         = float(p['netqty']),
                            entry_price = float(p['avgprice']),
                            entry_time  = Broker._now(),
                            stop_loss   = 0.0, 
                            take_profit = 0.0,
                            entry_value = float(p['netqty']) * float(p['avgprice']),
                            brokerage_in= 0.0,
                            current_price= float(p['ltp']),
                            broker_token = p['symboltoken'],
                            broker_symbol = p['tradingsymbol']
                        )
                self._open_positions = new_positions
                
        except Exception as exc:
            logger.error(f"Portfolio sync failed: {exc}")

    def place_buy(self, symbol: str, price: float, kelly_fraction: float, 
                  stop_loss: float, take_profit: float, 
                  confidence: float = 0.0, pred_return: float = 0.0) -> OrderRecord:
        """Place a live market BUY order via SmartAPI."""
        if not self._authenticated:
            return OrderRecord(Broker._new_id(), symbol, "BUY", 0, price, "REJECTED", Broker._now(), reject_reason="Not authenticated")
            
        token = self._token_map.get(symbol)
        if not token:
            return OrderRecord(Broker._new_id(), symbol, "BUY", 0, price, "REJECTED", Broker._now(), reject_reason=f"Token not found for {symbol}")

        equity = self.equity()
        qty = int((equity * kelly_fraction) / price)
        if qty <= 0:
            return OrderRecord(Broker._new_id(), symbol, "BUY", 0, price, "REJECTED", Broker._now(), reject_reason="Qty 0")

        tsym = f"{symbol}-EQ"
        params = {
            "variety": "NORMAL",
            "tradingsymbol": tsym,
            "symboltoken": token,
            "transactiontype": "BUY",
            "exchange": "NSE",
            "ordertype": "MARKET",
            "producttype": "DELIVERY",
            "duration": "DAY",
            "quantity": str(qty)
        }

        try:
            res = self._smart_connect.placeOrder(params)
            if res:
                logger.success(f"[[LIVE TRADE]] BUY Filled: {symbol} x {qty} | OrderID: {res}")
                return OrderRecord(
                    order_id=str(res), symbol=symbol, side="BUY", qty=float(qty), 
                    order_price=price, fill_price=price, status="FILLED",
                    placed_at=Broker._now(), fill_time=Broker._now(),
                    confidence=confidence, pred_return=pred_return
                )
            else:
                raise RuntimeError("Empty response from placeOrder")
        except Exception as exc:
            logger.error(f"Live BUY failed for {symbol}: {exc}")
            return OrderRecord(Broker._new_id(), symbol, "BUY", float(qty), price, "REJECTED", Broker._now(), reject_reason=str(exc))

    def place_cover(self, symbol: str, price: float, reason: str = "SIGNAL") -> OrderRecord:
        """Place a live market SELL/COVER order via SmartAPI."""
        if not self._authenticated:
            return OrderRecord(Broker._new_id(), symbol, "COVER", 0, price, "REJECTED", Broker._now(), reject_reason="Not authenticated")

        pos = self._open_positions.get(symbol)
        if not pos:
            return OrderRecord(Broker._new_id(), symbol, "COVER", 0, price, "REJECTED", Broker._now(), reject_reason="No open position")

        params = {
            "variety": "NORMAL",
            "tradingsymbol": pos.broker_symbol or f"{symbol}-EQ",
            "symboltoken": pos.broker_token or self._token_map.get(symbol),
            "transactiontype": "SELL",
            "exchange": "NSE",
            "ordertype": "MARKET",
            "producttype": "DELIVERY",
            "duration": "DAY",
            "quantity": str(int(pos.qty))
        }

        if not params["symboltoken"]:
            return OrderRecord(Broker._new_id(), symbol, "COVER", 0, price, "REJECTED", Broker._now(), reject_reason="Token missing")

        try:
            res = self._smart_connect.placeOrder(params)
            if res:
                logger.success(f"[[LIVE TRADE]] COVER Filled: {symbol} x {pos.qty} | OrderID: {res}")
                return OrderRecord(
                    order_id=str(res), symbol=symbol, side="COVER", qty=pos.qty, 
                    order_price=price, fill_price=price, status="FILLED",
                    placed_at=Broker._now(), fill_time=Broker._now(),
                    reject_reason=reason
                )
            else:
                raise RuntimeError("Empty response from placeOrder")
        except Exception as exc:
            logger.error(f"Live COVER failed for {symbol}: {exc}")
            return OrderRecord(Broker._new_id(), symbol, "COVER", pos.qty, price, "REJECTED", Broker._now(), reject_reason=str(exc))

    def equity(self) -> float:
        return self._cash + sum(p.market_value() for p in self._open_positions.values())

    @property
    def open_positions(self) -> Dict[str, Position]:
        return self._open_positions

    @property
    def cash(self) -> float:
        return self._cash
    
    @property
    def initial_balance(self) -> float:
        return self._initial_balance

    def mark_to_market(self, prices: Dict[str, float]):
        """Live feed handles price updates, but we can also sync from broker."""
        self._sync_portfolio()

    def print_portfolio(self):
        logger.info(f"[[LIVE]] Account Equity: \u20b9{self.equity():,.2f}")

    def print_trade_report(self):
        pass