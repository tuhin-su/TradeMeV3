"""
adapters/broker.py
==================
Abstract Broker interface + FakeBroker (paper trading) + SmartAPIBroker (live).

Production fixes applied
-------------------------
1. FakeBroker now deducts FULL Indian statutory charges (brokerage + STT +
   exchange + GST + SEBI + stamp duty) on every fill — not just brokerage_pct.
2. Leverage cap enforced: total used_margin ≤ equity × cfg.risk.max_intraday_leverage
   (default 5×, matching Angel One / Zerodha intraday limits).
3. Daily loss circuit-breaker: halts new buys if realised + open PnL falls below
   cfg.risk.daily_loss_limit of day_start_equity.
4. OrderRecord stores the full charges breakdown, not just a single "brokerage" float.
5. COVER trades carry exit_reason and model confidence snapshot for auditability.
6. Latency simulation reflects real retail broker round-trips (150–600ms).
7. position_pct guard: a single position can never exceed
   cfg.risk.per_trade_limit × equity regardless of Kelly fraction.
"""

from __future__ import annotations

import json
import os
import random
import threading
import time
import uuid
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Optional

from config import cfg
from engine.charges import calculate_indian_charges
from utils.logger import Logger

logger = Logger("Broker")


# ═══════════════════════════════════════════════════════════════════════════════
#  Broker Interface
# ═══════════════════════════════════════════════════════════════════════════════

class Broker(ABC):
    @abstractmethod
    def place_buy(self, symbol: str, price: float, kelly_fraction: float,
                  stop_loss: float, take_profit: float,
                  confidence: float = 0.0, pred_return: float = 0.0) -> "OrderRecord":
        pass

    @abstractmethod
    def place_cover(self, symbol: str, price: float, reason: str = "SIGNAL") -> "OrderRecord":
        pass

    @abstractmethod
    def equity(self) -> float:
        pass

    @property
    @abstractmethod
    def open_positions(self) -> Dict[str, "Position"]:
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

    @abstractmethod
    def get_order(self, order_id: str) -> Optional["OrderRecord"]:
        pass

    @abstractmethod
    def sync_orders(self):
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
    symbol:        str
    qty:           float
    entry_price:   float
    entry_time:    str
    stop_loss:     float
    take_profit:   float
    entry_value:   float   # qty × entry_price (capital locked)
    charges_in:    float   # full statutory charges paid on entry

    current_price:  float = 0.0
    high_price:     float = 0.0
    unrealised_pnl: float = 0.0
    unrealised_pct: float = 0.0

    # Live broker metadata (only populated by SmartAPIBroker)
    broker_token:  str = ""
    broker_symbol: str = ""

    def mark(self, price: float):
        self.current_price  = price
        if self.high_price == 0 or price > self.high_price:
            self.high_price = price
            
        self.unrealised_pnl = self.qty * (price - self.entry_price)
        self.unrealised_pct = (price - self.entry_price) / self.entry_price if self.entry_price else 0.0

    def market_value(self) -> float:
        return self.qty * self.current_price

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class OrderRecord:
    order_id:     str
    symbol:       str
    side:         str           # "BUY" | "COVER"
    qty:          float
    order_price:  float
    status:       str           # "PENDING" | "FILLED" | "REJECTED"
    placed_at:    str

    fill_price:   float = 0.0
    fill_time:    str   = ""

    # Full charges breakdown (not just brokerage)
    charges_total:      float = 0.0
    charges_brokerage:  float = 0.0
    charges_stt:        float = 0.0
    charges_exchange:   float = 0.0
    charges_gst:        float = 0.0
    charges_sebi:       float = 0.0
    charges_stamp:      float = 0.0

    # Slippage in rupees (qty × price × slippage_pct)
    slippage:     float = 0.0

    # PnL (filled on COVER only): gross - all charges both legs
    pnl:          float = 0.0

    # For compatibility with legacy field name in logs/DB
    @property
    def brokerage(self) -> float:
        return self.charges_total

    reject_reason:  str   = ""
    exit_reason:    str   = ""   # SIGNAL | SL_HIT | TP_HIT | MAX_HOLD | SESSION_END
    kelly_fraction: float = 0.0
    confidence:     float = 0.0
    pred_return:    float = 0.0

    # Carry SL/TP for pending fill
    stop_loss:      float = 0.0
    take_profit:    float = 0.0

    # Carry SL/TP for pending fill
    stop_loss:      float = 0.0
    take_profit:    float = 0.0

    def to_dict(self) -> dict:
        d = asdict(self)
        d["brokerage"] = self.charges_total   # legacy field for downstream consumers
        return d


@dataclass
class AccountStatement:
    timestamp:    str
    event:        str
    cash:         float
    equity:       float
    used_margin:  float
    open_pnl:     float
    realised_pnl: float
    n_positions:  int
    day_pnl:      float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


# ═══════════════════════════════════════════════════════════════════════════════
#  FakeBroker — paper trading with full statutory charges & risk controls
# ═══════════════════════════════════════════════════════════════════════════════

class FakeBroker(Broker):
    """
    Paper-trading broker that mirrors real Angel One intraday behaviour:
      • Full statutory charges on every fill (brokerage + STT + exchange + GST + SEBI + stamp)
      • Leverage cap: used_margin ≤ equity × max_intraday_leverage (default 5×)
      • Daily loss circuit-breaker
      • Realistic order latency (150–600ms)
      • Integer share quantities only
      • Thread-safe; persists state to JSON for crash recovery
    """

    DATA_DIR = "broker_data"

    def __init__(
        self,
        initial_balance: float | None = None,
        data_dir:        str          = DATA_DIR,
        in_memory:       bool         = False,
    ):
        self._initial_balance = initial_balance if initial_balance is not None else cfg.model.initial_balance
        self.data_dir         = data_dir
        self.in_memory        = in_memory

        self._lock             = threading.RLock()
        self._cash:            float                  = self._initial_balance
        self.realised_pnl:     float                  = 0.0
        self._open_positions:  Dict[str, Position]    = {}
        self._pending_orders:  List[OrderRecord]       = []
        self.trade_log:        List[OrderRecord]       = []
        self.order_history:    List[OrderRecord]       = []
        self.statements:       List[AccountStatement]  = []
        self._last_prices:     Dict[str, float]        = {}

        self._day_start_equity: float = self._initial_balance
        self._today:            str   = Broker._now()[:10]
        self._halted:          bool   = False   # daily loss circuit breaker

        self._save_executor = ThreadPoolExecutor(max_workers=1)
        self._save_pending  = False

        os.makedirs(data_dir, exist_ok=True)
        if not self.in_memory:
            self._restore()
        else:
            logger.info("FakeBroker running in MEMORY-ONLY mode (Replay Sandbox)")

        logger.info(
            f"FakeBroker ready — balance: ₹{self._cash:,.2f}  "
            f"positions: {len(self._open_positions)}  data_dir: '{data_dir}'"
        )
        if cfg.risk.mtf_enable:
            logger.info(f"MTF ENABLED (Multiplier: {cfg.risk.mtf_multiplier:.1f}x)")
        self._save()

    # ── Order API ─────────────────────────────────────────────────────────────

    def place_buy(
        self,
        symbol:         str,
        price:          float,
        kelly_fraction: float,
        stop_loss:      float,
        take_profit:    float,
        confidence:     float = 0.0,
        pred_return:    float = 0.0,
    ) -> OrderRecord:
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
            
            # Carry SL/TP for pending fill
            order.stop_loss = stop_loss
            order.take_profit = take_profit

            # Initial Risk checks
            reject = self._check_buy_risk(symbol, price, kelly_fraction)
            if reject:
                order.status        = "REJECTED"
                order.reject_reason = reject
                logger.warning(f"ORDER REJECTED [{symbol}] {reject}")
                self._save()
                return order

            # Initial qty estimation (will be finalized at fill time)
            equity    = self.equity()
            pos_val   = equity * kelly_fraction
            qty       = int(pos_val / price)
            if qty <= 0:
                order.status        = "REJECTED"
                order.reject_reason = "Qty rounded to zero"
                return order
            
            order.qty = float(qty)
            
            # Queue for NEXT bar fill (Simulated Latency)
            self._simulate_latency()

            logger.info(f"[{symbol}] BUY order PLACED (Pending fill at next bar)")
            self._pending_orders.append(order)
            self._save()
            return order

    def place_cover(
        self,
        symbol: str,
        price:  float,
        reason: str = "SIGNAL",
    ) -> OrderRecord:
        with self._lock:
            order = OrderRecord(
                order_id    = Broker._new_id(),
                symbol      = symbol,
                side        = "COVER",
                qty         = 0.0,
                order_price = price,
                status      = "PENDING",
                placed_at   = Broker._now(),
                exit_reason = reason,
            )
            self.order_history.append(order)

            if symbol not in self._open_positions:
                order.status        = "REJECTED"
                order.reject_reason = f"No open position for {symbol}"
                self._save()
                return order

            self._pending_orders.append(order)
            self._save()
            return order

    def _fill_pending(self, prices: Dict[str, float]):
        """
        Fill orders that were placed in the PREVIOUS bar cycle using
        the CURRENT bar cycle prices. This eliminates look-ahead bias.
        """
        if not self._pending_orders:
            return

        to_remove = []
        for order in self._pending_orders:
            symbol = order.symbol
            price  = prices.get(symbol)
            if not price:
                logger.info(f"[{symbol}] Pending fill skipped: No price data in current bar (waiting for next)")
                continue

            logger.info(f"[{symbol}] Processing pending {order.side} fill @ ₹{price:.2f} ...")
            success = self._process_fill(order, price)
            if success:
                to_remove.append(order)
                logger.info(f"[{symbol}] {order.side} order successfully FILLED")

        for o in to_remove:
            if o in self._pending_orders:
                self._pending_orders.remove(o)
        
        if to_remove:
            self._check_daily_loss()
            self._snapshot("Fills")
            self._save()

    def _process_fill(self, order: OrderRecord, price: float) -> bool:
        """Helper to process a BUY or COVER fill. Returns True if order finalized."""
        symbol = order.symbol
        if order.side == "BUY":
            # Final check for cash/risk using the actual fill price
            fill_price = self._round_to_tick(price * (1 + cfg.model.slippage))
            charges = calculate_indian_charges(qty=order.qty, price=fill_price, is_buy=True, is_intraday=True)
            total_cost = (order.qty * fill_price) + charges.total
            
            # Check for cash (allowing small margin of error for slippage)
            if total_cost > (self._cash + 10): # +10 allowance
                order.status = "REJECTED"
                order.reject_reason = "Insufficient cash at fill time"
                logger.warning(f"[{symbol}] Entry REJECTED: Need ₹{total_cost:,.2f}, have ₹{self._cash:,.2f}")
                return True

            # Actually fill
            self._cash -= total_cost
            pos = Position(
                symbol       = symbol,
                qty          = order.qty,
                entry_price  = fill_price,
                entry_time   = Broker._now(),
                stop_loss    = self._round_to_tick(order.stop_loss),
                take_profit  = self._round_to_tick(order.take_profit),
                entry_value  = order.qty * fill_price,
                charges_in   = charges.total,
                current_price= fill_price,
            )
            
            self._open_positions[symbol] = pos
            order.status           = "FILLED"
            order.fill_price       = fill_price
            order.fill_time        = Broker._now()
            order.charges_total    = charges.total
            logger.info(f"DONE: {symbol} BUY FILLED @ ₹{fill_price:.2f}")
            return True

        elif order.side == "COVER":
            pos = self._open_positions.pop(symbol, None)
            if not pos:
                order.status = "REJECTED"
                order.reject_reason = "Position vanished before fill"
                return True

            fill_price = self._round_to_tick(price * (1 - cfg.model.slippage))
            charges    = calculate_indian_charges(qty=pos.qty, price=fill_price, is_buy=False, is_intraday=True)
            net_pnl    = (pos.qty * (fill_price - pos.entry_price)) - charges.total - pos.charges_in
            
            self._cash         += (pos.qty * fill_price) - charges.total
            self.realised_pnl  += net_pnl
            
            order.status           = "FILLED"
            order.qty              = pos.qty
            order.fill_price       = fill_price
            order.fill_time        = Broker._now()
            order.charges_total    = charges.total
            order.pnl              = net_pnl
            self.trade_log.append(order)
            logger.info(f"DONE: {symbol} COVER FILLED @ ₹{fill_price:.2f} (PNL: ₹{net_pnl:+.2f})")
            return True
        
        return False

    def check_sl_tp(self, symbol: str, current_price: float) -> Optional[str]:
        if symbol not in self._open_positions:
            return None
        pos = self._open_positions[symbol]
        pos.mark(current_price)
        if current_price <= pos.stop_loss:
            return "SL_HIT"
        if current_price >= pos.take_profit:
            return "TP_HIT"
        return None

    def mark_to_market(self, prices: Dict[str, float]):
        with self._lock:
            # 1. Fill pending orders from previous bar using latest prices
            self._fill_pending(prices)

            # 2. Update existing positions & check for SL/TP hits
            to_exit = []
            for sym, price in prices.items():
                self._last_prices[sym] = price
                if sym in self._open_positions:
                    # Update MTM for the position
                    self._open_positions[sym].mark(price)
                    
                    # Check for SL/TP hit
                    event = self.check_sl_tp(sym, price)
                    if event:
                        to_exit.append((sym, price, event))

            # 3. Execute automatic exits
            for sym, price, event in to_exit:
                logger.warning(f"[{sym}] {event} DETECTED @ ₹{price:.2f} — triggering automatic cover trade")
                self.place_cover(sym, price, reason=event)

            self._save()

    # ── Metrics ───────────────────────────────────────────────────────────────

    def equity(self) -> float:
        val = self._cash + sum(p.market_value() for p in self._open_positions.values())
        return val

    def used_margin(self) -> float:
        return sum(p.entry_value for p in self._open_positions.values())

    def used_margin_ratio(self) -> float:
        eq = self.equity()
        return self.used_margin() / eq if eq > 0 else 0.0

    def open_pnl(self) -> float:
        return sum(p.unrealised_pnl for p in self._open_positions.values())

    def total_pnl(self) -> float:
        return self.realised_pnl + self.open_pnl()

    def total_return_pct(self) -> float:
        return (self.equity() - self.initial_balance) / self.initial_balance * 100

    def portfolio_summary(self) -> dict:
        eq = self.equity()
        return {
            "initial_balance":   self.initial_balance,
            "cash":              round(self._cash, 2),
            "equity":            round(eq, 2),
            "used_margin":       round(self.used_margin(), 2),
            "leverage_used":     round(self.used_margin_ratio(), 3),
            "open_pnl":          round(self.open_pnl(), 2),
            "realised_pnl":      round(self.realised_pnl, 2),
            "total_pnl":         round(self.total_pnl(), 2),
            "total_return_pct":  round(self.total_return_pct(), 4),
            "n_open_positions":  len(self._open_positions),
            "n_trades":          len(self.trade_log),
            "n_orders":          len(self.order_history),
            "halted":            self._halted,
            "open_positions": {
                sym: {
                    "qty":            round(p.qty, 4),
                    "entry_price":    round(p.entry_price, 2),
                    "current_price":  round(p.current_price, 2),
                    "unrealised_pnl": round(p.unrealised_pnl, 2),
                    "unrealised_pct": round(p.unrealised_pct * 100, 2),
                    "stop_loss":      round(p.stop_loss, 2),
                    "take_profit":    round(p.take_profit, 2),
                    "charges_paid":   round(p.charges_in, 2),
                    "entry_time":     p.entry_time,
                }
                for sym, p in self._open_positions.items()
            },
        }

    def trade_report(self) -> dict:
        if not self.trade_log:
            return {"message": "No completed trades yet."}
        pnls   = [t.pnl for t in self.trade_log]
        wins   = [p for p in pnls if p > 0]
        losses = [p for p in pnls if p <= 0]
        gp, gl = sum(wins), abs(sum(losses))
        total_charges = sum(t.charges_total for t in self.trade_log)
        # Also add entry charges from trade_log (via order_history BUY orders)
        buy_charges = sum(o.charges_total for o in self.order_history if o.side == "BUY" and o.status == "FILLED")
        return {
            "total_trades":    len(self.trade_log),
            "winning_trades":  len(wins),
            "losing_trades":   len(losses),
            "win_rate_pct":    round(len(wins) / len(pnls) * 100, 2) if pnls else 0,
            "gross_profit":    round(gp, 2),
            "gross_loss":      round(gl, 2),
            "net_pnl":         round(self.realised_pnl, 2),
            "profit_factor":   round(gp / gl, 4) if gl > 0 else float("inf"),
            "avg_win":         round(sum(wins)   / len(wins),   2) if wins   else 0,
            "avg_loss":        round(sum(losses) / len(losses), 2) if losses else 0,
            "best_trade":      round(max(pnls), 2),
            "worst_trade":     round(min(pnls), 2),
            "total_charges_exit":  round(total_charges, 2),
            "total_charges_entry": round(buy_charges, 2),
            "total_charges_all":   round(total_charges + buy_charges, 2),
            "trades":          [t.to_dict() for t in self.trade_log[-20:]],
        }

    def print_portfolio(self):
        s = self.portfolio_summary()
        print("\n" + "═" * 64)
        print("  PAPER BROKER  —  PORTFOLIO SNAPSHOT")
        print("═" * 64)
        print(f"  Initial Balance  : ₹{s['initial_balance']:>12,.2f}")
        print(f"  Cash Available   : ₹{s['cash']:>12,.2f}")
        print(f"  Used Margin      : ₹{s['used_margin']:>12,.2f}  ({s['leverage_used']:.2f}× leverage)")
        print(f"  Total Equity     : ₹{s['equity']:>12,.2f}  ({s['total_return_pct']:+.2f}%)")
        print(f"  Unrealised P&L   : ₹{s['open_pnl']:>+12,.2f}")
        print(f"  Realised P&L     : ₹{s['realised_pnl']:>+12,.2f}")
        print(f"  Total P&L        : ₹{s['total_pnl']:>+12,.2f}")
        if s["halted"]:
            print("  ⛔ HALTED: Daily loss limit breached")
        print("─" * 64)
        if s["open_positions"]:
            print(f"  {'Symbol':<12} {'Qty':>8} {'Entry':>8} {'LTP':>8} {'Unreal P&L':>12} {'Charges':>8}")
            for sym, p in s["open_positions"].items():
                sign = "+" if p["unrealised_pnl"] >= 0 else ""
                print(f"  {sym:<12} {p['qty']:>8.0f} {p['entry_price']:>8.2f} "
                      f"{p['current_price']:>8.2f} {sign}{p['unrealised_pnl']:>11,.2f} "
                      f"₹{p['charges_paid']:>7.2f}")
        else:
            print("  No open positions.")
        print("─" * 64)
        print(f"  Completed trades : {s['n_trades']}   Orders placed : {s['n_orders']}")
        print("═" * 64)

    def print_trade_report(self):
        r = self.trade_report()
        if "message" in r:
            print(f"\n  {r['message']}")
            return
        print("\n" + "═" * 64)
        print(f"  TRADE REPORT  ({r['total_trades']} trades)")
        print("═" * 64)
        print(f"  Win Rate  : {r['win_rate_pct']:.1f}%  ({r['winning_trades']}W / {r['losing_trades']}L)")
        print(f"  Avg Win   : ₹{r['avg_win']:+,.2f}    Avg Loss : ₹{r['avg_loss']:+,.2f}")
        print(f"  Best      : ₹{r['best_trade']:+,.2f}    Worst    : ₹{r['worst_trade']:+,.2f}")
        print(f"  Profit Factor : {r['profit_factor']:.2f}")
        print(f"  Net P&L   : ₹{r['net_pnl']:+,.2f}")
        print(f"  Total Charges : ₹{r['total_charges_all']:,.2f}  "
              f"(entry=₹{r['total_charges_entry']:,.2f}  exit=₹{r['total_charges_exit']:,.2f})")
        print("═" * 64)

    def get_order(self, order_id: str) -> Optional[OrderRecord]:
        for o in self.order_history:
            if o.order_id == order_id:
                return o
        return None

    def sync_orders(self):
        pass   # FakeBroker fills are synchronous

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

    # ── Risk guards ───────────────────────────────────────────────────────────

    def _check_buy_risk(self, symbol: str, price: float, kelly_fraction: float) -> Optional[str]:
        if self._halted:
            return "Trading halted — daily loss limit breached"
        if symbol in self._open_positions:
            return f"Already holding position in {symbol}"
        if len(self._open_positions) >= cfg.risk.max_concurrent_trades:
            return f"Max concurrent positions reached ({cfg.risk.max_concurrent_trades})"

        eq  = self.equity()
        # Scale capital base if MTF enabled
        eff_eq   = eq * cfg.risk.mtf_multiplier if cfg.risk.mtf_enable else eq
        eff_cash = self._cash * cfg.risk.mtf_multiplier if cfg.risk.mtf_enable else self._cash
        
        pos = eff_eq * kelly_fraction
        if pos > eff_cash:
            return f"Insufficient cash (effective: ₹{eff_cash:,.2f}) for position ₹{pos:,.2f}"

        # ── Leverage cap: enforce real broker intraday margin limit ───────────
        projected_margin = self.used_margin() + pos
        max_margin       = eq * cfg.risk.max_intraday_leverage
        if projected_margin > max_margin:
            return (
                f"Leverage cap: projected margin ₹{projected_margin:,.0f} > "
                f"max ₹{max_margin:,.0f} ({cfg.risk.max_intraday_leverage:.0f}× equity)"
            )

        # ── Per-trade size cap ────────────────────────────────────────────────
        max_single = eq * cfg.risk.per_trade_limit
        if pos > max_single:
            return (
                f"Per-trade limit: ₹{pos:,.0f} > max ₹{max_single:,.0f} "
                f"({cfg.risk.per_trade_limit*100:.0f}% of equity)"
            )

        if pos <= 0:
            return "Position size is zero or negative"
        return None

    def _check_daily_loss(self):
        """Halt trading if daily loss exceeds configured limit."""
        eq  = self.equity()
        day = Broker._now()[:10]
        if day != self._today:
            self._day_start_equity = eq
            self._today = day
            self._halted = False
            return
        day_return = (eq - self._day_start_equity) / self._day_start_equity
        if day_return < -cfg.risk.daily_loss_limit:
            self._halted = True
            logger.warning(
                f"⛔ CIRCUIT BREAKER: daily loss {day_return*100:.2f}% "
                f"exceeded limit {cfg.risk.daily_loss_limit*100:.1f}%. Trading halted."
            )

    # ── Persistence ───────────────────────────────────────────────────────────

    def _save(self):
        if self.in_memory:
            return
        if not self._save_pending:
            self._save_pending = True
            self._save_executor.submit(self._do_save)

    def _do_save(self):
        try:
            with self._lock:
                port = {
                    "initial_balance":  self.initial_balance,
                    "cash":             self._cash,
                    "realised_pnl":     self.realised_pnl,
                    "day_start_equity": self._day_start_equity,
                    "today":            self._today,
                    "halted":           self._halted,
                    "open_positions":   {s: p.to_dict() for s, p in self._open_positions.items()},
                }
                trade_log     = [t.to_dict() for t in self.trade_log]
                order_history = [o.to_dict() for o in self.order_history]
                statements    = [s.to_dict() for s in self.statements]

            self._write_json("portfolio.json",  port)
            self._write_json("trade_log.json",  trade_log)
            self._write_json("order_log.json",  order_history)
            self._write_json("statement.json",  statements)
        except PermissionError as exc:
            logger.error(f"Permission denied writing to '{self.data_dir}': {exc}")
        except Exception as exc:
            logger.error(f"Background save failed: {exc}")
        finally:
            self._save_pending = False

    def _restore(self):
        port_path = os.path.join(self.data_dir, "portfolio.json")
        if not os.path.exists(port_path):
            return
        try:
            port = self._read_json("portfolio.json")
            self._initial_balance  = port.get("initial_balance", self._initial_balance)
            self._cash             = port.get("cash",            self._initial_balance)
            self.realised_pnl      = port.get("realised_pnl",    0.0)
            self._day_start_equity = port.get("day_start_equity", self._initial_balance)
            self._today            = port.get("today",            self._today)
            self._halted           = port.get("halted",           False)

            for sym, pd_ in port.get("open_positions", {}).items():
                # Handle legacy data that used 'brokerage_in' instead of 'charges_in'
                if "brokerage_in" in pd_ and "charges_in" not in pd_:
                    pd_["charges_in"] = pd_.pop("brokerage_in")
                self._open_positions[sym] = Position(**pd_)

            trades = self._read_json("trade_log.json") or []
            self.trade_log = [self._load_order(t) for t in trades]

            orders = self._read_json("order_log.json") or []
            self.order_history = [self._load_order(o) for o in orders]

            stmts = self._read_json("statement.json") or []
            self.statements = [AccountStatement(**s) for s in stmts]

            logger.info(
                f"[RESUMED] cash=₹{self._cash:,.2f}  equity=₹{self.equity():,.2f}  "
                f"trades={len(self.trade_log)}"
            )
        except Exception as exc:
            logger.error(f"Restore failed (starting fresh): {exc}")

    @staticmethod
    def _load_order(d: dict) -> OrderRecord:
        """Load an OrderRecord, migrating legacy field names gracefully."""
        # Map legacy 'brokerage' single float → charges_total
        if "brokerage" in d and "charges_total" not in d:
            d["charges_total"] = d.pop("brokerage")
        # Remove unknown fields
        valid = {f.name for f in OrderRecord.__dataclass_fields__.values()}  # type: ignore
        clean = {k: v for k, v in d.items() if k in valid}
        return OrderRecord(**clean)

    def _snapshot(self, event: str):
        eq  = self.equity()
        day = Broker._now()[:10]
        if day != self._today:
            self._day_start_equity = eq
            self._today = day
        self.statements.append(AccountStatement(
            timestamp    = Broker._now(),
            event        = event,
            cash         = self._cash,
            equity       = eq,
            used_margin  = self.used_margin(),
            open_pnl     = self.open_pnl(),
            realised_pnl = self.realised_pnl,
            n_positions  = len(self._open_positions),
            day_pnl      = eq - self._day_start_equity,
        ))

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

    def _round_to_tick(self, price: float) -> float:
        ts = cfg.model.tick_size
        if not price or ts <= 0:
            return price
        return round(round(price / ts) * ts, 2)

    def _simulate_latency(self):
        if cfg.broker.live_trade:
            return
        ms = random.randint(cfg.sim.latency_min_ms, cfg.sim.latency_max_ms)
        time.sleep(ms / 1000.0)


# ═══════════════════════════════════════════════════════════════════════════════
#  SmartAPIBroker — live Angel One trading
# ═══════════════════════════════════════════════════════════════════════════════

class SmartAPIBroker(Broker):
    """
    Live trading broker using Angel One SmartAPI.
    Only instantiated when cfg.broker.live_trade=True.
    """

    def __init__(self):
        self._cash:             float                  = 0.0
        self._initial_balance:  float                  = 0.0
        self._open_positions:   Dict[str, Position]    = {}
        self._token_map:        Dict[str, str]         = {}
        self._smart_connect     = None
        self._authenticated     = False

        self._connect()
        self._fetch_tokens()
        self._sync_portfolio()

        logger.info(f"SmartAPIBroker initialized — client {cfg.broker.client_id}")

    def _connect(self):
        try:
            import pyotp
            from SmartApi import SmartConnect
            self._smart_connect = SmartConnect(api_key=cfg.broker.api_key)
            totp = pyotp.TOTP(cfg.broker.totp_secret).now()
            data = self._smart_connect.generateSession(
                cfg.broker.client_id, cfg.broker.password, totp
            )
            if data["status"]:
                self._authenticated = True
                logger.info("SmartAPI session established")
            else:
                raise RuntimeError(f"SmartAPI login failed: {data.get('message')}")
        except ImportError:
            logger.error("smartapi-python or pyotp not installed")
            raise
        except Exception as exc:
            logger.error(f"SmartAPI connection failed: {exc}")
            raise

    def _fetch_tokens(self):
        if not self._authenticated:
            return
        try:
            from data.feed import NSELiveFeed
            symbols = NSELiveFeed.resolve_watchlist()
            for sym in symbols:
                tsym = f"{sym}-EQ"
                res  = self._smart_connect.searchScrip(exchange="NSE", searchscrip=tsym)
                if res["status"] and res["data"]:
                    for item in res["data"]:
                        if item["symbol"] == tsym:
                            self._token_map[sym] = item["symboltoken"]
                            break
        except Exception as exc:
            logger.error(f"Token fetch failed: {exc}")

    def _sync_portfolio(self):
        if not self._authenticated:
            return
        try:
            rms = self._smart_connect.rmsLimit()
            if rms["status"]:
                self._cash = float(rms["data"]["net"])
                if self._initial_balance == 0:
                    self._initial_balance = self._cash
            pos_data = self._smart_connect.position()
            if pos_data["status"]:
                new_pos = {}
                for p in pos_data["data"] or []:
                    if int(p["netqty"]) != 0:
                        sym = p["tradingsymbol"].replace("-EQ", "")
                        new_pos[sym] = Position(
                            symbol       = sym,
                            qty          = float(p["netqty"]),
                            entry_price  = float(p["avgprice"]),
                            entry_time   = Broker._now(),
                            stop_loss    = 0.0,
                            take_profit  = 0.0,
                            entry_value  = float(p["netqty"]) * float(p["avgprice"]),
                            charges_in   = 0.0,
                            current_price= float(p["ltp"]),
                            broker_token = p["symboltoken"],
                            broker_symbol= p["tradingsymbol"],
                        )
                self._open_positions = new_pos
        except Exception as exc:
            logger.error(f"Portfolio sync failed: {exc}")

    def place_buy(self, symbol: str, price: float, kelly_fraction: float,
                  stop_loss: float, take_profit: float,
                  confidence: float = 0.0, pred_return: float = 0.0) -> OrderRecord:
        if not self._authenticated:
            return self._reject(symbol, "BUY", price, "Not authenticated")
        token = self._token_map.get(symbol)
        if not token:
            return self._reject(symbol, "BUY", price, f"Token not found for {symbol}")
        qty = int((self.equity() * kelly_fraction) / price)
        if qty <= 0:
            return self._reject(symbol, "BUY", price, "Qty 0")
        params = {
            "variety": "NORMAL", "tradingsymbol": f"{symbol}-EQ",
            "symboltoken": token, "transactiontype": "BUY",
            "exchange": "NSE", "ordertype": "MARKET",
            "producttype": "MIS", "duration": "DAY", "quantity": str(qty),
        }
        try:
            res = self._smart_connect.placeOrder(params)
            if res:
                charges = calculate_indian_charges(qty=qty, price=price, is_buy=True, is_intraday=True)
                logger.info(f"[LIVE] BUY Filled: {symbol} ×{qty}  charges=₹{charges.total:.2f}  OrderID={res}")
                o = OrderRecord(
                    order_id=str(res), symbol=symbol, side="BUY", qty=float(qty),
                    order_price=price, fill_price=price, status="FILLED",
                    placed_at=Broker._now(), fill_time=Broker._now(),
                    confidence=confidence, pred_return=pred_return,
                    kelly_fraction=kelly_fraction,
                    charges_total=charges.total, charges_brokerage=charges.brokerage,
                    charges_stt=charges.stt, charges_exchange=charges.exchange_fees,
                    charges_gst=charges.gst, charges_sebi=charges.sebi_fees,
                    charges_stamp=charges.stamp_duty,
                )
                return o
            raise RuntimeError("Empty response from placeOrder")
        except Exception as exc:
            logger.error(f"Live BUY failed for {symbol}: {exc}")
            return self._reject(symbol, "BUY", price, str(exc))

    def place_cover(self, symbol: str, price: float, reason: str = "SIGNAL") -> OrderRecord:
        if not self._authenticated:
            return self._reject(symbol, "COVER", price, "Not authenticated")
        pos = self._open_positions.get(symbol)
        if not pos:
            return self._reject(symbol, "COVER", price, "No open position")
        params = {
            "variety": "NORMAL",
            "tradingsymbol": pos.broker_symbol or f"{symbol}-EQ",
            "symboltoken": pos.broker_token or self._token_map.get(symbol, ""),
            "transactiontype": "SELL", "exchange": "NSE",
            "ordertype": "MARKET", "producttype": "MIS",
            "duration": "DAY", "quantity": str(int(pos.qty)),
        }
        if not params["symboltoken"]:
            return self._reject(symbol, "COVER", price, "Token missing")
        try:
            res = self._smart_connect.placeOrder(params)
            if res:
                charges = calculate_indian_charges(qty=pos.qty, price=price, is_buy=False, is_intraday=True)
                logger.info(f"[LIVE] COVER Filled: {symbol} ×{pos.qty}  charges=₹{charges.total:.2f}  OrderID={res}")
                return OrderRecord(
                    order_id=str(res), symbol=symbol, side="COVER", qty=pos.qty,
                    order_price=price, fill_price=price, status="FILLED",
                    placed_at=Broker._now(), fill_time=Broker._now(),
                    exit_reason=reason,
                    charges_total=charges.total, charges_brokerage=charges.brokerage,
                    charges_stt=charges.stt, charges_exchange=charges.exchange_fees,
                    charges_gst=charges.gst, charges_sebi=charges.sebi_fees,
                    charges_stamp=charges.stamp_duty,
                )
            raise RuntimeError("Empty response from placeOrder")
        except Exception as exc:
            logger.error(f"Live COVER failed for {symbol}: {exc}")
            return self._reject(symbol, "COVER", price, str(exc))

    @staticmethod
    def _reject(sym: str, side: str, price: float, reason: str) -> OrderRecord:
        return OrderRecord(
            order_id=Broker._new_id(), symbol=sym, side=side, qty=0.0,
            order_price=price, status="REJECTED", placed_at=Broker._now(),
            reject_reason=reason,
        )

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
        self._sync_portfolio()

    def print_portfolio(self):
        logger.info(f"[LIVE] Equity: ₹{self.equity():,.2f}  Cash: ₹{self._cash:,.2f}")

    def print_trade_report(self):
        pass

    def get_order(self, order_id: str) -> Optional[OrderRecord]:
        return None

    def sync_orders(self):
        self._sync_portfolio()
