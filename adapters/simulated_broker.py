"""
adapters/simulated_broker.py
============================
High-fidelity simulated broker that interacts with the Exchange engine.
Implements the full Broker interface.

Production fixes applied:
  - Full statutory charges on every fill (via engine/charges.py)
  - Leverage cap enforced
  - Realistic order rejection (random ~3% of orders, configurable)
  - COVER trades carry exit_reason for full auditability
  - Slippage applied consistently with FakeBroker
"""

from __future__ import annotations

import random
import threading
from datetime import datetime, timezone
from typing import Dict, Optional

from adapters.broker import Broker, Position, OrderRecord
from engine.charges import calculate_indian_charges
from engine.exchange import Exchange, ExchangeOrder
from config import cfg
from utils.logger import Logger

logger = Logger("SimBroker")


class SimulatedBroker(Broker):
    """
    High-fidelity paper broker backed by the synthetic Exchange matching engine.
    Used with --sim flag for replay backtesting.
    """

    def __init__(self, exchange: Exchange, initial_balance: float | None = None):
        self.exchange          = exchange
        self._initial_balance  = initial_balance if initial_balance is not None else cfg.model.initial_balance
        self._cash             = float(self._initial_balance)
        self._open_positions:  Dict[str, Position]  = {}
        self._order_map:       Dict[str, OrderRecord] = {}
        self._ex_order_map:    Dict[str, ExchangeOrder] = {}
        self._lock             = threading.Lock()
        self._halted           = False
        self._day_start_equity = float(self._initial_balance)
        self._today            = self._now()[:10]
        logger.info(f"SimulatedBroker initialized — capital: ₹{self._cash:,.2f}")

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
            if self._halted:
                return self._reject(symbol, "BUY", price, "Trading halted — daily loss limit")

            equity  = self.equity()
            pos_val = equity * kelly_fraction

            # Leverage cap
            max_margin = equity * cfg.risk.max_intraday_leverage
            if self.used_margin() + pos_val > max_margin:
                return self._reject(symbol, "BUY", price,
                    f"Leverage cap: {cfg.risk.max_intraday_leverage:.0f}× exceeded")

            if pos_val > self._cash:
                return self._reject(symbol, "BUY", price, "Insufficient cash")

            qty = int(pos_val / price)
            if qty <= 0:
                return self._reject(symbol, "BUY", price, "Qty rounded to zero")

            # Simulate random rejection (circuit breakers, liquidity gaps)
            if random.random() < cfg.sim.rejection_rate_pct / 100.0:
                return self._reject(symbol, "BUY", price, "Exchange rejection (simulated)")

            order_id = self._new_id()
            record   = OrderRecord(
                order_id    = order_id,
                symbol      = symbol,
                side        = "BUY",
                qty         = float(qty),
                order_price = price,
                status      = "PENDING",
                placed_at   = self._now(),
                kelly_fraction = kelly_fraction,
                confidence  = confidence,
                pred_return = pred_return,
            )
            self._order_map[order_id] = record

            ex_order = ExchangeOrder(
                order_id = order_id,
                symbol   = symbol,
                side     = "BUY",
                type     = "MARKET",
                price    = price,
                qty      = float(qty),
            )
            self._ex_order_map[order_id] = ex_order

            self._cash -= qty * price   # block margin
            self.exchange.place_order(ex_order)
            self._sync_order(order_id, stop_loss=stop_loss, take_profit=take_profit)
            return record

    def place_cover(
        self,
        symbol: str,
        price:  float,
        reason: str = "SIGNAL",
    ) -> OrderRecord:
        with self._lock:
            pos = self._open_positions.get(symbol)
            if not pos:
                return self._reject(symbol, "COVER", price, "No position found")

            order_id = self._new_id()
            record   = OrderRecord(
                order_id    = order_id,
                symbol      = symbol,
                side        = "COVER",
                qty         = pos.qty,
                order_price = price,
                status      = "PENDING",
                placed_at   = self._now(),
                exit_reason = reason,
            )
            self._order_map[order_id] = record

            ex_order = ExchangeOrder(
                order_id = order_id,
                symbol   = symbol,
                side     = "SELL",
                type     = "MARKET",
                price    = price,
                qty      = pos.qty,
            )
            self._ex_order_map[order_id] = ex_order

            self.exchange.place_order(ex_order)
            self._sync_order(order_id)
            return record

    def _sync_order(self, order_id: str, stop_loss: float = 0.0, take_profit: float = 0.0):
        """Update OrderRecord from ExchangeOrder and compute full charges."""
        ex_order = self._ex_order_map[order_id]
        record   = self._order_map[order_id]

        if ex_order.status == "FILLED":
            record.status     = "FILLED"
            record.fill_price = ex_order.price
            record.fill_time  = self._now()
            record.slippage   = record.order_price * cfg.model.slippage * record.qty

            is_buy = (record.side == "BUY")
            charges = calculate_indian_charges(
                qty=ex_order.qty,
                price=ex_order.price,
                is_buy=is_buy,
                is_intraday=True,
            )
            record.charges_total    = charges.total
            record.charges_brokerage= charges.brokerage
            record.charges_stt      = charges.stt
            record.charges_exchange = charges.exchange_fees
            record.charges_gst      = charges.gst
            record.charges_sebi     = charges.sebi_fees
            record.charges_stamp    = charges.stamp_duty

            if is_buy:
                # Deduct charges from already-blocked margin
                self._cash -= charges.total
                pos = Position(
                    symbol       = record.symbol,
                    qty          = record.qty,
                    entry_price  = record.fill_price,
                    entry_time   = record.fill_time,
                    stop_loss    = stop_loss,
                    take_profit  = take_profit,
                    entry_value  = record.qty * record.fill_price,
                    charges_in   = charges.total,
                    current_price= record.fill_price,
                )
                self._open_positions[record.symbol] = pos
                logger.info(
                    f"SIM BUY  {record.symbol:<12}  qty={record.qty:.0f}  "
                    f"fill=₹{record.fill_price:.2f}  charges=₹{charges.total:.2f}  "
                    f"cash=₹{self._cash:,.2f}"
                )
            else:
                pos = self._open_positions.pop(record.symbol, None)
                if pos:
                    gross_pnl    = (record.fill_price - pos.entry_price) * record.qty
                    record.pnl   = gross_pnl - charges.total - pos.charges_in
                    self._cash  += (record.qty * record.fill_price) - charges.total
                    pnl_icon     = "🟢" if record.pnl >= 0 else "🔴"
                    logger.info(
                        f"SIM COVER {record.symbol:<12}  qty={record.qty:.0f}  "
                        f"fill=₹{record.fill_price:.2f}  net_pnl={pnl_icon}₹{record.pnl:+,.2f}  "
                        f"charges=₹{charges.total:.2f}  reason={record.exit_reason}"
                    )
                    self._check_daily_loss()

        elif ex_order.status == "REJECTED":
            record.status        = "REJECTED"
            record.reject_reason = getattr(ex_order, "reject_reason", "Exchange rejection")
            if record.side == "BUY":
                self._cash += record.qty * record.order_price   # return blocked margin

    def _check_daily_loss(self):
        eq  = self.equity()
        day = self._now()[:10]
        if day != self._today:
            self._day_start_equity = eq
            self._today = day
            self._halted = False
            return
        day_return = (eq - self._day_start_equity) / self._day_start_equity if self._day_start_equity else 0
        if day_return < -cfg.risk.daily_loss_limit:
            self._halted = True
            logger.warning(f"⛔ SIM CIRCUIT BREAKER: daily loss {day_return*100:.2f}%")

    @staticmethod
    def _reject(sym: str, side: str, price: float, reason: str) -> OrderRecord:
        return OrderRecord(
            order_id=Broker._new_id(), symbol=sym, side=side, qty=0.0,
            order_price=price, status="REJECTED",
            placed_at=datetime.now(timezone.utc).isoformat(),
            reject_reason=reason,
        )

    # ── Metrics ───────────────────────────────────────────────────────────────

    def equity(self) -> float:
        return self._cash + sum(p.market_value() for p in self._open_positions.values())

    def used_margin(self) -> float:
        return sum(p.entry_value for p in self._open_positions.values())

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
        for sym, price in prices.items():
            if sym in self._open_positions:
                self._open_positions[sym].mark(price)

    def print_portfolio(self):
        logger.info(f"SIM: Equity=₹{self.equity():,.2f}  Cash=₹{self._cash:,.2f}  "
                    f"Positions={len(self._open_positions)}")

    def print_trade_report(self):
        pass

    def get_order(self, order_id: str) -> Optional[OrderRecord]:
        return self._order_map.get(order_id)

    def sync_orders(self):
        with self._lock:
            for oid, rec in list(self._order_map.items()):
                if rec.status == "PENDING":
                    self._sync_order(oid)

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()

    @staticmethod
    def _new_id() -> str:
        return Broker._new_id()
