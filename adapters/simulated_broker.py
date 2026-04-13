"""
adapters/simulated_broker.py
============================
High-fidelity simulated broker that interacts with the Exchange engine.
Implements the Broker interface.
"""

from typing import Dict, List, Optional
import threading
import uuid
import time
from datetime import datetime, timezone

from adapters.broker import Broker, Position, OrderRecord
from engine.exchange import Exchange, ExchangeOrder
from engine.charges import calculate_indian_charges
from config import cfg
from utils.logger import Logger

logger = Logger("SimBroker")

class SimulatedBroker(Broker):
    """
    Simulates a broker like Angel One, delegating fills to the Exchange simulator.
    """
    def __init__(self, exchange: Exchange, initial_balance: float | None = None):
        self.exchange = exchange
        self._initial_balance = initial_balance if initial_balance is not None else cfg.model.initial_balance
        self._cash = self._initial_balance
        self._open_positions: Dict[str, Position] = {}
        self._order_map: Dict[str, OrderRecord] = {}
        self._ex_order_map: Dict[str, ExchangeOrder] = {}
        self._lock = threading.Lock()
        
        logger.success(f"SimulatedBroker initialized (Capital: \u20b9{self._cash:,.2f})")

    def place_buy(self, symbol: str, price: float, kelly_fraction: float, 
                  stop_loss: float, take_profit: float, 
                  confidence: float = 0.0, pred_return: float = 0.0) -> OrderRecord:
        
        with self._lock:
            # 1. Margin Check
            equity = self.equity()
            pos_value = equity * kelly_fraction
            if pos_value > self._cash:
                return self._reject(symbol, "BUY", price, "Insufficient Margin")
                
            qty = int(pos_value / price)
            if qty <= 0:
                return self._reject(symbol, "BUY", price, "Qty rounded to zero")

            order_id = self._new_id()
            record = OrderRecord(
                order_id=order_id,
                symbol=symbol,
                side="BUY",
                qty=float(qty),
                order_price=price,
                status="PENDING",
                placed_at=self._now(),
                kelly_fraction=kelly_fraction,
                confidence=confidence,
                pred_return=pred_return
            )
            self._order_map[order_id] = record
            
            # Create exchange order
            ex_order = ExchangeOrder(
                order_id=order_id,
                symbol=symbol,
                side="BUY",
                type="MARKET", # Default for now, can be changed to LIMIT
                price=price,
                qty=float(qty)
            )
            self._ex_order_map[order_id] = ex_order
            
            # Block the margin
            self._cash -= (qty * price)
            
            # Relay to exchange
            self.exchange.place_order(ex_order)
            
            # Synchronize status after exchange placement
            self._sync_order(order_id)
            
            return record

    def place_cover(self, symbol: str, price: float, reason: str = "SIGNAL") -> OrderRecord:
        with self._lock:
            pos = self._open_positions.get(symbol)
            if not pos:
                return self._reject(symbol, "COVER", price, "No position found")
                
            order_id = self._new_id()
            record = OrderRecord(
                order_id=order_id,
                symbol=symbol,
                side="COVER",
                qty=pos.qty,
                order_price=price,
                status="PENDING",
                placed_at=self._now()
            )
            self._order_map[order_id] = record
            
            ex_order = ExchangeOrder(
                order_id=order_id,
                symbol=symbol,
                side="SELL",
                type="MARKET",
                price=price,
                qty=pos.qty
            )
            self._ex_order_map[order_id] = ex_order
            
            # Relay to exchange
            self.exchange.place_order(ex_order)
            self._sync_order(order_id)
            
            return record

    def _sync_order(self, order_id: str):
        """Update OrderRecord from ExchangeOrder results."""
        ex_order = self._ex_order_map[order_id]
        record = self._order_map[order_id]
        
        if ex_order.status == "FILLED":
            record.status = "FILLED"
            record.fill_price = ex_order.price
            record.fill_time = self._now()
            
            # Calculate Angel One charges
            charges = calculate_indian_charges(
                qty=ex_order.qty,
                price=ex_order.price,
                is_buy=(record.side == "BUY"),
                is_intraday=True # Hardcoded for now
            )
            record.brokerage = charges.total
            
            if record.side == "BUY":
                # Create position
                pos = Position(
                    symbol=record.symbol,
                    qty=record.qty,
                    entry_price=record.fill_price,
                    entry_time=record.fill_time,
                    stop_loss=0.0, # SL/TP logic handled by executor usually
                    take_profit=0.0,
                    entry_value=record.qty * record.fill_price,
                    brokerage_in=record.brokerage,
                    current_price=record.fill_price
                )
                self._open_positions[record.symbol] = pos
            else:
                # Close position
                pos = self._open_positions.pop(record.symbol)
                gross_pnl = (record.fill_price - pos.entry_price) * record.qty
                record.pnl = gross_pnl - record.brokerage - pos.brokerage_in
                self._cash += (record.qty * record.fill_price) - record.brokerage
                
        elif ex_order.status == "REJECTED":
            record.status = "REJECTED"
            record.reject_reason = getattr(ex_order, "reject_reason", "Exchange Rejection")
            if record.side == "BUY":
                # Return blocked margin
                self._cash += (record.qty * record.order_price)

    def _reject(self, sym: str, side: str, price: float, reason: str) -> OrderRecord:
        return OrderRecord(
            order_id=self._new_id(),
            symbol=sym,
            side=side,
            qty=0,
            order_price=price,
            status="REJECTED",
            placed_at=self._now(),
            reject_reason=reason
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
        for sym, price in prices.items():
            if sym in self._open_positions:
                self._open_positions[sym].mark(price)

    def print_portfolio(self):
        logger.info(f"SIM: Equity \u20b9{self.equity():,.2f} | Cash \u20b9{self._cash:,.2f}")

    def print_trade_report(self):
        pass

    def get_order(self, order_id: str) -> Optional[OrderRecord]:
        return self._order_map.get(order_id)

    def sync_orders(self):
        """Perform a status check for all pending orders."""
        with self._lock:
            pending_ids = [oid for oid, ord in self._order_map.items() if ord.status == "PENDING"]
            for oid in pending_ids:
                self._sync_order(oid)
