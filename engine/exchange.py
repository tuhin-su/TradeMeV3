"""
engine/exchange.py
==================
The Matching Engine. Handles order books, matching, and price discovery.
"""

from typing import Dict, List, Optional
from datetime import datetime
import time
import random
from dataclasses import dataclass, field

from engine.order_book import OrderBook, Level, generate_synthetic_book, consume_liquidity
from engine.charges import calculate_indian_charges
from adapters.broker import OrderRecord
from utils.logger import Logger
from config import cfg

logger = Logger("Exchange")

@dataclass
class ExchangeOrder:
    order_id: str
    symbol: str
    side: str # BUY/SELL
    type: str # MARKET/LIMIT
    price: float
    qty: float
    filled_qty: float = 0.0
    status: str = "PENDING"
    created_at: float = field(default_factory=time.time)

class Exchange:
    """
    Simulation of a stock exchange (NSE).
    """
    def __init__(self):
        self.books: Dict[str, OrderBook] = {}
        self.pending_orders: List[ExchangeOrder] = []
        self.pending_market_orders: List[ExchangeOrder] = []
        self.filled_orders: List[ExchangeOrder] = []
        
        self.tick_size = cfg.model.tick_size
        self.market_impact_k = cfg.sim.market_impact_k
        
    def update_market_stats(self, sym: str, close: float, atr: float, volume: float):
        """
        Refresh the synthetic order book based on the latest bar.
        """
        self.books[sym] = generate_synthetic_book(
            symbol=sym,
            close_price=close,
            atr=atr,
            avg_volume_per_bar=volume,
            depth=cfg.sim.order_book_depth,
            tick_size=self.tick_size
        )
        # 1. Execute market orders placed in PREVIOUS cycle using NEW book
        market_to_execute = self.pending_market_orders[:]
        self.pending_market_orders.clear()
        for order in market_to_execute:
            self._execute_market(order)
            self.filled_orders.append(order)

        # 2. Match limit orders
        self._match_orders(sym)

    def place_order(self, order: ExchangeOrder):
        """
        Place an order into the exchange.
        """
        # Apply incoming latency
        latency = random.randint(cfg.sim.latency_min_ms, cfg.sim.latency_max_ms) / 1000.0
        time.sleep(latency)
        
        if order.type == "MARKET":
            # For next-bar fill, we queue and execute on update_market_stats
            self.pending_market_orders.append(order)
        else:
            self.pending_orders.append(order)
            self._match_orders(order.symbol)
            
    def _execute_market(self, order: ExchangeOrder):
        book = self.books.get(order.symbol)
        if not book:
            order.status = "REJECTED"
            order.reject_reason = "No market data"
            return
            
        side_to_consume = "BUY" if order.side == "BUY" else "SELL"
        fills = consume_liquidity(book, side_to_consume, order.qty)
        
        total_filled = sum(f[1] for f in fills)
        if total_filled > 0:
            avg_price = sum(f[0] * f[1] for f in fills) / total_filled
            order.filled_qty = total_filled
            order.price = avg_price
            order.status = "FILLED"
            
            # Application of Market Impact: Shift mid price
            impact = (total_filled / (sum(l.qty for l in book.asks) + 1)) * self.market_impact_k
            # (Very basic impact model)
            
            logger.info(f"EXCHANGE: Market Order {order.order_id} FILLED {total_filled} @ {avg_price:.2f}")
        else:
            order.status = "REJECTED"
            order.reject_reason = "No liquidity"

    def _match_orders(self, symbol: str):
        """
        Match pending limit orders against the current book.
        """
        book = self.books.get(symbol)
        if not book: return
        
        to_remove = []
        for order in self.pending_orders:
            if order.symbol != symbol: continue
            
            # Simple matching: If price crosses, fill it.
            # In real FIFO, we'd need a queue position.
            can_fill = False
            fill_price = order.price
            
            if order.side == "BUY" and book.asks[0].price <= order.price:
                can_fill = True
                fill_price = book.asks[0].price
            elif order.side == "SELL" and book.bids[0].price >= order.price:
                can_fill = True
                fill_price = book.bids[0].price
                
            if can_fill:
                # For simulation simplicity, we assume full fill if it hits
                order.filled_qty = order.qty
                order.status = "FILLED"
                order.price = fill_price
                to_remove.append(order)
                
        for o in to_remove:
            if o in self.pending_orders:
                self.pending_orders.remove(o)
                self.filled_orders.append(o)
