"""
engine/order_book.py
====================
Synthetic L2 Order Book generator.
Estimates spread and depth from OHLCV bars.
"""

import random
from dataclasses import dataclass, field
from typing import List, Dict

@dataclass
class Level:
    price: float
    qty: float

@dataclass
class OrderBook:
    symbol: str
    bids: List[Level] = field(default_factory=list)
    asks: List[Level] = field(default_factory=list)
    
    @property
    def mid_price(self) -> float:
        if not self.bids or not self.asks:
            return 0.0
        return (self.bids[0].price + self.asks[0].price) / 2.0
        
    @property
    def spread(self) -> float:
        if not self.bids or not self.asks:
            return 0.0
        return self.asks[0].price - self.bids[0].price

def generate_synthetic_book(
    symbol: str, 
    close_price: float, 
    atr: float, 
    avg_volume_per_bar: float,
    depth: int = 5,
    tick_size: float = 0.05
) -> OrderBook:
    """
    Generate a realistic 5-level order book.
    - Spread is ~0.02% - 0.1% of price based on ATR.
    - Liquidity is distributed across levels.
    """
    # spread_pct = max(0.0002, min(0.002, atr / close_price))
    spread_ticks = max(1, int((close_price * 0.0005) / tick_size))
    
    best_bid = round(round((close_price - (spread_ticks * tick_size / 2)) / tick_size) * tick_size, 2)
    best_ask = round(best_bid + (spread_ticks * tick_size), 2)
    
    # Ensure they don't cross
    if best_bid >= best_ask:
        best_ask = best_bid + tick_size
        
    bids = []
    asks = []
    
    # Distribute ~10% of bar volume across the top 5 levels
    level_vol = (avg_volume_per_bar * 0.1) / depth
    
    for i in range(depth):
        # Add some random jitter to volume
        v_jitter = random.uniform(0.5, 1.5)
        
        bids.append(Level(
            price=round(best_bid - (i * tick_size), 2),
            qty=int(level_vol * v_jitter)
        ))
        
        asks.append(Level(
            price=round(best_ask + (i * tick_size), 2),
            qty=int(level_vol * v_jitter)
        ))
        
    return OrderBook(symbol=symbol, bids=bids, asks=asks)

def consume_liquidity(book: OrderBook, side: str, qty: float) -> List[tuple]:
    """
    Consume liquidity from the book. Returns list of (price, filled_qty).
    Updates the book object.
    """
    fills = []
    remaining = qty
    
    target_levels = book.asks if side == "BUY" else book.bids
    
    while remaining > 0 and target_levels:
        level = target_levels[0]
        fill_qty = min(remaining, level.qty)
        
        fills.append((level.price, fill_qty))
        level.qty -= fill_qty
        remaining -= fill_qty
        
        if level.qty <= 0:
            target_levels.pop(0)
            
    return fills
