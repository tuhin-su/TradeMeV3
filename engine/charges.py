"""
engine/charges.py
=================
Precision calculator for Indian stock market charges (Angel One style).
Calculates Brokerage, STT, Transaction Charges, GST, SEBI fees, and Stamp Duty.
"""

from dataclasses import dataclass
from config import cfg

@dataclass
class TradeCharges:
    brokerage: float
    stt: float
    transaction_charges: float
    gst: float
    sebi_fees: float
    stamp_duty: float
    total: float

def calculate_indian_charges(
    qty: float, 
    price: float, 
    is_buy: bool, 
    is_intraday: bool = True
) -> TradeCharges:
    """
    Calculate all taxes and fees for an equity trade in India.
    Based on standard NSE/Angel One rates as of 2024.
    """
    turnover = qty * price
    
    # 1. Brokerage
    # Angel One: ₹20 per executed order or 0.25% (whichever is lower) for Intraday.
    # Delivery is usually ₹0.
    if is_intraday:
        brokerage = min(20.0, turnover * 0.0003) # Using a small % or flat ₹20
    else:
        brokerage = 0.0 # Delivery is free on Angel One
        
    # 2. STT (Securities Transaction Tax)
    # Intraday: 0.025% on Sell side only.
    # Delivery: 0.1% on Both Buy and Sell sides.
    stt = 0.0
    if is_intraday:
        if not is_buy:
            stt = turnover * 0.00025
    else:
        stt = turnover * 0.001
        
    # 3. Transaction Charges (NSE: 0.00322% / BSE: 0.00375%)
    exch_fees = turnover * 0.0000325 # approx 0.00325%
    
    # 4. GST (18% on Brokerage + Transaction Charges)
    gst = (brokerage + exch_fees) * 0.18
    
    # 5. SEBI Charges (₹10 per Crore)
    sebi_fees = turnover * 0.0000001
    
    # 6. Stamp Duty (on buy side only)
    # Delivery: 0.015%, Intraday: 0.003%
    stamp_duty = 0.0
    if is_buy:
        if is_intraday:
            stamp_duty = turnover * 0.00003
        else:
            stamp_duty = turnover * 0.00015
            
    total = brokerage + stt + exch_fees + gst + sebi_fees + stamp_duty
    
    return TradeCharges(
        brokerage=round(brokerage, 2),
        stt=round(stt, 2),
        transaction_charges=round(exch_fees, 2),
        gst=round(gst, 2),
        sebi_fees=round(sebi_fees, 2),
        stamp_duty=round(stamp_duty, 2),
        total=round(total, 2)
    )
