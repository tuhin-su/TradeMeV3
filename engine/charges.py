"""
engine/charges.py
=================
Precision calculator for Indian stock market charges (Angel One / NSE).

Statutory rates as per SEBI & NSE circulars (FY 2024-25):
  - Brokerage:        ₹20 flat OR 0.03% per executed order (intraday, lower wins)
  - STT:              0.025% on sell-side only (intraday equity)
  - NSE exchange fee: 0.00297% (NSE circular: ₹2.97 per lakh)
  - IPFT:             ₹1 per crore (NSE Investor Protection Fund)
  - GST:              18% on (brokerage + exchange fees + IPFT)
  - SEBI fees:        ₹10 per crore = 0.0001%
  - Stamp duty:       0.003% on buy-side only (Finance Act 2019)

Full round-trip cost for a ₹1,00,000 intraday trade:
  Buy leg:  brokerage ₹20 + stamp ₹3 + exchange ₹2.97 + GST ₹4.13 + SEBI ₹0.10 = ₹30.20
  Sell leg: brokerage ₹20 + STT ₹25 + exchange ₹2.97 + GST ₹4.13 + SEBI ₹0.10  = ₹52.20
  Total:    ₹82.40  (~0.082% round-trip)
"""

from dataclasses import dataclass


@dataclass
class TradeCharges:
    brokerage:           float
    stt:                 float
    exchange_fees:       float
    gst:                 float
    sebi_fees:           float
    stamp_duty:          float
    ipft:                float
    total:               float

    def breakdown(self) -> str:
        return (
            f"brok=₹{self.brokerage:.2f}  stt=₹{self.stt:.2f}  "
            f"exch=₹{self.exchange_fees:.2f}  gst=₹{self.gst:.2f}  "
            f"sebi=₹{self.sebi_fees:.2f}  stamp=₹{self.stamp_duty:.2f}  "
            f"ipft=₹{self.ipft:.2f}  | total=₹{self.total:.2f}"
        )


def calculate_indian_charges(
    qty: float,
    price: float,
    is_buy: bool,
    is_intraday: bool = True,
) -> TradeCharges:
    """
    Calculate ALL statutory charges for an NSE equity trade.

    Parameters
    ----------
    qty         : Number of shares.
    price       : Fill price per share.
    is_buy      : True for buy leg, False for sell/cover leg.
    is_intraday : True for MIS/intraday, False for CNC/delivery.

    Returns
    -------
    TradeCharges dataclass with every charge component and total.
    """
    turnover = qty * price

    # ── 1. Brokerage ────────────────────────────────────────────────────────
    if is_intraday:
        brokerage = min(20.0, turnover * 0.0003)  # ₹20 flat or 0.03%
    else:
        brokerage = 0.0  # Delivery is free on Angel One / Zerodha

    # ── 2. STT (Securities Transaction Tax) ─────────────────────────────────
    # Intraday equity: 0.025% on sell side only
    # Delivery equity: 0.1% on both sides
    if is_intraday:
        stt = turnover * 0.00025 if not is_buy else 0.0
    else:
        stt = turnover * 0.001

    # ── 3. NSE Exchange Transaction Charges ─────────────────────────────────
    # NSE: ₹2.97 per lakh = 0.00297%  (effective rate after SEBI rounding)
    exchange_fees = turnover * 0.0000297

    # ── 4. IPFT (Investor Protection Fund Trust) ─────────────────────────────
    # NSE: ₹1 per crore = 0.000001%
    ipft = turnover * 0.00000001

    # ── 5. GST ───────────────────────────────────────────────────────────────
    # 18% on (brokerage + exchange_fees + ipft)
    gst = (brokerage + exchange_fees + ipft) * 0.18

    # ── 6. SEBI Regulatory Fee ───────────────────────────────────────────────
    # ₹10 per crore = 0.000001%
    sebi_fees = turnover * 0.0000001

    # ── 7. Stamp Duty ────────────────────────────────────────────────────────
    # Finance Act 2019: applies on buy side only
    # Intraday: 0.003%,  Delivery: 0.015%
    if is_buy:
        stamp_duty = turnover * (0.00003 if is_intraday else 0.00015)
    else:
        stamp_duty = 0.0

    total = brokerage + stt + exchange_fees + ipft + gst + sebi_fees + stamp_duty

    return TradeCharges(
        brokerage=round(brokerage,    4),
        stt=round(stt,                4),
        exchange_fees=round(exchange_fees, 4),
        gst=round(gst,                4),
        sebi_fees=round(sebi_fees,    4),
        stamp_duty=round(stamp_duty,  4),
        ipft=round(ipft,              6),
        total=round(total,            4),
    )
