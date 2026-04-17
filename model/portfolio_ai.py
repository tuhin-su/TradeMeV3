"""
model/portfolio_ai.py
=====================
Portfolio-level AI decision layer.

Problem it solves
-----------------
The Engine scores each stock bar independently.  The Executor then acts on
each signal in isolation — it has no idea that HDFCBANK gave a BUY signal
two bars ago, that INFY is already 60% of capital, or that the market is in a
downtrend making new BUYs dangerous.

This module adds the "real trader brain" layer between Engine → Executor:

  [All symbols] → Engine (per-symbol signals)
                → PortfolioAI.decide()
                   • Ranks all BUY candidates by a composite score
                   • Sizes each position correctly vs current equity
                   • Caps total deployed capital
                   • Blocks new buys in adverse market regime
                   • Decides HOLD vs TRIM vs SELL for existing positions
                → [Ranked BUY list with qty] + [Position actions]

Decision output (PortfolioDecision)
-------------------------------------
  buys     : list[BuyOrder]   — ranked, sized, ready to execute
  holds    : list[str]        — symbols to hold (no action)
  sells    : list[SellOrder]  — symbols to close and why
  skipped  : list[str]        — candidates that didn't pass filters
  regime   : str              — "BULL" | "NEUTRAL" | "BEAR"
  deployed : float            — % of equity already in positions
  reasoning: str              — human-readable explanation

Composite BUY score  (the ranking formula)
------------------------------------------
  score = (
      w_conf  * signal.prob_buy         # model confidence
    + w_ret   * clip(pred_ret / 0.05)   # predicted return, norm to 5%
    + w_mtf   * bar["mtf_align"]        # all timeframes agree
    + w_mom   * clip(mom5 / 0.03)       # 5-bar momentum, norm to 3%
    + w_vol   * clip(vol_trend / 2.0)   # volume expansion
    + w_rsid  * rsi_divergence_score    # RSI not overbought
    - w_risk  * volatility_penalty      # penalise high-vol stocks
  )

Position management rules (mirrors real prop-desk playbook)
-----------------------------------------------------------
  HOLD  : unrealised P&L > -0.5%  AND  bars_held < max_hold
  TRIM  : unrealised P&L > +5%   AND  position > 25% of equity  → reduce to 15%
  SELL  : SL/TP hit, OR model flips to SELL ≥2 consecutive bars,
          OR bars_held >= max_hold, OR regime turns BEAR and pos is losing
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from config import cfg
from model.engine import Signal
from utils.logger import Logger

_log = Logger("PortfolioAI")

# ── Decision Constants are now in config.py (cfg.portfolio) ───────────────


# ═══════════════════════════════════════════════════════════════════════════════
#  Data classes
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class BuyOrder:
    symbol:      str
    score:       float          # composite ranking score (0–1)
    confidence:  float
    pred_return: float
    price:       float
    qty:         float          # shares to buy
    position_val: float         # INR value of position
    kelly_frac:  float          # fraction of equity
    suggested_sl: float
    suggested_tp: float
    reason:      str            # human-readable score breakdown


@dataclass
class SellOrder:
    symbol: str
    reason: str                 # "SL_HIT" | "TP_HIT" | "SELL_SIGNAL" | "MAX_HOLD" | "REGIME_BEAR" | "TRIM"
    urgency: str                # "IMMEDIATE" | "NEXT_BAR"


@dataclass
class PortfolioDecision:
    buys:     List[BuyOrder]    = field(default_factory=list)
    holds:    List[str]         = field(default_factory=list)
    sells:    List[SellOrder]   = field(default_factory=list)
    skipped:  List[str]         = field(default_factory=list)
    regime:   str               = "NEUTRAL"
    deployed: float             = 0.0          # fraction of equity in positions
    cash_available: float       = 0.0
    reasoning: str              = ""


# ═══════════════════════════════════════════════════════════════════════════════
#  PortfolioAI
# ═══════════════════════════════════════════════════════════════════════════════

class PortfolioAI:
    """
    Portfolio-level decision engine.

    Usage (from Executor._process_bar or a new batch loop):

        portfolio_ai = PortfolioAI()

        # Collect all signals for this bar-cycle
        signals = {sym: engine.push(bar, broker.equity()) for sym, bar in bars.items()}

        # Get portfolio decision
        decision = portfolio_ai.decide(
            signals        = signals,
            bars           = bars,          # raw bar dicts with indicators
            open_positions = broker.open_positions,
            bars_held      = executor._bars_held,
            current_equity = broker.equity(),
            cash           = broker.cash,
        )

        # Execute
        for sell in decision.sells:
            broker.place_cover(sell.symbol, bars[sell.symbol]["close"], sell.reason)
        for buy in decision.buys:
            broker.place_buy(buy.symbol, buy.price, buy.kelly_frac, ...)
    """

    def __init__(
        self,
        max_positions:    int   = None,
        max_hold_bars:    int   = None,
        max_deploy_pct:   float = None,
        max_single_pct:   float = None,
        min_buy_score:    float = None,
        sell_streak:      int   = None,
        cooldown_bars:    int   = None,
        min_position_inr: float = None,
        min_net_gain_pct: float = None,
    ):
        self.max_positions    = max_positions  or cfg.model.max_positions
        self.max_hold_bars    = max_hold_bars  or cfg.model.hold_bars
        self.max_deploy_pct   = max_deploy_pct or cfg.portfolio.max_deploy_pct
        self.max_single_pct   = max_single_pct or cfg.portfolio.max_single_stock_pct
        self.min_buy_score    = min_buy_score  or cfg.portfolio.min_buy_score
        self.sell_streak      = sell_streak    or cfg.portfolio.sell_signal_streak
        self.cooldown_bars    = cooldown_bars  or cfg.portfolio.cooldown_bars
        self.min_position_inr = min_position_inr or cfg.portfolio.min_position_inr
        self.min_net_gain_pct = min_net_gain_pct or cfg.portfolio.min_net_gain_pct
        self.min_hold_bars    = cfg.model.min_hold_bars
        self.min_hold_conf    = cfg.portfolio.min_hold_confidence

        # Per-symbol state
        self._sell_streak:  Dict[str, int] = {}
        self._cooldown:     Dict[str, int] = {}   # bars remaining before re-entry allowed
        self._global_bar:   int            = 0    # total bars processed (for cooldown countdown)

    # ── Main entry point ──────────────────────────────────────────────────────

    def decide(
        self,
        signals:        Dict[str, Signal],
        bars:           Dict[str, dict],
        open_positions: dict,                   # broker.open_positions
        bars_held:      Dict[str, int],
        current_equity: float,
        cash:           float,
    ) -> PortfolioDecision:
        """
        Produce a full portfolio decision for this bar-cycle.

        Parameters
        ----------
        signals        : {symbol: Signal} from Engine.push() for every symbol.
        bars           : {symbol: bar_dict} raw indicator bars (same cycle).
        open_positions : broker.open_positions dict (Position objects).
        bars_held      : {symbol: int} bars since entry.
        current_equity : broker.equity() at this moment.
        cash           : broker.cash at this moment.
        """
        self._global_bar += 1

        # ── Tick cooldowns (decrement every bar cycle) ────────────────────────
        for sym in list(self._cooldown.keys()):
            self._cooldown[sym] -= 1
            if self._cooldown[sym] <= 0:
                del self._cooldown[sym]
                _log.debug(f"[COOLDOWN] {sym} cooldown expired — re-entry allowed")

        decision = PortfolioDecision()
        decision.cash_available = cash
        decision.deployed = self._deployed_pct(open_positions, current_equity)

        # ── 1. Market regime ─────────────────────────────────────────────────
        decision.regime = self._classify_regime(bars, signals)

        # ── 2. Manage existing positions → generate SELL / HOLD decisions ────
        for sym, pos in list(open_positions.items()):
            bar    = bars.get(sym, {})
            sig    = signals.get(sym)
            held   = bars_held.get(sym, 0)
            price  = float(bar.get("close", pos.current_price))

            sell_reason = self._should_sell(
                sym, pos, sig, bar, held, decision.regime, current_equity
            )
            if sell_reason:
                decision.sells.append(SellOrder(
                    symbol  = sym,
                    reason  = sell_reason,
                    urgency = "IMMEDIATE" if sell_reason in ("SL_HIT", "TP_HIT") else "NEXT_BAR",
                ))
                # Set cooldown so we don't re-enter this symbol immediately
                self._cooldown[sym] = self.cooldown_bars
                _log.info(f"[SELL] {sym}  reason={sell_reason}  price=₹{price:.2f}  "
                          f"unreal={pos.unrealised_pct*100:.2f}%  "
                          f"cooldown={self.cooldown_bars} bars")
            else:
                decision.holds.append(sym)

        # ── 3. Score BUY candidates ───────────────────────────────────────────
        already_holding = set(open_positions.keys())
        candidates: List[Tuple[float, BuyOrder]] = []

        for sym, sig in signals.items():
            if sym in already_holding:
                continue
            bar = bars.get(sym, {})

            # Update SELL streak counter
            if sig.action == "SELL":
                self._sell_streak[sym] = self._sell_streak.get(sym, 0) + 1
            else:
                self._sell_streak[sym] = 0

            if not sig.executable:
                decision.skipped.append(sym)
                continue

            # ── Cooldown gate: don't re-enter too soon after exit ─────────────
            if sym in self._cooldown:
                decision.skipped.append(sym)
                _log.info(f"[SKIP] {sym:<10} | Cooldown active ({self._cooldown[sym]} bars left)")
                continue

            # ── Net-gain gate: skip if expected profit < round-trip costs ─────
            net_expected = sig.pred_return - cfg.portfolio.brokerage_roundtrip
            if net_expected < self.min_net_gain_pct:
                decision.skipped.append(sym)
                _log.info(
                    f"[SKIP] {sym:<10} | Net gain too low ({net_expected*100:.2f}%) < "
                    f"min={self.min_net_gain_pct*100:.2f}% (pred={sig.pred_return*100:.2f}%)"
                )
                continue

            score, breakdown = self._score_candidate(sig, bar)
            if score < self.min_buy_score:
                # ── NEUTRAL Regime Override ──
                # If regime is NEUTRAL, we loosen the confidence gate from 0.35 to 0.30
                # to allow more trades in sideways markets.
                if decision.regime == "NEUTRAL" and sig.prob_buy >= 0.30:
                    _log.info(f"[OVERRIDE] {sym:<10} | Score {score:.3f} low, but Neutral entry allowed (conf {sig.prob_buy:.2f})")
                else:
                    decision.skipped.append(sym)
                    _log.info(f"[SKIP] {sym:<10} | Composite score low ({score:.3f}) < min={self.min_buy_score}")
                    continue

            # Block new buys in BEAR regime unless score is very high
            if decision.regime == "BEAR" and score < 0.65:
                decision.skipped.append(sym)
                _log.info(f"[SKIP] {sym:<10} | BEAR regime block (score {score:.3f} < 0.65)")
                continue

            # Size the position
            kelly_frac, qty, pos_val = self._size_position(
                sig, bar, score, current_equity, cash, decision.deployed
            )
            if qty <= 0:
                decision.skipped.append(sym)
                _log.info(
                    f"[SKIP] {sym:<10} | Position size below minimum (₹{self.min_position_inr:,.0f} floor)"
                )
                continue

            buy = BuyOrder(
                symbol       = sym,
                score        = round(score, 4),
                confidence   = sig.confidence,
                pred_return  = sig.pred_return,
                price        = float(bar.get("close", sig.close)),
                qty          = round(qty, 4),
                position_val = round(pos_val, 2),
                kelly_frac   = round(kelly_frac, 4),
                suggested_sl = sig.suggested_sl,
                suggested_tp = sig.suggested_tp,
                reason       = breakdown,
            )
            candidates.append((score, buy))

        # ── 4. Rank candidates, respect position & capital limits ─────────────
        candidates.sort(key=lambda x: x[0], reverse=True)

        # Under-utilization warning: if deployed < 30% and there are candidates,
        # log it so operator can tune thresholds
        if decision.deployed < 0.30 and candidates:
            _log.info(
                f"[UTIL] Deployed={decision.deployed:.1%} < 30% with "
                f"{len(candidates)} candidates — consider lowering min_buy_score"
            )

        slots_free     = self.max_positions - len(open_positions) + len(decision.sells)
        cash_remaining = cash
        deployed_now   = decision.deployed

        for score, buy in candidates:
            if len(decision.buys) >= slots_free:
                decision.skipped.append(buy.symbol)
                continue
            if deployed_now + (buy.position_val / current_equity) > self.max_deploy_pct:
                decision.skipped.append(buy.symbol)
                _log.info(f"[SKIP] {buy.symbol:<10} | Portfolio capacity reached (deployed={deployed_now:.1%})")
                continue
            if buy.position_val > cash_remaining:
                decision.skipped.append(buy.symbol)
                _log.info(f"[SKIP] {buy.symbol:<10} | Insufficient cash (need ₹{buy.position_val:,.0f})")
                continue

            decision.buys.append(buy)
            cash_remaining -= buy.position_val
            deployed_now   += buy.position_val / current_equity

        # ── 5. Build reasoning summary ────────────────────────────────────────
        decision.reasoning = self._summarise(decision, current_equity, cash)
        self._log_decision(decision)
        return decision

    # ── Sell logic ────────────────────────────────────────────────────────────

    def _should_sell(
        self,
        sym: str,
        pos,                      # FakeBroker Position
        sig: Optional[Signal],
        bar: dict,
        bars_held: int,
        regime: str,
        equity: float,
    ) -> Optional[str]:
        """Return sell reason string, or None to hold."""
        price = float(bar.get("close", pos.current_price or pos.entry_price))
        pos.mark(price)

        # 1. Hard stops (Emergency Only)
        if price <= pos.stop_loss:
            return "SL_HIT"
        if price >= pos.take_profit:
            return "TP_HIT"

        # 2. Max hold time
        if bars_held >= self.max_hold_bars:
            return "MAX_HOLD"

        # 3. AI-DRIVEN DYNAMIC EXITS (Alpha Exit)
        if sig:
            # Rule A: Negative Momentum Prediction
            # Exit if model predicts a significant drop even if we are still in profit
            if sig.pred_return < -0.001 and pos.unrealised_pct > -0.003:
                return "AI_NEG_MOMENTUM"

            # Rule B: Confidence Decay (Profit Booking)
            # If we have a profit > 0.2% and AI confidence drops below floor, secure the bag.
            if pos.unrealised_pct > 0.002 and sig.prob_buy < self.min_hold_conf:
                return "AI_PROFIT_PROTECT"

        # 4. VOLATILITY TRAILING STOP (Trailing SL)
        # Uses ATR to follow the price up. ATR-based exit is more robust than hard %.
        atr = float(bar.get("atr_14", 0))
        if atr > 0:
            # ── Hold Pacing Guard ──
            # Only activate trailing stop after 5 bars to survive initial entry noise
            if bars_held >= 5:
                # Exit if price drops more than 3.0x ATR from the peak price
                # This allows the stock "room to breathe" while locking in runners
                if price < (pos.high_price - 3.0 * atr):
                    return "VOL_TRAILING_STOP"

        # 5. Reality Guard: Inertia (Min Hold Bars)
        if bars_held < self.min_hold_bars:
            return None

        # 6. Consecutive SELL signals from model
        if sig and sig.action == "SELL":
            if sig.prob_buy < self.min_hold_conf:
                streak = self._sell_streak.get(sym, 0) + 1
                self._sell_streak[sym] = streak
                if streak >= self.sell_streak:
                    return "SELL_SIGNAL"
            else:
                self._sell_streak[sym] = 0
        else:
            self._sell_streak[sym] = 0

        # 7. Regime-based exit: BEAR market + losing position
        if regime == "BEAR" and pos.unrealised_pct < -0.005:
            return "REGIME_BEAR"

        # Trim oversized winners
        if (pos.market_value() / equity) > self.max_single_pct and pos.unrealised_pct > 0.05:
            return "TRIM"

        return None

    # ── Scoring ───────────────────────────────────────────────────────────────

    def _score_candidate(self, sig: Signal, bar: dict) -> Tuple[float, str]:
        """
        Compute composite score (0–1) and a readable breakdown string.
        """
        # Component 1: model BUY probability
        s_conf = sig.prob_buy

        # Component 2: predicted return (normalised to 5% target)
        s_ret  = min(sig.pred_return / 0.05, 1.0) if sig.pred_return > 0 else 0.0

        # Component 3: multi-timeframe alignment
        s_mtf  = float(bar.get("mtf_align", 0))

        # Component 4: 5-bar momentum (normalised to 3%)
        mom5   = float(bar.get("momentum_pct_5", 0))
        s_mom  = min(max(mom5 / 0.03, 0.0), 1.0)

        # Component 5: volume expansion
        vol_tr = float(bar.get("vol_trend", 1.0))
        s_vol  = min(vol_tr / 2.0, 1.0)

        # Component 6: RSI not overbought
        rsi    = float(bar.get("rsi", 50))
        if rsi >= cfg.portfolio.rsi_overbought:
            s_rsi = 0.0
        elif rsi <= cfg.portfolio.rsi_oversold:
            s_rsi = 1.0   # oversold → attractive entry
        else:
            s_rsi = 1.0 - (rsi - cfg.portfolio.rsi_oversold) / (cfg.portfolio.rsi_overbought - cfg.portfolio.rsi_oversold)

        # Component 7: volatility penalty (high vol = higher risk)
        vol20  = float(bar.get("volatility_20", 0.01))
        s_risk = min(vol20 / 0.04, 1.0)   # normalised: 4% daily vol = max penalty

        score = (
              cfg.portfolio.w_conf * s_conf
            + cfg.portfolio.w_ret  * s_ret
            + cfg.portfolio.w_mtf  * s_mtf
            + cfg.portfolio.w_mom  * s_mom
            + cfg.portfolio.w_vol  * s_vol
            + cfg.portfolio.w_rsid * s_rsi
            - cfg.portfolio.w_risk * s_risk
        )
        score = float(np.clip(score, 0.0, 1.0))

        breakdown = (
            f"score={score:.3f} "
            f"[conf={s_conf:.2f} ret={s_ret:.2f} mtf={s_mtf:.0f} "
            f"mom={s_mom:.2f} vol={s_vol:.2f} rsi={s_rsi:.2f} risk=-{s_risk:.2f}]"
        )
        return score, breakdown

    # ── Sizing ────────────────────────────────────────────────────────────────

    def _size_position(
        self,
        sig:    Signal,
        bar:    dict,
        score:  float,
        equity: float,
        cash:   float,
        deployed: float,
    ) -> Tuple[float, float, float]:
        """
        Return (kelly_fraction, qty_shares, position_value_INR).

        Sizing logic:
          1. Base Kelly fraction from signal
          2. Scale by composite score (high score → bigger position)
          3. Cap at max_single_pct of equity
          4. Cap at available cash
          5. Ensure minimum position size (₹500)
        """
        price = float(bar.get("close", sig.close))
        if price <= 0:
            return 0.0, 0.0, 0.0

        # ── Conviction-scaled Kelly ───────────────────────────────────────────
        # Map score linearly between two bands:
        #   LOW_CONVICTION_SCORE (cfg.portfolio.low_conviction_score) → 50% of Kelly
        #   HIGH_CONVICTION_SCORE (cfg.portfolio.high_conviction_score) → 100% of Kelly
        #   Above HIGH_CONVICTION → up to 120% of Kelly (capped by max_single_pct)
        base_frac = sig.kelly_fraction
        score_range = cfg.portfolio.high_conviction_score - cfg.portfolio.low_conviction_score
        if score >= cfg.portfolio.high_conviction_score:
            scale = 1.0 + (score - cfg.portfolio.high_conviction_score) / (1.0 - cfg.portfolio.high_conviction_score) * 0.20
        else:
            scale = 0.50 + (score - cfg.portfolio.low_conviction_score) / score_range * 0.50
        scale = float(np.clip(scale, 0.50, 1.20))

        frac = float(np.clip(base_frac * scale, 0.0, self.max_single_pct))

        # ── Target utilization cap ────────────────────────────────────────────
        # If we're already near TARGET_DEPLOY_PCT, reduce new positions
        # so we don't dump all capital into a single burst of signals.
        remaining_budget = max(cfg.portfolio.target_deploy_pct - deployed, 0.0)
        
        frac = min(frac, remaining_budget, self.max_single_pct)

        pos_val = equity * frac
        # Hard floor: never open a trade smaller than MIN_POSITION_INR
        if pos_val < self.min_position_inr:
            return 0.0, 0.0, 0.0

        # Never spend more than available cash (leave 0.2% buffer for brokerage)
        pos_val = min(pos_val, cash * 0.998)
        if pos_val < self.min_position_inr:
            return 0.0, 0.0, 0.0

        qty = pos_val / price
        return round(frac, 5), round(qty, 4), round(pos_val, 2)

    # ── Regime ────────────────────────────────────────────────────────────────

    def _classify_regime(
        self,
        bars:    Dict[str, dict],
        signals: Dict[str, Signal],
    ) -> str:
        """
        Classify current market regime from available bar data.

        Uses:
          - nifty_return (average across symbols)
          - ADX strength
          - Fraction of symbols with BUY vs SELL signals
        """
        nifty_rets = [float(b.get("nifty_return", 0)) for b in bars.values() if b]
        adxs       = [float(b.get("adx", 20))          for b in bars.values() if b]

        avg_nifty  = float(np.mean(nifty_rets)) if nifty_rets else 0.0
        avg_adx    = float(np.mean(adxs))       if adxs       else 20.0

        n_buy  = sum(1 for s in signals.values() if s.action == "BUY")
        n_sell = sum(1 for s in signals.values() if s.action == "SELL")
        n_total = max(len(signals), 1)

        bull_breadth = n_buy  / n_total   # % stocks with BUY signal
        bear_breadth = n_sell / n_total   # % stocks with SELL signal

        if avg_nifty >= cfg.portfolio.bull_nifty_threshold and avg_adx >= cfg.portfolio.bull_adx_min and bull_breadth >= 0.4:
            return "BULL"
        if avg_nifty <= cfg.portfolio.bear_nifty_threshold or bear_breadth >= 0.5:
            return "BEAR"
        return "NEUTRAL"

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _deployed_pct(self, open_positions: dict, equity: float) -> float:
        if equity <= 0:
            return 0.0
        mv = sum(p.market_value() for p in open_positions.values())
        return mv / equity

    def _summarise(self, d: PortfolioDecision, equity: float, cash: float) -> str:
        cooldown_info = (
            "  Cooldown: " + " ".join(f"{s}({n}b)" for s, n in self._cooldown.items())
            if self._cooldown else ""
        )
        lines = [
            f"Regime={d.regime}  Deployed={d.deployed:.1%}  "
            f"Cash=₹{cash:,.0f}  Equity=₹{equity:,.0f}{cooldown_info}",
        ]
        if d.buys:
            lines.append(f"BUY ({len(d.buys)}): " + "  ".join(
                f"{b.symbol}@₹{b.price:.0f} qty={b.qty:.1f} score={b.score:.3f}"
                for b in d.buys
            ))
        if d.sells:
            lines.append(f"SELL ({len(d.sells)}): " + "  ".join(
                f"{s.symbol}({s.reason})" for s in d.sells
            ))
        if d.holds:
            lines.append(f"HOLD ({len(d.holds)}): " + " ".join(d.holds))
        if d.skipped:
            lines.append(f"SKIP ({len(d.skipped)}): " + " ".join(d.skipped))
        return "\n".join(lines)

    def _log_decision(self, d: PortfolioDecision):
        regime_icon = {"BULL": "🟢", "NEUTRAL": "🟡", "BEAR": "🔴"}.get(d.regime, "⚪")
        _log.info(
            f"{regime_icon} Regime={d.regime}  "
            f"Deployed={d.deployed:.1%}  "
            f"BUY={len(d.buys)}  SELL={len(d.sells)}  "
            f"HOLD={len(d.holds)}  SKIP={len(d.skipped)}"
        )
        for b in d.buys:
            _log.success(
                f"  ✅ BUY  {b.symbol:<12}  qty={b.qty:.2f}  "
                f"₹{b.position_val:,.0f}  score={b.score:.3f}  {b.reason}"
            )
        for s in d.sells:
            _log.info(f"  📤 SELL {s.symbol:<12}  {s.reason}  [{s.urgency}]")