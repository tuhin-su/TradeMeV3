"""
Engine.py
=========
Live Signal Engine for the High-Profit LightGBM Trading AI.

Responsibilities
----------------
  • Load the trained classifier  (lgbm_highprofit_clf.txt)
  • Load the trained regressor   (lgbm_highprofit_reg.txt)
  • Accept a raw market bar as a dict / DataFrame row / DataFrame (batch)
  • Apply the identical feature-engineering pipeline used during training
  • Produce a structured Signal for every input bar
  • Compute Kelly-fraction position size so the Executor can act immediately
  • Never import the training pipeline classes – self-contained for production

Signal output schema
--------------------
  {
      "symbol":          str,          # e.g. "RELIANCE"
      "datetime":        str,          # ISO-8601 UTC
      "action":          "BUY" | "SELL" | "HOLD",
      "executable":      bool,         # True only when all gates pass
      "close":           float,        # current bar close price
      "confidence":      float,        # max softmax probability  (0–1)
      "pred_return":     float,        # regressor's 5-bar return estimate
      "prob_sell":       float,        # P(SELL)
      "prob_hold":       float,        # P(HOLD)
      "prob_buy":        float,        # P(BUY)
      "kelly_fraction":  float,        # suggested position size (fraction of balance)
      "suggested_sl":    float,        # absolute stop-loss price
      "suggested_tp":    float,        # absolute take-profit price
      "reason":          str,          # human-readable gate explanation
  }

Usage examples
--------------
  # ── Single bar (dict) ────────────────────────────────────────────────────
  from Engine import Engine
  engine = Engine()
  signal = engine.predict(bar_dict)
  if signal["executable"]:
      executor.place_order(signal)

  # ── Batch (DataFrame) ────────────────────────────────────────────────────
  signals_df = engine.predict_batch(df)

  # ── Rolling window helper (keeps last N bars per symbol internally) ───────
  engine.push(bar_dict)            # feed one bar at a time
  signal = engine.latest("INFY")  # get latest signal for a symbol
"""

from __future__ import annotations

import os
import logging
import warnings
from collections import deque
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Dict, List, Optional
from utils.logger import Logger

import numpy as np
import pandas as pd
import lightgbm as lgb
import joblib

warnings.filterwarnings("ignore")

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [%(levelname)s]  %(name)s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("Engine")


# ═══════════════════════════════════════════════════════════════════════════════
#  Signal dataclass
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class Signal:
    """
    Structured output produced by the Engine for every input bar.
    The Executor should inspect `executable` before acting.
    """
    # ── Identity ─────────────────────────────────────────────────────────────
    symbol:         str
    datetime:       str
    action:         str           # "BUY" | "SELL" | "HOLD"
    executable:     bool          # True = all gates cleared, Executor should act

    # ── Price ─────────────────────────────────────────────────────────────────
    close:          float

    # ── Model output ──────────────────────────────────────────────────────────
    confidence:     float         # max softmax probability
    pred_return:    float         # regressor estimate of 5-bar forward return
    prob_sell:      float
    prob_hold:      float
    prob_buy:       float

    # ── Execution parameters (pre-computed for Executor) ──────────────────────
    kelly_fraction: float         # fraction of current balance to deploy
    suggested_sl:   float         # entry * (1 + STOP_LOSS)
    suggested_tp:   float         # entry * (1 + TAKE_PROFIT)

    # ── Diagnostics ───────────────────────────────────────────────────────────
    reason:         str           # why executable=True/False

    def to_dict(self) -> dict:
        return asdict(self)

    def __str__(self) -> str:
        flag = "✅ EXECUTE" if self.executable else "⏸  SKIP   "
        return (
            f"{flag}  {self.symbol:<12}  {self.datetime[:10]}  "
            f"action={self.action:<4}  close={self.close:.2f}  "
            f"conf={self.confidence*100:.1f}%  "
            f"pred_ret={self.pred_return*100:.2f}%  "
            f"kelly={self.kelly_fraction*100:.1f}%  "
            f"SL={self.suggested_sl:.2f}  TP={self.suggested_tp:.2f}  "
            f"| {self.reason}"
        )


# ═══════════════════════════════════════════════════════════════════════════════
#  Engine
# ═══════════════════════════════════════════════════════════════════════════════

class Engine:
    """
    Production inference engine.  Loads both trained LightGBM models and
    converts raw market bars into actionable Signal objects.

    Parameters
    ----------
    clf_path : str
        Path to the saved classifier model file.
    reg_path : str
        Path to the saved regressor model file.
    known_symbols : list[str]
        Symbols the model was trained on.  Used to build one-hot columns.
        Defaults to the 5 NSE stocks from training.
    confidence_gate : float
        Minimum max-class probability required to mark a signal executable.
    pred_return_gate : float
        Minimum predicted 5-bar return required for a BUY signal to be executable.
    stop_loss : float
        Stop-loss offset (negative, e.g. -0.03 = -3%).
    take_profit : float
        Take-profit offset (positive, e.g. 0.08 = +8%).
    kelly_fraction : float
        Fractional Kelly multiplier applied to raw Kelly formula.
    max_position_pct : float
        Hard cap on position size as fraction of balance.
    window : int
        Number of historical bars kept per symbol for rolling-feature computation.
        Must be >= 20 (the longest rolling window used in feature engineering).
    """

    # ── Feature lists (must mirror data_loader.py exactly) ───────────────────
    BASE_FEATURES: List[str] = [
        "close_ma_5_ratio", "close_ma_10_ratio", "close_ma_20_ratio", "close_ma_50_ratio",
        "ma_ratio", "price_vs_vwap",
        "return", "log_return", "relative_return",
        "momentum_pct_3", "momentum_pct_5", "momentum_pct_10",
        "rsi", "rsi_15m", "rsi_1h",
        "macd_pct", "macd_signal_pct", "macd_pct_15m", "macd_pct_1h",
        "volatility_5", "volatility_10", "volatility_20",
        "atr_14", "bb_width_pct", "gap", "gap_pct",
        "vol_ratio", "volume_spike",
        "adx", "trend_strength", "nifty_trend",
        "trend", "trend_15m", "trend_1h",
        "close_to_high", "close_to_low", "body_pct", "range_pct",
        "hour", "day", "nifty_return",
    ]
    EXTRA_FEATURES: List[str] = [
        "return_regime", "vol_adj_mom_5", "vol_adj_mom_10",
        "rsi_divergence", "macd_cross", "vwap_atr_dist",
        "bb_squeeze", "vol_trend", "candle_score", "mtf_align",
    ]
    DEFAULT_SYMBOLS: List[str] = [
        "HDFCBANK", "ICICIBANK", "INFY", "RELIANCE", "TCS",
    ]
    CLASS_NAMES: List[str] = ["SELL", "HOLD", "BUY"]
    # Class index mapping
    IDX_SELL = 0
    IDX_HOLD = 1
    IDX_BUY  = 2

    # ── Constructor ───────────────────────────────────────────────────────────
    def __init__(
        self,
        clf_path:          str   = "lgbm_highprofit_clf.txt",
        reg_path:          str   = "lgbm_highprofit_reg.txt",
        package_path:      Optional[str] = None, # Path to a .pkg binary bundle
        known_symbols:     Optional[List[str]] = None,
        confidence_gate:   float = 0.30,
        pred_return_gate:  float = 0.010,
        stop_loss:         float = -0.03,
        take_profit:       float = 0.08,
        kelly_fraction:    float = 0.30,
        max_position_pct:  float = 0.20,
        window:            int   = 25,
    ):
        self.clf_path         = clf_path
        self.reg_path         = reg_path
        self.package_path     = package_path
        self.known_symbols    = known_symbols or self.DEFAULT_SYMBOLS
        self.confidence_gate  = confidence_gate
        self.pred_return_gate = pred_return_gate
        self.stop_loss        = stop_loss
        self.take_profit      = take_profit
        self.kelly_fraction   = kelly_fraction
        self.max_position_pct = max_position_pct
        self.window           = max(window, 25)   # need at least 25 for rolling-20
        self.engine_logger    = Logger("AIEngine")

        # ── Models ────────────────────────────────────────────────────────────
        self.clf_model: lgb.Booster | None = None
        self.reg_model: lgb.Booster | None = None
        self._feature_names: List[str] = []

        # ── Persistent DataFrame buffers: symbol → pd.DataFrame ────────────────
        # This prevents the expensive pd.DataFrame(list(deque)) step on every bar.
        self._df_buffers: Dict[str, pd.DataFrame] = {}

        # ── Latest signal cache:  symbol → Signal ─────────────────────────────
        self._latest: Dict[str, Signal] = {}

        # ── Auto-load on construction ─────────────────────────────────────────
        if self.package_path and os.path.exists(self.package_path):
            self._load_from_package()
        else:
            self._load_models()

    # ═══════════════════════════════════════════════════════════════════════════
    #  Public API
    # ═══════════════════════════════════════════════════════════════════════════

    def predict(self, bar: dict | pd.Series) -> Signal:
        """
        Process a single bar and return a Signal.

        Parameters
        ----------
        bar : dict or pd.Series
            Must contain all BASE_FEATURES columns plus 'symbol', 'close',
            and optionally 'datetime'.

        Returns
        -------
        Signal
        """
        row = bar if isinstance(bar, dict) else bar.to_dict()
        df  = pd.DataFrame([row])
        return self._run_pipeline(df)[0]

    def predict_batch(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Process a DataFrame of bars (one row = one bar, any mix of symbols).
        Returns a DataFrame of signal dicts, one row per input bar.

        Parameters
        ----------
        df : pd.DataFrame
            Each row is a market bar.  Must include all BASE_FEATURES columns
            plus 'symbol', 'close', and optionally 'datetime'.

        Returns
        -------
        pd.DataFrame  (same index as input)
        """
        signals = self._run_pipeline(df.copy())
        return pd.DataFrame([s.to_dict() for s in signals], index=df.index)

    def push(self, bar: dict | pd.Series) -> Signal:
        """
        Feed one bar into the engine's per-symbol rolling buffer, compute
        rolling features internally, and return the Signal.

        Use this for live streaming where you receive one bar at a time per
        symbol.  The Engine maintains the last `window` bars per symbol so
        rolling features (return_regime, bb_squeeze, vol_trend, etc.) are
        always available.

        Parameters
        ----------
        bar : dict or pd.Series
            Raw OHLCV bar plus pre-computed indicators from your data feed.
            Must include 'symbol'.

        Returns
        -------
        Signal
        """
        row = bar if isinstance(bar, dict) else bar.to_dict()
        sym = row.get("symbol", "UNKNOWN")

        # 1. Update/Append to the persistent DataFrame buffer
        new_row_df = pd.DataFrame([row])
        
        if sym not in self._df_buffers:
            self._df_buffers[sym] = new_row_df
        else:
            # Concatenate and maintain window size
            self._df_buffers[sym] = pd.concat(
                [self._df_buffers[sym], new_row_df], ignore_index=True
            ).tail(self.window)

        # 2. Need enough history to compute rolling features (e.g. MA 20)
        current_len = len(self._df_buffers[sym])
        if current_len < 5:
            signal = self._insufficient_data_signal(row, sym)
            self._latest[sym] = signal
            return signal

        # 3. Process the latest state
        # Only pass the relevant slice to the pipeline
        signal = self._run_pipeline(self._df_buffers[sym])[0] # Get latest signal
        self._latest[sym] = signal
        return signal

    def latest(self, symbol: str) -> Optional[Signal]:
        """Return the most recently computed Signal for a symbol, or None."""
        return self._latest.get(symbol)

    def status(self) -> dict:
        """Return engine metadata – useful for health checks."""
        return {
            "clf_path":        self.clf_path,
            "reg_path":        self.reg_path,
            "models_loaded":   (self.clf_model is not None and self.reg_model is not None),
            "n_features":      len(self._feature_names),
            "known_symbols":   self.known_symbols,
            "confidence_gate": self.confidence_gate,
            "pred_ret_gate":   self.pred_return_gate,
            "stop_loss_pct":   self.stop_loss * 100,
            "take_profit_pct": self.take_profit * 100,
            "kelly_fraction":  self.kelly_fraction,
            "max_position":    self.max_position_pct,
            "tracked_symbols": list(self._df_buffers.keys()),
        }

    # ═══════════════════════════════════════════════════════════════════════════
    #  Model loading
    # ═══════════════════════════════════════════════════════════════════════════

    def _load_models(self):
        """Load both LightGBM models from disk.  Raises FileNotFoundError if missing."""
        for path, label in [(self.clf_path, "classifier"), (self.reg_path, "regressor")]:
            if not os.path.exists(path):
                raise FileNotFoundError(
                    f"Engine: {label} model not found at '{path}'.\n"
                    f"Run the training pipeline (main.py) first to generate it."
                )

        self.clf_model = lgb.Booster(model_file=self.clf_path)
        self.reg_model = lgb.Booster(model_file=self.reg_path)

        # Build expected feature name list (BASE + EXTRA + sym_ dummies)
        sym_dummies      = [f"sym_{s}" for s in self.known_symbols]
        self._feature_names = self.BASE_FEATURES + self.EXTRA_FEATURES + sym_dummies

        logger.info(
            f"Engine loaded — clf: {self.clf_path} | reg: {self.reg_path} "
            f"| features: {len(self._feature_names)}"
        )

    def _load_from_package(self):
        """Load internal state from a binary .pkg bundle."""
        logger.info(f"Engine: Loading binary package from '{self.package_path}' ...")
        pkg = joblib.load(self.package_path)
        
        self.clf_model = pkg["clf"]
        self.reg_model = pkg["reg"]
        
        meta = pkg.get("metadata", {})
        self.known_symbols = meta.get("features", {}).get("symbols", self.DEFAULT_SYMBOLS)
        
        # Build expected feature name list
        sym_dummies = [f"sym_{s}" for s in self.known_symbols]
        self._feature_names = self.BASE_FEATURES + self.EXTRA_FEATURES + sym_dummies
        
        logger.info(
            f"Engine package loaded successfully | features: {len(self._feature_names)}"
        )

    # ═══════════════════════════════════════════════════════════════════════════
    #  Core inference pipeline
    # ═══════════════════════════════════════════════════════════════════════════

    def _run_pipeline(self, df: pd.DataFrame) -> List[Signal]:
        """
        Full pipeline: feature engineering → encode → predict → gate → Signal list.
        Returns signals sorted by latest first (index 0 is newest).
        """
        # 1. Engineer rolling features (only on the buffer provided)
        df_feat = self._engineer_features(df.copy())

        # 2. Take the LATEST bar only for inference to save time if this was a batch
        # For single push(), df is already short.
        latest_idx = [df_feat.index[-1]]
        df_latest = df_feat.loc[latest_idx]

        # 3. Encode symbols and Align
        df_encoded = self._encode_symbols(df_latest)
        X = self._align_features(df_encoded)

        # 4. Model inference
        proba    = self.clf_model.predict(X) 
        pred_ret = self.reg_model.predict(X)

        # 5. Build Signal
        signals = []
        for i, (idx, row) in enumerate(df_latest.iterrows()):
            sig = self._build_signal(row, proba[i], pred_ret[i])
            signals.append(sig)
            
            # --- AI Engine Log ---
            self.engine_logger.info(
                f"[{sig.symbol}] "
                f"INPUT: close=₹{sig.close:.2f} rsi={row.get('rsi',0):.1f} adx={row.get('adx',0):.1f} "
                f"OUTPUT: buy={sig.prob_buy*100:.1f}% sell={sig.prob_sell*100:.1f}% pred_ret={sig.pred_return*100:.2f}% "
                f"DECISION: action={sig.action} executable={sig.executable} reason={sig.reason}"
            )
            
            # --- Live Trace (Optional: helps during debugging) ---
            if sig.executable or sig.confidence > 0.25:
                print(f"  [Engine] {sig.symbol} | Conf: {sig.confidence*100:.1f}% | PredRet: {sig.pred_return*100:.2f}% | -> {sig.reason}")

        return signals

    # ═══════════════════════════════════════════════════════════════════════════
    #  Feature engineering  (mirrors data_loader.py exactly)
    # ═══════════════════════════════════════════════════════════════════════════

    def _engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute the 10 derived features.
        When only 1 bar is present (single predict call), rolling features
        will fall back to the raw values where possible.
        """
        sym_col = "symbol" if "symbol" in df.columns else None

        # ── Return regime: rolling 20-bar mean of log_return per symbol ─────
        if "log_return" in df.columns:
            if sym_col and df[sym_col].nunique() > 1:
                df["return_regime"] = df.groupby(sym_col)["log_return"].transform(
                    lambda x: x.rolling(20, min_periods=1).mean()
                )
            else:
                df["return_regime"] = (
                    df["log_return"].rolling(20, min_periods=1).mean()
                )
        else:
            df["return_regime"] = 0.0

        # ── Volatility-adjusted momentum ────────────────────────────────────
        df["vol_adj_mom_5"] = (
            df.get("momentum_pct_5", pd.Series(0.0, index=df.index))
            / df.get("volatility_5", pd.Series(1.0, index=df.index)).replace(0, 1e-6)
        )
        df["vol_adj_mom_10"] = (
            df.get("momentum_pct_10", pd.Series(0.0, index=df.index))
            / df.get("volatility_10", pd.Series(1.0, index=df.index)).replace(0, 1e-6)
        )

        # ── RSI divergence (daily vs 1h) ─────────────────────────────────────
        df["rsi_divergence"] = (
            df.get("rsi", pd.Series(50.0, index=df.index))
            - df.get("rsi_1h", pd.Series(50.0, index=df.index))
        )

        # ── MACD cross ───────────────────────────────────────────────────────
        df["macd_cross"] = (
            df.get("macd_pct", pd.Series(0.0, index=df.index))
            - df.get("macd_signal_pct", pd.Series(0.0, index=df.index))
        )

        # ── VWAP distance normalised by ATR ──────────────────────────────────
        close = df.get("close", pd.Series(0.0, index=df.index))
        vwap  = df.get("vwap",  pd.Series(0.0, index=df.index))
        atr   = df.get("atr_14", pd.Series(1.0, index=df.index)).replace(0, 1e-6)
        df["vwap_atr_dist"] = (close - vwap) / atr

        # ── Bollinger squeeze ─────────────────────────────────────────────────
        bb = df.get("bb_width_pct", pd.Series(0.0, index=df.index))
        df["bb_squeeze"] = (bb < bb.rolling(20, min_periods=1).mean()).astype(int)

        # ── Volume trend (5-bar MA / 20-bar MA) ──────────────────────────────
        if sym_col and df[sym_col].nunique() > 1:
            df["vol_trend"] = df.groupby(sym_col)["volume"].transform(
                lambda x: (
                    x.rolling(5, min_periods=1).mean()
                    / x.rolling(20, min_periods=1).mean().replace(0, 1e-6)
                )
            )
        elif "volume" in df.columns:
            vol = df["volume"]
            df["vol_trend"] = (
                vol.rolling(5, min_periods=1).mean()
                / vol.rolling(20, min_periods=1).mean().replace(0, 1e-6)
            )
        else:
            df["vol_trend"] = 1.0

        # ── Candle directional score ──────────────────────────────────────────
        body = df.get("body_pct", pd.Series(0.0, index=df.index))
        ret  = df.get("return",   pd.Series(0.0, index=df.index))
        df["candle_score"] = body * np.sign(ret)

        # ── Multi-timeframe alignment flag ────────────────────────────────────
        t_d  = df.get("trend",    pd.Series(0, index=df.index))
        t_15 = df.get("trend_15m", pd.Series(0, index=df.index))
        t_1h = df.get("trend_1h",  pd.Series(0, index=df.index))
        df["mtf_align"] = ((t_d == t_15) & (t_d == t_1h)).astype(int)

        df.fillna(0, inplace=True)
        return df

    def _encode_symbols(self, df: pd.DataFrame) -> pd.DataFrame:
        """One-hot encode 'symbol' column using the known training symbols."""
        if "symbol" not in df.columns:
            # No symbol column: set all sym_ dummies to 0
            for s in self.known_symbols:
                df[f"sym_{s}"] = 0
            return df

        for s in self.known_symbols:
            df[f"sym_{s}"] = (df["symbol"] == s).astype(int)

        return df

    def _align_features(self, df: pd.DataFrame) -> np.ndarray:
        """
        Return a (N, F) float32 array aligned to the model's feature list.
        Missing columns are filled with 0; extra columns are ignored.
        """
        aligned = pd.DataFrame(0.0, index=df.index, columns=self._feature_names)
        for col in self._feature_names:
            if col in df.columns:
                aligned[col] = df[col].values
        return aligned.values.astype(np.float32)

    # ═══════════════════════════════════════════════════════════════════════════
    #  Signal construction
    # ═══════════════════════════════════════════════════════════════════════════

    def _build_signal(
        self,
        row:      pd.Series,
        proba:    np.ndarray,
        pred_ret: float,
    ) -> Signal:
        """
        Convert model outputs into a Signal.
        Gate logic (mirrors the Simulator):
          • action == BUY  (argmax class = 2)
          • confidence     > confidence_gate
          • pred_return    > pred_return_gate
        """
        p_sell, p_hold, p_buy = float(proba[0]), float(proba[1]), float(proba[2])

        pred_class = int(np.argmax(proba))
        action     = self.CLASS_NAMES[pred_class]
        confidence = float(np.max(proba))
        pred_ret_f = float(pred_ret)

        close  = float(row.get("close", 0.0))
        symbol = str(row.get("symbol", "UNKNOWN"))
        dt_raw = row.get("datetime", datetime.now(timezone.utc).isoformat())
        dt_str = str(dt_raw)[:26]   # trim to microseconds for readability

        # ── Kelly position sizing ────────────────────────────────────────────
        kelly = self._kelly_size(confidence)

        # ── Stop-loss / take-profit price levels ─────────────────────────────
        sl_price = round(close * (1.0 + self.stop_loss),  2)
        tp_price = round(close * (1.0 + self.take_profit), 2)

        # ── Gate logic + reason string ───────────────────────────────────────
        executable, reason = self._evaluate_gates(
            action, confidence, pred_ret_f, p_buy
        )

        return Signal(
            symbol        = symbol,
            datetime      = dt_str,
            action        = action,
            executable    = executable,
            close         = close,
            confidence    = confidence,
            pred_return   = pred_ret_f,
            prob_sell     = p_sell,
            prob_hold     = p_hold,
            prob_buy      = p_buy,
            kelly_fraction= kelly,
            suggested_sl  = sl_price,
            suggested_tp  = tp_price,
            reason        = reason,
        )

    def _evaluate_gates(
        self,
        action:     str,
        confidence: float,
        pred_ret:   float,
        prob_buy:   float,
    ) -> tuple[bool, str]:
        """
        Apply all entry gates.  Returns (executable: bool, reason: str).
        Allow entry if Buy Probability satisfies the gate.
        """
        if prob_buy < self.confidence_gate:
            return False, f"p_buy({prob_buy*100:.1f}%) < gate({self.confidence_gate*100:.1f}%)"

        if pred_ret < self.pred_return_gate:
            return False, f"pred_ret({pred_ret*100:.2f}%) < gate({self.pred_return_gate*100:.2f}%)"

        if action == "SELL":
            return False, "Model predicts SELL"

        return True, "Threshold entry triggered"

    # ═══════════════════════════════════════════════════════════════════════════
    #  Helpers
    # ═══════════════════════════════════════════════════════════════════════════

    def _kelly_size(self, confidence: float) -> float:
        """
        Fractional Kelly position size (same formula as Simulator):
          f* = (p*b − q) / b,   b = take_profit / |stop_loss|
        Clipped to [0, max_position_pct].
        """
        b      = self.take_profit / abs(self.stop_loss)
        p_win  = confidence
        p_lose = 1.0 - confidence
        raw    = (p_win * b - p_lose) / b
        return float(np.clip(raw * self.kelly_fraction, 0.0, self.max_position_pct))

    @staticmethod
    def _insufficient_data_signal(row: dict, symbol: str) -> Signal:
        """Placeholder signal returned when the buffer has < 5 bars."""
        close = float(row.get("close", 0.0))
        return Signal(
            symbol         = symbol,
            datetime       = str(row.get("datetime", datetime.now(timezone.utc).isoformat()))[:26],
            action         = "HOLD",
            executable     = False,
            close          = close,
            confidence     = 0.0,
            pred_return    = 0.0,
            prob_sell      = 0.0,
            prob_hold      = 1.0,
            prob_buy       = 0.0,
            kelly_fraction = 0.0,
            suggested_sl   = 0.0,
            suggested_tp   = 0.0,
            reason         = "INSUFFICIENT DATA — waiting for ≥5 bars",
        )


# ═══════════════════════════════════════════════════════════════════════════════
#  Demo / smoke-test  (python Engine.py)
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import json

    print("=" * 70)
    print("  Engine.py  –  Self-test using live data from data_sheet.csv")
    print("=" * 70)

    # ── Load Engine ──────────────────────────────────────────────────────────
    engine = Engine(
        clf_path="lgbm_highprofit_clf.txt",
        reg_path="lgbm_highprofit_reg.txt",
    )

    print("\n── Engine Status ──────────────────────────────────────────────────")
    print(json.dumps(engine.status(), indent=2))

    # ── Load last 30 bars per symbol from CSV ────────────────────────────────
    df_raw = pd.read_csv("exports/data_sheet.csv")
    df_raw["datetime"] = pd.to_datetime(df_raw["datetime"], utc=True)
    df_raw.sort_values("datetime", inplace=True)
    df_raw.reset_index(drop=True, inplace=True)

    # ── Test 1: predict() on a single bar dict ────────────────────────────────
    print("\n── Test 1: Single-bar predict() ───────────────────────────────────")
    sample_row = df_raw.iloc[-1].to_dict()
    signal = engine.predict(sample_row)
    print(signal)

    # ── Test 2: predict_batch() on last 10 bars ───────────────────────────────
    print("\n── Test 2: Batch predict_batch() – last 20 bars ───────────────────")
    last20      = df_raw.tail(20).copy()
    signals_df  = engine.predict_batch(last20)
    cols_show   = ["symbol", "datetime", "action", "executable",
                   "close", "confidence", "pred_return", "kelly_fraction", "reason"]
    print(signals_df[cols_show].to_string(index=False))

    # ── Test 3: push() rolling-window stream per symbol ───────────────────────
    print("\n── Test 3: Streaming push() – last 30 bars per symbol ─────────────")
    for sym in df_raw["symbol"].unique():
        sym_bars = df_raw[df_raw["symbol"] == sym].tail(30)
        for _, bar in sym_bars.iterrows():
            sig = engine.push(bar.to_dict())
        # Print the final signal for this symbol
        final = engine.latest(sym)
        print(final)

    # ── Test 4: Executable signals only ──────────────────────────────────────
    print("\n── Executable signals (BUY gate cleared) ──────────────────────────")
    executable = signals_df[signals_df["executable"] == True]
    if len(executable):
        print(executable[cols_show].to_string(index=False))
    else:
        print("  (no executable signals in last 20 bars – normal for quiet market)")

    print("\n" + "=" * 70)
    print("  ✅  Engine self-test complete.")
    print("=" * 70)