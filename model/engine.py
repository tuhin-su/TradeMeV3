"""
model/engine.py
===============
Production inference engine for the LightGBM trading AI.

Fixes over original:
  • Gates (confidence_gate, pred_return_gate, stop_loss, take_profit,
    kelly_fraction, max_position_pct) default to config values — not
    hard-coded constants that conflict with training config.
  • Model loading is non-fatal: sets a `ready` flag so the health-check
    endpoint can report degraded state instead of crashing the process.
  • push() correctly returns the signal for the LATEST bar (not oldest).
  • Publishes every signal to MQ (fire-and-forget, non-blocking).
  • Logger uses the project Logger, not a bare logging.getLogger.
"""

from __future__ import annotations

import os
import warnings
from collections import deque
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import lightgbm as lgb
import joblib

from config import cfg
from utils.logger import Logger

warnings.filterwarnings("ignore")

_log = Logger("AIEngine")


# ═══════════════════════════════════════════════════════════════════════════════
#  Signal dataclass
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class Signal:
    """
    Structured output produced by the Engine for every input bar.
    Inspect `executable` before acting.
    """
    symbol:         str
    datetime:       str
    action:         str           # "BUY" | "SELL" | "HOLD"
    executable:     bool

    close:          float
    confidence:     float
    pred_return:    float
    prob_sell:      float
    prob_hold:      float
    prob_buy:       float

    kelly_fraction: float
    suggested_sl:   float
    suggested_tp:   float
    guardian_conf:  float         # 🛡️ New: Probability of hit PT before SL
    reason:         str

    def to_dict(self) -> dict:
        return asdict(self)

    def __str__(self) -> str:
        flag = "✅ EXEC" if self.executable else "⏸  SKIP"
        return (
            f"{flag}  {self.symbol:<12}  {self.datetime[:10]}  "
            f"act={self.action:<4}  close={self.close:.2f}  "
            f"conf={self.confidence*100:.1f}%  "
            f"ret={self.pred_return*100:.2f}%  "
            f"kelly={self.kelly_fraction*100:.1f}%  "
            f"guard={self.guardian_conf*100:.0f}%  "
            f"| {self.reason}"
        )


# ═══════════════════════════════════════════════════════════════════════════════
#  Engine
# ═══════════════════════════════════════════════════════════════════════════════

class Engine:
    """
    Production inference engine.

    All gate defaults come from `cfg.model` so they are always consistent
    with the training configuration.
    """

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
    DEFAULT_SYMBOLS: List[str] = ["HDFCBANK", "ICICIBANK", "INFY", "RELIANCE", "TCS"]
    CLASS_NAMES:     List[str] = ["SELL", "HOLD", "BUY"]

    def __init__(
        self,
        clf_path:         str            = None,
        reg_path:         str            = None,
        package_path:     Optional[str]  = None,
        known_symbols:    Optional[List[str]] = None,
        # ── All gates default to config ────────────────────────────────────────
        confidence_gate:  float          = None,
        pred_return_gate: float          = None,
        stop_loss:        float          = None,
        take_profit:      float          = None,
        guardian_threshold: float         = None,
        kelly_fraction:   float          = None,
        max_position_pct: float          = None,
        window:           int            = 25,
    ):
        self.clf_path         = clf_path  or cfg.app.clf_model_path
        self.reg_path         = reg_path  or cfg.app.reg_model_path
        self.package_path     = package_path
        self.known_symbols    = known_symbols or self.DEFAULT_SYMBOLS

        # Gates — prefer explicit arg, fall back to config
        self.confidence_gate  = confidence_gate  if confidence_gate  is not None else cfg.model.confidence_gate
        self.pred_return_gate = pred_return_gate if pred_return_gate is not None else cfg.model.pred_return_gate
        self.stop_loss        = stop_loss        if stop_loss        is not None else cfg.model.stop_loss
        self.take_profit      = take_profit      if take_profit      is not None else cfg.model.take_profit
        self.guardian_threshold = guardian_threshold if guardian_threshold is not None else cfg.model.guardian_threshold
        self.kelly_fraction   = kelly_fraction   if kelly_fraction   is not None else cfg.model.kelly_fraction
        self.max_position_pct = max_position_pct if max_position_pct is not None else cfg.model.position_pct

        self.window = max(window, 25)

        # Models
        self.clf_model:      Optional[lgb.Booster] = None
        self.reg_model:      Optional[lgb.Booster] = None
        self.guardian_model: Optional[lgb.Booster] = None
        self._feature_names: List[str]             = []
        self.ready:          bool                  = False

        # Per-symbol rolling DataFrame buffers
        self._df_buffers: Dict[str, pd.DataFrame] = {}
        self._latest:     Dict[str, Signal]       = {}

        self._load()

    # ── Model loading ─────────────────────────────────────────────────────────

    def _load(self):
        try:
            if self.package_path and os.path.exists(self.package_path):
                self._load_package()
            elif os.path.exists(self.clf_path) and os.path.exists(self.reg_path):
                self._load_txt_models()
            else:
                self.ready = False
                _log.warning(
                    "Models not found. Engine is in DEGRADED mode.\n"
                    "Call `engine.load_or_train()` to initialize."
                )
                return

            self.ready = True
            _log.success(
                f"Engine ready — {len(self._feature_names)} features  "
                f"conf_gate={self.confidence_gate*100:.0f}%  "
                f"ret_gate={self.pred_return_gate*100:.1f}%"
            )
        except Exception as exc:
            self.ready = False
            _log.error(f"Engine load failed: {exc}")

    def load_or_train(self, force_train: bool = False):
        """
        Ensures models are loaded. If missing, prints clear instructions.
        In a future version, this could trigger a 'warm-up' training session.
        """
        if self.ready and not force_train:
            return

        if not os.path.exists(self.clf_path) or not os.path.exists(self.reg_path):
            _log.error(
                "CRITICAL: LightGBM model files are missing.\n"
                "To fix this, please run the following command in your terminal:\n\n"
                "    python main.py train --fresh\n\n"
                "The engine will remain in HOLD-ONLY mode until models are created."
            )
            self.ready = False
            return

        self._load()

    def _load_txt_models(self):
        for path, label in [(self.clf_path, "classifier"), (self.reg_path, "regressor")]:
            if not os.path.exists(path):
                raise FileNotFoundError(f"{label} model not found: '{path}'")
        self.clf_model = lgb.Booster(model_file=self.clf_path)
        self.reg_model = lgb.Booster(model_file=self.reg_path)
        
        # Load Guardian if exists
        guard_path = "models/lgbm_guardian.txt"
        if os.path.exists(guard_path):
            self.guardian_model = lgb.Booster(model_file=guard_path)
            _log.success("Guardian Meta-Model loaded successfully")
        else:
            _log.warning("Guardian model not found - running in UNGUARDED mode")
        
        # ── CRITICAL: Synchronize features from the model ──
        # This prevents "Feature count mismatch" (e.g. 71 vs 70) if stocks were missing during training.
        model_feats = self.clf_model.feature_name()
        if model_feats:
            self._feature_names = model_feats
            # Ensure known_symbols only contains stocks the model was actually trained on
            self.known_symbols = [f.replace("sym_", "") for f in model_feats if f.startswith("sym_")]
            _log.info(f"Features synced from model: {len(self._feature_names)} features | {len(self.known_symbols)} symbols")
        else:
            self._build_feature_list()

    def _load_package(self):
        _log.info(f"Loading binary package: {self.package_path}")
        pkg = joblib.load(self.package_path)
        self.clf_model     = pkg["clf"]
        self.reg_model     = pkg["reg"]
        meta               = pkg.get("metadata", {})
        self.known_symbols = meta.get("features", {}).get("symbols", self.DEFAULT_SYMBOLS)
        self._build_feature_list()

    def _build_feature_list(self):
        sym_dummies         = [f"sym_{s}" for s in self.known_symbols]
        self._feature_names = self.BASE_FEATURES + self.EXTRA_FEATURES + sym_dummies

    # ── Public API ────────────────────────────────────────────────────────────

    def predict(self, bar: dict | pd.Series) -> Signal:
        """Single-bar inference."""
        row = bar if isinstance(bar, dict) else bar.to_dict()
        df  = pd.DataFrame([row])
        return self._run_pipeline(df)[0]

    def predict_batch(self, df: pd.DataFrame) -> pd.DataFrame:
        """Batch inference — one row per bar, any mix of symbols."""
        signals = self._run_pipeline(df.copy())
        return pd.DataFrame([s.to_dict() for s in signals], index=df.index)

    def push(self, bar: dict | pd.Series, current_equity: float = None) -> Signal:
        """
        Feed one bar into the per-symbol rolling buffer and return the Signal
        for that bar.  Use this for live streaming.

        Parameters
        ----------
        bar            : Latest OHLCV + feature dict/Series.
        current_equity : Live broker equity at this moment (cash + positions).
                         Pass ``broker.equity()`` from the Executor so Kelly
                         sizing reflects the account's real balance, not a
                         stale initial value.
        """
        if not self.ready:
            return self._unavailable_signal(bar if isinstance(bar, dict) else bar.to_dict())

        row = bar if isinstance(bar, dict) else bar.to_dict()
        sym = str(row.get("symbol", "UNKNOWN"))

        new_df = pd.DataFrame([row])
        if sym not in self._df_buffers:
            self._df_buffers[sym] = new_df
        else:
            self._df_buffers[sym] = pd.concat(
                [self._df_buffers[sym], new_df], ignore_index=True
            ).tail(self.window)

        if len(self._df_buffers[sym]) < 5:
            sig = self._insufficient_data_signal(row, sym)
            self._latest[sym] = sig
            return sig

        # Run full pipeline on the buffer; result is for the latest bar
        try:
            sig = self._run_pipeline(self._df_buffers[sym], current_equity=current_equity)[-1]
            self._latest[sym] = sig
            # Publish to MQ (non-blocking)
            self._publish_signal(sig)
            return sig
        except Exception as exc:
            _log.error(f"Inference failed for {sym}: {exc}")
            return self._unavailable_signal(row)

    def latest(self, symbol: str) -> Optional[Signal]:
        return self._latest.get(symbol)

    def status(self) -> dict:
        return {
            "ready":            self.ready,
            "clf_path":         self.clf_path,
            "reg_path":         self.reg_path,
            "n_features":       len(self._feature_names),
            "known_symbols":    self.known_symbols,
            "confidence_gate":  self.confidence_gate,
            "pred_ret_gate":    self.pred_return_gate,
            "stop_loss_pct":    self.stop_loss * 100,
            "take_profit_pct":  self.take_profit * 100,
            "kelly_fraction":   self.kelly_fraction,
            "max_position_pct": self.max_position_pct,
            "tracked_symbols":  list(self._df_buffers.keys()),
        }

    # ── Core pipeline ─────────────────────────────────────────────────────────

    def _run_pipeline(self, df: pd.DataFrame, current_equity: float = None) -> list:
        try:
            df_feat   = self._engineer_features(df.copy())
            df_latest = df_feat.tail(1)
            df_enc    = self._encode_symbols(df_latest.copy())
            X         = self._align_features(df_enc)

            proba    = self.clf_model.predict(X)
            pred_ret = self.reg_model.predict(X)
            
            if self.guardian_model:
                prob_guard = self.guardian_model.predict(X) 
            else:
                prob_guard = [1.0] * len(X)
        except Exception as e:
            import traceback
            _log.error(f"PIPELINE CRASH: {e}\n{traceback.format_exc()}")
            raise e

        signals = []
        for i, (idx, row) in enumerate(df_latest.iterrows()):
            sig = self._build_signal(row, proba[i], float(pred_ret[i]), 
                                   prob_guard[i], current_equity=current_equity)
            signals.append(sig)
            _log.debug(
                f"[{sig.symbol}] buy={sig.prob_buy*100:.1f}%  "
                f"conf={sig.confidence*100:.1f}%  "
                f"ret={sig.pred_return*100:.2f}%  "
                f"→ {sig.action} ({sig.reason})"
            )
            if sig.executable or sig.confidence > 0.30:
                _log.info(
                    f"[{sig.symbol}]  {sig.action}  "
                    f"conf={sig.confidence*100:.1f}%  ret={sig.pred_return*100:.2f}%  "
                    f"| {sig.reason}"
                )
        return signals

    # ── Feature engineering ───────────────────────────────────────────────────

    def _engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        sym_col = "symbol" if "symbol" in df.columns else None

        # Return regime
        if "log_return" in df.columns:
            if sym_col and df[sym_col].nunique() > 1:
                df["return_regime"] = df.groupby(sym_col)["log_return"].transform(
                    lambda x: x.rolling(20, min_periods=1).mean()
                )
            else:
                df["return_regime"] = df["log_return"].rolling(20, min_periods=1).mean()
        else:
            df["return_regime"] = 0.0

        df["vol_adj_mom_5"] = (
            df.get("momentum_pct_5", pd.Series(0.0, index=df.index))
            / df.get("volatility_5",  pd.Series(1.0, index=df.index)).replace(0, 1e-6)
        )
        df["vol_adj_mom_10"] = (
            df.get("momentum_pct_10", pd.Series(0.0, index=df.index))
            / df.get("volatility_10",  pd.Series(1.0, index=df.index)).replace(0, 1e-6)
        )
        df["rsi_divergence"] = (
            df.get("rsi",    pd.Series(50.0, index=df.index))
            - df.get("rsi_1h", pd.Series(50.0, index=df.index))
        )
        df["macd_cross"] = (
            df.get("macd_pct",        pd.Series(0.0, index=df.index))
            - df.get("macd_signal_pct", pd.Series(0.0, index=df.index))
        )
        close = df.get("close", pd.Series(0.0, index=df.index))
        vwap  = df.get("vwap",  pd.Series(0.0, index=df.index))
        atr   = df.get("atr_14", pd.Series(1.0, index=df.index)).replace(0, 1e-6)
        df["vwap_atr_dist"] = (close - vwap) / atr

        bb = df.get("bb_width_pct", pd.Series(0.0, index=df.index))
        df["bb_squeeze"] = (bb < bb.rolling(20, min_periods=1).mean()).astype(int)

        if sym_col and df[sym_col].nunique() > 1:
            df["vol_trend"] = df.groupby(sym_col)["volume"].transform(
                lambda x: x.rolling(5, min_periods=1).mean()
                / x.rolling(20, min_periods=1).mean().replace(0, 1e-6)
            )
        elif "volume" in df.columns:
            vol = df["volume"]
            df["vol_trend"] = (
                vol.rolling(5, min_periods=1).mean()
                / vol.rolling(20, min_periods=1).mean().replace(0, 1e-6)
            )
        else:
            df["vol_trend"] = 1.0

        body = df.get("body_pct", pd.Series(0.0, index=df.index))
        ret  = df.get("return",   pd.Series(0.0, index=df.index))
        df["candle_score"] = body * np.sign(ret)

        t_d  = df.get("trend",     pd.Series(0, index=df.index))
        t_15 = df.get("trend_15m", pd.Series(0, index=df.index))
        t_1h = df.get("trend_1h",  pd.Series(0, index=df.index))
        df["mtf_align"] = ((t_d == t_15) & (t_d == t_1h)).astype(int)

        # Fill missing values only in numeric columns to avoid dtype mismatch with 'symbol'
        cols_to_fill = df.select_dtypes(include=[np.number]).columns
        df[cols_to_fill] = df[cols_to_fill].fillna(0)
        return df

    def _encode_symbols(self, df: pd.DataFrame) -> pd.DataFrame:
        for s in self.known_symbols:
            df[f"sym_{s}"] = (df.get("symbol", pd.Series("", index=df.index)) == s).astype(int)
        return df

    def _align_features(self, df: pd.DataFrame) -> np.ndarray:
        aligned = pd.DataFrame(0.0, index=df.index, columns=self._feature_names)
        for col in self._feature_names:
            if col in df.columns:
                aligned[col] = df[col].values
        return aligned.values.astype(np.float32)

    # ── Signal construction ───────────────────────────────────────────────────

    def _build_signal(self, row: pd.Series, proba: np.ndarray, pred_ret: float,
                      guardian_conf: float = 1.0, current_equity: float = None) -> Signal:
        p_sell, p_hold, p_buy = float(proba[0]), float(proba[1]), float(proba[2])
        pred_class  = int(np.argmax(proba))
        action      = self.CLASS_NAMES[pred_class]
        confidence  = float(np.max(proba))
        close       = float(row.get("close", 0.0))
        symbol      = str(row.get("symbol", "UNKNOWN"))
        dt_raw      = row.get("datetime", datetime.now(timezone.utc).isoformat())
        dt_str      = str(dt_raw)[:26]

        # Kelly fraction is always relative to current_equity when provided.
        # This ensures live position sizing tracks real account balance —
        # not a stale initial_balance that ignores P&L since session start.
        kelly    = self._kelly_size(confidence, current_equity)
        sl_price = round(close * (1.0 + self.stop_loss),  2)
        tp_price = round(close * (1.0 + self.take_profit), 2)
        executable, reason = self._evaluate_gates(action, confidence, pred_ret, p_buy, guardian_conf)

        return Signal(
            symbol=symbol, datetime=dt_str, action=action, executable=executable,
            close=close, confidence=confidence, pred_return=pred_ret,
            prob_sell=p_sell, prob_hold=p_hold, prob_buy=p_buy,
            kelly_fraction=kelly, suggested_sl=sl_price, suggested_tp=tp_price,
            guardian_conf=guardian_conf,
            reason=reason,
        )

    def _evaluate_gates(self, action: str, confidence: float, pred_ret: float, 
                        prob_buy: float, guardian_conf: float):
        # Strictly follow the configured gates.
        if self.guardian_model and guardian_conf < self.guardian_threshold:
             return False, f"Guardian Veto ({guardian_conf*100:.1f}%) < {self.guardian_threshold*100:.0f}%"
        
        if prob_buy < self.confidence_gate:
            return False, f"p_buy({prob_buy*100:.1f}%) < gate({self.confidence_gate*100:.1f}%)"
        if pred_ret < self.pred_return_gate:
            return False, f"pred_ret({pred_ret*100:.2f}%) < gate({self.pred_return_gate*100:.2f}%)"
        if action == "SELL":
            return False, "Model predicts SELL"
        return True, f"Gate cleared — BUY conf={confidence*100:.1f}% Guard={guardian_conf*100:.1f}%"

    def _kelly_size(self, confidence: float, current_equity: float = None) -> float:
        """
        Fractional Kelly position size.

        Parameters
        ----------
        confidence     : Model's max-class probability for this signal.
        current_equity : Live broker equity (cash + open positions).
                         When provided, the returned fraction is relative to
                         this value so the Executor can size correctly.
                         When None (batch/training mode) the fraction alone
                         is returned for the caller to multiply by its own
                         balance reference.
        """
        b   = self.take_profit / abs(self.stop_loss)
        raw = (confidence * b - (1.0 - confidence)) / b
        fraction = float(np.clip(raw * self.kelly_fraction, 0.0, self.max_position_pct))
        return fraction   # always return a fraction; equity scaling done in caller

    # ── Fallback signals ──────────────────────────────────────────────────────

    @staticmethod
    def _insufficient_data_signal(row: dict, symbol: str) -> Signal:
        close = float(row.get("close", 0.0))
        return Signal(
            symbol=symbol, datetime=str(row.get("datetime", ""))[:26],
            action="HOLD", executable=False, close=close,
            confidence=0.0, pred_return=0.0,
            prob_sell=0.0, prob_hold=1.0, prob_buy=0.0,
            kelly_fraction=0.0, suggested_sl=0.0, suggested_tp=0.0,
            guardian_conf=1.0,
            reason="INSUFFICIENT DATA — need ≥5 bars",
        )

    @staticmethod
    def _unavailable_signal(row: dict) -> Signal:
        return Signal(
            symbol=str(row.get("symbol", "UNKNOWN")),
            datetime=str(row.get("datetime", ""))[:26],
            action="HOLD", executable=False,
            close=float(row.get("close", 0.0)),
            confidence=0.0, pred_return=0.0,
            prob_sell=0.0, prob_hold=1.0, prob_buy=0.0,
            kelly_fraction=0.0, suggested_sl=0.0, suggested_tp=0.0,
            guardian_conf=1.0,
            reason="ENGINE NOT READY — models not loaded",
        )

    # ── MQ publish (non-blocking) ─────────────────────────────────────────────

    @staticmethod
    def _publish_signal(sig: Signal):
        try:
            from adapters.mq import publish
            publish("signal.new", sig.to_dict())
        except Exception:
            pass   # never let MQ failure break the trading loop