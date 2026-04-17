"""
NSELiveFeed.py
==============
Live NSE market data feed that pulls real quotes from Yahoo Finance (yfinance)
and builds the full indicator bar expected by the Engine.

Two modes
---------
  LIVE   – polls Yahoo Finance for latest OHLCV + computes all indicators
  REPLAY – streams historical bars from data_sheet.csv at configurable speed
           (used for backtesting the full executor pipeline end-to-end)

Bar schema produced (matches Engine's BASE_FEATURES)
------------------------------------------------------
  symbol, datetime, open, high, low, close, volume
  + all 41 base features pre-computed from OHLCV history
  + nifty_return, nifty_trend (from ^NSEI)

Indicator computation (self-contained, no TA-Lib dependency)
-------------------------------------------------------------
  RSI-14, MACD (12/26/9), Bollinger Bands (20,2), ATR-14
  MA 5/10/20/50, VWAP, ADX-14, Momentum 3/5/10
  Volume ratio, Volume spike, Volatility 5/10/20
  Multi-timeframe stubs (rsi_15m, rsi_1h = rsi of 15/60-bar windows)
"""

from __future__ import annotations

from utils.logger import Logger
import time
import os
import json
import warnings

from datetime import datetime, timezone, timedelta
import pytz
from typing import Dict, List, Optional, Iterator

import numpy as np
import pandas as pd

from config import cfg
from utils.market import market_cal

warnings.filterwarnings("ignore")
logger = Logger("NSELiveFeed")

# NSE symbol → Yahoo Finance ticker mapping Logic
# Default is to append .NS to every NSE symbol.
YF_SUFFIX = ".NS"
NIFTY_TICKER = "^NSEI"


# ═══════════════════════════════════════════════════════════════════════════════
#  Indicator library  (pure numpy/pandas – no TA-Lib)
# ═══════════════════════════════════════════════════════════════════════════════

def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain  = delta.clip(lower=0)
    loss  = (-delta).clip(lower=0)
    avg_g = gain.ewm(com=period - 1, min_periods=period).mean()
    avg_l = loss.ewm(com=period - 1, min_periods=period).mean()
    rs    = avg_g / avg_l.replace(0, 1e-9)
    return 100 - (100 / (1 + rs))


def _macd(close: pd.Series, fast=12, slow=26, signal=9):
    ema_f  = close.ewm(span=fast,   adjust=False).mean()
    ema_s  = close.ewm(span=slow,   adjust=False).mean()
    macd   = ema_f - ema_s
    sig    = macd.ewm(span=signal,  adjust=False).mean()
    return macd, sig


def _atr(high: pd.Series, low: pd.Series, close: pd.Series, period=14) -> pd.Series:
    tr = pd.concat([
        high - low,
        (high - close.shift()).abs(),
        (low  - close.shift()).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(com=period - 1, min_periods=period).mean()


def _adx(high: pd.Series, low: pd.Series, close: pd.Series, period=14) -> pd.Series:
    up   = high.diff()
    down = -low.diff()
    pdm  = up.where((up > down) & (up > 0), 0.0)
    ndm  = down.where((down > up) & (down > 0), 0.0)
    atr_ = _atr(high, low, close, period)
    pdi  = 100 * pdm.ewm(com=period-1, min_periods=period).mean() / atr_.replace(0,1e-9)
    ndi  = 100 * ndm.ewm(com=period-1, min_periods=period).mean() / atr_.replace(0,1e-9)
    dx   = (100 * (pdi - ndi).abs() / (pdi + ndi).replace(0,1e-9))
    return dx.ewm(com=period-1, min_periods=period).mean()


def _bollinger(close: pd.Series, period=20, std_dev=2):
    ma  = close.rolling(period, min_periods=1).mean()
    std = close.rolling(period, min_periods=1).std().fillna(0)
    upper = ma + std_dev * std
    lower = ma - std_dev * std
    width = (upper - lower) / ma.replace(0, 1e-9)
    return upper, lower, width


def _vwap(high, low, close, volume) -> pd.Series:
    typical = (high + low + close) / 3
    cum_tv  = (typical * volume).cumsum()
    cum_v   = volume.cumsum().replace(0, 1e-9)
    return cum_tv / cum_v


def _build_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute all BASE_FEATURES + EXTRA_FEATURES from raw OHLCV.
    df must have columns: open, high, low, close, volume (lowercase).
    Returns df with all indicator columns appended.
    """
    c, h, l, o, v = df["close"], df["high"], df["low"], df["open"], df["volume"]

    # ── Returns ──────────────────────────────────────────────────────────────
    df["return"]     = c.pct_change().fillna(0)
    df["log_return"] = np.log(c / c.shift(1)).fillna(0)

    # ── Moving averages ───────────────────────────────────────────────────────
    for p in [5, 10, 20, 50]:
        ma = c.rolling(p, min_periods=1).mean()
        df[f"close_ma_{p}_ratio"] = (c / ma.replace(0, 1e-9)).fillna(1.0)
    df["ma_ratio"] = (
        c.rolling(5,  min_periods=1).mean() /
        c.rolling(20, min_periods=1).mean().replace(0, 1e-9)
    ).fillna(1.0)

    # ── Momentum ──────────────────────────────────────────────────────────────
    for p in [3, 5, 10]:
        df[f"momentum_pct_{p}"] = (c / c.shift(p).replace(0, 1e-9) - 1).fillna(0)

    # ── Volatility (rolling std of log returns) ───────────────────────────────
    for p in [5, 10, 20]:
        df[f"volatility_{p}"] = (
            df["log_return"].rolling(p, min_periods=2).std().fillna(0)
        )

    # ── RSI ───────────────────────────────────────────────────────────────────
    df["rsi"]    = _rsi(c, 14).fillna(50)

    # ── MACD ──────────────────────────────────────────────────────────────────
    macd_val, macd_sig       = _macd(c)
    df["macd_pct"]           = (macd_val / c.replace(0,1e-9)).fillna(0)
    df["macd_signal_pct"]    = (macd_sig  / c.replace(0,1e-9)).fillna(0)

    # ── MTF Stubs (rsi_15m, rsi_1h, macd_pct_15m, macd_pct_1h) ───────────────
    # We approximate these higher timeframes using rolling windows of 3x (15m) and 12x (1h)
    df["rsi_15m"] = _rsi(c, 14 * 3).fillna(50)
    df["rsi_1h"]  = _rsi(c, 14 * 12).fillna(50)
    
    m15_val, m15_sig = _macd(c, fast=12*3, slow=26*3, signal=9*3)
    df["macd_pct_15m"]        = (m15_val / c.replace(0, 1e-9)).fillna(0)
    
    m1h_val, m1h_sig = _macd(c, fast=12*12, slow=26*12, signal=9*12)
    df["macd_pct_1h"]         = (m1h_val / c.replace(0, 1e-9)).fillna(0)

    # ── ATR ───────────────────────────────────────────────────────────────────
    df["atr_14"] = _atr(h, l, c, 14).fillna(0)

    # ── Bollinger Bands ───────────────────────────────────────────────────────
    _, _, bb_w               = _bollinger(c)
    df["bb_width_pct"]       = bb_w.fillna(0)

    # ── ADX / trend strength ──────────────────────────────────────────────────
    df["adx"]            = _adx(h, l, c, 14).fillna(20)
    df["trend_strength"] = df["adx"] / 100.0

    # ── VWAP ──────────────────────────────────────────────────────────────────
    df["vwap"]          = _vwap(h, l, c, v)
    df["price_vs_vwap"] = (c / df["vwap"].replace(0,1e-9)).fillna(1.0)

    # ── Volume features ───────────────────────────────────────────────────────
    vol_ma20        = v.rolling(20, min_periods=1).mean().replace(0,1e-9)
    df["vol_ratio"] = (v / vol_ma20).fillna(1.0)
    df["volume_spike"] = df["vol_ratio"]

    # ── Candle features ───────────────────────────────────────────────────────
    rng              = (h - l).replace(0, 1e-9)
    df["close_to_high"] = ((h - c) / rng).fillna(0)
    df["close_to_low"]  = ((c - l) / rng).fillna(0)
    df["body_pct"]      = ((c - o).abs() / rng).fillna(0)
    df["range_pct"]     = (rng / c.replace(0,1e-9)).fillna(0)

    # ── Gap ──────────────────────────────────────────────────────────────────
    prev_close     = c.shift(1).fillna(c)
    df["gap"]      = (o - prev_close).fillna(0)
    df["gap_pct"]  = (df["gap"] / prev_close.replace(0,1e-9)).fillna(0)

    # ── Trend flags ───────────────────────────────────────────────────────────
    sma20         = c.rolling(20, min_periods=1).mean()
    df["trend"]   = (c > sma20).astype(int)
    
    # MTF Trend stubs
    sma_15m       = c.rolling(20 * 3,  min_periods=1).mean()
    sma_1h        = c.rolling(20 * 12, min_periods=1).mean()
    df["trend_15m"] = (c > sma_15m).astype(int)
    df["trend_1h"]  = (c > sma_1h).astype(int)

    # ── Time features ─────────────────────────────────────────────────────────
    if "datetime" in df.columns:
        dt = pd.to_datetime(df["datetime"], utc=True)
        df["hour"] = dt.dt.hour
        df["day"]  = dt.dt.dayofweek
    else:
        df["hour"] = 10
        df["day"]  = datetime.now().weekday()

    # ── Relative return vs index (stub = 0 if nifty not available) ───────────
    if "nifty_return" not in df.columns:
        df["nifty_return"]  = 0.0
        df["nifty_trend"]   = 0
        df["relative_return"] = df["return"]
    else:
        df["relative_return"] = df["return"] - df["nifty_return"]
        df["nifty_trend"]     = (df["nifty_return"] > 0).astype(int)

    # ── Derived (EXTRA) features ──────────────────────────────────────────────
    df["return_regime"]  = df["log_return"].rolling(20, min_periods=1).mean().fillna(0)
    df["vol_adj_mom_5"]  = df["momentum_pct_5"] / df["volatility_5"].replace(0, 1e-6)
    df["vol_adj_mom_10"] = df["momentum_pct_10"] / df["volatility_10"].replace(0, 1e-6)
    df["rsi_divergence"] = df["rsi"] - df["rsi"].rolling(10).mean() # simplified
    df["macd_cross"]     = df["macd_pct"] - df["macd_signal_pct"]
    df["vwap_atr_dist"]  = (c - df["vwap"]) / df["atr_14"].replace(0, 1e-6)
    df["bb_squeeze"]     = (
        df["bb_width_pct"] < df["bb_width_pct"].rolling(20, min_periods=1).mean()
    ).astype(int)
    vol_ma5  = v.rolling(5,  min_periods=1).mean()
    df["vol_trend"]    = (vol_ma5 / vol_ma20).fillna(1.0)
    df["candle_score"] = df["body_pct"] * np.sign(df["return"])

    df.fillna(0, inplace=True)
    return df


# ═══════════════════════════════════════════════════════════════════════════════
#  NSELiveFeed
# ═══════════════════════════════════════════════════════════════════════════════

class NSELiveFeed:
    """
    Market data feed for NSE symbols.

    Parameters
    ----------
    symbols : list[str]
        NSE tickers, e.g. ["HDFCBANK", "TCS"].
    mode : "live" | "replay"
        "live"   – fetches real data from Yahoo Finance every `interval` seconds.
        "replay" – streams rows from `replay_csv` at `replay_speed` rows/sec.
    interval : int
        Seconds between live data polls (default 60 = 1-minute bars).
    history_bars : int
        Number of past bars to pre-load for indicator warm-up (default 60).
    replay_csv : str
        Path to CSV for replay mode.
    replay_speed : float
        Bars per second to emit in replay mode (default 1 bar/sec).
    """

    def __init__(
        self,
        symbols:       List[str] = None,
        mode:          str       = "live",
        interval:      int       = 20,
        history_bars:  int       = 60,
        replay_csv:    str       = "data_sheet.csv",
        replay_speed:  float     = 1.0,
        replay_day:    str       = None,   # "YYYY-MM-DD" or None for most recent
        replay_today:  bool      = False,
        granularity:   str       = None,
        ticker_map:    Dict[str, str] = None,
    ):
        self.symbols      = symbols or []
        self.ticker_map   = ticker_map or {}
        self.mode         = mode.lower()
        self.interval     = interval
        self.history_bars = history_bars
        self.replay_csv   = replay_csv
        self.replay_speed = replay_speed
        self.replay_day   = replay_day
        self.replay_today = replay_today
        self.granularity  = granularity or cfg.app.bar_granularity

        if not self.symbols and self.mode == "live":
            logger.warning("No symbols provided to NSELiveFeed in live mode.")
        
        # Market Hours
        self.market_tz    = pytz.timezone(cfg.app.market_timezone)
        self.mkt_open_raw  = cfg.app.market_open
        self.mkt_close_raw = cfg.app.market_close

        # Per-symbol OHLCV history (rolling buffer for indicator computation)
        self._history: Dict[str, pd.DataFrame] = {}

        # Latest computed bar per symbol
        self._latest_bars: Dict[str, Optional[dict]] = {s: None for s in self.symbols}

        if self.mode == "live":
            self._prefetch_history()

    def _get_yf_ticker(self, sym: str) -> str:
        """Resolve a symbol name to a Yahoo Finance ticker."""
        if sym in self.ticker_map:
            return self.ticker_map[sym]
        return sym + YF_SUFFIX

    # ── Public API ────────────────────────────────────────────────────────────

    def get_latest_bars(self) -> Dict[str, Optional[dict]]:
        """
        Fetch / compute the latest bar for every symbol.
        In live mode this makes a Yahoo Finance call.
        Returns {symbol: bar_dict or None}.
        """
        if self.mode == "live":
            return self._fetch_live_bars()
        else:
            raise RuntimeError("Use stream() in replay mode.")

    def stream(self) -> Iterator[Dict[str, dict]]:
        """
        Yield bar batches (all symbols for a given time) indefinitely.
        Returns Iterator[{symbol: bar_dict}].
        """
        if self.mode == "replay":
            yield from self._replay_stream()
        else:
            # 1. Wait for market to open if it's too early
            self._wait_for_market_open()
            # 2. Start live feed
            yield from self._live_stream()

    def is_market_open(self) -> bool:
        """Check if current time is within trading session hours."""
        return market_cal.is_open_now()

    def _wait_for_market_open(self):
        """Block until market opens using professional calendar checks."""
        market_cal.wait_for_open()

    # ── Live mode ─────────────────────────────────────────────────────────────

    def _prefetch_history(self):
        """Download enough history to warm up all rolling indicators."""
        logger.info(f"Pre-fetching {self.history_bars} bars history for {self.symbols} …")
        try:
            import yfinance as yf
        except ImportError:
            logger.warning("yfinance not installed. Run: pip install yfinance")
            return

        # 5m/15m/1h data in yfinance only supports up to 60 days history.
        # If we ask for 6mo at 5m, Yahoo returns an error.
        prefetch_period = "6mo"
        if any(unit in self.granularity for unit in ["m", "h"]):
            prefetch_period = "60d"

        nifty_hist = None
        try:
            nifty_hist = yf.download(
                NIFTY_TICKER, period=prefetch_period, interval=self.granularity,
                progress=False, auto_adjust=True
            )
            if not nifty_hist.empty:
                nifty_hist = nifty_hist[~nifty_hist.index.duplicated(keep='last')]
                nifty_hist.columns = [str(c).lower() for c in nifty_hist.columns]
        except Exception as exc:
            logger.warning(f"Failed to download Nifty history: {exc}")
            pass

        for sym in self.symbols:
            yf_ticker = self._get_yf_ticker(sym)
            try:
                raw = yf.download(
                    yf_ticker, period=prefetch_period, interval=self.granularity,
                    progress=False, auto_adjust=True
                )
                if raw.empty:
                    logger.warning(f"No data for {sym}")
                    continue

                # 1. Flatten MultiIndex columns if present (from yfinance)
                if isinstance(raw.columns, pd.MultiIndex):
                    raw.columns = raw.columns.get_level_values(-1)

                # 2. Lowercase columns BEFORE resetting index
                raw.columns = [str(c).lower() for c in raw.columns]
                
                # 2b. Force unique columns (fixes 'Reindexing' error if multiple columns map to same name)
                raw = raw.loc[:, ~raw.columns.duplicated()]
                
                # 3. Handle index -> column
                raw.index.name = "datetime"
                raw = raw.reset_index()
                
                # Ensure UTC standardization
                raw["datetime"] = pd.to_datetime(raw["datetime"], utc=True)
                
                raw = raw.drop_duplicates(subset=["datetime"], keep='last')
                raw["symbol"] = sym

                if nifty_hist is not None and not nifty_hist.empty and "close" in nifty_hist.columns:
                    nifty_ret = nifty_hist["close"].pct_change().fillna(0)
                    nifty_ret.index = pd.to_datetime(nifty_ret.index, utc=True)
                    raw["datetime"] = pd.to_datetime(raw["datetime"], utc=True)
                    raw = raw.set_index("datetime")
                    raw["nifty_return"] = nifty_ret.reindex(raw.index, fill_value=0)
                    raw = raw.reset_index()

                self._history[sym] = raw.tail(self.history_bars + 10).reset_index(drop=True)
                logger.info(f"  {sym}: {len(self._history[sym])} bars loaded")
            except Exception as exc:
                logger.error(f"Pre-fetch failed for {sym}: {exc}")

    def _fetch_live_bars(self) -> Dict[str, Optional[dict]]:
        """Poll Yahoo Finance for all symbols in a single batch call."""
        try:
            import yfinance as yf
        except ImportError:
            logger.error("yfinance not installed. Run: pip install yfinance")
            return {s: None for s in self.symbols}

        result: Dict[str, Optional[dict]] = {s: None for s in self.symbols}
        
        # 1. Prepare tickers
        all_tickers = [self._get_yf_ticker(s) for s in self.symbols]
        all_tickers.append(NIFTY_TICKER)
        
        t0 = time.time()
        try:
            # 2. Batch download (5d for intraday indicators)
            data = yf.download(
                all_tickers, 
                period="5d" if any(u in self.granularity for u in ["m", "h"]) else "1mo", 
                interval=self.granularity,
                group_by="ticker", progress=False, auto_adjust=True
            )
            fetch_time = time.time() - t0
        except Exception as exc:
            logger.error(f"Batch download failed: {exc}")
            return result

        # 3. Extract Nifty return
        nifty_ret = 0.0
        try:
            # Initialize suppression set if missing
            if not hasattr(self, "_failed_tickers"):
                self._failed_tickers = set()

            nifty_df = data[NIFTY_TICKER]
            if not nifty_df.empty:
                nifty_df.columns = [str(c).lower() for c in nifty_df.columns]
                # Use latest completed candle or current price change
                if "close" in nifty_df.columns:
                    nifty_ret = float(nifty_df["close"].pct_change().iloc[-1] or 0)
                else:
                    if NIFTY_TICKER not in self._failed_tickers:
                        logger.warning(f"Nifty ticker present but 'close' column missing.")
                        self._failed_tickers.add(NIFTY_TICKER)
            else:
                if NIFTY_TICKER not in self._failed_tickers:
                    logger.warning("Nifty data batch was empty.")
                    self._failed_tickers.add(NIFTY_TICKER)
        except Exception as exc:
            logger.debug(f"Nifty extract failed: {exc}")
            pass

        # 4. Process each symbol
        for sym in self.symbols:
            yf_ticker = self._get_yf_ticker(sym)
            try:
                # Robust Indexing: yfinance MultiIndex can be tricky if a ticker missing
                if yf_ticker not in data.columns.levels[0] if isinstance(data.columns, pd.MultiIndex) else yf_ticker not in data.columns:
                    continue
                    
                sym_raw = data[yf_ticker].copy()
                if sym_raw.empty: continue
                
                # Filter broken prices (Close=0 or NaN)
                if sym_raw['Close'].dropna().empty or sym_raw['Close'].iloc[-1] <= 0:
                    if sym not in self._failed_tickers:
                        logger.warning(f"[{sym}] Skipping bar: Data missing or Close=0 (Check clock sync?)")
                        self._failed_tickers.add(sym)
                    continue
                
                # Cleanup and Flatten Columns
                if isinstance(sym_raw.columns, pd.MultiIndex):
                    sym_raw.columns = sym_raw.columns.get_level_values(-1)
                
                sym_raw.columns = [str(c).lower() for c in sym_raw.columns]
                
                # Force unique columns
                sym_raw = sym_raw.loc[:, ~sym_raw.columns.duplicated()]

                sym_raw.index.name = "datetime"
                sym_raw = sym_raw.reset_index()
                
                # Ensure UTC standardization
                sym_raw["datetime"] = pd.to_datetime(sym_raw["datetime"], utc=True)

                sym_raw = sym_raw.drop_duplicates(subset=["datetime"], keep='last')
                sym_raw["symbol"]       = sym
                sym_raw["nifty_return"] = nifty_ret
                
                # Update history and compute indicators
                if sym in self._history:
                    combined = pd.concat([self._history[sym], sym_raw], ignore_index=True)
                    combined = combined.drop_duplicates("datetime", keep='last').sort_values("datetime")
                else:
                    combined = sym_raw
                
                # FINAL SANITY CHECK: Columns and Index must be unique
                combined = combined.loc[:, ~combined.columns.duplicated()]
                
                combined = _build_indicators(combined)
                self._history[sym] = combined.tail(self.history_bars + 10).reset_index(drop=True)
                
                # Debug: Log indicator quality
                if sym == self.symbols[0]: # Log only for first symbol to avoid spam
                    logger.info(f"[{sym}] Buffer updated: {len(combined)} bars | RSI: {combined['rsi'].iloc[-1]:.1f}")
                
                # Final output
                latest = combined.iloc[-1].to_dict()
                result[sym] = latest
                self._latest_bars[sym] = latest
            except Exception as exc:
                logger.error(f"Processing failed for {sym}: {exc}")
                
        return result

    def _live_stream(self) -> Iterator[dict]:
        """Yield all symbols' bars every `interval` seconds indefinitely."""
        logger.info(
            f"Live stream started — symbols: {self.symbols}  "
            f"interval: {self.interval}s"
        )
        while True:
            # Reality Guard: Market Hours
            if not self.is_market_open():
                logger.warning(f"Market Closed (Time: {datetime.now(self.market_tz).strftime('%H:%M')} IST). Shutting down feed.")
                break

            bars = self._fetch_live_bars()
            valid_bars = {s: b for s, b in bars.items() if b is not None}
            if valid_bars:
                yield valid_bars
            logger.info(f"Sleeping {self.interval}s …")
            time.sleep(self.interval)

    # ── Replay mode ───────────────────────────────────────────────────────────

    def _replay_stream(self) -> Iterator[dict]:
        """
        Stream historical bars from CSV in chronological order.

        Day-scoped replay:
          Only bars within NSE trading hours (09:15–15:30 IST) are emitted.
          This means one full run covers ONE real trading day of data, making
          win-rate and return metrics directly comparable to a live session.

          By default (replay_day=None) we replay the MOST RECENT trading day
          present in the CSV. Set replay_day="YYYY-MM-DD" to pick a specific day.
        """
        import pytz
        logger.info(f"Replay mode — initialization …")

        if self.replay_today:
            df_all = self._download_replay_data()
            if df_all.empty:
                logger.error("Direct download failed or returned no data.")
                return
        else:
            logger.info(f"Loading {self.replay_csv} …")
            df_all = pd.read_csv(self.replay_csv)
            df_all["datetime"] = pd.to_datetime(df_all["datetime"], utc=True)

        df_all.sort_values("datetime", inplace=True)
        df_all.reset_index(drop=True, inplace=True)

        if self.symbols:
            original_len = len(df_all)
            df_all = df_all[df_all["symbol"].isin(self.symbols)]
            if df_all.empty and original_len > 0:
                logger.error(f"Filtered out ALL symbols. Your symbols: {self.symbols}. symbols in CSV: {df_all['symbol'].unique() if not df_all.empty else 'Unknown'}")
                # Note: df_all is empty here, so we can't get unique symbols easily from it. 
                # Let's get them from the original df before filtering.

        # ── Refined symbol filtering with feedback ───────────────────────────
        if self.symbols:
            df_symbols = pd.read_csv(self.replay_csv, usecols=["symbol"])["symbol"].unique()
            matches = [s for s in self.symbols if s in df_symbols]
            if not matches:
                logger.error(f"None of your requested symbols {self.symbols} were found in {self.replay_csv}.")
                logger.info(f"Available symbols in CSV: {list(df_symbols)[:10]}...")
                return
            df_all = df_all[df_all["symbol"].isin(matches)]

        # ── Filter to NSE trading hours (09:15–15:30 IST) ────────────────────
        ist = pytz.timezone("Asia/Kolkata")
        dt_ist = df_all["datetime"].dt.tz_convert(ist)
        
        # Check if this is Daily data
        # Heuristic: If all bars share the same time-of-day (usually 05:30 IST for midnight UTC), it's Daily
        is_daily = False
        if not dt_ist.empty:
            time_counts = dt_ist.dt.time.nunique()
            is_daily = (time_counts == 1)
        
        # ── Intelligence: Automatic Intraday Fallback ─────────────────────────
        # ONLY fallback to download if:
        # a) CSV has daily bars AND 
        # b) Target day is recent (< 60 days) OR we want to force 'today'
        is_recent = False
        if self.replay_day:
            try:
                days_diff = (datetime.now(timezone.utc).date() - pd.to_datetime(self.replay_day).date()).days
                is_recent = days_diff < 60
            except: pass
        else:
            is_recent = True # Recent if not specified (defaults to today)

        if is_daily and not self.replay_today and is_recent:
             logger.warning(f"Detected Daily bars for a recent date ({self.replay_day or 'today'}). Fallback to Intraday download for 'Live Feel'...")
             self.replay_today = True
             yield from self._replay_stream()
             return 
             
        if not is_daily:
            market_open  = pd.Timestamp("09:15", tz=ist).time()
            market_close = pd.Timestamp("15:30", tz=ist).time()
            in_session   = (dt_ist.dt.time >= market_open) & (dt_ist.dt.time <= market_close)
            df_all = df_all[in_session].reset_index(drop=True)
            if not df_all.empty:
                dt_ist = df_all["datetime"].dt.tz_convert(ist)
        else:
            logger.info(f"Using Daily bars (Time-of-day: {dt_ist.iloc[0].time()})")

        if df_all.empty:
            logger.error("No bars remaining after filtering. Check your data range and symbol settings.")
            return

        # ── Scope to a single trading day ─────────────────────────────────────
        replay_day = getattr(self, "replay_day", None)
        if replay_day:
            day_str  = str(replay_day)
            df_day   = df_all[dt_ist.dt.date.astype(str) == day_str]
            if df_day.empty:
                logger.warning(f"No bars found for replay_day={day_str}. Using most recent day.")
                replay_day = None
            else:
                df_all = df_day.reset_index(drop=True)
                dt_ist = df_all["datetime"].dt.tz_convert(ist)

        if replay_day is None:
            # Use the most recent trading day in the CSV
            most_recent_date = dt_ist.max().date()
            replay_day = most_recent_date
            logger.info(f"Automatically selecting last trading day: {most_recent_date}")

        # ── Execution: Stream Target Day while maintaining history warm-up ──
        # We only EMIT bars for the target day, but we use the earlier bars
        # in the CSV/Dataframe to warm up the technical indicators.
        target_day_str = str(replay_day)
        df_target      = df_all[dt_ist.dt.date.astype(str) == target_day_str]
        
        if df_target.empty:
            logger.error(f"Target day {target_day_str} not found in dataset.")
            return

        target_times = df_target["datetime"].unique()
        logger.info(f"Replaying {len(df_target):,} bars for {target_day_str} across {df_target['symbol'].nunique()} symbols")
        
        grouped = df_all.groupby("datetime")
        sleep_time = 1.0 / max(self.replay_speed, 0.001)

        for dt, group in grouped:
            # Only process if this bar is part of our target replay day
            if dt not in target_times:
                # Still push to history for warm-up, but don't yield (don't "emit" to executor)
                for _, row in group.iterrows():
                    sym = row["symbol"]
                    if sym not in self._history: self._history[sym] = pd.DataFrame()
                    self._history[sym] = pd.concat([self._history[sym], pd.DataFrame([row])], ignore_index=True).tail(self.history_bars + 10)
                continue

            batch = {}
            for _, row in group.iterrows():
                sym = row["symbol"]

                if sym not in self._history:
                    self._history[sym] = pd.DataFrame()

                new_row = pd.DataFrame([row.to_dict()])
                self._history[sym] = pd.concat(
                    [self._history[sym], new_row], ignore_index=True
                ).tail(self.history_bars + 10)

                buf = self._history[sym].copy()
                buf = _build_indicators(buf)
                self._history[sym] = buf

                bar = buf.iloc[-1].to_dict()
                bar["symbol"] = sym
                batch[sym] = bar

            if batch:
                yield batch

            if self.replay_speed < 1000:
                time.sleep(sleep_time)

    def _download_replay_data(self) -> pd.DataFrame:
        """Download today's intraday bars directly from yfinance for all symbols."""
        logger.info(f"Direct download mode — fetching today's ({self.granularity}) bars for: {self.symbols}")
        import yfinance as yf
        import numpy as np

        # Safety Check: yfinance only provides intraday bars for the last 60 days.
        # If the requested replay_day is older, we must bail to avoid forward-testing on today's data.
        if self.replay_day:
            try:
                target_dt = pd.to_datetime(self.replay_day).date()
                today_dt  = datetime.now(timezone.utc).date()
                if (today_dt - target_dt).days > 60:
                    logger.error(f"Cannot download historical intraday bars for {self.replay_day}. (Max 60 days). Use --replay-csv with intraday data.")
                    return pd.DataFrame()
            except Exception as exc:
                logger.debug(f"Date check failed: {exc}")

        all_tickers = [self._get_yf_ticker(s) for s in self.symbols] + [NIFTY_TICKER]
        
        try:
            # Fetch last few days to ensure enough data for indicators
            data = yf.download(
                all_tickers, period="5d", interval=self.granularity, 
                group_by="ticker", progress=False, auto_adjust=True
            )
        except Exception as e:
            logger.error(f"YFinance download failed: {e}")
            return pd.DataFrame()
        
        if data.empty:
            return pd.DataFrame()
            
        # 1. Get Nifty return
        nifty_ret = pd.DataFrame()
        try:
            nifty_df = data[NIFTY_TICKER].copy()
            if not nifty_df.empty:
                nifty_df.columns = [str(c).lower() for c in nifty_df.columns]
                # Fix Nifty ticker data if missing columns
                if "close" in nifty_df.columns:
                    nifty_df["nifty_return"] = nifty_df["close"].pct_change().fillna(0)
                    nifty_ret = nifty_df[["nifty_return"]]
                    nifty_ret.index = pd.to_datetime(nifty_ret.index, utc=True)
        except: pass

        # 2. Process each symbol
        dfs = []
        for sym in self.symbols:
            yf_ticker = self._get_yf_ticker(sym)
            try:
                if isinstance(data.columns, pd.MultiIndex):
                     raw = data[yf_ticker].copy()
                else:
                     # Single symbol case
                     raw = data.copy()
                
                if raw.empty or "Close" not in raw.columns: 
                    logger.warning(f"No data for {sym}")
                    continue
                
                raw.columns = [str(c).lower() for c in raw.columns]
                raw = raw.loc[:, ~raw.columns.duplicated()]
                raw.index.name = "datetime"
                raw = raw.reset_index()
                raw["datetime"] = pd.to_datetime(raw["datetime"], utc=True)
                raw["symbol"] = sym
                
                # Join Nifty
                if not nifty_ret.empty:
                    raw = raw.set_index("datetime")
                    raw = raw.join(nifty_ret, how="left").fillna(0)
                    raw = raw.reset_index()

                # Build indicators
                processed = _build_indicators(raw)
                dfs.append(processed)
                
            except Exception as e:
                logger.error(f"Failed to process {sym} for direct replay: {e}")
                
        if not dfs: return pd.DataFrame()
        
        df_all = pd.concat(dfs).sort_values("datetime").reset_index(drop=True)
        
        # Finally, scope to only the desired day or the most recent
        ist = pytz.timezone("Asia/Kolkata")
        dt_ist = df_all["datetime"].dt.tz_convert(ist)
        
        target_day = getattr(self, "replay_day", None)
        if target_day:
            df_day = df_all[dt_ist.dt.date.astype(str) == str(target_day)].reset_index(drop=True)
            if df_day.empty:
                logger.warning(f"No 5m bars found for date {target_day} in download. Fallback to most recent.")
                target_day = None
            else:
                logger.info(f"Prepared {len(df_day)} bars for specific date: {target_day}")
                return df_day
                
        if target_day is None:
            most_recent_date = dt_ist.max().date()
            df_day = df_all[dt_ist.dt.date == most_recent_date].reset_index(drop=True)
            logger.info(f"Prepared {len(df_day)} bars for most recent day: {most_recent_date}")
            return df_day
            
        return df_all

    # ── Utility ───────────────────────────────────────────────────────────────

    @staticmethod
    def resolve_watchlist() -> List[str]:
        """Read symbols from watchlist.json or environment."""
        path = "watchlist.json"
        if os.path.exists(path):
            try:
                with open(path) as f:
                    data = json.load(f)
                    if isinstance(data, list):
                        return data
            except Exception as exc:
                logger.error(f"Failed to read {path}: {exc}")
        return []

    def latest(self, symbol: str) -> Optional[dict]:

        """Return the last bar dict computed for a symbol (live mode)."""
        return self._latest_bars.get(symbol)