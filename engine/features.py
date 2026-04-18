import pandas as pd
import numpy as np
from utils.logger import Logger
from config import cfg as config


class FeatureGenerator:

    def __init__(self):
        self.logger = Logger("FeatureGen")

    def generate(self, df: pd.DataFrame, nifty_df: pd.DataFrame = None):
        df = df.copy()
        df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
        df = df.sort_values("datetime")

        # ---------------- MARKET CONTEXT ----------------
        if nifty_df is not None and not nifty_df.empty:
            ndf = nifty_df.copy()
            ndf["datetime"] = pd.to_datetime(ndf["datetime"], utc=True)
            ndf["nifty_return"] = ndf["close"].pct_change()
            ndf["nifty_ma_20"] = ndf["close"].rolling(20).mean()
            ndf["nifty_trend"] = (ndf["close"] > ndf["nifty_ma_20"]).astype(int)
            # Keep only needed columns for merge
            ndf = ndf[["datetime", "nifty_return", "nifty_trend"]]
            df = pd.merge(df, ndf, on="datetime", how="left")
            df["relative_return"] = df["close"].pct_change() - df["nifty_return"]
        else:
            df["nifty_return"] = 0
            df["nifty_trend"] = 0
            df["relative_return"] = 0

        # ---------------- PRICE ----------------
        df["return"] = df["close"].pct_change()
        df["log_return"] = np.log(df["close"] / df["close"].shift(1))
        
        # 🔥 Target Engineering: Forward returns for meta-model
        df["future_return_5"] = (df["close"].shift(-5) / df["close"]) - 1
        df["future_return_10"] = (df["close"].shift(-10) / df["close"]) - 1

        # ---------------- TIME / SESSION ----------------
        df["hour"] = df["datetime"].dt.hour
        df["minute"] = df["datetime"].dt.minute
        df["day"] = df["datetime"].dt.dayofweek
        
        # Indian Market Phases (Approximate)
        # 09:15 - 10:30 (Open), 12:00 - 13:30 (Lunch), 14:30 - 15:30 (Closing)
        df["is_opening"] = ((df["hour"] == 9) & (df["minute"] >= 15)) | ((df["hour"] == 10) & (df["minute"] <= 30))
        df["is_lunch"] = (df["hour"] >= 12) & (df["hour"] <= 13)
        df["is_closing"] = (df["hour"] >= 14) & (df["hour"] <= 15)
        df[["is_opening", "is_lunch", "is_closing"]] = df[["is_opening", "is_lunch", "is_closing"]].astype(int)
        
        # Combined Session Phase (0-Normal, 1-Open, 2-Lunch, 3-Close)
        df["session_phase"] = 0
        df.loc[df["is_opening"] == 1, "session_phase"] = 1
        df.loc[df["is_lunch"] == 1, "session_phase"] = 2
        df.loc[df["is_closing"] == 1, "session_phase"] = 3

        # ---------------- MOVING AVG ----------------
        for w in [5, 10, 20, 50]:
            df[f"ma_{w}"] = df["close"].rolling(w).mean()
            df[f"ema_{w}"] = df["close"].ewm(span=w).mean()
            # 🔥 Scale-Invariant MA Ratios
            df[f"close_ma_{w}_ratio"] = df["close"] / df[f"ma_{w}"]

        # ---------------- TREND STRENGTH ----------------
        df["ma_ratio"] = df["ma_5"] / df["ma_20"]
        df["ma_spread"] = abs(df["ma_5"] - df["ma_20"]) / df["close"]
        df["trend_strength"] = abs(df["ma_5"] - df["ma_20"])

        # ---------------- PRICE POSITION ----------------
        df["close_to_high"] = df["close"] / df["high"]
        df["close_to_low"] = df["close"] / df["low"]

        # ---------------- STRUCTURE (Support/Resist) ----------------
        df["rolling_high_20"] = df["high"].rolling(20).max()
        df["rolling_low_20"] = df["low"].rolling(20).min()
        df["support_distance"] = (df["close"] - df["rolling_low_20"]) / df["close"]
        df["resistance_distance"] = (df["rolling_high_20"] - df["close"]) / df["close"]

        # ---------------- GAP ----------------
        df["prev_close"] = df["close"].shift(1)
        df["gap"] = df["open"] - df["prev_close"]
        df["gap_pct"] = (df["open"] / df["prev_close"]) - 1
        # Set gap/gap_pct to zero if not first bar of day
        df.loc[df["hour"] != 9, ["gap", "gap_pct"]] = 0

        # ---------------- VWAP ----------------
        # Volume-Weighted Average Price (Reset Daily)
        df["date"] = df["datetime"].dt.date
        cum_vol_price = (df["volume"] * (df["high"] + df["low"] + df["close"]) / 3).groupby(df["date"]).cumsum()
        cum_vol = df["volume"].groupby(df["date"]).cumsum()
        df["vwap"] = cum_vol_price / cum_vol
        df["price_vs_vwap"] = df["close"] / df["vwap"]

        # ---------------- ATR ----------------
        # Average True Range
        df["tr"] = np.maximum(df["high"] - df["low"], 
                   np.maximum(abs(df["high"] - df["close"].shift(1)), 
                              abs(df["low"] - df["close"].shift(1))))
        df["atr_14"] = df["tr"].rolling(14).mean()
        df["atr_pct"] = df["atr_14"] / df["close"]

        # ---------------- ADX (Trend Strength) ----------------
        # Standard ADX(14)
        up_move = df["high"].diff()
        down_move = df["low"].shift(1) - df["low"]
        df["plus_dm"] = np.where((up_move > down_move) & (up_move > 0), up_move, 0)
        df["minus_dm"] = np.where((down_move > up_move) & (down_move > 0), down_move, 0)
        
        # Smooth TR, DM+ and DM-
        s_tr = df["tr"].ewm(span=14).mean()
        s_pdm = df["plus_dm"].ewm(span=14).mean()
        s_mdm = df["minus_dm"].ewm(span=14).mean()
        
        df["plus_di"] = 100 * (s_pdm / s_tr)
        df["minus_di"] = 100 * (s_mdm / s_tr)
        dx = 100 * (abs(df["plus_di"] - df["minus_di"]) / (df["plus_di"] + df["minus_di"]))
        df["adx"] = dx.ewm(span=14).mean()

        # ---------------- MOMENTUM (Normalized %) ----------------
        for w in [3, 5, 10]:
            df[f"momentum_pct_{w}"] = (df["close"] - df["close"].shift(w)) / df["close"]
        df["price_acceleration"] = df["momentum_pct_3"].diff()

        # ---------------- VOLATILITY ----------------
        for w in [5, 10, 20]:
            df[f"volatility_{w}"] = df["return"].rolling(w).std()
        df["vol_ratio"] = df["volatility_5"] / df["volatility_20"]

        # ---------------- RSI ----------------
        delta = df["close"].diff()
        gain = (delta.where(delta > 0, 0)).rolling(14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
        rs = gain / loss
        df["rsi"] = 100 - (100 / (1 + rs))

        # ---------------- MACD (Normalized %) ----------------
        ema12 = df["close"].ewm(span=12).mean()
        ema26 = df["close"].ewm(span=26).mean()
        df["macd_pct"] = (ema12 - ema26) / df["close"]
        df["macd_signal_pct"] = df["macd_pct"].ewm(span=9).mean()

        # ---------------- BOLLINGER (Normalized %) ----------------
        ma20 = df["close"].rolling(20).mean()
        std20 = df["close"].rolling(20).std()
        df["bb_upper"] = ma20 + 2 * std20
        df["bb_lower"] = ma20 - 2 * std20
        df["bb_width_pct"] = (df["bb_upper"] - df["bb_lower"]) / df["close"]

        # ---------------- VOLUME / LIQUIDITY ----------------
        df["vol_ma_20"] = df["volume"].rolling(20).mean()
        df["vol_ratio"] = df["volume"] / df["vol_ma_20"]
        df["volume_spike"] = df["volume"] / df["volume"].rolling(20).mean()
        # Order Flow Proxy (Imbalance)
        df["order_imbalance"] = (df["close"] - df["low"]) / (df["high"] - df["low"]) - 0.5

        # ---------------- CANDLE (Normalized %) ----------------
        df["body_pct"] = (df["close"] - df["open"]) / df["close"]
        df["range_pct"] = (df["high"] - df["low"]) / df["close"]

        # ---------------- PIVOTS (Institutional Structure) ----------------
        # Calculate Daily Pivot Points
        daily = df.groupby(df["date"]).agg({"high": "max", "low": "min", "close": "last"}).shift(1)
        daily.columns = ["d_high", "d_low", "d_close"]
        df = df.merge(daily, left_on="date", right_index=True, how="left")
        
        df["pivot"] = (df["d_high"] + df["d_low"] + df["d_close"]) / 3
        df["r1"] = (2 * df["pivot"]) - df["d_low"]
        df["s1"] = (2 * df["pivot"]) - df["d_high"]
        
        df["pivot_dist"] = (df["close"] / df["pivot"]) - 1
        df["r1_dist"] = (df["close"] / df["r1"]) - 1
        df["s1_dist"] = (df["close"] / df["s1"]) - 1
        
        # ---------------- TREND ----------------
        df["trend"] = (df["ma_10"] > df["ma_50"]).astype(int)

        # 🚀 MTF Signal Approximations (If higher resolution data missing)
        # We only compute these if BACKFILL_ALLOW_APPROX is true
        if config.app.backfill_allow_approx:
            # We check for missing columns OR columns that are purely zero/NaN (from failed joins)
            def is_empty(c): return c not in df.columns or df[c].isna().all() or (df[c] == 0).all()

            if is_empty("rsi_15m"):
                # 15m is roughly 3x the 5m window
                df["rsi_15m"] = 100 - (100 / (1 + (delta.where(delta > 0, 0).rolling(14*3).mean() / delta.where(delta < 0, 0).abs().rolling(14*3).mean())))
            
            if is_empty("rsi_1h"):
                # 1h is 12x the 5m window (or use 1h data if interval is 1h)
                df["rsi_1h"] = 100 - (100 / (1 + (delta.where(delta > 0, 0).rolling(14*12).mean() / delta.where(delta < 0, 0).abs().rolling(14*12).mean())))

            if is_empty("macd_pct_15m"):
                e12 = df["close"].ewm(span=12*3).mean()
                e26 = df["close"].ewm(span=26*3).mean()
                df["macd_pct_15m"] = (e12 - e26) / df["close"]
                
            if is_empty("macd_pct_1h"):
                e12 = df["close"].ewm(span=12*12).mean()
                e26 = df["close"].ewm(span=26*12).mean()
                df["macd_pct_1h"] = (e12 - e26) / df["close"]

            if is_empty("trend_15m"):
                 df["trend_15m"] = (df["close"].rolling(10*3).mean() > df["close"].rolling(50*3).mean()).astype(int)
            
            if is_empty("trend_1h"):
                 df["trend_1h"] = (df["close"].rolling(10*12).mean() > df["close"].rolling(50*12).mean()).astype(int)

        # 🔍 FILL NA INSTEAD OF DROPPING
        df = df.replace([np.inf, -np.inf], np.nan).fillna(0)

        # Cleanup internal keys
        drop_cols = ["date", "tr", "prev_close", "rolling_high_20", "rolling_low_20", "plus_dm", "minus_dm", "plus_di", "minus_di"]
        df = df.drop(columns=drop_cols, errors="ignore")

        self.logger.success(f"Features ready: {len(df)} rows")

        return df