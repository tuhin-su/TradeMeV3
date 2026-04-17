import pandas as pd
import numpy as np
from utils.logger import Logger

class LabelGenerator:
    """
    Implements Triple Barrier Method (TBM) for robust labeling.
    Labels represent which barrier is hit first: PT (Profit), SL (Stop Loss), or Time.
    """

    def __init__(self):
        self.logger = Logger("LabelGen")

    def generate(self, df: pd.DataFrame, horizon=15):
        """
        Generates TBM labels.
        - Primary Label: {1: BUY, 0: HOLD, -1: SELL}
        - Meta Label: {1: Profit, 0: No Profit}
        """
        self.logger.info(f"Generating TBM labels (horizon={horizon})...")
        df = df.copy()

        # 1. Dynamic Barriers (Vol-adjusted)
        # Use volatility_20 if present, else fallback to log_return std
        if "volatility_20" in df.columns:
            vol = df["volatility_20"]
        else:
            vol = df["return"].rolling(20).std()
            df["volatility_20"] = vol

        # PT mult = 2.0, SL mult = 1.0 (Conservative Risk/Reward)
        pt_mult = 2.0
        sl_mult = 1.0
        
        # Calculate thresholds
        df["pt_barrier"] = df["close"] * (1 + (vol * pt_mult))
        df["sl_barrier"] = df["close"] * (1 - (vol * sl_mult))

        # 2. Triple Barrier Search
        # Vectorized version for performance
        n = len(df)
        labels = np.zeros(n)
        meta_labels = np.zeros(n)
        returns = np.zeros(n)

        close = df["close"].values
        high = df["high"].values
        low = df["low"].values
        pt = df["pt_barrier"].values
        sl = df["sl_barrier"].values

        # Fast search for each bar
        for i in range(n - horizon):
            # Window of future prices
            win_high = high[i+1 : i+1+horizon]
            win_low = low[i+1 : i+1+horizon]
            win_close = close[i+1 : i+1+horizon]
            
            # Check PT hit
            pt_hits = np.where(win_high >= pt[i])[0]
            # Check SL hit
            sl_hits = np.where(win_low <= sl[i])[0]
            
            first_pt = pt_hits[0] if len(pt_hits) > 0 else 999
            first_sl = sl_hits[0] if len(sl_hits) > 0 else 999
            
            if first_pt < first_sl and first_pt < horizon:
                labels[i] = 1   # Buy signal (hits PT first)
                meta_labels[i] = 1
                returns[i] = (pt[i] - close[i]) / close[i]
            elif first_sl < first_pt and first_sl < horizon:
                labels[i] = -1  # Sell signal (hits SL first)
                meta_labels[i] = 0
                returns[i] = (sl[i] - close[i]) / close[i]
            else:
                # Vertical Barrier (Time)
                labels[i] = 0
                meta_labels[i] = 0
                returns[i] = (win_close[-1] - close[i]) / close[i]

        df["target"] = labels
        df["label"] = labels + 1  # 0: SELL, 1: HOLD, 2: BUY
        df["meta_label"] = meta_labels
        df["future_return"] = returns

        # Pre-calculate shifted metrics for features (no leakage)
        df["last_target"] = df["target"].shift(1)
        df["prev_meta"] = df["meta_label"].shift(1)

        # Cleanup
        df = df.iloc[:-horizon].dropna(subset=["volatility_20"])
        
        counts = df["label"].value_counts().to_dict()
        self.logger.success(f"TBM Labels Generated: {counts}")
        
        return df