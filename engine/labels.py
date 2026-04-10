import pandas as pd
from utils.logger import Logger


class LabelGenerator:

    def __init__(self):
        self.logger = Logger("LabelGen")

    def generate(self, df: pd.DataFrame, horizon=5):

        self.logger.info("Generating labels...")

        # dynamic threshold based on volatility + trade costs (Delivery: 0.5% round-trip)
        COST = 0.005 
        df["vol_threshold"] = df["return"].rolling(50).std()
        
        # Horizons requested by user
        df["future_return_5"] = df["close"].shift(-5) / df["close"] - 1
        df["future_return_10"] = df["close"].shift(-10) / df["close"] - 1
        
        # Primary Target
        df["future_return"] = df["future_return_5"]

        # 🎯 multi-class label (Adaptive + Cost-Aware)
        df["target"] = 0
        # Only BUY if move > volatility + 0.5% cost
        df.loc[df["future_return"] > (df["vol_threshold"] + COST), "target"] = 1
        # Only SELL if move < -volatility - 0.5% cost
        df.loc[df["future_return"] < (-df["vol_threshold"] - COST), "target"] = -1

        # Add label (target + 1) for 0,1,2
        df["label"] = df["target"] + 1

        # ---------------- TRADE CONTEXT ----------------
        # Shifted so they are features for the current candle (no leakage)
        df["last_signal"] = df["target"].shift(1)
        df["prev_label"] = df["label"].shift(1)
        
        # Bars since last Buy/Sell Signal
        is_signal = (df["target"] != 0).astype(int)
        # Simplified: just count bars since last action
        df["holding_time"] = (df["target"] == 0).astype(int).groupby(df["target"].ne(0).cumsum()).cumcount()

        # CLEANUP (ONLY where future is unknown or threshold is not ready)
        df = df.dropna(subset=["future_return_10", "vol_threshold"])

        self.logger.success("Labels generated")

        return df