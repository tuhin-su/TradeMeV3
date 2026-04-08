import os
import pandas as pd
from sqlalchemy import create_engine

from config import config
from utils.logger import Logger
from urllib.parse import quote_plus


class Exporter:

    def __init__(self, export_dir="exports"):
        self.logger = Logger("Exporter")
        password = quote_plus(config.DB_PASS)

        self.engine = create_engine(
            f"postgresql://{config.DB_USER}:{password}"
            f"@{config.DB_HOST}:{config.DB_PORT}/{config.DB_NAME}"
        )

        self.export_dir = export_dir
        os.makedirs(self.export_dir, exist_ok=True)

    # -------------------------------------------------
    def export_stocks(self):
        df = pd.read_sql("SELECT * FROM stocks ORDER BY symbol;", self.engine)
        df.to_csv(f"{self.export_dir}/stocks.csv", index=False)
        self.logger.success(f"Stocks exported ({len(df)})")

    # -------------------------------------------------
    def export_features(self):
        df = pd.read_sql("SELECT * FROM features", self.engine)
        df.to_csv(f"{self.export_dir}/features.csv", index=False)
        self.logger.success("Features exported")

    # -------------------------------------------------
    def export_data_sheet(self, chunk_size=50000):

        query = """
        SELECT 
            symbol, datetime, open, high, low, close, volume,
            hour, day,
            return, log_return, nifty_return, relative_return, nifty_trend,
            close_ma_5_ratio, close_ma_10_ratio, close_ma_20_ratio, close_ma_50_ratio, ma_ratio,
            rsi, momentum_pct_3, momentum_pct_5, momentum_pct_10,
            volatility_5, volatility_10, volatility_20,
            macd_pct, macd_signal_pct, bb_width_pct,
            vol_ratio, volume_spike,
            close_to_high, close_to_low, body_pct, range_pct,
            rsi_15m, macd_pct_15m, trend_15m,
            rsi_1h, macd_pct_1h, trend_1h,
            trend, target, label,
            vwap, price_vs_vwap, atr_14, gap, gap_pct, adx, trend_strength, future_return_5, future_return_10
        FROM features
        ORDER BY symbol, datetime
        """

        file_path = f"{self.export_dir}/data_sheet.csv"

        first = True
        total = 0

        for chunk in pd.read_sql(query, self.engine, chunksize=chunk_size):
            chunk = chunk.dropna()

            chunk.to_csv(
                file_path,
                mode="w" if first else "a",
                header=first,
                index=False
            )

            total += len(chunk)
            first = False

            self.logger.info(f"Chunk → {len(chunk)} rows")

        self.logger.success(f"Data sheet ready ({total} rows)")

    # -------------------------------------------------
    def export_all(self):
        self.export_stocks()
        self.export_features()
        self.export_data_sheet()