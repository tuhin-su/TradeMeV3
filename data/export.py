import os
import pandas as pd
from sqlalchemy import create_engine

from config import cfg as config
from utils.logger import Logger
from urllib.parse import quote_plus


class Exporter:

    def __init__(self):
        self.logger = Logger("Exporter")
        password = quote_plus(config.db.password)

        self.engine = create_engine(
            f"postgresql://{config.db.user}:{password}"
            f"@{config.db.host}:{config.db.port}/{config.db.name}"
        )
        
        self.export_dir = config.app.data_export_path
        # extrat folder name
        self.export_dir = os.path.dirname(self.export_dir)
        os.makedirs(self.export_dir, exist_ok=True)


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
            trend, target, label, meta_label,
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