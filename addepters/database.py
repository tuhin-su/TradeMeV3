import json
import psycopg2
import pandas as pd
from psycopg2.extras import execute_batch
from config import config
from utils.logger import Logger


class Database:

    def __init__(self):
        self.logger = Logger("Database")

        self.conn = psycopg2.connect(
            host=config.DB_HOST,
            port=config.DB_PORT,
            database=config.DB_NAME,
            user=config.DB_USER,
            password=config.DB_PASS
        )
        self.conn.autocommit = True

        self._create_tables()
        self._load_stocks()

    # -------------------------------------------------
    # 🔥 CREATE TABLES
    # -------------------------------------------------
    def _create_tables(self):
        cursor = self.conn.cursor()

        # stocks
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS stocks (
            id SERIAL PRIMARY KEY,
            symbol VARCHAR(50) UNIQUE,
            name VARCHAR(100),
            exch_seg VARCHAR(10),
            token VARCHAR(20),
            created_at TIMESTAMP DEFAULT NOW()
        );
        """)

        # candles
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS candles (
            id BIGSERIAL PRIMARY KEY,
            symbol VARCHAR(50),
            timeframe VARCHAR(10),
            datetime TIMESTAMPTZ,
            open DOUBLE PRECISION,
            high DOUBLE PRECISION,
            low DOUBLE PRECISION,
            close DOUBLE PRECISION,
            volume BIGINT,
            UNIQUE(symbol, timeframe, datetime)
        );
        """)

        cursor.execute("""
        CREATE INDEX IF NOT EXISTS idx_candles_symbol_time
        ON candles(symbol, timeframe, datetime DESC);
        """)

        # features (User's Exact 53-Column List)
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS features (
            id BIGSERIAL PRIMARY KEY,
            symbol VARCHAR(50),
            timeframe VARCHAR(10),
            datetime TIMESTAMPTZ,
            open DOUBLE PRECISION,
            high DOUBLE PRECISION,
            low DOUBLE PRECISION,
            close DOUBLE PRECISION,
            volume BIGINT,

            hour INT,
            day INT,

            return DOUBLE PRECISION,
            log_return DOUBLE PRECISION,
            nifty_return DOUBLE PRECISION,
            relative_return DOUBLE PRECISION,
            nifty_trend INT,

            close_ma_5_ratio DOUBLE PRECISION,
            close_ma_10_ratio DOUBLE PRECISION,
            close_ma_20_ratio DOUBLE PRECISION,
            close_ma_50_ratio DOUBLE PRECISION,
            ma_ratio DOUBLE PRECISION,

            rsi DOUBLE PRECISION,
            momentum_pct_3 DOUBLE PRECISION,
            momentum_pct_5 DOUBLE PRECISION,
            momentum_pct_10 DOUBLE PRECISION,

            volatility_5 DOUBLE PRECISION,
            volatility_10 DOUBLE PRECISION,
            volatility_20 DOUBLE PRECISION,

            macd_pct DOUBLE PRECISION,
            macd_signal_pct DOUBLE PRECISION,
            bb_width_pct DOUBLE PRECISION,

            vol_ratio DOUBLE PRECISION,
            volume_spike DOUBLE PRECISION,

            close_to_high DOUBLE PRECISION,
            close_to_low DOUBLE PRECISION,
            body_pct DOUBLE PRECISION,
            range_pct DOUBLE PRECISION,

            rsi_15m DOUBLE PRECISION,
            macd_pct_15m DOUBLE PRECISION,
            trend_15m INT,

            rsi_1h DOUBLE PRECISION,
            macd_pct_1h DOUBLE PRECISION,
            trend_1h INT,

            trend INT,
            target INT,
            label INT,

            vwap DOUBLE PRECISION,
            price_vs_vwap DOUBLE PRECISION,
            atr_14 DOUBLE PRECISION,
            gap DOUBLE PRECISION,
            gap_pct DOUBLE PRECISION,
            adx DOUBLE PRECISION,
            trend_strength DOUBLE PRECISION,
            future_return_5 DOUBLE PRECISION,
            future_return_10 DOUBLE PRECISION,

            UNIQUE(symbol, timeframe, datetime)
        );
        """)

        cursor.close()
        self.logger.success("Tables created / verified")

    # -------------------------------------------------
    # 📥 LOAD STOCKS
    # -------------------------------------------------
    def _load_stocks(self):
        try:
            with open(config.STOCK_FILE) as f:
                data = json.load(f)

            cursor = self.conn.cursor()

            query = """
            INSERT INTO stocks (symbol, name, exch_seg, token)
            VALUES (%s, %s, %s, %s)
            ON CONFLICT (symbol) DO NOTHING;
            """

            records = [(i.get("symbol"), i.get("name"), i.get("exch_seg"), i.get("token")) for i in data]

            execute_batch(cursor, query, records)
            cursor.close()

            self.logger.success(f"Inserted {len(records)} stocks")

        except Exception as e:
            self.logger.error(f"Stock load failed: {e}")

    # -------------------------------------------------
    # 📊 INSERT CANDLES
    # -------------------------------------------------
    def insert_candles(self, df, symbol, timeframe="5m"):
        cursor = self.conn.cursor()

        query = """
        INSERT INTO candles (
            symbol, timeframe, datetime,
            open, high, low, close, volume
        )
        VALUES (%s,%s,%s,%s,%s,%s,%s,%s)
        ON CONFLICT DO NOTHING;
        """

        records = [
            (
                symbol, timeframe, r["datetime"],
                float(r["open"]), float(r["high"]),
                float(r["low"]), float(r["close"]),
                int(r["volume"]) if pd.notnull(r["volume"]) else 0
            )
            for _, r in df.iterrows()
        ]

        execute_batch(cursor, query, records, page_size=100)
        cursor.close()

        self.logger.success(f"Candles inserted → {symbol}")

    # -------------------------------------------------
    # 🧠 INSERT FEATURES
    # -------------------------------------------------
    def insert_features(self, df, symbol, timeframe="5m"):
        cursor = self.conn.cursor()

        query = """
        INSERT INTO features (
            symbol, timeframe, datetime,
            open, high, low, close, volume,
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
        )
        VALUES (
            %s,%s,%s,%s,%s,%s,%s,%s,%s,%s, -- 10
            %s,%s,%s,%s,%s,%s,%s,%s,%s,%s, -- 20
            %s,%s,%s,%s,%s,%s,%s,%s,%s,%s, -- 30
            %s,%s,%s,%s,%s,%s,%s,%s,%s,%s, -- 40
            %s,%s,%s,%s,%s,%s,%s,%s,%s,%s, -- 50
            %s,%s,%s,%s                     -- 54
        )
        ON CONFLICT DO NOTHING;
        """

        records = []

        for _, r in df.iterrows():
            if pd.isna(r.get("target")):
                continue  # skip incomplete labels

            records.append((
                symbol, timeframe, r["datetime"],
                float(r["open"]), float(r["high"]), float(r["low"]), float(r["close"]), int(r["volume"]),
                int(r.get("hour", 0)), int(r.get("day", 0)),
                float(r["return"]), float(r["log_return"]), float(r["nifty_return"]), float(r["relative_return"]), int(r["nifty_trend"]),
                float(r["close_ma_5_ratio"]), float(r["close_ma_10_ratio"]), float(r["close_ma_20_ratio"]), float(r["close_ma_50_ratio"]), float(r["ma_ratio"]),
                float(r["rsi"]), float(r["momentum_pct_3"]), float(r["momentum_pct_5"]), float(r["momentum_pct_10"]),
                float(r["volatility_5"]), float(r["volatility_10"]), float(r["volatility_20"]),
                float(r["macd_pct"]), float(r["macd_signal_pct"]), float(r["bb_width_pct"]),
                float(r["vol_ratio"]), float(r["volume_spike"]),
                float(r["close_to_high"]), float(r["close_to_low"]), float(r["body_pct"]), float(r["range_pct"]),
                float(r["rsi_15m"]), float(r["macd_pct_15m"]), int(r["trend_15m"]),
                float(r["rsi_1h"]), float(r["macd_pct_1h"]), int(r["trend_1h"]),
                int(r["trend"]), int(r["target"]), int(r["label"]),
                float(r["vwap"]), float(r["price_vs_vwap"]), float(r["atr_14"]), float(r["gap"]), float(r["gap_pct"]), float(r["adx"]), float(r["trend_strength"]), float(r["future_return_5"]), float(r["future_return_10"])
            ))

        execute_batch(cursor, query, records, page_size=100)
        cursor.close()

        self.logger.success(f"Features stored → {symbol}")