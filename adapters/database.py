"""
adapters/database.py
====================
PostgreSQL adapter with:
  • psycopg2 connection pool (thread-safe)
  • Auto-reconnect on broken connections
  • All DDL in one migration function
  • Context-manager cursor helper
"""

from __future__ import annotations

import json
from datetime import datetime
import threading
from contextlib import contextmanager
from typing import Iterator, List

import pandas as pd
import psycopg2
import psycopg2.pool
from psycopg2.extras import execute_batch, RealDictCursor

from config import cfg
from utils.logger import Logger

_log = Logger("Database")


class Database:
    """Thread-safe PostgreSQL client backed by a connection pool."""

    def __init__(self):
        self._pool = psycopg2.pool.ThreadedConnectionPool(
            cfg.db.pool_min,
            cfg.db.pool_max,
            host=cfg.db.host,
            port=cfg.db.port,
            database=cfg.db.name,
            user=cfg.db.user,
            password=cfg.db.password,
            connect_timeout=10,
            application_name="trademe",
        )
        self._migrate()
        self._seed_stocks()
        _log.success("Database ready")

    # ── Context manager ───────────────────────────────────────────────────────

    @contextmanager
    def cursor(self, dict_cursor: bool = False) -> Iterator[psycopg2.extensions.cursor]:
        conn = self._pool.getconn()
        try:
            conn.autocommit = True
            factory = RealDictCursor if dict_cursor else None
            cur = conn.cursor(cursor_factory=factory)
            try:
                yield cur
            finally:
                cur.close()
        except psycopg2.OperationalError:
            # Connection broken — reset and re-raise so caller can retry
            self._pool.putconn(conn, close=True)
            conn = None
            raise
        finally:
            if conn is not None:
                self._pool.putconn(conn)

    # ── Schema migration ──────────────────────────────────────────────────────

    def _migrate(self):
        with self.cursor() as cur:
            # stocks
            cur.execute("""
            CREATE TABLE IF NOT EXISTS stocks (
                id        SERIAL PRIMARY KEY,
                symbol    VARCHAR(50) UNIQUE NOT NULL,
                name      VARCHAR(100),
                exch_seg  VARCHAR(10),
                token     VARCHAR(20),
                created_at TIMESTAMP DEFAULT NOW()
            );
            """)

            # candles
            cur.execute("""
            CREATE TABLE IF NOT EXISTS candles (
                id        BIGSERIAL PRIMARY KEY,
                symbol    VARCHAR(50)  NOT NULL,
                timeframe VARCHAR(10)  NOT NULL,
                datetime  TIMESTAMPTZ  NOT NULL,
                open      DOUBLE PRECISION,
                high      DOUBLE PRECISION,
                low       DOUBLE PRECISION,
                close     DOUBLE PRECISION,
                volume    BIGINT,
                UNIQUE(symbol, timeframe, datetime)
            );
            CREATE INDEX IF NOT EXISTS idx_candles_sym_tf_dt
                ON candles(symbol, timeframe, datetime DESC);
            """)

            # features (53-column labelled dataset)
            cur.execute("""
            CREATE TABLE IF NOT EXISTS features (
                id BIGSERIAL PRIMARY KEY,
                symbol VARCHAR(50), timeframe VARCHAR(10), datetime TIMESTAMPTZ,
                open DOUBLE PRECISION, high DOUBLE PRECISION,
                low  DOUBLE PRECISION, close DOUBLE PRECISION, volume BIGINT,
                hour INT, day INT,
                return DOUBLE PRECISION, log_return DOUBLE PRECISION,
                nifty_return DOUBLE PRECISION, relative_return DOUBLE PRECISION,
                nifty_trend INT,
                close_ma_5_ratio DOUBLE PRECISION, close_ma_10_ratio DOUBLE PRECISION,
                close_ma_20_ratio DOUBLE PRECISION, close_ma_50_ratio DOUBLE PRECISION,
                ma_ratio DOUBLE PRECISION,
                rsi DOUBLE PRECISION,
                momentum_pct_3 DOUBLE PRECISION, momentum_pct_5 DOUBLE PRECISION,
                momentum_pct_10 DOUBLE PRECISION,
                volatility_5 DOUBLE PRECISION, volatility_10 DOUBLE PRECISION,
                volatility_20 DOUBLE PRECISION,
                macd_pct DOUBLE PRECISION, macd_signal_pct DOUBLE PRECISION,
                bb_width_pct DOUBLE PRECISION,
                vol_ratio DOUBLE PRECISION, volume_spike DOUBLE PRECISION,
                close_to_high DOUBLE PRECISION, close_to_low DOUBLE PRECISION,
                body_pct DOUBLE PRECISION, range_pct DOUBLE PRECISION,
                rsi_15m DOUBLE PRECISION, macd_pct_15m DOUBLE PRECISION, trend_15m INT,
                rsi_1h  DOUBLE PRECISION, macd_pct_1h  DOUBLE PRECISION, trend_1h  INT,
                trend INT, target INT, label INT, meta_label INT,
                vwap DOUBLE PRECISION, price_vs_vwap DOUBLE PRECISION,
                atr_14 DOUBLE PRECISION, gap DOUBLE PRECISION, gap_pct DOUBLE PRECISION,
                adx DOUBLE PRECISION, trend_strength DOUBLE PRECISION,
                future_return_5 DOUBLE PRECISION, future_return_10 DOUBLE PRECISION,
                UNIQUE(symbol, timeframe, datetime)
            );
            CREATE INDEX IF NOT EXISTS idx_features_sym_dt
                ON features(symbol, datetime DESC);
            """)

            # 🛠️ Self-Healing Migration: Add columns if table was created by an older version
            cur.execute("ALTER TABLE features ADD COLUMN IF NOT EXISTS meta_label INT;")
            cur.execute("ALTER TABLE features ADD COLUMN IF NOT EXISTS future_return_5 DOUBLE PRECISION;")
            cur.execute("ALTER TABLE features ADD COLUMN IF NOT EXISTS future_return_10 DOUBLE PRECISION;")

            # trades — every executed order persisted here
            cur.execute("""
            CREATE TABLE IF NOT EXISTS trades (
                id           BIGSERIAL PRIMARY KEY,
                order_id     VARCHAR(64) UNIQUE NOT NULL,
                symbol       VARCHAR(50),
                side         VARCHAR(10),
                qty          DOUBLE PRECISION,
                entry_price  DOUBLE PRECISION,
                exit_price   DOUBLE PRECISION,
                pnl          DOUBLE PRECISION,
                status       VARCHAR(20),
                reason       VARCHAR(50),
                confidence   DOUBLE PRECISION,
                pred_return  DOUBLE PRECISION,
                kelly_frac   DOUBLE PRECISION,
                placed_at    TIMESTAMPTZ,
                filled_at    TIMESTAMPTZ,
                created_at   TIMESTAMP DEFAULT NOW()
            );
            """)

            # signals log
            cur.execute("""
            CREATE TABLE IF NOT EXISTS signals (
                id           BIGSERIAL PRIMARY KEY,
                symbol       VARCHAR(50),
                action       VARCHAR(10),
                executable   BOOLEAN,
                close        DOUBLE PRECISION,
                confidence   DOUBLE PRECISION,
                pred_return  DOUBLE PRECISION,
                prob_buy     DOUBLE PRECISION,
                prob_sell    DOUBLE PRECISION,
                prob_hold    DOUBLE PRECISION,
                kelly_frac   DOUBLE PRECISION,
                reason       TEXT,
                bar_dt       TIMESTAMPTZ,
                created_at   TIMESTAMP DEFAULT NOW()
            );
            CREATE INDEX IF NOT EXISTS idx_signals_sym_dt
                ON signals(symbol, bar_dt DESC);
            """)

        _log.success("Schema migrated")

    # ── Stock seed ────────────────────────────────────────────────────────────

    def _seed_stocks(self):
        try:
            with open(cfg.app.stock_file) as fh:
                stocks = json.load(fh)
            records = [
                (s.get("symbol"), s.get("name"), s.get("exch_seg"), s.get("token"))
                for s in stocks
            ]
            with self.cursor() as cur:
                execute_batch(
                    cur,
                    """INSERT INTO stocks (symbol, name, exch_seg, token)
                       VALUES (%s,%s,%s,%s)
                       ON CONFLICT (symbol) DO NOTHING;""",
                    records,
                )
            _log.success(f"Stocks seeded: {len(records)}")
        except Exception as exc:
            _log.warning(f"Stock seed skipped: {exc}")

    # ── Candles ───────────────────────────────────────────────────────────────

    def insert_candles(self, df: pd.DataFrame, symbol: str, timeframe: str = "5m"):
        records = [
            (
                symbol, timeframe, r["datetime"],
                float(r["open"]), float(r["high"]),
                float(r["low"]),  float(r["close"]),
                int(r["volume"]) if pd.notnull(r.get("volume")) else 0,
            )
            for _, r in df.iterrows()
        ]
        with self.cursor() as cur:
            execute_batch(
                cur,
                """INSERT INTO candles (symbol,timeframe,datetime,open,high,low,close,volume)
                   VALUES (%s,%s,%s,%s,%s,%s,%s,%s)
                   ON CONFLICT DO NOTHING;""",
                records,
                page_size=500,
            )
        _log.info(f"Candles inserted: {symbol} × {len(records)}")

    # ── Features ──────────────────────────────────────────────────────────────

    def insert_features(self, df: pd.DataFrame, symbol: str, timeframe: str = "5m"):
        _COLS = [
            "open","high","low","close","volume",
            "hour","day",
            "return","log_return","nifty_return","relative_return","nifty_trend",
            "close_ma_5_ratio","close_ma_10_ratio","close_ma_20_ratio","close_ma_50_ratio","ma_ratio",
            "rsi","momentum_pct_3","momentum_pct_5","momentum_pct_10",
            "volatility_5","volatility_10","volatility_20",
            "macd_pct","macd_signal_pct","bb_width_pct",
            "vol_ratio","volume_spike",
            "close_to_high","close_to_low","body_pct","range_pct",
            "rsi_15m","macd_pct_15m","trend_15m",
            "rsi_1h","macd_pct_1h","trend_1h",
            "trend","target","label","meta_label",
            "vwap","price_vs_vwap","atr_14","gap","gap_pct","adx","trend_strength",
            "future_return_5","future_return_10",
        ]
        col_str  = "symbol, timeframe, datetime, " + ", ".join(_COLS)
        ph_str   = ", ".join(["%s"] * (len(_COLS) + 3))

        records = []
        for _, r in df.iterrows():
            if pd.isna(r.get("target")):
                continue
            row = [symbol, timeframe, r["datetime"]]
            for c in _COLS:
                v = r.get(c, 0)
                row.append(None if pd.isna(v) else (int(v) if c in {"hour","day","nifty_trend","trend_15m","trend_1h","trend","target","label","meta_label"} else float(v)))
            records.append(tuple(row))

        with self.cursor() as cur:
            execute_batch(
                cur,
                f"INSERT INTO features ({col_str}) VALUES ({ph_str}) ON CONFLICT DO NOTHING;",
                records,
                page_size=500,
            )
        _log.info(f"Features inserted: {symbol} × {len(records)}")

    # ── Trades ────────────────────────────────────────────────────────────────

    def insert_trade(self, trade: dict):
        with self.cursor() as cur:
            cur.execute(
                """INSERT INTO trades
                   (order_id,symbol,side,qty,entry_price,exit_price,pnl,status,
                    reason,confidence,pred_return,kelly_frac,placed_at,filled_at)
                   VALUES (%(order_id)s,%(symbol)s,%(side)s,%(qty)s,%(entry_price)s,
                           %(exit_price)s,%(pnl)s,%(status)s,%(reason)s,
                           %(confidence)s,%(pred_return)s,%(kelly_frac)s,
                           %(placed_at)s,%(filled_at)s)
                   ON CONFLICT (order_id) DO NOTHING;""",
                trade,
            )

    # ── Signals ───────────────────────────────────────────────────────────────

    def insert_signal(self, sig: dict):
        with self.cursor() as cur:
            cur.execute(
                """INSERT INTO signals
                   (symbol,action,executable,close,confidence,pred_return,
                    prob_buy,prob_sell,prob_hold,kelly_frac,reason,bar_dt)
                   VALUES (%(symbol)s,%(action)s,%(executable)s,%(close)s,
                           %(confidence)s,%(pred_return)s,%(prob_buy)s,
                           %(prob_sell)s,%(prob_hold)s,%(kelly_fraction)s,
                           %(reason)s,%(datetime)s)
                   ON CONFLICT DO NOTHING;""",
                sig,
            )

    # ── Queries ───────────────────────────────────────────────────────────────

    def get_latest_candle_dt(self, symbol: str, timeframe: str = "5m"):
        with self.cursor() as cur:
            cur.execute(
                "SELECT MAX(datetime) FROM candles WHERE symbol=%s AND timeframe=%s;",
                (symbol, timeframe),
            )
            row = cur.fetchone()
            return row[0] if row else None

    def get_candle_coverage(self, symbol: str, timeframe: str = "5m"):
        """Returns (min_dt, max_dt) stored for a symbol/timeframe."""
        with self.cursor() as cur:
            cur.execute(
                "SELECT MIN(datetime), MAX(datetime) FROM candles WHERE symbol=%s AND timeframe=%s;",
                (symbol, timeframe),
            )
            row = cur.fetchone()
            return (row[0], row[1]) if row and row[0] else (None, None)

    def get_candles_df(self, symbol: str, timeframe: str, start: datetime, end: datetime) -> pd.DataFrame:
        """Fetches candles from DB as a DataFrame."""
        with self.cursor(dict_cursor=True) as cur:
            cur.execute(
                """SELECT datetime, open, high, low, close, volume 
                   FROM candles 
                   WHERE symbol=%s AND timeframe=%s AND datetime BETWEEN %s AND %s
                   ORDER BY datetime ASC;""",
                (symbol, timeframe, start, end),
            )
            rows = cur.fetchall()
            return pd.DataFrame(rows) if rows else pd.DataFrame()

    def has_coverage(self, symbol: str, timeframe: str, start: datetime, end: datetime) -> bool:
        """Checks if there's enough data for this range in the DB already."""
        try:
            with self.cursor() as cur:
                # Normalize start/end for timezone if possible
                s = start.astimezone(cur.connection.info.timezone) if hasattr(start, 'astimezone') else start
                e = end.astimezone(cur.connection.info.timezone) if hasattr(end, 'astimezone') else end
                
                cur.execute(
                    "SELECT COUNT(*) FROM candles WHERE symbol=%s AND timeframe=%s AND datetime BETWEEN %s AND %s;",
                    (symbol, timeframe, s, e),
                )
                count = cur.fetchone()[0]
                
                # Heuristic: If we have ANY candies in this specific range, we assume coverage exists.
                # This is safe for 'down -v' fresh starts because the count will be 0.
                return count > 0
        except Exception:
            return False

    def health_check(self) -> bool:
        try:
            with self.cursor() as cur:
                cur.execute("SELECT 1;")
            return True
        except Exception:
            return False
