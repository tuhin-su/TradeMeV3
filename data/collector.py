import requests
import json
import pandas as pd
import yfinance as yf
from datetime import datetime
import time
import os
import logging
from utils.logger import Logger
from adapters.mq import MQProducer, publish, Q_SIGNALS, Q_TRADES, Q_PIPELINE, Q_ERRORS
from config import cfg as config
from adapters.database import Database
from engine.features import FeatureGenerator
from engine.labels import LabelGenerator

# Silence yfinance noise
logging.getLogger('yfinance').setLevel(logging.CRITICAL)

class DataCollector:
    NSE_BASE = "https://www.nseindia.com"
    CACHE_DIR = "cache"
    NSE_SUFFIX = ".NS"
    def __init__(self):
        self.logger = Logger("DataCollector")
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": "Mozilla/5.0",
        })
        from adapters.mq import publish as _mq_publish
        self.db = Database()
        self.fg = FeatureGenerator()
        self.lg = LabelGenerator()
        self.nifty_df = None

    def fetch_live(self, symbol="RELIANCE"):
        try:
            live_symbol = symbol if symbol.endswith(self.NSE_SUFFIX) else symbol + self.NSE_SUFFIX
            url = f"{self.NSE_BASE}/api/quote-equity?symbol={live_symbol}"

            headers = {
                "Referer": f"{self.NSE_BASE}/get-quotes/equity?symbol={symbol.replace(self.NSE_SUFFIX, '')}",
                "User-Agent": "Mozilla/5.0",
                "Accept": "application/json",
            }

            res = self.session.get(url, headers=headers, timeout=5)

            if res.status_code != 200:
                self.logger.warning(f"NSE status {res.status_code}")
                return None

            data = res.json()

            price_info = data.get("priceInfo", {})
            volume_info = data.get("securityWiseDP", {})

            price = price_info.get("lastPrice")
            volume = volume_info.get("quantityTraded")

            if price is None:
                self.logger.warning(f"NSE missing price for {symbol}")
                return None

            return {
                "symbol": symbol,
                "price": price,
                "volume": volume,
                "timestamp": datetime.now()
            }

        except Exception as e:
            self.logger.error(f"Live error: {e}")
            return None

    def fetch_history(self, symbol="RELIANCE.NS", period=None, interval="5m", start=None, end=None):
        os.makedirs(self.CACHE_DIR, exist_ok=True)
        
        # dynamic cache filename based on dates or period
        if start and end:
            cache_tag = f"{start.strftime('%Y%m%d')}_{end.strftime('%Y%m%d')}"
        else:
            cache_tag = period or "default"
            
        cache_file = f"{self.CACHE_DIR}/{symbol}_{cache_tag}_{interval}.csv"
        df = None

        if os.path.exists(cache_file):
            self.logger.info(f"Using cached {symbol} ({interval})")
            df = pd.read_csv(cache_file)
            # Ensure "datetime" column exists (1d data often has "date")
            if "date" in df.columns and "datetime" not in df.columns:
                df.rename(columns={"date": "datetime"}, inplace=True)
        else:
            for attempt in range(5):
                try:
                    self.logger.info(f"Fetching {symbol} ({interval}) {cache_tag}...")
                    ds = symbol
                    if not symbol.startswith("^") and not symbol.endswith(self.NSE_SUFFIX):
                        ds += self.NSE_SUFFIX

                    if start and end:
                        df = yf.download(ds, start=start, end=end, interval=interval, progress=False, threads=False, auto_adjust=True)
                    else:
                        df = yf.download(ds, period=period, interval=interval, progress=False, threads=False, auto_adjust=True)

                    # 🛡️ IF DATA DOES NOT EXIST (Empty DF, No Exception) -> Skip Retries
                    if df is None or df.empty:
                        self.logger.warning(f"No data for {symbol} in {cache_tag}. Skipping.")
                        return None

                    df.reset_index(inplace=True)
                    df.columns = [col[0].lower() if isinstance(df.columns, pd.MultiIndex) else col.lower() for col in df.columns]
                    
                    # Ensure "datetime" column (rename "date" if needed)
                    if "date" in df.columns and "datetime" not in df.columns:
                        df.rename(columns={"date": "datetime"}, inplace=True)
                        
                    df.to_csv(cache_file, index=False)
                    break
                except Exception as e:
                    self.logger.error(f"Attempt {attempt+1} failed ({symbol}): {e}")
                    if attempt < 4:
                        time.sleep(1 * (attempt + 1))
                    else:
                        return None

        return df

    def process_symbol(self, symbol, period=None, start=None, end=None):
        # 🚀 Institutional Logic: For long history, we use 1d interval
        is_long_backfill = start is not None
        interval = "1d" if is_long_backfill else "5m"
        
        df_main = self.fetch_history(symbol, period=period, interval=interval, start=start, end=end)

        if df_main is None or df_main.empty: return None

        try:
            db_symbol = symbol.replace(".NS", "")
            self.db.insert_candles(df_main, db_symbol, timeframe=interval)

            # 🧠 2. Feature Gen
            self.logger.info(f"Generating features for {db_symbol} [{interval}]...")
            feat_df = self.fg.generate(df_main, nifty_df=self.nifty_df)

            # 🧠 3. Join Context (Only for 5m live/short backfill)
            if not is_long_backfill:
                df_15m = self.fetch_history(symbol, period=period, interval="15m")
                df_1h = self.fetch_history(symbol, period=period, interval="1h")

                if df_15m is not None and not df_15m.empty:
                    f15 = self.fg.generate(df_15m).add_suffix("_15m")
                    feat_df = pd.merge_asof(
                        feat_df.sort_values("datetime"),
                        f15.sort_values("datetime_15m"),
                        left_on="datetime", right_on="datetime_15m", direction="backward"
                    )

                if df_1h is not None and not df_1h.empty:
                    f1h = self.fg.generate(df_1h).add_suffix("_1h")
                    feat_df = pd.merge_asof(
                        feat_df.sort_values("datetime"),
                        f1h.sort_values("datetime_1h"),
                        left_on="datetime", right_on="datetime_1h", direction="backward"
                    )
            
            # 🔥 Ensure MTF columns exist (default to 0 if long backfill)
            mtf_cols = ["rsi_15m", "macd_pct_15m", "trend_15m", "rsi_1h", "macd_pct_1h", "trend_1h"]
            for col in mtf_cols:
                if col not in feat_df.columns:
                    feat_df[col] = 0

            # 🎯 5. Labels
            feat_df = self.lg.generate(feat_df)

            if not feat_df.empty:
                self.db.insert_features(feat_df, db_symbol, timeframe=interval)
                self.logger.success(f"Stored {db_symbol} features ({len(feat_df)} rows)")

        except Exception as e:
            self.logger.error(f"Process failed for {symbol}: {e}")

        return df_main

    def load_symbols(self):
        try:
            with open(config.app.stock_file) as f:
                data = json.load(f)

            symbols = []

            for item in data:
                sym = item.get("symbol", "")

                # convert RELIANCE-EQ → RELIANCE.NS
                if sym.endswith("-EQ"):
                    sym = sym.replace("-EQ", ".NS")

                symbols.append(sym)

            self.logger.success(f"Loaded {len(symbols)} symbols")
            return symbols

        except Exception as e:
            self.logger.error(f"Failed to load symbols: {e}")
            return []

    def run_backfill(self):
        end_year = datetime.now().year
        start_year = end_year - config.app.backfill_years
        
        symbols = self.load_symbols()
        
        for year in range(start_year, end_year + 1):
            start_dt = datetime(year, 1, 1)
            end_dt = datetime(year, 12, 31)
            
            if year == end_year:
                end_dt = datetime.now()

            self.logger.info(f"📅 Processing Year Chunk: {year} ({start_dt.date()} to {end_dt.date()})")
            
            # 🚀 1. Fetch NIFTY Context for this year chunk
            self.logger.info(f"Fetching NIFTY context for {year}...")
            self.nifty_df = self.fetch_history("^NSEI", interval="1d", start=start_dt, end=end_dt)
            
            # 🚀 2. Process Symbols for this year chunk
            for i, sym in enumerate(symbols):
                self.logger.info(f"[{i+1}/{len(symbols)}] Year {year} -> {sym}")
                self.process_symbol(sym, start=start_dt, end=end_dt)
                time.sleep(0.5)

        self.logger.success(f"40-Year Backfill completed (Chunks: {start_year} to {end_year})")

if __name__ == "__main__":
    collector = DataCollector()
    # df = collector.fetch_history("RELIANCE.NS", period="60d", interval="5m")
    # print(df)
    live = collector.fetch_live("RELIANCE.NS")
    print(live)
    


    