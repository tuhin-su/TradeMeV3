import requests
import json
import pandas as pd
import yfinance as yf
from datetime import datetime, timedelta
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

    def _get_best_interval(self, start_dt: datetime) -> str:
        """Determines the densest possible interval yfinance allows for a given start date."""
        if start_dt is None: return "5m"
        
        days_ago = (datetime.now() - start_dt).days
        if days_ago <= 58:  # Buffering 60d limit
            return "5m"
        if days_ago <= 720: # Buffering 730d limit
            return "1h"
        return "1d"

    def process_symbol(self, symbol, period=None, start=None, end=None):
        # 🚀 Institutional Upgrade: Adaptive Density
        if start:
            interval = self._get_best_interval(start)
        elif period:
            # Resolve best interval based on period string (e.g. "60d", "2y")
            days = 0
            if "d" in period: days = int(period.replace("d", ""))
            elif "y" in period: days = int(period.replace("y", "")) * 365
            
            if days > 0 and days <= 58: interval = "5m"
            elif days > 0 and days <= 720: interval = "1h"
            else: interval = "1d"
        else:
            interval = "5m"
        
        df_main = self.fetch_history(symbol, period=period, interval=interval, start=start, end=end)

        if df_main is None or df_main.empty: return None

        try:
            db_symbol = symbol.replace(".NS", "")
            self.db.insert_candles(df_main, db_symbol, timeframe=interval)

            # 🧠 2. Feature Gen
            self.logger.info(f"Generating features for {db_symbol} [{interval}]...")
            feat_df = self.fg.generate(df_main, nifty_df=self.nifty_df)

            # 🧠 3. Join Context (Only for 5m/15m segments)
            if interval in ["5m", "15m"]:
                target_period = period or "60d"
                df_15m = self.fetch_history(symbol, period=target_period, interval="15m") if interval == "5m" else None
                df_1h = self.fetch_history(symbol, period=target_period, interval="1h")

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
        """Orchestrates historical data download based on config strategy."""
        symbols = self.load_symbols()
        end_dt = datetime.now()
        start_year = end_dt.year - config.app.backfill_years
        strategy = config.app.backfill_resolution

        self.logger.info(f"📍 Starting Backfill [Strategy: {strategy}, Symbols: {len(symbols)}]")

        # ── Phase 1: Historical Sweep (Year-by-Year) ──────────────────────────
        if strategy in ["HYBRID", "1D"]:
            self.logger.info(f"⏳ Phase 1: {config.app.backfill_years}Y Historical Sweep (1D)...")
            for year in range(start_year, end_dt.year + 1):
                self.logger.info(f"📅 1D Chunk: {year}")
                s_dt = datetime(year, 1, 1)
                e_dt = datetime(year, 12, 31) if year < end_dt.year else end_dt
                
                # Fetch NIFTY first for context
                self.nifty_df = self.fetch_history("^NSEI", interval="1d", start=s_dt, end=e_dt)
                
                for sym in symbols:
                    # Interval is 1d for deep history in Hybrid mode
                    self.process_symbol(sym, start=s_dt, end=e_dt)
                    time.sleep(0.1)
            self.logger.success("✅ Phase 1 (1D Sweep) Completed.")

        # ── Phase 2: High-Fidelity Overrides (1H and 5M) ──────────────────────
        # 2a. 1H Overrides
        if strategy in ["HYBRID", "1H"]:
            try:
                self.logger.info("🚀 Phase 2a: High-Fidelity Overrides (1H)")
                h1_start = end_dt - timedelta(days=720)
                self.logger.info(f"🕒 Fetching 1H Bars since {h1_start.date()}...")
                self.nifty_df = self.fetch_history("^NSEI", interval="1h", period="730d")
                for sym in symbols:
                    self.process_symbol(sym, period="730d") 
                    time.sleep(0.3)
            except Exception as e:
                self.logger.error(f"❌ Phase 2a Failed: {e}")

        # 2b. 5M Overrides
        if strategy in ["HYBRID", "5M"]:
            try:
                self.logger.info("🚀 Phase 2b: High-Fidelity Overrides (5M)")
                m5_start = end_dt - timedelta(days=58)
                self.logger.info(f"⚡ Fetching 5M Bars since {m5_start.date()}...")
                self.nifty_df = self.fetch_history("^NSEI", interval="5m", period="60d")
                for sym in symbols:
                    self.process_symbol(sym, period="60d")
                    time.sleep(0.3)
            except Exception as e:
                self.logger.error(f"❌ Phase 2b Failed: {e}")

        self.logger.success(f"🎯 Backfill [{strategy}] completed.")

if __name__ == "__main__":
    collector = DataCollector()
    # df = collector.fetch_history("RELIANCE.NS", period="60d", interval="5m")
    # print(df)
    live = collector.fetch_live("RELIANCE.NS")
    print(live)
    


    