import os
from dotenv import load_dotenv

# Load .env file
load_dotenv()


def _bool(val: str) -> bool:
    return str(val).lower() in ["1", "true", "yes", "on"]


class Config:

    # -----------------------------
    # TELEGRAM
    # -----------------------------
    TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
    TELEGRAM_USERNAME = os.getenv("TELEGRAM_USERNAME")

    # -----------------------------
    # BROKER
    # -----------------------------
    API_KEY = os.getenv("API_KEY")
    CLIENT_ID = os.getenv("CLIENT_ID")
    PASSWORD = os.getenv("PASSWORD")
    TOTP_SECRET = os.getenv("TOTP_SECRET")

    # -----------------------------
    # DATABASE
    # -----------------------------
    DB_HOST = os.getenv("DB_HOST", "localhost")
    DB_PORT = int(os.getenv("DB_PORT", 5432))
    DB_NAME = os.getenv("DB_NAME")
    DB_USER = os.getenv("DB_USER")
    DB_PASS = os.getenv("DB_PASS")

    # -----------------------------
    # RABBITMQ
    # -----------------------------
    RABBITMQ_HOST = os.getenv("RABBITMQ_HOST", "localhost")
    RABBITMQ_PORT = int(os.getenv("RABBITMQ_PORT", 5672))
    RABBITMQ_USER = os.getenv("RABBITMQ_USER")
    RABBITMQ_PASS = os.getenv("RABBITMQ_PASS")
    RABBITMQ_UI_PORT = int(os.getenv("RABBITMQ_UI_PORT", 15672))

    # -----------------------------
    # APP CONFIG
    # -----------------------------
    STOCK_FILE = os.getenv("STOCK_FILE")
    BACKFILL_YEARS = int(os.getenv("BACKFILL_YEARS", 25))
    LOG_SAVE = _bool(os.getenv("LOG_SAVE", False))
    LOG_LEVEL = int(os.getenv("LOG_LEVEL", 3))
    AI_DEVICE = os.getenv("AI_DEVICE", "cpu")
    AI_TREE_METHOD = os.getenv("AI_TREE_METHOD", "hist")
    LIVE_TRADE = _bool(os.getenv("LIVE_TRADE", False))
    DATA_EXPORT_PATH = str(os.getenv("DATA_EXPORT", './exports/data_sheet.csv'))

    # -----------------------------
    # SCHEDULE
    # -----------------------------
    TARGET_HOUR = int(os.getenv("TARGET_HOUR", 9))
    TARGET_MINUTE = int(os.getenv("TARGET_MINUTE", 15))

    # -----------------------------
    # RISK MANAGEMENT
    # -----------------------------
    RISK_DAILY_LOSS_LIMIT = float(os.getenv("RISK_DAILY_LOSS_LIMIT", 0.02))
    RISK_MAX_CONCURRENT_TRADES = int(os.getenv("RISK_MAX_CONCURRENT_TRADES", 5))
    RISK_PER_TRADE_LIMIT = float(os.getenv("RISK_PER_TRADE_LIMIT", 0.02))

    RISK_RECOVERY_MODE = _bool(os.getenv("RISK_RECOVERY_MODE", True))
    RISK_RECOVERY_FACTOR = float(os.getenv("RISK_RECOVERY_FACTOR", 0.5))

    # USE IN MODELTRANING AND PREDICTION
    # -----------------------------
    INITIAL_BALANCE = float(os.getenv("INITIAL_BALANCE", 100000))
    MAX_POSITIONS = int(os.getenv("MAX_POSITIONS", 5)) # simultaneous open positions
    POSITION_PCT        = float(os.getenv("POSITION_PCT", 0.18))       # 18% per position (up to 5 = 90% deployed)
    KELLY_FRACTION      = float(os.getenv("KELLY_FRACTION", 0.25))       # fractional Kelly to cap bet size
    SLIPPAGE            = float(os.getenv("SLIPPAGE", 0.0003))
    BROKERAGE           = float(os.getenv("BROKERAGE", 0.0002))
    STOP_LOSS           = float(os.getenv("STOP_LOSS", -0.03))      # -3%
    TAKE_PROFIT         = float(os.getenv("TAKE_PROFIT", +0.08))      # +8%  → R:R = 2.67
    CONFIDENCE_GATE     = float(os.getenv("CONFIDENCE_GATE", 0.8))       # only trade if max_prob > this
    PRED_RETURN_GATE:  float = float(os.getenv("PRED_RETURN_GATE", 0.015)) # min predicted return to enter trade
    HOLD_BARS           = float(os.getenv("HOLD_BARS", 5))          # max bars to hold position

# ✅ Global config instance (use everywhere)
config = Config()