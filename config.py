"""
config.py
=========
Single source of truth for all application configuration.
Loaded once at import time; all modules import `cfg` from here.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from dotenv import load_dotenv

load_dotenv(override=False)


def _bool(val: str | bool | None, default: bool = False) -> bool:
    if isinstance(val, bool):
        return val
    if val is None:
        return default
    return str(val).strip().lower() in {"1", "true", "yes", "on"}


def _require(key: str) -> str:
    val = os.getenv(key)
    if not val:
        print(f"[CONFIG] FATAL: required env var '{key}' is not set.", file=sys.stderr)
    return val or ""


@dataclass(frozen=True)
class TelegramConfig:
    bot_token: str = field(default_factory=lambda: os.getenv("TELEGRAM_BOT_TOKEN", ""))
    username: str = field(default_factory=lambda: os.getenv("TELEGRAM_USERNAME", ""))

    @property
    def enabled(self) -> bool:
        return bool(self.bot_token and self.username)


@dataclass(frozen=True)
class BrokerConfig:
    api_key: str = field(default_factory=lambda: os.getenv("API_KEY", ""))
    client_id: str = field(default_factory=lambda: os.getenv("CLIENT_ID", ""))
    password: str = field(default_factory=lambda: os.getenv("PASSWORD", ""))
    totp_secret: str = field(default_factory=lambda: os.getenv("TOTP_SECRET", ""))
    live_trade: bool = field(default_factory=lambda: _bool(os.getenv("LIVE_TRADE"), False))


@dataclass(frozen=True)
class DatabaseConfig:
    host: str = field(default_factory=lambda: os.getenv("DB_HOST", "localhost"))
    port: int = field(default_factory=lambda: int(os.getenv("DB_PORT", "5432")))
    name: str = field(default_factory=lambda: os.getenv("DB_NAME", "trading"))
    user: str = field(default_factory=lambda: os.getenv("DB_USER", "trader"))
    password: str = field(default_factory=lambda: os.getenv("DB_PASS", ""))

    @property
    def dsn(self) -> str:
        return f"postgresql://{self.user}:{self.password}@{self.host}:{self.port}/{self.name}"


@dataclass(frozen=True)
class RabbitMQConfig:
    host: str = field(default_factory=lambda: os.getenv("RABBITMQ_HOST", "localhost"))
    port: int = field(default_factory=lambda: int(os.getenv("RABBITMQ_PORT", "5672")))
    user: str = field(default_factory=lambda: os.getenv("RABBITMQ_USER", "trader"))
    password: str = field(default_factory=lambda: os.getenv("RABBITMQ_PASS", ""))
    ui_port: int = field(default_factory=lambda: int(os.getenv("RABBITMQ_UI_PORT", "15672")))
    exchange: str = field(default_factory=lambda: os.getenv("RABBITMQ_EXCHANGE", "trademe"))

    # Queue names (topic-based routing)
    Q_SIGNALS: str = "trademe.signals"
    Q_TRADES: str = "trademe.trades"
    Q_PIPELINE: str = "trademe.pipeline"
    Q_ALERTS: str = "trademe.alerts"
    Q_ERRORS: str = "trademe.errors"


@dataclass(frozen=True)
class AppConfig:
    stock_file: str = field(default_factory=lambda: os.getenv("STOCK_FILE", "watchlist.json"))
    log_save: bool = field(default_factory=lambda: _bool(os.getenv("LOG_SAVE"), True))
    log_level: int = field(default_factory=lambda: int(os.getenv("LOG_LEVEL", "3")))
    data_export_path: str = field(
        default_factory=lambda: os.getenv("DATA_EXPORT_PATH", "./exports/data_sheet.csv")
    )
    backfill_years: int = field(default_factory=lambda: int(os.getenv("BACKFILL_YEARS", "3")))
    ai_device: str = field(default_factory=lambda: os.getenv("AI_DEVICE", "cpu"))
    ai_tree_method: str = field(default_factory=lambda: os.getenv("AI_TREE_METHOD", "hist"))
    health_port: int = field(default_factory=lambda: int(os.getenv("HEALTH_PORT", "8080")))
    bar_granularity: str = field(default_factory=lambda: os.getenv("BAR_GRANULARITY", "5m"))
    market_open: str = field(default_factory=lambda: os.getenv("MARKET_OPEN", "09:15"))
    market_close: str = field(default_factory=lambda: os.getenv("MARKET_CLOSE", "15:30"))
    market_timezone: str = field(default_factory=lambda: os.getenv("MARKET_TIMEZONE", "Asia/Kolkata"))

    # Model file paths
    clf_model_path: str = field(
        default_factory=lambda: os.getenv("CLF_MODEL_PATH", "./models/lgbm_clf.txt")
    )
    reg_model_path: str = field(
        default_factory=lambda: os.getenv("REG_MODEL_PATH", "./models/lgbm_reg.txt")
    )


@dataclass(frozen=True)
class ScheduleConfig:
    target_hour: int = field(default_factory=lambda: int(os.getenv("TARGET_HOUR", "21")))
    target_minute: int = field(default_factory=lambda: int(os.getenv("TARGET_MINUTE", "0")))


@dataclass(frozen=True)
class RiskConfig:
    daily_loss_limit: float = field(
        default_factory=lambda: float(os.getenv("RISK_DAILY_LOSS_LIMIT", "0.02"))
    )
    max_concurrent_trades: int = field(
        default_factory=lambda: int(os.getenv("RISK_MAX_CONCURRENT_TRADES", "5"))
    )
    per_trade_limit: float = field(
        default_factory=lambda: float(os.getenv("RISK_PER_TRADE_LIMIT", "0.02"))
    )
    recovery_mode: bool = field(
        default_factory=lambda: _bool(os.getenv("RISK_RECOVERY_MODE"), True)
    )
    recovery_factor: float = field(
        default_factory=lambda: float(os.getenv("RISK_RECOVERY_FACTOR", "0.5"))
    )


@dataclass(frozen=True)
class ModelConfig:
    """Parameters used during model training AND live inference."""
    initial_balance: float = field(
        default_factory=lambda: float(os.getenv("INITIAL_BALANCE", "100000"))
    )
    max_positions: int = field(default_factory=lambda: int(os.getenv("MAX_POSITIONS", "5")))
    position_pct: float = field(default_factory=lambda: float(os.getenv("POSITION_PCT", "0.18")))
    kelly_fraction: float = field(
        default_factory=lambda: float(os.getenv("KELLY_FRACTION", "0.25"))
    )
    slippage: float = field(default_factory=lambda: float(os.getenv("SLIPPAGE", "0.0003")))
    brokerage: float = field(default_factory=lambda: float(os.getenv("BROKERAGE", "0.0002")))
    stop_loss: float = field(default_factory=lambda: float(os.getenv("STOP_LOSS", "-0.03")))
    take_profit: float = field(default_factory=lambda: float(os.getenv("TAKE_PROFIT", "0.08")))
    confidence_gate: float = field(
        default_factory=lambda: float(os.getenv("CONFIDENCE_GATE", "0.65"))
    )
    pred_return_gate: float = field(
        default_factory=lambda: float(os.getenv("PRED_RETURN_GATE", "0.015"))
    )
    hold_bars: int = field(default_factory=lambda: int(os.getenv("HOLD_BARS", "60")))
    min_hold_bars: int = field(default_factory=lambda: int(os.getenv("MIN_HOLD_BARS", "5")))

    tick_size: float = field(default_factory=lambda: float(os.getenv("TICK_SIZE", "0.05")))


@dataclass(frozen=True)
class SimulationConfig:
    """High-fidelity simulation settings."""
    latency_min_ms: int = field(default_factory=lambda: int(os.getenv("SIM_LATENCY_MIN_MS", "50")))
    latency_max_ms: int = field(default_factory=lambda: int(os.getenv("SIM_LATENCY_MAX_MS", "300")))
    order_book_depth: int = field(default_factory=lambda: int(os.getenv("SIM_ORDER_BOOK_DEPTH", "5")))
    exchange_throughput: int = field(default_factory=lambda: int(os.getenv("SIM_EXCHANGE_THROUGHPUT", "1000"))) # orders/sec
    market_impact_k: float = field(default_factory=lambda: float(os.getenv("SIM_MARKET_IMPACT_K", "0.1")))
    
    # Angel One specific charges (defaults)
    brokerage_delivery: float = 0.0
    brokerage_intraday: float = 20.0 # flat ₹20
    stt_delivery_pct: float = 0.001
    stt_intraday_pct: float = 0.00025
    gst_pct: float = 0.18


@dataclass(frozen=True)
class PortfolioConfig:
    """Tuning variables for the PortfolioAI decision layer."""
    w_conf: float = field(default_factory=lambda: float(os.getenv("PORTFOLIO_W_CONF", "0.30")))
    w_ret: float = field(default_factory=lambda: float(os.getenv("PORTFOLIO_W_RET", "0.25")))
    w_mtf: float = field(default_factory=lambda: float(os.getenv("PORTFOLIO_W_MTF", "0.10")))
    w_mom: float = field(default_factory=lambda: float(os.getenv("PORTFOLIO_W_MOM", "0.15")))
    w_vol: float = field(default_factory=lambda: float(os.getenv("PORTFOLIO_W_VOL", "0.10")))
    w_rsid: float = field(default_factory=lambda: float(os.getenv("PORTFOLIO_W_RSID", "0.05")))
    w_risk: float = field(default_factory=lambda: float(os.getenv("PORTFOLIO_W_RISK", "0.05")))

    bull_nifty_threshold: float = field(
        default_factory=lambda: float(os.getenv("PORTFOLIO_BULL_NIFTY_THRESHOLD", "0.002"))
    )
    bear_nifty_threshold: float = field(
        default_factory=lambda: float(os.getenv("PORTFOLIO_BEAR_NIFTY_THRESHOLD", "-0.003"))
    )
    bull_adx_min: float = field(default_factory=lambda: float(os.getenv("PORTFOLIO_BULL_ADX_MIN", "20.0")))

    max_deploy_pct: float = field(default_factory=lambda: float(os.getenv("PORTFOLIO_MAX_DEPLOY_PCT", "0.90")))
    target_deploy_pct: float = field(
        default_factory=lambda: float(os.getenv("PORTFOLIO_TARGET_DEPLOY_PCT", "0.75"))
    )
    max_single_stock_pct: float = field(
        default_factory=lambda: float(os.getenv("PORTFOLIO_MAX_SINGLE_STOCK_PCT", "0.25"))
    )
    min_position_inr: float = field(default_factory=lambda: float(os.getenv("PORTFOLIO_MIN_POSITION_INR", "5000")))
    min_buy_score: float = field(default_factory=lambda: float(os.getenv("PORTFOLIO_MIN_BUY_SCORE", "0.45")))

    cooldown_bars: int = field(default_factory=lambda: int(os.getenv("PORTFOLIO_COOLDOWN_BARS", "10")))
    min_net_gain_pct: float = field(
        default_factory=lambda: float(os.getenv("PORTFOLIO_MIN_NET_GAIN_PCT", "0.008"))
    )
    brokerage_roundtrip: float = field(
        default_factory=lambda: float(os.getenv("PORTFOLIO_BROKERAGE_ROUNDTRIP", "0.001"))
    )
    sell_signal_streak: int = field(default_factory=lambda: int(os.getenv("PORTFOLIO_SELL_SIGNAL_STREAK", "2")))
    min_hold_confidence: float = field(
        default_factory=lambda: float(os.getenv("PORTFOLIO_MIN_HOLD_CONFIDENCE", "0.45"))
    )

    rsi_overbought: float = field(default_factory=lambda: float(os.getenv("PORTFOLIO_RSI_OVERBOUGHT", "70.0")))
    rsi_oversold: float = field(default_factory=lambda: float(os.getenv("PORTFOLIO_RSI_OVERSOLD", "35.0")))
    high_conviction_score: float = field(
        default_factory=lambda: float(os.getenv("PORTFOLIO_HIGH_CONVICTION_SCORE", "0.60"))
    )
    low_conviction_score: float = field(
        default_factory=lambda: float(os.getenv("PORTFOLIO_LOW_CONVICTION_SCORE", "0.45"))
    )


@dataclass(frozen=True)
class Config:
    telegram: TelegramConfig = field(default_factory=TelegramConfig)
    broker: BrokerConfig = field(default_factory=BrokerConfig)
    db: DatabaseConfig = field(default_factory=DatabaseConfig)
    mq: RabbitMQConfig = field(default_factory=RabbitMQConfig)
    app: AppConfig = field(default_factory=AppConfig)
    schedule: ScheduleConfig = field(default_factory=ScheduleConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    portfolio: PortfolioConfig = field(default_factory=PortfolioConfig)
    sim: SimulationConfig = field(default_factory=SimulationConfig)

    def __post_init__(self):
        """Standardize and safeguard config values."""
        if self.broker.live_trade:
            # FORCE simulation latency to zero if live trade is enabled
            # We use object.__setattr__ because the dataclass is frozen.
            from utils.logger import Logger
            _log = Logger("Config")
            _log.warning("LIVE_TRADE=true: Forcing simulation latency to 0ms.")
            sim = self.sim
            object.__setattr__(sim, 'latency_min_ms', 0)
            object.__setattr__(sim, 'latency_max_ms', 0)
            object.__setattr__(sim, 'exchange_throughput', 999999)


# ── Singleton ─────────────────────────────────────────────────────────────────
cfg = Config()
