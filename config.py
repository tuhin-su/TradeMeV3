"""
config.py
=========
Single source of truth for all application configuration.
Loaded once at import time; all modules import `cfg` from here.

Production-hardened:
  - All unused env vars removed
  - Required secrets clearly separated from optional tuning params
  - Margin limits capped at real broker values (5x intraday)
  - Charge model uses full Indian statutory rates (not brokerage-only)
  - Replay is day-scoped by default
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
    """Read a required env var. Exits with a clear message if missing."""
    val = os.getenv(key)
    if not val:
        print(f"[CONFIG] FATAL: required env var '{key}' is not set.", file=sys.stderr)
        sys.exit(1)
    return val


# ─────────────────────────────────────────────────────────────────────────────
#  Sub-configs
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class TelegramConfig:
    """Optional: alerts for fills/errors. System runs fine without it."""
    bot_token: str = field(default_factory=lambda: os.getenv("TELEGRAM_BOT_TOKEN", ""))
    username:  str = field(default_factory=lambda: os.getenv("TELEGRAM_USERNAME", ""))

    @property
    def enabled(self) -> bool:
        return bool(self.bot_token and self.username)


@dataclass(frozen=True)
class BrokerConfig:
    """
    Angel One SmartAPI credentials — only needed when LIVE_TRADE=true.
    Never required for paper trading or replay.
    """
    api_key:     str  = field(default_factory=lambda: os.getenv("API_KEY", ""))
    client_id:   str  = field(default_factory=lambda: os.getenv("CLIENT_ID", ""))
    password:    str  = field(default_factory=lambda: os.getenv("PASSWORD", ""))
    totp_secret: str  = field(default_factory=lambda: os.getenv("TOTP_SECRET", ""))
    live_trade:  bool = field(default_factory=lambda: _bool(os.getenv("LIVE_TRADE"), False))

    def validate_live(self):
        """Call this before going live — will sys.exit if credentials are missing."""
        for key in ("API_KEY", "CLIENT_ID", "PASSWORD", "TOTP_SECRET"):
            if not os.getenv(key):
                print(f"[CONFIG] FATAL: LIVE_TRADE=true but '{key}' is not set.", file=sys.stderr)
                sys.exit(1)


@dataclass(frozen=True)
class DatabaseConfig:
    host:     str = field(default_factory=lambda: os.getenv("DB_HOST", "localhost"))
    port:     int = field(default_factory=lambda: int(os.getenv("DB_PORT", "5432")))
    name:     str = field(default_factory=lambda: os.getenv("DB_NAME", "trading"))
    user:     str = field(default_factory=lambda: os.getenv("DB_USER", "trader"))
    password: str = field(default_factory=lambda: os.getenv("DB_PASS", ""))
    pool_min: int = field(default_factory=lambda: int(os.getenv("DB_POOL_MIN", "2")))
    pool_max: int = field(default_factory=lambda: int(os.getenv("DB_POOL_MAX", "10")))

    @property
    def dsn(self) -> str:
        return f"postgresql://{self.user}:{self.password}@{self.host}:{self.port}/{self.name}"


@dataclass(frozen=True)
class RabbitMQConfig:
    host:     str = field(default_factory=lambda: os.getenv("RABBITMQ_HOST", "localhost"))
    port:     int = field(default_factory=lambda: int(os.getenv("RABBITMQ_PORT", "5672")))
    user:     str = field(default_factory=lambda: os.getenv("RABBITMQ_USER", "trader"))
    password: str = field(default_factory=lambda: os.getenv("RABBITMQ_PASS", ""))
    exchange: str = field(default_factory=lambda: os.getenv("RABBITMQ_EXCHANGE", "trademe"))
    publisher_confirms: bool = field(default_factory=lambda: _bool(os.getenv("MQ_PUBLISHER_CONFIRMS"), True))

    # Queue names (topic-based routing) — not configurable per-environment
    Q_SIGNALS:  str = "trademe.signals"
    Q_TRADES:   str = "trademe.trades"
    Q_PIPELINE: str = "trademe.pipeline"
    Q_ALERTS:   str = "trademe.alerts"
    Q_ERRORS:   str = "trademe.errors"


@dataclass(frozen=True)
class AppConfig:
    stock_file:       str  = field(default_factory=lambda: os.getenv("STOCK_FILE", "watchlist.json"))
    log_save:         bool = field(default_factory=lambda: _bool(os.getenv("LOG_SAVE"), True))
    log_level:        int  = field(default_factory=lambda: int(os.getenv("LOG_LEVEL", "3")))
    data_export_path: str  = field(default_factory=lambda: os.getenv("DATA_EXPORT_PATH", "./exports/data_sheet.csv"))
    backfill_years:   int  = field(default_factory=lambda: int(os.getenv("BACKFILL_YEARS", "3")))
    health_port:      int  = field(default_factory=lambda: int(os.getenv("HEALTH_PORT", "8080")))
    bar_granularity:  str  = field(default_factory=lambda: os.getenv("BAR_GRANULARITY", "5m"))
    market_open:      str  = field(default_factory=lambda: os.getenv("MARKET_OPEN", "09:15"))
    market_close:     str  = field(default_factory=lambda: os.getenv("MARKET_CLOSE", "15:30"))
    market_timezone:  str  = field(default_factory=lambda: os.getenv("MARKET_TIMEZONE", "Asia/Kolkata"))
    etf_only:         bool = field(default_factory=lambda: _bool(os.getenv("ETF_ONLY"), False))

    # LightGBM model file paths
    clf_model_path: str = field(default_factory=lambda: os.getenv("CLF_MODEL_PATH", "./models/lgbm_clf.txt"))
    reg_model_path: str = field(default_factory=lambda: os.getenv("REG_MODEL_PATH", "./models/lgbm_reg.txt"))

    # AI device (cpu / cuda)
    ai_device:      str = field(default_factory=lambda: os.getenv("AI_DEVICE", "cpu"))
    ai_tree_method: str = field(default_factory=lambda: os.getenv("AI_TREE_METHOD", "hist"))


@dataclass(frozen=True)
class ScheduleConfig:
    """When the daily pipeline runs (24h format)."""
    target_hour:   int = field(default_factory=lambda: int(os.getenv("TARGET_HOUR", "15")))
    target_minute: int = field(default_factory=lambda: int(os.getenv("TARGET_MINUTE", "31")))


@dataclass(frozen=True)
class RiskConfig:
    """
    Hard risk limits enforced by the broker layer.
    These are guardrails — breaching any of them halts trading for the session.
    """
    daily_loss_limit:      float = field(default_factory=lambda: float(os.getenv("RISK_DAILY_LOSS_LIMIT", "0.02")))
    max_concurrent_trades: int   = field(default_factory=lambda: int(os.getenv("RISK_MAX_CONCURRENT_TRADES", "5")))
    per_trade_limit:       float = field(default_factory=lambda: float(os.getenv("RISK_PER_TRADE_LIMIT", "0.20")))
    recovery_mode:         bool  = field(default_factory=lambda: _bool(os.getenv("RISK_RECOVERY_MODE"), True))
    recovery_factor:       float = field(default_factory=lambda: float(os.getenv("RISK_RECOVERY_FACTOR", "0.5")))

    # Real broker intraday margin cap (Zerodha / Angel One: max 5× equity)
    # This is enforced in FakeBroker._check_buy_risk and SimulatedBroker.place_buy.
    max_intraday_leverage: float = field(default_factory=lambda: float(os.getenv("RISK_MAX_INTRADAY_LEVERAGE", "5.0")))

    # Margin Trade Funding (MTF) config
    mtf_enable:     bool  = field(default_factory=lambda: _bool(os.getenv("MTF_ENABLE"), False))
    mtf_multiplier: float = field(default_factory=lambda: float(os.getenv("MTF_MULTIPLIER", "4.0")))


@dataclass(frozen=True)
class ModelConfig:
    """Parameters used during BOTH training simulation AND live execution. Keep in sync."""
    initial_balance:  float = field(default_factory=lambda: float(os.getenv("INITIAL_BALANCE", "100000")))
    max_positions:    int   = field(default_factory=lambda: int(os.getenv("MAX_POSITIONS", "5")))
    position_pct:     float = field(default_factory=lambda: float(os.getenv("POSITION_PCT", "0.18")))
    kelly_fraction:   float = field(default_factory=lambda: float(os.getenv("KELLY_FRACTION", "0.25")))

    # ── Real NSE slippage & tick ────────────────────────────────────────────
    # Slippage: liquid large-cap intraday ~0.05–0.10% one-way
    slippage: float = field(default_factory=lambda: float(os.getenv("SLIPPAGE", "0.0005")))
    brokerage: float = field(default_factory=lambda: float(os.getenv("BROKERAGE", "0.0002")))
    tick_size: float = field(default_factory=lambda: float(os.getenv("TICK_SIZE", "0.05")))

    # ── Entry/exit gates ───────────────────────────────────────────────────
    stop_loss:         float = field(default_factory=lambda: float(os.getenv("STOP_LOSS", "-0.03")))
    take_profit:       float = field(default_factory=lambda: float(os.getenv("TAKE_PROFIT", "0.08")))
    confidence_gate:   float = field(default_factory=lambda: float(os.getenv("CONFIDENCE_GATE", "0.50")))
    pred_return_gate:  float = field(default_factory=lambda: float(os.getenv("PRED_RETURN_GATE", "0.005")))
    hold_bars:         int   = field(default_factory=lambda: int(os.getenv("HOLD_BARS", "60")))
    min_hold_bars:     int   = field(default_factory=lambda: int(os.getenv("MIN_HOLD_BARS", "5")))


@dataclass(frozen=True)
class SimulationConfig:
    """
    High-fidelity simulation settings.
    Latency range reflects real Angel One / Zerodha order round-trip on a good connection.
    """
    latency_min_ms:     int   = field(default_factory=lambda: int(os.getenv("SIM_LATENCY_MIN_MS", "150")))
    latency_max_ms:     int   = field(default_factory=lambda: int(os.getenv("SIM_LATENCY_MAX_MS", "600")))
    order_book_depth:   int   = field(default_factory=lambda: int(os.getenv("SIM_ORDER_BOOK_DEPTH", "5")))
    market_impact_k:    float = field(default_factory=lambda: float(os.getenv("SIM_MARKET_IMPACT_K", "0.1")))

    # Realistic rejection rate for simulating partial fills / circuit breakers
    rejection_rate_pct: float = field(default_factory=lambda: float(os.getenv("SIM_REJECTION_RATE_PCT", "3.0")))

    # Angel One intraday charge constants (fixed by SEBI — do not make env-configurable)
    brokerage_intraday_flat: float = 20.0      # ₹20 per executed order
    brokerage_intraday_pct:  float = 0.0003    # 0.03% — whichever is lower
    stt_intraday_sell_pct:   float = 0.00025   # 0.025% on sell side only
    nse_exchange_pct:        float = 0.0000325 # 0.00325%
    gst_pct:                 float = 0.18      # 18% on brokerage + exchange fees
    sebi_pct:                float = 0.0000001 # ₹10 per crore
    stamp_duty_buy_pct:      float = 0.00003   # 0.003% on buy side only (intraday)


@dataclass(frozen=True)
class PortfolioConfig:
    """Tuning variables for the PortfolioAI decision layer."""
    # Composite score weights (must sum to ~1.0 before the risk penalty)
    w_conf: float = field(default_factory=lambda: float(os.getenv("PORTFOLIO_W_CONF", "0.30")))
    w_ret:  float = field(default_factory=lambda: float(os.getenv("PORTFOLIO_W_RET", "0.25")))
    w_mtf:  float = field(default_factory=lambda: float(os.getenv("PORTFOLIO_W_MTF", "0.10")))
    w_mom:  float = field(default_factory=lambda: float(os.getenv("PORTFOLIO_W_MOM", "0.15")))
    w_vol:  float = field(default_factory=lambda: float(os.getenv("PORTFOLIO_W_VOL", "0.10")))
    w_rsid: float = field(default_factory=lambda: float(os.getenv("PORTFOLIO_W_RSID", "0.05")))
    w_risk: float = field(default_factory=lambda: float(os.getenv("PORTFOLIO_W_RISK", "0.05")))

    # Regime thresholds
    bull_nifty_threshold: float = field(default_factory=lambda: float(os.getenv("PORTFOLIO_BULL_NIFTY_THRESHOLD", "0.002")))
    bear_nifty_threshold: float = field(default_factory=lambda: float(os.getenv("PORTFOLIO_BEAR_NIFTY_THRESHOLD", "-0.003")))
    bull_adx_min:         float = field(default_factory=lambda: float(os.getenv("PORTFOLIO_BULL_ADX_MIN", "20.0")))

    # Capital deployment caps
    # max_deploy_pct must respect the broker's intraday leverage cap.
    # With 5x leverage and 5 positions: up to 5 × 20% = 100% of equity can be deployed.
    # We cap at 95% to leave a buffer for charges.
    max_deploy_pct:       float = field(default_factory=lambda: float(os.getenv("PORTFOLIO_MAX_DEPLOY_PCT", "0.95")))
    target_deploy_pct:    float = field(default_factory=lambda: float(os.getenv("PORTFOLIO_TARGET_DEPLOY_PCT", "0.80")))
    max_single_stock_pct: float = field(default_factory=lambda: float(os.getenv("PORTFOLIO_MAX_SINGLE_STOCK_PCT", "0.25")))
    min_position_inr:     float = field(default_factory=lambda: float(os.getenv("PORTFOLIO_MIN_POSITION_INR", "5000")))
    min_buy_score:        float = field(default_factory=lambda: float(os.getenv("PORTFOLIO_MIN_BUY_SCORE", "0.45")))

    cooldown_bars:       int   = field(default_factory=lambda: int(os.getenv("PORTFOLIO_COOLDOWN_BARS", "10")))
    min_net_gain_pct:    float = field(default_factory=lambda: float(os.getenv("PORTFOLIO_MIN_NET_GAIN_PCT", "0.008")))
    # Full round-trip statutory charges: brokerage×2 + STT + exchange + GST + stamp
    # For ₹1L trade intraday: ~₹80–120 total = ~0.08–0.12%. Use 0.15% as conservative gate.
    brokerage_roundtrip: float = field(default_factory=lambda: float(os.getenv("PORTFOLIO_BROKERAGE_ROUNDTRIP", "0.0015")))
    sell_signal_streak:  int   = field(default_factory=lambda: int(os.getenv("PORTFOLIO_SELL_SIGNAL_STREAK", "2")))
    min_hold_confidence: float = field(default_factory=lambda: float(os.getenv("PORTFOLIO_MIN_HOLD_CONFIDENCE", "0.45")))

    rsi_overbought:       float = field(default_factory=lambda: float(os.getenv("PORTFOLIO_RSI_OVERBOUGHT", "70.0")))
    rsi_oversold:         float = field(default_factory=lambda: float(os.getenv("PORTFOLIO_RSI_OVERSOLD", "35.0")))
    high_conviction_score: float = field(default_factory=lambda: float(os.getenv("PORTFOLIO_HIGH_CONVICTION_SCORE", "0.60")))
    low_conviction_score:  float = field(default_factory=lambda: float(os.getenv("PORTFOLIO_LOW_CONVICTION_SCORE", "0.45")))


# ─────────────────────────────────────────────────────────────────────────────
#  Root config
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Config:
    telegram:  TelegramConfig  = field(default_factory=TelegramConfig)
    broker:    BrokerConfig    = field(default_factory=BrokerConfig)
    db:        DatabaseConfig  = field(default_factory=DatabaseConfig)
    mq:        RabbitMQConfig  = field(default_factory=RabbitMQConfig)
    app:       AppConfig       = field(default_factory=AppConfig)
    schedule:  ScheduleConfig  = field(default_factory=ScheduleConfig)
    risk:      RiskConfig      = field(default_factory=RiskConfig)
    model:     ModelConfig     = field(default_factory=ModelConfig)
    portfolio: PortfolioConfig = field(default_factory=PortfolioConfig)
    sim:       SimulationConfig= field(default_factory=SimulationConfig)

    def __post_init__(self):
        self._validate_all()
        if self.broker.live_trade:
            # Validate credentials immediately so the process fails fast
            self.broker.validate_live()
            from utils.logger import Logger
            Logger("Config").warning("LIVE_TRADE=true — forcing simulation latency to 0ms.")
            object.__setattr__(self.sim, "latency_min_ms", 0)
            object.__setattr__(self.sim, "latency_max_ms", 0)

    def _validate_all(self):
        """Minimal validation for core dependencies."""
        # Database password is often required in production
        if os.getenv("NODE_ENV") == "production":
            if not self.db.password:
                print("[CONFIG] WARNING: DB_PASS is empty in production.", file=sys.stderr)
            if not self.mq.password:
                print("[CONFIG] WARNING: RABBITMQ_PASS is empty in production.", file=sys.stderr)


# ── Singleton ──────────────────────────────────────────────────────────────
cfg = Config()
