"""
services/pipeline.py
====================
Scheduled training pipeline:
  1. Waits until TARGET_HOUR:TARGET_MINUTE (configurable)
  2. Runs DataCollector backfill
  3. Exports data_sheet.csv
  4. Retrains LightGBM models
  5. Publishes status events to MQ throughout

Fix over original: does NOT publish to MQ before verifying connectivity.
"""

from __future__ import annotations

import time
from datetime import datetime, timedelta

from config import cfg
from data.collector import DataCollector
from data.export import Exporter
from model.training import train_model
from adapters.mq import publish, Q_PIPELINE, Q_ERRORS
from utils.logger import Logger

_log = Logger("Pipeline")


# ── Schedule helpers ──────────────────────────────────────────────────────────

def _seconds_until(hour: int, minute: int) -> float:
    now    = datetime.now()
    target = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if now >= target:
        target += timedelta(days=1)
    return (target - now).total_seconds()


# ── Pipeline execution ────────────────────────────────────────────────────────

import os
import tarfile
from adapters.telegram import get_telegram
from adapters.broker import FakeBroker

def _send_session_report():
    """Archive logs, export models, and send a summary to Telegram before training."""
    try:
        tg = get_telegram()
        _log.info("Generating pre-run session report ...")

        # 1. P&L Summary from Broker
        broker = FakeBroker()
        summary = broker.portfolio_summary()
        report  = broker.trade_report()
        
        msg = (
            "📊 *DAILY SESSION REPORT*\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"💰 *Equity*: ₹{summary['equity']:,.2f}\n"
            f"📈 *Total P&L*: ₹{summary['total_pnl']:+,.2f} ({summary['total_return_pct']:+.2f}%)\n"
            f"📦 *Positions*: {summary['n_open_positions']}\n"
            f"🔄 *Total Trades*: {summary['n_trades']}\n"
            f"🎯 *Win Rate*: {report.get('win_rate_pct', 0):.1f}%\n"
            "━━━━━━━━━━━━━━━━━━━━\n"
            "📦 _Archiving logs and models ..._"
        )
        tg.send_message(msg)

        # 2. Archive Logs
        log_archive = f"reports/logs_{datetime.now().strftime('%Y%m%d')}.tar.xz"
        os.makedirs("reports", exist_ok=True)
        
        with tarfile.open(log_archive, "w:xz") as tar:
            if os.path.exists("logs"):
                tar.add("logs", arcname="logs")
        
        tg.send_document(log_archive, caption="📁 Daily Logs Archive (XZ)")

        # 3. Archive Models
        model_archive = f"reports/models_{datetime.now().strftime('%Y%m%d_%H%M%S')}.tar.xz"
        with tarfile.open(model_archive, "w:xz") as tar:
            if os.path.exists(cfg.app.clf_model_path):
                tar.add(cfg.app.clf_model_path, arcname=os.path.basename(cfg.app.clf_model_path))
            if os.path.exists(cfg.app.reg_model_path):
                tar.add(cfg.app.reg_model_path, arcname=os.path.basename(cfg.app.reg_model_path))
        
        tg.send_document(model_archive, caption="🤖 Trained Models Archive (tar.xz)")

        _log.success("Session report and model backup sent to Telegram")

    except Exception as exc:
        _log.error(f"Failed to generate session report: {exc}")


def run_pipeline():
    ts = datetime.now().isoformat()
    _log.info("Pipeline starting …")

    try:
        # Pre-start reporting
        _send_session_report()

        publish("pipeline.start", {"event": "pipeline_start", "ts": ts})

        _log.info("Step 1/3 — Data collection (backfill)")
        DataCollector().run_backfill()

        _log.info("Step 2/3 — Export data_sheet.csv")
        Exporter().export_data_sheet()

        _log.info("Step 3/3 — Model training")
        train_model()

        _log.success("Pipeline finished successfully")
        publish("pipeline.start", {"event": "pipeline_done", "ts": datetime.now().isoformat()})

    except Exception as exc:
        _log.error(f"Pipeline failed: {exc}")
        try:
            publish("error.pipeline", {"event": "pipeline_error", "error": str(exc), "ts": ts})
        except Exception:
            pass
        raise


# ── Scheduler loop ────────────────────────────────────────────────────────────

def run_scheduler():
    """Block forever, running the pipeline once per day at the configured time."""
    _log.info(
        f"Pipeline scheduler started — will run daily at "
        f"{cfg.schedule.target_hour:02d}:{cfg.schedule.target_minute:02d}"
    )

    while True:
        wait_secs = _seconds_until(cfg.schedule.target_hour, cfg.schedule.target_minute)
        next_run  = (datetime.now() + timedelta(seconds=wait_secs)).strftime("%Y-%m-%d %H:%M")
        _log.info(f"Next pipeline run: {next_run}  (sleeping {wait_secs/3600:.1f}h)")
        time.sleep(wait_secs)
        run_pipeline()


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "--now":
        run_pipeline()
    else:
        run_scheduler()
