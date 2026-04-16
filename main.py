"""
main.py
=======
Unified entry point for TradeME.

Usage
-----
  python main.py executor             # live paper trading (default)
  python main.py executor --replay    # historical replay mode
  python main.py pipeline             # run training pipeline once
  python main.py pipeline --schedule  # run pipeline on daily schedule
  python main.py train                # alias: run training only
  python main.py collect              # alias: run data collection only
  python main.py health               # start health check server only
  python main.py telegram-worker      # start the MQ → Telegram routing service
"""

from __future__ import annotations

import argparse
import sys
import os

# ── Ensure project root is on path ───────────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def _banner():
    print("""
╔══════════════════════════════════════════════════════════════╗
║          TradeME  —  AI-Powered NSE Trading System           ║
║          LightGBM · RabbitMQ · PostgreSQL · Python           ║
╚══════════════════════════════════════════════════════════════╝
""")


def cmd_executor(args):
    """Start the live trading executor."""
    from services.executor import main as executor_main
    # Rebuild sys.argv so executor's argparse sees the right flags
    sys.argv = [sys.argv[0]] + args.rest
    executor_main()


def cmd_pipeline(args):
    """Run the training pipeline (once or on a schedule)."""
    from services.pipeline import run_pipeline, run_scheduler
    if args.schedule:
        run_scheduler()
    else:
        run_pipeline()


def cmd_train(_args):
    """Train models from the existing data_sheet.csv."""
    from model.training import train_model
    train_model()


def cmd_collect(_args):
    """Collect + backfill OHLCV data into PostgreSQL."""
    from data.collector import DataCollector
    DataCollector().run_backfill()


def cmd_export(_args):
    """Export features from PostgreSQL to data_sheet.csv."""
    from data.export import Exporter
    Exporter().export_data_sheet()


def cmd_health(args):
    """Start the HTTP health-check server (blocking)."""
    from services.health import start
    start(block=True)


def cmd_reset_db(_args):
    """Drop and recreate all database tables (DESTRUCTIVE)."""
    print("⚠️  This will DROP all tables.  Ctrl-C to cancel …")
    import time; time.sleep(3)
    from adapters.database import Database
    Database()   # schema is created in __init__ (CREATE IF NOT EXISTS)
    print("✅  Schema reset complete.")
    

def cmd_worker(__args):
    """Start the MQ alert → Telegram routing script."""
    from workers.telegram_worker import main as worker_main
    worker_main()


# ── Argument parser ───────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="trademe",
        description="TradeME — AI Trading System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    sub = p.add_subparsers(dest="command", required=True)

    # executor
    ex = sub.add_parser("executor", help="Start the live trading loop")
    ex.set_defaults(func=cmd_executor)

    # pipeline
    pl = sub.add_parser("pipeline", help="Run the training pipeline")
    pl.add_argument("--schedule", action="store_true",
                    help="Run on daily schedule instead of once")
    pl.set_defaults(func=cmd_pipeline)

    # train
    tr = sub.add_parser("train", help="Train models from existing data_sheet.csv")
    tr.set_defaults(func=cmd_train)

    # collect
    co = sub.add_parser("collect", help="Collect and backfill OHLCV data")
    co.set_defaults(func=cmd_collect)

    # export
    ex2 = sub.add_parser("export", help="Export DB features to CSV")
    ex2.set_defaults(func=cmd_export)

    # health
    hl = sub.add_parser("health", help="Run health-check server")
    hl.set_defaults(func=cmd_health)

    # reset-db
    rd = sub.add_parser("reset-db", help="Reset database schema (destructive)")
    rd.set_defaults(func=cmd_reset_db)
    
    # telegram-worker
    tw = sub.add_parser("telegram-worker", help="Start MQ → Telegram routing service")
    tw.set_defaults(func=cmd_worker)

    return p


def main():
    _banner()
    parser = build_parser()
    args, unknown = parser.parse_known_args()

    # Combine any 'rest' (positional) with 'unknown' (flags)
    # This allows: python main.py executor --max-bars 0
    if not hasattr(args, "rest"):
        args.rest = unknown
    else:
        args.rest.extend(unknown)

    # Start health server as background service for all non-health commands
    if args.command != "health":
        try:
            from services.health import start as start_health
            start_health(block=False)
        except Exception:
            pass   # health server is non-critical

    args.func(args)


if __name__ == "__main__":
    main()
