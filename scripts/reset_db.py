"""
scripts/reset_db.py
===================
Drop all TradeME tables and recreate the schema.
Use only in development / after a breaking schema change.

Usage
-----
  python scripts/reset_db.py --confirm
"""

import argparse
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import psycopg2
from config import cfg
from utils.logger import Logger

_log = Logger("ResetDB")

TABLES = ["signals", "trades", "features", "candles", "stocks"]


def reset(confirm: bool = False):
    if not confirm:
        print("Pass --confirm to actually drop tables.")
        sys.exit(1)

    _log.warning("Dropping all tables …")
    conn = psycopg2.connect(
        host=cfg.db.host, port=cfg.db.port,
        database=cfg.db.name, user=cfg.db.user, password=cfg.db.password,
    )
    conn.autocommit = True
    cur = conn.cursor()
    for t in TABLES:
        cur.execute(f"DROP TABLE IF EXISTS {t} CASCADE;")
        _log.info(f"  Dropped: {t}")
    cur.close()
    conn.close()

    _log.info("Recreating schema …")
    from adapters.database import Database
    Database()
    _log.success("Schema reset complete.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--confirm", action="store_true")
    args = p.parse_args()
    reset(args.confirm)
