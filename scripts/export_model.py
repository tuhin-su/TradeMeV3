"""
scripts/export_model.py
=======================
Package the two LightGBM model files + metadata into a single binary .pkg
bundle that the Engine can load with `package_path=...`.

Usage
-----
  python scripts/export_model.py
  python scripts/export_model.py --clf models/lgbm_clf.txt --reg models/lgbm_reg.txt
"""

import argparse
import json
import os
import sys
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import joblib
import lightgbm as lgb

from config import cfg
from utils.logger import Logger

_log = Logger("ExportModel")


def export_package(
    clf_path: str,
    reg_path: str,
    out_path: str,
    symbols:  list[str] | None = None,
):
    _log.info(f"Loading classifier: {clf_path}")
    clf = lgb.Booster(model_file=clf_path)

    _log.info(f"Loading regressor: {reg_path}")
    reg = lgb.Booster(model_file=reg_path)

    if symbols is None:
        try:
            with open(cfg.app.stock_file) as fh:
                data = json.load(fh)
            symbols = [s.get("name", s.get("symbol", "")).replace("-EQ", "") for s in data]
        except Exception:
            symbols = ["HDFCBANK", "ICICIBANK", "INFY", "RELIANCE", "TCS"]

    metadata = {
        "exported_at": datetime.utcnow().isoformat(),
        "clf_path":    clf_path,
        "reg_path":    reg_path,
        "features": {
            "symbols":         symbols,
            "confidence_gate": cfg.model.confidence_gate,
            "pred_ret_gate":   cfg.model.pred_return_gate,
            "stop_loss":       cfg.model.stop_loss,
            "take_profit":     cfg.model.take_profit,
        },
    }

    pkg = {"clf": clf, "reg": reg, "metadata": metadata}
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    joblib.dump(pkg, out_path, compress=3)

    size_mb = os.path.getsize(out_path) / 1024 / 1024
    _log.success(f"Package saved → {out_path}  ({size_mb:.1f} MB)")
    _log.info(f"Metadata: {json.dumps(metadata, indent=2)}")


def _parse():
    p = argparse.ArgumentParser(description="Export LightGBM models to .pkg bundle")
    p.add_argument("--clf",  default=cfg.app.clf_model_path)
    p.add_argument("--reg",  default=cfg.app.reg_model_path)
    p.add_argument("--out",  default="models/trademe_model.pkg")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse()
    export_package(args.clf, args.reg, args.out)
