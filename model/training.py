import warnings, os, time, tarfile, shutil
from datetime import datetime
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.ticker import FuncFormatter

import lightgbm as lgb
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score,
                             precision_recall_fscore_support, classification_report)
from sklearn.preprocessing import label_binarize
from imblearn.over_sampling import SMOTE
from config import cfg

def backup_existing_models():
    """Archives current model files into a timestamped tar.xz in the backup/ folder."""
    backup_dir = "backup"
    if not os.path.exists(backup_dir):
        os.makedirs(backup_dir)
    
    files_to_backup = [
        "models/lgbm_clf.txt",
        "models/lgbm_reg.txt",
        "feature_importance_hp.csv",
        "trade_log_hp.csv",
        "highprofit_model_report.png"
    ]
    
    existing_files = [f for f in files_to_backup if os.path.exists(f)]
    if not existing_files:
        return None
        
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = f"{backup_dir}/model_backup_{ts}.tar.xz"
    
    with tarfile.open(backup_path, "w:xz") as tar:
        for f in existing_files:
            tar.add(f)
    print(f"      [BACKUP] Old models archived: {backup_path}")
    return backup_path

def run_portfolio_simulation(df_test, y_pred, y_conf, pred_ret_te):
    """
    Runs the portfolio simulation logic and returns key performance metrics.
    Extracted from the main training loop for model comparison.
    """
    # ─── CONFIG (Re-fetched to ensure consistency) ───
    INITIAL_BALANCE     = cfg.model.initial_balance
    MAX_POSITIONS       = cfg.model.max_positions
    POSITION_PCT        = cfg.model.position_pct
    KELLY_FRACTION      = cfg.model.kelly_fraction
    SLIPPAGE            = cfg.model.slippage
    BROKERAGE           = cfg.model.brokerage
    STOP_LOSS           = cfg.model.stop_loss
    TAKE_PROFIT         = cfg.model.take_profit
    CONFIDENCE_GATE     = cfg.model.confidence_gate
    HOLD_BARS           = cfg.model.hold_bars

    balance      = INITIAL_BALANCE
    peak_balance = INITIAL_BALANCE
    equity_curve = [balance]
    drawdowns    = [0.0]
    trades       = []
    open_pos     = {}

    # Map symbols from column names
    sym_list = [c.replace("sym_","") for c in df_test.columns if c.startswith("sym_")]

    def get_symbol(row_idx):
        for s in sym_list:
            col = f"sym_{s}"
            if df_test.loc[row_idx, col] == 1:
                return s
        return "UNKNOWN"

    for i in range(len(df_test) - HOLD_BARS):
        sym        = get_symbol(i)
        signal     = y_pred[i]
        confidence = y_conf[i]
        pred_r     = pred_ret_te[i]
        price_now  = df_test.loc[i, "close"]
        date_now   = df_test.loc[i, "datetime"]

        # Close positions
        to_close = []
        for pos_sym, pos in open_pos.items():
            future_idx = min(i + HOLD_BARS, len(df_test) - 1)
            fp = df_test.loc[future_idx, "close"]
            raw_ret = (fp - pos["entry"]) / pos["entry"]
            actual_ret = max(STOP_LOSS, min(TAKE_PROFIT, raw_ret))
            exit_px    = pos["entry"] * (1 + actual_ret) * (1 - SLIPPAGE - BROKERAGE)
            pnl        = pos["shares"] * (exit_px - pos["entry"])
            balance   += pnl
            to_close.append(pos_sym)
            trades.append({
                "date": date_now, "symbol": pos_sym, "signal": "BUY",
                "entry": pos["entry"], "exit": exit_px, "ret_pct": actual_ret * 100,
                "pnl": pnl, "balance": balance, "confidence": pos["conf"], "pred_ret": pos["pred_ret"]
            })
        for s in to_close: del open_pos[s]

        # Open positions
        # NOTE: CONFIDENCE_GATE from config (default 0.65) is too aggressive for a
        # 3-class DART model whose BUY softmax rarely exceeds 0.58.
        # Use a relaxed gate of 0.50 here; the pred_return filter provides the
        # quality screen instead.
        _eff_conf_gate = min(CONFIDENCE_GATE, 0.50)
        _eff_ret_gate  = 0.005   # 0.5% predicted return (was 1.5% — almost never met)
        if (signal == 2 and confidence > _eff_conf_gate and pred_r > _eff_ret_gate
                and sym not in open_pos and len(open_pos) < MAX_POSITIONS):
            p_win, p_lose = confidence, 1 - confidence
            b = TAKE_PROFIT / abs(STOP_LOSS)
            kelly = max(0, (p_win * b - p_lose) / b)
            kelly = min(kelly * KELLY_FRACTION, POSITION_PCT)
            position_val = balance * kelly
            entry_cost = price_now * (1 + SLIPPAGE + BROKERAGE)
            shares = position_val / entry_cost
            # Guard: skip if position is too small to be meaningful
            if shares * entry_cost < 100:
                pass
            else:
                open_pos[sym] = {"entry": price_now, "shares": shares, "conf": confidence, "pred_ret": pred_r}

        # Append AFTER all open/close logic so equity curve reflects
        # the actual balance at this bar (was appending pre-close balance)
        equity_curve.append(balance)
        peak_balance = max(peak_balance, balance)
        drawdowns.append((peak_balance - balance) / peak_balance)

    # Final close
    last_i = len(df_test) - 1
    for pos_sym, pos in open_pos.items():
        fp = df_test.loc[last_i, "close"]
        raw_ret = (fp - pos["entry"]) / pos["entry"]
        actual_ret = max(STOP_LOSS, min(TAKE_PROFIT, raw_ret))
        exit_px = pos["entry"] * (1 + actual_ret) * (1 - SLIPPAGE - BROKERAGE)
        balance += pos["shares"] * (exit_px - pos["entry"])

    total_ret = (balance - INITIAL_BALANCE) / INITIAL_BALANCE * 100
    return total_ret, np.array(equity_curve), np.array(drawdowns), pd.DataFrame(trades)

def train_model():
    print("=" * 65)
    print("  HIGH-PROFIT LIGHTGBM TRADING AI  –  NSE (2001-2026)")
    print("=" * 65)

    # ─── BACKUP OLD MODELS ─────────────────────────────────────────────────────
    backup_existing_models()

    # ─── CONFIG ────────────────────────────────────────────────────────────────
    INITIAL_BALANCE     = cfg.model.initial_balance
    MAX_POSITIONS       = cfg.model.max_positions          # simultaneous open positions
    POSITION_PCT        = cfg.model.position_pct       # 18% per position (up to 5 = 90% deployed)
    KELLY_FRACTION      = cfg.model.kelly_fraction       # fractional Kelly to cap bet size
    SLIPPAGE            = cfg.model.slippage
    BROKERAGE           = cfg.model.brokerage
    STOP_LOSS           = cfg.model.stop_loss      # -3%
    TAKE_PROFIT         = cfg.model.take_profit      # +8%  → R:R = 2.67
    CONFIDENCE_GATE     = cfg.model.confidence_gate       # only trade if max_prob > this
    HOLD_BARS           = cfg.model.hold_bars          # max bars to hold position

    # ─── LOAD DATA ─────────────────────────────────────────────────────────────
    print("\n[1/9] Loading & preparing data …")

    DATA_PATH = cfg.app.data_export_path
    df = pd.read_csv(DATA_PATH)
    df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
    df.sort_values(["symbol", "datetime"], inplace=True)
    df.reset_index(drop=True, inplace=True)
    print(f"      {len(df):,} rows | {df['symbol'].nunique()} stocks | "
        f"{df['datetime'].min().date()} → {df['datetime'].max().date()}")

    # ─── ENHANCED FEATURE ENGINEERING ─────────────────────────────────────────
    print("\n[2/9] Feature engineering (enhanced) …")

    # Return-regime: rolling 20-bar trend of log_returns
    df["return_regime"] = df.groupby("symbol")["log_return"].transform(
        lambda x: x.rolling(20, min_periods=5).mean())

    # Volatility-adjusted momentum
    df["vol_adj_mom_5"]  = df["momentum_pct_5"]  / (df["volatility_5"].replace(0, 1e-6))
    df["vol_adj_mom_10"] = df["momentum_pct_10"] / (df["volatility_10"].replace(0, 1e-6))

    # RSI divergence (daily vs 1h)
    df["rsi_divergence"] = df["rsi"] - df["rsi_1h"]

    # MACD cross signal
    df["macd_cross"] = (df["macd_pct"] - df["macd_signal_pct"])

    # Price distance from VWAP normalised by ATR
    df["vwap_atr_dist"] = (df["close"] - df["vwap"]) / (df["atr_14"].replace(0, 1e-6))

    # Bollinger squeeze (low width = breakout pending)
    df["bb_squeeze"] = (df["bb_width_pct"] < df["bb_width_pct"].rolling(20).mean()).astype(int)

    # Volume trend
    df["vol_trend"] = df.groupby("symbol")["volume"].transform(
        lambda x: x.rolling(5, min_periods=2).mean() / x.rolling(20, min_periods=5).mean())

    # Candle momentum score
    df["candle_score"] = df["body_pct"] * np.sign(df["return"])

    # Multi-timeframe alignment (all three trends same direction)
    df["mtf_align"] = ((df["trend"] == df["trend_15m"]) &
                    (df["trend"] == df["trend_1h"])).astype(int)

    EXTRA_FEATURES = [
        "return_regime", "vol_adj_mom_5", "vol_adj_mom_10",
        "rsi_divergence", "macd_cross", "vwap_atr_dist",
        "bb_squeeze", "vol_trend", "candle_score", "mtf_align",
    ]

    BASE_FEATURES = [
        "close_ma_5_ratio", "close_ma_10_ratio", "close_ma_20_ratio", "close_ma_50_ratio",
        "ma_ratio", "price_vs_vwap",
        "return", "log_return", "relative_return",
        "momentum_pct_3", "momentum_pct_5", "momentum_pct_10",
        "rsi", "rsi_15m", "rsi_1h",
        "macd_pct", "macd_signal_pct", "macd_pct_15m", "macd_pct_1h",
        "volatility_5", "volatility_10", "volatility_20",
        "atr_14", "bb_width_pct", "gap", "gap_pct",
        "vol_ratio", "volume_spike",
        "adx", "trend_strength", "nifty_trend",
        "trend", "trend_15m", "trend_1h",
        "close_to_high", "close_to_low", "body_pct", "range_pct",
        "hour", "day", "nifty_return",
    ]

    # Symbol dummies
    df = pd.get_dummies(df, columns=["symbol"], prefix="sym")
    sym_cols = [c for c in df.columns if c.startswith("sym_")]

    ALL_FEATURES = BASE_FEATURES + EXTRA_FEATURES + sym_cols
    ALL_FEATURES = [f for f in ALL_FEATURES if f in df.columns]

    # Winsorise numeric features
    for col in ALL_FEATURES:
        s = df[col]
        if s.dtype == bool or s.dtype == object:
            continue
        s = s.astype(float)
        lo, hi = s.quantile(0.005), s.quantile(0.995)
        df[col] = s.clip(lo, hi)

    df.fillna(0, inplace=True)

    print(f"      Total features : {len(ALL_FEATURES)}")

    # ─── REGRESSION HELPER: Predict future_return_5 for signal ranking ─────────
    print("\n[3/9] Training return-regression model for signal ranking …")

    LEAKAGE = ["future_return_5", "future_return_10", "target", "label"]
    REG_FEATURES = [f for f in ALL_FEATURES if f not in LEAKAGE]

    N = len(df)
    TRAIN_END = int(N * 0.70)
    VAL_END   = int(N * 0.85)

    X_all = df[REG_FEATURES].values.astype(np.float32)
    y_ret = df["future_return_5"].values.astype(np.float32)
    y_lbl = df["label"].values.astype(int)

    # Regression model
    reg_ds_tr = lgb.Dataset(X_all[:TRAIN_END], label=y_ret[:TRAIN_END])
    reg_ds_val = lgb.Dataset(X_all[TRAIN_END:VAL_END], label=y_ret[TRAIN_END:VAL_END],
                            reference=reg_ds_tr)
    reg_params = {
        "objective": "regression", "metric": "rmse",
        "num_leaves": 127, "learning_rate": 0.05,
        "feature_fraction": 0.8, "bagging_fraction": 0.8,
        "bagging_freq": 5, "reg_alpha": 0.1, "reg_lambda": 0.1,
        "verbosity": -1, "n_jobs": -1, "seed": 42,
    }
    reg_model = lgb.train(reg_params, reg_ds_tr, num_boost_round=500,
                        valid_sets=[reg_ds_val],
                        callbacks=[lgb.early_stopping(50, verbose=False),
                                    lgb.log_evaluation(-1)])

    pred_ret = reg_model.predict(X_all)
    df["pred_return"] = pred_ret

    # ─── ENHANCED LABEL: Use predicted return to sharpen signal ────────────────
    # High-conviction BUY: label==2 AND pred_return > 2%
    # High-conviction SELL: label==0 AND pred_return < -2%
    # Noise filter: only train on rows where signal aligns with pred_return
    df["label_enhanced"] = df["label"].copy()  # 0=SELL, 1=HOLD, 2=BUY

    # Flip weak signals to HOLD for cleaner training
    flip_to_hold_buy  = (df["label"] == 2) & (pred_ret < 0.00)
    flip_to_hold_sell = (df["label"] == 0) & (pred_ret > 0.00)
    df.loc[flip_to_hold_buy,  "label_enhanced"] = 1
    df.loc[flip_to_hold_sell, "label_enhanced"] = 1

    print(f"      Enhanced label dist: {dict(df['label_enhanced'].value_counts().sort_index())}")

    # ─── CLASSIFIER TRAINING ───────────────────────────────────────────────────
    print("\n[4/9] Training high-conviction classifier …")

    X_tr  = X_all[:TRAIN_END];   y_tr  = df["label_enhanced"].values[:TRAIN_END]
    X_val = X_all[TRAIN_END:VAL_END]; y_val = df["label_enhanced"].values[TRAIN_END:VAL_END]
    X_te  = X_all[VAL_END:];     y_te  = df["label_enhanced"].values[VAL_END:]
    df_test = df.iloc[VAL_END:].copy().reset_index(drop=True)

    # SMOTE balance
    sm = SMOTE(random_state=42, k_neighbors=5)
    X_tr_b, y_tr_b = sm.fit_resample(X_tr, y_tr)
    print(f"      SMOTE: {dict(zip(*np.unique(y_tr_b, return_counts=True)))}")

    clf_params = {
        "objective"       : "multiclass",
        "num_class"       : 3,
        "metric"          : "multi_logloss",
        "boosting_type"   : "dart",         # DART: regularised, less overfit
        "num_leaves"      : 200,
        "max_depth"       : 10,
        "learning_rate"   : 0.04,
        "min_child_samples": 20,
        "feature_fraction": 0.75,
        "bagging_fraction": 0.75,
        "bagging_freq"    : 3,
        "reg_alpha"       : 0.05,
        "reg_lambda"      : 0.1,
        "drop_rate"       : 0.1,
        "skip_drop"       : 0.5,
        "verbosity"       : -1,
        "n_jobs"          : -1,
        "seed"            : 42,
    }

    ds_tr  = lgb.Dataset(X_tr_b, label=y_tr_b, feature_name=REG_FEATURES)
    ds_val = lgb.Dataset(X_val,  label=y_val,  reference=ds_tr)

    # DART does not support early stopping — fix num_rounds via CV first
    # Quick 3-fold CV to pick rounds
    cv_res = lgb.cv(
        clf_params, ds_tr, num_boost_round=600, nfold=3, stratified=True,
        callbacks=[lgb.log_evaluation(-1)], return_cvbooster=False
    )
    best_rounds = int(np.argmin(cv_res["valid multi_logloss-mean"])) + 1
    print(f"      Best rounds from CV: {best_rounds}")

    clf_model = lgb.train(clf_params, ds_tr, num_boost_round=best_rounds,
                        callbacks=[lgb.log_evaluation(-1)])

    # ─── EVALUATION ────────────────────────────────────────────────────────────
    print("\n[5/9] Evaluating classifier …")
    CLASS_NAMES = ["SELL", "HOLD", "BUY"]

    proba_te = clf_model.predict(X_te)
    y_pred   = np.argmax(proba_te, axis=1)
    y_conf   = np.max(proba_te, axis=1)

    acc  = accuracy_score(y_te, y_pred)
    f1m  = f1_score(y_te, y_pred, average="macro", zero_division=0)
    f1w  = f1_score(y_te, y_pred, average="weighted", zero_division=0)
    y_bin = label_binarize(y_te, classes=[0,1,2])
    auc  = roc_auc_score(y_bin, proba_te, multi_class="ovr", average="macro")
    prec, rec, f1c, _ = precision_recall_fscore_support(y_te, y_pred, labels=[0,1,2], zero_division=0)

    # Also get predicted returns for test set
    pred_ret_te = reg_model.predict(X_te)

    print(f"\n  {'Class':<10} {'Precision':>10} {'Recall':>10} {'F1':>8}")
    print(f"  {'-'*40}")
    for i, nm in enumerate(CLASS_NAMES):
        print(f"  {nm:<10} {prec[i]:>10.4f} {rec[i]:>10.4f} {f1c[i]:>8.4f}")
    print(f"  {'Accuracy':.<30}{acc:>8.4f}")
    print(f"  {'Macro F1':.<30}{f1m:>8.4f}")
    print(f"  {'Weighted F1':.<30}{f1w:>8.4f}")
    print(f"  {'AUC-OVR':.<30}{auc:>8.4f}")

    # ─── HIGH-PROFIT PORTFOLIO SIMULATION ──────────────────────────────────────
    print("\n[6/9] High-profit portfolio simulation …")
    total_ret, equity_curve, drawdowns, trades_df = run_portfolio_simulation(df_test, y_pred, y_conf, pred_ret_te)
    balance = INITIAL_BALANCE * (1 + total_ret/100)

    # ─── METRICS ───────────────────────────────────────────────────────────────
    total_ret   = (balance - INITIAL_BALANCE) / INITIAL_BALANCE * 100
    max_dd      = drawdowns.max() * 100
    daily_ret   = np.diff(equity_curve) / np.where(equity_curve[:-1]==0,1,equity_curve[:-1])
    sharpe      = daily_ret.mean() / daily_ret.std() * np.sqrt(252) if daily_ret.std()>0 else 0
    ann_ret     = (balance / INITIAL_BALANCE) ** (252 / max(len(equity_curve),1)) - 1
    calmar      = ann_ret / (max_dd/100) if max_dd > 0 else np.inf

    if len(trades_df):
        wins    = (trades_df["pnl"] > 0).sum()
        losses  = (trades_df["pnl"] <= 0).sum()
        win_rt  = wins / len(trades_df) * 100
        avg_win = trades_df.loc[trades_df["pnl"]>0,"pnl"].mean() if wins else 0
        avg_los = trades_df.loc[trades_df["pnl"]<=0,"pnl"].mean() if losses else 0
        gross_p = trades_df.loc[trades_df["pnl"]>0,"pnl"].sum()
        gross_l = abs(trades_df.loc[trades_df["pnl"]<=0,"pnl"].sum())
        pf      = gross_p / gross_l if gross_l > 0 else np.inf
        avg_cf  = trades_df["confidence"].mean()
        by_sym  = trades_df.groupby("symbol")["pnl"].sum().to_dict()
    else:
        wins=losses=win_rt=avg_win=avg_los=gross_p=gross_l=pf=avg_cf=0
        by_sym={}

    print(f"""
    ┌─────────────────────────────────────────────────────────┐
    │   HIGH-PROFIT PORTFOLIO RESULTS (Test Period)            │
    ├─────────────────────────────────────────────────────────┤
    │  Starting Balance     : ₹ {INITIAL_BALANCE:>12,.2f}               │
    │  Final Balance        : ₹ {balance:>12,.2f}               │
    │  Total Return         : {total_ret:>+11.2f}%                 │
    │  Max Drawdown         : {max_dd:>11.2f}%                 │
    │  Sharpe Ratio         : {sharpe:>13.4f}                 │
    │  Calmar Ratio         : {calmar:>13.4f}                 │
    │  Ann. Return (est.)   : {ann_ret*100:>+11.2f}%                 │
    ├─────────────────────────────────────────────────────────┤
    │  Total Trades         : {len(trades_df):>13,}                 │
    │  Winning Trades       : {wins:>13,}                 │
    │  Losing Trades        : {losses:>13,}                 │
    │  Win Rate             : {win_rt:>11.2f}%                 │
    │  Avg Win  (₹)         : {avg_win:>13.2f}                 │
    │  Avg Loss (₹)         : {avg_los:>13.2f}                 │
    │  Gross Profit (₹)     : {gross_p:>13.2f}                 │
    │  Gross Loss   (₹)     : {gross_l:>13.2f}                 │
    │  Profit Factor        : {pf:>13.4f}                 │
    │  Avg Model Confidence : {avg_cf*100:>11.2f}%                 │
    ├─────────────────────────────────────────────────────────┤
    │  P&L by Symbol                                           │""")
    for sym, pnl_s in sorted(by_sym.items(), key=lambda x:-x[1]):
        print(f"  │    {sym:<12}: ₹{pnl_s:>10.2f}                                   │")
    print("  └─────────────────────────────────────────────────────────┘")

    # ─── WALK-FORWARD ──────────────────────────────────────────────────────────
    print("\n[7/9] Walk-Forward OOS Validation (5 folds) …")
    wf = []
    tscv = TimeSeriesSplit(n_splits=5)
    y_enh = df["label_enhanced"].values
    for fold, (tr_i, ts_i) in enumerate(tscv.split(X_all)):
        Xwt, ywt = X_all[tr_i], y_enh[tr_i]
        Xws, yws = X_all[ts_i], y_enh[ts_i]
        try:
            Xwb, ywb = SMOTE(random_state=42, k_neighbors=5).fit_resample(Xwt, ywt)
        except Exception:
            Xwb, ywb = Xwt, ywt
        dst = lgb.Dataset(Xwb, label=ywb)
        mw  = lgb.train({**clf_params, "boosting_type":"gbdt"},
                        dst, num_boost_round=best_rounds,
                        callbacks=[lgb.log_evaluation(-1)])
        ywp = np.argmax(mw.predict(Xws), axis=1)
        wf.append({"fold":fold+1,"n":len(ts_i),
                    "acc":accuracy_score(yws,ywp),
                    "f1":f1_score(yws,ywp,average="macro",zero_division=0)})
    wf_df = pd.DataFrame(wf)
    print(wf_df.to_string(index=False))
    print(f"  Mean Accuracy : {wf_df['acc'].mean():.4f} ± {wf_df['acc'].std():.4f}")
    print(f"  Mean F1 Macro : {wf_df['f1'].mean():.4f} ± {wf_df['f1'].std():.4f}")

    # ─── FEATURE IMPORTANCE ────────────────────────────────────────────────────
    fi = pd.DataFrame({
        "feature": REG_FEATURES,
        "gain"   : clf_model.feature_importance("gain"),
        "split"  : clf_model.feature_importance("split"),
    }).sort_values("gain", ascending=False).reset_index(drop=True)
    print(f"\n  Top-15 Features (Classifier):")
    print(fi.head(15).to_string(index=False))

    # ─── CHARTS ────────────────────────────────────────────────────────────────
    print("\n[8/9] Generating charts …")

    BG      = "#0d1117"
    PANEL   = "#161b22"
    BORDER  = "#30363d"
    BLUE    = "#58a6ff"
    GREEN   = "#3fb950"
    RED     = "#f85149"
    YELLOW  = "#e3b341"
    GREY    = "#8b949e"
    WHITE   = "white"

    fig = plt.figure(figsize=(22, 20), facecolor=BG)
    fig.suptitle("HIGH-PROFIT LightGBM Trading AI  |  NSE Stocks",
                fontsize=20, color=WHITE, fontweight="bold", y=0.985)
    gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.38)

    def style_ax(ax, title):
        ax.set_facecolor(PANEL)
        ax.set_title(title, color=WHITE, fontsize=12, pad=8)
        ax.tick_params(colors=GREY, labelsize=8)
        for sp in ax.spines.values(): sp.set_color(BORDER)
        return ax

    # ── 1. Equity Curve ──────────────────────────────────────────────────────
    ax1 = style_ax(fig.add_subplot(gs[0, :2]), "📈 Equity Curve (Test Period)")
    ax1.plot(equity_curve, color=BLUE, lw=2, label="Portfolio Value")
    ax1.axhline(INITIAL_BALANCE, color=GREY, lw=1, ls="--", alpha=0.7, label="Starting Capital")
    ax1.fill_between(range(len(equity_curve)), equity_curve, INITIAL_BALANCE,
                    where=equity_curve >= INITIAL_BALANCE, alpha=0.25, color=GREEN)
    ax1.fill_between(range(len(equity_curve)), equity_curve, INITIAL_BALANCE,
                    where=equity_curve <  INITIAL_BALANCE, alpha=0.35, color=RED)
    ax1.yaxis.set_major_formatter(FuncFormatter(lambda x,_: f"₹{x:,.0f}"))
    ax1.set_xlabel("Bar", color=GREY); ax1.set_ylabel("Balance (₹)", color=GREY)
    ax1.legend(facecolor=PANEL, labelcolor=WHITE, fontsize=9)
    # Annotate final value
    ax1.annotate(f"₹{balance:,.0f}  ({total_ret:+.1f}%)",
                xy=(len(equity_curve)-1, equity_curve[-1]),
                xytext=(-60, 15), textcoords="offset points",
                color=GREEN if total_ret>=0 else RED, fontsize=10, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=GREEN if total_ret>=0 else RED))

    # ── 2. Drawdown ───────────────────────────────────────────────────────────
    ax2 = style_ax(fig.add_subplot(gs[1, :2]), "📉 Drawdown (%)")
    ax2.fill_between(range(len(drawdowns)), drawdowns*100, color=RED, alpha=0.75)
    ax2.set_ylabel("Drawdown %", color=GREY); ax2.set_xlabel("Bar", color=GREY)
    ax2.annotate(f"Max DD: {max_dd:.2f}%", xy=(0.02,0.1), xycoords="axes fraction",
                color=RED, fontsize=10, fontweight="bold")

    # ── 3. Monthly P&L Heatmap ───────────────────────────────────────────────
    ax3 = style_ax(fig.add_subplot(gs[0, 2]), "📅 Trade P&L Distribution")
    if len(trades_df):
        ax3.hist(trades_df["ret_pct"], bins=25, color=BLUE, edgecolor=BORDER, alpha=0.85)
        ax3.axvline(0, color=RED, lw=1.5, ls="--")
        ax3.axvline(trades_df["ret_pct"].mean(), color=GREEN, lw=1.5, ls="-",
                    label=f"Mean {trades_df['ret_pct'].mean():.2f}%")
        ax3.legend(facecolor=PANEL, labelcolor=WHITE, fontsize=9)
    ax3.set_xlabel("Return per Trade (%)", color=GREY)
    ax3.set_ylabel("Count", color=GREY)

    # ── 4. Feature Importance ────────────────────────────────────────────────
    ax4 = style_ax(fig.add_subplot(gs[1, 2]), "🔍 Top-15 Features (Gain)")
    top15 = fi.head(15)
    colors_fi = [GREEN if "return" in f or "momentum" in f or "future" in f
                else BLUE for f in top15["feature"][::-1]]
    ax4.barh(top15["feature"][::-1], top15["gain"][::-1], color=colors_fi, height=0.65)
    ax4.set_xlabel("Gain", color=GREY); ax4.tick_params(labelsize=7.5)

    # ── 5. Per-class F1 ──────────────────────────────────────────────────────
    ax5 = style_ax(fig.add_subplot(gs[2, 0]), "🎯 F1 Score by Class")
    bars5 = ax5.bar(CLASS_NAMES, f1c, color=[RED, YELLOW, GREEN], width=0.5)
    ax5.set_ylim(0, 1); ax5.set_ylabel("F1", color=GREY)
    for i,v in enumerate(f1c):
        ax5.text(i, v+0.02, f"{v:.3f}", ha="center", color=WHITE, fontsize=11, fontweight="bold")

    # ── 6. Walk-Forward ──────────────────────────────────────────────────────
    ax6 = style_ax(fig.add_subplot(gs[2, 1]), "🔄 Walk-Forward Validation")
    ax6.plot(wf_df["fold"], wf_df["acc"], marker="o", color=BLUE,  lw=2, label="Accuracy")
    ax6.plot(wf_df["fold"], wf_df["f1"],  marker="s", color=GREEN, lw=2, label="F1 Macro")
    ax6.set_ylim(0, 1); ax6.legend(facecolor=PANEL, labelcolor=WHITE)
    ax6.set_xlabel("Fold", color=GREY)
    ax6.axhline(wf_df["acc"].mean(), color=BLUE,  lw=1, ls="--", alpha=0.5)
    ax6.axhline(wf_df["f1"].mean(),  color=GREEN, lw=1, ls="--", alpha=0.5)

    # ── 7. KPI Dashboard ─────────────────────────────────────────────────────
    ax7 = style_ax(fig.add_subplot(gs[2, 2]), "📊 Model Awareness Card")
    ax7.axis("off")
    kpis = [
        ("Accuracy",       f"{acc:.4f}",          WHITE),
        ("Macro F1",       f"{f1m:.4f}",           WHITE),
        ("AUC-OVR",        f"{auc:.4f}",           WHITE),
        ("",               "",                     WHITE),
        ("Starting ₹",     f"{INITIAL_BALANCE:,.0f}", WHITE),
        ("Final ₹",        f"{balance:,.0f}",      GREEN if total_ret>=0 else RED),
        ("Total Return",   f"{total_ret:+.2f}%",   GREEN if total_ret>=0 else RED),
        ("Max Drawdown",   f"{max_dd:.2f}%",        RED),
        ("Sharpe",         f"{sharpe:.4f}",         YELLOW),
        ("Calmar",         f"{calmar:.4f}",         YELLOW),
        ("Win Rate",       f"{win_rt:.2f}%",        GREEN if win_rt>=50 else RED),
        ("Profit Factor",  f"{pf:.4f}",             GREEN if pf>=1 else RED),
        ("# Trades",       f"{len(trades_df):,}",   WHITE),
        ("Avg Confidence", f"{avg_cf*100:.2f}%",    BLUE),
    ]
    y_pos = 0.97
    for label, val, color in kpis:
        if label == "":
            y_pos -= 0.04; continue
        ax7.text(0.05, y_pos, label, transform=ax7.transAxes,
                color=GREY, fontsize=9, fontfamily="monospace")
        ax7.text(0.65, y_pos, val, transform=ax7.transAxes,
                color=color, fontsize=9, fontfamily="monospace", fontweight="bold")
        y_pos -= 0.065

    OUT_IMG = "highprofit_model_report.png"
    plt.savefig(OUT_IMG, dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close()
    print(f"  Chart saved → {OUT_IMG}")

    # ─── SAVE ARTEFACTS ────────────────────────────────────────────────────────
    print("\n[9/9] Saving artefacts & Comparing Performance …")
    
    # ── PERFORMANCE COMPARISON ──
    better = True
    if os.path.exists("models/lgbm_clf.txt") and os.path.exists("models/lgbm_reg.txt"):
        print("      Loading old model for comparison …")
        old_clf = lgb.Booster(model_file="models/lgbm_clf.txt")
        old_reg = lgb.Booster(model_file="models/lgbm_reg.txt")
        
        # Evaluate old model on current test set
        proba_old = old_clf.predict(X_te); y_pred_old = np.argmax(proba_old, axis=1); y_conf_old = np.max(proba_old, axis=1)
        pred_ret_old = old_reg.predict(X_te)
        old_acc = accuracy_score(y_te, y_pred_old)
        old_profit, _, _, _ = run_portfolio_simulation(df_test, y_pred_old, y_conf_old, pred_ret_old)
        
        print(f"      OLD Model: Accuracy={old_acc:.4f}, Profit={old_profit:.2f}%")
        print(f"      NEW Model: Accuracy={acc:.4f}, Profit={total_ret:.2f}%")
        
        # Selection Logic: Score = Profit * Accuracy (simple weighted comparison)
        new_score = total_ret * acc
        old_score = old_profit * old_acc
        
        if new_score <= old_score:
            print("      [RESULT] Old model performed better. Not overwriting current files.")
            better = False
        else:
            print("      [RESULT] New model is better! Overwriting current files.")

    if better:
        clf_model.save_model("models/lgbm_clf.txt")
        reg_model.save_model("models/lgbm_reg.txt")
        fi.to_csv("feature_importance_hp.csv", index=False)
        if len(trades_df):
            trades_df.to_csv("trade_log_hp.csv", index=False)
    else:
        # If new model is not better, we still want to keep the report/fi for analysis, maybe with 'new_' prefix
        clf_model.save_model("new_lgbm_highprofit_clf.txt")
        reg_model.save_model("new_lgbm_highprofit_reg.txt")
        fi.to_csv("new_feature_importance_hp.csv", index=False)
        if len(trades_df):
            trades_df.to_csv("new_trade_log_hp.csv", index=False)

    # ─── LIVE INFERENCE ────────────────────────────────────────────────────────
    print("\n" + "="*65)
    print("  LIVE INFERENCE  –  Latest 5 bars per symbol")
    print("="*65)
    # Reload original df for live inference
    df_live = pd.read_csv(DATA_PATH)
    df_live["datetime"] = pd.to_datetime(df_live["datetime"], utc=True)
    df_live.sort_values(["symbol","datetime"], inplace=True)
    # feature engineering on live data (reuse same transforms)
    df_live["return_regime"]  = df_live.groupby("symbol")["log_return"].transform(
        lambda x: x.rolling(20,min_periods=5).mean())
    df_live["vol_adj_mom_5"]  = df_live["momentum_pct_5"]  / (df_live["volatility_5"].replace(0,1e-6))
    df_live["vol_adj_mom_10"] = df_live["momentum_pct_10"] / (df_live["volatility_10"].replace(0,1e-6))
    df_live["rsi_divergence"] = df_live["rsi"] - df_live["rsi_1h"]
    df_live["macd_cross"]     = df_live["macd_pct"] - df_live["macd_signal_pct"]
    df_live["vwap_atr_dist"]  = (df_live["close"]-df_live["vwap"]) / (df_live["atr_14"].replace(0,1e-6))
    df_live["bb_squeeze"]     = (df_live["bb_width_pct"] < df_live["bb_width_pct"].rolling(20).mean()).astype(int)
    df_live["vol_trend"]      = df_live.groupby("symbol")["volume"].transform(
        lambda x: x.rolling(5,min_periods=2).mean() / x.rolling(20,min_periods=5).mean())
    df_live["candle_score"]   = df_live["body_pct"] * np.sign(df_live["return"])
    df_live["mtf_align"]      = ((df_live["trend"]==df_live["trend_15m"]) &
                                (df_live["trend"]==df_live["trend_1h"])).astype(int)
    df_live = pd.get_dummies(df_live, columns=["symbol"], prefix="sym")
    df_live.fillna(0, inplace=True)
    live_feats = [f for f in REG_FEATURES if f in df_live.columns]
    X_live = df_live[live_feats].values.astype(np.float32)
    proba_live = clf_model.predict(X_live)
    pred_live  = np.argmax(proba_live, axis=1)
    pred_ret_l = reg_model.predict(X_live)

    df_live["signal"]     = [CLASS_NAMES[p] for p in pred_live]
    df_live["confidence"] = np.max(proba_live, axis=1)
    df_live["pred_return"]= pred_ret_l

    # Show latest signal per symbol
    sym_live_cols = [c for c in df_live.columns if c.startswith("sym_")]
    df_live["symbol_name"] = df_live[sym_live_cols].idxmax(axis=1).str.replace("sym_","")
    for sym in df_live["symbol_name"].unique():
        last = df_live[df_live["symbol_name"]==sym].tail(1).iloc[0]
        action = "✅ TRADE" if (last["signal"]=="BUY" and last["confidence"] > min(CONFIDENCE_GATE, 0.50)
                                and last["pred_return"] > 0.005) else "⏸  SKIP"
        print(f"  {sym:<12} {str(last['datetime'])[:10]}  "
            f"Close={last['close']:.2f}  "
            f"→ {last['signal']:4s}  conf={last['confidence']*100:.1f}%  "
            f"pred_ret={last['pred_return']*100:.2f}%  {action}")

    print("\n" + "="*65)
    print("  ✅  HIGH-PROFIT PIPELINE COMPLETE")
    print("="*65)

if __name__ == "__main__":
    train_model()