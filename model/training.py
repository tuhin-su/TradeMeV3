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
# from imblearn.over_sampling import SMOTE
from config import cfg

def backup_existing_models():
    """Archives current model files into a timestamped tar.xz in the backup/ folder."""
    backup_dir = "backup"
    if not os.path.exists(backup_dir):
        os.makedirs(backup_dir)
    
    EXPORT_DIR = os.path.dirname(cfg.app.data_export_path)
    
    files_to_backup = [
        "models/lgbm_clf.txt",
        "models/lgbm_reg.txt",
        os.path.join(EXPORT_DIR, "feature_importance_hp.csv"),
        os.path.join(EXPORT_DIR, "trade_log_hp.csv"),
        os.path.join(EXPORT_DIR, "highprofit_model_report.png")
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

    # Track peak prices for trailing stops
    peak_prices = {}
    entry_bars  = {}

    for i in range(len(df_test)):
        # 1. Update existing positions (Mark to Market & Check Exits)
        to_close = []
        for pos_sym, pos in open_pos.items():
            price_now = df_test.loc[i, "close"]
            atr_now   = df_test.loc[i, "atr_14"]
            date_now  = df_test.loc[i, "datetime"]
            
            # Safety initialization if missing
            if pos_sym not in peak_prices:
                peak_prices[pos_sym] = pos["entry"]
            if pos_sym not in entry_bars:
                entry_bars[pos_sym] = i
                
            # Update peak price
            peak_prices[pos_sym] = max(peak_prices[pos_sym], price_now)
            
            # Current unrealised return
            ret_pct = (price_now - pos["entry"]) / pos["entry"]
            held_bars = i - entry_bars[pos_sym]
            
            # Exit Conditions (MUST match portfolio_ai.py)
            reason = None
            if price_now <= pos["entry"] * (1 + STOP_LOSS): reason = "SL_HIT"
            elif price_now >= pos["entry"] * (1 + TAKE_PROFIT): reason = "TP_HIT"
            elif held_bars >= HOLD_BARS: reason = "MAX_HOLD"
            # AI Rules
            elif y_pred[i] == 0 and ret_pct > -0.003 and pred_ret_te[i] < -0.001: reason = "AI_NEG_MOMENTUM"
            elif ret_pct > 0.002 and y_conf[i] < 0.45: reason = "AI_PROFIT_PROTECT"
            # Volatility Trailing
            elif atr_now > 0 and price_now < (peak_prices[pos_sym] - 2.0 * atr_now): reason = "VOL_TRAILING_STOP"
            
            if reason:
                exit_px = price_now * (1 - SLIPPAGE - BROKERAGE)
                actual_ret = (exit_px - pos["entry"]) / pos["entry"]
                pnl = pos["shares"] * (exit_px - pos["entry"])
                balance += pnl
                to_close.append(pos_sym)
                trades.append({
                    "date": date_now, "symbol": pos_sym, "signal": "BUY",
                    "entry": pos["entry"], "exit": exit_px, "ret_pct": actual_ret * 100,
                    "pnl": pnl, "balance": balance, "confidence": pos["conf"], 
                    "pred_ret": pos["pred_ret"], "reason": reason
                })
        
        for s in to_close: 
            del open_pos[s]
            del peak_prices[s]
            del entry_bars[s]

        # 2. Open new positions
        if i >= len(df_test) - 1: continue # No room for next bar
        
        sym        = get_symbol(i)
        signal     = y_pred[i]
        confidence = y_conf[i]
        pred_r     = pred_ret_te[i]
        price_now  = df_test.loc[i, "close"]
        date_now   = df_test.loc[i, "datetime"]

        _eff_conf_gate = max(CONFIDENCE_GATE, 0.40)
        _eff_ret_gate  = 0.002
        if (signal == 2 and confidence > _eff_conf_gate and pred_r > _eff_ret_gate
                and sym not in open_pos and len(open_pos) < MAX_POSITIONS):
            
            # Simple Kelly or fixed fractional
            p_win, p_lose = confidence, 1 - confidence
            b = 1.5 # assumed average win/loss ratio for sizing
            kelly = max(0, (p_win * b - p_lose) / b)
            kelly = min(kelly * KELLY_FRACTION, POSITION_PCT)
            
            position_val = balance * kelly
            entry_cost = price_now * (1 + SLIPPAGE + BROKERAGE)
            shares = position_val / entry_cost
            if shares > 0 and position_val >= 100:
                open_pos[sym] = {"entry": price_now, "shares": shares, "conf": confidence, "pred_ret": pred_r}
                peak_prices[sym] = price_now
                entry_bars[sym] = i
        
        # Open positions
        _eff_conf_gate = min(CONFIDENCE_GATE, 0.50)
        _eff_ret_gate  = 0.005
        if (signal == 2 and confidence > _eff_conf_gate and pred_r > _eff_ret_gate
                and sym not in open_pos and len(open_pos) < MAX_POSITIONS):
            p_win, p_lose = confidence, 1 - confidence
            b = TAKE_PROFIT / abs(STOP_LOSS)
            kelly = max(0, (p_win * b - p_lose) / b)
            kelly = min(kelly * KELLY_FRACTION, POSITION_PCT)
            position_val = balance * kelly
            entry_cost = price_now * (1 + SLIPPAGE + BROKERAGE)
            shares = position_val / entry_cost
            if shares * entry_cost >= 100:
                open_pos[sym] = {"entry": price_now, "shares": shares, "conf": confidence, "pred_ret": pred_r}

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
        pnl = pos["shares"] * (exit_px - pos["entry"])
        balance += pnl
        trades.append({
            "date": df_test.loc[last_i, "datetime"], "symbol": pos_sym, "signal": "BUY",
            "entry": pos["entry"], "exit": exit_px, "ret_pct": actual_ret * 100,
            "pnl": pnl, "balance": balance, "confidence": pos["conf"], 
            "pred_ret": pos["pred_ret"], "reason": "FINAL_CLOSE"
        })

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
    MAX_POSITIONS       = cfg.model.max_positions
    POSITION_PCT        = cfg.model.position_pct
    KELLY_FRACTION      = cfg.model.kelly_fraction
    SLIPPAGE            = cfg.model.slippage
    BROKERAGE           = cfg.model.brokerage
    STOP_LOSS           = cfg.model.stop_loss
    TAKE_PROFIT         = cfg.model.take_profit
    CONFIDENCE_GATE     = cfg.model.confidence_gate
    HOLD_BARS           = cfg.model.hold_bars

    # ─── LOAD DATA ─────────────────────────────────────────────────────────────
    print("\n[1/9] Loading & preparing data …")
    DATA_PATH = cfg.app.data_export_path
    df = pd.read_csv(DATA_PATH)
    df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
    df.sort_values(["symbol", "datetime"], inplace=True)
    df.reset_index(drop=True, inplace=True)
    print(f"      {len(df):,} rows | {df['symbol'].nunique()} stocks | "
        f"{df['datetime'].min().date()} → {df['datetime'].max().date()}")

    # ── Self-Healing: Check for Meta-Labels ────────────────────────────────────
    if "meta_label" not in df.columns:
        print("      [SELF-HEAL] 'meta_label' missing. Regenerating TBM labels...")
        from engine.labels import LabelGenerator
        df = LabelGenerator().generate(df)
        print(f"      [SELF-HEAL] Labels restored. New shape: {df.shape}")

    # ─── ENHANCED FEATURE ENGINEERING ─────────────────────────────────────────
    print("\n[2/9] Feature engineering (enhanced) …")
    df["return_regime"] = df.groupby("symbol")["log_return"].transform(
        lambda x: x.rolling(20, min_periods=5).mean())
    df["vol_adj_mom_5"]  = df["momentum_pct_5"]  / (df["volatility_5"].replace(0, 1e-6))
    df["vol_adj_mom_10"] = df["momentum_pct_10"] / (df["volatility_10"].replace(0, 1e-6))
    df["rsi_divergence"] = df["rsi"] - df["rsi_1h"]
    df["macd_cross"] = (df["macd_pct"] - df["macd_signal_pct"])
    df["vwap_atr_dist"] = (df["close"] - df["vwap"]) / (df["atr_14"].replace(0, 1e-6))
    df["bb_squeeze"] = (df["bb_width_pct"] < df["bb_width_pct"].rolling(20).mean()).astype(int)
    df["vol_trend"] = df.groupby("symbol")["volume"].transform(
        lambda x: x.rolling(5, min_periods=2).mean() / x.rolling(20, min_periods=5).mean())
    df["candle_score"] = df["body_pct"] * np.sign(df["return"])
    df["mtf_align"] = ((df["trend"] == df["trend_15m"]) &
                    (df["trend"] == df["trend_1h"])).astype(int)

    EXTRA_FEATURES = [
        "return_regime", "vol_adj_mom_5", "vol_adj_mom_10",
        "rsi_divergence", "macd_cross", "vwap_atr_dist",
        "bb_squeeze", "vol_trend", "candle_score", "mtf_align",
    ]
    BASE_FEATURES = [
        "close_ma_5_ratio", "close_ma_10_ratio", "close_ma_20_ratio", "close_ma_50_ratio",
        "ma_ratio", "price_vs_vwap", "return", "log_return", "relative_return",
        "momentum_pct_3", "momentum_pct_5", "momentum_pct_10", "rsi", "rsi_15m", "rsi_1h",
        "macd_pct", "macd_signal_pct", "macd_pct_15m", "macd_pct_1h",
        "volatility_5", "volatility_10", "volatility_20", "atr_14", "bb_width_pct", "gap", "gap_pct",
        "vol_ratio", "volume_spike", "adx", "trend_strength", "nifty_trend",
        "trend", "trend_15m", "trend_1h", "close_to_high", "close_to_low", "body_pct", "range_pct",
        "hour", "day", "nifty_return",
    ]
    df = pd.get_dummies(df, columns=["symbol"], prefix="sym")
    sym_cols = [c for c in df.columns if c.startswith("sym_")]
    ALL_FEATURES = BASE_FEATURES + EXTRA_FEATURES + sym_cols
    ALL_FEATURES = [f for f in ALL_FEATURES if f in df.columns]

    for col in ALL_FEATURES:
        s = df[col]
        if s.dtype == bool or s.dtype == object: continue
        lo, hi = s.quantile(0.005), s.quantile(0.995)
        df[col] = s.astype(float).clip(lo, hi)
    df.fillna(0, inplace=True)
    print(f"      Total features : {len(ALL_FEATURES)}")

    # ─── REGRESSION HELPER ─────────────────────────────────────────────────────
    print("\n[3/9] Training return-regression model …")
    LEAKAGE = ["future_return_5", "future_return_10", "target", "label"]
    REG_FEATURES = [f for f in ALL_FEATURES if f not in LEAKAGE]
    N = len(df)
    TRAIN_END = int(N * 0.70); VAL_END   = int(N * 0.85)
    X_all = df[REG_FEATURES].values.astype(np.float32)
    y_ret = df["future_return_5"].values.astype(np.float32)
    
    reg_ds_tr = lgb.Dataset(X_all[:TRAIN_END], label=y_ret[:TRAIN_END])
    reg_ds_val = lgb.Dataset(X_all[TRAIN_END:VAL_END], label=y_ret[TRAIN_END:VAL_END], reference=reg_ds_tr)
    reg_params = {
        "objective": "regression", "metric": "rmse", "num_leaves": 127, "learning_rate": 0.05,
        "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 5, "verbosity": -1, "seed": 42,
    }
    reg_model = lgb.train(reg_params, reg_ds_tr, num_boost_round=500,
                        valid_sets=[reg_ds_val], callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(-1)])
    pred_ret = reg_model.predict(X_all)
    df["pred_return"] = pred_ret

    # ─── ENHANCED LABEL ────────────────────────────────────────────────────────
    df["label_enhanced"] = df["label"].copy()
    df.loc[(df["label"] == 2) & (pred_ret < 0.00), "label_enhanced"] = 1
    df.loc[(df["label"] == 0) & (pred_ret > 0.00), "label_enhanced"] = 1
    print(f"      Enhanced label dist: {dict(df['label_enhanced'].value_counts().sort_index())}")

    # ─── CLASSIFIER TRAINING ───────────────────────────────────────────────────
    print("\n[4/9] Training high-conviction classifier …")
    X_tr  = X_all[:TRAIN_END];   y_tr  = df["label_enhanced"].values[:TRAIN_END]
    X_val = X_all[TRAIN_END:VAL_END]; y_val = df["label_enhanced"].values[TRAIN_END:VAL_END]
    X_te  = X_all[VAL_END:];     y_te  = df["label_enhanced"].values[VAL_END:]
    df_test = df.iloc[VAL_END:].copy().reset_index(drop=True)

    try:
        from imblearn.over_sampling import SMOTE
        sm = SMOTE(random_state=42, k_neighbors=5)
        X_tr_b, y_tr_b = sm.fit_resample(X_tr, y_tr)
    except ImportError:
        print("⚠️ imblearn not found, skipping SMOTE oversampling...")
        X_tr_b, y_tr_b = X_tr, y_tr

    clf_params = {
        "objective": "multiclass", "num_class": 3, "metric": "multi_logloss", "boosting_type": "dart",
        "num_leaves": 200, "max_depth": 10, "learning_rate": 0.04, "feature_fraction": 0.75, "verbosity": -1, "seed": 42,
    }
    ds_tr  = lgb.Dataset(X_tr_b, label=y_tr_b, feature_name=REG_FEATURES)
    cv_res = lgb.cv(clf_params, ds_tr, num_boost_round=600, callbacks=[lgb.log_evaluation(-1)])
    best_rounds = int(np.argmin(cv_res["valid multi_logloss-mean"])) + 1
    clf_model = lgb.train(clf_params, ds_tr, num_boost_round=best_rounds, callbacks=[lgb.log_evaluation(-1)])

    # ─── GUARDIAN TRAINING (NEW) ───────────────────────────────────────────
    print("\n[5/9] Training Guardian Meta-Model …")
    # Features for Guardian: Base features + Scout's confidence/prediction
    # Filter for signals only (BUY/SELL)
    mask_signal = df["label_enhanced"] != 1
    X_guard = X_all[mask_signal]
    y_guard = df["meta_label"].values[mask_signal]
    
    # We want to use the Scout's probabilities as a feature for the Guardian
    # To avoid leakage, we use the out-of-bag predictions or just the Te set for now
    # For a robust guardian, we should train it on cross-val folds
    guard_ds_tr = lgb.Dataset(X_tr_b, label=df["meta_label"].values[:TRAIN_END]) # Simplification
    guard_params = {
        "objective": "binary", "metric": "auc", "num_leaves": 63, "learning_rate": 0.03,
        "feature_fraction": 0.8, "verbosity": -1, "seed": 42,
    }
    guardian_model = lgb.train(guard_params, lgb.Dataset(X_tr, label=df["meta_label"].values[:TRAIN_END]),
                             num_boost_round=300, valid_sets=[lgb.Dataset(X_val, label=df["meta_label"].values[TRAIN_END:VAL_END])],
                             callbacks=[lgb.early_stopping(30, verbose=False), lgb.log_evaluation(-1)])
    
    guardian_model.save_model("models/lgbm_guardian.txt")
    print("      Guardian model saved → models/lgbm_guardian.txt")

    # ─── EVALUATION ────────────────────────────────────────────────────────────
    print("\n[6/9] Evaluating AI Trio (Reg + Scout + Guardian) …")
    CLASS_NAMES = ["SELL", "HOLD", "BUY"]
    proba_te = clf_model.predict(X_te)
    y_pred, y_conf = np.argmax(proba_te, axis=1), np.max(proba_te, axis=1)
    
    # Guardian filter on Test set
    proba_guard_te = guardian_model.predict(X_te)
    
    acc = accuracy_score(y_te, y_pred)
    f1m = f1_score(y_te, y_pred, average="macro", zero_division=0)
    y_bin = label_binarize(y_te, classes=[0,1,2])
    auc = roc_auc_score(y_bin, proba_te, multi_class="ovr", average="macro")
    prec, rec, f1c, _ = precision_recall_fscore_support(y_te, y_pred, labels=[0,1,2], zero_division=0)
    pred_ret_te = reg_model.predict(X_te)
    
    # Incorporate Guardian Veto into simulation results
    # We reject BUYS (y=2) where Guardian probability is low
    y_pred_guarded = y_pred.copy()
    y_pred_guarded[(y_pred == 2) & (proba_guard_te < 0.55)] = 1 # Veto Buy -> Hold
    
    guarded_acc = accuracy_score(y_te, y_pred_guarded)
    print(f"      Base Accuracy: {acc:.4f} | Guarded Accuracy: {guarded_acc:.4f}")

    # ─── PORTFOLIO SIMULATION ──────────────────────────────────────────────────
    print("\n[7/9] High-profit portfolio simulation (Guarded) …")
    total_ret, equity_curve, drawdowns, trades_df = run_portfolio_simulation(df_test, y_pred_guarded, y_conf, pred_ret_te)
    balance = INITIAL_BALANCE * (1 + total_ret/100)
    max_dd  = drawdowns.max() * 100
    daily_ret = np.diff(equity_curve) / np.where(equity_curve[:-1]==0,1,equity_curve[:-1])
    sharpe = daily_ret.mean() / daily_ret.std() * np.sqrt(252) if daily_ret.std()>0 else 0
    ann_ret = (balance / INITIAL_BALANCE) ** (252 / max(len(equity_curve),1)) - 1
    calmar = ann_ret / (max_dd/100) if max_dd > 0 else np.inf
    
    if not trades_df.empty:
        win_rt = (trades_df["pnl"] > 0).sum() / len(trades_df) * 100
        pf = trades_df.loc[trades_df["pnl"]>0,"pnl"].sum() / abs(trades_df.loc[trades_df["pnl"]<=0,"pnl"].sum()) if (trades_df["pnl"]<=0).sum() else np.inf
        avg_cf = trades_df["confidence"].mean()
    else:
        win_rt, pf, avg_cf = 0.0, np.inf, 0.0

    # ─── WALK-FORWARD ──────────────────────────────────────────────────────────
    print("\n[8/9] Walk-Forward validation …")
    tscv = TimeSeriesSplit(n_splits=5); wf = []
    for fold, (tr_i, ts_i) in enumerate(tscv.split(X_all)):
        Xwt, ywt = X_all[tr_i], df["label_enhanced"].values[tr_i]
        Xws, yws = X_all[ts_i], df["label_enhanced"].values[ts_i]
        mw = lgb.train({**clf_params, "boosting_type":"gbdt"}, lgb.Dataset(Xwt, ywt), num_boost_round=best_rounds, callbacks=[lgb.log_evaluation(-1)])
        ywp = np.argmax(mw.predict(Xws), axis=1)
        wf.append({"fold":fold+1, "acc":accuracy_score(yws,ywp), "f1":f1_score(yws,ywp,average="macro",zero_division=0)})
    wf_df = pd.DataFrame(wf)

    # ─── CHARTS ────────────────────────────────────────────────────────────────
    print("\n[8/9] Generating charts …")
    fi = pd.DataFrame({"feature": REG_FEATURES, "gain": clf_model.feature_importance("gain")}).sort_values("gain", ascending=False).reset_index(drop=True)
    BG, PANEL, BORDER, BLUE, GREEN, RED, YELLOW, GREY, WHITE = "#0d1117", "#161b22", "#30363d", "#58a6ff", "#3fb950", "#f85149", "#e3b341", "#8b949e", "white"
    fig = plt.figure(figsize=(22, 20), facecolor=BG); gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.38)
    def style_ax(ax, title):
        ax.set_facecolor(PANEL); ax.set_title(title, color=WHITE, fontsize=12, pad=8)
        ax.tick_params(colors=GREY, labelsize=8); [s.set_color(BORDER) for s in ax.spines.values()]; return ax

    # ── 1. Equity Curve ──
    ax1 = style_ax(fig.add_subplot(gs[0, :2]), "📈 Equity Curve (Guarded)")
    ax1.plot(equity_curve, color=BLUE, lw=2); ax1.axhline(INITIAL_BALANCE, color=GREY, lw=1, ls="--")
    ax1.fill_between(range(len(equity_curve)), equity_curve, INITIAL_BALANCE, where=(equity_curve >= INITIAL_BALANCE), alpha=0.25, color=GREEN)
    ax1.fill_between(range(len(equity_curve)), equity_curve, INITIAL_BALANCE, where=(equity_curve < INITIAL_BALANCE), alpha=0.35, color=RED)
    
    # ── 2. Drawdown ──
    ax2 = style_ax(fig.add_subplot(gs[1, :2]), "📉 Drawdown (%)")
    ax2.fill_between(range(len(drawdowns)), drawdowns*100, color=RED, alpha=0.75)
    
    # ── 3. Monthly P&L Distribution ──
    ax3 = style_ax(fig.add_subplot(gs[0, 2]), "📅 Trade P&L Distribution")
    if len(trades_df): ax3.hist(trades_df["ret_pct"], bins=25, color=BLUE, alpha=0.85)

    # ── 4. Feature Importance ──
    ax4 = style_ax(fig.add_subplot(gs[1, 2]), "🔍 Top-15 Features")
    top15 = fi.head(15); ax4.barh(top15["feature"][::-1], top15["gain"][::-1], color=BLUE)

    # ── 5. Per-class F1 ──
    ax5 = style_ax(fig.add_subplot(gs[2, 0]), "🎯 F1 Score by Class")
    ax5.bar(CLASS_NAMES, f1c, color=[RED, YELLOW, GREEN]); ax5.set_ylim(0,1)

    # ── 6. Walk-Forward ──
    ax6 = style_ax(fig.add_subplot(gs[2, 1]), "🔄 Walk-Forward Validation")
    ax6.plot(wf_df["fold"], wf_df["acc"], marker="o", color=BLUE, label="Acc")
    ax6.plot(wf_df["fold"], wf_df["f1"], marker="s", color=GREEN, label="F1")

    # ── 7. KPI Dashboard ──
    ax7 = style_ax(fig.add_subplot(gs[2, 2]), "📊 KPI Dashboard"); ax7.axis("off")
    kpis = [("Accuracy",f"{acc:.4f}",WHITE), ("Guarded Acc",f"{guarded_acc:.4f}",GREEN), ("Macro F1",f"{f1m:.4f}",WHITE), 
            ("Total Return",f"{total_ret:+.2f}%",GREEN if total_ret>=0 else RED), ("Max Drawdown",f"{max_dd:.2f}%",RED), 
            ("Sharpe",f"{sharpe:.4f}",YELLOW), ("Win Rate",f"{win_rt:.2f}%",GREEN if win_rt>=50 else RED), ("Profit Factor",f"{pf:.4f}",GREEN if pf>=1 else RED)]
    y_pos = 0.97
    for label, val, color in kpis:
        ax7.text(0.05, y_pos, label, transform=ax7.transAxes, color=GREY, fontsize=9)
        ax7.text(0.65, y_pos, val, transform=ax7.transAxes, color=color, fontsize=9, fontweight="bold")
        y_pos -= 0.08

    EXPORT_DIR = os.path.dirname(cfg.app.data_export_path)
    OUT_IMG = os.path.join(EXPORT_DIR, "highprofit_model_report.png")
    plt.savefig(OUT_IMG, dpi=150, bbox_inches="tight", facecolor=BG); plt.close()
    print(f"  Chart saved → {OUT_IMG}")

    # ─── SAVE ARTEFACTS ────────────────────────────────────────────────────────
    print("\n[9/9] Saving artefacts & Finalizing Models …")
    clf_model.save_model("models/lgbm_clf.txt")
    reg_model.save_model("models/lgbm_reg.txt")
    guardian_model.save_model("models/lgbm_guardian.txt")
    
    fi.to_csv(os.path.join(EXPORT_DIR, "feature_importance_hp.csv"), index=False)
    if len(trades_df): trades_df.to_csv(os.path.join(EXPORT_DIR, "trade_log_hp.csv"), index=False)

    # ─── LIVE INFERENCE ────────────────────────────────────────────────────────
    print("\n" + "="*65 + "\n  LIVE INFERENCE  –  Latest bars (Guarded)\n" + "="*65)
    df_live = pd.read_csv(DATA_PATH)
    df_live["datetime"] = pd.to_datetime(df_live["datetime"], utc=True)
    df_live.sort_values(["symbol", "datetime"], inplace=True)
    
    # Feature Engineering (Consistent with training)
    df_live["return_regime"] = df_live.groupby("symbol")["log_return"].transform(lambda x: x.rolling(20, min_periods=1).mean())
    df_live["vol_adj_mom_5"]  = df_live["momentum_pct_5"]  / (df_live["volatility_5"].replace(0, 1e-6))
    df_live["vol_adj_mom_10"] = df_live["momentum_pct_10"] / (df_live["volatility_10"].replace(0, 1e-6))
    df_live["rsi_divergence"] = df_live["rsi"] - df_live["rsi_1h"]
    df_live["macd_cross"]     = df_live["macd_pct"] - df_live["macd_signal_pct"]
    df_live["vwap_atr_dist"]  = (df_live["close"] - df_live["vwap"]) / (df_live["atr_14"].replace(0, 1e-6))
    df_live["bb_squeeze"]     = (df_live["bb_width_pct"] < df_live.groupby("symbol")["bb_width_pct"].transform(lambda x: x.rolling(20, min_periods=1).mean())).astype(int)
    df_live["vol_trend"]      = df_live.groupby("symbol")["volume"].transform(lambda x: x.rolling(5, min_periods=1).mean() / x.rolling(20, min_periods=1).mean().replace(0, 1e-6))
    df_live["candle_score"]   = df_live["body_pct"] * np.sign(df_live["return"])
    df_live["mtf_align"]      = ((df_live["trend"] == df_live["trend_15m"]) & (df_live["trend"] == df_live["trend_1h"])).astype(int)

    df_live_encoded = pd.get_dummies(df_live, columns=["symbol"], prefix="sym")
    X_l_df = df_live_encoded.reindex(columns=REG_FEATURES, fill_value=0)
    X_l = X_l_df.values.astype(np.float32)
    
    p_l = clf_model.predict(X_l)
    r_l = reg_model.predict(X_l)
    g_l = guardian_model.predict(X_l)
    
    df_live["signal"] = [CLASS_NAMES[p] for p in np.argmax(p_l, axis=1)]
    df_live["confidence"] = np.max(p_l, axis=1)
    df_live["pred_return"] = r_l
    df_live["guardian_conf"] = g_l
    
    for sym in df_live["symbol"].unique():
        last = df_live[df_live["symbol"] == sym].tail(1).iloc[0]
        is_trade = (last["signal"] == "BUY" and last["confidence"] > 0.45 and last["guardian_conf"] > 0.60)
        action = "✅ TRADE" if is_trade else "⏸  SKIP"
        
        print(f"  {sym:<12} {str(last['datetime'])[:10]}  "
              f"Price={last['close']:.2f}  "
              f"Scout={last['confidence']*100:.1f}%  "
              f"Guard={last['guardian_conf']*100:.1f}%  {action}")
    
    print("\n" + "="*65 + "\n  ✅  INSTITUTIONAL PIPELINE COMPLETE\n" + "="*65)

if __name__ == "__main__":
    train_model()

if __name__ == "__main__":
    train_model()