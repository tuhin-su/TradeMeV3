import os
import sys
import pandas as pd
import numpy as np
from unittest.mock import patch, MagicMock

# Ensure we can import from project root
sys.path.append(os.getcwd())

from engine.labels import LabelGenerator
from model.training import train_model
from model.engine import Engine, Signal
from model.portfolio_ai import PortfolioAI

def run_verification():
    print("🚀 Starting Guardian System Verification...")
    
    # 1. Test Label Generator (TBM)
    print("\n[1/4] Verifying TBM Labeling...")
    df_raw = pd.DataFrame({
        "symbol": ["TEST"] * 100,
        "close": [100 + i*0.1 for i in range(100)],
        "high":  [101 + i*0.1 for i in range(100)],
        "low":   [99 + i*0.1 for i in range(100)],
        "volume": [1000] * 100,
        "return": [0.001] * 100,
        "volatility_20": [0.01] * 100
    })
    gen = LabelGenerator()
    df_l = gen.generate(df_raw, horizon=5)
    print(f"✅ TBM Labels generated. Shape: {df_l.shape}")
    assert "label" in df_l.columns and "meta_label" in df_l.columns
    
    # 2. Test Multi-Model Engine loading
    print("\n[2/4] Verifying Engine Model Loading...")
    engine = Engine()
    # Mocking models if not present to test the logic
    engine.known_symbols = ["TEST"]
    engine._build_feature_list()
    
    if not engine.guardian_model:
        print("⚠️ Guardian model not on disk, mocking for veto test...")
        engine.guardian_model = MagicMock()
        engine.clf_model = MagicMock()
        engine.reg_model = MagicMock()
        engine.ready = True
        
    # 3. Test Guardian Veto Logic
    print("\n[3/4] Verifying Guardian Veto Logic...")
    sample_bar = df_raw.iloc[-1].to_dict()
    # Ensure datetime is string
    sample_bar["datetime"] = "2024-01-01T12:00:00Z"
    
    # Pre-populate buffer to avoid "Insufficient Data" check
    sym = "TEST"
    engine._df_buffers[sym] = df_raw.head(10)
    
    # CASE A: Strong Signal but Low Guardian Confidence (VETO)
    engine.clf_model.predict = MagicMock(return_value=np.array([[0.05, 0.05, 0.90]])) # BUY
    engine.reg_model.predict = MagicMock(return_value=np.array([0.02]))
    engine.guardian_model.predict = MagicMock(return_value=np.array([0.40])) # 40% < 60%
    
    sig = engine.push(sample_bar)
    print(f"   Signal: {sig.action} | Executable: {sig.executable} | Guard: {sig.guardian_conf:.2f}")
    assert sig.action == "BUY", f"Expected BUY signal, got {sig.action}"
    assert sig.executable == False
    assert "Guardian Veto" in sig.reason
    
    # CASE B: Strong Signal + High Guardian Confidence (PASS)
    engine.guardian_model.predict = MagicMock(return_value=np.array([0.75])) # 75% > 60%
    sig = engine.push(sample_bar)
    print(f"   Signal: {sig.action} | Executable: {sig.executable} | Guard: {sig.guardian_conf:.2f}")
    assert sig.executable == True
    
    # 4. Test Portfolio Decision
    print("\n[4/4] Verifying Portfolio AI Integration...")
    pai = PortfolioAI()
    signals = {"TEST": sig}
    bars = {"TEST": sample_bar}
    decision = pai.decide(signals, bars, {}, {}, 100000, 100000)
    print(f"✅ Decision reasoning summary generated:\n{decision.reasoning}")
    assert "GS=" in decision.reasoning
    
    print("\n✨ ALL TESTS PASSED! Guardian System is structurally sound.")

if __name__ == "__main__":
    import traceback
    try:
        run_verification()
    except Exception as e:
        print(f"❌ Verification Failed: {e}")
        traceback.print_exc()
        sys.exit(1)
