import os
import json
import tarfile
import shutil
import joblib
import lightgbm as lgb
from datetime import datetime
from config import config
from model.engine import Engine

def export_model(version="v1.0"):
    """
    Packages the current LightGBM models into a binary (.pkg) bundle.
    This version is NOT human-readable.
    """
    print(f"🚀 Starting BINARY Model Export (version: {version}) ...")

    # 1. Define paths
    clf_path = "lgbm_highprofit_clf.txt"
    reg_path = "lgbm_highprofit_reg.txt"
    export_base_dir = "exports"
    export_name = f"trademe_model_{version.replace('.', '_')}"
    export_dir = os.path.join(export_base_dir, export_name)

    # 2. Check if models exist
    if not os.path.exists(clf_path) or not os.path.exists(reg_path):
        print(f"⚠️  Main models not found. Checking for 'new_' prefixed models...")
        clf_path = "new_lgbm_highprofit_clf.txt"
        reg_path = "new_lgbm_highprofit_reg.txt"
        if not os.path.exists(clf_path) or not os.path.exists(reg_path):
            print("❌ Error: No models found to export. Run training first.")
            return

    # 3. Initialize Engine to extract feature metadata
    try:
        engine = Engine(clf_path=clf_path, reg_path=reg_path)
        # We explicitly load boosters from the txt files to then serialize them into binary
        clf_booster = lgb.Booster(model_file=clf_path)
        reg_booster = lgb.Booster(model_file=reg_path)
    except Exception as e:
        print(f"❌ Error loading models: {e}")
        return

    # 4. Prepare export directory
    if os.path.exists(export_dir):
        shutil.rmtree(export_dir)
    os.makedirs(export_dir)

    # 5. Extract metadata
    metadata = {
        "model_name": "TradeMe High-Profit AI",
        "version": version,
        "exported_at": datetime.now().isoformat(),
        "architecture": "LightGBM (Classifier + Regressor Ensemble)",
        "features": {
            "base": engine.BASE_FEATURES,
            "extra": engine.EXTRA_FEATURES,
            "symbols": engine.known_symbols,
            "total_count": len(engine._feature_names)
        },
        "parameters": {
            "confidence_gate": config.CONFIDENCE_GATE,
            "pred_return_gate": config.PRED_RETURN_GATE,
            "stop_loss": config.STOP_LOSS,
            "take_profit": config.TAKE_PROFIT,
            "kelly_fraction": config.KELLY_FRACTION,
            "max_positions": config.MAX_POSITIONS,
            "hold_bars": config.HOLD_BARS
        }
    }

    # 6. Serialise to binary package (The "Not Readable" Part)
    pkg_filename = "trademe_model.pkg"
    pkg_path = os.path.join(export_dir, pkg_filename)
    package = {
        "clf": clf_booster,
        "reg": reg_booster,
        "metadata": metadata
    }
    
    print(f"📦 Serializing to binary package: {pkg_filename} ...")
    joblib.dump(package, pkg_path)

    # 7. Generate Modelfile (Ollama Style)
    modelfile_content = f"""# TradeMe Model File (BINARY)
# Exported: {metadata['exported_at']}

FROM ./{pkg_filename}

# Model Parameters
PARAMETER confidence_gate {metadata['parameters']['confidence_gate']}
PARAMETER pred_return_gate {metadata['parameters']['pred_return_gate']}
PARAMETER stop_loss {metadata['parameters']['stop_loss']}
PARAMETER take_profit {metadata['parameters']['take_profit']}
PARAMETER max_positions {metadata['parameters']['max_positions']}

# System Prompt / Instructions
SYSTEM \"\"\"
You are the TradeMe High-Profit Trading AI. 
Your role is to analyze market bars for {', '.join(metadata['features']['symbols'])} 
and generate high-conviction BUY/SELL/HOLD signals.
This binary package encapsulates {len(metadata['features']['base'])} base features 
and {len(metadata['features']['extra'])} engineered features.
\"\"\"
"""

    # 8. Write supporting files to export directory
    with open(os.path.join(export_dir, "Modelfile"), "w") as f:
        f.write(modelfile_content)

    # 9. Create a README
    readme_content = f"""# TradeMe Binary Model Export {version}

This package contains the trained LightGBM models and configuration in a binary format.
It is NOT human-readable to protect model architecture and parameters.

### Files
- `trademe_model.pkg`: Unified binary package (Boosters + Metadata)
- `Modelfile`: Ollama-style configuration summary.

### Integration
To use this model in another Python application:
```python
import joblib
from model.engine import Engine

# Option A: Using the Engine's new binary support
engine = Engine(package_path="path/to/trademe_model.pkg")

# Option B: Manual load
pkg = joblib.load("trademe_model.pkg")
clf = pkg['clf']
reg = pkg['reg']
meta = pkg['metadata']
```
"""
    with open(os.path.join(export_dir, "README.md"), "w") as f:
        f.write(readme_content)

    # 10. Create Compressed Bundle
    bundle_path = os.path.join(export_base_dir, f"{export_name}_binary.tar.gz")
    with tarfile.open(bundle_path, "w:gz") as tar:
        tar.add(export_dir, arcname=export_name)

    print(f"✅ Binary Export Complete!")
    print(f"📂 Directory: {export_dir}")
    print(f"📦 Bundle:    {bundle_path}")

if __name__ == "__main__":
    import sys
    ver = sys.argv[1] if len(sys.argv) > 1 else "v1.2-bin"
    export_model(ver)
