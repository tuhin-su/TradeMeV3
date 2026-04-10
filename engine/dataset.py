from engine.features import build_features
from engine.labels import create_labels

def build_dataset(df):
    df = build_features(df)
    df = create_labels(df)

    df = df.dropna()

    features = ["ema_50", "rsi", "atr_pct", "return"]

    X = df[features]
    y = df["target"] + 1  # convert to 0,1,2

    return X, y, df