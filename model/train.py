import lightgbm as lgb
from sklearn.model_selection import TimeSeriesSplit
import joblib

class Trainer:

    def train(self, X, y):
        model = lgb.LGBMClassifier(
            n_estimators=500,
            learning_rate=0.05,
            max_depth=6
        )

        model.fit(X, y)

        joblib.dump(model, "model.pkl")
        return model