import joblib
import numpy as np

class Infer:

    def __init__(self):
        self.model = joblib.load("model.pkl")

    def predict(self, X):
        probs = self.model.predict_proba(X)[-1]
        conf = np.max(probs)
        pred = np.argmax(probs)

        if conf < 0.65 or pred == 1:
            return None

        return 1 if pred == 2 else -1