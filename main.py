from data.collector import DataCollector
from engine.dataset import build_dataset
from model.train import Trainer
from model.infer import Infer

collector = DataCollector()
df = collector.fetch()

X, y, df = build_dataset(df)

trainer = Trainer()
model = trainer.train(X, y)

infer = Infer()

for i in range(len(df)):
    signal = infer.predict(X.iloc[:i+1])