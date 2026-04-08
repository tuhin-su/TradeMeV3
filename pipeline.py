from data.collector import DataCollector
from config import config
from addepters.mq import MQ
from utils.logger import Logger
from data.export import Exporter
from model.tranning import train_model

logger = Logger("Pipeline")
mq = MQ('feed_back')
mq.send({"message": "Pripeline Started!"})
logger.info("Pipeline started")
DataCollector().run_backfill()
Exporter().export_data_sheet()
train_model()
logger.info("Pipeline finished")