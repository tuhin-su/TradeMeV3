from data.collector import DataCollector
from config import config
from addepters.mq import MQ
from utils.logger import Logger
from data.export import Exporter

logger = Logger("Pipeline")
mq = MQ('feed_back')
mq.send({"message": "Pripeline Started!"})
DataCollector().run_backfill()
Exporter().export_data_sheet()

logger.info("Pipeline started")



logger.info("Pipeline finished")