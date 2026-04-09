import time
from datetime import datetime, timedelta
from data.collector import DataCollector
from config import config
from addepters.mq import MQ
from utils.logger import Logger
from data.export import Exporter
from model.tranning import train_model

logger = Logger("Pipeline")
mq = MQ('feed_back')

def wait_for_next_run(target_hour, target_minute):
    """Calculates seconds until the next run time and sleeps."""
    now = datetime.now()
    target_time = now.replace(hour=target_hour, minute=target_minute, second=0, microsecond=0)
    
    # If the target time has already passed today, schedule for tomorrow
    if now >= target_time:
        target_time += timedelta(days=1)
        
    wait_seconds = (target_time - now).total_seconds()
    
    logger.info(f"Next run scheduled at: {target_time.strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info(f"Sleeping for {wait_seconds / 3600:.2f} hours ({wait_seconds:.0f} seconds)...")
    
    time.sleep(wait_seconds)

def run_pipeline():
    """Executes the main pipeline tasks."""
    mq.send({"message": "Pipeline Started!"})
    logger.info("Pipeline execution started")
    try:
        DataCollector().run_backfill()
        Exporter().export_data_sheet()
        train_model()
        logger.info("Pipeline execution finished successfully")
    except Exception as e:
        logger.error(f"Pipeline execution failed: {e}")
        mq.send({"message": f"Pipeline Failed: {e}"})

if __name__ == "__main__":
    logger.info("Smart Sleep Pipeline Service initialized.")
    while True:
        wait_for_next_run(config.TARGET_HOUR, config.TARGET_MINUTE)
        run_pipeline()