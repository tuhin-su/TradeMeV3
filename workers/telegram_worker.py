"""
workers/telegram_worker.py
==========================
MQ Consumer service that routes system alerts to Telegram.
Listens for messages on Q_ALERTS (trademe.alerts).
"""

import time
from adapters.mq import MQConsumer, Q_ALERTS
from adapters.telegram import get_telegram
from utils.logger import Logger

_log = Logger("TelegramWorker")

def handle_alert(payload: dict):
    """Callback for MQ alerts."""
    msg = payload.get("message")
    if not msg:
        # Fallback to stringifying the whole payload if no 'message' key
        msg = str(payload)

    _log.info(f"Routing alert to Telegram: {msg[:50]}...")
    get_telegram().send_message(f"🔔 *SYSTEM ALERT*\n\n{msg}")

def main():
    _log.success("Telegram Worker starting ...")
    
    # Initialize consumer on the alerts queue
    consumer = MQConsumer(
        queue_name=Q_ALERTS,
        callback=handle_alert
    )

    # Keep alive (consumer runs in a daemon thread)
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        _log.warning("Telegram Worker shutting down.")

if __name__ == "__main__":
    main()
