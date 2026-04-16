"""
adapters/mq.py
==============
Production RabbitMQ adapter with:
  • Topic-based exchange routing (not raw queues)
  • Auto-reconnect with exponential backoff
  • Dead-letter queue (DLQ) for failed messages
  • Separate producer and consumer threads
  • Thread-safe, non-blocking send via internal queue
"""

from __future__ import annotations

import json
import threading
import queue
import time
from typing import Callable, Optional

import pika
import pika.exceptions

from config import cfg
from utils.logger import Logger

_log = Logger("MQ")

# ── Queue / routing constants (from config) ───────────────────────────────────
EXCHANGE       = cfg.mq.exchange
Q_SIGNALS      = cfg.mq.Q_SIGNALS
Q_TRADES       = cfg.mq.Q_TRADES
Q_PIPELINE     = cfg.mq.Q_PIPELINE
Q_ALERTS       = cfg.mq.Q_ALERTS
Q_ERRORS       = cfg.mq.Q_ERRORS

ALL_QUEUES = [Q_SIGNALS, Q_TRADES, Q_PIPELINE, Q_ALERTS, Q_ERRORS]

# Routing key map: queue_name → routing key
ROUTING_KEYS = {
    Q_SIGNALS:  "signal.#",
    Q_TRADES:   "trade.#",
    Q_PIPELINE: "pipeline.#",
    Q_ALERTS:   "alert.#",
    Q_ERRORS:   "error.#",
}


def _build_params() -> pika.ConnectionParameters:
    return pika.ConnectionParameters(
        host=cfg.mq.host,
        port=cfg.mq.port,
        credentials=pika.PlainCredentials(cfg.mq.user, cfg.mq.password),
        heartbeat=600,
        blocked_connection_timeout=300,
        connection_attempts=3,
        retry_delay=2,
    )


def _connect() -> tuple[pika.BlockingConnection, pika.channel.Channel]:
    """Open a connection and declare the exchange + all queues."""
    conn    = pika.BlockingConnection(_build_params())
    channel = conn.channel()

    # Durable topic exchange
    channel.exchange_declare(
        exchange=EXCHANGE,
        exchange_type="topic",
        durable=True,
    )

    # Declare each queue and bind it to the exchange
    for q_name in ALL_QUEUES:
        # Dead-letter exchange args
        dlx_name = f"{EXCHANGE}.dlx"
        channel.exchange_declare(exchange=dlx_name, exchange_type="fanout", durable=True)
        channel.queue_declare(queue=f"{q_name}.dlq", durable=True)
        channel.queue_bind(queue=f"{q_name}.dlq", exchange=dlx_name)

        channel.queue_declare(
            queue=q_name,
            durable=True,
            arguments={
                "x-dead-letter-exchange": dlx_name,
                "x-message-ttl": 86_400_000,  # 24 h
            },
        )
        channel.queue_bind(
            queue=q_name,
            exchange=EXCHANGE,
            routing_key=ROUTING_KEYS[q_name],
        )

    return conn, channel


# ═══════════════════════════════════════════════════════════════════════════════
#  MQProducer  — fire-and-forget, thread-safe
# ═══════════════════════════════════════════════════════════════════════════════

class MQProducer:
    """
    Non-blocking producer.  Call .send(routing_key, payload) from any thread.
    A background worker owns the AMQP connection and drains the internal queue.

    Routing keys (use these constants):
        "signal.new"     → Q_SIGNALS
        "trade.filled"   → Q_TRADES
        "trade.rejected" → Q_TRADES
        "pipeline.start" → Q_PIPELINE
        "alert.telegram" → Q_ALERTS
        "error.critical" → Q_ERRORS
    """

    _instance:        Optional["MQProducer"] = None
    _instance_lock    = threading.Lock()

    def __new__(cls) -> "MQProducer":
        with cls._instance_lock:
            if cls._instance is None:
                obj = super().__new__(cls)
                obj._init()
                cls._instance = obj
            return cls._instance

    def _init(self):
        self._q:      queue.Queue = queue.Queue(maxsize=10_000)
        self._thread: threading.Thread = threading.Thread(
            target=self._worker, daemon=True, name="mq-producer"
        )
        self._thread.start()

    def send(self, routing_key: str, payload: dict) -> None:
        """Enqueue a message (non-blocking, never raises)."""
        try:
            self._q.put_nowait((routing_key, payload))
        except queue.Full:
            _log.warning(f"MQ send queue full — dropping message: {routing_key}")

    def _worker(self):
        conn    = None
        channel = None
        backoff = 1

        while True:
            try:
                if conn is None or conn.is_closed:
                    conn, channel = _connect()
                    if cfg.mq.publisher_confirms:
                        channel.confirm_delivery()
                    backoff = 1
                    _log.success(f"MQ producer connected {'(confirms: ON)' if cfg.mq.publisher_confirms else ''}")

                routing_key, payload = self._q.get(timeout=5)
                channel.basic_publish(
                    exchange=EXCHANGE,
                    routing_key=routing_key,
                    body=json.dumps(payload, default=str),
                    properties=pika.BasicProperties(
                        delivery_mode=2,          # persistent
                        content_type="application/json",
                    ),
                    mandatory=True
                )
                self._q.task_done()

            except queue.Empty:
                # Heartbeat keepalive
                try:
                    conn.process_data_events()
                except Exception:
                    conn = None

            except (pika.exceptions.AMQPConnectionError,
                    pika.exceptions.AMQPChannelError,
                    pika.exceptions.StreamLostError,
                    ConnectionResetError,
                    OSError) as exc:
                _log.error(f"MQ producer connection lost: {exc} — retry in {backoff}s")
                conn = None
                time.sleep(min(backoff, 60))
                backoff = min(backoff * 2, 60)

            except Exception as exc:
                _log.error(f"MQ producer unexpected error: {exc}")
                time.sleep(1)


# ═══════════════════════════════════════════════════════════════════════════════
#  MQConsumer  — blocking consumer in a daemon thread
# ═══════════════════════════════════════════════════════════════════════════════

class MQConsumer:
    """
    Starts a daemon thread that consumes from `queue_name` and calls `callback`
    for each message.  Auto-reconnects with exponential backoff on failures.

    Parameters
    ----------
    queue_name : str
        One of the Q_* constants.
    callback : Callable[[dict], None]
        Called with the decoded message payload.  Must not raise — exceptions
        are caught and the message is nacked (sent to DLQ).
    prefetch : int
        Number of unacked messages the broker will send at once.
    """

    def __init__(
        self,
        queue_name: str,
        callback:   Callable[[dict], None],
        prefetch:   int = 1,
    ):
        self.queue_name = queue_name
        self.callback   = callback
        self.prefetch   = prefetch
        self._thread    = threading.Thread(
            target=self._run, daemon=True, name=f"mq-consumer-{queue_name}"
        )
        self._thread.start()
        _log.info(f"MQ consumer started → {queue_name}")

    def _run(self):
        backoff = 1
        while True:
            conn    = None
            channel = None
            try:
                conn, channel = _connect()
                channel.basic_qos(prefetch_count=self.prefetch)

                def on_message(ch, method, _properties, body):
                    try:
                        data = json.loads(body)
                        self.callback(data)
                        ch.basic_ack(delivery_tag=method.delivery_tag)
                    except Exception as exc:
                        _log.error(f"Consumer callback error: {exc}")
                        ch.basic_nack(delivery_tag=method.delivery_tag, requeue=False)

                channel.basic_consume(queue=self.queue_name, on_message_callback=on_message)
                backoff = 1
                _log.success(f"MQ consumer listening → {self.queue_name}")
                channel.start_consuming()

            except (pika.exceptions.AMQPConnectionError,
                    pika.exceptions.StreamLostError,
                    ConnectionResetError,
                    OSError) as exc:
                _log.error(f"MQ consumer lost: {exc} — retry in {backoff}s")
                time.sleep(min(backoff, 60))
                backoff = min(backoff * 2, 60)

            except Exception as exc:
                _log.error(f"MQ consumer error: {exc}")
                time.sleep(2)

            finally:
                try:
                    if conn and not conn.is_closed:
                        conn.close()
                except Exception:
                    pass


# ── Convenience singleton producer ────────────────────────────────────────────
_producer: Optional[MQProducer] = None
_producer_lock = threading.Lock()


def get_producer() -> MQProducer:
    """Return the global singleton MQProducer (lazy-init)."""
    global _producer
    if _producer is None:
        with _producer_lock:
            if _producer is None:
                _producer = MQProducer()
    return _producer


def publish(routing_key: str, payload: dict) -> None:
    """One-liner publish helper."""
    get_producer().send(routing_key, payload)
