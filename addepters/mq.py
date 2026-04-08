import json
import threading
import queue
import time
import pika

from config import config
from utils.logger import Logger


class MQ:

    _queue = queue.Queue()
    _worker_started = False
    _logger = Logger("MessageBroker")  # ✅ class-level logger

    def __init__(self, producer: str = None):
        self.producer = producer

        if not MQ._worker_started:
            MQ._start_sender_worker()

    # -------------------------------------------------
    # 🔌 CONNECTION
    # -------------------------------------------------
    @staticmethod
    def _connect():
        MQ._logger.info("Connecting to RabbitMQ...")

        credentials = pika.PlainCredentials(
            config.RABBITMQ_USER,
            config.RABBITMQ_PASS
        )

        parameters = pika.ConnectionParameters(
            host=config.RABBITMQ_HOST,
            port=config.RABBITMQ_PORT,
            credentials=credentials,
            heartbeat=600,
            blocked_connection_timeout=300
        )

        connection = pika.BlockingConnection(parameters)
        channel = connection.channel()

        MQ._logger.success("Connected to RabbitMQ")

        return connection, channel

    # -------------------------------------------------
    # 🚀 SENDER WORKER
    # -------------------------------------------------
    @classmethod
    def _start_sender_worker(cls):

        def worker():
            connection = None
            channel = None

            cls._logger.info("Sender worker started")

            while True:
                try:
                    if connection is None or connection.is_closed:
                        connection, channel = cls._connect()

                    queue_name, message = cls._queue.get()

                    channel.queue_declare(queue=queue_name, durable=True)

                    channel.basic_publish(
                        exchange='',
                        routing_key=queue_name,
                        body=json.dumps(message),
                        properties=pika.BasicProperties(
                            delivery_mode=2
                        )
                    )

                    cls._logger.success(f"Sent → {queue_name}: {message}")

                    cls._queue.task_done()

                except Exception as e:
                    cls._logger.error(f"Send error: {e}")

                    try:
                        if connection:
                            connection.close()
                    except:
                        pass

                    connection = None
                    channel = None
                    time.sleep(2)

        t = threading.Thread(target=worker, daemon=True)
        t.start()
        cls._worker_started = True

    # -------------------------------------------------
    # 📤 SEND
    # -------------------------------------------------
    def send(self, data: dict):
        MQ._logger.info(f"Queueing message → {self.producer}")
        MQ._queue.put((self.producer, data))

    # -------------------------------------------------
    # 📥 WORKER (CONSUMER)
    # -------------------------------------------------
    def worker(self, callback, queue_name=None):

        qname = queue_name or self.producer

        def consume():
            connection = None
            channel = None

            MQ._logger.info(f"Consumer starting → {qname}")

            while True:
                try:
                    if connection is None or connection.is_closed:
                        connection, channel = self._connect()

                        channel.queue_declare(queue=qname, durable=True)

                        def on_message(ch, method, properties, body):
                            try:
                                data = json.loads(body)

                                MQ._logger.info(f"Received → {qname}: {data}")

                                callback(data)

                                ch.basic_ack(delivery_tag=method.delivery_tag)

                                MQ._logger.success(f"Processed → {qname}")

                            except Exception as e:
                                MQ._logger.error(f"Worker error: {e}")
                                ch.basic_nack(delivery_tag=method.delivery_tag)

                        channel.basic_qos(prefetch_count=1)
                        channel.basic_consume(
                            queue=qname,
                            on_message_callback=on_message
                        )

                        MQ._logger.success(f"Listening on {qname}")
                        channel.start_consuming()

                except Exception as e:
                    MQ._logger.error(f"Consumer error: {e}")

                    try:
                        if connection:
                            connection.close()
                    except:
                        pass

                    connection = None
                    channel = None
                    time.sleep(2)

        t = threading.Thread(target=consume, daemon=True)
        t.start()