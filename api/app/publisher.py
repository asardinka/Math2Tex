from threading import Event
from time import monotonic

from confluent_kafka import KafkaError, KafkaException, Message, Producer


class KafkaPublishError(RuntimeError):
    pass


class KafkaPublisher:
    def __init__(self, bootstrap_servers: str) -> None:
        self.producer = Producer({
            "bootstrap.servers": bootstrap_servers,
            "client.id": "math2tex-api",
            "enable.idempotence": True,
            "acks": "all",
            "linger.ms": 0,
            "message.timeout.ms": 5_000,
        })

    def publish(self, request_id: str, event_json: str) -> None:
        delivered = Event()
        failure: KafkaError | None = None

        def on_delivery(error: KafkaError | None, _message: Message) -> None:
            nonlocal failure
            failure = error
            delivered.set()

        try:
            self.producer.produce(
                "math2tex.requests", key=request_id, value=event_json, on_delivery=on_delivery
            )
        except (BufferError, KafkaException) as error:
            raise KafkaPublishError(str(error)) from error

        deadline = monotonic() + 6
        while not delivered.is_set():
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise KafkaPublishError("Timed out waiting for Kafka delivery report")
            self.producer.poll(min(remaining, 0.05))

        if failure is not None:
            raise KafkaPublishError(str(failure))

    def close(self) -> None:
        self.producer.flush(2)
