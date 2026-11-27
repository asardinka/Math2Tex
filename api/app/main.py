import logging
import os
from asyncio import sleep
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock
from time import perf_counter
from uuid import UUID, uuid4

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.routing import APIRoute
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Gauge, Histogram, generate_latest
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field
from starlette.middleware.base import RequestResponseEndpoint

from .backends import StubBackend, Translation, TranslationBackend
from .features import extract_text_features
from .publisher import KafkaPublisher, KafkaPublishError
from .refined import InferenceUnavailable, RefinedBackend
from .storage import QueuedRequest, RequestJournal, RequestResult


logger = logging.getLogger(__name__)
DRIFT_WINDOW_SIZE = 200
TRANSLATION_WAIT_SECONDS = 20


class TranslateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    text: str = Field(min_length=1, max_length=16_384)


class AcceptedRequest(BaseModel):
    request_id: UUID


class TranslationEvent(TranslateRequest):
    request_id: UUID
    received_at: AwareDatetime


def create_app() -> FastAPI:
    journal = RequestJournal(Path(os.getenv("DATABASE_PATH", "data/math2tex.sqlite3")))
    backend_name = os.getenv("MODEL_BACKEND", "stub")
    backend: TranslationBackend
    if backend_name == "stub":
        backend = StubBackend()
    elif backend_name == "refined-v2":
        backend = RefinedBackend(os.getenv("LLAMA_URL", "http://127.0.0.1:8080"))
    else:
        raise ValueError(f"Unsupported MODEL_BACKEND: {backend_name!r}")
    broker = os.getenv("KAFKA_BOOTSTRAP_SERVERS")
    publisher = KafkaPublisher(broker) if broker else None
    drift_reference = os.getenv("DRIFT_REFERENCE_PATH")
    drift_lock = Lock()
    registry = CollectorRegistry()
    http_requests = Counter(
        "math2tex_http_requests_total", "HTTP requests by route and response status.",
        ("route", "status_code"), registry=registry,
    )
    http_duration = Histogram(
        "math2tex_http_request_duration_seconds", "HTTP request duration in seconds.",
        ("route",), registry=registry,
    )
    inference_duration = Histogram(
        "math2tex_inference_duration_seconds", "Translation backend call duration in seconds.",
        ("backend_version",), registry=registry,
    ).labels(backend.version)
    drift_window_size = Gauge(
        "math2tex_drift_window_size", "Observations in the most recent drift check.",
        registry=registry,
    )
    drift_topic_status = Gauge(
        "math2tex_drift_topic_status", "Topic drift status: -1 awaiting data, 0 stable, 1 drifted.",
        registry=registry,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        journal.initialize()
        window_size, topic_status = journal.load_drift_state()
        drift_window_size.set(window_size)
        drift_topic_status.set(topic_status)
        try:
            yield
        finally:
            if publisher is not None:
                publisher.close()

    app = FastAPI(title="Math2Tex API", lifespan=lifespan)

    @app.middleware("http")
    async def observe_request(request: Request, call_next: RequestResponseEndpoint) -> Response:
        started_at = perf_counter()
        status_code = 500
        try:
            response = await call_next(request)
            status_code = response.status_code
            return response
        finally:
            route = request.scope.get("route")
            if isinstance(route, APIRoute) and route.path not in ("/healthz", "/metrics"):
                http_requests.labels(route.path, str(status_code)).inc()
                http_duration.labels(route.path).observe(perf_counter() - started_at)

    @app.get("/metrics", include_in_schema=False)
    def metrics() -> Response:
        return Response(generate_latest(registry), media_type=CONTENT_TYPE_LATEST)

    @app.get("/healthz")
    def health() -> dict[str, str]:
        if isinstance(backend, RefinedBackend):
            try:
                backend.check_health()
            except InferenceUnavailable as error:
                raise HTTPException(status_code=503, detail="Translation backend is unavailable") from error
        return {"status": "ok", "backend_version": backend.version}

    def process_translation(text: str, request_id: UUID, received_at: datetime) -> RequestResult:
        started_at = perf_counter()
        try:
            result = backend.translate(text)
        except InferenceUnavailable as error:
            logger.warning("Model call failed for %s: %s", request_id, error)
            raise HTTPException(status_code=503, detail="Translation backend is unavailable") from error
        finally:
            elapsed = perf_counter() - started_at
            inference_duration.observe(elapsed)
        return RequestResult(
            request_id=request_id,
            received_at=received_at,
            backend_version=backend.version,
            inference_ms=elapsed * 1_000,
            result=result,
        )

    @app.post("/translate", status_code=202)
    def submit_translation(payload: TranslateRequest) -> AcceptedRequest:
        event = TranslationEvent(request_id=uuid4(), text=payload.text, received_at=datetime.now(UTC))
        features = extract_text_features(event.text)
        if publisher is None:
            result = process_translation(event.text, event.request_id, event.received_at)
            journal.record(result, features=features)
        else:
            try:
                publisher.publish(str(event.request_id), event.model_dump_json())
            except KafkaPublishError as error:
                logger.warning("Kafka publication failed for %s: %s", event.request_id, error)
                raise HTTPException(status_code=503, detail="Kafka did not confirm delivery") from error
            journal.mark_queued(event.request_id, event.received_at, features)
        return AcceptedRequest(request_id=event.request_id)

    @app.post("/v1/translate", responses={202: {"model": AcceptedRequest}})
    async def translate_and_wait(payload: TranslateRequest, response: Response) -> Translation | AcceptedRequest:
        accepted = await run_in_threadpool(submit_translation, payload)
        deadline = perf_counter() + TRANSLATION_WAIT_SECONDS
        while True:
            completed = await run_in_threadpool(journal.get, accepted.request_id)
            if completed is not None:
                return completed.result
            remaining = deadline - perf_counter()
            if remaining <= 0:
                response.status_code = 202
                return accepted
            await sleep(min(0.25, remaining))

    @app.post("/internal/translate")
    def translate_event(event: TranslationEvent) -> RequestResult:
        existing = journal.get(event.request_id)
        if existing is not None:
            return existing
        result = process_translation(event.text, event.request_id, event.received_at.astimezone(UTC))
        return journal.record(result)

    @app.get("/requests/{request_id}")
    def get_request(request_id: UUID) -> RequestResult | QueuedRequest:
        result = journal.status(request_id)
        if result is None:
            raise HTTPException(status_code=404, detail="Request not found")
        return result

    @app.post("/internal/drift/run")
    def run_drift() -> dict:
        if drift_reference is None or not Path(drift_reference).is_file():
            raise HTTPException(status_code=503, detail="Drift reference file is unavailable")

        with drift_lock:
            current = journal.recent_features(DRIFT_WINDOW_SIZE)
            window_size = len(current)
            if window_size < DRIFT_WINDOW_SIZE:
                topic_status = -1
                response = {
                    "status": "insufficient_data",
                    "current_size": window_size,
                    "required_size": DRIFT_WINDOW_SIZE,
                }
            else:
                from .drift import load_features, write_report

                reference = load_features(Path(drift_reference))
                output = journal.path.parent / "evidently" / "latest.html"
                summary = write_report(reference, current, output)
                topic_status = int(summary["topic_drift"])
                response = {"status": "completed", "report_path": str(output), **summary}

            journal.save_drift_state(window_size, topic_status)
            drift_window_size.set(window_size)
            drift_topic_status.set(topic_status)
            return response

    return app


app = create_app()
