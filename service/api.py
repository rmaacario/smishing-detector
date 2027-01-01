import asyncio
import hashlib
import hmac
import logging
import os
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import FileResponse
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field

log = logging.getLogger("smishing")


@dataclass
class Settings:
    shadow: bool = os.getenv("SHADOW_MODE", "false").lower() == "true"
    timeout: float = float(os.getenv("SCORE_TIMEOUT_SECONDS", "0.5"))
    store_timeout: float = float(os.getenv("STORE_TIMEOUT_SECONDS", "0.5"))
    max_pending: int = int(os.getenv("MAX_PENDING", "32"))
    hash_key: str = os.getenv("HASH_KEY", "local-only")


class Message(BaseModel):
    text: str = Field(min_length=1, max_length=1600)


class Decision(BaseModel):
    id: uuid.UUID
    action: str
    decision: str
    risk: float | None
    reason: str
    masked_text: str | None
    shadow: bool
    stored: bool
    model_version: str
    latency_ms: float


def create_app(load_scorer, store, settings=None):
    settings = settings or Settings()
    registry = CollectorRegistry()
    decisions = Counter("smishing_decisions", "Decisions by type and reason", ["decision", "reason"], registry=registry)
    store_failures = Counter("smishing_store_failures", "Decisions that were not stored", registry=registry)
    rejected = Counter("smishing_rejected", "Requests refused at capacity", registry=registry)
    latency = Histogram("smishing_latency_seconds", "Time to decide", registry=registry,
                        buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1))

    async def purge_expired():
        while True:
            try:
                await store.purge()
            except Exception:
                log.exception("could not purge the review queue")
            await asyncio.sleep(3600)

    @asynccontextmanager
    async def lifespan(app):
        app.state.pending = 0
        app.state.executor = ThreadPoolExecutor(1)
        app.state.scorer = await asyncio.get_running_loop().run_in_executor(app.state.executor, load_scorer)
        await store.open()
        purge = asyncio.create_task(purge_expired())
        yield
        purge.cancel()
        app.state.executor.shutdown(wait=False, cancel_futures=True)
        await store.close()

    app = FastAPI(title="Smishing detector", lifespan=lifespan)

    def release(_):
        app.state.pending -= 1

    async def score(text):
        app.state.pending += 1
        future = asyncio.get_running_loop().run_in_executor(app.state.executor, app.state.scorer, text)
        future.add_done_callback(release)
        return await asyncio.wait_for(asyncio.shield(future), settings.timeout)

    @app.post("/v1/messages", response_model=Decision)
    async def classify(message: Message):
        if app.state.pending >= settings.max_pending:
            rejected.inc()
            raise HTTPException(503, "at capacity", headers={"Retry-After": "1"})
        started = time.perf_counter()
        masked, risk, reason = None, None, "score"
        try:
            masked, risk = await score(message.text)
            decision = app.state.scorer.decide(risk)
        except TimeoutError:
            decision, reason = "deliver", "timeout"
        except Exception as error:
            log.error("scoring failed: %s", type(error).__name__)
            decision, reason = "deliver", "model_error"
        elapsed = time.perf_counter() - started
        latency.observe(elapsed)
        decisions.labels(decision, reason).inc()

        record = {
            "id": uuid.uuid4(),
            "text_hmac": hmac.new(settings.hash_key.encode(), message.text.encode(), hashlib.sha256).hexdigest(),
            "risk": risk,
            "decision": decision,
            "action": "deliver" if settings.shadow or decision == "review" else decision,
            "reason": reason,
            "model_version": app.state.scorer.version,
            "latency_ms": round(1000 * elapsed, 2),
        }
        stored = True
        try:
            await asyncio.wait_for(store.save(record, masked), settings.store_timeout)
        except Exception as error:
            log.error("decision not stored: %s", type(error).__name__)
            store_failures.inc()
            stored = False
        return Decision(**record, masked_text=masked, shadow=settings.shadow, stored=stored)

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.get("/ready")
    async def ready():
        try:
            await asyncio.wait_for(store.ping(), 1)
        except Exception:
            raise HTTPException(503, "database unavailable")
        return {"status": "ready", "model_version": app.state.scorer.version, "shadow": settings.shadow}

    @app.get("/metrics")
    async def metrics():
        return Response(generate_latest(registry), media_type=CONTENT_TYPE_LATEST)

    @app.get("/", include_in_schema=False)
    async def page():
        return FileResponse(Path(__file__).with_name("index.html"))

    return app
