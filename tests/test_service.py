import time

import pytest
from fastapi.testclient import TestClient

from service.api import Settings, create_app


class FakeStore:
    def __init__(self, broken=False):
        self.broken, self.saved = broken, []

    async def open(self): pass
    async def close(self): pass
    async def purge(self): pass

    async def ping(self):
        if self.broken:
            raise ConnectionError

    async def save(self, record, masked):
        if self.broken:
            raise ConnectionError
        self.saved.append((record, masked))


class FakeScorer:
    version = "test"

    def __call__(self, text):
        if text == "slow":
            time.sleep(0.3)
        if text == "crash":
            raise RuntimeError(text)
        return f"masked {len(text)}", {"scam": 0.95, "unsure": 0.5}.get(text, 0.01)

    def decide(self, risk):
        return "block" if risk > 0.9 else "review" if risk > 0.3 else "deliver"


def client(store=None, **settings):
    options = {"shadow": False, "timeout": 0.1, "store_timeout": 0.1, "max_pending": 4, "hash_key": "k", **settings}
    return TestClient(create_app(FakeScorer, store or FakeStore(), Settings(**options)))


@pytest.mark.parametrize("text, decision, action", [
    ("scam", "block", "block"), ("unsure", "review", "deliver"), ("hello", "deliver", "deliver"),
])
def test_decisions(text, decision, action):
    with client() as c:
        body = c.post("/v1/messages", json={"text": text}).json()
    assert (body["decision"], body["action"]) == (decision, action)


def test_shadow_mode_never_blocks():
    with client(shadow=True) as c:
        body = c.post("/v1/messages", json={"text": "scam"}).json()
    assert (body["decision"], body["action"]) == ("block", "deliver")


@pytest.mark.parametrize("text, reason", [("slow", "timeout"), ("crash", "model_error")])
def test_model_failure_delivers(text, reason):
    with client() as c:
        body = c.post("/v1/messages", json={"text": text}).json()
    assert (body["action"], body["reason"], body["risk"]) == ("deliver", reason, None)


def test_database_failure_still_answers():
    with client(FakeStore(broken=True)) as c:
        body = c.post("/v1/messages", json={"text": "scam"}).json()
        assert (body["action"], body["stored"]) == ("block", False)
        assert c.get("/ready").status_code == 503


def test_original_text_is_never_stored():
    store = FakeStore()
    with client(store) as c:
        c.post("/v1/messages", json={"text": "unsure"})
    assert "unsure" not in str(store.saved)


def test_full_queue_is_refused():
    with client(max_pending=0) as c:
        assert c.post("/v1/messages", json={"text": "hello"}).status_code == 503


def test_empty_message_is_rejected():
    with client() as c:
        assert c.post("/v1/messages", json={"text": ""}).status_code == 422
