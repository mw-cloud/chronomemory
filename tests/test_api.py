"""FastAPI smoke test using the in-process TestClient."""
from __future__ import annotations

from fastapi.testclient import TestClient

from chronomemory.api.fastapi_app import create_app


def test_api_remember_and_recall(config):
    app = create_app(config=config)
    with TestClient(app) as client:
        r = client.post("/remember", json={"content": "Python 是一门 AI 编程语言", "importance": 0.9})
        assert r.status_code == 200
        r = client.post("/recall", json={"query": "Python AI", "k": 3})
        assert r.status_code == 200
        body = r.json()
        assert "hits" in body
        assert body["query"] == "Python AI"


def test_api_stats(config):
    app = create_app(config=config)
    with TestClient(app) as client:
        r = client.get("/stats")
        assert r.status_code == 200
        body = r.json()
        assert "l1_active" in body
        assert "l2_total" in body
