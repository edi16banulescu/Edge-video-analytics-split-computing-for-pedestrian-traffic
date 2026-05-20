import os

# Must be set before main is imported so the engine uses an in-memory DB.
os.environ["DATABASE_URL"] = "sqlite:///:memory:"

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from main import Base, app, get_db

# StaticPool ensures all sessions share the same in-memory connection and see the same tables.
_test_engine = create_engine(
    "sqlite:///:memory:",
    connect_args={"check_same_thread": False},
    poolclass=StaticPool,
)
Base.metadata.create_all(bind=_test_engine)


def _override_get_db():
    with Session(_test_engine) as db:
        yield db


app.dependency_overrides[get_db] = _override_get_db

client = TestClient(app)


def test_post_and_list_events() -> None:
    payload = {
        "sessionId": "test-session",
        "deviceId": "device-1",
        "timestampEpochMs": 1710000000000,
        "frameIndex": 42,
        "inferenceLatencyMs": 33,
        "detectedPersons": 3,
        "averageConfidence": 0.78,
        "appVersion": "0.1.0-mvp",
    }

    post_response = client.post("/v1/inference-events", json=payload)
    assert post_response.status_code == 202

    list_response = client.get("/v1/inference-events")
    assert list_response.status_code == 200
    events = list_response.json()
    assert len(events) >= 1
    assert events[-1]["frameIndex"] == 42
    assert events[-1]["networkRttMs"] == 0
