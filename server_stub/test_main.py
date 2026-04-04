from fastapi.testclient import TestClient

from main import app


def test_post_and_list_events() -> None:
    client = TestClient(app)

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

