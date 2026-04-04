from typing import List

from fastapi import FastAPI
from pydantic import BaseModel


class InferenceEvent(BaseModel):
    sessionId: str
    deviceId: str
    timestampEpochMs: int
    frameIndex: int
    inferenceLatencyMs: int
    detectedPersons: int
    averageConfidence: float
    appVersion: str = "0.1.0-mvp"


app = FastAPI(title="Edge Video Analytics Stub", version="0.1.0")
_store: List[InferenceEvent] = []


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "events": len(_store)}


@app.post("/v1/inference-events", status_code=202)
def post_inference_event(event: InferenceEvent) -> dict:
    _store.append(event)
    return {"accepted": True, "queueSize": len(_store)}


@app.get("/v1/inference-events")
def get_events() -> List[InferenceEvent]:
    return _store

