import os
from typing import List

from fastapi import Depends, FastAPI
from pydantic import BaseModel
from sqlalchemy import BigInteger, Column, Float, Integer, String, create_engine
from sqlalchemy.orm import DeclarativeBase, Session

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./inference_events.db")
engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})


class Base(DeclarativeBase):
    pass


class InferenceEventRecord(Base):
    __tablename__ = "inference_events"

    id = Column(Integer, primary_key=True, autoincrement=True)
    sessionId = Column(String, nullable=False)
    deviceId = Column(String, nullable=False)
    timestampEpochMs = Column(BigInteger, nullable=False)
    frameIndex = Column(Integer, nullable=False)
    inferenceLatencyMs = Column(Integer, nullable=False)
    detectedPersons = Column(Integer, nullable=False)
    averageConfidence = Column(Float, nullable=False)
    appVersion = Column(String, default="0.1.0-mvp")
    networkRttMs = Column(Integer, default=0)


Base.metadata.create_all(bind=engine)


def get_db():
    with Session(engine) as db:
        yield db


class InferenceEvent(BaseModel):
    sessionId: str
    deviceId: str
    timestampEpochMs: int
    frameIndex: int
    inferenceLatencyMs: int
    detectedPersons: int
    averageConfidence: float
    appVersion: str = "0.1.0-mvp"
    networkRttMs: int = 0


app = FastAPI(title="Edge Video Analytics Stub", version="0.1.0")


@app.get("/health")
def health(db: Session = Depends(get_db)) -> dict:
    count = db.query(InferenceEventRecord).count()
    return {"status": "ok", "events": count}


@app.post("/v1/inference-events", status_code=202)
def post_inference_event(event: InferenceEvent, db: Session = Depends(get_db)) -> dict:
    record = InferenceEventRecord(**event.model_dump())
    db.add(record)
    db.commit()
    count = db.query(InferenceEventRecord).count()
    print(f"Received event: {event}")
    return {"accepted": True, "queueSize": count}


@app.get("/v1/inference-events")
def get_events(db: Session = Depends(get_db)) -> List[InferenceEvent]:
    records = db.query(InferenceEventRecord).all()
    return [
        InferenceEvent(
            sessionId=r.sessionId,
            deviceId=r.deviceId,
            timestampEpochMs=r.timestampEpochMs,
            frameIndex=r.frameIndex,
            inferenceLatencyMs=r.inferenceLatencyMs,
            detectedPersons=r.detectedPersons,
            averageConfidence=r.averageConfidence,
            appVersion=r.appVersion or "0.1.0-mvp",
            networkRttMs=r.networkRttMs or 0,
        )
        for r in records
    ]


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
