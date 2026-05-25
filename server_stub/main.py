import os
import time
from typing import List

import numpy as np
from fastapi import Depends, FastAPI, HTTPException, Request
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
    headLatencyMs = Column(Integer, default=0)
    serverInferenceMs = Column(Integer, default=0)
    inferenceMode = Column(String, default="on_device")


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
    headLatencyMs: int = 0
    serverInferenceMs: int = 0
    inferenceMode: str = "on_device"


app = FastAPI(title="Edge Video Analytics Stub", version="0.1.0")

# ── Split-inference tail model ────────────────────────────────────────────────

FROZEN_GRAPH_PATH = os.getenv("FROZEN_GRAPH_PATH", "./frozen_inference_graph.pb")
SPLIT_TENSOR      = "FeatureExtractor/MobilenetV1/MobilenetV1/Conv2d_11_pointwise/Relu6:0"
IMAGE_TENSOR      = "image_tensor:0"
OUTPUT_TENSORS    = ["detection_boxes:0", "detection_scores:0",
                     "detection_classes:0", "num_detections:0"]
SPLIT_SHAPE       = (1, 19, 19, 512)
CONFIDENCE_THRESH = 0.35
PERSON_CLASS_ID   = 1  # COCO 1-indexed in TF1 frozen graph (background=0, person=1)

_tail_session = None
_tail_graph   = None


def _load_tail():
    global _tail_session, _tail_graph
    if not os.path.exists(FROZEN_GRAPH_PATH):
        return  # server starts without the model; split endpoint returns 503
    try:
        import tensorflow.compat.v1 as tf
        tf.disable_v2_behavior()
        graph_def = tf.GraphDef()
        with open(FROZEN_GRAPH_PATH, "rb") as f:
            graph_def.ParseFromString(f.read())
        _tail_graph = tf.Graph()
        with _tail_graph.as_default():
            tf.import_graph_def(graph_def, name="")
        _tail_session = tf.Session(graph=_tail_graph)
        print(f"[tail] Loaded frozen graph from {FROZEN_GRAPH_PATH}")
    except Exception as exc:
        print(f"[tail] WARNING: could not load frozen graph: {exc}")


@app.on_event("startup")
def startup_event():
    _load_tail()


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
            headLatencyMs=r.headLatencyMs or 0,
            serverInferenceMs=r.serverInferenceMs or 0,
            inferenceMode=r.inferenceMode or "on_device",
        )
        for r in records
    ]


class Detection(BaseModel):
    classId: int
    score: float
    box: List[float]  # [ymin, xmin, ymax, xmax] normalised 0-1


class SplitInferenceResponse(BaseModel):
    detectedPersons: int
    averageConfidence: float
    detections: List[Detection]
    serverInferenceMs: int


@app.post("/v1/split-inference", response_model=SplitInferenceResponse)
async def split_inference(request: Request) -> SplitInferenceResponse:
    """
    Accepts the raw float32 feature-map bytes produced by the Android head TFLite model
    ([1, 19, 19, 512] = 722 KB), runs the SSD tail graph, and returns detections.

    Content-Type: application/octet-stream
    Body: 1 * 19 * 19 * 512 * 4 bytes, little-endian float32
    """
    if _tail_session is None:
        raise HTTPException(status_code=503, detail="Tail model not loaded")

    body = await request.body()
    expected_bytes = 1 * 19 * 19 * 512 * 4
    if len(body) != expected_bytes:
        raise HTTPException(
            status_code=422,
            detail=f"Expected {expected_bytes} bytes, got {len(body)}"
        )

    feature_map = np.frombuffer(body, dtype=np.float32).reshape(SPLIT_SHAPE)
    dummy_image = np.zeros([1, 300, 300, 3], dtype=np.uint8)

    t0 = time.perf_counter()
    boxes, scores, classes, num_det = _tail_session.run(
        OUTPUT_TENSORS,
        feed_dict={
            IMAGE_TENSOR: dummy_image,
            SPLIT_TENSOR: feature_map,
        }
    )
    server_ms = int((time.perf_counter() - t0) * 1000)

    n = int(num_det[0])
    detections: List[Detection] = []
    for i in range(n):
        score = float(scores[0][i])
        if score < CONFIDENCE_THRESH:
            continue
        class_id = int(classes[0][i])
        if class_id != PERSON_CLASS_ID:
            continue
        box = boxes[0][i].tolist()
        detections.append(Detection(classId=class_id, score=score, box=box))

    avg_conf = (sum(d.score for d in detections) / len(detections)) if detections else 0.0

    return SplitInferenceResponse(
        detectedPersons=len(detections),
        averageConfidence=avg_conf,
        detections=detections,
        serverInferenceMs=server_ms,
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
