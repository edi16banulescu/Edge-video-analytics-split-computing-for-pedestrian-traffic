# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Context

Dissertation project: **split computing for pedestrian detection** — a pipeline that distributes a neural network between an Android edge device and a central server. This semester implements a **static split mechanism** (Phase 1): the full model runs on-device via TFLite, and inference metadata is sent to a backend for logging and future evaluation.

Phase 2 (future) will introduce dynamic split-point selection based on network latency, server load, and QoS feedback.

## Repository Layout

- `app/` — Android application (Kotlin, CameraX, TFLite, Retrofit)
- `server_stub/` — FastAPI stub that receives inference events (`POST /v1/inference-events`)

## Build & Run Commands

### Android

```bash
# Build debug APK (from repo root)
./gradlew :app:assembleDebug

# Install on connected device/emulator
./gradlew :app:installDebug

# Run unit tests
./gradlew :app:test

# Run instrumented tests (requires running emulator)
./gradlew :app:connectedAndroidTest
```

Toolchain: Gradle 8.11.1, AGP 8.9.1, Kotlin 2.1.20, compileSdk 36, minSdk 26, JVM target 17.

### Server stub

```bash
cd server_stub
python -m venv .venv
source .venv/bin/activate          # Linux/macOS
# .\.venv\Scripts\Activate.ps1    # Windows PowerShell

pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000 --reload

# Run tests
python -m pytest -q
```

## Architecture

### Android data flow

```
CameraX ImageAnalysis
  → ImageProxyBitmapConverter   (YUV/JPEG → Bitmap)
  → TFLitePersonDetector        (runs model, returns DetectionResult)
  → MainActivity                (builds InferenceEvent, updates UI)
  → EventPublisher              (inserts to Room DB, enqueues WorkManager job)
  → UploadWorker (WorkManager)  (reads DB, measures RTT, retries on failure)
  → InferenceApi (Retrofit)     → POST /v1/inference-events
```

Every 5th camera frame is analysed (frames 1–4 are dropped in the analyser to reduce CPU load).

### Key classes

| File | Role |
|------|------|
| `inference/TFLitePersonDetector.kt` | Loads `assets/models/person_detection.tflite`, introspects tensor shapes at runtime, runs `runForMultipleInputsOutputs`. Confidence threshold: 0.35; person class ID: 0 (COCO convention). |
| `inference/DetectionResult.kt` | Plain data: `detectedPersons`, `averageConfidence`, `latencyMs`. |
| `data/model/InferenceEvent.kt` | DTO sent to the server. Includes `networkRttMs` (default 0 at insert; measured by `UploadWorker`). Matches the Pydantic model in `server_stub/main.py`. |
| `data/local/PendingEventEntity.kt` | Room entity mirroring `InferenceEvent` with an auto-generated `id`. Includes `toEntity()` / `toInferenceEvent()` extension functions. |
| `data/local/PendingEventDao.kt` | Room DAO: `insert`, `getAll`, `delete`, `count`. |
| `data/local/AppDatabase.kt` | Room singleton (`edge_video.db`). |
| `data/network/EventPublisher.kt` | Inserts event to Room, then enqueues a unique `UploadWorker` job with `CONNECTED` network constraint and exponential backoff (10 s minimum). |
| `data/network/NetworkModule.kt` | Singleton Retrofit instance. **Change `BASE_URL` here** when switching between emulator (`http://10.0.2.2:8000/`) and a real device or ngrok tunnel. |
| `worker/UploadWorker.kt` | `@HiltWorker`. Reads all pending Room rows, POSTs each one, measures RTT, deletes on success. Logs structured metrics to logcat tag `METRICS`: `frame=X inferenceMs=Y networkRttMs=Z persons=N confidence=C`. Returns `Result.retry()` on any failure. |
| `di/AppModule.kt` | Hilt `@Module` (SingletonComponent). Provides `AppDatabase`, `PendingEventDao`, `InferenceApi`, and `WorkManager`. |
| `EdgeVideoApp.kt` | `@HiltAndroidApp` Application. Implements `Configuration.Provider` to supply `HiltWorkerFactory` — required so Hilt can inject into `UploadWorker`. The manifest disables WorkManager's default `InitializationProvider` to allow this. |
| `camera/ImageProxyBitmapConverter.kt` | Converts `ImageProxy` to `Bitmap` (handles YUV_420_888 and JPEG). |

### Server stub

`server_stub/main.py` — SQLite-backed via SQLAlchemy (`inference_events.db` in `server_stub/`). `DATABASE_URL` env var overrides the path (used by tests with `sqlite:///:memory:`). Endpoints:
- `GET /health` — returns event count
- `POST /v1/inference-events` — appends event, returns 202
- `GET /v1/inference-events` — returns all stored events

### TFLite model

Place the model at `app/src/main/assets/models/person_detection.tflite`. The detector introspects tensor shapes at runtime so it is compatible with any SSD/MobileNet-style model that outputs boxes `[1, N, 4]`, scores `[1, N]`, classes `[1, N]`, and count `[1]`. The app runs without a model but returns zero detections.

## Network URL

`NetworkModule.BASE_URL` is hardcoded. Switch it to:
- `http://10.0.2.2:8000/` for Android emulator (host loopback)
- Your LAN IP (e.g. `http://192.168.x.x:8000/`) for a physical device
- An ngrok/tunnel URL when the server is remote

## Dissertation Evaluation Targets

The system must measure per-frame: inference latency, network transmission time, detected person count, and average confidence. These fields are already present in `InferenceEvent`. Future work will add energy consumption and network bandwidth metrics.
