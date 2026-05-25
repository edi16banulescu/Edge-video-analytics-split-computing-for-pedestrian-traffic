# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Context

Dissertation project: **split computing for pedestrian detection** — a neural network (SSD MobileNet V1 COCO) is cut at a fixed layer. The Android device runs the head (layers 0–11, TFLite), sends a `[1, 19, 19, 512]` float32 feature map (~722 KB) to a FastAPI server, which runs the tail (SSD postprocessor + NMS) and returns detections. At startup, both paths are benchmarked and the faster one is used for the session (static adaptation).

### Phase status

#### ✅ Phase 1 — On-device baseline (DONE)
- Full SSD MobileNet V1 COCO on Android via TFLite
- CameraX → bitmap → inference → person count + confidence
- NMS deduplication, 8-frame smoothing window
- Room DB + WorkManager + Retrofit upload pipeline
- `events.uploadEnabled` and `tflite.modelPath` configurable via `local.properties`

#### ✅ Phase 2 — Model split (DONE)
- `tools/split_model.py` exports `head.tflite` and verifies tail runs
- Server `POST /v1/split-inference` loads frozen graph at startup, accepts raw tensor bytes, returns detections JSON
- Android split detector runs head TFLite, POSTs feature map, parses response
- Per-frame metrics: `headLatencyMs`, `networkRttMs`, `serverInferenceMs`, `inferenceMode`
- `AdaptationBenchmark` runs 5 frames through each path at startup, picks lower median latency, sets `useSplitMode` for the session
- `split.computingEnabled` flag in `local.properties` gates the whole split path

#### ⬜ Phase 3 — Additional metrics (FUTURE)
- Energy consumption via Android `BatteryManager`
- Actual bytes transferred per frame
- CPU/thermal state logging

## Repository layout

```
app/                  Android app
  src/main/
    assets/models/    TFLite model files (not in git for large files)
    java/.../
      inference/      TFLitePersonDetector, SplitPersonDetector, AdaptationBenchmark, DetectionResult
      data/model/     InferenceEvent, SplitInferenceResponse
      data/local/     Room DB, DAO, entity
      data/network/   Retrofit API, EventPublisher, NetworkModule
      worker/         UploadWorker (WorkManager)
      di/             Hilt AppModule
      camera/         ImageProxyBitmapConverter
server_stub/          FastAPI server
  main.py             All endpoints + TF1 tail graph loader
  frozen_inference_graph.pb   SSD MobileNet V1 COCO tail (not in git)
tools/
  split_model.py      Splits frozen graph → head.tflite + verifies tail
  requirements.txt    tensorflow==2.12.0, numpy
```

## Build & run

### Android (Windows)
```powershell
.\gradlew.bat :app:assembleDebug
.\gradlew.bat :app:installDebug
```

### Android (from WSL/Linux — use cmd.exe wrapper)
```bash
cmd.exe /c "cd C:\path\to\project && gradlew.bat :app:assembleDebug"
```

Toolchain: Gradle 8.11.1, AGP 8.9.1, Kotlin 2.1.20, compileSdk 36, minSdk 26, JVM 17.

### Server
```bash
cd server_stub
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
python -m pytest -q
```

### Model split tool
```bash
cd tools
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python split_model.py
```

## Architecture

### Android data flow — on-device mode
```
CameraX → ImageProxyBitmapConverter → TFLitePersonDetector → MainActivity
  → InferenceEvent → EventPublisher → Room DB → UploadWorker → POST /v1/inference-events
```

### Android data flow — split mode
```
CameraX → ImageProxyBitmapConverter → SplitPersonDetector
  → head.tflite → [1,19,19,512] bytes → POST /v1/split-inference → detections JSON
  → InferenceEvent (headLatencyMs, networkRttMs, serverInferenceMs) → EventPublisher → ...
```

Every 5th frame is analysed; the rest are dropped to reduce CPU load.

### Adaptation
`AdaptationBenchmark` runs on `lifecycleScope` at startup when `SPLIT_COMPUTING_ENABLED=true`. It sends 2 warmup + 5 measured synthetic frames through each path, computes the median latency, and writes the winner to `@Volatile useSplitMode` in `MainActivity`. Frames during benchmarking use on-device mode as safe default.

### Server endpoints
- `GET /health` — event count
- `POST /v1/inference-events` — store metrics record (202)
- `GET /v1/inference-events` — retrieve all records
- `POST /v1/split-inference` — accept 722 KB float32 tensor, run TF1 tail, return detections JSON

The tail graph is loaded once at startup into a persistent `tf.Session`. The server feeds both `image_tensor` (dummy uint8) and the split layer tensor, so postprocessor side-inputs are satisfied while head computation is bypassed.

## Key configuration (local.properties)

```properties
tflite.modelPath=models/coco_ssd_mobilenet_v1_google.tflite
events.uploadEnabled=false      # true to upload to server
split.computingEnabled=true     # true to run benchmark + enable split path
```

## Network URL

Change `BASE_URL` in `NetworkModule.kt`:
- `http://10.0.2.2:8000/` — Android emulator
- `http://192.168.x.x:8000/` — physical device on same Wi-Fi
- ngrok URL — remote server

## Logcat tags

| Tag | Content |
|-----|---------|
| `AdaptationBenchmark` | Benchmark per-round latencies and final mode decision |
| `SplitDetector` | Per-frame: headMs, netMs, serverMs, persons, confidence |
| `TFLiteDetector` | Per-frame on-device tensor debug info |
| `METRICS` | Upload worker: frame, inferenceMs, networkRttMs, persons, confidence |

## InferenceEvent fields

`inferenceLatencyMs` = head-only time in split mode, full inference time in on-device mode.
`networkRttMs` = full HTTP round-trip in split mode, 0 in on-device mode.
`headLatencyMs`, `serverInferenceMs`, `inferenceMode` — split mode only, 0/"on_device" otherwise.

## Model details

- Split layer: `FeatureExtractor/MobilenetV1/MobilenetV1/Conv2d_11_pointwise/Relu6`
- Feature map: `[1, 19, 19, 512]` float32 = 722 KB per frame
- Person class ID: 1 in TF1 frozen graph (1-indexed COCO); 0 in TFLite post-processed models
- Confidence threshold: 0.35
- NMS IoU threshold: 0.5
- Detection capacity: introspected at runtime from output tensor shape

## Dissertation evaluation targets

Per-frame measurements already captured: `inferenceLatencyMs`, `headLatencyMs`, `networkRttMs`, `serverInferenceMs`, `detectedPersons`, `averageConfidence`, `inferenceMode`. These allow direct on-device vs split comparison from the server DB.
