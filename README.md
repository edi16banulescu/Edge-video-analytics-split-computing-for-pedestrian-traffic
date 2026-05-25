# Edge Video Analytics — Split Computing for Pedestrian Detection

Dissertation project. A neural network is split between an Android device and a server: the device runs the first half (feature extraction), sends a compact intermediate tensor over the network, and the server runs the second half (detection). At startup the system benchmarks both paths and picks the faster one for the session.

## How it works

```
Camera → [Device: MobileNet head] → 722 KB feature map → [Server: SSD tail] → person count
                    ↕
              on-device fallback (full model, no network needed)
```

The split point is after layer 11 of MobileNet V1, producing a `[1, 19, 19, 512]` float32 tensor. The server feeds this directly into the frozen TF1 graph, skipping the head entirely.

## Repository layout

```
app/                  Android app (Kotlin, CameraX, TFLite, Retrofit, Room)
server_stub/          FastAPI inference server (TF1 tail graph + event storage)
tools/                Python scripts for model splitting
  split_model.py      Exports head.tflite and frozen_inference_graph.pb
  requirements.txt
```

## Quick start

### 1. Split the model (one-time)

```bash
cd tools
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python split_model.py
# Outputs: head.tflite → copy to app/src/main/assets/models/
#          frozen_inference_graph.pb → copy to server_stub/
```

### 2. Start the server

```bash
cd server_stub
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

The server loads the tail model on startup. Check the console for `[tail] Loaded frozen graph`.

### 3. Configure and run the Android app

Edit `local.properties`:

```properties
tflite.modelPath=models/coco_ssd_mobilenet_v1_google.tflite
events.uploadEnabled=true
split.computingEnabled=true   # false = on-device only, no benchmark
```

Set the server URL in `app/src/main/java/com/eduard/edgevideo/data/network/NetworkModule.kt`:
- Emulator: `http://10.0.2.2:8000/`
- Physical device (same Wi-Fi): your PC's LAN IP
- Remote: an ngrok tunnel URL

Build and run from Android Studio, or:

```powershell
.\gradlew.bat :app:assembleDebug
```

## Server API

| Endpoint | Description |
|----------|-------------|
| `GET /health` | Event count + status |
| `POST /v1/inference-events` | Store a per-frame metrics record |
| `GET /v1/inference-events` | Retrieve all stored records |
| `POST /v1/split-inference` | Accept 722 KB feature map, run tail, return detections |

`POST /v1/split-inference` expects `Content-Type: application/octet-stream` with exactly `1 × 19 × 19 × 512 × 4` bytes (little-endian float32).

## Per-frame metrics

Every analysed frame produces a record with:

| Field | Description |
|-------|-------------|
| `inferenceLatencyMs` | On-device inference time (head only in split mode) |
| `networkRttMs` | Full HTTP round-trip (split mode only) |
| `headLatencyMs` | Head TFLite time (split mode only) |
| `serverInferenceMs` | Server-reported tail inference time |
| `inferenceMode` | `"on_device"` or `"split"` |
| `detectedPersons` | Person count after NMS |
| `averageConfidence` | Mean score of kept detections |

Query both modes for comparison:

```bash
sqlite3 server_stub/inference_events.db \
  "SELECT inferenceMode, round(avg(inferenceLatencyMs),1), round(avg(networkRttMs),1), round(avg(detectedPersons),1)
   FROM inference_events GROUP BY inferenceMode;"
```

## Logcat tags

| Tag | Content |
|-----|---------|
| `AdaptationBenchmark` | Startup benchmark results and chosen mode |
| `SplitDetector` | Per-frame split metrics |
| `TFLiteDetector` | Per-frame on-device detection details |
| `METRICS` | Upload worker: frame index, latencies, person count |

## Toolchain

- Gradle 8.11.1 · AGP 8.9.1 · Kotlin 2.1.20 · compileSdk 36 · minSdk 26 · JVM 17
- Python 3.10 · TensorFlow 2.12 · FastAPI 0.115 · SQLAlchemy 2.0
