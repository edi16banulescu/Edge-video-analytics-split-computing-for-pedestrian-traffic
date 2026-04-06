# Edge Video Analytics - Split Computing for Pedestrian Traffic

Phase 1 focuses on a practical MVP:
- Android app runs local person detection with TFLite.
- App sends inference metadata to a server API.
- Backend is currently a mock `FastAPI` stub to unblock development.

## Repository Structure

- `app/` - Android application (CameraX + TFLite + Retrofit)
- `server_stub/` - temporary API server for `/v1/inference-events`
- `settings.gradle.kts`, `build.gradle.kts` - Android project build files

## Phase 1 MVP Scope

1. Capture camera frames on Android.
2. Run local inference using `assets/models/person_detection.tflite`.
3. Build compact inference event payload.
4. Send payload to backend (`POST /v1/inference-events`).
5. Queue events locally when network/server is unavailable, then retry.

## Android App Notes

- Package: `com.eduard.edgevideo`
- Main screen file: `app/src/main/java/com/eduard/edgevideo/MainActivity.kt`
- Detector file: `app/src/main/java/com/eduard/edgevideo/inference/TFLitePersonDetector.kt`
- Network base URL is currently set to emulator host:
  - `http://10.0.2.2:8000/`
  - Change in `app/src/main/java/com/eduard/edgevideo/data/network/NetworkModule.kt` when testing on real device.

## Build / Run Requirements

- Android Studio with the bundled JDK, or any JDK 17+ compatible with Gradle.
- Android SDK installed with `android-36` available in `local.properties` setup.
- A running emulator or a USB-connected device with Developer Options + USB debugging enabled.

Current validated toolchain in this workspace:
- Gradle: `8.11.1`
- Android Gradle Plugin: `8.9.1`
- Kotlin Android plugin: `2.1.20`

## Current Device / Emulator Notes

- For the emulator, `10.0.2.2` points to your host machine, so the mock server can run locally.
- For a physical device, replace the base URL with your PC LAN IP in `NetworkModule.kt`.
- If Android Studio says “no target device found”, start an emulator from Device Manager or connect a phone and enable USB debugging.
- The camera preview requires runtime permission; if prompted, allow it.

### Add Model File

Put your model at:
- `app/src/main/assets/models/person_detection.tflite`

The app starts even without the model, but inference results stay zero until the model exists.

## Mock Server (Current Backend)

Server code: `server_stub/main.py`

### API Contract v0

`POST /v1/inference-events`

Example payload:

```json
{
  "sessionId": "f6f1f530-b670-4c4a-9fcb-1c39af8be645",
  "deviceId": "android-device-id",
  "timestampEpochMs": 1710000000000,
  "frameIndex": 120,
  "inferenceLatencyMs": 34,
  "detectedPersons": 2,
  "averageConfidence": 0.81,
  "appVersion": "0.1.0-mvp"
}
```

## Quick Start

### 1) Run mock server

```powershell
Set-Location "C:\Users\Eduard\Desktop\FACULTATE\Edge-video-analytics-split-computing-for-pedestrian-traffic\server_stub"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

### 2) Validate mock server tests

```powershell
Set-Location "C:\Users\Eduard\Desktop\FACULTATE\Edge-video-analytics-split-computing-for-pedestrian-traffic\server_stub"
.\.venv\Scripts\Activate.ps1
python -m pytest -q
```

### 3) Run Android app

- Open project root in Android Studio.
- Let Gradle sync.
- Add the TFLite model to `app/src/main/assets/models/person_detection.tflite`.
- Run on emulator/device with camera permission.

Or from terminal:

```powershell
Set-Location "C:\Users\Eduard\Desktop\FACULTATE\Edge-video-analytics-split-computing-for-pedestrian-traffic"
.\gradlew.bat clean :app:assembleDebug
```

## Suggested Next Steps

1. Replace simple in-memory queue with Room + WorkManager for robust offline delivery.
2. Add ONNX runtime option behind an `InferenceEngine` interface for comparison.
3. Add energy/network measurement logging for thesis evaluation metrics.
4. Introduce adaptive split policy module in Phase 2 (latency/QoS feedback loop).
