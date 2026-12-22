# AR Road Hazard Awareness Assistant

Research prototype for detecting visible road hazards, presenting cautious camera/AR cues, and sharing confirmed reports. This is not a certified vehicle safety system. It does not guarantee detection, exact distance, or collision avoidance.

## Architecture

```text
Camera frames -> on-device detector -> optional relative depth -> risk engine
                                      -> Compose camera UI / ARCore spatial cues / speech
                                      -> user-confirmed location report -> FastAPI -> PostgreSQL
                                                                              -> hazard map / analytics
```

The Android app owns camera capture. ARCore is intended to own its compatible camera session; avoid starting a second independent camera stream. If tracking is unavailable, the UI falls back to explicitly labeled 2D detection overlays. Monocular depth is relative unless calibrated with suitable data. Reports are user-confirmed and deduplicated; video frames are not uploaded.

## Repository layout

- `ai/`: dataset preparation, detector training/evaluation, inference, depth and risk modules.
- `android/`: Kotlin/Compose application (package `com.roadhazard.arassistant`).
- `backend/`: FastAPI service, SQLAlchemy persistence and migrations.
- `docs/`: architecture, datasets, setup and research notes.
- `data/`: local datasets and model artifacts; ignored by Git.

## Environment check

Use Python 3.11 for the documented AI/backend environment. Install Android Studio with its bundled JDK and Android SDK to build the mobile app. Docker Desktop is needed for the local PostgreSQL service. The current workspace check found Python 3.10, 3.14 and 3.15, but no Python 3.11, Docker CLI, Android SDK variables, or ML/backend Python packages. No datasets or model weights are assumed present.

## First module: environment and database

1. Install Python 3.11, Android Studio, and Docker Desktop.
2. Copy `.env.example` to `.env` and set a long random `JWT_SECRET_KEY` before starting the API.
3. Start PostgreSQL: `docker compose up -d db`
4. Create an environment and install API dependencies:

   ```powershell
   py -3.11 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install -r backend\requirements.txt
   ```

5. Backend startup and schema migrations will be added with the backend phase. Dataset download is intentionally manual; see `docs/datasets.md` before acquiring data.

## Current implementation status

- Initial scaffold and environment report are in place.
- AI Phase 2–6 starters include configurable COCO annotation conversion, YOLO transfer-learning/evaluation entry points, a relative-depth ONNX interface, an explainable risk engine, and an ONNX export comparison script.
- The COCO converter requires Python dependencies and a reviewed dataset config. Training requires reviewed labels, a dataset, suitable PyTorch, and pretrained weights. Depth requires a compatible ONNX file. None are bundled.
- Backend APIs, Android screens/camera integration, trained model, AR session, map credentials, and end-to-end integration remain to be implemented.

## Configuration and safety

Secrets belong in `.env`, never source control. Dataset licenses and attribution must be retained. Research results must be measured and reported from actual experiments; this repository contains no fabricated performance claims.
