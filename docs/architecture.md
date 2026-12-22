# System Architecture

## Data flow

1. A single Android camera integration supplies frames to the on-device detector and AR display with timestamps for synchronization.
2. The detector returns class, confidence and image-space box. The AI package includes a generic ONNX relative-depth runner; it requires a compatible, separately acquired ONNX model and never turns its per-frame depth scores into metres.
3. A configurable risk engine combines class prior, confidence, image-space size/location, repeat observations and optional relative nearness. Its Low/Medium/High output is a prototype prioritization score, not a physical safety standard.
4. Compose displays restrained labels and confidence. ARCore world placement is enabled only when tracking and projection are valid; otherwise detections stay in a labeled 2D overlay. Speech alerts use cooldowns and persistent track IDs.
5. The user chooses to confirm a report. The app attaches location/time and optional user-approved image, then sends a report to FastAPI. The backend validates, authenticates, rate-limits and groups likely duplicates in PostgreSQL/PostGIS.
6. Map and analytics views query aggregated reports and expose verification/resolution status.

## Module boundaries

- `ai`: dataset adapters, training/evaluation, model export and inference contract.
- `android`: permissions, camera/AR lifecycle, inference adapter, risk presentation, location and API client.
- `backend`: auth, report lifecycle, persistence, media validation and read APIs.
- `docs`: reproducible setup, dataset provenance, experiments and limitations.

No live dataset, pretrained weights, map credentials, or measured model metrics are included. Dataset acquisition and external API credentials require explicit setup by the operator.

The initial AI modules include a COCO-to-YOLO adapter, transfer-learning/evaluation entry points, the ONNX relative-depth interface and configurable risk logic. They do not imply that model weights are available or that a trained detector exists.
