
"""
Road Hazard Detection API
Connects YOLO11n, MiDaS and RiskEngine.
"""

import sys
from pathlib import Path
from contextlib import asynccontextmanager

import cv2
import numpy as np

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse

# Project root
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ultralytics import YOLO
from ai.depth_estimation.relative_depth import RelativeDepthEstimator
from ai.risk_analysis.risk_engine import RiskEngine


# Model paths
YOLO_MODEL = (
    ROOT / "runs" / "road-hazard"
    / "yolo11n-baseline" / "weights" / "best.pt"
)

DEPTH_MODEL = ROOT / "ai" / "models" / "midas-small.onnx"

RISK_CONFIG = ROOT / "ai" / "configs" / "risk.example.yaml"

OUTPUT_DIR = ROOT / "runs" / "api"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# AI components
detector = None
depth_estimator = None
risk_engine = None


@asynccontextmanager
async def lifespan(app: FastAPI):

    global detector, depth_estimator, risk_engine

    print("\nLoading Road Hazard AI components...")

    for path in (YOLO_MODEL, DEPTH_MODEL, RISK_CONFIG):
        if not path.is_file():
            raise RuntimeError(f"Required file missing: {path}")

    detector = YOLO(str(YOLO_MODEL))

    depth_estimator = RelativeDepthEstimator(
        str(DEPTH_MODEL)
    )

    risk_engine = RiskEngine.from_yaml(RISK_CONFIG)

    print("YOLO11n: Loaded")
    print("MiDaS: Loaded")
    print("Risk Engine: Loaded")
    print("Road Hazard API is ready.\n")

    yield

    detector = None
    depth_estimator = None
    risk_engine = None

    print("Road Hazard API stopped.")


# FastAPI application
app = FastAPI(
    title="Road Hazard Detection API",
    description=(
        "AI-powered road hazard detection using "
        "YOLO11n, MiDaS and explainable risk analysis."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


# CORS configuration: allow React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def home():

    return {
        "message": "Road Hazard Detection API is running",
        "status": "success",
        "components": [
            "YOLO11n",
            "MiDaS",
            "Risk Engine",
        ],
    }


@app.get("/health")
def health():

    return {
        "status": "healthy",
        "yolo_loaded": detector is not None,
        "midas_loaded": depth_estimator is not None,
        "risk_engine_loaded": risk_engine is not None,
    }


@app.post("/predict")
async def predict_road_hazards(
    file: UploadFile = File(...)
):

    if detector is None or depth_estimator is None or risk_engine is None:
        raise HTTPException(
            status_code=503,
            detail="AI models are not loaded.",
        )

    allowed_types = {
        "image/jpeg",
        "image/png",
        "image/webp",
    }

    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail="Only JPEG, PNG and WEBP images are supported.",
        )

    contents = await file.read()

    if not contents:
        raise HTTPException(
            status_code=400,
            detail="Uploaded image is empty.",
        )

    if len(contents) > 10 * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail="Image size must not exceed 10 MB.",
        )

    # Decode image
    image_array = np.frombuffer(
        contents,
        dtype=np.uint8,
    )

    image = cv2.imdecode(
        image_array,
        cv2.IMREAD_COLOR,
    )

    if image is None:
        raise HTTPException(
            status_code=400,
            detail="Invalid or unsupported image file.",
        )

    height, width = image.shape[:2]

    try:

        # MiDaS depth estimation
        depth = depth_estimator.estimate(image)

        # YOLO detection
        predictions = detector.predict(
            source=image,
            imgsz=640,
            conf=0.25,
            verbose=False,
        )[0]

        annotated = image.copy()
        hazards = []

        if predictions.boxes is not None:

            for index, box in enumerate(
                predictions.boxes,
                start=1,
            ):

                x1, y1, x2, y2 = (
                    box.xyxy[0].cpu().tolist()
                )

                confidence = float(
                    box.conf[0].cpu()
                )

                class_id = int(
                    box.cls[0].cpu()
                )

                class_name = detector.names[class_id]

                # Relative nearness
                near_score = depth_estimator.region_score(
                    depth,
                    (x1, y1, x2, y2),
                )

                # Risk assessment
                risk = risk_engine.assess(
                    category=class_name,
                    confidence=confidence,
                    box_xyxy=(x1, y1, x2, y2),
                    frame_size=(width, height),
                    relative_nearness=near_score,
                    repeated_observations=1,
                )

                hazards.append({
                    "id": index,
                    "class": class_name,
                    "confidence": round(confidence, 4),
                    "bounding_box": {
                        "x1": round(x1, 2),
                        "y1": round(y1, 2),
                        "x2": round(x2, 2),
                        "y2": round(y2, 2),
                    },
                    "relative_nearness": (
                        round(near_score, 4)
                        if near_score is not None
                        else None
                    ),
                    "risk": {
                        "score": round(risk.score, 4),
                        "level": risk.level,
                        "reasons": list(risk.reasons),
                    },
                })

                # Draw detection
                x1i, y1i, x2i, y2i = map(
                    int,
                    (x1, y1, x2, y2),
                )

                label = (
                    f"{class_name} "
                    f"{confidence:.2f} | "
                    f"{risk.level} {risk.score:.2f}"
                )

                cv2.rectangle(
                    annotated,
                    (x1i, y1i),
                    (x2i, y2i),
                    (0, 255, 0),
                    2,
                )

                cv2.putText(
                    annotated,
                    label,
                    (x1i, max(20, y1i - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 0),
                    2,
                )

        # Save annotated result
        output_name = (
            f"prediction_{np.random.bytes(8).hex()}.jpg"
        )

        output_path = OUTPUT_DIR / output_name

        if not cv2.imwrite(str(output_path), annotated):
            raise RuntimeError("Could not save annotated image.")

        return JSONResponse(
            content={
                "status": "success",
                "image": {
                    "filename": file.filename,
                    "width": width,
                    "height": height,
                },
                "total_hazards": len(hazards),
                "hazards": hazards,
                "annotated_image": f"/results/{output_name}",
                "notice": (
                    "Prototype risk scores are not "
                    "certified road-safety measurements. "
                    "Relative nearness is not distance in metres."
                ),
            }
        )

    except HTTPException:
        raise

    except Exception as exc:

        raise HTTPException(
            status_code=500,
            detail=f"AI prediction failed: {str(exc)}",
        ) from exc


@app.get("/results/{filename}")
def get_result(filename: str):

    # Prevent directory traversal
    if Path(filename).name != filename:
        raise HTTPException(
            status_code=400,
            detail="Invalid filename.",
        )

    output_path = OUTPUT_DIR / filename

    if not output_path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Result image not found.",
        )

    return FileResponse(
        output_path,
        media_type="image/jpeg",
    )
