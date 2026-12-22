
"""
Integrate YOLO11n, MiDaS relative depth, and the Risk Engine.
"""

import sys
from pathlib import Path

import cv2
from ultralytics import YOLO

# Add project root to Python import path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ai.depth_estimation.relative_depth import RelativeDepthEstimator
from ai.risk_analysis.risk_engine import RiskEngine


# Model and configuration paths
YOLO_MODEL = (
    ROOT / "runs" / "road-hazard"
    / "yolo11n-baseline" / "weights" / "best.pt"
)

DEPTH_MODEL = ROOT / "ai" / "models" / "midas-small.onnx"

RISK_CONFIG = ROOT / "ai" / "configs" / "risk.example.yaml"

IMAGE_PATH = (
    ROOT / "data" / "processed" / "road-hazards"
    / "images" / "train" / "India_000200.jpg"
)

OUTPUT_DIR = ROOT / "runs" / "integration"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def main():

    print("\n========== ROAD HAZARD AI INTEGRATION ==========\n")

    # Check required files
    for path in (YOLO_MODEL, DEPTH_MODEL, RISK_CONFIG, IMAGE_PATH):
        if not path.is_file():
            raise FileNotFoundError(f"Required file not found: {path}")

    # Load image
    print("[1/6] Loading road image...")

    image = cv2.imread(str(IMAGE_PATH))

    if image is None:
        raise ValueError(f"Could not read image: {IMAGE_PATH}")

    height, width = image.shape[:2]
    print("Image dimensions:", image.shape)

    # Load YOLO
    print("\n[2/6] Loading YOLO11n model...")

    detector = YOLO(str(YOLO_MODEL))

    print("YOLO model loaded successfully.")

    # Load MiDaS
    print("\n[3/6] Loading MiDaS depth model...")

    depth_estimator = RelativeDepthEstimator(str(DEPTH_MODEL))

    print("MiDaS model loaded successfully.")

    # Load Risk Engine
    print("\n[4/6] Loading Risk Engine...")

    risk_engine = RiskEngine.from_yaml(RISK_CONFIG)

    print("Risk Engine loaded successfully.")

    # Estimate depth
    print("\n[5/6] Estimating relative depth...")

    depth = depth_estimator.estimate(image)

    print("Depth map shape:", depth.values.shape)
    print(
        "Near score range:",
        float(depth.near_score.min()),
        "to",
        float(depth.near_score.max()),
    )

    # Detect hazards
    print("\n[6/6] Detecting hazards and calculating risk...")

    results = detector.predict(
        source=image,
        imgsz=640,
        conf=0.25,
        verbose=False,
    )

    result = results[0]
    annotated = image.copy()

    detection_count = 0

    print("\n========== DETECTION AND RISK RESULTS ==========")

    if result.boxes is None or len(result.boxes) == 0:

        print("No road hazards detected.")

    else:

        for index, box in enumerate(result.boxes, start=1):

            detection_count += 1

            # Bounding box
            x1, y1, x2, y2 = box.xyxy[0].cpu().tolist()

            # Confidence and class
            confidence = float(box.conf[0].cpu())
            class_id = int(box.cls[0].cpu())
            class_name = detector.names[class_id]

            # Relative nearness
            near_score = depth_estimator.region_score(
                depth,
                (x1, y1, x2, y2),
            )

            # Calculate risk
            risk = risk_engine.assess(
                category=class_name,
                confidence=confidence,
                box_xyxy=(x1, y1, x2, y2),
                frame_size=(width, height),
                relative_nearness=near_score,
                repeated_observations=1,
            )

            # Print detection information
            print(f"\nHazard {index}")
            print("--------------------------------")

            print("Class:", class_name)
            print(f"Confidence: {confidence:.3f}")
            print(
                f"Bounding box: "
                f"({x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f})"
            )

            if near_score is not None:
                print(f"Relative near score: {near_score:.3f}")
            else:
                print("Relative near score: unavailable")

            print("\nRisk Assessment")
            print("--------------------------------")
            print(f"Risk score: {risk.score:.3f}")
            print("Risk level:", risk.level)

            print("\nRisk explanation:")

            for reason in risk.reasons:
                print("-", reason)

            # Draw detection box
            x1i, y1i, x2i, y2i = map(
                int, (x1, y1, x2, y2)
            )

            label = (
                f"{class_name} {confidence:.2f} "
                f"| {risk.level} {risk.score:.2f}"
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

    # Save annotated image
    output_path = OUTPUT_DIR / "yolo_midas_risk_result.jpg"

    success = cv2.imwrite(str(output_path), annotated)

    if not success:
        raise RuntimeError("Could not save annotated output image.")

    # Final summary
    print("\n========== INTEGRATION SUMMARY ==========")
    print("Total hazards detected:", detection_count)
    print("YOLO detection: SUCCESS")
    print("MiDaS depth estimation: SUCCESS")
    print("Risk assessment: COMPLETED")
    print("Output image:", output_path)
    print("\n=========================================")


if __name__ == "__main__":
    main()
