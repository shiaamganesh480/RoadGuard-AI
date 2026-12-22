
"""Integrate YOLO11n, MiDaS relative depth, and explainable risk scoring."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ai.depth_estimation.relative_depth import RelativeDepthEstimator
from ai.risk_analysis.risk_engine import RiskEngine


class HazardAnalyzer:
    """Analyze road hazards using YOLO detection and relative depth."""

    def __init__(
        self,
        yolo_model_path: str | Path,
        depth_model_path: str | Path,
        risk_config_path: str | Path,
        confidence_threshold: float = 0.25,
        device: str | None = None,
    ) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError(
                "Ultralytics is required. Install it using pip install ultralytics."
            ) from exc

        if not 0 <= confidence_threshold <= 1:
            raise ValueError("confidence_threshold must be between 0 and 1.")

        self.detector = YOLO(str(yolo_model_path))
        self.depth_estimator = RelativeDepthEstimator(
            model_path=str(depth_model_path),
            input_name="0",
            higher_values_are_nearer=True,
        )
        self.risk_engine = RiskEngine.from_yaml(risk_config_path)
        self.confidence_threshold = confidence_threshold
        self.device = device

        self.class_names = self.detector.names

    def analyze(
        self,
        image: np.ndarray,
        repeated_observations: int = 1,
    ) -> list[dict[str, Any]]:
        """Detect hazards, estimate relative nearness, and calculate risk."""

        if not isinstance(image, np.ndarray) or image.size == 0:
            raise ValueError("A valid image as a NumPy array is required.")

        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("Image must have three color channels (BGR).")

        if repeated_observations < 1:
            raise ValueError("repeated_observations must be at least 1.")

        height, width = image.shape[:2]

        # Run YOLO road-hazard detection.
        prediction_args: dict[str, Any] = {
            "source": image,
            "conf": self.confidence_threshold,
            "verbose": False,
        }

        if self.device is not None:
            prediction_args["device"] = self.device

        predictions = self.detector.predict(**prediction_args)
        if not predictions:
            return []

        result = predictions[0]
        if result.boxes is None or len(result.boxes) == 0:
            return []

        # Estimate relative depth once for the complete frame.
        depth_result = self.depth_estimator.estimate(image)

        detections: list[dict[str, Any]] = []

        for box in result.boxes:
            x1, y1, x2, y2 = (
                box.xyxy[0].detach().cpu().numpy().astype(float).tolist()
            )

            confidence = float(box.conf[0].item())
            class_id = int(box.cls[0].item())

            if isinstance(self.class_names, dict):
                category = str(self.class_names.get(class_id, class_id))
            else:
                category = str(self.class_names[class_id])

            # Clip coordinates to image boundaries.
            x1 = max(0.0, min(x1, width - 1))
            y1 = max(0.0, min(y1, height - 1))
            x2 = max(0.0, min(x2, width))
            y2 = max(0.0, min(y2, height))

            if x2 <= x1 or y2 <= y1:
                continue

            # Obtain median relative nearness within the detected hazard.
            relative_nearness = self.depth_estimator.region_score(
                depth_result,
                (x1, y1, x2, y2),
            )

            # Pass all available signals to the existing risk engine.
            risk = self.risk_engine.assess(
                category=category,
                confidence=confidence,
                box_xyxy=(x1, y1, x2, y2),
                frame_size=(width, height),
                relative_nearness=relative_nearness,
                repeated_observations=repeated_observations,
            )

            detections.append(
                {
                    "category": category,
                    "class_id": class_id,
                    "confidence": confidence,
                    "bounding_box": {
                        "x1": round(x1, 2),
                        "y1": round(y1, 2),
                        "x2": round(x2, 2),
                        "y2": round(y2, 2),
                    },
                    "relative_nearness": round(relative_nearness, 4),
                    "risk_score": round(risk.score, 4),
                    "risk_level": risk.level,
                    "risk_reasons": list(risk.reasons),
                }
            )

        return detections
