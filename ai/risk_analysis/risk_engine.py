"""Explainable configurable prioritization score; not a safety standard."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any



@dataclass(frozen=True)
class RiskResult:
    score: float
    level: str
    reasons: tuple[str, ...]


class RiskEngine:
    def __init__(self, config: dict[str, Any]) -> None:
        weights = config.get("weights", {})
        if not weights or any(float(value) < 0 for value in weights.values()) or sum(map(float, weights.values())) <= 0:
            raise ValueError("Risk weights must be non-negative and include a positive total.")
        self.weights = {key: float(value) for key, value in weights.items()}
        thresholds = config.get("thresholds", {})
        self.medium = float(thresholds.get("medium", 0.34))
        self.high = float(thresholds.get("high", 0.67))
        if not (0 <= self.medium < self.high <= 1):
            raise ValueError("Risk thresholds must satisfy 0 <= medium < high <= 1.")
        self.class_priors = {key: float(value) for key, value in config.get("class_priors", {}).items()}
        if any(not 0 <= value <= 1 for value in self.class_priors.values()):
            raise ValueError("Class priors must be between zero and one.")

    @classmethod
    def from_yaml(cls, path: str | Path) -> "RiskEngine":
        try:
            import yaml
        except ImportError as exc:
            raise RuntimeError("Install PyYAML from ai/requirements.txt to load risk config files.") from exc
        config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        if not isinstance(config, dict):
            raise ValueError("Risk config must be a YAML mapping.")
        return cls(config)

    def assess(
        self,
        category: str,
        confidence: float,
        box_xyxy: tuple[float, float, float, float],
        frame_size: tuple[int, int],
        relative_nearness: float | None = None,
        repeated_observations: int = 1,
        user_confirmed_severity: str | None = None,
    ) -> RiskResult:
        """Score a detection using only available signals and return the factors."""
        if not 0 <= confidence <= 1:
            raise ValueError("confidence must be between 0 and 1.")
        width, height = frame_size
        if width <= 0 or height <= 0:
            raise ValueError("frame_size must contain positive width and height.")
        x1, y1, x2, y2 = map(float, box_xyxy)
        if x2 <= x1 or y2 <= y1:
            raise ValueError("Bounding box must have positive area.")
        if relative_nearness is not None and not 0 <= relative_nearness <= 1:
            raise ValueError("relative_nearness must be a normalized [0,1] score.")
        if repeated_observations < 1:
            raise ValueError("repeated_observations must be at least 1.")

        area_fraction = min(1.0, max(0.0, (x2 - x1) * (y2 - y1) / (width * height)))
        center_x = ((x1 + x2) / 2) / width
        center_y = ((y1 + y2) / 2) / height
        # A broad central-lower image region is a weak road-context cue only.
        road_center = max(0.0, 1.0 - abs(center_x - 0.5) / 0.5) * min(1.0, max(0.0, (center_y - 0.25) / 0.55))
        factors: dict[str, float] = {
            "class_prior": self.class_priors.get(category, 0.5),
            "confidence": confidence,
            "box_area": min(1.0, area_fraction / 0.20),
            "road_center": road_center,
            "repeated_observations": min(1.0, (repeated_observations - 1) / 4.0),
        }
        if relative_nearness is not None:
            factors["relative_nearness"] = relative_nearness
        active_weights = {key: weight for key, weight in self.weights.items() if key in factors and weight > 0}
        if not active_weights:
            raise ValueError("No configured risk weights match available inputs.")
        denominator = sum(active_weights.values())
        score = sum(active_weights[key] * factors[key] for key in active_weights) / denominator
        if user_confirmed_severity is not None:
            floors = {"low": 0.0, "medium": self.medium, "high": self.high}
            confirmed = user_confirmed_severity.strip().lower()
            if confirmed not in floors:
                raise ValueError("user_confirmed_severity must be Low, Medium, High, or None.")
            score = max(score, floors[confirmed])

        level = "High" if score >= self.high else "Medium" if score >= self.medium else "Low"
        reasons = [f"{key.replace('_', ' ')} contributed {factors[key]:.2f}" for key in active_weights]
        if relative_nearness is None:
            reasons.append("relative depth unavailable; no distance in metres inferred")
        if user_confirmed_severity:
            reasons.append(f"user-confirmed severity floor: {user_confirmed_severity.title()}")
        reasons.append("prototype prioritization score; not a physical safety standard")
        return RiskResult(score=float(score), level=level, reasons=tuple(reasons))
