
"""ONNX inference wrapper for MiDaS relative monocular depth."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class RelativeDepth:
    values: np.ndarray
    near_score: np.ndarray


class RelativeDepthEstimator:
    def __init__(
        self,
        model_path: str | Path,
        input_size: tuple[int, int] = (256, 256),
        input_name: str | None = None,
        output_index: int = 0,
        higher_values_are_nearer: bool = True,
        providers: list[str] | None = None,
    ) -> None:
        model_path = Path(model_path)

        if not model_path.is_file():
            raise FileNotFoundError(
                f"Depth model not found: {model_path}"
            )

        if min(input_size) <= 0:
            raise ValueError("Input dimensions must be positive.")

        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeError(
                "Install onnxruntime to use depth estimation."
            ) from exc

        import cv2

        self._cv2 = cv2
        self.width, self.height = input_size
        self.output_index = output_index
        self.higher_values_are_nearer = higher_values_are_nearer

        self.session = ort.InferenceSession(
            str(model_path),
            providers=providers or ["CPUExecutionProvider"],
        )

        inputs = self.session.get_inputs()

        if not inputs:
            raise ValueError("ONNX model has no inputs.")

        self.input_name = input_name or inputs[0].name

        if self.input_name not in {item.name for item in inputs}:
            raise ValueError(
                f"Input name {self.input_name!r} "
                "is not present in the ONNX model."
            )

        outputs = self.session.get_outputs()

        if not 0 <= output_index < len(outputs):
            raise ValueError("Invalid ONNX output index.")

    def estimate(self, image_bgr: np.ndarray) -> RelativeDepth:
        """Estimate relative depth and normalized near scores."""

        if (
            image_bgr is None
            or image_bgr.ndim != 3
            or image_bgr.shape[2] != 3
            or image_bgr.size == 0
        ):
            raise ValueError("Expected a valid HxWx3 BGR image.")

        source_h, source_w = image_bgr.shape[:2]

        # OpenCV BGR to RGB
        rgb = self._cv2.cvtColor(
            image_bgr, self._cv2.COLOR_BGR2RGB
        )

        # MiDaS v2.1 ONNX preprocessing:
        # resize, convert to float, scale to [0, 1].
        resized = self._cv2.resize(
            rgb,
            (self.width, self.height),
            interpolation=self._cv2.INTER_CUBIC,
        )

        image = resized.astype(np.float32) / 255.0

        # HWC to NCHW
        tensor = np.transpose(image, (2, 0, 1))
        tensor = np.ascontiguousarray(tensor[None, ...])

        outputs = self.session.run(
            None,
            {self.input_name: tensor},
        )

        raw = np.asarray(
            outputs[self.output_index],
            dtype=np.float32,
        ).squeeze()

        if raw.ndim != 2:
            raise ValueError(
                f"Expected a 2D depth map, got {raw.shape}."
            )

        finite = np.isfinite(raw)

        if not finite.any():
            raise ValueError("Depth model returned no finite values.")

        low_value = float(np.min(raw[finite]))
        high_value = float(np.max(raw[finite]))

        raw = np.nan_to_num(
            raw,
            nan=float(np.median(raw[finite])),
            posinf=high_value,
            neginf=low_value,
        )

        relative = self._cv2.resize(
            raw,
            (source_w, source_h),
            interpolation=self._cv2.INTER_LINEAR,
        )

        low, high = np.percentile(relative, (2, 98))

        if high - low < 1e-8:
            normalized = np.full(
                (source_h, source_w),
                0.5,
                dtype=np.float32,
            )
        else:
            normalized = np.clip(
                (relative - low) / (high - low),
                0.0,
                1.0,
            )

        near_score = (
            normalized
            if self.higher_values_are_nearer
            else 1.0 - normalized
        )

        return RelativeDepth(
            values=relative.astype(np.float32),
            near_score=near_score.astype(np.float32),
        )

    @staticmethod
    def region_score(
        depth: RelativeDepth,
        xyxy: tuple[float, float, float, float],
    ) -> float | None:
        """Return median relative near score inside a bounding box."""

        height, width = depth.near_score.shape

        x1, y1, x2, y2 = xyxy

        left = max(0, min(width, int(np.floor(x1))))
        top = max(0, min(height, int(np.floor(y1))))
        right = max(0, min(width, int(np.ceil(x2))))
        bottom = max(0, min(height, int(np.ceil(y2))))

        if left >= right or top >= bottom:
            return None

        return float(
            np.median(depth.near_score[top:bottom, left:right])
        )
