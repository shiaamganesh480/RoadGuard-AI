"""Export a trained YOLO checkpoint and compare PyTorch/ONNX measurements."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path


def _benchmark(model, image_paths: list[Path], warmup: int, repeats: int) -> dict[str, float | int]:
    samples = image_paths or [None]
    for index in range(warmup):
        model.predict(source=str(samples[index % len(samples)]) if samples[0] is not None else None, verbose=False)
    timings: list[float] = []
    for index in range(repeats):
        source = samples[index % len(samples)]
        start = time.perf_counter()
        model.predict(source=str(source) if source is not None else None, verbose=False)
        timings.append((time.perf_counter() - start) * 1000)
    median_ms = statistics.median(timings)
    return {
        "runs": len(timings),
        "latency_median_ms": median_ms,
        "latency_mean_ms": statistics.mean(timings),
        "fps_single_stream_estimate": 1000.0 / median_ms if median_ms else 0.0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True, help="YOLO data YAML, used to measure accuracy on test")
    parser.add_argument("--images", type=Path, help="Optional directory of representative images for latency tests")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--output", type=Path, default=Path("runs/export/benchmark.json"))
    args = parser.parse_args()
    if not args.weights.is_file() or not args.data.is_file():
        parser.error("Both --weights and --data must refer to existing files.")
    if args.imgsz <= 0 or args.warmup < 0 or args.repeats < 1:
        parser.error("imgsz and repeats must be positive; warmup cannot be negative.")
    image_paths = sorted(p for p in args.images.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}) if args.images and args.images.is_dir() else []
    if not image_paths:
        parser.error("--images must point to a directory containing at least one representative image.")
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        parser.error(f"Ultralytics is not installed: {exc}")

    pytorch = YOLO(str(args.weights))
    export_path = Path(pytorch.export(format="onnx", imgsz=args.imgsz, dynamic=False, simplify=False))
    onnx_model = YOLO(str(export_path), task="detect")
    before_metrics = pytorch.val(data=str(args.data.resolve()), split=args.split, imgsz=args.imgsz, plots=True)
    after_metrics = onnx_model.val(data=str(args.data.resolve()), split=args.split, imgsz=args.imgsz, plots=True)
    report = {
        "weights": str(args.weights.resolve()),
        "onnx": str(export_path.resolve()),
        "imgsz": args.imgsz,
        "evaluation_split": args.split,
        "model_size_bytes": {"pytorch": args.weights.stat().st_size, "onnx": export_path.stat().st_size},
        "accuracy_metrics": {"pytorch": before_metrics.results_dict, "onnx": after_metrics.results_dict},
        "latency": {
            "pytorch": _benchmark(pytorch, image_paths, args.warmup, args.repeats),
            "onnx": _benchmark(onnx_model, image_paths, args.warmup, args.repeats),
        },
        "memory_note": "Process peak memory is not measured by this portable script; record device/process memory with the target runtime profiler.",
        "image_count_for_latency": len(image_paths),
        "caveat": "Metrics and speed depend on hardware, runtime, settings and the held-out test data. This script does not guarantee edge-device performance.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    print(json.dumps(report, indent=2, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
