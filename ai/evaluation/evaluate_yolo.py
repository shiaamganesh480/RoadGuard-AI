"""Evaluate a checkpoint on a named, pre-defined dataset split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--project", type=Path, default=Path("runs/evaluation"))
    args = parser.parse_args()
    if not args.weights.is_file():
        parser.error(f"Checkpoint not found: {args.weights}")
    if not args.data.is_file():
        parser.error(f"Dataset YAML not found: {args.data}")
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        parser.error(f"Ultralytics is not installed: {exc}")
    model = YOLO(str(args.weights))
    results = model.val(data=str(args.data.resolve()), split=args.split, project=str(args.project.resolve()), plots=True)
    report = {"weights": str(args.weights.resolve()), "data": str(args.data.resolve()), "split": args.split, "metrics": results.results_dict}
    args.project.mkdir(parents=True, exist_ok=True)
    report_path = args.project / f"{args.weights.stem}_{args.split}_metrics.json"
    report_path.write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    print(json.dumps(report, indent=2, default=float))
    print(f"Metrics saved to {report_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
