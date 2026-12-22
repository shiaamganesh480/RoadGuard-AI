"""Train and validate a YOLO road-hazard detector from explicit config."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml


def train(config_path: Path) -> Path:
    # Keep the optional heavyweight runtime import out of config/help paths.
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("Ultralytics is not installed. Install ai/requirements.txt and the matching PyTorch wheel.") from exc

    config_path = config_path.resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("Training config must be a YAML mapping.")
    required = ("model", "data", "project", "name", "epochs", "imgsz", "seed")
    missing = [key for key in required if key not in config]
    if missing:
        raise ValueError(f"Missing training config keys: {', '.join(missing)}")
    data_path = (config_path.parent / config["data"]).resolve()
    if not data_path.is_file():
        raise FileNotFoundError(f"Prepared dataset YAML not found: {data_path}")
    dataset = yaml.safe_load(data_path.read_text(encoding="utf-8"))
    if not isinstance(dataset, dict) or not dataset.get("names"):
        raise ValueError("Dataset YAML must define non-empty class names.")
    for split in ("train", "val", "test"):
        split_value = dataset.get(split)
        if split_value is None:
            raise ValueError(f"Dataset YAML is missing the required '{split}' split.")
        split_path = Path(split_value)
        if not split_path.is_absolute():
            split_path = Path(dataset.get("path", data_path.parent)) / split_path
        if not split_path.exists():
            raise FileNotFoundError(f"Dataset {split} path not found: {split_path.resolve()}")

    model = YOLO(str(config["model"]))
    train_args = {key: config[key] for key in (
        "epochs", "imgsz", "batch", "seed", "device", "workers", "patience", "cache", "plots"
    ) if key in config and config[key] is not None}
    project = (config_path.parent / config["project"]).resolve()
    result = model.train(data=str(data_path), project=str(project), name=str(config["name"]), **train_args)
    best = Path(result.save_dir) / "weights" / "best.pt"
    if not best.is_file():
        raise RuntimeError(f"Training completed without best checkpoint at expected path: {best}")
    # Validation metrics and plots are persisted by Ultralytics in the run directory.
    validation = YOLO(str(best)).val(data=str(data_path), split="val", plots=True)
    print(f"Best checkpoint: {best}")
    print(f"Validation metrics: {validation.results_dict}")
    return best


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    checkpoint = train(args.config)
    print(f"Saved best checkpoint: {checkpoint}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
