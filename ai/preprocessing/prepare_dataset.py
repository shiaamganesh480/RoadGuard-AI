"""Validate a COCO-style detection dataset and convert mapped labels to YOLO."""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import yaml
from PIL import Image, UnidentifiedImageError


class DatasetError(ValueError):
    """Raised when configuration or annotations are invalid."""


def _load_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise DatasetError("Configuration must be a YAML mapping.")
    for key in ("source_root", "annotation_file", "output_root", "classes", "source_mappings"):
        if key not in config:
            raise DatasetError(f"Missing required configuration key: {key}")
    if not isinstance(config["classes"], list) or not config["classes"]:
        raise DatasetError("classes must be a non-empty ordered list.")
    if len(set(config["classes"])) != len(config["classes"]):
        raise DatasetError("classes contains duplicate names.")
    if not isinstance(config["source_mappings"], dict):
        raise DatasetError("source_mappings must map source category names to canonical classes.")
    ratios = config.get("split_ratios", {"train": 0.7, "val": 0.15, "test": 0.15})
    if set(ratios) != {"train", "val", "test"} or any(float(v) <= 0 for v in ratios.values()):
        raise DatasetError("split_ratios must define positive train, val, and test ratios.")
    if abs(sum(float(v) for v in ratios.values()) - 1.0) > 1e-6:
        raise DatasetError("split_ratios must sum to 1.")
    config["split_ratios"] = {k: float(v) for k, v in ratios.items()}
    return config


def _split_groups(images: list[dict[str, Any]], group_key: str, ratios: dict[str, float], seed: int) -> dict[str, list[dict[str, Any]]]:
    """Assign whole sequences/groups to splits, then greedily balance image counts."""
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for image in images:
        group = image.get(group_key) or image.get("video_id") or f"image:{image['id']}"
        groups[str(group)].append(image)
    if len(groups) < 3:
        raise DatasetError("At least three independent image groups are required to form train/val/test splits without splitting a group.")
    names = list(groups)
    random.Random(seed).shuffle(names)
    names.sort(key=lambda n: len(groups[n]), reverse=True)
    output: dict[str, list[dict[str, Any]]] = {name: [] for name in ratios}
    totals = Counter()
    targets = {name: len(images) * ratio for name, ratio in ratios.items()}
    # Seed all splits before balancing, avoiding empty partitions when there are >= 3 groups.
    split_names = list(ratios)
    for index, name in enumerate(names):
        if index < min(len(split_names), len(names)):
            chosen = split_names[index]
        else:
            chosen = max(ratios, key=lambda split: (targets[split] - totals[split], ratios[split]))
        output[chosen].extend(groups[name])
        totals[chosen] += len(groups[name])
    return output


def prepare(config_path: Path) -> dict[str, Any]:
    config_path = config_path.resolve()
    config = _load_config(config_path)
    root = (config_path.parent / config["source_root"]).resolve()
    annotation_path = (config_path.parent / config["annotation_file"]).resolve()
    output_root = (config_path.parent / config["output_root"]).resolve()
    if output_root == root or output_root.is_relative_to(root) or root.is_relative_to(output_root):
        raise DatasetError("output_root and source_root must be separate, non-nested directories.")
    if not root.is_dir():
        raise DatasetError(f"Source dataset directory does not exist: {root}")
    if not annotation_path.is_file():
        raise DatasetError(f"Annotation file does not exist: {annotation_path}")
    try:
        coco = json.loads(annotation_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise DatasetError(f"Could not parse annotation JSON: {exc}") from exc
    for key in ("images", "annotations", "categories"):
        if not isinstance(coco.get(key), list):
            raise DatasetError(f"Annotation JSON must contain a '{key}' list.")

    classes = config["classes"]
    class_ids = {name: index for index, name in enumerate(classes)}
    categories = {item.get("id"): item.get("name") for item in coco["categories"]}
    mapping = config["source_mappings"]
    unknown_targets = sorted(set(mapping.values()) - set(class_ids))
    if unknown_targets:
        raise DatasetError(f"Mappings target unknown canonical classes: {unknown_targets}")
    category_map = {category_id: class_ids[target] for category_id, name in categories.items() if (target := mapping.get(name))}
    unsupported_categories = sorted(name for name in categories.values() if name not in mapping)

    by_image: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    for annotation in coco["annotations"]:
        by_image[annotation.get("image_id")].append(annotation)
    images = coco["images"]
    id_set = {image.get("id") for image in images}
    if None in id_set or len(id_set) != len(images):
        raise DatasetError("Every image needs a unique id.")
    dangling = sum(1 for ann in coco["annotations"] if ann.get("image_id") not in id_set)

    valid: list[tuple[dict[str, Any], Path]] = []
    corrupt: list[str] = []
    missing: list[str] = []
    for image in images:
        filename = image.get("file_name")
        if not isinstance(filename, str) or not filename:
            raise DatasetError(f"Image {image['id']} has no file_name.")
        source = (root / filename).resolve()
        if not source.is_relative_to(root):
            raise DatasetError(f"Image path escapes source_root: {filename}")
        if not source.is_file():
            missing.append(filename)
            continue
        try:
            with Image.open(source) as img:
                img.verify()
        except (UnidentifiedImageError, OSError, ValueError):
            corrupt.append(filename)
            continue
        valid.append((image, source))

    if not valid:
        raise DatasetError("No valid image files remain after validation.")
    split_images = _split_groups(
        [image for image, _ in valid], config.get("image_group_key", "sequence_id"),
        config["split_ratios"], int(config.get("seed", 2026)),
    )
    source_lookup = {image["id"]: source for image, source in valid}
    image_width = {image["id"]: int(image.get("width", 0)) for image, _ in valid}
    image_height = {image["id"]: int(image.get("height", 0)) for image, _ in valid}
    # Verify annotation dimensions match files rather than trusting stale metadata.
    for image, source in valid:
        with Image.open(source) as img:
            width, height = img.size
        if image_width[image["id"]] not in (0, width) or image_height[image["id"]] not in (0, height):
            raise DatasetError(f"Annotation dimensions disagree with image file: {image['file_name']}")
        image_width[image["id"]] = width
        image_height[image["id"]] = height

    output_root.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "source_root": str(root), "annotation_file": str(annotation_path),
        "classes": classes, "source_mappings": mapping,
        "unsupported_source_categories": unsupported_categories,
        "missing_files": sorted(missing), "corrupt_files": sorted(corrupt),
        "dangling_annotations": dangling, "invalid_boxes": 0,
        "unmapped_annotations": 0, "split_counts": {}, "seed": int(config.get("seed", 2026)),
    }
    for split, split_list in split_images.items():
        image_dir = output_root / "images" / split
        label_dir = output_root / "labels" / split
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        for image in split_list:
            image_id = image["id"]
            source = source_lookup[image_id]
            # Stable unique output names avoid collisions between source folders.
            stem = f"{image_id}_{Path(image['file_name']).stem}"
            target_image = image_dir / f"{stem}{source.suffix.lower()}"
            target_label = label_dir / f"{stem}.txt"
            shutil.copy2(source, target_image)
            width, height = image_width[image_id], image_height[image_id]
            rows: list[str] = []
            for annotation in by_image.get(image_id, []):
                category = annotation.get("category_id")
                if category not in category_map:
                    report["unmapped_annotations"] += 1
                    continue
                bbox = annotation.get("bbox")
                if not isinstance(bbox, list) or len(bbox) != 4:
                    report["invalid_boxes"] += 1
                    continue
                try:
                    x, y, box_width, box_height = map(float, bbox)
                except (TypeError, ValueError):
                    report["invalid_boxes"] += 1
                    continue
                if width <= 0 or height <= 0 or box_width <= 0 or box_height <= 0 or x < 0 or y < 0 or x + box_width > width or y + box_height > height:
                    report["invalid_boxes"] += 1
                    continue
                x_center = (x + box_width / 2) / width
                y_center = (y + box_height / 2) / height
                rows.append(f"{category_map[category]} {x_center:.6f} {y_center:.6f} {box_width / width:.6f} {box_height / height:.6f}")
            target_label.write_text("\n".join(rows) + ("\n" if rows else ""), encoding="utf-8")
        report["split_counts"][split] = len(split_list)

    dataset_yaml = {"path": str(output_root), "train": "images/train", "val": "images/val", "test": "images/test", "names": {i: name for i, name in enumerate(classes)}}
    with (output_root / "data.yaml").open("w", encoding="utf-8") as stream:
        yaml.safe_dump(dataset_yaml, stream, sort_keys=False)
    (output_root / "preparation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="YAML dataset adapter/config path")
    args = parser.parse_args()
    try:
        report = prepare(args.config)
    except (DatasetError, OSError) as exc:
        print(f"Dataset preparation failed: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
