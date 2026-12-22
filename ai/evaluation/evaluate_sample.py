
"""
Evaluate YOLO on 10 annotated test images using class-aware IoU matching.
This is a diagnostic sample, not a replacement for full test evaluation.
"""

import csv
import json
from pathlib import Path

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    ROOT / "runs" / "road-hazard"
    / "yolo11n-baseline" / "weights" / "best.pt"
)

DATASET = ROOT / "data" / "processed" / "road-hazards"

IMAGE_DIR = DATASET / "images" / "test"
LABEL_DIR = DATASET / "labels" / "test"

OUTPUT_DIR = ROOT / "runs" / "analysis" / "sample_evaluation"

SAMPLE_SIZE = 10
CONFIDENCE = 0.25
IOU_THRESHOLD = 0.50


def calculate_iou(box_a, box_b):

    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    intersection = max(0, ix2 - ix1) * max(0, iy2 - iy1)

    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)

    union = area_a + area_b - intersection

    if union <= 0:
        return 0.0

    return intersection / union


def read_ground_truth(label_path, image_width, image_height):

    boxes = []

    for line in label_path.read_text().splitlines():

        values = line.split()

        if len(values) != 5:
            continue

        class_id = int(float(values[0]))
        cx, cy, bw, bh = map(float, values[1:])

        x1 = (cx - bw / 2) * image_width
        y1 = (cy - bh / 2) * image_height
        x2 = (cx + bw / 2) * image_width
        y2 = (cy + bh / 2) * image_height

        boxes.append({
            "class_id": class_id,
            "box": (x1, y1, x2, y2),
        })

    return boxes


def match_detections(ground_truth, predictions):

    candidates = []

    for gt_index, gt in enumerate(ground_truth):

        for pred_index, pred in enumerate(predictions):

            if gt["class_id"] != pred["class_id"]:
                continue

            overlap = calculate_iou(gt["box"], pred["box"])

            if overlap >= IOU_THRESHOLD:
                candidates.append((overlap, gt_index, pred_index))

    # Highest-IoU matches are considered first.
    candidates.sort(reverse=True)

    matched_gt = set()
    matched_predictions = set()
    matched_ious = []

    for overlap, gt_index, pred_index in candidates:

        if gt_index in matched_gt:
            continue

        if pred_index in matched_predictions:
            continue

        matched_gt.add(gt_index)
        matched_predictions.add(pred_index)
        matched_ious.append(overlap)

    tp = len(matched_gt)
    fp = len(predictions) - tp
    fn = len(ground_truth) - tp

    return tp, fp, fn, matched_ious


def main():

    print("\n========== 10-IMAGE YOLO EVALUATION ==========\n")

    for path in (MODEL_PATH, IMAGE_DIR, LABEL_DIR):
        if not path.exists():
            raise FileNotFoundError(f"Required path not found: {path}")

    # Select the first 10 test images with non-empty labels.
    selected_images = []

    for label_path in sorted(LABEL_DIR.glob("*.txt")):

        if label_path.stat().st_size == 0:
            continue

        image_path = None

        for extension in (".jpg", ".jpeg", ".png"):
            candidate = IMAGE_DIR / (label_path.stem + extension)

            if candidate.is_file():
                image_path = candidate
                break

        if image_path is not None:
            selected_images.append((image_path, label_path))

        if len(selected_images) == SAMPLE_SIZE:
            break

    if not selected_images:
        raise RuntimeError("No annotated test images were found.")

    print("Selected images:", len(selected_images))
    print("Confidence threshold:", CONFIDENCE)
    print("IoU matching threshold:", IOU_THRESHOLD)

    print("\nLoading YOLO model...")
    model = YOLO(str(MODEL_PATH))

    total_tp = 0
    total_fp = 0
    total_fn = 0
    all_matched_ious = []

    image_reports = []

    for index, (image_path, label_path) in enumerate(selected_images, start=1):

        print(f"\n[{index}/{len(selected_images)}] {image_path.name}")

        image = model.predict(
            source=str(image_path),
            imgsz=640,
            conf=CONFIDENCE,
            verbose=False,
        )[0]

        height, width = image.orig_shape

        ground_truth = read_ground_truth(
            label_path,
            width,
            height,
        )

        predictions = []

        if image.boxes is not None:

            for box in image.boxes:

                predictions.append({
                    "class_id": int(box.cls[0].cpu()),
                    "box": tuple(box.xyxy[0].cpu().tolist()),
                })

        tp, fp, fn, matched_ious = match_detections(
            ground_truth,
            predictions,
        )

        total_tp += tp
        total_fp += fp
        total_fn += fn
        all_matched_ious.extend(matched_ious)

        image_reports.append({
            "image": image_path.name,
            "ground_truth": len(ground_truth),
            "predictions": len(predictions),
            "TP": tp,
            "FP": fp,
            "FN": fn,
            "mean_matched_IoU": (
                sum(matched_ious) / len(matched_ious)
                if matched_ious else None
            ),
        })

        print("Ground truth:", len(ground_truth))
        print("Predictions:", len(predictions))
        print(f"TP: {tp} | FP: {fp} | FN: {fn}")

    precision = (
        total_tp / (total_tp + total_fp)
        if total_tp + total_fp else 0.0
    )

    recall = (
        total_tp / (total_tp + total_fn)
        if total_tp + total_fn else 0.0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    mean_iou = (
        sum(all_matched_ious) / len(all_matched_ious)
        if all_matched_ious else None
    )

    report = {
        "evaluation": "10-image diagnostic sample",
        "confidence_threshold": CONFIDENCE,
        "iou_threshold": IOU_THRESHOLD,
        "images_evaluated": len(selected_images),
        "TP": total_tp,
        "FP": total_fp,
        "FN": total_fn,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "mean_matched_iou": mean_iou,
        "per_image": image_reports,
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    json_path = OUTPUT_DIR / "sample_evaluation.json"
    csv_path = OUTPUT_DIR / "sample_evaluation.csv"

    json_path.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8",
    )

    with csv_path.open("w", newline="", encoding="utf-8") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "image",
                "ground_truth",
                "predictions",
                "TP",
                "FP",
                "FN",
                "mean_matched_IoU",
            ],
        )

        writer.writeheader()
        writer.writerows(image_reports)

    print("\n========== FINAL SAMPLE METRICS ==========")
    print("Images evaluated:", len(selected_images))
    print("True positives:", total_tp)
    print("False positives:", total_fp)
    print("False negatives:", total_fn)
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-score: {f1:.4f}")

    if mean_iou is not None:
        print(f"Mean matched IoU: {mean_iou:.4f}")
    else:
        print("Mean matched IoU: No successful matches")

    print("\nReports saved:")
    print(json_path)
    print(csv_path)

    print("\n===========================================")


if __name__ == "__main__":
    main()
