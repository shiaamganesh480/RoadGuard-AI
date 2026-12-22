
from pathlib import Path
from collections import Counter

ROOT = Path("data/processed/road-hazards")

SPLITS = ["train", "val", "test"]

CLASS_NAMES = {
    0: "longitudinal_crack",
    1: "transverse_crack",
    2: "alligator_crack",
    3: "pothole"
}

errors = []
total_images = 0
total_objects = 0

for split in SPLITS:
    image_dir = ROOT / "images" / split
    label_dir = ROOT / "labels" / split

    images = [
        p for p in image_dir.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    ]

    labels = list(label_dir.glob("*.txt"))

    image_stems = {p.stem for p in images}
    label_stems = {p.stem for p in labels}

    missing_labels = image_stems - label_stems
    extra_labels = label_stems - image_stems

    class_counts = Counter()
    empty_count = 0
    object_count = 0

    for label_file in labels:
        lines = label_file.read_text(encoding="utf-8").strip()

        if not lines:
            empty_count += 1
            continue

        for line_number, line in enumerate(lines.splitlines(), 1):
            values = line.split()

            if len(values) != 5:
                errors.append(
                    f"{label_file}: invalid field count"
                )
                continue

            try:
                class_id = int(values[0])
                x, y, w, h = map(float, values[1:])
            except ValueError:
                errors.append(f"{label_file}: invalid values")
                continue

            if class_id not in CLASS_NAMES:
                errors.append(f"{label_file}: invalid class ID")
                continue

            if not (
                0 <= x <= 1
                and 0 <= y <= 1
                and 0 < w <= 1
                and 0 < h <= 1
                and x - w / 2 >= -1e-6
                and x + w / 2 <= 1 + 1e-6
                and y - h / 2 >= -1e-6
                and y + h / 2 <= 1 + 1e-6
            ):
                errors.append(f"{label_file}: invalid coordinates")
                continue

            class_counts[class_id] += 1
            object_count += 1

    print(f"\n===== {split.upper()} =====")
    print("Images:", len(images))
    print("Labels:", len(labels))
    print("Missing labels:", len(missing_labels))
    print("Extra labels:", len(extra_labels))
    print("Empty labels:", empty_count)
    print("Objects:", object_count)

    for class_id, name in CLASS_NAMES.items():
        print(f"{name}: {class_counts[class_id]}")

    if missing_labels or extra_labels:
        errors.append(f"{split}: image/label mismatch")

    total_images += len(images)
    total_objects += object_count

print("\n===== FINAL RESULT =====")
print("Total images:", total_images)
print("Total objects:", total_objects)
print("Errors:", len(errors))

for error in errors[:20]:
    print("ERROR:", error)

if not errors and total_images == 7706 and total_objects == 6831:
    print("\nYOLO DATASET VALIDATION PASSED!")
else:
    print("\nVALIDATION NEEDS ATTENTION!")
