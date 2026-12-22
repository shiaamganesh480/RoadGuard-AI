
import os
import random
import shutil
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from PIL import Image

# ---------------- CONFIGURATION ----------------

ROOT = Path("data/source/RDD2022_India/India")
IMAGE_DIR = ROOT / "train/images"
XML_DIR = ROOT / "train/annotations/xmls"

OUTPUT = Path("data/processed/road-hazards")

SEED = 2026
GROUP_SIZE = 100

CLASSES = ["D00", "D10", "D20", "D40"]
CLASS_TO_ID = {name: i for i, name in enumerate(CLASSES)}

SPLITS = {
    "train": 0.70,
    "val": 0.15,
    "test": 0.15
}

# ---------------- HELPERS ----------------

def get_group(filename):
    # Group consecutive numbered frames in blocks of 100.
    number = int(Path(filename).stem.split("_")[-1])
    return number // GROUP_SIZE


def convert_annotation(xml_path, width, height):
    root = ET.parse(xml_path).getroot()
    lines = []
    counts = Counter()
    excluded = Counter()
    invalid = 0

    for obj in root.findall("object"):
        name = obj.findtext("name", "UNKNOWN")

        if name not in CLASS_TO_ID:
            excluded[name] += 1
            continue

        box = obj.find("bndbox")
        if box is None:
            invalid += 1
            continue

        try:
            xmin = float(box.findtext("xmin"))
            ymin = float(box.findtext("ymin"))
            xmax = float(box.findtext("xmax"))
            ymax = float(box.findtext("ymax"))

            if not (
                0 <= xmin < xmax <= width
                and 0 <= ymin < ymax <= height
            ):
                invalid += 1
                continue

            x_center = ((xmin + xmax) / 2) / width
            y_center = ((ymin + ymax) / 2) / height
            box_width = (xmax - xmin) / width
            box_height = (ymax - ymin) / height

            class_id = CLASS_TO_ID[name]

            lines.append(
                f"{class_id} {x_center:.6f} "
                f"{y_center:.6f} {box_width:.6f} "
                f"{box_height:.6f}"
            )

            counts[name] += 1

        except (TypeError, ValueError):
            invalid += 1

    return lines, counts, excluded, invalid


# ---------------- COLLECT IMAGES ----------------

random.seed(SEED)

images = sorted(
    p for p in IMAGE_DIR.iterdir()
    if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
)

groups = {}

for image_path in images:
    group = get_group(image_path.name)
    groups.setdefault(group, []).append(image_path)

group_ids = list(groups)
random.shuffle(group_ids)

total_groups = len(group_ids)
train_end = int(total_groups * SPLITS["train"])
val_end = train_end + int(total_groups * SPLITS["val"])

group_split = {}

for group in group_ids[:train_end]:
    group_split[group] = "train"

for group in group_ids[train_end:val_end]:
    group_split[group] = "val"

for group in group_ids[val_end:]:
    group_split[group] = "test"

# ---------------- PREPARE OUTPUT ----------------

if OUTPUT.exists():
    raise RuntimeError(
        f"Output already exists: {OUTPUT}. "
        "Rename or remove it before preparing again."
    )

for split in SPLITS:
    (OUTPUT / "images" / split).mkdir(parents=True, exist_ok=True)
    (OUTPUT / "labels" / split).mkdir(parents=True, exist_ok=True)

class_totals = Counter()
excluded_totals = Counter()
split_images = Counter()
empty_labels = Counter()
invalid_boxes = 0

# ---------------- CONVERT ----------------

print("Preparing YOLO dataset...")

for index, image_path in enumerate(images, 1):
    split = group_split[get_group(image_path.name)]

    xml_path = XML_DIR / f"{image_path.stem}.xml"

    if not xml_path.exists():
        raise FileNotFoundError(f"Missing XML: {xml_path}")

    with Image.open(image_path) as img:
        width, height = img.size
        img.verify()

    lines, counts, excluded, invalid = convert_annotation(
        xml_path, width, height
    )

    image_out = OUTPUT / "images" / split / image_path.name
    label_out = OUTPUT / "labels" / split / f"{image_path.stem}.txt"

    shutil.copy2(image_path, image_out)

    with open(label_out, "w", encoding="utf-8") as file:
        file.write("\n".join(lines))

    class_totals.update(counts)
    excluded_totals.update(excluded)
    split_images[split] += 1
    invalid_boxes += invalid

    if not lines:
        empty_labels[split] += 1

    if index % 500 == 0:
        print(f"Processed {index}/{len(images)} images")

# ---------------- DATASET YAML ----------------

yaml_path = OUTPUT / "data.yaml"

with open(yaml_path, "w", encoding="utf-8") as file:
    file.write(f"path: {OUTPUT.resolve().as_posix()}\n")
    file.write("train: images/train\n")
    file.write("val: images/val\n")
    file.write("test: images/test\n")
    file.write("names:\n")

    for class_id, name in enumerate(CLASSES):
        display = {
            "D00": "longitudinal_crack",
            "D10": "transverse_crack",
            "D20": "alligator_crack",
            "D40": "pothole"
        }[name]

        file.write(f"  {class_id}: {display}\n")

# ---------------- REPORT ----------------

print("\n===== PREPARATION COMPLETE =====")
print("Total source images:", len(images))
print("Total groups:", total_groups)

for split in SPLITS:
    print(f"{split} images:", split_images[split])
    print(f"{split} empty labels:", empty_labels[split])

print("\nClass object totals:")

for name in CLASSES:
    print(name, ":", class_totals[name])

print("\nExcluded object totals:")

for name, count in sorted(excluded_totals.items()):
    print(name, ":", count)

print("\nInvalid boxes:", invalid_boxes)
print("YOLO YAML:", yaml_path)
print("Output:", OUTPUT)
print("\nRemember: group-based splitting is only an approximation.")
