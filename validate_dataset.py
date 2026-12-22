
import os
import xml.etree.ElementTree as ET
from collections import Counter
from PIL import Image

ROOT = "data/source/RDD2022_India/India"

IMAGE_DIR = os.path.join(ROOT, "train", "images")
XML_DIR = os.path.join(ROOT, "train", "annotations", "xmls")

VALID_CLASSES = {"D00", "D10", "D20", "D40"}

images = [
    f for f in os.listdir(IMAGE_DIR)
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
]

xml_files = [
    f for f in os.listdir(XML_DIR)
    if f.lower().endswith(".xml")
]

image_names = {os.path.splitext(f)[0] for f in images}
xml_names = {os.path.splitext(f)[0] for f in xml_files}

missing_xml = image_names - xml_names
missing_images = xml_names - image_names

class_counts = Counter()
invalid_boxes = 0
invalid_xml = 0
valid_images = 0

for filename in images:
    image_path = os.path.join(IMAGE_DIR, filename)
    xml_path = os.path.join(
        XML_DIR,
        os.path.splitext(filename)[0] + ".xml"
    )

    if not os.path.exists(xml_path):
        continue

    try:
        with Image.open(image_path) as img:
            width, height = img.size
            img.verify()

        root = ET.parse(xml_path).getroot()

        for obj in root.findall("object"):
            label = obj.findtext("name", "UNKNOWN")

            if label not in VALID_CLASSES:
                continue

            box = obj.find("bndbox")

            if box is None:
                invalid_boxes += 1
                continue

            xmin = float(box.findtext("xmin", "0"))
            ymin = float(box.findtext("ymin", "0"))
            xmax = float(box.findtext("xmax", "0"))
            ymax = float(box.findtext("ymax", "0"))

            if not (
                0 <= xmin < xmax <= width
                and 0 <= ymin < ymax <= height
            ):
                invalid_boxes += 1
                continue

            class_counts[label] += 1

        valid_images += 1

    except Exception as error:
        invalid_xml += 1
        print("Problem:", filename, error)

print("\n===== DATASET VALIDATION =====")
print("Training images:", len(images))
print("XML annotations:", len(xml_files))
print("Missing XML:", len(missing_xml))
print("Missing images:", len(missing_images))
print("Successfully inspected images:", valid_images)
print("Invalid XML/images:", invalid_xml)
print("Invalid bounding boxes:", invalid_boxes)

print("\n===== FOUR BASELINE CLASSES =====")

for label in sorted(VALID_CLASSES):
    print(label, ":", class_counts[label])

print("Total selected objects:", sum(class_counts.values()))
