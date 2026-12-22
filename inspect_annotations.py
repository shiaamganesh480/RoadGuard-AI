
import zipfile
import xml.etree.ElementTree as ET
from collections import Counter

zip_path = "data/source/RDD2022_India.zip"

counts = Counter()
samples = {}

with zipfile.ZipFile(zip_path) as z:
    files = [
        name for name in z.namelist()
        if name.startswith("India/train/annotations/xmls/")
        and name.endswith(".xml")
    ]

    print("XML files:", len(files))

    for filename in files:
        root = ET.fromstring(z.read(filename))

        for obj in root.findall("object"):
            name = obj.findtext("name", "UNKNOWN")
            counts[name] += 1
            samples.setdefault(name, filename)

print("\nANNOTATION CLASS COUNTS")

for name, count in counts.most_common():
    print(f"{name}: {count}")
    print(f"  Example: {samples[name]}")

print("\nTotal annotated objects:", sum(counts.values()))
