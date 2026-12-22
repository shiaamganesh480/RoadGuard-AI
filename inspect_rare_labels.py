
import zipfile
import xml.etree.ElementTree as ET

zip_path = "data/source/RDD2022_India.zip"

wanted = {"D01", "D11", "D43", "D44", "D50", "D0w0"}
shown = set()

with zipfile.ZipFile(zip_path) as z:
    files = [
        f for f in z.namelist()
        if f.startswith("India/train/annotations/xmls/")
        and f.endswith(".xml")
    ]

    for filename in files:
        root = ET.fromstring(z.read(filename))

        for obj in root.findall("object"):
            name = obj.findtext("name", "UNKNOWN")

            if name in wanted and name not in shown:
                print("\nLABEL:", name)
                print("FILE:", filename)
                print(ET.tostring(obj, encoding="unicode"))
                shown.add(name)

        if shown == wanted:
            break
