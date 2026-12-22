
import os
import zipfile

zip_path = "data/source/RDD2022_India.zip"
output_dir = "data/source/RDD2022_India"

os.makedirs(output_dir, exist_ok=True)

print("Extracting RDD2022 India dataset...")

with zipfile.ZipFile(zip_path, "r") as archive:
    files = archive.namelist()
    total = len(files)

    for index, filename in enumerate(files, 1):
        archive.extract(filename, output_dir)

        if index % 500 == 0:
            print(f"Extracted {index}/{total} files")

print("\nExtraction completed!")

print("Dataset location:", output_dir)
print("Total archive entries:", total)
