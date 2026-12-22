
import os
import requests
import time

URL = "https://ndownloader.figshare.com/files/38030910"

START = 609341079
SIZE = 526709145
END = START + SIZE - 1

OUTPUT_DIR = "data/source"
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "RDD2022_India.zip")

os.makedirs(OUTPUT_DIR, exist_ok=True)

downloaded = (
    os.path.getsize(OUTPUT_FILE)
    if os.path.exists(OUTPUT_FILE)
    else 0
)

print("Already downloaded:", downloaded, "bytes")

if downloaded > SIZE:
    raise RuntimeError("Existing file is larger than expected.")

if downloaded == SIZE:
    print("Download is already complete!")
    raise SystemExit

while downloaded < SIZE:
    current_start = START + downloaded

    headers = {
        "Range": f"bytes={current_start}-{END}"
    }

    print("\nRequesting from byte:", current_start)

    try:
        with requests.get(
            URL,
            headers=headers,
            stream=True,
            timeout=(30, 120)
        ) as response:

            if response.status_code != 206:
                raise RuntimeError(
                    f"Unexpected HTTP status: {response.status_code}"
                )

            expected_range = f"bytes {current_start}-{END}/"
            content_range = response.headers.get("Content-Range", "")

            if not content_range.startswith(expected_range):
                raise RuntimeError(
                    f"Unexpected Content-Range: {content_range}"
                )

            with open(OUTPUT_FILE, "ab") as file:
                for chunk in response.iter_content(
                    chunk_size=256 * 1024
                ):
                    if chunk:
                        file.write(chunk)
                        downloaded += len(chunk)

                        percent = downloaded / SIZE * 100
                        print(
                            f"\rProgress: {percent:.1f}% "
                            f"({downloaded:,}/{SIZE:,} bytes)",
                            end=""
                        )

        print("\nConnection completed.")

    except (requests.RequestException, OSError) as error:
        print("\nConnection interrupted:", error)
        time.sleep(3)
        downloaded = os.path.getsize(OUTPUT_FILE)
        print("Resuming from:", downloaded)

if os.path.getsize(OUTPUT_FILE) != SIZE:
    raise RuntimeError("Final file size mismatch.")

print("\nDownload complete!")
print("File:", OUTPUT_FILE)
print("Size:", os.path.getsize(OUTPUT_FILE), "bytes")
