import requests
import struct

URL = "https://ndownloader.figshare.com/files/38030910"
OFFSET = 609341032

r = requests.get(
    URL,
    headers={"Range": f"bytes={OFFSET}-{OFFSET + 29}"},
    timeout=60
)

print("HTTP:", r.status_code)
print("Received:", len(r.content))

header = struct.unpack("<4s5H3I2H", r.content)

print("ZIP signature:", header[0])
print("Compression method:", header[3])
print("Compressed size:", header[7])
print("Uncompressed size:", header[8])
print("Filename length:", header[9])
print("Extra field length:", header[10])