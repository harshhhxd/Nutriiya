"""Send an image to a running API and print the response.

Start the API first:  uvicorn app:app --port 8000
Usage:  python test_api.py sample_images/images.jpg [http://localhost:8000]
"""
import json, mimetypes, sys
import requests

if len(sys.argv) < 2:
    sys.exit("Usage: python test_api.py <image> [base_url]")
path = sys.argv[1]
base = sys.argv[2] if len(sys.argv) > 2 else "http://localhost:8000"

print("health:", requests.get(f"{base}/health", timeout=10).json())
mime = mimetypes.guess_type(path)[0] or "image/jpeg"
with open(path, "rb") as f:
    r = requests.post(f"{base}/analyze-meal", files={"image": (path, f, mime)}, timeout=60)
print("status:", r.status_code)
print(json.dumps(r.json(), indent=2))

# error-handling checks
print("\ntext file  ->", requests.post(f"{base}/analyze-meal", files={"image": ("a.txt", b"hello", "text/plain")}).json())
print("bad image  ->", requests.post(f"{base}/analyze-meal", files={"image": ("a.jpg", b"not an image", "image/jpeg")}).json())
