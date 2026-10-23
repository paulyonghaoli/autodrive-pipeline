"""Create the benchmark bucket on the local S3 store. Idempotent; run by `make s3-up`."""

import os
import time

import boto3
from dotenv import load_dotenv

load_dotenv()

s3 = boto3.client(
    "s3",
    endpoint_url=os.environ.get("S3_ENDPOINT_URL", "http://localhost:8333"),
    aws_access_key_id=os.environ.get("S3_ACCESS_KEY", "autodrive"),
    aws_secret_access_key=os.environ.get("S3_SECRET_KEY", "autodrive-local-dev"),
)
bucket = os.environ.get("S3_BUCKET", "autodrive")

# The server takes a few seconds to come up after `docker compose up -d`
for attempt in range(30):
    try:
        existing = {b["Name"] for b in s3.list_buckets()["Buckets"]}
        break
    except Exception:  # noqa: BLE001 -- any error while the server boots means retry
        time.sleep(1)
else:
    raise SystemExit("S3 store not reachable; check `docker compose logs s3`")

if bucket not in existing:
    s3.create_bucket(Bucket=bucket)
print(f"bucket '{bucket}' ready")
