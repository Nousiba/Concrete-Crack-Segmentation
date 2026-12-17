#!/usr/bin/env python3
"""Download the public CSE281 concrete-crack dataset from Mendeley Data.

Usage:
    python data/download_dataset.py
    python data/download_dataset.py --output data/raw

The raw dataset is not committed to Git. The script uses Python's standard
library and safely extracts the published archive.
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

DATASET_ID = "jwsn7tfbrp"
DATASET_VERSION = 1
API_URL = (
    f"https://api.data.mendeley.com/datasets/{DATASET_ID}"
    f"?version={DATASET_VERSION}"
)
FALLBACK_URL = (
    f"https://data.mendeley.com/datasets/{DATASET_ID}/{DATASET_VERSION}"
)


def get_download_url() -> str:
    request = urllib.request.Request(
        API_URL,
        headers={"Accept": "application/vnd.mendeley-public-dataset.1+json"},
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        metadata = json.loads(response.read().decode("utf-8"))

    candidates = []
    for item in metadata.get("files", []):
        details = item.get("content_details") or {}
        url = details.get("download_url")
        name = item.get("filename", "")
        if url:
            candidates.append((name, url))

    zip_files = [(name, url) for name, url in candidates
                 if name.lower().endswith(".zip")]
    if len(zip_files) == 1:
        return zip_files[0][1]
    if len(candidates) == 1:
        return candidates[0][1]
    if not candidates:
        raise RuntimeError(
            "Mendeley returned no direct file URLs. Download the archive "
            f"manually from {FALLBACK_URL}"
        )
    names = ", ".join(name or "(unnamed file)" for name, _ in candidates)
    raise RuntimeError(
        "The dataset exposes multiple files and no unique archive: " + names
        + f". Download the archive manually from {FALLBACK_URL}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/raw"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    archive = args.output / "mendeley_dataset.zip"

    try:
        url = get_download_url()
        request = urllib.request.Request(
            url, headers={"User-Agent": "CSE281-course-project/1.0"}
        )
        with urllib.request.urlopen(request, timeout=180) as response:
            archive.write_bytes(response.read())

        if not zipfile.is_zipfile(archive):
            archive.unlink(missing_ok=True)
            raise RuntimeError("Downloaded file is not a ZIP archive.")

        with zipfile.ZipFile(archive) as zf:
            root = args.output.resolve()
            for member in zf.infolist():
                target = (args.output / member.filename).resolve()
                if target != root and root not in target.parents:
                    raise RuntimeError("Unsafe path in dataset archive.")
            zf.extractall(args.output)

        print(f"Dataset extracted to: {args.output.resolve()}")
        print("Expected folders: rgb/ and BW/.")
        print("Keep the repository's split manifests unchanged.")
        return 0
    except (urllib.error.URLError, TimeoutError, ValueError, OSError,
            zipfile.BadZipFile, RuntimeError, json.JSONDecodeError) as exc:
        print(f"Dataset download failed: {exc}", file=sys.stderr)
        print(f"Manual download: {FALLBACK_URL}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
