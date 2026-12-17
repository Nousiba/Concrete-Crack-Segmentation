#!/usr/bin/env python3
"""Prepare the public CSE281 concrete-crack dataset from a manual download.

Dataset: Concrete Crack Segmentation (Caglar Firat Ozgenel), Mendeley Data.
Record:  https://data.mendeley.com/datasets/jwsn7tfbrp/1
DOI:     10.17632/jwsn7tfbrp.1

Mendeley does not serve this record to anonymous scripted clients: the public
API and the file endpoints answer 401/403 without an account token. This
script therefore downloads nothing by itself and does not pretend to. What it
does:

* ``--archive PATH`` unpacks a dataset ZIP that you downloaded in a browser
  from the record page into ``--output``, refusing entries that would escape
  that directory.
* ``--check`` reports what is in ``--output``: how many ``rgb/`` images and
  ``BW/`` masks are present, which images have no mask, and which masks have
  no image.
* With no arguments it prints the manual download steps and exits cleanly.

Usage:
    python data/download_dataset.py
    python data/download_dataset.py --archive ~/Downloads/jwsn7tfbrp.zip
    python data/download_dataset.py --check
"""
from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

DATASET_PAGE = "https://data.mendeley.com/datasets/jwsn7tfbrp/1"
DATASET_DOI = "10.17632/jwsn7tfbrp.1"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

MANUAL_STEPS = f"""\
Mendeley does not allow anonymous scripted downloads of this dataset, so the
archive has to be fetched once by hand:

  1. Open the record page: {DATASET_PAGE}
     (DOI: {DATASET_DOI}, licence CC BY 4.0)
  2. Click "Download all" and save the ZIP file.
  3. Unpack it with this script:
       python data/download_dataset.py --archive path/to/downloaded.zip
  4. Check the result at any time:
       python data/download_dataset.py --check

The raw images are not committed to Git; only the split manifests are.
"""


def unpack_archive(archive_path: Path, output: Path) -> int:
    """Extract *archive_path* into *output* and return the number of files."""
    if not archive_path.is_file():
        raise SystemExit(f"Archive not found: {archive_path}")
    if not zipfile.is_zipfile(archive_path):
        raise SystemExit(f"Not a ZIP archive: {archive_path}")
    output.mkdir(parents=True, exist_ok=True)
    root = output.resolve()
    with zipfile.ZipFile(archive_path) as archive:
        members = archive.infolist()
        for member in members:
            target = (output / member.filename).resolve()
            if target != root and root not in target.parents:
                raise SystemExit(
                    f"Refusing to extract outside {root}: {member.filename}"
                )
        archive.extractall(output)
    return len([member for member in members if not member.is_dir()])


def find_dataset_root(root: Path) -> Path | None:
    """Return the first directory under *root* that holds rgb/ and BW/."""
    candidates = [root]
    candidates.extend(sorted(path for path in root.rglob("*") if path.is_dir()))
    for candidate in candidates:
        if (candidate / "rgb").is_dir() and (candidate / "BW").is_dir():
            return candidate
    return None


def list_folder(folder: Path) -> dict[str, str]:
    """Map each image stem in *folder* to its file name."""
    if not folder.is_dir():
        return {}
    return {
        path.stem: path.name
        for path in sorted(folder.iterdir())
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    }


def check_manifest(root: Path) -> int:
    """Report rgb/BW counts and the pairs that are missing, return an exit code."""
    dataset = find_dataset_root(root)
    if dataset is None:
        print(f"No rgb/ and BW/ folders found under {root}.", file=sys.stderr)
        print(MANUAL_STEPS, file=sys.stderr)
        return 1
    images = list_folder(dataset / "rgb")
    masks = list_folder(dataset / "BW")
    missing_masks = sorted(set(images) - set(masks))
    missing_images = sorted(set(masks) - set(images))
    print(f"Dataset root: {dataset}")
    print(f"rgb/ images: {len(images)}")
    print(f"BW/ masks: {len(masks)}")
    print(f"Matching pairs: {len(set(images) & set(masks))}")
    print(f"Images without a mask ({len(missing_masks)}):")
    for stem in missing_masks:
        print(f"  {images[stem]}")
    print(f"Masks without an image ({len(missing_images)}):")
    for stem in missing_images:
        print(f"  {masks[stem]}")
    if not images or not masks:
        print("Nothing to match: check that the archive was unpacked.", file=sys.stderr)
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Unpack and check a manually downloaded copy of the dataset.",
        epilog=f"Dataset page: {DATASET_PAGE}",
    )
    parser.add_argument(
        "--archive",
        type=Path,
        help="ZIP file downloaded from the dataset page",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/raw"),
        help="directory to unpack into (default: data/raw)",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="report rgb/BW counts and missing pairs under --output, then exit",
    )
    args = parser.parse_args(argv)

    if args.archive is not None:
        count = unpack_archive(args.archive, args.output)
        print(f"Unpacked {count} file(s) into {args.output.resolve()}")
        return check_manifest(args.output)
    if args.check:
        return check_manifest(args.output)
    print(MANUAL_STEPS)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
