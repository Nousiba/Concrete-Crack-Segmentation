"""Download or unpack the dataset and check it against the split manifests.

    python data/download_dataset.py                       # try to download
    python data/download_dataset.py --archive FILE.zip    # already downloaded

If the automatic download fails, open
https://data.mendeley.com/datasets/jwsn7tfbrp/1, press "Download All" and pass
the saved file with --archive. Dataset: C. F. Ozgenel, 2019, CC BY 4.0,
DOI 10.17632/jwsn7tfbrp.1.
"""
import argparse
import csv
import shutil
import sys
import urllib.request
from pathlib import Path
from zipfile import ZipFile, is_zipfile

ROOT = Path(__file__).resolve().parents[1]
URL = ("https://prod-dcd-datasets-cache-zipfiles.s3.eu-west-1.amazonaws.com/"
       "jwsn7tfbrp-1.zip")
PAGE = "https://data.mendeley.com/datasets/jwsn7tfbrp/1"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def unpack(archive, output):
    """Copy every image under rgb/ or BW/ into output, opening inner zips."""
    copied = 0
    with ZipFile(archive) as bundle:
        for member in bundle.infolist():
            path = Path(member.filename)
            if member.is_dir() or "__MACOSX" in path.parts:
                continue
            if path.suffix.lower() == ".zip":
                inner = output / f"_inner_{path.name}"
                with bundle.open(member) as source, open(inner, "wb") as out:
                    shutil.copyfileobj(source, out)
                copied += unpack(inner, output)
                inner.unlink()
            elif path.suffix.lower() in IMAGE_SUFFIXES:
                folder = path.parent.name.lower()
                if folder not in ("rgb", "bw"):
                    continue
                target = output / ("rgb" if folder == "rgb" else "BW")
                target.mkdir(parents=True, exist_ok=True)
                with bundle.open(member) as source, \
                        open(target / path.name, "wb") as out:
                    shutil.copyfileobj(source, out)
                copied += 1
    return copied


def missing_files(output):
    """Names listed in the two manifests that are absent from output."""
    missing = []
    for manifest in ("development_set.csv", "test_set.csv"):
        with open(ROOT / manifest, newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                for folder, key in (("rgb", "image"), ("BW", "mask")):
                    if not (output / folder / row[key]).is_file():
                        missing.append(f"{folder}/{row[key]}")
    return missing


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--archive", type=Path, default=None)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "data" / "CrackDataset")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    archive = args.archive
    if archive is None:
        archive = args.output / "download.zip"
        print(f"Downloading {URL}")
        try:
            urllib.request.urlretrieve(URL, archive)
        except OSError as error:
            sys.exit(f"Download failed ({error}). Use 'Download All' on "
                     f"{PAGE} and rerun with --archive FILE.zip")
    if not is_zipfile(archive):
        sys.exit(f"Not a zip archive: {archive}")
    print(f"Unpacked {unpack(archive, args.output)} images to {args.output}")

    missing = missing_files(args.output)
    if missing:
        sys.exit(f"{len(missing)} manifest files are missing, for example "
                 f"{missing[:5]}")
    print("Every file listed in the two manifests is present.")


if __name__ == "__main__":
    main()
