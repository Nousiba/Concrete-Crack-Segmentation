#!/usr/bin/env python3
"""Extract the 20 worst-case failure panels from experiments/Experiments.zip.

The panels in ``experiments/failure_examples/`` are the visual evidence behind
the failure analysis: one PNG per image, named after the image it shows
(``01_032.jpg.png`` and so on), plus ``stage_metrics.csv``. They are NOT the
report figures. The report figures are committed separately under
``report/figures/`` and this script never writes there.

The panels are already committed, so this script is only needed when working
from ``experiments/Experiments.zip`` alone. It copies the archived files into
``experiments/failure_examples/``, leaves existing files untouched and
recomputes nothing.

Usage:
    python experiments/extract_failure_panels.py
    python experiments/extract_failure_panels.py --archive path/to/archive.zip
"""
from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

ARCHIVE = Path("experiments/Experiments.zip")
DESTINATION = Path("experiments/failure_examples")
SOURCE_PREFIX = "failure_analysis/"
WANTED_SUFFIXES = {".png", ".jpg", ".jpeg", ".csv"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--destination", type=Path, default=DESTINATION)
    args = parser.parse_args()

    if not args.archive.is_file():
        raise SystemExit(f"Archive not found: {args.archive}")
    args.destination.mkdir(parents=True, exist_ok=True)

    written = []
    with zipfile.ZipFile(args.archive) as archive:
        for name in archive.namelist():
            path = Path(name)
            if not name.startswith(SOURCE_PREFIX):
                continue
            if path.suffix.lower() not in WANTED_SUFFIXES:
                continue
            target = args.destination / path.name
            if target.exists():
                continue
            target.write_bytes(archive.read(name))
            written.append(target.as_posix())

    print(f"Extracted {len(written)} failure panel file(s) to {args.destination}.")
    for name in written:
        print(name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
