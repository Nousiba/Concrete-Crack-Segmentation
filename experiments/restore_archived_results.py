"""Extract existing experiment evidence without rerunning the held-out evaluation."""
import argparse
from pathlib import Path
from zipfile import ZipFile

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path,
                        default=Path("experiments-20261204T164921Z-1-001.zip"))
    parser.add_argument("--output", type=Path,
                        default=Path("experiments/archived_results"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with ZipFile(args.archive) as archive:
        for member in archive.infolist():
            name = Path(member.filename).name
            if member.is_dir() or name.startswith("Copy of "):
                continue
            if Path(name).suffix not in {".csv", ".json"}:
                continue
            (args.output / name).write_bytes(archive.read(member))
            print(name)

if __name__ == "__main__":
    main()
