"""Extract archived report figures from experiments/Experiments.zip."""
from pathlib import Path
import zipfile

ARCHIVE = Path("experiments/Experiments.zip")
DESTINATION = Path("report/figures")
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}


def main():
    if not ARCHIVE.is_file():
        raise SystemExit(f"Archive not found: {ARCHIVE}")
    DESTINATION.mkdir(parents=True, exist_ok=True)
    written = []
    with zipfile.ZipFile(ARCHIVE) as archive:
        for name in archive.namelist():
            path = Path(name)
            if path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            # Keep only image files; flatten their original archive paths.
            target = DESTINATION / path.name
            if target.exists():
                continue
            target.write_bytes(archive.read(name))
            written.append(target.as_posix())
    print(f"Extracted {len(written)} image(s) to {DESTINATION}.")
    for name in written:
        print(name)


if __name__ == "__main__":
    main()
