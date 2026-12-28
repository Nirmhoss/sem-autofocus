"""Verify the frozen weights before installing locally. Only the standard library is needed."""

import argparse
import hashlib
import json
import shutil
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = json.loads(Path(__file__).with_suffix(".json").read_text(encoding="utf-8"))
SPLITS = sorted({key.split("/")[0] for key in MANIFEST["files"]})


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def install(archive, splits, destination):
    """Install each split as a unit. Never overwrite an existing model."""
    if digest(archive) != MANIFEST["sha256"]:
        raise ValueError(f"Wrong SHA-256. Expected the unmodified {MANIFEST['archive']}.")
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as source:
        for split in splits:
            target = destination / split
            files = {
                name: info
                for name, info in MANIFEST["files"].items()
                if name.startswith(split + "/")
            }
            if not files:
                raise ValueError(f"Unknown split {split}")
            if target.exists():
                for name, info in files.items():
                    path = destination / name
                    if not path.is_file() or digest(path) != info["sha256"]:
                        raise ValueError(
                            f"Existing set is incomplete or modified. Move {target} aside first."
                        )
                print(f"{split} already verified")
                continue
            with tempfile.TemporaryDirectory(dir=destination) as tmp:
                # The checked-in manifest supplies all output names.
                for name, info in files.items():
                    path = Path(tmp) / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with source.open(name) as src, path.open("wb") as out:
                        shutil.copyfileobj(src, out)
                    if path.stat().st_size != info["bytes"] or digest(path) != info["sha256"]:
                        raise ValueError(f"Corrupt weights in {name}")
                (Path(tmp) / split).rename(target)
            print(f"{split} installed and verified")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--split", choices=SPLITS, help="Defaults to all six sets")
    args = parser.parse_args()
    try:
        install(args.archive, [args.split] if args.split else SPLITS, ROOT / "weights")
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
