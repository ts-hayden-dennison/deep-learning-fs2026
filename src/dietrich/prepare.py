"""Download the published archive, verify its checksum, and audit its labels."""

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

import requests

from .data import CLASSES, build_manifest

HERE = Path(__file__).resolve().parent


def download(destination: Path) -> Path:
    destination.mkdir(parents=True, exist_ok=True)
    with requests.Session() as session:
        response = session.get("https://zenodo.org/api/records/7384288", timeout=60)
        response.raise_for_status()
        record = response.json()
        files = [file for file in record["files"] if file["key"] == "data.zip"]
        if len(files) != 1:
            raise ValueError("Expected exactly one data.zip in the published record")
        file = files[0]
        path = destination / "data.zip"
        algorithm, expected = file["checksum"].split(":", 1)
        if not path.exists():
            partial = destination / "data.zip.partial"
            with session.get(file["links"]["self"], stream=True, timeout=(30, 120)) as stream:
                stream.raise_for_status()
                with partial.open("wb") as output:
                    for chunk in stream.iter_content(1024 * 1024):
                        output.write(chunk)
            if partial.stat().st_size != file["size"]:
                raise ValueError("Incomplete download; rerun to retry")
            partial.replace(path)
        with path.open("rb") as stream:
            checksum = hashlib.file_digest(stream, algorithm).hexdigest()
        if path.stat().st_size != file["size"] or checksum != expected:
            raise ValueError(f"Archive checksum/size mismatch: {path}")
        metadata = {"record": "https://zenodo.org/records/7384288", "title": record["metadata"]["title"],
                    "file": file["key"], "checksum": file["checksum"], "bytes": file["size"]}
        (destination / "source.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        return path


def extract(archive: Path, destination: Path):
    destination = destination.resolve()
    with zipfile.ZipFile(archive) as zipped:
        for info in zipped.infolist():
            target = (destination / info.filename).resolve()
            if not target.is_relative_to(destination):
                raise ValueError(f"Unsafe archive member: {info.filename}")
            if (info.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError(f"Symlinks are unsupported: {info.filename}")
        zipped.extractall(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Download and verify the 614 MB published archive")
    parser.add_argument("--archive", type=Path, help="Extract an existing local ZIP instead")
    parser.add_argument("--data-root", type=Path, default=HERE / "data/data")
    parser.add_argument("--manifest", type=Path, default=HERE / "data/manifest.json")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.download and args.archive:
        parser.error("Choose --download or --archive")
    if args.download:
        extract(download(args.data_root.parent), args.data_root.parent)
    elif args.archive:
        extract(args.archive, args.data_root.parent)
    print("Auditing every image/mask pair and grouping equivalent masks...", flush=True)
    manifest = build_manifest(args.data_root, args.seed)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"manifest": str(args.manifest), "groups": manifest["groups"],
                      "splits": manifest["splits"], "classes": list(CLASSES)}, indent=2))
    for split, summary in manifest["splits"].items():
        missing = [CLASSES[i] for i in range(1, 12) if summary["pixels"][i] == 0]
        if missing:
            print(f"Classes absent from {split}:", ", ".join(missing))


if __name__ == "__main__":
    main()
