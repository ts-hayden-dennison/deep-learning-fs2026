from pathlib import Path
from tempfile import TemporaryDirectory

import requests

API_URL = "https://zenodo.org/api/records/7384288"

with requests.Session() as session, TemporaryDirectory() as tmp:
    data_dir = Path(tmp)

    response = session.get(API_URL, timeout=60)
    response.raise_for_status()

    for file in response.json()["files"]:
        path = data_dir / Path(file["key"]).name
        print(f"Downloading {path.name}")

        with session.get(
                file["links"]["self"], stream=True, timeout=120
        ) as download:
            download.raise_for_status()
            with path.open("wb") as output:
                for chunk in download.iter_content(chunk_size=1024 * 1024):
                    output.write(chunk)

    print(f"Dataset available at: {data_dir}")
    
    files = response.json()["files"]
    assert files, "No files :( you fucked up somewhere."

    for file in files:
        path = data_dir / Path(file["key"]).name
        assert path.is_file(), f"Missing file: {path.name}"
        assert path.stat().st_size == file["size"], f"Incomplete: {path.name}"
        print(f"Verified: {path.name} ({path.stat().st_size:,} bytes)")

    print(f"BEEP BOOP THE FILES GOT DOWNLOADED")

assert not data_dir.exists(), f"Temporary folder still exists: {data_dir}"
print("Beep Boop files terminated")
