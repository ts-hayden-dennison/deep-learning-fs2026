from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import requests


@contextmanager
def download_dataset(record_id="7384288"):
    """Download files temporarily and remove them after use."""
    with TemporaryDirectory(prefix="zenodo-") as tmp:
        data_dir = Path(tmp)

        with requests.Session() as session:
            response = session.get(
                f"https://zenodo.org/api/records/{record_id}", timeout=60
            )
            response.raise_for_status()
            files = response.json()["files"]

            if not files:
                raise RuntimeError("No file found brotha you fucked up")

            for file in files:
                path = data_dir / Path(file["key"]).name
                print(f"BEEP BOOP I AM DOWNLOADING DO NOT FEAR {path.name}")

                with session.get(
                    file["links"]["self"], stream=True, timeout=120
                ) as download:
                    download.raise_for_status()
                    with path.open("wb") as output:
                        for chunk in download.iter_content(1024 * 1024):
                            output.write(chunk)

                if path.stat().st_size != file["size"]:
                    raise RuntimeError(f"BEEP BOOP THE FILE DIDNT DOWNLOAD COMPLETELY OH GOD NO WHATS HAPPENING NOOOOOOOOOO {path.name}")

        print(f"BEEP BOOP DOWNLOAD WAS SUCCESSFUL {len(files)} FILES")
        yield data_dir
