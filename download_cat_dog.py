#!/usr/bin/env python3
"""Download Udacity's cats-vs-dogs ImageFolder dataset.

The zip is the copy linked from the Part 7 lesson text. It is about 554 MB.
Extracted images stay in ``Cat_Dog_data/`` and are gitignored.
"""

import urllib.request
import zipfile
from pathlib import Path

URL = "https://s3.amazonaws.com/content.udacity-data.com/nd089/Cat_Dog_data.zip"
ROOT = Path(__file__).resolve().parent
DEST = ROOT / "Cat_Dog_data"
ZIP_PATH = ROOT / "Cat_Dog_data.zip"


def ready(path=DEST):
    return (path / "train").is_dir() and (path / "test").is_dir()


def main():
    if ready():
        print(f"Already present: {DEST}")
        return

    print(f"Downloading {URL}")
    urllib.request.urlretrieve(URL, ZIP_PATH)
    print(f"Extracting {ZIP_PATH.name}")
    with zipfile.ZipFile(ZIP_PATH) as archive:
        archive.extractall(ROOT)
    ZIP_PATH.unlink()
    if not ready():
        raise SystemExit(
            f"Download finished, but {DEST}/train and {DEST}/test were not created."
        )
    print(f"Ready: {DEST}")


if __name__ == "__main__":
    main()
