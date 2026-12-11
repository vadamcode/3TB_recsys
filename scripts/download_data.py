import io
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"


def main(target: str = "data") -> None:
    target = Path(target)
    if (target / "ml-1m" / "ratings.dat").exists():
        print(f"MovieLens-1M already present in {target / 'ml-1m'}")
        return
    target.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {URL}")
    with urllib.request.urlopen(URL) as r:
        zipfile.ZipFile(io.BytesIO(r.read())).extractall(target)
    print(f"Saved to {target / 'ml-1m'}")


if __name__ == "__main__":
    main(*sys.argv[1:])
