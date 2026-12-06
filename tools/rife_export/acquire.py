"""Fetch only verified v4.26 files; never import downloaded code before checking it."""
import argparse
from hashlib import sha256
from pathlib import Path
import shutil
import subprocess
import tempfile
from zipfile import ZipFile

WEIGHTS = Path(__file__).resolve().parents[2] / "models" / "weights"
VERSION = "v4.26"
UPSTREAM = WEIGHTS / "upstream-v4.26"
ARCHIVE = "RIFEv4.26_0921.zip"
ARCHIVE_URL = "https://drive.usercontent.google.com/download?id=1gViYvvQrtETBgU1w8axZSsr7YUuw31uy&export=download&confirm=t"
WARP_URL = "https://raw.githubusercontent.com/hzwer/Practical-RIFE/bbfd2ea90910789a860ea3e2b32a240cd577b75e/model/warplayer.py"
DIGESTS = {
    ARCHIVE: "c2452dd2b244947d4be580156bbead60d6b72af5736860f7d6b3f99648c9c4cc",
    "train_log/IFNet_HDv3.py": "655b4c772b037967b86c2dd31c8fa3b5323b79dd9a0e0088708d89149bbc8a32",
    "train_log/RIFE_HDv3.py": "81bbd0648e499de79e44768d284005d9d57d0f6eb7c30adae407f22675055730",
    "train_log/flownet.pkl": "45c7f74156704769dc9f85cfcaf8552e1e926f9399dcfa3a553dee88fac6f53f",
    "model/warplayer.py": "feb3af9475b724749b023d1913c3b135431eff13d0045b8efb472a699058385f",
}


def verify(path, name):
    actual = sha256(path.read_bytes()).hexdigest()
    if actual != DIGESTS[name]:
        raise ValueError(f"SHA256 mismatch for {path}: {actual}; expected {DIGESTS[name]}")


def acquire():
    UPSTREAM.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=UPSTREAM) as scratch:
        for name in DIGESTS:
            dest = UPSTREAM / name
            if not dest.exists():
                staged = Path(scratch) / dest.name
                if name in (ARCHIVE, "model/warplayer.py"):
                    url = ARCHIVE_URL if name == ARCHIVE else WARP_URL
                    subprocess.run(["curl", "-fLsS", "--retry", "3", "-o", staged, url], check=True)
                else:
                    with ZipFile(UPSTREAM / ARCHIVE) as archive:
                        with archive.open(name) as source, staged.open("wb") as output:
                            shutil.copyfileobj(source, output)
                verify(staged, name)
                dest.parent.mkdir(exist_ok=True)
                staged.replace(dest)
            verify(dest, name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", choices=[VERSION], default=VERSION)
    parser.parse_args()
    acquire()
    print(f"Verified official {VERSION} at {UPSTREAM}")
