"""Download the 22 sample face crops published in aaronchong888/DeepFake-Detect (from the DFDC preview).

They are enough to check that the code runs, not to train a detector. For real training,
request FaceForensics++ or Celeb-DF access, crop the faces with prepare.py and replace data/.
"""
import json
import urllib.request
from pathlib import Path

API = "https://raw.githubusercontent.com/aaronchong888/DeepFake-Detect/master/prepared_dataset/"
FILES = json.loads(Path("sample_files.json").read_text())

if __name__ == "__main__":
    for label, names in FILES.items():
        out = Path("data") / label
        out.mkdir(parents=True, exist_ok=True)
        for n in names:
            (out / n).write_bytes(urllib.request.urlopen(f"{API}{label}/{n}", timeout=60).read())
    print("22 sample crops in data/")
