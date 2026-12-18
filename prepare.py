"""Cut face crops out of videos: python prepare.py videos/real real ; python prepare.py videos/fake fake

Files are written as data/<label>/<video>-<frame>.png. The video name stays in the file name,
because train and test must never share a video.
"""
import argparse
from pathlib import Path

import cv2

YUNET = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"


def detector(size):
    p = Path("yunet.onnx")
    if not p.exists():
        import urllib.request
        p.write_bytes(urllib.request.urlopen(YUNET, timeout=120).read())
    return cv2.FaceDetectorYN.create(str(p), "", size, 0.7)


def crops(path, every=15, margin=0.3):
    cap = cv2.VideoCapture(str(path))
    det = detector((int(cap.get(3)), int(cap.get(4))))
    k = -1
    while True:
        ok, f = cap.read()
        if not ok:
            return
        k += 1
        if k % every:
            continue
        faces = det.detect(f)[1]
        if faces is None:
            continue
        x, y, w, h = max(faces, key=lambda b: b[2] * b[3])[:4]
        s, cx, cy = max(w, h) * (1 + 2 * margin) / 2, x + w / 2, y + h / 2
        a, b, c, d = (int(max(0, v)) for v in (cy - s, cy + s, cx - s, cx + s))
        if f[a:b, c:d].size:
            yield k, cv2.resize(f[a:b, c:d], (256, 256), interpolation=cv2.INTER_AREA)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder"); ap.add_argument("label", choices=["real", "fake"]); ap.add_argument("--every", type=int, default=15)
    a = ap.parse_args()
    out = Path("data") / a.label
    out.mkdir(parents=True, exist_ok=True)
    for v in sorted(Path(a.folder).iterdir()):
        if v.suffix.lower() in {".mp4", ".avi", ".mov"}:
            n = 0
            for k, c in crops(v, a.every):
                cv2.imwrite(str(out / f"{v.stem.replace('-', '_')}-{k:05d}.png"), c)
                n += 1
            print(v.name, n, "faces")
