"""Usage:
  python fetch_data.py            22 sample crops, for a code check only
  python main.py train            video-grouped cross-validation, frame and video level, then a final model
  python main.py video clip.mp4   majority vote over the faces in one video
  python main.py demo
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

import net
from utils import caption, fit, read, row, save_gif, save_results

CLASSES = ["real", "fake"]


def load():
    X, y, v = [], [], []
    for c, name in enumerate(CLASSES):
        for p in sorted((Path("data") / name).glob("*.png")):
            X.append(read(p)[:, :, ::-1].copy()); y.append(c)
            v.append(p.stem.split("-")[0])
    if not X:
        raise SystemExit("No data: run python fetch_data.py, or prepare.py on your videos")
    return X, np.array(y), np.array(v)


def blending_cues(img):
    """Noise and frequency statistics: a pasted face rarely shares the noise of its frame."""
    g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), (224, 224)).astype(np.float32)
    n = g - cv2.GaussianBlur(g, (0, 0), 1.2)
    yy, xx = np.mgrid[:224, :224]
    inner = np.hypot((xx - 112) / 62, (yy - 118) / 80) < 1
    a, b = n[inner].std(), n[~inner].std()
    F = np.abs(np.fft.fftshift(np.fft.fft2(g * np.outer(np.hanning(224), np.hanning(224)))))
    r = np.hypot(xx - 112, yy - 112)
    bands = [np.log1p(F[(r >= lo) & (r < lo + 14)].mean()) for lo in range(0, 112, 14)]
    return np.float32([a, b, np.log((a + 0.1) / (b + 0.1)), *bands])


def vote(p, videos):
    """Video score = mean frame score; same decision as a majority vote but less jumpy."""
    names = sorted(set(videos))
    return names, np.array([p[videos == n].mean() for n in names])


def auc(y, s):
    pos, neg = s[y == 1], s[y == 0]
    return float(((pos[:, None] > neg).mean() + 0.5 * (pos[:, None] == neg).mean())) if len(pos) and len(neg) else float("nan")


def features(m, X):
    return np.c_[net.embed(m, X, 224), np.stack(list(map(blending_cues, X)))]


def train(folds=5):
    X, y, v = load()
    F = features(net.backbone(), X)
    vids = np.array(sorted(set(v)))
    np.random.default_rng(0).shuffle(vids)
    score = np.zeros(len(y))
    for part in np.array_split(vids, min(folds, len(vids))):
        te = np.isin(v, part)
        mu, sd = F[~te].mean(0), F[~te].std(0) + 1e-3
        score[te] = net.Head(F.shape[1]).fit((F[~te] - mu) / sd, y[~te]).prob((F[te] - mu) / sd)[:, 1]
    mu, sd = F.mean(0), F.std(0) + 1e-3
    net.Head(F.shape[1]).fit((F - mu) / sd, y).save("head.npz", CLASSES)
    np.savez("scale.npz", mu=mu, sd=sd)
    key = np.array([f"{a}|{b}" for a, b in zip(v, y)])
    names, vs = vote(score, key)
    vy = np.array([int(n.split("|")[1]) for n in names])
    small = len(vids) < 100
    save_results({"frames": len(y), "videos": len(vids), "frame_accuracy_pct": round(100 * float(((score > 0.5) == y).mean()), 1), "frame_auc": round(auc(y, score), 3),
                  "video_accuracy_pct": round(100 * float(((vs > 0.5) == vy).mean()), 1), "video_auc": round(auc(vy, vs), 3),
                  "note": "Code check only: far too few videos to say anything about detection quality." if small else "Cross-validated, no video shared between train and test."})


def demo():
    X, y, v = load()
    m = net.backbone()
    h, _ = net.Head.load("head.npz")
    s = np.load("scale.npz")

    class Scaled:  # occlusion maps need features -> probability in one call
        def prob(self, F):
            F = np.c_[F, np.repeat(self.cue[None], len(F), 0)]
            return h.prob((F - s["mu"]) / s["sd"])
    fr = []
    for i in (0, 12, 5, 16, 8, 20):
        sc = Scaled(); sc.cue = blending_cues(X[i])
        heat, p = net.occlusion_map(m, sc, X[i], int(y[i]), 224, 56, 28)
        # People in the sample set stay unrecognisable in anything that gets published.
        blur = cv2.resize(cv2.resize(X[i], (14, 14), interpolation=cv2.INTER_AREA), (400, 400), interpolation=cv2.INTER_NEAREST)
        fr.append(row([caption(blur[:, :, ::-1], f"Input crop, pixelated here ({CLASSES[y[i]]})"), caption(net.heat_overlay(blur, heat), "Occlusion map: where the evidence is")], 434))
    save_gif(fr, ms=1400, width=800)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["train", "video", "demo"])
    ap.add_argument("clip", nargs="?")
    a = ap.parse_args()
    if a.cmd == "video":
        from prepare import crops
        X = [c[:, :, ::-1].copy() for _, c in crops(a.clip)]
        if not X:
            raise SystemExit("No face found")
        s, (h, _) = np.load("scale.npz"), net.Head.load("head.npz")
        p = h.prob((features(net.backbone(), X) - s["mu"]) / s["sd"])[:, 1]
        print(f"{len(X)} faces, {100 * (p > 0.5).mean():.0f}% of frames look fake, mean score {p.mean():.2f}: {'FAKE' if p.mean() > 0.5 else 'REAL'}")
    else:
        train() if a.cmd == "train" else demo()
