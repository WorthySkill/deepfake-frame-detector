"""Frozen MobileNetV2 backbone (ImageNet weights) plus a small trainable head."""
import cv2
import numpy as np
import timm
import torch
from torch import nn

URL = "https://github.com/huggingface/pytorch-image-models/releases/download/v0.1-weights/mobilenetv2_100_ra-b33bc2c4.pth"
MEAN, STD = np.float32([0.485, 0.456, 0.406]), np.float32([0.229, 0.224, 0.225])
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def backbone():
    m = timm.create_model("mobilenetv2_100", pretrained=False, num_classes=0)
    state = torch.hub.load_state_dict_from_url(URL, map_location="cpu")
    m.load_state_dict({k: v for k, v in state.items() if not k.startswith("classifier")})
    return m.eval().requires_grad_(False).to(DEVICE)


def to_tensor(images, size):
    """RGB uint8 images to a normalised batch."""
    x = np.stack([cv2.resize(i, (size, size), interpolation=cv2.INTER_AREA if i.shape[0] > size else cv2.INTER_LINEAR) for i in images])
    return torch.from_numpy(((x.astype(np.float32) / 255 - MEAN) / STD).transpose(0, 3, 1, 2)).to(DEVICE)


@torch.inference_mode()
def embed(model, images, size=160, batch=64, log=False):
    out = []
    for i in range(0, len(images), batch):
        out.append(model(to_tensor(images[i:i + batch], size)).cpu().numpy())
        if log and i // batch % 10 == 0:
            print(f"  features {i}/{len(images)}", flush=True)
    return np.concatenate(out)


class Head:
    """Linear classifier on frozen features, trained with AdamW and class weights."""
    def __init__(self, n_in=1280, n_out=2):
        self.net = nn.Sequential(nn.Dropout(0.3), nn.Linear(n_in, n_out))

    def fit(self, X, y, epochs=60, lr=2e-3, wd=1e-2, seed=0):
        torch.manual_seed(seed)
        X, y = torch.from_numpy(np.asarray(X, np.float32)), torch.from_numpy(np.asarray(y, np.int64))
        n = self.net[1].out_features
        self.net[1].reset_parameters()
        w = 1 / torch.bincount(y, minlength=n).clamp(min=1).float()
        loss = nn.CrossEntropyLoss(weight=w / w.mean(), label_smoothing=0.05)
        opt = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
        self.net.train()
        for _ in range(epochs):
            for idx in torch.randperm(len(X)).split(128):
                opt.zero_grad()
                loss(self.net(X[idx]), y[idx]).backward()
                opt.step()
            sched.step()
        self.net.eval()
        return self

    @torch.inference_mode()
    def prob(self, X):
        self.net.eval()
        return self.net(torch.from_numpy(np.asarray(X, np.float32))).softmax(1).numpy()

    def save(self, path, classes):
        l = self.net[1]
        np.savez_compressed(path, w=l.weight.detach().numpy().astype(np.float16), b=l.bias.detach().numpy(), classes=np.array(classes))

    @classmethod
    def load(cls, path):
        d = np.load(path)
        h = cls(d["w"].shape[1], d["w"].shape[0])
        h.net[1].weight.data = torch.from_numpy(d["w"].astype(np.float32))
        h.net[1].bias.data = torch.from_numpy(d["b"])
        h.net.eval()
        return h, [str(c) for c in d["classes"]]


def occlusion_map(model, head, img, cls, size=160, patch=40, step=20):
    """Slide a grey square over the image; a drop in the class score marks evidence."""
    im = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    pos = range(-patch // 2, size - patch // 2, step)
    batch = [im]
    for y in pos:
        for x in pos:
            c = im.copy()
            c[max(0, y):y + patch, max(0, x):x + patch] = 124
            batch.append(c)
    p = head.prob(embed(model, batch, size))[:, cls]
    n = len(pos)
    return cv2.resize(np.clip(p[0] - p[1:].reshape(n, n), 0, None).astype(np.float32), (size, size), interpolation=cv2.INTER_CUBIC), float(p[0])


def heat_overlay(img, heat, alpha=0.45):
    """BGR picture with the heat map on top."""
    h = cv2.resize(heat, img.shape[1::-1])
    h = np.uint8(255 * np.clip(h / (h.max() + 1e-6), 0, 1))
    return cv2.addWeighted(img[:, :, ::-1].copy(), 1 - alpha, cv2.applyColorMap(h, cv2.COLORMAP_INFERNO), alpha, 0)


def confusion(y, p, n):
    m = np.zeros((n, n), int)
    np.add.at(m, (y, p), 1)
    return m


def prf(m):
    """Precision, recall and F1 per class from a confusion matrix."""
    tp = np.diag(m).astype(float)
    pr, rc = tp / np.maximum(m.sum(0), 1), tp / np.maximum(m.sum(1), 1)
    return pr, rc, 2 * pr * rc / np.maximum(pr + rc, 1e-9)


def draw_confusion(m, names, cell=62):
    n = len(names)
    left = 190
    img = np.full((n * cell + 40, n * cell + left + 10, 3), 255, np.uint8)
    r = m / np.maximum(m.sum(1, keepdims=True), 1)
    for i in range(n):
        cv2.putText(img, names[i][:22], (6, 30 + i * cell + cell // 2), 0, 0.42, (50, 50, 50), 1, cv2.LINE_AA)
        for j in range(n):
            v = r[i, j]
            c = tuple(int(255 - v * (255 - k)) for k in (150, 90, 30))
            x, y = left + j * cell, 25 + i * cell
            cv2.rectangle(img, (x, y), (x + cell - 2, y + cell - 2), c, -1)
            cv2.putText(img, str(m[i, j]), (x + 8, y + cell // 2 + 5), 0, 0.45, (255, 255, 255) if v > 0.5 else (60, 60, 60), 1, cv2.LINE_AA)
    cv2.putText(img, "rows: truth, columns: prediction", (left, 16), 0, 0.42, (110, 110, 110), 1, cv2.LINE_AA)
    return img
