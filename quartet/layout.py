"""Arrange a black-backed quartet sheet on a 120 mm disc. Layout preview only, not a sector stream."""

import argparse
import json
import math
import os
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

cv.setNumThreads(3)
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "art", type=Path, help="folder holding the 1024px color, normal, depth sheet PNGs"
)
parser.add_argument("out", type=Path, help="new output folder")
args = parser.parse_args()
raw = args.art
dst = args.out / "maps"


def load(k):
    return np.array(Image.open(raw / (k + ".png")).convert("RGB"))


C, N = load("color"), load("normal")
Z = np.asarray(Image.open(raw / "depth.png").convert("L"))
if C.shape != (1024, 1024, 3) or N.shape != C.shape or Z.shape != C.shape[:2]:
    raise ValueError("Supply co-registered 1024x1024 sheets")


def align(a):
    ref = C.max(2) > 15
    src = (a if a.ndim == 2 else a.max(2)) > 15
    if not ref.any() or not src.any():
        raise ValueError("Empty input sheet")

    def slide(dy, dx):
        return (
            cv.warpAffine(
                src.astype("uint8"), np.float32([[1, 0, dx], [0, 1, dy]]), (1024, 1024)
            )
            > 0
        )

    def iou(x):
        return float((ref & x).sum() / (ref | x).sum())

    score, y, x = max(
        (iou(slide(i, j)), i, j) for i in range(-2, 3) for j in range(-2, 3)
    )
    if score < 0.94:
        raise ValueError(
            "Check map registration manually before composing this quartet"
        )
    if score - iou(src) < 0.001:
        y = x = 0
    return cv.warpAffine(a, np.float32([[1, 0, x], [0, 1, y]]), (1024, 1024)), [x, y]


N, dn = align(N)
Z, dz = align(Z)


def mask(a, t):
    _, labels, s, centroids = cv.connectedComponentsWithStats(
        cv.morphologyEx(
            (a > t).astype("uint8"), cv.MORPH_CLOSE, np.ones((3, 3), "uint8")
        )
    )
    ids = np.where(s[1:, 4] > 15000)[0] + 1
    if len(ids) != 4 or len(np.unique(centroids[ids].astype(int) // 512, axis=0)) != 4:
        raise ValueError("Expected one main silhouette in each quadrant")
    return np.isin(labels, ids)


M = mask(C.max(2), 22)
mz = mask(Z, 12)
mn = mask(N.max(2), 48)


def extend(a, m):
    idx = distance_transform_edt(~m, return_indices=True, return_distances=False)
    return a[tuple(idx)]


Z = extend(Z, mz)
N = extend(N, mn)
C = extend(C, M)
S = 1920
Q = S / 120
out = np.zeros((S, S, 4), np.uint8)
norm = np.zeros((S, S, 3), np.uint8)
dep = np.zeros((S, S), np.uint16)


def disk(x, y):
    return round(S / 2 + Q * x), round(S / 2 + Q * y)


def path(points, col, width=0.34, h=0.23, closed=False):
    pts = np.array([disk(*a) for a in points], np.int32)
    for layer, color in (
        (out, (*col, 255)),
        (dep, round(h * 65535)),
        (norm, (128, 128, 255)),
    ):
        cv.polylines(layer, [pts], closed, color, max(1, round(width * Q)), cv.LINE_8)


def arc(r, a, b, col, width=0.34, h=0.2):
    path(
        [
            (r * math.cos(t), r * math.sin(t))
            for t in np.linspace(math.radians(a), math.radians(b), 260)
        ],
        col,
        width,
        h,
    )


def spark(x, y, r, col):
    pts = [
        disk(
            x + math.cos(i * np.pi / 4) * r * (0.29 if i % 2 else 1),
            y + math.sin(i * np.pi / 4) * r * (0.29 if i % 2 else 1),
        )
        for i in range(8)
    ]
    for layer, c in ((out, (*col, 255)), (dep, 40000), (norm, (128, 128, 255))):
        cv.fillPoly(layer, [np.array(pts)], c)


colors = [(124, 210, 255), (255, 178, 113), (186, 162, 255), (219, 232, 255)]
for j in range(4):
    a = j * 90
    col = colors[[3, 2, 0, 1][j]]
    arc(55.35, a + 1.6, a + 88.4, col, 0.42)
    arc(26.8, a + 3, a + 87, col, 0.37)
    for phase, r, size in [
        (0, 54.7, 1.08),
        (0, 28.3, 1.36),
        (-8.8, 45, 1.52),
        (7.3, 37.5, 1.13),
        (0, 41.4, 4.4),
    ]:
        u = np.deg2rad(a + phase)
        spark(np.cos(u) * r, np.sin(u) * r, size, col)
    for n in (-1, 1):
        theta = np.deg2rad(a)
        a1 = np.array([np.cos(theta), np.sin(theta)])
        a2 = np.array([-a1[1], a1[0]])
        path(
            [
                a1 * (41.4 + 8 * np.cos(t)) + a2 * 6.2 * n * np.sin(t)
                for t in np.linspace(0.18, 2.96, 100)
            ],
            col,
            0.43,
            0.28,
        )
report = {
    "normal_shift_xy_px": dn,
    "depth_shift_xy_px": dz,
    "stage": "art layout only — not a physical recording",
}
for i, name in enumerate(["DeepSeek", "Claude", "Gemini", "GPT"]):
    row, col = divmod(i, 2)
    sl = np.s_[row * 512 : (row + 1) * 512, col * 512 : (col + 1) * 512]
    m = M[sl]
    z = Z[sl]
    n = N[sl]
    c = C[sl]
    xx, yy, ww, hh = cv.boundingRect(m.astype(np.uint8))
    u = (
        np.array([(-1 if col == 0 else 1), (-1 if row == 0 else 1)])
        * 41.08
        / np.sqrt(2)
    )
    cx, cy = disk(*u)
    rad = 13.15
    # Oval frame elongated tangentially, while radius stays inside the medium.
    R = int(Q * 18)
    a, b = np.mgrid[-R:R, -R:R] / Q
    vec = (b * u[0] + a * u[1]) / 41.08
    ort = (a * u[0] - b * u[1]) / 41.08
    dist = np.hypot(vec / rad, ort / 16.55)
    scale = 26.1 / hh
    X = ((b / scale) + (xx + ww * 0.5)).astype("f")
    Y = ((a / scale) + (yy + hh * 0.5)).astype("f")

    def mapped(s, X=X, Y=Y):
        return cv.remap(
            s, X, Y, cv.INTER_LINEAR, borderMode=cv.BORDER_CONSTANT, borderValue=0
        )

    al = mapped(m.astype(np.float32)) * (dist < 1)
    zc = mapped(z.astype("f")) / 255
    nc = mapped(n.astype("f") / 127.5 - 1)
    nc /= np.maximum(0.0001, np.linalg.norm(nc, axis=2, keepdims=True))
    cc = mapped(c)
    sl2 = np.s_[cy - R : cy + R, cx - R : cx + R]
    area = out[sl2]
    na = norm[sl2]
    za = dep[sl2]
    dark = (dist < 1) & (al < 0.5)
    area[dark, :3] = (np.array(colors[i]) * 0.118).astype("uint8")
    area[dark, 3] = 255
    na[dark] = (128, 128, 255)
    za[dark] = 6800
    # A flat-color rim sits behind the main cutout, only visible in the outer field.
    halo = (
        (
            cv.dilate(
                (al > 0.5).astype("uint8"),
                cv.getStructuringElement(cv.MORPH_ELLIPSE, (11, 11)),
            )
            > 0
        )
        & (dist < 1)
        & (al < 0.5)
    )
    area[halo, :3] = np.array(colors[i]) * 0.78
    za[halo] = 13400
    idx = al >= 0.5
    area[idx, :3] = cc[idx]
    area[idx, 3] = 255
    na[idx] = np.rint(np.clip(nc[idx] * 127.5 + 127.5, 0, 255))
    za[idx] = np.rint((0.21 + 0.78 * zc[idx]) * 65535)
    ring = np.abs(dist - 1) < 0.017
    area[ring, :3] = colors[i]
    area[ring, 3] = 255
    na[ring] = (128, 128, 255)
    za[ring] = 19000
    report[name] = {
        "center_mm_x_right_y_up": [u[0], -u[1]],
        "depth_IoU": float((m & mz[sl]).sum() / (m | mz[sl]).sum()),
        "normal_IoU": float((m & mn[sl]).sum() / (m | mn[sl]).sum()),
        "retained_fraction": round(float((idx.sum() / (scale * Q) ** 2) / m.sum()), 4),
    }
y, x = np.where(out[:, :, 3] > 0)
r = np.hypot((x - S / 2 + 0.5) / Q, (y - S / 2 + 0.5) / Q)
print(report)
print("active mm", r.min(), r.max())
if r.min() <= 26 or r.max() >= 56:
    raise ValueError("Art outside the design annulus")
dst.mkdir(exist_ok=False, parents=True)
for k, a in [("color", out), ("depth", dep), ("normal", norm)]:
    Image.fromarray(a).save(dst / (k + ".tmp.png"))
    os.replace(dst / (k + ".tmp.png"), dst / (k + ".png"))
(args.out / "layout.json").write_text(json.dumps(report, indent=2))
Image.fromarray(out[:, :, :3]).resize((1350, 1350), Image.Resampling.LANCZOS).save(
    args.out / "plate.webp", quality=95
)
