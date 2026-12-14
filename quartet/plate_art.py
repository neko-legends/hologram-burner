"""Diagnostic artwork in layout.py's 16 px/mm frame. World y is up."""

import math

import cv2 as cv
import numpy as np
from PIL import Image

from hologram.scene import Scene, pixels


def compose(folder):
    scene = Scene.load(folder)
    rgb = np.array(Image.open(folder / "color.png").convert("RGB"))
    if scene.depth.shape != (1920, 1920):
        raise ValueError("Expected quartet.layout maps at 16 px/mm")
    # Retain the quartet evaluation depth range (-8..-1); reserve zero for controls.
    scene.depth *= 7 / 8
    marks = []
    layer = np.zeros(scene.depth.shape, np.uint8)

    def px(xy):
        return tuple(np.rint(960 + np.asarray(xy) * [16, -16]).astype(int))

    def line(a, b, width, kind):
        size = round(width * 16)
        if kind == "bar":
            # cv.line rounds some odd/even thicknesses to the same raster.
            lo, hi = np.minimum(px(a), px(b)), np.maximum(px(a), px(b))
            axis = int(np.argmin(hi - lo))
            lo[axis] -= size // 2
            hi[axis] = lo[axis] + size - 1
            cv.rectangle(layer, tuple(lo), tuple(hi), 1, -1)
        else:
            cv.line(layer, px(a), px(b), 1, size)
        marks.append(
            {"kind": kind, "ends": [a.tolist(), b.tolist()], "width": width, "z": 0}
        )

    def dot(p, kind, radius):
        cv.circle(layer, px(p), round(radius * 16), 1, -1)
        marks.append({"kind": kind, "xy": p.tolist(), "radius": radius, "z": 0})

    def paint(mask, color, z):
        scene.light[mask] = 0.9
        scene.visible[mask] = True
        scene.depth[mask] = 1 + z / 8
        rgb[mask] = color

    y, x = np.indices(layer.shape, dtype=np.float32)
    radius = np.hypot(x - 960, y - 960) / 16
    # Only the interrupted circular rims, not the neighboring portrait frames.
    for r, width, gap in [(26.8, 0.37, 3), (55.35, 0.42, 1.6)]:
        rim = (
            (abs(radius - r) < 0.36)
            & scene.visible
            & (abs(scene.depth - 0.175) < 0.0001)
        )
        scene.depth[rim] = 1
        marks.append(
            {
                "kind": "rim",
                "radius": r,
                "width": width,
                "cardinal_gap_deg": gap,
                "z": 0,
            }
        )

    for a, color in zip(
        range(0, 360, 90),
        [(219, 232, 255), (255, 178, 113), (124, 210, 255), (186, 162, 255)],
    ):
        layer.fill(0)

        def axes(deg):
            c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
            return np.array([c, s]), np.array([-s, c])

        radial, tangent = axes(a)
        center = 41.4 * radial
        # Reuse layout's star footprint, giving only the east star zero depth.
        vertices = [
            center + axes(i * 45)[0] * 4.4 * (0.29 if i % 2 else 1) for i in range(8)
        ]
        cv.fillPoly(layer, [np.int32([px(v) for v in vertices])], 1)
        z = 0 if a == 0 else -6
        paint(layer != 0, color, z)
        marks.append(
            {
                "kind": "star",
                "xy": center.tolist(),
                "vertices": [v.tolist() for v in vertices],
                "z": z,
            }
        )
        layer.fill(0)
        for sign in [-1, 1]:
            u, v = axes(a + sign * 16)
            line(26.8 * u, 55.35 * u, 0.1875, "spoke")
            for r in range(28, 53, 4):
                half = 0.72 if r == 40 else 0.44
                line(r * u - half * v, r * u + half * v, 0.1875, "tick")
            dot(center + sign * 5.35 * tangent, "reference", 0.4)
        if a == 90:
            for offset in [2.4, 3.8]:
                dot(54.55 * radial + offset * tangent, "north", 0.31)
        for start in [30.15, 50.15]:
            for i, width in enumerate([0.125, 0.1875, 0.25, 0.375]):
                p = (start + i * 0.9) * radial
                half = (1.2 + 0.23 * i) * tangent
                line(p - half, p + half, width, "bar")
        paint(layer != 0, color, 0)
    return scene, Image.fromarray(rgb), marks


def targets(scene, points, viewers):
    """Scene.targets at (-8,0), vectorized over a strip of concentric bands.

    Sort once by depth then row-major index; largest rank wins at each pixel.
    Map only requested pixels to columns. Repeated queries share a column.
    """
    n = len(scene.depth)
    query = pixels(points, n)
    ids, inverse = np.unique(query[:, 1] * n + query[:, 0], return_inverse=True)
    lookup = np.full(n * n, -1, np.int32)
    lookup[ids] = np.arange(len(ids))
    j, i = np.nonzero(scene.visible)
    xy = (np.column_stack((i, j)) + 0.5 - n / 2) * [120 / n, -120 / n]
    z = 8 * scene.depth[j, i].astype(float) - 8
    r = np.linalg.norm(points, axis=1)
    # Source displacement to projected pixel <= |z| (|X|+|E|)/D.
    bound = (
        -z
        * (np.linalg.norm(xy, axis=1) + np.linalg.norm(viewers[:, :2], axis=1).max())
        / viewers[:, 2].min()
        + math.sqrt(2) * 120 / n
    )
    radius = np.linalg.norm(xy, axis=1)
    use = np.flatnonzero((radius + bound >= r.min()) & (radius - bound <= r.max()))
    idx = use[np.argsort(z[use], kind="stable")]
    z = z[idx]
    x, y = xy[idx].T.copy()
    light = np.r_[scene.light[j[idx], i[idx]], np.float32(0)]
    result = np.empty((len(points), len(viewers)), np.float32)
    for k, (ex, ey, d) in enumerate(viewers):
        u = np.floor((d * x - z * ex) / (d - z) * (n / 120) + n / 2).astype(np.int32)
        v = np.floor((d * y - z * ey) / (d - z) * (-n / 120) + n / 2).astype(np.int32)
        dest = lookup[v * n + u]
        hit = np.flatnonzero(dest >= 0)
        owner = np.full(len(ids), -1, np.int32)
        np.maximum.at(owner, dest[hit], hit)
        result[:, k] = light[owner[inverse]]
    return result
