"""Compass 03: cage-free 4-quadrant directional & 3D parallax Plate v1 generator.

All four quadrants share centered illumination (0, 0, 109.6843 mm), observer
plane D = 530 mm, 556 nm design carrier, exact 50% per-aperture duty, and
matched-f_t / f_r-detuned ({0, 1/(2p)}) OFF apertures so along-track 17PP
texture stays flat (no static cage or duty-cycle silhouette):

  Q1 (1 pip, East):  Cage-free Compass benchmark (L/R, U/D, 4-ap 3-view cube)
  Q2 (2 pips, North): Wide-window handheld L/R & U/D (+/-15 mm fan) + 4-view cube
  Q3 (3 pips, West):  Deep multi-plane 3D sculpture (z=0 ring, z=-10 star, z=-20 cube)
  Q4 (4 pips, South): Cage-free 4-view stereo 3D AI-chan chibi (Bayer-dithered, 50% duty)
"""
from __future__ import annotations

import os

if __name__ == "__main__":
    for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[_k] = "1"

import argparse
import hashlib
import json
import math
import platform
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import cv2 as cv
import numpy as np
import scipy
from PIL import Image, ImageDraw, ImageFont

from hologram import bulk, optics
from quartet import compass as c
from quartet import plate

D = c.D  # 530.0 mm
SHIFT = c.SHIFT  # 530 * tan(5 deg) ~ 46.369 mm
STEREO4_X = (-48.0, -16.0, 16.0, 48.0)  # 4-view stereo & smooth motion parallax
WIDE_FAN = (-15.0, -5.0, 5.0, 15.0)  # 40 mm continuous gap-free perpendicular fan

# 4x4 Bayer matrix normalized to (0.03125 .. 0.96875) for clean spatial dithering
BAYER4 = (
    np.array(
        [
            [0, 8, 2, 10],
            [12, 4, 14, 6],
            [3, 11, 1, 9],
            [15, 7, 13, 5],
        ],
        dtype=np.float32,
    )
    + 0.5
) / 16.0

# Q3 / Q4 shared showcase oval centered at local (41, 0)
OVAL_CX = 41.0
OVAL_CY = 0.0
Q3_RX, Q3_RY = 8.2, 13.5
Q4_RX, Q4_RY = 8.2, 10.2

DEFAULT_MAPS = Path("/mnt/scratch/kai-bd-ai-1213/aligned/maps")


def _rotate_local_to_global(k: int, x: float, y: float) -> tuple[float, float]:
    return [(x, y), (-y, x), (-x, -y), (y, -x)][k]


def _rotate_global_to_local(k: int, x: float, y: float) -> tuple[float, float]:
    return [(x, y), (y, -x), (-x, -y), (-y, x)][k]


def _carrier_xy(point: np.ndarray, k: int, ex: float, ey: float, model: optics.Model) -> tuple[float, float]:
    gx, gy = _rotate_local_to_global(k, ex, ey)
    viewer = np.array([[gx, gy, D]], dtype=float)
    ft, fr = optics.directions(point, viewer, model, np.zeros((1, 6)))[0, 0] / 0.556
    return float(ft), float(fr)


def _cube_edges_custom(center_xy: tuple[float, float], side: float, z_center: float,
                       eye_x: float, yaw_deg: float = 28.0, pitch_deg: float = 20.0):
    yaw, pitch = np.radians([yaw_deg, pitch_deg])
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    rot = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]]) @ np.array(
        [[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]
    )
    xyz = (np.indices((2, 2, 2)).reshape(3, 8).T * side - side / 2.0) @ rot.T
    xy, z = xyz[:, :2], xyz[:, 2:] + z_center
    ctr = np.array(center_xy, dtype=float)
    xy = xy + ctr * (D - z_center) / D
    proj = (D * xy - z * np.array([[eye_x, 0.0]])) / (D - z) - ctr
    return [(proj[i], proj[i ^ bit]) for i in range(8) for bit in (1, 2, 4) if not (i & bit)]


def _point_near_edges(x: float, y: float, edges, half_w: float) -> bool:
    pt = np.array([x, y], dtype=float)
    for p, q in edges:
        d = q - p
        denom = float(d @ d)
        t = 0.0 if denom <= 1e-12 else min(1.0, max(0.0, float((pt - p) @ d) / denom))
        if math.hypot(*(pt - p - t * d)) <= half_w:
            return True
    return False


# Precompute Q2 4-view cube (at box (36, -19), z=-16 mm) and Q3 deep cube (at (41, -5.8), z=-20 mm)
Q2_CUBE_EDGES = [
    _cube_edges_custom(c.BOX["aCb"], side=6.4, z_center=-16.0, eye_x=ex)
    for ex in STEREO4_X
]
Q3_CUBE_CENTER = (41.0, -5.2)
Q3_CUBE_EDGES = [
    _cube_edges_custom(Q3_CUBE_CENTER, side=5.8, z_center=-20.0, eye_x=ex, yaw_deg=32.0, pitch_deg=22.0)
    for ex in STEREO4_X
]
Q3_STAR_CENTER = (41.0, 6.2)
Q3_STAR_Z = -10.0


def _in_star(dx: float, dy: float, r_out: float = 5.4, r_in: float = 1.9) -> bool:
    """4-point star centered at (0, 0) in local mm."""
    r = math.hypot(dx, dy)
    if r > r_out:
        return False
    if r <= r_in:
        return True
    # 4-fold symmetry: fold angle into [0, pi/4]
    a = abs(math.atan2(abs(dy), abs(dx)))
    if a > math.pi / 4:
        a = math.pi / 2 - a
    # Line from (r_out, 0) to (r_in*cos(pi/4), r_in*sin(pi/4))
    p0 = (r_out, 0.0)
    p1 = (r_in * math.cos(math.pi / 4), r_in * math.sin(math.pi / 4))
    x, y = r * math.cos(a), r * math.sin(a)
    # Cross product test (origin is inside)
    return (p1[0] - p0[0]) * (y - p0[1]) - (p1[1] - p0[1]) * (x - p0[0]) >= 0.0


def _q3_views(x: float, y: float) -> tuple[str, tuple[int, ...]]:
    """Return ('line', ()) for z=0 anchor ring/ticks, or ('q3_3d', active_view_indices)."""
    dx, dy = x - OVAL_CX, y - OVAL_CY
    ell = (dx / Q3_RX) ** 2 + (dy / Q3_RY) ** 2
    if ell > 1.0:
        return "gap", ()
    # Anchored z=0 outer reference ellipse border + 4 cardinal ticks
    if ell >= 0.905:
        return "line", ()
    if (abs(dy) < 0.28 and abs(dx) > Q3_RX - 1.5) or (abs(dx) < 0.28 and abs(dy) > Q3_RY - 1.5):
        return "line", ()
    active = []
    for vi, ex in enumerate(STEREO4_X):
        # Projected 4-point star at z = -10 mm
        (D * Q3_STAR_CENTER[0] * (D - Q3_STAR_Z) / D - Q3_STAR_Z * ex) / (D - Q3_STAR_Z)
        # Note: offset center so central (ex=0) projection lands at Q3_STAR_CENTER
        star_shift_x = -Q3_STAR_Z * ex / (D - Q3_STAR_Z)
        hit_star = _in_star(x - (Q3_STAR_CENTER[0] + star_shift_x), y - Q3_STAR_CENTER[1])
        hit_cube = _point_near_edges(x - Q3_CUBE_CENTER[0], y - Q3_CUBE_CENTER[1], Q3_CUBE_EDGES[vi], 0.28)
        if hit_star or hit_cube:
            active.append(vi)
    return "q3_3d", tuple(active)


class Chibi4View:
    """Pre-rendered 4-view stereo luminance maps for Q4's cage-free 3D chibi."""

    def __init__(self, maps_dir: Path | None = None, res: int = 256):
        self.res = res
        self.maps_dir = maps_dir
        self.views = np.zeros((4, res, res), dtype=np.float32)
        self.maps_sha256: dict[str, str] = {}
        if maps_dir is None or not (maps_dir / "color.png").exists():
            # Fallback procedural high-contrast 3D mascot sphere/cat face for headless unit tests
            self._build_procedural()
            return
        self._build_from_maps(maps_dir)

    def _build_procedural(self):
        res = self.res
        ys, xs = np.mgrid[0:res, 0:res]
        lx = (xs + 0.5) / res * (2 * Q4_RX) - Q4_RX
        ly = Q4_RY - (ys + 0.5) / res * (2 * Q4_RY)
        for vi, ex in enumerate(STEREO4_X):
            shift = 10.0 * ex / (D + 10.0)
            r = np.hypot(lx - shift, ly)
            self.views[vi] = np.clip(1.0 - (r / 6.0) ** 2, 0.0, 1.0)

    def _build_from_maps(self, maps_dir: Path):
        for name in ("color.png", "depth.png", "normal.png"):
            p = maps_dir / name
            if p.exists():
                self.maps_sha256[name] = hashlib.file_digest(p.open("rb"), "sha256").hexdigest()
        c_img = cv.imread(str(maps_dir / "color.png"), cv.IMREAD_UNCHANGED)
        d_img = cv.imread(str(maps_dir / "depth.png"), cv.IMREAD_UNCHANGED)
        n_img = cv.imread(str(maps_dir / "normal.png"), cv.IMREAD_UNCHANGED)
        if c_img is None or d_img is None:
            raise ValueError(f"Missing color/depth maps in {maps_dir}")
        # Extract SE Dragon-chan portrait cleanly (largest connected component inside SE quadrant)
        y0, y1, x0, x1 = 1140, 1710, 1140, 1710
        sc = c_img[y0:y1, x0:x1]
        sd = d_img[y0:y1, x0:x1].astype(np.float32) / 65535.0
        raw_alpha = (sc[..., 3] > 128) if sc.shape[-1] == 4 else (sc.max(-1) > 15)
        # Keep ONLY the main portrait oval connected component (drops outer Quartet frame arcs!)
        n_cc, labels, stats, _ = cv.connectedComponentsWithStats(raw_alpha.astype(np.uint8))
        if n_cc > 1:
            best_cc = 1 + int(np.argmax(stats[1:, cv.CC_STAT_AREA]))
            alpha = labels == best_cc
        else:
            alpha = raw_alpha
        # Erode 14 px inward to strip the thin colored oval border painted onto the source map
        kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (29, 29))
        alpha = cv.erode(alpha.astype(np.uint8), kernel) > 0
        rgb = sc[..., 2::-1].astype(np.float32) / 255.0
        # Linear luminance + gentle normal lighting + contrast boost for crisp hologram shading
        lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
        lum = lin @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
        if n_img is not None:
            sn = n_img[y0:y1, x0:x1, ::-1].astype(np.float32) / 255.0 * 2.0 - 1.0
            sn /= np.maximum(np.linalg.norm(sn, axis=-1, keepdims=True), 1e-6)
            diff = np.clip(sn @ np.array([-0.25, 0.45, 0.85], dtype=np.float32), 0.0, 1.0)
            lum = lum * (0.72 + 0.28 * diff)
        # Tight crop to the character foreground pixels (exclude dark oval background)
        fg = alpha & (lum > 0.04)
        ys, xs = np.nonzero(fg if fg.any() else alpha)
        cy0, cy1 = int(ys.min()), int(ys.max()) + 1
        cx0, cx1 = int(xs.min()), int(xs.max()) + 1
        lum_c = lum[cy0:cy1, cx0:cx1]
        dep_c = sd[cy0:cy1, cx0:cx1]
        alp_c = alpha[cy0:cy1, cx0:cx1]
        fg_c = alp_c & (lum_c > 0.04)
        d_lo = float(np.percentile(dep_c[fg_c], 2)) if fg_c.any() else 0.0
        d_hi = float(np.percentile(dep_c[fg_c], 98)) if fg_c.any() else 1.0
        d_norm = np.clip((dep_c - d_lo) / max(d_hi - d_lo, 1e-4), 0.0, 1.0)
        # Boost contrast cleanly: preserve dark outline/eyes while pushing hair/face bright
        lum_fg = np.where(fg_c, np.clip((lum_c ** 0.68) * 1.15, 0.0, 1.0), 0.0)

        src_h, src_w = lum_fg.shape
        # Fill 86% of the Q4 oval cleanly with Dragon-chan
        scale = min((2 * Q4_RX * 0.86) / src_w, (2 * Q4_RY * 0.86) / src_h)
        sy, sx = np.nonzero(lum_fg > 0.01)
        px_mm = (sx - src_w / 2.0 + 0.5) * scale
        py_mm = (src_h / 2.0 - sy - 0.5) * scale
        # Dramatic depth: z in [-16, -2] mm (front of face/hands at -2 mm, back hair/wings at -16 mm)
        z_mm = -16.0 + 14.0 * d_norm[sy, sx]
        val = lum_fg[sy, sx]
        # Sort back-to-front so nearer pixels overwrite farther pixels cleanly
        order = np.argsort(z_mm, kind="stable")
        px_mm, py_mm, z_mm, val = px_mm[order], py_mm[order], z_mm[order], val[order]

        res = self.res
        for vi, ex in enumerate(STEREO4_X):
            # Perspective projection onto disc plane z=0 (centered around local OVAL_CX, OVAL_CY)
            # Use local centered projection: P_local = (D * X_local - z * E_local) / (D - z)
            # where X_local is pre-scaled so central projection lands at X_local
            ux = (D * px_mm - z_mm * ex) / (D - z_mm)
            uy = (D * py_mm) / (D - z_mm)
            ix = np.floor((ux + Q4_RX) / (2 * Q4_RX) * res).astype(np.int32)
            iy = np.floor((Q4_RY - uy) / (2 * Q4_RY) * res).astype(np.int32)
            keep = (ix >= 0) & (ix < res) & (iy >= 0) & (iy < res)
            buf = np.zeros((res, res), dtype=np.float32)
            # Splat 2x2 to avoid pinholes under perspective stretch
            for dy_s in (0, 1):
                for dx_s in (0, 1):
                    kx = np.clip(ix[keep] + dx_s, 0, res - 1)
                    ky = np.clip(iy[keep] + dy_s, 0, res - 1)
                    buf[ky, kx] = val[keep]
            # Mild anti-aliasing blur matching ~0.2 mm hogel pitch
            self.views[vi] = cv.GaussianBlur(buf, (3, 3), 0.6)

    def sample(self, dx: float, dy: float) -> np.ndarray:
        """Return 4-view luminance vector in [0, 1] at local offset (dx, dy) from (OVAL_CX, OVAL_CY)."""
        ix = int(np.clip(math.floor((dx + Q4_RX) / (2 * Q4_RX) * self.res), 0, self.res - 1))
        iy = int(np.clip(math.floor((Q4_RY - dy) / (2 * Q4_RY) * self.res), 0, self.res - 1))
        return self.views[:, iy, ix]


def layout(x: float, y: float) -> tuple[int, str, str]:
    """Return (quarter 0..3, panel_name, detail_str) in data-side frame (+x right, +y up)."""
    r = math.hypot(x, y)
    angle = math.degrees(math.atan2(y, x))
    k = math.floor((angle + 45.0) / 90.0) % 4
    a = (angle + 45.0) % 90.0 - 45.0
    lx, ly = _rotate_global_to_local(k, x, y)

    # Shared rings, spokes, index pips (1..4), resolution bars, and inner/outer coupon rings
    if abs(abs(a) - 43.0) < 0.32 or abs(r - 26.45) < 0.21 or abs(r - 55.65) < 0.21:
        return k, "line", ""
    if abs(abs(a) - 41.0) < 1.2 and 33.0 <= r < 49.0:
        if a > 0:
            return (
                (k, "index", "")
                if (r - 33.0) % 4.0 < 2.5 and r < 33.0 + 4.0 * (k + 1)
                else (k, "gap", "")
            )
        w = (0.25, 0.5, 0.75, 1.0)[int((r - 33.0) // 4.0)]
        if (r - 33.0) % 4.0 % (2.0 * w) < w:
            return k, "bars", ""
    if 27.0 <= r < 32.0 or 50.0 <= r < 55.0:
        n = int((a + 42.0) // 7.0)
        if 0 <= n < 12 and abs(a - (7.0 * n - 38.5)) < 2.9:
            if c.COUPONS[n] == "LOW" and (
                abs(a - (7.0 * n - 38.5)) > 2.25
                or min(abs(r - 29.5), abs(r - 52.5)) > 2.1
            ):
                return k, "line", ""
            return k, c.COUPONS[n], ""

    # Quarter-specific active optical interior
    if k in (0, 1):
        for panel, (cx, cy) in c.BOX.items():
            dx, dy = lx - cx, ly - cy
            static = panel.startswith("flat")
            half = 3.55 if static else 5.5
            if abs(dx) < half and abs(dy) < 5.0:
                if static:
                    return k, panel, panel[-1] if c.stroke(panel[-1], dx, dy) else ""
                if k == 0:
                    return k, panel, "".join(e for e in panel if c.stroke(e, dx, dy))
                # Q2: wide switches + 4-view stereo cube
                if panel == "aCb":
                    hits = "".join(
                        str(vi)
                        for vi in range(4)
                        if _point_near_edges(dx, dy, Q2_CUBE_EDGES[vi], 0.24)
                    )
                    return k, "s4cube", hits
                return k, "wide_" + panel, "".join(e for e in panel if c.stroke(e, dx, dy))
        return k, "gap", ""

    if k == 2:
        kind, active = _q3_views(lx, ly)
        return k, kind, "".join(str(v) for v in active)

    # k == 3 (Q4): Cage-free 3D AI-chan chibi inside anchored z=0 oval frame
    dx, dy = lx - OVAL_CX, ly - OVAL_CY
    ell = (dx / Q4_RX) ** 2 + (dy / Q4_RY) ** 2
    if ell <= 1.0:
        if ell >= 0.90:
            return k, "line", ""
        return k, "chibi4", ""
    return k, "gap", ""


def _synth_stealth(u, v, sag, m, rng, carriers_list):
    """Synthesize 4 balanced (exact 50% duty) 144x537 subapertures.

    Each item is (ft, fr_v, fr_sag): OFF apertures set fr_v in {0, 1/(2p)} to
    push radial diffraction outside the 400-700 nm cone while keeping fr_sag =
    fr_on so every individual track retains the exact same along-track profile!
    """
    mask = np.empty((m.bands, m.tracks, m.samples), bool)
    for i, item in enumerate(carriers_list):
        ft, fr_v, fr_sag = item if len(item) == 3 else (item[0], item[1], item[1])
        phase = rng.random()
        mask[i] = c.balanced(ft * u + fr_v * v + fr_sag * sag + phase)
    return mask


def _alloc_4ap(active_indices: list[int], all_carriers: list[tuple[float, float]],
               nyq_r: float, blank_cycle: tuple[int, int, int, int]):
    """4-aperture allocation with exact matched-f_t & matched-sag OFF apertures."""
    n = len(active_indices)
    if n == 0:
        return [
            (all_carriers[vi][0], 0.0 if (s % 2 == 0) else nyq_r, all_carriers[vi][1])
            for s, vi in enumerate(blank_cycle)
        ]
    if n == 1:
        c0 = all_carriers[active_indices[0]]
        return [(c0[0], c0[1], c0[1])] * 4
    if n == 2:
        c0, c1 = all_carriers[active_indices[0]], all_carriers[active_indices[1]]
        return [(c0[0], c0[1], c0[1]), (c1[0], c1[1], c1[1]), (c0[0], c0[1], c0[1]), (c1[0], c1[1], c1[1])]
    if n == 3:
        c0, c1, c2 = (all_carriers[i] for i in active_indices)
        return [(c0[0], c0[1], c0[1]), (c1[0], c1[1], c1[1]), (c2[0], c2[1], c2[1]), (c1[0], nyq_r, c1[1])]
    return [(all_carriers[i][0], all_carriers[i][1], all_carriers[i][1]) for i in active_indices[:4]]


def tile(grid: plate.Grid, b: int, j: int, point: np.ndarray, chibi: Chibi4View | None = None) -> np.ndarray:
    k, panel, lit = layout(float(point[0]), float(point[1]))
    m = grid.model(b)
    shape = (m.bands, m.tracks, m.samples)
    if panel in ("line", "index", "bars", "HIGH", "gap", "LOW", "flatL", "flatU"):
        high = panel in ("line", "index", "bars", "HIGH") or bool(lit)
        return plate.pack(np.full(shape, high, bool), grid.handedness)

    rng = np.random.default_rng([grid.seed, grid.turn(b), int(j)])
    u, sag = optics.arc(grid.radius(b), m)
    v = (np.arange(m.tracks) - m.tracks // 2)[:, None] * m.pitch
    nyq_r = 0.5 / m.pitch

    # Pure coupon rings (identical to Compass 02 for direct apples-to-apples optical reference)
    if panel.startswith(("T", "R")):
        period = int(panel[1:])
        coord = np.arange(m.samples) if panel[0] == "T" else np.arange(m.tracks)[:, None]
        mask = np.empty(shape, bool)
        for i in range(4):
            phase = rng.random()
            mask[i] = (coord / period + phase) % 1 < 0.5
        return plate.pack(mask, grid.handedness)
    if panel == "S":
        mask = np.empty(shape, bool)
        for i in range(4):
            _ = rng.random()
            mask[i].flat[:] = np.arange(mask[i].size) < mask[i].size // 2
            rng.shuffle(mask[i].reshape(-1))
        return plate.pack(mask, grid.handedness)
    if panel in ("O+", "O-", "G"):
        eye = {"O+": "U", "O-": "D", "G": "C"}[panel]
        ex, ey = c.EYES[eye]
        ft, fr = _carrier_xy(point, k, ex, ey, m)
        return plate.pack(_synth_stealth(u, v, sag, m, rng, [(ft, fr)] * 4), grid.handedness)

    # Q1: Cage-free sharp benchmark (LR, UD, 3-view aCb with 4-ap exclusive boost)
    if panel in ("LR", "UD"):
        c0 = _carrier_xy(point, k, *c.EYES[panel[0]], m)
        c1 = _carrier_xy(point, k, *c.EYES[panel[1]], m)
        active = [panel.index(ch) for ch in lit]
        specs = _alloc_4ap(active, [c0, c1], nyq_r, (0, 1, 0, 1))
        return plate.pack(_synth_stealth(u, v, sag, m, rng, specs), grid.handedness)

    if panel == "aCb":
        all_c = [_carrier_xy(point, k, *c.EYES[e], m) for e in "aCb"]
        active = ["aCb".index(ch) for ch in lit]
        specs = _alloc_4ap(active, all_c, nyq_r, (0, 1, 2, 1))
        return plate.pack(_synth_stealth(u, v, sag, m, rng, specs), grid.handedness)

    # Q2: Wide-window handheld-friendly LR & UD switches (+/-15 mm perpendicular fan!)
    if panel in ("wide_LR", "wide_UD"):
        base_panel = panel.split("_", 1)[1]
        if base_panel == "LR":
            fan0 = [_carrier_xy(point, k, c.EYES["L"][0], dy, m) for dy in WIDE_FAN]
            fan1 = [_carrier_xy(point, k, c.EYES["R"][0], dy, m) for dy in WIDE_FAN]
        else:
            fan0 = [_carrier_xy(point, k, dx, c.EYES["U"][1], m) for dx in WIDE_FAN]
            fan1 = [_carrier_xy(point, k, dx, c.EYES["D"][1], m) for dx in WIDE_FAN]
        if not lit:
            # Blank: symmetric 2+2 matched f_t & sag across the fan, f_r_v in {0, nyq_r}
            specs = [
                (fan0[1][0], 0.0, fan0[1][1]),
                (fan1[1][0], nyq_r, fan1[1][1]),
                (fan0[2][0], 0.0, fan0[2][1]),
                (fan1[2][0], nyq_r, fan1[2][1]),
            ]
        elif len(lit) == 1:
            specs = fan0 if lit == base_panel[0] else fan1
        else:
            # Shared stroke: 2 subapertures from each fan (inner +/-5 mm so both stay strong)
            specs = [fan0[1], fan1[1], fan0[2], fan1[2]]
        return plate.pack(_synth_stealth(u, v, sag, m, rng, specs), grid.handedness)

    # Q2 4-view stereo cube & Q3 deep multi-plane 3D sculpture
    if panel in ("s4cube", "q3_3d"):
        all_c = [_carrier_xy(point, k, ex, 0.0, m) for ex in STEREO4_X]
        active = [int(ch) for ch in lit]
        specs = _alloc_4ap(active, all_c, nyq_r, (0, 1, 2, 3))
        return plate.pack(_synth_stealth(u, v, sag, m, rng, specs), grid.handedness)

    # Q4: Cage-free 4-view stereo 3D AI-chan chibi (exact 50% duty, Bayer spatial dithering!)
    if panel == "chibi4":
        assert chibi is not None, "Chibi4View required for Q4"
        lx, ly = _rotate_global_to_local(k, float(point[0]), float(point[1]))
        lum4 = chibi.sample(lx - OVAL_CX, ly - OVAL_CY)
        thresh = float(BAYER4[b % 4, j % 4])
        all_c = [_carrier_xy(point, k, ex, 0.0, m) for ex in STEREO4_X]
        specs = []
        for vi in range(4):
            ft, fr = all_c[vi]
            if lum4[vi] > thresh:
                specs.append((ft, fr, fr))
            else:
                specs.append((ft, 0.0 if (vi % 2 == 0) else nyq_r, fr))
        return plate.pack(_synth_stealth(u, v, sag, m, rng, specs), grid.handedness)

    raise ValueError(f"Unhandled panel {panel}")


def render_key(grid: plate.Grid, out: Path, chibi: Chibi4View) -> Path:
    im = Image.new("RGB", (1560, 1140), "#101621")
    draw = ImageDraw.Draw(im)
    font = ImageFont.load_default(size=20)
    for b in range(grid.count):
        for j, (x, y) in enumerate(grid.positions(b)[0]):
            k, panel, lit = layout(float(x), float(y))
            if panel == "gap":
                continue
            color = "#f9efcd"
            if panel in ("LR", "UD", "aCb", "wide_LR", "wide_UD", "s4cube", "q3_3d"):
                color = (
                    "#273346"
                    if not lit
                    else "#ffd877"
                    if len(lit) > 1
                    else "#59cddc"
                    if lit in ("L", "U", "a", "0", "1")
                    else "#f58585"
                )
            elif panel == "chibi4":
                lx, ly = _rotate_global_to_local(k, float(x), float(y))
                v = float(chibi.sample(lx - OVAL_CX, ly - OVAL_CY).mean())
                g = int(np.clip(38 + 205 * v, 38, 245))
                color = (g, int(g * 0.92), min(255, int(g * 1.05)))
            elif panel in c.COUPONS:
                color = (
                    "#f9efcd"
                    if panel == "HIGH"
                    else "#273346"
                    if panel == "LOW"
                    else "#7ca49b"
                )
            elif panel.startswith("flat") and not lit:
                color = "#202735"
            px, py = round(570 + 9.8 * x), round(570 - 9.8 * y)
            draw.rectangle((px - 1, py - 1, px + 1, py + 1), fill=color)
    for k in range(4):
        a = k * math.pi / 2
        draw.text(
            (570 + 203 * math.cos(a), 570 - 203 * math.sin(a)),
            f"Q{k + 1}",
            font=font,
            anchor="mm",
        )
    draw.text(
        (570, 570),
        "COMPASS 03\nCAGE-FREE + 10-BIT POST-DC\nDATA SIDE (+Y UP, +X RIGHT)",
        font=font,
        anchor="mm",
        align="center",
    )
    lines = [
        "ALL 4 QUARTERS: 10-BIT POST-DC",
        "HIGH=1110011101  LOW=0000101011",
        "All OFF apertures: f_r in {0, 1/2p}",
        "Zero random-noise static cage!",
        "",
        "Q1 (1 pip, East): Benchmark",
        "  Sharp L/R, U/D, 4-ap a/C/b cube",
        "  Static L & up density controls",
        "",
        "Q2 (2 pips, North): Wide Handheld",
        "  40 mm wide L/R & U/D fans",
        "  4-view stereo cube (-48..+48 mm)",
        "",
        "Q3 (3 pips, West): Deep 3D Stack",
        "  z=0 ring, z=-10 star, z=-20 cube",
        "  4 stereo views (-48..+48 mm)",
        "",
        "Q4 (4 pips, South): 3D AI Chibi",
        "  Dragon-chan z=-16..-2 mm",
        "  4 stereo views, 50% duty Bayer",
        "",
        "Viewing (centered light!):",
        "  Source: 11 cm over center hole",
        "  Eye: ~53 cm away (or phone 19 cm)",
        "  Rotate quarter to 3 o'clock",
    ]
    for i, text in enumerate(lines):
        draw.text((1140, 48 + 34 * i), text, fill="#d7e0ea", font=font)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.png")
    im.save(tmp)
    tmp.replace(out)
    return out


def render_stereo_preview(out: Path, chibi: Chibi4View) -> Path:
    """Save a 4-view horizontal stereo strip of Q3 sculpture + Q4 chibi for visual QA."""
    res = chibi.res
    strip = np.zeros((res * 2 + 20, res * 4 + 30, 3), dtype=np.uint8)
    ys, xs = np.mgrid[0:res, 0:res]
    q3_x = OVAL_CX + (xs + 0.5) / res * (2 * Q3_RX) - Q3_RX
    q3_y = OVAL_CY + Q3_RY - (ys + 0.5) / res * (2 * Q3_RY)
    for vi in range(4):
        # Q3 view vi
        q3_img = np.zeros((res, res), dtype=np.uint8)
        for iy in range(0, res, 1):
            for ix in range(0, res, 1):
                kind, act = _q3_views(float(q3_x[iy, ix]), float(q3_y[iy, ix]))
                if kind == "line":
                    q3_img[iy, ix] = 160
                elif kind == "q3_3d" and vi in act:
                    q3_img[iy, ix] = 255
        xoff = vi * (res + 10)
        strip[0:res, xoff : xoff + res] = np.stack([q3_img] * 3, axis=-1)
        # Q4 chibi view vi (Bayer dithered)
        bayer = np.tile(BAYER4, (res // 4 + 1, res // 4 + 1))[:res, :res]
        ch = (chibi.views[vi] > bayer).astype(np.uint8) * 255
        strip[res + 20 : 2 * res + 20, xoff : xoff + res] = np.stack([ch] * 3, axis=-1)
    out.parent.mkdir(parents=True, exist_ok=True)
    im = Image.fromarray(strip)
    im.save(out)
    return out


def build_plate(fit_path: Path, out_dir: Path, maps_dir: Path | None,
                first: int, count: int, jobs: int = 8) -> dict:
    fit_data = json.loads(fit_path.read_text())["fit"]
    grid = plate.Grid(
        fit_data["u"],
        fit_data["v"],
        fit_data["bit_nm_assumed"],
        handedness=-1,
        seed=123,
        sectors=12200000,
    )
    if not (0 <= first < first + count <= grid.count):
        raise ValueError(f"Band range [{first}, {first + count}) outside 0..{grid.count}")
    chibi = Chibi4View(maps_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    config = dict(version=1, **asdict(grid), first_turn=grid.turn(first), bands=count)
    design = {
        "name": "compass03",
        "config": config,
        "first_index": first,
        "total_available": grid.count,
        "fit_sha256": plate.sha(fit_path),
        "maps_sha256": chibi.maps_sha256,
        "stereo4_x": list(STEREO4_X),
        "wide_fan": list(WIDE_FAN),
        "versions": [platform.python_version(), np.__version__, scipy.__version__],
    }
    dpath = out_dir / "design.json"
    if dpath.exists():
        if json.loads(dpath.read_text()) != design:
            raise ValueError("Design mismatch in existing output directory")
    else:
        plate.publish(dpath, design)

    render_key(grid, out_dir / "key.png", chibi)

    receipt = out_dir / "progress.json"
    rows = json.loads(receipt.read_text()) if receipt.exists() else []
    for i, row in enumerate(rows):
        p_band = out_dir / f"band-{i:04d}.npy"
        if row != {"band": i, "tiles": grid.tiles(first + i), "sha256": plate.sha(p_band)}:
            raise ValueError(f"Corrupt receipt or band {i}")

    print(grid.count, sum(grid.tiles(b) for b in range(grid.count)),
          sum(grid.tiles(b) for b in range(grid.count)) * 576 * 68, flush=True)

    for i in range(len(rows), count):
        b = first + i
        t0 = time.monotonic()
        pts = grid.positions(b)[0]
        n = len(pts)
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            tiles_arr = np.stack(
                list(pool.map(lambda j, b=b, pts=pts: tile(grid, b, j, pts[j], chibi), range(n)))
            )
        p_band = out_dir / f"band-{i:04d}.npy"
        tmp = out_dir / f"band-{i:04d}.tmp.npy"
        np.save(tmp, tiles_arr)
        tmp.replace(p_band)
        row = {"band": i, "tiles": n, "sha256": plate.sha(p_band)}
        rows.append(row)
        plate.publish(receipt, rows)
        print(f"{b} {time.monotonic() - t0:.2f} {row}", flush=True)

    final = {**config, "rows": rows}
    plate.publish(out_dir / "plate.json", final)
    # Validate via bulk.Plate
    checked = bulk.Plate(out_dir)
    print(f"plate v1 {checked.hash}", flush=True)
    return {"plate_sha256": checked.hash, "bands": count}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fit", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--maps", type=Path, default=DEFAULT_MAPS)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--bands", nargs=2, type=int, metavar=("FIRST", "COUNT"))
    parser.add_argument("--preview-only", action="store_true")
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    fit_data = json.loads(args.fit.read_text())["fit"]
    grid = plate.Grid(fit_data["u"], fit_data["v"], fit_data["bit_nm_assumed"], handedness=-1, seed=123, sectors=12200000)
    if args.preview_only:
        chibi = Chibi4View(args.maps)
        render_key(grid, args.out / "key.png", chibi)
        render_stereo_preview(args.out / "stereo_preview.png", chibi)
        print("Previews saved to", args.out)
        return
    if args.full:
        first, count = 0, grid.count
    elif args.bands:
        first, count = args.bands
    else:
        raise SystemExit("Pass --full, --bands FIRST COUNT, or --preview-only")
    build_plate(args.fit, args.out, args.maps, first, count, args.jobs)


if __name__ == "__main__":
    main()
