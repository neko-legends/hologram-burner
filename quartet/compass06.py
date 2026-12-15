"""Compass VI: Native-pit side-lit binocular 3D Silver Dragon & RGB iridescent BD-R."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import io
import json
import math
import os
from pathlib import Path
import struct
import tempfile
import time
import zipfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter, maximum_filter, minimum_filter

from hologram import bulk, master, trellis_channel as tc
from hologram.bulk import BASE, SIZE, UNIT, directory, regular, require
from quartet import silver04

FIT_SHA256 = "7051f2e2e2c751bba25579420976034f67879e9c9fe1894107da88245b46a4e4"
C04_ZIP_SHA256 = "fd650c1436879b9e311b10a50d2a5d1b3499db56aa6c34b39473b386146a1915"

ROLE_DARK = 0
ROLE_PORTRAIT = 1
ROLE_STAR_L = 2
ROLE_STAR_R = 3
ROLE_GEM_NEAR = 4
ROLE_GEM_FAR = 5
ROLE_BEZEL = 6
ROLE_SOUTH_RGB = 7
ROLE_SWATCH = 8
ROLE_FRAME = 9

SOUTH_PRIMARIES_UM = {
    "blue": 0.462,
    "cyan": 0.496,
    "green": 0.534,
    "gold": 0.576,
    "red": 0.624,
}

# Six unwarped physical native-pit calibration swatches (in channel bits T = 0.0745 um)
SWATCH_SPECS = (
    ("6.0T", -16.4, -30.0, 6.00),
    ("9.0T", -16.4, -34.2, 9.00),
    ("10.2T", -16.4, -38.4, 10.20),
    ("11.5T", +16.4, -30.0, 11.50),
    ("13.0T", +16.4, -34.2, 13.00),
    ("14.8T", +16.4, -38.4, 14.80),
)


@dataclass(frozen=True)
class Bench:
    lamp_mm: tuple[float, float, float] = (-190.0, 0.0, 200.0)
    eye_left_mm: tuple[float, float, float] = (-32.0, 0.0, 350.0)
    eye_right_mm: tuple[float, float, float] = (32.0, 0.0, 350.0)
    stereo_wave_um: float = 0.550

    @property
    def eye_mid_mm(self) -> tuple[float, float, float]:
        return tuple(0.5 * (a + b) for a, b in zip(self.eye_left_mm, self.eye_right_mm))

    def tangential_delta(
        self,
        x_mm: np.ndarray,
        y_mm: np.ndarray,
        eye_mm: tuple[float, float, float],
        lamp_mm: tuple[float, float, float] | None = None,
    ) -> np.ndarray:
        """Return |((u_lamp + u_eye) . t_hat)| for clockwise data-side tangent t_hat = (y/r, -x/r)."""
        lx, ly, lz = self.lamp_mm if lamp_mm is None else lamp_mm
        ex, ey, ez = eye_mm
        r = np.maximum(1e-6, np.hypot(x_mm, y_mm))
        tx = y_mm / r
        ty = -x_mm / r

        dlx, dly, dlz = lx - x_mm, ly - y_mm, lz
        nl = np.sqrt(dlx * dlx + dly * dly + dlz * dlz)
        dex, dey, dez = ex - x_mm, ey - y_mm, ez
        ne = np.sqrt(dex * dex + dey * dey + dez * dez)

        qx = dlx / nl + dex / ne
        qy = dly / nl + dey / ne
        return np.abs(qx * tx + qy * ty)

    def tangential_deltas(
        self, x_mm: np.ndarray, y_mm: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return (
            self.tangential_delta(x_mm, y_mm, self.eye_left_mm),
            self.tangential_delta(x_mm, y_mm, self.eye_right_mm),
            self.tangential_delta(x_mm, y_mm, self.eye_mid_mm),
        )


def _load_font(size_px: int, serif: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        (
            "/usr/share/fonts/liberation/LiberationSerif-Bold.ttf",
            "/usr/share/fonts/TTF/DejaVuSerif-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf",
        )
        if serif
        else (
            "/home/jun/.local/share/fonts/inter/Inter-SemiBold.ttf",
            "/usr/share/fonts/liberation/LiberationSans-Bold.ttf",
            "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        )
    )
    for path in candidates:
        if os.path.isfile(path):
            return ImageFont.truetype(path, max(8, int(size_px)))
    try:
        return ImageFont.load_default(size=max(8, int(size_px)))
    except TypeError:
        return ImageFont.load_default()


def render_c04_mesh_stereo(
    zip_path: Path,
    bench: Bench = Bench(),
    *,
    pix_per_mm: int = 40,
    z_relief_gain: float = 1.20,
    verify_sha: bool = True,
) -> dict[str, np.ndarray]:
    """Render true opposing 3D pinhole Left & Right views of the 255,886-triangle C04 Silver Dragon mesh."""
    raw_zip = regular(Path(zip_path)).read_bytes()
    if verify_sha:
        require(
            hashlib.sha256(raw_zip).hexdigest() == C04_ZIP_SHA256,
            f"Unexpected C04 mesh archive SHA-256: {zip_path}",
        )
    with zipfile.ZipFile(io.BytesIO(raw_zip)) as zf:
        glb = zf.read("chatgpt-child/chatgpt-child.glb")

    require(glb[:4] == b"glTF", "Invalid GLB header")
    json_len = struct.unpack("<I", glb[12:16])[0]
    meta = json.loads(glb[20 : 20 + json_len])
    bin_raw = glb[20 + json_len + 8 :]

    def access(idx: int, dtype: str, dim: int) -> np.ndarray:
        bv = meta["bufferViews"][idx]
        item = np.dtype(dtype).itemsize
        return np.frombuffer(
            bin_raw, dtype, offset=bv["byteOffset"], count=bv["byteLength"] // item
        ).reshape(-1, dim)

    require(meta["nodes"] == [{"mesh": 0, "name": "C04_Full_Working_Mesh"}], "Unexpected GLB node")
    pos_raw = access(0, "<f4", 3)
    nrm_raw = access(1, "<f4", 3)
    uv_raw = access(2, "<f4", 2)
    faces = access(3, "<u4", 3)
    tex_bytes = access(4, "u1", 1).ravel().tobytes()
    with Image.open(io.BytesIO(tex_bytes)) as tim:
        tex = np.asarray(tim.convert("RGB"), dtype=np.float32) / 255.0

    require(faces.shape == (255886, 3) and int(faces.max()) < len(pos_raw), "Invalid C04 triangle buffer")

    scale = 46.0
    center_y = 40.5
    pos = (pos_raw.astype(np.float64) - np.array([0.0, 0.735, 0.055])) * scale
    pos[:, 1] += center_y
    pos[:, 2] *= float(z_relief_gain)

    w = 32 * pix_per_mm
    h = 32 * pix_per_mm
    x0 = -16.0
    y0 = center_y + 16.0
    th, tw = tex.shape[:2]

    views_lum = []
    views_z = []
    for eye_mm in (bench.eye_left_mm, bench.eye_right_mm):
        ex, ey, ez = eye_mm
        z = pos[:, 2]
        denom = ez - z
        require(np.all(denom > 20.0), "Mesh vertex behind or too close to eye plane")
        sx = (pos[:, 0] * ez - z * ex) / denom
        sy = (pos[:, 1] * ez - z * ey) / denom
        px = (sx - x0) * pix_per_mm - 0.5
        py = (y0 - sy) * pix_per_mm - 0.5
        verts_8 = np.column_stack([px, py, z, uv_raw, nrm_raw]).astype(np.float64)
        proj = tc.project_triangles(w, h, ez, verts_8, faces)

        zbuf = proj[..., 0]
        hit = zbuf > -1e8
        # Bilinear texture sample with wrap
        u_px = np.mod(proj[..., 1], 1.0) * (tw - 1)
        v_px = np.mod(proj[..., 2], 1.0) * (th - 1)
        u0 = np.floor(u_px).astype(np.int32)
        v0 = np.floor(v_px).astype(np.int32)
        u1 = np.minimum(tw - 1, u0 + 1)
        v1 = np.minimum(th - 1, v0 + 1)
        fu = (u_px - u0)[..., None]
        fv = (v_px - v0)[..., None]
        rgb = (
            (1 - fu) * (1 - fv) * tex[v0, u0]
            + fu * (1 - fv) * tex[v0, u1]
            + (1 - fu) * fv * tex[v1, u0]
            + fu * fv * tex[v1, u1]
        )

        nn = proj[..., 3:6].copy()
        nn /= np.maximum(1e-4, np.linalg.norm(nn, axis=2, keepdims=True))
        key = np.clip(nn @ np.array([-0.49, 0.58, 0.65], dtype=np.float32), 0.0, 1.0)
        rim = np.clip(nn[..., 2], 0.0, 1.0)
        base_lum = (rgb @ np.array([0.22, 0.68, 0.10], dtype=np.float32)) ** 1.35
        lum = base_lum * (0.44 + 0.56 * key) * (0.68 + 0.32 * rim)
        lum[~hit] = 0.0
        # Sharpen anime linework and catchlights; ink true depth-occlusion contours
        lum = np.clip(1.10 * lum + 0.46 * (lum - gaussian_filter(lum, 2.6)), 0.0, 1.0)
        gap = maximum_filter(zbuf, 5) - minimum_filter(zbuf, 5)
        lum[hit & (gap > 1.8)] *= 0.28
        # Keep interior silhouette visibly above jet-black 6.00T background while preserving contrast
        lum[hit] = np.clip(0.12 + 0.88 * (lum[hit] ** 0.88), 0.0, 1.0)
        lum[~hit] = 0.0
        # Smooth waist taper near inner radius r ~ 25.4 mm
        y_row_mm = y0 - (np.arange(h, dtype=np.float32) + 0.5) / pix_per_mm
        taper = np.clip((y_row_mm - 25.1) / 1.6, 0.0, 1.0)[:, None]
        lum *= taper
        views_lum.append(lum.astype(np.float32))
        views_z.append(np.where(hit & (taper > 0.05), zbuf, -1e9).astype(np.float32))

    # Non-occluded disparity ground truth on disc (x_R - x_L = -B * Z / (D - Z))
    ez = bench.eye_left_mm[2]
    ipd = bench.eye_right_mm[0] - bench.eye_left_mm[0]
    zz_l = views_z[0]
    disp_mm = np.where(zz_l > -1e8, -zz_l * ipd / np.maximum(1.0, ez - zz_l), 0.0).astype(np.float32)
    yy, xx = np.indices((h, w), dtype=np.float32)
    xr = np.clip(np.rint(xx + disp_mm * pix_per_mm).astype(np.int32), 0, w - 1)
    zr_at_l = views_z[1][yy.astype(np.int32), xr]
    non_occ = (
        (zz_l > -1e8)
        & (np.abs(zr_at_l - zz_l) < 0.12)
        & ((maximum_filter(zz_l, 7) - minimum_filter(zz_l, 7)) < 1.0)
    )

    return {
        "left_lum": views_lum[0],
        "right_lum": views_lum[1],
        "left_z": views_z[0],
        "right_z": views_z[1],
        "disp_mm": disp_mm,
        "valid_disp": non_occ,
        "x0_mm": np.float32(x0),
        "y0_mm": np.float32(y0),
        "pix_per_mm": np.int32(pix_per_mm),
    }


def render_sample_dragon_stereo(
    maps_dir: Path = silver04.MAPS,
    bench: Bench = Bench(),
    *,
    pix_per_mm: int = 20,
) -> dict[str, np.ndarray]:
    """Self-contained stereo portrait fallback from repo-bundled `studio/public/samples/dragon`."""
    portrait = silver04.Portrait(maps_dir)
    w = 32 * pix_per_mm
    h = 32 * pix_per_mm
    x0 = -16.0
    y0 = 40.5 + 16.0
    xs = x0 + (np.arange(w, dtype=np.float64) + 0.5) / pix_per_mm
    ys = y0 - (np.arange(h, dtype=np.float64) + 0.5) / pix_per_mm
    xx, yy = np.meshgrid(xs, ys)
    sampled = portrait.sample(xx, yy)
    taper = np.clip((ys - 25.1) / 1.6, 0.0, 1.0)[:, None]
    left_lum = (sampled[..., 0] * taper).astype(np.float32)
    right_lum = (sampled[..., 2] * taper).astype(np.float32)
    return {
        "left_lum": left_lum,
        "right_lum": right_lum,
        "x0_mm": np.float32(x0),
        "y0_mm": np.float32(y0),
        "pix_per_mm": np.int32(pix_per_mm),
    }


def _draw_celestial_wings_and_text(grid_n: int, extent_mm: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return boolean masks `(wing_frame, title_gold, subtitle_cyan)` on the `grid_n x grid_n` disc grid."""
    b = grid_n / (2.0 * extent_mm)
    c = grid_n / 2.0
    wing_im = Image.new("L", (grid_n, grid_n), 0)
    dw = ImageDraw.Draw(wing_im)

    def xy(x: float, y: float) -> tuple[int, int]:
        return (round(c + b * x), round(c - b * y))

    def arc_pt(r: float, deg: float) -> tuple[float, float]:
        rad = math.radians(deg)
        return r * math.cos(rad), r * math.sin(rad)

    def stroke_pts(pts, width_mm: float = 0.32, val: int = 255):
        dw.line([xy(p[0], p[1]) for p in pts], fill=val, width=max(1, round(b * width_mm)))

    def poly_pts(pts, val: int = 255):
        dw.polygon([xy(p[0], p[1]) for p in pts], fill=val)

    def ring(r: float, a0: float, a1: float, width_mm: float = 0.30, ctr=(0.0, 0.0)):
        n = max(8, round(abs(a1 - a0) * 2.5))
        pts = [(ctr[0] + arc_pt(r, t)[0], ctr[1] + arc_pt(r, t)[1]) for t in np.linspace(a0, a1, n)]
        stroke_pts(pts, width_mm)

    def dot(x: float, y: float, r: float = 0.30, val: int = 255):
        dw.ellipse([xy(x - r, y + r), xy(x + r, y - r)], fill=val)

    def flare(x: float, y: float, r: float = 1.0, val: int = 255):
        base = np.array(
            [(0, 1), (0.14, 0.22), (0.78, 0), (0.14, -0.22), (0, -1), (-0.14, -0.22), (-0.78, 0), (-0.14, 0.22)]
        ) * r
        poly_pts(base + np.array([x, y]), val)

    def diamond(x: float, y: float, h_mm: float, w_mm: float | None = None, val: int = 255):
        wm = h_mm * 0.68 if w_mm is None else w_mm
        poly_pts([(x - wm, y), (x, y + h_mm), (x + wm, y), (x, y - h_mm)], val)

    def bez(p0, p1, p2, p3):
        t = np.linspace(0.0, 1.0, 80)[:, None]
        p0, p1, p2, p3 = map(np.asarray, (p0, p1, p2, p3))
        return (1 - t) ** 3 * p0 + 3 * t * (1 - t) ** 2 * p1 + 3 * t ** 2 * (1 - t) * p2 + t ** 3 * p3

    def bpath(p0, * triples):
        out = [np.asarray(p0, float)]
        for i in range(0, len(triples), 3):
            out.extend(bez(out[-1], triples[i], triples[i + 1], triples[i + 2]))
        return np.array(out)

    # Outer & inner astrolabe rings (leaving clean archways at 12 o'clock and 6 o'clock)
    for r, w_mm in ((55.45, 0.42), (54.40, 0.26)):
        ring(r, -244, 64, w_mm)
    ring(55.48, 64, 116, 0.26)
    for r, w_mm in ((26.45, 0.34), (27.45, 0.25)):
        ring(r, -62, 62, w_mm)
        ring(r, 118, 242, w_mm)

    for sign in (-1, 1):
        for j in range(28, 142):
            t = -90 + 1.04 * j
            if j % 10 == 0:
                stroke_pts([(sign * x, y) for x, y in (arc_pt(52.95, t), arc_pt(54.35, t))], 0.40)
            else:
                x, y = arc_pt(53.45, t)
                dot(sign * x, y, 0.15 if j % 5 else 0.28)

    # Sparse night-sky stars outside portrait (12 o'clock) and south showcase (6 o'clock)
    rng = np.random.default_rng(7606)
    for _ in range(260):
        rr = math.sqrt(rng.uniform(29.5 ** 2, 52.0 ** 2))
        ang = rng.uniform(0.0, 360.0)
        x, y = arc_pt(rr, ang)
        if abs(x) < 18.5 and y > 22.5:
            continue
        if abs(x) < 23.5 and y < -24.5:
            continue
        if abs(x) > 29.0 and y > -20.5:
            continue
        dot(x, y, rng.uniform(0.12, 0.24))

    # Symmetric folded dragon wings, flanking crescents, dangling gems & resolution bar ladders
    for s in (-1, 1):
        def s_stroke(pts, w_mm=0.36):
            stroke_pts(pts * np.array([s, 1.0]), w_mm)

        def s_fill(pts, val=255):
            poly_pts(pts * np.array([s, 1.0]), val)

        s_stroke(bpath((17.5, 51.4), (26.9, 45.8), (26.4, 32.4), (18.55, 25.9)), 0.44)
        cres = bpath(
            (17.55, 51.65), (28.35, 44.6), (27.1, 31.7), (16.2, 25.1),
            (24.35, 32.0), (25.2, 44.6), (17.55, 51.65)
        )
        s_fill(cres)
        for x, y, r in (
            (19.7, 44.3, 1.20), (24.45, 27.8, 1.10), (28.0, 34.9, 1.20),
            (32.0, 36.4, 2.05), (34.9, 33.0, 1.10), (37.1, -29.6, 1.45),
            (31.6, -28.0, 1.05), (32.4, -20.2, 1.25),
        ):
            flare(s * x, y, r)

        top = bpath((16.5, 26.8), (23.5, 28.2), (29.5, 28.8), (33.0, 31.9), (36.3, 26.8), (45.6, 26.8), (51.4, 7.8))
        brow = bpath((16.5, 26.2), (23.5, 26.6), (30.2, 27.2), (32.8, 29.8), (37.0, 25.3), (45.0, 24.8), (51.4, 7.8))
        s_fill(np.vstack([top, brow[::-1]]))
        s_stroke(top, 0.44)
        s_stroke(brow, 0.28)

        web = bpath(
            (51.4, 7.8), (46.9, 9.6), (42.9, 2.2), (47.6, -8.6),
            (43.4, -6.9), (39.0, -12.2), (40.2, -21.5),
            (35.1, -17.9), (32.0, -17.8), (29.1, -19.0),
            (27.2, -7.0), (29.8, 12.1), (16.5, 26.5),
        )
        s_stroke(web, 0.54)
        for r_d, col in ((2.4, 255), (1.95, 0), (1.2, 255)):
            diamond(33.0 * s, 31.0, r_d, r_d * 0.8, col)

        for tip, b1, c1 in (
            ((47.6, -8.6), (33.4, 23.3), (39.0, 5.4)),
            ((40.2, -21.5), (28.6, 21.1), (32.6, -9.2)),
            ((29.1, -19.0), (31.0, 24.0), (27.2, -2.5)),
            ((51.4, 7.8), (32.2, 25.9), (43.1, 20.0)),
        ):
            pa = bpath((33.0, 30.0), b1, c1, tip)
            pb = bpath((33.0, 30.0), (b1[0] - 1.8, b1[1] - 1.0), (c1[0] - 0.25, c1[1] - 0.4), tip)
            s_fill(np.vstack([pa, pb[::-1]]))
            s_stroke(pa, 0.30)

        for x, y, drop in ((47.6, -8.5, 9.0), (40.15, -21.1, 5.2), (29.2, -19.0, 6.2)):
            stroke_pts([(s * x, y), (s * x, y - drop + 0.95)], 0.26)
            dot(s * x, y - drop * 0.4, 0.42)
            diamond(s * x, y - drop, 1.80, 0.80, 255)
            diamond(s * x, y - drop, 0.65, 0.30, 0)

        # Resolution bar pairs (0.25, 0.35, 0.50, 0.70 mm)
        for j, w_bar in enumerate((0.25, 0.35, 0.50, 0.70)):
            for k in (-1, 1):
                t = -50.0 + j * 3.6 + k * 1.25 * w_bar
                stroke_pts([(s * x, y) for x, y in (arc_pt(48.0, t), arc_pt(51.2, t))], w_bar)

    # Curved 6 o'clock lettering on separate masks for multi-color iridescent encoding
    def curved_text_mask(text: str, radius_mm: float, size_mm: float, tracking_mm: float, serif: bool) -> np.ndarray:
        canvas = Image.new("L", (grid_n, grid_n), 0)
        fnt = _load_font(round(size_mm * b), serif=serif)
        adv = np.array([fnt.getlength(ch) / b + tracking_mm for ch in text], dtype=np.float64)
        positions = np.cumsum(adv) - adv * 0.5 - adv.sum() * 0.5
        ds = max(16, int(2.3 * size_mm * b))
        for x_arc, ch in zip(positions, text):
            if ch == " ":
                continue
            ang = x_arc / radius_mm
            ux, uy = xy(radius_mm * math.sin(ang), -radius_mm * math.cos(ang))
            piece = Image.new("L", (ds, ds), 0)
            td = ImageDraw.Draw(piece)
            box = fnt.getbbox(ch)
            td.text(
                (ds * 0.5 - (box[0] + box[2]) * 0.5, ds * 0.5 - (box[1] + box[3]) * 0.5),
                ch,
                font=fnt,
                fill=255,
                stroke_width=max(1, round(0.06 * b)),
                stroke_fill=255,
            )
            piece = piece.rotate(math.degrees(ang), resample=Image.Resampling.BICUBIC)
            x_tl = ux - ds // 2
            y_tl = uy - ds // 2
            canvas.paste(255, (x_tl, y_tl, x_tl + ds, y_tl + ds), piece)
        return np.asarray(canvas) >= 128

    title_gold = curved_text_mask("SILVER DRAGON", 47.7, 3.90, 0.40, serif=True)
    subtitle_cyan = curved_text_mask("C O M P A S S   V I", 52.0, 2.15, 0.14, serif=False)
    return (np.asarray(wing_im) >= 128), title_gold, subtitle_cyan


def build_compass06_grid(
    *,
    grid_n: int = 2400,
    extent_mm: float = 60.0,
    bench: Bench = Bench(),
    c04_zip_path: Path | None = None,
    sample_maps_dir: Path = silver04.MAPS,
) -> dict[str, object]:
    """Synthesize the complete `(grid_n, grid_n, 4)` uint8 `(w_A, w_B, qidx_A, qidx_B)` Compass VI disc map."""
    require(grid_n >= 400 and grid_n % 2 == 0, "grid_n must be an even integer >= 400")
    scale = grid_n / (2.0 * extent_mm)
    xs = -extent_mm + (np.arange(grid_n, dtype=np.float64) + 0.5) / scale
    ys = extent_mm - (np.arange(grid_n, dtype=np.float64) + 0.5) / scale
    xx, yy = np.meshgrid(xs, ys)
    rr = np.hypot(xx, yy)
    annulus = (rr >= 25.45) & (rr <= 55.75)

    dt_l, dt_r, dt_mid = bench.tangential_deltas(xx, yy)

    grid_rgba = np.zeros((grid_n, grid_n, 4), dtype=np.uint8)
    roles = np.zeros((grid_n, grid_n), dtype=np.uint8)
    left_intent = np.zeros((grid_n, grid_n), dtype=np.float32)
    right_intent = np.zeros((grid_n, grid_n), dtype=np.float32)

    # Precompute 3D ray-matched stereo ladder indices across the 12 o'clock sector
    per_l = bench.stereo_wave_um / np.maximum(1e-6, dt_l)
    per_r = bench.stereo_wave_um / np.maximum(1e-6, dt_r)
    per_mid_stereo = bench.stereo_wave_um / np.maximum(1e-6, dt_mid)
    q_stereo_l = tc.quantize_period_um(per_l).astype(np.uint8)
    q_stereo_r = tc.quantize_period_um(per_r).astype(np.uint8)
    q_stereo_mid = tc.quantize_period_um(per_mid_stereo).astype(np.uint8)

    # 1. 12 o'clock Binocular 3D Silver Dragon Portrait (|x| < 16 mm, y in [24.5, 56.5] mm)
    if c04_zip_path is not None:
        stereo = render_c04_mesh_stereo(c04_zip_path, bench=bench, pix_per_mm=40)
    else:
        stereo = render_sample_dragon_stereo(sample_maps_dir, bench=bench, pix_per_mm=20)

    p_pix = int(stereo["pix_per_mm"])
    p_x0 = float(stereo["x0_mm"])
    p_y0 = float(stereo["y0_mm"])
    lum_l_src = stereo["left_lum"]
    lum_r_src = stereo["right_lum"]
    ph, pw = lum_l_src.shape

    in_port_box = annulus & (np.abs(xx) < 15.95) & (yy > 24.8) & (yy < 55.65)
    pu = np.clip(((xx - p_x0) * p_pix).astype(np.int32), 0, pw - 1)
    pv = np.clip(((p_y0 - yy) * p_pix).astype(np.int32), 0, ph - 1)

    # 2x2 box filter when source raster is finer than disc grid
    if p_pix >= int(round(scale * 1.8)):
        pu1 = np.minimum(pw - 1, pu + 1)
        pv1 = np.minimum(ph - 1, pv + 1)
        lum_l = 0.25 * (lum_l_src[pv, pu] + lum_l_src[pv, pu1] + lum_l_src[pv1, pu] + lum_l_src[pv1, pu1])
        lum_r = 0.25 * (lum_r_src[pv, pu] + lum_r_src[pv, pu1] + lum_r_src[pv1, pu] + lum_r_src[pv1, pu1])
    else:
        lum_l = lum_l_src[pv, pu]
        lum_r = lum_r_src[pv, pu]

    port_active = in_port_box & ((lum_l > 0.02) | (lum_r > 0.02))
    # Verify 100% of active portrait pixels lie strictly inside legal [6.5T, 15.9T] native-pit window
    require(
        bool(
            np.all(
                (per_l[port_active] >= 6.5 * tc.T_UM)
                & (per_l[port_active] <= 15.95 * tc.T_UM)
                & (per_r[port_active] >= 6.5 * tc.T_UM)
                & (per_r[port_active] <= 15.95 * tc.T_UM)
            )
        ),
        "Portrait stereo carrier exceeded legal native-pit [6.5T, 15.95T] window",
    )

    # Area weights: up to 127/255 (~50%) Left + 127/255 (~50%) Right, remainder 6.00T dark field!
    wa_port = np.rint(127.0 * np.clip(lum_l, 0.0, 1.0)).astype(np.uint8)
    wb_port = np.rint(127.0 * np.clip(lum_r, 0.0, 1.0)).astype(np.uint8)
    grid_rgba[port_active, 0] = wa_port[port_active]
    grid_rgba[port_active, 1] = wb_port[port_active]
    grid_rgba[port_active, 2] = q_stereo_l[port_active]
    grid_rgba[port_active, 3] = q_stereo_r[port_active]
    roles[port_active] = ROLE_PORTRAIT
    left_intent[port_active] = lum_l[port_active]
    right_intent[port_active] = lum_r[port_active]

    # 2. Four Flanking Optical Diagnostic Diamonds (no overlap with portrait!)
    def diamond_norm(cx: float, cy: float, w_mm: float, h_mm: float) -> np.ndarray:
        return np.abs(xx - cx) / w_mm + np.abs(yy - cy) / h_mm

    for side in (-1, 1):
        for kind_idx, (cx, cy, wm, hm) in enumerate(((side * 12.6, 44.60, 1.75, 2.35), (side * 11.1, 50.10, 1.75, 1.85))):
            outer = annulus & (diamond_norm(cx, cy, wm + 0.60, hm + 0.78) <= 1.0)
            bezel = outer & (diamond_norm(cx, cy, wm + 0.22, hm + 0.30) >= 1.0) & (
                diamond_norm(cx, cy, wm + 0.52, hm + 0.68) <= 1.0
            )
            interior = annulus & (diamond_norm(cx, cy, wm, hm) <= 1.0)
            require(not np.any(roles[outer] != ROLE_DARK), f"Diagnostic diamond at ({cx}, {cy}) overlaps portrait")

            # Clear guard moat around diamond to jet-black 6.00T
            grid_rgba[outer] = 0
            # Crisp midpoint-carrier bezel visible equally to both eyes at z = 0
            grid_rgba[bezel, 0] = 220
            grid_rgba[bezel, 1] = 0
            grid_rgba[bezel, 2] = q_stereo_mid[bezel]
            grid_rgba[bezel, 3] = 0
            roles[bezel] = ROLE_BEZEL
            left_intent[bezel] = 0.85
            right_intent[bezel] = 0.85

            if kind_idx == 0:
                # Lower pair: reciprocal 4-point diagnostic stars (Left-only vs Right-only)
                star = interior & (
                    (np.sqrt(np.abs(xx - cx) / 1.32) + np.sqrt(np.abs(yy - cy) / 1.88)) <= 1.18
                )
                if side < 0:
                    grid_rgba[star, 0] = 235
                    grid_rgba[star, 1] = 0
                    grid_rgba[star, 2] = q_stereo_l[star]
                    roles[star] = ROLE_STAR_L
                    left_intent[star] = 1.0
                else:
                    grid_rgba[star, 0] = 0
                    grid_rgba[star, 1] = 235
                    grid_rgba[star, 2] = q_stereo_l[star]
                    grid_rgba[star, 3] = q_stereo_r[star]
                    roles[star] = ROLE_STAR_R
                    right_intent[star] = 1.0
            else:
                # Upper pair: opposite horizontal stereo disparity gems (+0.55 mm near on left, -0.55 mm far on right)
                shift = 0.55 if side < 0 else -0.55
                gem_l = interior & (diamond_norm(cx + shift, cy, 0.68, 1.08) <= 1.0)
                gem_r = interior & (diamond_norm(cx - shift, cy, 0.68, 1.08) <= 1.0)
                both_mask = gem_l | gem_r
                grid_rgba[both_mask, 2] = q_stereo_l[both_mask]
                grid_rgba[both_mask, 3] = q_stereo_r[both_mask]
                grid_rgba[gem_l, 0] = 126
                grid_rgba[gem_r, 1] = 126
                roles[both_mask] = ROLE_GEM_NEAR if side < 0 else ROLE_GEM_FAR
                left_intent[gem_l] = 0.95
                right_intent[gem_r] = 0.95

    # 3. 6 o'clock Simultaneous Full-Color RGB Iridescent Medallion + Calibration Swatch Ladder
    q_south = {
        name: tc.quantize_period_um(wl / np.maximum(1e-6, dt_mid)).astype(np.uint8)
        for name, wl in SOUTH_PRIMARIES_UM.items()
    }

    # 3a. Prismatic Compass Rose & 5-Color Rainbow Wheel centered at (0, -36.6) mm
    mx = xx - 0.0
    my = yy - (-36.6)
    mr = np.hypot(mx, my)
    mang = (np.degrees(np.arctan2(my, mx)) + 360.0) % 360.0

    # Outer sapphire ring & inner emerald ring
    ring_blue = annulus & (mr >= 7.55) & (mr <= 8.15)
    ring_green = annulus & (mr >= 4.45) & (mr <= 4.90)
    for mask_c, cname, weight in ((ring_blue, "blue", 225), (ring_green, "green", 225)):
        free = mask_c & (roles == ROLE_DARK)
        grid_rgba[free, 0] = weight
        grid_rgba[free, 2] = q_south[cname][free]
        roles[free] = ROLE_SOUTH_RGB

    # Continuous 5-primary rainbow color wheel annulus (mr in [5.10, 7.30] mm)
    wheel = annulus & (mr >= 5.10) & (mr <= 7.30) & (roles == ROLE_DARK)
    palette_order = ("blue", "cyan", "green", "gold", "red")
    sector_f = (mang / 360.0) * len(palette_order)
    idx0 = np.floor(sector_f).astype(np.int32) % len(palette_order)
    idx1 = (idx0 + 1) % len(palette_order)
    frac = sector_f - np.floor(sector_f)
    q_stack = np.stack([q_south[k] for k in palette_order], axis=0)
    vy, vx = np.nonzero(wheel)
    grid_rgba[vy, vx, 0] = np.rint(225.0 * (1.0 - frac[vy, vx])).astype(np.uint8)
    grid_rgba[vy, vx, 1] = np.rint(225.0 * frac[vy, vx]).astype(np.uint8)
    grid_rgba[vy, vx, 2] = q_stack[idx0[vy, vx], vy, vx]
    grid_rgba[vy, vx, 3] = q_stack[idx1[vy, vx], vy, vx]
    roles[vy, vx] = ROLE_SOUTH_RGB

    # 8-point compass rose & crimson core jewel inside mr < 4.35 mm
    cardinal = annulus & (mr <= 4.35) & (
        ((np.abs(mx) <= 0.85 * (1.0 - mr / 4.5)) & (np.abs(my) <= 4.35))
        | ((np.abs(my) <= 0.85 * (1.0 - mr / 4.5)) & (np.abs(mx) <= 4.35))
    )
    rot45_x = 0.70710678 * (mx + my)
    rot45_y = 0.70710678 * (my - mx)
    ordinal = annulus & (mr <= 3.55) & (
        ((np.abs(rot45_x) <= 0.68 * (1.0 - mr / 3.7)) & (np.abs(rot45_y) <= 3.55))
        | ((np.abs(rot45_y) <= 0.68 * (1.0 - mr / 3.7)) & (np.abs(rot45_x) <= 3.55))
    )
    core_gem = annulus & ((np.abs(mx) + np.abs(my)) <= 1.45)

    ord_free = ordinal & ~cardinal & ~core_gem & (roles == ROLE_DARK)
    grid_rgba[ord_free, 0] = 225
    grid_rgba[ord_free, 2] = q_south["cyan"][ord_free]
    roles[ord_free] = ROLE_SOUTH_RGB

    card_free = cardinal & ~core_gem & (roles == ROLE_DARK)
    grid_rgba[card_free, 0] = 235
    grid_rgba[card_free, 2] = q_south["gold"][card_free]
    roles[card_free] = ROLE_SOUTH_RGB

    gem_free = core_gem & (roles == ROLE_DARK)
    grid_rgba[gem_free, 0] = 240
    grid_rgba[gem_free, 2] = q_south["red"][gem_free]
    roles[gem_free] = ROLE_SOUTH_RGB

    # 3b. Six Unwarped Physical Native-Pit Calibration Swatches (6.0T .. 14.8T)
    for _, sx, sy, period_t in SWATCH_SPECS:
        box_outer = annulus & (np.abs(xx - sx) <= 2.15) & (np.abs(yy - sy) <= 1.50)
        box_inner = annulus & (np.abs(xx - sx) <= 1.78) & (np.abs(yy - sy) <= 1.15)
        box_border = box_outer & ~box_inner
        require(not np.any(roles[box_outer] != ROLE_DARK), f"Calibration swatch {period_t}T collision")

        grid_rgba[box_border, 0] = 210
        grid_rgba[box_border, 2] = q_south["gold"][box_border]
        roles[box_border] = ROLE_SWATCH

        roles[box_inner] = ROLE_SWATCH
        if period_t <= 6.05:
            # 6.0T pure dark control patch inside crisp gold frame
            grid_rgba[box_inner] = 0
        else:
            q_fixed = int(tc.quantize_period_um(period_t * tc.T_UM))
            grid_rgba[box_inner, 0] = 240
            grid_rgba[box_inner, 1] = 0
            grid_rgba[box_inner, 2] = q_fixed
            grid_rgba[box_inner, 3] = 0

    # 4. Celestial Folded Dragon Wings & Multi-Color Curved Title Lettering
    wing_mask, title_gold, subtitle_cyan = _draw_celestial_wings_and_text(grid_n, extent_mm)

    for text_mask, cname in ((title_gold, "gold"), (subtitle_cyan, "cyan")):
        t_free = annulus & text_mask & (roles == ROLE_DARK)
        grid_rgba[t_free, 0] = 235
        grid_rgba[t_free, 2] = q_south[cname][t_free]
        roles[t_free] = ROLE_SOUTH_RGB

    # Keep a clean 1.0 mm dark guard margin around portrait and south swatches
    wing_guard = (
        ((np.abs(xx) < 16.5) & (yy > 24.2))
        | ((np.abs(xx) < 20.0) & (yy < -27.5) & (yy > -41.5))
    )
    w_free = annulus & wing_mask & ~wing_guard & (roles == ROLE_DARK)
    # Ray-matched 565 nm warm gold across top/bottom arcs, clamped smoothly to 12.5T mother-of-pearl at East/West
    per_wing = np.where(dt_mid >= (0.565 / (15.2 * tc.T_UM)), 0.565 / np.maximum(1e-6, dt_mid), 12.5 * tc.T_UM)
    q_wing = tc.quantize_period_um(per_wing).astype(np.uint8)
    grid_rgba[w_free, 0] = 220
    grid_rgba[w_free, 2] = q_wing[w_free]
    roles[w_free] = ROLE_FRAME

    tc.validate_grid_rgba(grid_rgba, grid_n)
    role_counts = {int(k): int(v) for k, v in enumerate(np.bincount(roles.ravel(), minlength=10))}

    return {
        "grid_rgba": grid_rgba,
        "roles": roles,
        "left_intent": left_intent,
        "right_intent": right_intent,
        "stereo": stereo,
        "role_counts": role_counts,
        "grid_sha256": hashlib.sha256(grid_rgba.tobytes()).hexdigest(),
    }


def simulate_disc_view_rgb(
    grid_rgba: np.ndarray,
    eye_mm: tuple[float, float, float],
    lamp_mm: tuple[float, float, float] = (-190.0, 0.0, 200.0),
    *,
    extent_mm: float = 60.0,
    n_waves: int = 31,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate broadband white-LED photopic luminance & linear-sRGB view of `grid_rgba` from `eye_mm`."""
    grid_n = grid_rgba.shape[0]
    tc.validate_grid_rgba(grid_rgba, grid_n)
    scale = grid_n / (2.0 * extent_mm)
    xs = -extent_mm + (np.arange(grid_n, dtype=np.float64) + 0.5) / scale
    ys = extent_mm - (np.arange(grid_n, dtype=np.float64) + 0.5) / scale
    xx, yy = np.meshgrid(xs, ys)

    bench = Bench(lamp_mm=lamp_mm)
    dt = bench.tangential_delta(xx, yy, eye_mm, lamp_mm=lamp_mm)

    ladder_um = tc.ladder_periods_um()
    coh_len_um = tc.BLOCK_GROUP * 69 * tc.T_UM  # 20.562 um per 4-block group
    waves = np.linspace(0.405, 0.695, n_waves)
    v_w, rgb_w = tc.white_led_cie_rgb_weights(waves)

    wa = grid_rgba[..., 0].astype(np.float32) / 255.0
    wb = grid_rgba[..., 1].astype(np.float32) / 255.0
    wd = np.maximum(0.0, 1.0 - wa - wb)
    qa = grid_rgba[..., 2]
    qb = grid_rgba[..., 3]

    active = (grid_rgba[..., 0] > 0) | (grid_rgba[..., 1] > 0)
    photopic = np.zeros((grid_n, grid_n), dtype=np.float32)
    rgb = np.zeros((grid_n, grid_n, 3), dtype=np.float32)

    # Dark 6.00T field response (continuous 144 um frame coherence)
    dt_flat = dt.astype(np.float32)
    f_dark = np.float32(1.0 / tc.DARK_PERIOD_UM)
    for wi, lam in enumerate(waves):
        f_req = dt_flat / np.float32(lam)
        arg_d = (f_req - f_dark) * np.float32(1932 * tc.T_UM)
        resp_d = np.sinc(arg_d) ** 2 * np.float32(0.89 ** 2)
        photopic += wd * resp_d * np.float32(v_w[wi])
        rgb += (wd * resp_d)[..., None] * rgb_w[wi].astype(np.float32)

    if np.any(active):
        ay, ax = np.nonzero(active)
        dt_a = dt_flat[ay, ax]
        fa = (1.0 / ladder_um[qa[ay, ax]]).astype(np.float32)
        fb = (1.0 / ladder_um[qb[ay, ax]]).astype(np.float32)
        wa_a = wa[ay, ax]
        wb_a = wb[ay, ax]
        ph_a = np.zeros(len(ay), dtype=np.float32)
        rgb_a = np.zeros((len(ay), 3), dtype=np.float32)

        for wi, lam in enumerate(waves):
            f_req = dt_a / np.float32(lam)
            ra = np.sinc((f_req - fa) * np.float32(coh_len_um)) ** 2
            rb = np.sinc((f_req - fb) * np.float32(coh_len_um)) ** 2
            comb = (wa_a * ra + wb_a * rb) * np.float32(0.93 ** 2)
            ph_a += comb * np.float32(v_w[wi])
            rgb_a += comb[:, None] * rgb_w[wi].astype(np.float32)

        photopic[ay, ax] += ph_a
        rgb[ay, ax] += rgb_a

    rr = np.hypot(xx, yy)
    outside = (rr < 23.98) | (rr > 58.0)
    photopic[outside] = 0.0
    rgb[outside] = 0.0
    return photopic, rgb


def build_master(
    fit_path: Path,
    grid_rgba: np.ndarray,
    output_dir: Path,
    *,
    first_rub: int = 0,
    rub_count: int = 381250,
    chunk_rubs: int = 128,
    threads: int = 16,
    verify_fit_sha: bool = True,
) -> dict[str, object]:
    """Build chunked, resumable, SHA-256-receipted raw BD-R user-sector image (`user.bin` + `manifest.json`)."""
    fit_raw = regular(Path(fit_path)).read_bytes()
    fit_sha = hashlib.sha256(fit_raw).hexdigest()
    if verify_fit_sha:
        require(fit_sha == FIT_SHA256, f"Unexpected spiral fit SHA-256: {fit_sha}")
    fit_obj = json.loads(fit_raw)["fit"]
    spec = tc.SpiralSpec.from_fit(fit_obj, grid_n=int(grid_rgba.shape[0]))
    grid = tc.validate_grid_rgba(grid_rgba, spec.grid_n)
    grid_sha = hashlib.sha256(grid.tobytes()).hexdigest()

    require(0 <= first_rub and rub_count > 0 and first_rub + rub_count <= 381250, "RUB range outside 25 GB BD-R")
    require(chunk_rubs > 0 and threads >= 1, "Invalid chunk_rubs or threads")

    output_dir = Path(output_dir).absolute()
    parent = directory(output_dir.parent, create=True)
    require(not output_dir.exists() and not output_dir.is_symlink(), f"Output already exists: {output_dir}")
    parts_root = directory(parent / (output_dir.name + ".parts"), create=True)

    run = {
        "version": 2,
        "design": "compass06-native-pit-trellis-17pp",
        "scope": "full experimental BD-R master" if (first_rub == 0 and rub_count == 381250) else "partial range",
        "fit_sha256": fit_sha,
        "grid_sha256": grid_sha,
        "spiral": asdict(spec),
        "bench": asdict(Bench()),
        "first": first_rub,
        "stop": first_rub + rub_count,
        "chunk": chunk_rubs,
        "sector": 32 * first_rub,
        "psn": BASE + 32 * first_rub,
        "bytes": rub_count * SIZE,
    }

    t0 = time.monotonic()
    resumed = 0
    active_total = 0
    with master.locked(parts_root):
        require(not output_dir.exists() and not output_dir.is_symlink(), f"Output already exists: {output_dir}")
        cfg_path = parts_root / "run.json"
        raw_cfg = master.canonical(run)
        if cfg_path.exists() or cfg_path.is_symlink():
            require(master.single(cfg_path).read_bytes() == raw_cfg, "Existing parts belong to a different run")
        else:
            require(not any(parts_root.glob("rub-*")), "Orphaned chunk folders without run.json")
            with tempfile.TemporaryDirectory(dir=parts_root) as tmp:
                f_tmp = Path(tmp) / "run"
                f_tmp.write_bytes(raw_cfg)
                master.publish(f_tmp, cfg_path)

        identity = hashlib.sha256(raw_cfg).hexdigest()
        chunk_list = list(master.ranges(run))
        for idx, meta in enumerate(chunk_list):
            dest = parts_root / master.chunk_name(meta)
            if dest.exists() or dest.is_symlink():
                directory(dest)
                resumed += 1
                continue
            payload, active_rubs = tc.synthesize_batch(
                spec, grid, meta["rub"], meta["units"], threads=threads, validate_grid=False
            )
            active_total += active_rubs
            digest = hashlib.sha256(payload).hexdigest()
            with tempfile.TemporaryDirectory(dir=parts_root) as tmp:
                stage = Path(tmp) / "part"
                stage.mkdir()
                with (stage / "user.bin").open("xb") as fp:
                    fp.write(payload)
                (stage / "meta.json").write_bytes(
                    master.canonical(dict(meta, run=identity, sha256=digest))
                )
                master.publish(stage, dest)
            if (idx + 1) % 250 == 0 or idx + 1 == len(chunk_list):
                elapsed = time.monotonic() - t0
                done_rubs = meta["rub"] + meta["units"] - first_rub
                print(
                    f"[compass06] chunk {idx + 1}/{len(chunk_list)} ({done_rubs}/{rub_count} RUBs, "
                    f"active={active_total}, {done_rubs / max(1e-3, elapsed):.0f} RUB/s)",
                    flush=True,
                )

        with tempfile.TemporaryDirectory(dir=parent) as tmp:
            stage = Path(tmp) / "result"
            stage.mkdir()
            with (stage / "user.bin").open("xb") as out_fp:
                manifest = master.copy_chunks(parts_root, run, out_fp)
            (stage / "manifest.json").write_bytes(master.canonical(manifest))
            require(not output_dir.exists() and not output_dir.is_symlink(), f"Output exists: {output_dir}")
            master.publish(stage, output_dir)

    return {
        "sha256": manifest["sha256"],
        "bytes": run["bytes"],
        "chunks": len(manifest["chunks"]),
        "resumed": resumed,
        "active_rubs": active_total,
        "seconds": time.monotonic() - t0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--c04-zip", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--count", type=int, default=381250)
    parser.add_argument("--chunk", type=int, default=128)
    parser.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 4) - 4))
    args = parser.parse_args()

    out_root = directory(args.out_dir, create=True)
    built = build_compass06_grid(c04_zip_path=args.c04_zip)
    grid_path = out_root / "grid_rgba.npy"
    if not grid_path.exists():
        np.save(grid_path, built["grid_rgba"], allow_pickle=False)
    result = build_master(
        args.fit,
        built["grid_rgba"],
        out_root / "master",
        first_rub=args.first,
        rub_count=args.count,
        chunk_rubs=args.chunk,
        threads=args.threads,
    )
    sha_file = out_root / "master.user.bin.sha256"
    sha_file.write_text(f"{result['sha256']}  user.bin\n", encoding="utf-8")
    print(json.dumps({**result, "grid_sha256": built["grid_sha256"], "role_counts": built["role_counts"]}), flush=True)


if __name__ == "__main__":
    main()
