"""Compass 02: binary directional coupons, not a recording or a medium model."""

import os

if __name__ == "__main__":
    for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[name] = "1"

import argparse
import json
import math
import platform
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import scipy
from PIL import Image, ImageDraw, ImageFont

from hologram import bulk, optics

D = 530.0
SHIFT = D * math.tan(math.radians(5))
EYES = {
    "L": (-SHIFT, 0),
    "R": (SHIFT, 0),
    "U": (0, SHIFT),
    "D": (0, -SHIFT),
    "C": (0, 0),
    "a": (-32.5, 0),
    "b": (32.5, 0),
}
BOX = {
    "LR": (36, 19),
    "UD": (41, -5),
    "aCb": (36, -19),
    "flatL": (37.5, 7),
    "flatU": (45, 7),
}
COUPONS = ["HIGH", "LOW", "T24", "T16", "R6", "R4", "G", "S", "O+", "O-", "T12", "R8"]
GLYPHS = {
    "L": ("10000", "10000", "10000", "10000", "10000", "10000", "11111"),
    "R": ("11110", "10001", "10001", "11110", "10100", "10010", "10001"),
    "U": ("00100", "01110", "11111", "00100", "00100", "00100", "00100"),
}
GLYPHS["D"] = GLYPHS["U"][::-1]


def cube_edges(eye):
    # Rotate a 6 mm cube about its own center. Perspective from each real eye.
    yaw, pitch = np.radians([28, 20])
    c, s = np.cos(yaw), np.sin(yaw)
    a, b = np.cos(pitch), np.sin(pitch)
    rot = np.array([[1, 0, 0], [0, a, -b], [0, b, a]]) @ np.array(
        [[c, 0, s], [0, 1, 0], [-s, 0, c]]
    )
    xyz = (np.indices((2, 2, 2)).reshape(3, 8).T * 6 - 3) @ rot.T
    xy, z = xyz[:, :2], xyz[:, 2:] - 14
    # Offset the 3D center so its central projection lands at the box center.
    center = np.array(BOX["aCb"])
    xy += center * (D + 14) / D
    xy = (D * xy - z * np.array(EYES[eye])) / (D - z) - center
    return [(xy[i], xy[i ^ bit]) for i in range(8) for bit in (1, 2, 4) if not i & bit]


EDGES = {e: cube_edges(e) for e in "aCb"}


def stroke(e, x, y):
    if e in GLYPHS:
        i, j = math.floor(3.5 - y / 1.2), math.floor(2.5 + x / 1.2)
        return 0 <= i < 7 and 0 <= j < 5 and GLYPHS[e][i][j] == "1"
    for p, q in EDGES[e]:
        d = q - p
        t = min(1, max(0, ([x, y] - p) @ d / (d @ d)))
        if math.hypot(*([x, y] - p - t * d)) <= 0.22:
            return True
    return False


def layout(x, y):
    """Local east-facing frame. Return panel and illuminated views (not HIGH duty)."""
    r = math.hypot(x, y)
    angle = math.degrees(math.atan2(y, x))
    k = math.floor((angle + 45) / 90) % 4
    a = (angle + 45) % 90 - 45
    x, y = [(x, y), (y, -x), (-x, -y), (-y, x)][k]
    if abs(abs(a) - 43) < 0.32 or abs(r - 26.45) < 0.21 or abs(r - 55.65) < 0.21:
        return "line", ""
    if abs(abs(a) - 41) < 1.2 and 33 <= r < 49:
        if a > 0:
            return (
                ("index", "")
                if (r - 33) % 4 < 2.5 and r < 33 + 4 * (k + 1)
                else ("gap", "")
            )
        w = (0.25, 0.5, 0.75, 1.0)[int((r - 33) // 4)]
        if (r - 33) % 4 % (2 * w) < w:
            return "bars", ""
    if 27 <= r < 32 or 50 <= r < 55:
        n = int((a + 42) // 7)
        if 0 <= n < 12 and abs(a - (7 * n - 38.5)) < 2.9:
            if COUPONS[n] == "LOW" and (
                abs(a - (7 * n - 38.5)) > 2.25
                or min(abs(r - 29.5), abs(r - 52.5)) > 2.1
            ):
                return "line", ""
            return COUPONS[n], ""
    for panel, (cx, cy) in BOX.items():
        dx, dy = x - cx, y - cy
        static = panel.startswith("flat")
        half = 3.55 if static else 5.5
        if abs(dx) < half and abs(dy) < 5:
            if static:
                return panel, panel[-1] if stroke(panel[-1], dx, dy) else ""
            return panel, "".join(e for e in panel if stroke(e, dx, dy))
    return "gap", ""


def carrier(point, eye, model):
    # The eye rotates with the *quadrant*, not with individual patch azimuth.
    k = math.floor((math.degrees(math.atan2(point[1], point[0])) + 45) / 90) % 4
    x, y = EYES[eye]
    viewer = np.array([[*[(x, y), (-y, x), (-x, -y), (y, -x)][k], D]])
    return optics.directions(point, viewer, model, np.zeros((1, 6)))[0, 0] / 0.556


def balanced(phase):
    # Keep the half-cycle closest to the cosine peak; exactly half per aperture.
    score = np.abs(phase - np.rint(phase))
    half = score.size // 2
    result = np.zeros(score.size, bool)
    result[np.argpartition(score.ravel(), half)[:half]] = True
    return result.reshape(score.shape)


def tile(grid, b, j, point):
    from quartet import plate

    panel, lit = layout(*point)
    m = grid.model(b)
    shape = (m.bands, m.tracks, m.samples)
    if panel in ("line", "index", "bars", "HIGH", "gap", "LOW", "flatL", "flatU"):
        high = panel in ("line", "index", "bars", "HIGH") or bool(lit)
        return plate.pack(np.full(shape, high, bool), grid.handedness)
    rng = np.random.default_rng([grid.seed, grid.turn(b), int(j)])
    mask = np.empty(shape, bool)
    u, sag = optics.arc(grid.radius(b), m)
    v = (np.arange(m.tracks) - m.tracks // 2)[:, None] * m.pitch
    for i, band in enumerate(mask):
        phase = rng.random()
        if panel.startswith(("T", "R")):
            period = int(panel[1:])
            # Pure diagnostic axes in lattice indices; no sag compensation here.
            coord = (
                np.arange(m.samples)
                if panel[0] == "T"
                else np.arange(m.tracks)[:, None]
            )
            band[:] = (coord / period + phase) % 1 < 0.5
            continue
        if panel in ("O+", "O-", "G"):
            eye = {"O+": "U", "O-": "D", "G": "C"}[panel]
        elif panel == "aCb":
            eye = "aCb"[i] if i < 3 and "aCb"[i] in lit else None
        else:
            eye = lit[i % len(lit)] if lit else None
        if eye:
            ft, fr = carrier(point, eye, m)
            band[:] = balanced(ft * u + fr * (v + sag) + phase)
        else:
            # Random permutation of a half-HIGH aperture destroys phase, not duty.
            band.flat[:] = np.arange(band.size) < band.size // 2
            rng.shuffle(band.reshape(-1))
    return plate.pack(mask, grid.handedness)


def key(grid, out):
    im = Image.new("RGB", (1510, 1140), "#101621")
    draw = ImageDraw.Draw(im)
    font = ImageFont.load_default(size=20)
    for b in range(grid.count):
        for x, y in grid.positions(b)[0]:
            panel, lit = layout(x, y)
            if panel == "gap":
                continue
            color = "#f9efcd"
            if panel in ("LR", "UD", "aCb"):
                color = (
                    "#273346"
                    if not lit
                    else "#ffd877"
                    if len(lit) > 1
                    else "#59cddc"
                    if lit == panel[0]
                    else "#f58585"
                )
            elif panel in COUPONS:
                color = (
                    "#f9efcd"
                    if panel == "HIGH"
                    else "#273346"
                    if panel == "LOW"
                    else "#7ca49b"
                )
            elif panel.startswith("flat") and not lit:
                color = "#202735"
            i, j = round(570 + 9.8 * x), round(570 - 9.8 * y)
            draw.rectangle((i - 1, j - 1, i + 1, j + 1), fill=color)
    for k in range(4):
        a = k * math.pi / 2
        draw.text(
            (570 + 203 * math.cos(a), 570 - 203 * math.sin(a)),
            str(k + 1),
            font=font,
            anchor="mm",
        )
    draw.text(
        (570, 570),
        "COMPASS 02\nDATA SIDE\n+Y UP    +X RIGHT\nLAYOUT ONLY",
        font=font,
        anchor="mm",
        align="center",
    )
    lines = (
        [
            "ROTATE TEST QUARTER EAST",
            "Count pips on CCW edge.",
            "",
            "Top: L (-5) / R (+5 deg X)",
            "Flat L and up: density refs",
            "Middle: up (+5) / down (-5 Y)",
            "Bottom: cube (-32.5/0/+32.5 mm)",
            "Cyan: first   Red: other",
            "Gold: shared; NOT replay",
            "",
            "Both rings: CCW from -38.5 deg",
        ]
        + [f"{7 * i - 38.5:+5.1f}    {name}" for i, name in enumerate(COUPONS)]
        + [
            "",
            "T / R: sample / track periods",
            "G: center   S: scrambled",
            "O+ / O-: up / down",
            "Clockwise edge: bars",
            "",
            "Source 109.6843 mm / dia 3",
            "Pupil 530 mm / dia 4",
            "Unverified binary envelope",
        ]
    )
    for i, line in enumerate(lines):
        draw.text((1140, 40 + 32 * i), line, font=font)
    im.save(out / "key.png")


def generate(grid, out, first, count):
    from quartet import plate

    config = dict(version=1, **asdict(grid), first_turn=grid.turn(first), bands=count)
    rows = plate.resume(out, config, grid, first)
    for i in range(len(rows), count):
        b = first + i
        start = time.monotonic()
        data = np.empty((grid.tiles(b), grid.tracks, 68), np.uint8)
        for j, p in enumerate(grid.positions(b)[0]):
            data[j] = tile(grid, b, j, p)
        path = out / f"band-{i:04}.npy"
        tmp = path.with_suffix(".tmp.npy")
        np.save(tmp, data, allow_pickle=False)
        tmp.replace(path)
        rows.append({"band": i, "tiles": len(data), "sha256": plate.sha(path)})
        plate.publish(out / "progress.json", rows)
        print(b, round(time.monotonic() - start, 2), rows[-1], flush=True)
    plate.publish(out / "plate.json", {**config, "rows": rows})
    print("plate v1", bulk.Plate(out).hash)


def main():
    from quartet import plate

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fit", type=Path)
    parser.add_argument("out", type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--full", action="store_true")
    group.add_argument("--bands", type=int, nargs=2, metavar=("FIRST", "COUNT"))
    group.add_argument("--survey", action="store_true")
    args = parser.parse_args()
    fit = json.loads(bulk.regular(args.fit).read_text())["fit"]
    grid = plate.Grid(fit["u"], fit["v"], fit["bit_nm_assumed"])
    if (
        not all(math.isfinite(x) and x > 0 for x in (grid.u, grid.v, grid.bit_nm))
        or grid.start < 0
        or grid.count != 163
    ):
        parser.error("Expected Compass geometry")
    first, count = args.bands or (0, grid.count)
    if not 0 <= first < first + count <= grid.count:
        parser.error("Invalid band subset")
    out = bulk.directory(args.out, create=True)
    for f in out.iterdir():
        bulk.regular(f)
    here = Path(__file__)
    plan = {
        "stage": "Unverified envelope only; no medium response",
        "grid": asdict(grid),
        "first": first,
        "count": count,
        "survey": args.survey,
        "tiles": [grid.tiles(i) for i in range(grid.count)],
        "fit_sha256": plate.sha(args.fit),
        "code": {
            p.name: plate.sha(p)
            for p in [
                *here.parent.glob("compass*.py"),
                Path(plate.__file__),
                Path(optics.__file__),
            ]
        },
        "versions": [platform.python_version(), np.__version__, scipy.__version__],
        "frame": "mm, east-facing quadrant repeated CCW every 90 degrees from -45",
        "eyes_mm": EYES,
        "box_centers_mm": BOX,
        "coupons_ccw": COUPONS,
        "model": asdict(optics.Model(pitch=grid.T * grid.v * 1000)),
        "wavelength_nm": 556,
        "distance_mm": D,
    }
    path = out / "design.json"
    if path.exists():
        if json.loads(path.read_text()) != json.loads(json.dumps(plan)):
            raise ValueError("Design changed")
    elif any(out.iterdir()):
        raise ValueError("Expected empty output directory")
    else:
        plate.publish(path, plan)
    print(grid.count, sum(plan["tiles"]), sum(plan["tiles"]) * 576 * 68, flush=True)
    key(grid, out)
    if args.survey:
        from quartet.compass_replay import survey

        survey(grid, out)
    else:
        generate(grid, out, first, count)


if __name__ == "__main__":
    main()
