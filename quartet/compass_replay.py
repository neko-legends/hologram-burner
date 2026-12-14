"""Stratified, direct curved DFT of packed Compass apertures. No fitted gain."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.stats import qmc

from hologram import optics
from quartet import compass as c
from quartet import plate


def power(packed, radius, m, freq):
    # q advances clockwise in the file; increasing optical u is CCW.
    mask = np.unpackbits(packed, axis=1, count=m.samples)[:, ::-1].reshape(
        m.bands, m.tracks, m.samples
    )
    data = mask.astype("f") - mask.mean((1, 2), keepdims=True, dtype="f")
    u, sag = optics.arc(radius, m)
    v = (np.arange(m.tracks) - m.tracks // 2) * m.pitch
    coeff = data.reshape(-1, m.samples).astype("F").T / (m.tracks * m.samples)
    result = []
    for start in range(0, len(freq), 512):
        ft, fr = freq[start : start + 512].T[:, :, None]
        along = np.exp(-2j * np.pi * (ft * u + fr * sag)).astype("F")
        across = np.exp(-2j * np.pi * fr * v).astype("F")
        lines = (along @ coeff).reshape(len(ft), m.bands, m.tracks)
        coherent = np.abs((lines * across[:, None, :]).sum(axis=2)) ** 2
        independent = (np.abs(lines) ** 2).sum(axis=2)
        result.append(np.stack([coherent.mean(1), independent.mean(1)], axis=1))
    return np.concatenate(result).astype(float)


def outgoing(point, m, freq):
    """Where to look for a pure lattice grating, not a centered-eye prediction."""
    s = -point / np.hypot(np.linalg.norm(point), m.height)
    e = 0.556 * np.array(freq) @ optics.basis(point) - s
    return point + c.D * e / np.sqrt(1 - e @ e)


SOBOL = qmc.Sobol(5, seed=813).random_base2(12).T


def rays(m):
    a, b, d, e, w = SOBOL

    def disk(r, t, diam):
        return (
            np.column_stack(
                [np.cos(2 * np.pi * t), np.sin(2 * np.pi * t), np.zeros_like(r)]
            )
            * np.sqrt(r[:, None])
            * diam
            / 2
        )

    return np.hstack([disk(a, b, m.emitter), disk(d, e, m.pupil)]), 0.4 + 0.3 * w


def replay(grid, row, packed):
    p = np.array(row["xy"])
    radius = grid.radius(row["band"])
    m = grid.model(row["band"])
    panel = row["panel"]
    eyes = dict(c.EYES)
    if panel.startswith(("T", "R")):
        period = int(panel[1:])
        freq = (
            (1 / (period * m.step), 0)
            if panel[0] == "T"
            else (0, -1 / (period * m.pitch))
        )
        eyes["order"] = outgoing(p, m, freq).tolist()
        row["order_xy"] = eyes["order"]
    offsets, wave = rays(m)
    q = optics.directions(
        p, np.array([[x, y, c.D] for x, y in eyes.values()]), m, offsets
    )
    broad = power(packed, radius, m, (q / wave[None, :, None]).reshape(-1, 2)).reshape(
        len(q), -1, 2
    )
    green = power(packed, radius, m, (q[:, :1024] / 0.556).reshape(-1, 2)).reshape(
        len(q), -1, 2
    )
    weight = np.exp(-0.5 * ((wave - 0.556) / 0.045) ** 2)
    for name, values in [
        ("flat", broad[:, :, 0].mean(1)),
        ("independent", broad[:, :, 1].mean(1)),
        ("weighted", np.average(broad[:, :, 0], 1, weight)),
        ("half", broad[:, :2048, 0].mean(1)),
        ("green", green[:, :, 0].mean(1)),
    ]:
        row[name] = dict(zip(eyes, values.tolist()))
    row["duty"] = float(np.unpackbits(packed, axis=1, count=537).mean())
    return row


def samples(grid):
    groups = defaultdict(list)
    for b in range(grid.count):
        for j, p in enumerate(grid.positions(b)[0]):
            if p[0] <= abs(p[1]):
                continue
            panel, lit = c.layout(*p)
            if panel in c.COUPONS:
                group = ("inner " if grid.radius(b) < 40 else "outer ") + panel
            elif panel in c.BOX:
                group = panel + ":" + (lit or "-")
            else:
                continue
            groups[group].append(
                {
                    "group": group,
                    "panel": panel,
                    "lit": lit,
                    "band": b,
                    "tile": j,
                    "xy": p.tolist(),
                }
            )
    rng = np.random.default_rng(703)
    for group, items in sorted(groups.items()):
        count = 4 if ":" in group else 1
        for i in rng.choice(len(items), count, replace=False):
            yield items[i]


def summarize(rows, out):
    groups = defaultdict(list)
    for row in rows:
        groups[row["group"]].append(row)
    means = {}
    for group, items in groups.items():
        means[group] = {
            name: {
                eye: float(np.mean([r[name][eye] for r in items]))
                for eye in items[0][name]
            }
            for name in ("flat", "weighted", "green", "independent", "half")
        }
    plate.publish(out / "means.json", means)
    im = Image.new("RGB", (1110, 120 + 25 * len(means)), "#101621")
    draw = ImageDraw.Draw(im)
    font = ImageFont.load_default(size=17)
    draw.text(
        (16, 12),
        "PACKED MASKS   /   flat 400-700 nm   /   mean power x 1e6   /   no medium or DC   /   not brightness",
        font=font,
    )
    draw.text(
        (16, 40),
        "Exclusive and shared strokes; - = background.   a / b = stereo eyes.   order = separate off-axis axis-grating probe.",
        font=font,
    )
    for i, eye in enumerate([*c.EYES, "order"]):
        draw.text((210 + 110 * i, 72), eye, font=font)
    for j, (group, data) in enumerate(means.items()):
        y = 100 + j * 25
        draw.text((16, y), group, font=font)
        for i, v in enumerate(data["flat"].values()):
            x = 210 + 110 * i
            draw.rectangle(
                (x - 5, y - 1, x + 90, y + 20),
                fill=(20, int(30 + 120 * np.clip(np.log10(1 + v * 1e6) / 3, 0, 1)), 85),
            )
            draw.text((x, y), f"{v * 1e6:.2f}", font=font)
    im.save(out / "prediction.png")
    for panel in ("LR", "UD", "aCb"):
        for eye in panel:
            group = panel + ":" + eye
            values = means[group]["flat"]
            print(
                group,
                "flat x1e6",
                {e: round(v * 1e6, 2) for e, v in values.items()},
                flush=True,
            )
            for name in ("flat", "weighted", "green", "independent"):
                v = means[group][name]
                anti = max(v[e] for e in panel if e != eye)
                bg = means[panel + ":-"][name][eye]
                print(
                    name,
                    "target / max(wrong, background)",
                    round(v[eye] / max(anti, bg), 2),
                    flush=True,
                )


def survey(grid, out):
    rows = list(samples(grid))
    path = out / "probes.npy"
    np.save(
        path,
        np.stack([c.tile(grid, r["band"], r["tile"], np.array(r["xy"])) for r in rows]),
        allow_pickle=False,
    )
    masks = np.load(path, allow_pickle=False)
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(lambda pair: replay(grid, *pair), zip(rows, masks)))
    plate.publish(out / "replay.json", {"sha256": plate.sha(path), "rows": results})
    summarize(results, out)
