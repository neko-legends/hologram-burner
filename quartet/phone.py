"""Sparse, offline phone geometry check on historical Compass 02 envelopes."""

import os

if __name__ == "__main__":
    for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[var] = "1"

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from hologram import optics
from quartet import compass, plate
from quartet import compass_replay as replay

FIT = "7051f2e2e2c751bba25579420976034f67879e9c9fe1894107da88245b46a4e4"
REPLAY = "d06c6dcf3ed7af0c3775db82fd73fc88635dee86791b6b0ab8a05ef852489fc3"
AXES = {"C": (0, 0), "L": (-1, 0), "R": (1, 0), "U": (0, 1), "D": (0, -1)}
MODES = ("coherent", "sigma1", "independent", "half")


def matched_height(r):
    q = r / np.hypot(r, optics.Model().height) + r / np.hypot(r, compass.D)
    return float(r * np.sqrt((2 / q) ** 2 - 1))


def solve():
    z = 2 / (1 / optics.Model().height + 1 / compass.D)
    return z, z * compass.SHIFT / (2 * compass.D)


@dataclass(frozen=True)
class Phone:
    z: float = round(matched_height(41))
    travel: float = round(solve()[1])
    baseline: tuple = (15, 0)  # lens minus light
    error: tuple = (0, 0)
    emitter: float = 3
    pupil: float = 3

    def pair(self, eye):
        mid = np.array(AXES[eye]) * self.travel + self.error
        half = np.array(self.baseline) / 2
        return (*map(float, mid - half), self.z), (*map(float, mid + half), self.z)


def cases():
    yield "phone", Phone()
    yield "linear", Phone(*solve())
    yield "points", Phone(baseline=(0, 0), emitter=0, pupil=0)
    yield "zero", Phone(baseline=(0, 0))
    yield "vertical", Phone(baseline=(0, 15))
    yield "wide", Phone(baseline=(30, 0))
    for d in (2, 5):
        yield f"diameter{d}", Phone(emitter=d, pupil=d)
    for z in (177, 197):
        yield f"z{z}", Phone(z=z)
    for delta in (-2, -1, -0.5, 0.5, 1, 2):
        yield f"x{delta}", Phone(error=(delta, 0))
        yield f"y{delta}", Phone(error=(0, delta))
    for t in (6, 7, 9, 10, 11, 12):
        yield f"travel{t}", Phone(travel=t)


def directions(point, source, eye, offsets):
    p = np.r_[point, 0.0]

    def unit(v):
        return v[:, :2] / np.linalg.norm(v, axis=1, keepdims=True)

    s = unit(source - p + offsets[:, :3])
    e = unit(eye - p + offsets[:, 3:])
    return (s + e) @ optics.basis(point).T


def integrate(freq, powers):
    coh, ind = powers.T
    eta = np.exp(-((2 * np.pi * freq[:, 0]) ** 2))
    return [
        float(x.mean())
        for x in (coh, eta * coh + (1 - eta) * ind, ind, coh[: len(coh) // 2])
    ]


def load(root):
    fit = root / "compass02/measured/summary.json"
    folder = root / "compass/replay"
    if plate.sha(fit) != FIT or plate.sha(folder / "replay.json") != REPLAY:
        raise ValueError("unexpected fit or replay")
    f = json.loads(fit.read_text())["fit"]
    grid = plate.Grid(f["u"], f["v"], f["bit_nm_assumed"])
    meta = json.loads((folder / "replay.json").read_text())
    if plate.sha(folder / "probes.npy") != meta["sha256"]:
        raise ValueError("wrong probes")
    probes = np.load(folder / "probes.npy", allow_pickle=False)
    selected = []
    for row, mask in zip(meta["rows"], probes, strict=True):
        b, j = row["band"], row["tile"]
        point = grid.positions(b)[0][j]
        np.testing.assert_array_equal(point, row["xy"])
        if compass.layout(*point) != (row["panel"], row["lit"]):
            raise ValueError("wrong layout")
        band = np.load(root / f"compass02/plate/band-{b:04}.npy", mmap_mode="r")
        np.testing.assert_array_equal(mask, band[j], strict=True)
        if row["panel"] in ("LR", "UD", "G", "S"):
            selected.append((row, mask))
    print("matched probes:", len(probes), "scoring:", len(selected), flush=True)
    return grid, selected


def measure(grid, row, mask):
    b = row["band"]
    p, m = np.array(row["xy"]), grid.model(b)
    cache = {}

    def score(source, eye, emitter, pupil):
        key = source, eye, emitter, pupil
        if key not in cache:
            offsets, wave = replay.rays(replace(m, emitter=emitter, pupil=pupil))
            freq = directions(p, source, eye, offsets) / wave[:, None]
            cache[key] = integrate(freq, replay.power(mask, grid.radius(b), m, freq))
        return cache[key]

    original = {}
    for e in AXES:
        original[e] = score(
            (0, 0, m.height), (*compass.EYES[e], compass.D), m.emitter, m.pupil
        )
        np.testing.assert_allclose(
            [original[e][0], original[e][2]],
            [row[k][e] for k in ("flat", "independent")],
            rtol=1e-5,
            atol=1e-12,
        )
    results = {"original": list(original.values())}
    for name, setup in cases():
        results[name] = [
            score(*setup.pair(e), setup.emitter, setup.pupil) for e in AXES
        ]
    print(row["group"], b, row["tile"], flush=True)
    return results


def screen(means, mode):
    floor, factor = (1e-4, 10) if mode in ("coherent", "half") else (5e-5, 3)
    strokes = {}
    for panel in ("LR", "UD"):
        for eye, other in (panel, panel[::-1]):
            values = means[panel + ":" + eye]
            target = values[eye]
            controls = {
                "blank": means[panel + ":-"][eye],
                "competing": means[panel + ":" + other][eye],
                "opposite": values[other],
                "center": values["C"],
                "cross": max(values[e] for e in "LRUD" if e not in panel),
            }
            strokes[eye] = {
                "target": target,
                "ratios": {k: target / v if v else None for k, v in controls.items()},
                "passed": target >= max(floor, factor * max(controls.values())),
            }
    coupons = {}
    for ring in ("inner", "outer"):
        g, s = means[ring + " G"], means[ring + " S"]
        coupons[ring] = {
            "ratios": {e: g[e] / s[e] if s[e] else None for e in AXES},
            "passed": g["C"] > 0 and g["C"] >= 10 * max(s["C"], g["U"], g["D"]),
        }
    return {
        "means": means,
        "strokes": strokes,
        "coupons": coupons,
        "passed": all(v["passed"] for v in strokes.values()),
    }


def summarize(groups, results):
    summary = {}
    for name in results[0]:
        values = np.array([r[name] for r in results])
        if not np.isfinite(values).all() or np.any(values < 0):
            raise ValueError("invalid power")
        avg = {g: values[groups == g].mean(axis=0) for g in np.unique(groups)}
        summary[name] = {}
        for i, mode in enumerate(MODES):
            means = {
                g: dict(zip(AXES, v[:, i].tolist(), strict=True))
                for g, v in avg.items()
            }
            summary[name][mode] = screen(means, mode)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    grid, sites = load(root)
    with ThreadPoolExecutor(5) as pool:
        results = list(pool.map(lambda site: measure(grid, *site), sites))
    rows = [{k: r[k] for k in ("group", "band", "tile", "xy")} for r, _ in sites]
    summary = summarize(np.array([r["group"] for r in rows]), results)
    out = root / "phone"
    out.mkdir(exist_ok=True)
    plate.publish(
        out / "scores.json",
        {
            "fit": FIT,
            "replay": REPLAY,
            "solve": solve(),
            "setups": {n: asdict(s) for n, s in cases()},
            "eyes": list(AXES),
            "modes": MODES,
            "rows": rows,
            "powers": results,
            "summary": summary,
        },
    )
    print("first order mm:", *solve())
    for name, modes in summary.items():
        print(
            name,
            *(
                k
                + ":"
                + "".join(e if s["passed"] else "-" for e, s in v["strokes"].items())
                for k, v in modes.items()
            ),
        )


if __name__ == "__main__":
    main()
