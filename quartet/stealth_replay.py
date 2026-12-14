"""Read pinned Compass artifacts and score sparse serialized A/B masks."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from hologram import optics
from quartet import compass as c
from quartet import compass_replay as old
from quartet import plate
from quartet.stealth import BLANKS, PANELS, switch, texture, tile

FIT = "7051f2e2e2c751bba25579420976034f67879e9c9fe1894107da88245b46a4e4"
REPLAY = "d06c6dcf3ed7af0c3775db82fd73fc88635dee86791b6b0ab8a05ef852489fc3"
LIMITS = {"t1": 0.01, "t4": 0.04, "r1": 0.13, "r2": 0.30}
MODES = ("flat", "sigma1", "sigma3", "independent")


def integrate(freq, powers):
    coherent, independent = powers.transpose(2, 0, 1)
    result = {"flat": coherent.mean(1), "independent": independent.mean(1)}
    for sigma in (1, 3):
        eta = np.exp(-((2 * np.pi * sigma * freq[..., 0]) ** 2))
        result[f"sigma{sigma}"] = (eta * coherent + (1 - eta) * independent).mean(1)
    return {k: dict(zip(c.EYES, v.tolist(), strict=True)) for k, v in result.items()}


def measure(grid, row, masks):
    p, b, panel = np.array(row["xy"]), row["band"], row["panel"]
    radius, m = grid.radius(b), grid.model(b)
    offsets, wave = old.rays(m)
    eyes = np.array([[x, y, c.D] for x, y in c.EYES.values()])
    freq = optics.directions(p, eyes, m, offsets) / wave[None, :, None]
    orders = np.array([c.carrier(p, eye, m) for eye in panel])
    tangent = orders.copy()
    tangent[:, 1] = 0
    probes = np.vstack([orders, -orders, tangent, [0, 0]])
    result = {}
    for state, packed in masks.items():
        features = texture(packed)
        powers = old.power(packed, radius, m, freq.reshape(-1, 2)).reshape(freq.shape)
        check = old.power(packed, radius, m, probes)[:, 0]
        result[state] = dict(
            texture=features,
            order=check[:2].tolist(),
            conjugate=check[2:4].tolist(),
            tangent=check[4:6].tolist(),
            dc=float(check[6]),
            **integrate(freq, powers),
        )
    original = result[row["lit"] or "noise"]
    for mode in ("flat", "independent"):
        np.testing.assert_allclose(
            [original[mode][e] for e in c.EYES],
            [row[mode][e] for e in c.EYES],
            rtol=1e-5,
            atol=1e-12,
        )
    print(row["group"], b, row["tile"], flush=True)
    return {k: row[k] for k in ("band", "tile", "xy", "panel", "lit")} | {
        "states": result
    }


def prepare(root, out):
    fit = root / "compass02/measured/summary.json"
    source = root / "compass/replay"
    if plate.sha(fit) != FIT or plate.sha(source / "replay.json") != REPLAY:
        raise ValueError("not the pinned fit and replay")
    f = json.loads(fit.read_text())["fit"]
    grid = plate.Grid(f["u"], f["v"], f["bit_nm_assumed"])
    replay = json.loads((source / "replay.json").read_text())
    if plate.sha(source / "probes.npy") != replay["sha256"]:
        raise ValueError("probe digest mismatch")
    probes = np.load(source / "probes.npy", allow_pickle=False)
    rows, masks = [], []
    for row, probe in zip(replay["rows"], probes, strict=True):
        b, j, panel, lit = (row[k] for k in ("band", "tile", "panel", "lit"))
        point = grid.positions(b)[0][j]
        if c.layout(*point) != (panel, lit) or not np.array_equal(point, row["xy"]):
            raise ValueError("probe location mismatch")
        actual = np.load(root / f"compass02/plate/band-{b:04}.npy", mmap_mode="r")[j]
        np.testing.assert_array_equal(actual, probe, strict=True)
        if panel not in PANELS:
            np.testing.assert_array_equal(tile(grid, b, j, point), actual, strict=True)
            continue
        states = {
            s: switch(grid, b, j, point, panel, s) for s in (*BLANKS, *panel, panel)
        }
        np.testing.assert_array_equal(states[lit or "noise"], actual, strict=True)
        states[lit or "noise"] = actual.copy()
        for candidate in BLANKS:
            np.testing.assert_array_equal(
                tile(grid, b, j, point, candidate),
                states[lit or candidate],
                strict=True,
            )
        rows.append(row)
        masks.append(states)
    path = out / "paired.npy"
    np.save(path, np.array([list(d.values()) for d in masks]), allow_pickle=False)
    data = np.load(path, allow_pickle=False)
    for i, d in enumerate(masks):
        np.testing.assert_array_equal(data[i], list(d.values()))
        masks[i] = dict(zip(d, data[i], strict=True))
    return grid, rows, masks, plate.sha(path)


def contrast(values, panel, blank):
    result = {}
    for eye, other in (panel, panel[::-1]):
        result[eye] = {}
        for mode in MODES:
            target = values[eye][mode][eye]
            controls = {
                "background": values[blank][mode][eye],
                "wrong_eye": values[eye][mode][other],
                "wrong_stroke": values[other][mode][eye],
            }
            if not all(np.isfinite(x) and x >= 0 for x in (target, *controls.values())):
                raise ValueError("invalid replay power")
            ratios = {k: target / x if x else None for k, x in controls.items()}
            gate = {"flat": (0.0001, 10), "sigma1": (0.00005, 3)}.get(mode)
            passed = (
                None
                if not gate
                else target >= gate[0] and target >= gate[1] * max(controls.values())
            )
            result[eye][mode] = {"target": target, "ratios": ratios, "passed": passed}
    return result


def summarize(rows, panel, blank):
    sites = [r for r in rows if r["panel"] == panel]
    means = {}
    for state in (blank, *panel, panel):
        group = [
            r["states"][state]
            for r in sites
            if r["lit"] == ("" if state == blank else state)
        ]
        if len(group) != 4:
            raise ValueError("expected four sites per actual membership")
        means[state] = {
            mode: {e: float(np.mean([v[mode][e] for v in group])) for e in c.EYES}
            for mode in MODES
        }
    gaps = {s: {k: [] for k in LIMITS} for s in (*panel, panel)}
    paired = []
    for row in sites:
        states = row["states"]
        for s in gaps:
            for k in LIMITS:
                gaps[s][k].append(
                    abs(states[s]["texture"][k] - states[blank]["texture"][k])
                )
        paired.append(contrast(states, panel, blank))
    worst = {k: max(max(g[k]) for g in gaps.values()) for k in LIMITS}
    tangent = max(max(r["states"][blank]["tangent"]) for r in sites)
    leak = min(min(gaps[e]["t1"]) for e in panel) > 0.25
    actual = contrast(means, panel, blank)
    passed = dict(
        texture=all(worst[k] <= v for k, v in LIMITS.items()),
        tangent=tangent < 0.001,
        **{
            mode: all(d[e][mode]["passed"] for d in [actual, *paired] for e in panel)
            for mode in ("flat", "sigma1")
        },
    )
    return {
        "gaps": gaps,
        "worst": worst,
        "tangent": tangent,
        "leak": leak,
        "passed": passed,
        "actual_means": means,
        "actual": actual,
        "paired": paired,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    out = args.root / "stealth"
    out.mkdir(exist_ok=True)
    grid, rows, masks, digest = prepare(args.root, out)
    with ThreadPoolExecutor(4) as pool:
        scores = list(
            pool.map(lambda pair: measure(grid, *pair), zip(rows, masks, strict=True))
        )
    summary = {p: {v: summarize(scores, p, v) for v in BLANKS} for p in PANELS}
    for p, variants in summary.items():
        if not variants["noise"]["leak"]:
            raise ValueError("original leakage not detected")
        for name, s in variants.items():
            print(p, name, s["passed"], s["worst"], "tangent", s["tangent"])
        for eye in p:
            for mode in MODES:
                d = variants["shift"]
                actual = d["actual"][eye][mode]
                smallest = min(
                    x[eye][mode]["ratios"]["background"] for x in d["paired"]
                )
                print(
                    eye,
                    mode,
                    "target x1e6, actual ratios (bg, wrong eye, wrong stroke), min paired bg",
                    *(
                        round(v, 3)
                        for v in (
                            actual["target"] * 1e6,
                            *actual["ratios"].values(),
                            smallest,
                        )
                    ),
                )
    result = {
        "fit": FIT,
        "replay": REPLAY,
        "paired_sha256": digest,
        "sites": scores,
        "summary": summary,
    }
    (out / "scores.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print("paired.npy", digest)


if __name__ == "__main__":
    main()
