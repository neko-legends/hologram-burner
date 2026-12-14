"""Predeclared paired simulation, independent of the exploratory field grids."""

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from itertools import product

import numpy as np

from hologram.scene import project
from quartet import plate_art
from quartet.evaluate import PATCHES
from quartet.plate import EYES, STRIP, TRAIN, VIEW, publish, response, solve
from quartet.plate_check import replay, stored_mask

CENTERS = {"DeepSeek": (-1, 1), "Claude": (1, 1), "Gemini": (-1, -1), "GPT": (1, -1)}
# Separate stress cases from the exploratory field (never pooled with new strata).
BRIGHT = [(-31, 27), (27, 31), (-31, -27), (27, -23)]
STARS = {"north": ((0, 41.4), -6), "east": ((41.4, 0), 0)}
EXPOSURES = {"full": 1.0, "half": 0.5}


def plan(grid):
    locations = []

    def add(group, xy, offset=0):
        b = min(
            range(grid.count), key=lambda k: abs(grid.radius(k) - np.linalg.norm(xy))
        )
        points, _, _ = grid.positions(b)
        j = (int(np.argmin(np.linalg.norm(points - xy, axis=1))) + offset) % len(points)
        locations.append(
            {
                "group": group,
                "requested": np.asarray(xy).tolist(),
                "band": b,
                "tile": j,
                "xy": points[j].tolist(),
            }
        )

    rng = np.random.default_rng(34512)
    for name, signs in CENTERS.items():
        center = np.array(signs) * (41.08 / np.sqrt(2))
        for cell in product(range(4), repeat=2):
            add(name, center - 8 + 4 * (np.array(cell) + rng.random(2)))
    for xy in BRIGHT:
        add("bright", xy)
    for offset in (-1, 0, 1):
        add("weak_gpt", PATCHES["gpt"], offset)
    for name, (xy, z) in STARS.items():
        center = project(xy, z, (0, 0, 530))
        for axis, unit in zip("xy", np.eye(2)):
            for sign in (-1, 1):
                add(name + "_" + axis, center + sign * 1.1 * unit)
    held = np.random.default_rng(81033).choice(
        np.flatnonzero(~TRAIN), 64, replace=False
    )
    return {
        "locations": locations,
        "held": held.tolist(),
        "jitter_seed": 34512,
        "viewer_seed": 81033,
        "rays": 128,
        "exposures": EXPOSURES,
        "phase_seed": grid.seed,
        "stars": STARS,
    }


def summarize(rows):
    result = {}
    for name in CENTERS:
        subset = [row for row in rows if row["group"] == name]
        result[name] = {
            key: float(np.sqrt(np.mean([row["rmse"][key] ** 2 for row in subset])))
            for key in ("flat", *EXPOSURES)
        }
    return result


def controls(rows, views):
    result = {}
    for name, (_, z) in STARS.items():
        for i, axis in enumerate("xy"):
            group = name + "_" + axis
            minus, plus = [row for row in rows if row["group"] == group]
            coord = views[:, i]

            # Opposite-edge contrast change between viewer half-fields.
            def change(key, plus=plus, minus=minus, coord=coord):
                contrast = np.array(plus[key]) - minus[key]
                return float(contrast[coord > 0].mean() - contrast[coord < 0].mean())

            result[group] = dict(
                expected_z_mm=z,
                expected_span_mm=-z * np.ptp(coord) / (530 - z),
                **{key: change(key) for key in ("truth", *EXPOSURES)},
            )
    return result


def survey(out, grid, art, jobs):
    protocol = plan(grid)
    publish(out / "plan.json", protocol)
    locations = protocol["locations"]
    points = np.array([site["xy"] for site in locations])
    views = VIEW[protocol["held"]]
    train = plate_art.targets(art, points, EYES)
    truth = art.targets(points, views, far=8, near=0)[0].T

    def evaluate(k):
        site = locations[k]
        b, j = site["band"], site["tile"]
        _, cells, quadrants = grid.positions(b)
        reference = response(grid, b // STRIP * STRIP, cells[j])
        model = replace(grid.model(b), rays=protocol["rays"])
        flat = float(train[k].astype(float).mean())
        row = dict(site, truth=truth[k].tolist(), flat=flat)
        for key, exposure in EXPOSURES.items():
            design = replace(grid, exposure=exposure)
            mask, scale = solve(
                design, b, j, points[k], quadrants[j], train[k], reference
            )
            row[key] = replay(
                stored_mask(mask, design), points[k], model, scale, exposure, views
            ).tolist()
        errors = {
            key: float(np.sqrt(np.mean((truth[k] - row[key]) ** 2)))
            for key in ("flat", *EXPOSURES)
        }
        row.update(
            rmse=errors,
            not_better=[key for key in EXPOSURES if errors[key] >= errors["flat"]],
        )
        return row

    rows = []
    with ThreadPoolExecutor(jobs) as pool:
        for row in pool.map(evaluate, range(len(points))):
            rows.append(row)
            print(
                row["group"],
                row["band"],
                row["tile"],
                row["rmse"],
                row["not_better"],
                flush=True,
            )
    stats = {"portrait_rmse": summarize(rows), "depth": controls(rows, views)}
    publish(out / "paired.json", dict(**stats, rows=rows))
    print(json.dumps(stats, indent=2))
