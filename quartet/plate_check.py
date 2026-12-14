"""Full-model, fixed-mask numerical checks. No gain adjustment on test views."""

from dataclasses import replace

import numpy as np

from hologram import optics
from quartet.evaluate import PATCHES
from quartet.plate import STRIP, TRAIN, VIEW, pack, publish, response, solve


def replay(mask, point, m, scale):
    freq, weights = optics.quadrature(point, VIEW[~TRAIN], m)
    return optics.power(mask, np.linalg.norm(point), freq, m) @ weights / scale


def check(out, grid, art):
    results = {}
    for name, xy in {**PATCHES, "east_seam": (41.4, 0)}.items():
        b = min(
            range(grid.count), key=lambda k: abs(grid.radius(k) - np.linalg.norm(xy))
        )
        points, cells, quadrants = grid.positions(b)
        j = np.argmin(np.linalg.norm(points - xy, axis=1))
        indices = (
            [0, len(points) - 1]
            if name == "east_seam"
            else [(j + i) % len(points) for i in (0, -1, 1)]
        )
        light, _ = art.targets(points[indices], VIEW, far=8, near=0)
        cache = {}
        results[name] = []
        previous = None
        for k, j in enumerate(indices):
            cell = cells[j]
            if cell not in cache:
                cache[cell] = response(grid, b // STRIP * STRIP, cell)
            point = points[j]
            mask, scale = solve(
                grid, b, j, point, quadrants[j], light[TRAIN, k], cache[cell]
            )
            packed = pack(mask, grid.handedness)
            mask = np.unpackbits(packed, axis=-1, count=grid.samples)[
                :, :: grid.handedness
            ].reshape(mask.shape)
            m = grid.model(b)
            base = replay(mask, point, m, scale)
            truth = light[~TRAIN, k]

            def rms(x):
                return float(np.sqrt(np.mean(x * x)))

            row = {
                "band": b,
                "tile": int(j),
                "xy": point.tolist(),
                "held": len(truth),
                "scale": scale,
                "flat_rmse": rms(light[TRAIN, k].mean() - truth),
                "binary_rmse": rms(base - truth),
                "target_mean": float(truth.mean()),
                "binary_mean": float(base.mean()),
            }
            if k == 0 or name == "east_seam":
                dense = replay(mask, point, replace(m, rays=2 * m.rays), scale)
                row.update(
                    double_ray_rmse=rms(dense - truth), ray_delta=rms(base - dense)
                )
            if name == "east_seam" and k:
                row["seam_rms"] = rms(base - previous)
            previous = base
            results[name].append(row)
            print(name, row, flush=True)
    publish(out / "check.json", results)
