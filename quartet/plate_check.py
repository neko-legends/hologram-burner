"""Full-model, fixed-mask numerical checks. No gain adjustment on test views."""

from dataclasses import replace

import numpy as np

from hologram import optics
from quartet.evaluate import PATCHES
from quartet.plate import STRIP, TRAIN, VIEW, pack, publish, response, solve


def replay(mask, point, m, scale, exposure=1.0, viewers=VIEW[~TRAIN]):
    freq, weights = optics.quadrature(point, viewers, m)
    return (
        optics.power(mask, np.linalg.norm(point), freq, m) @ weights / scale / exposure
    )


def stored_mask(mask, grid):
    packed = pack(mask, grid.handedness)
    return np.unpackbits(packed, axis=-1, count=grid.samples)[
        :, :: grid.handedness
    ].reshape(mask.shape)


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
            mask = stored_mask(mask, grid)
            m = grid.model(b)
            base = replay(mask, point, m, scale, grid.exposure)
            truth = light[~TRAIN, k]

            def rms(x):
                return float(np.sqrt(np.mean(x * x)))

            row = {
                "band": b,
                "tile": int(j),
                "xy": point.tolist(),
                "held": len(truth),
                "scale": scale,
                "exposure": grid.exposure,
                "flat_rmse": rms(light[TRAIN, k].mean() - truth),
                "binary_rmse": rms(base - truth),
                "target_mean": float(truth.mean()),
                "binary_mean": float(base.mean()),
            }
            if k == 0 or name == "east_seam":
                dense = replay(
                    mask, point, replace(m, rays=2 * m.rays), scale, grid.exposure
                )
                row.update(
                    double_ray_rmse=rms(dense - truth), ray_delta=rms(base - dense)
                )
            if name == "east_seam" and k:
                row["seam_rms"] = rms(base - previous)
            previous = base
            results[name].append(row)
            print(name, row, flush=True)
    publish(out / "check.json", results)
