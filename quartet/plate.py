"""Experimental binary optical envelopes only. No media or sector output."""

import os

if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"

import argparse
import hashlib
import json
import math
import platform
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import cv2 as cv
import numpy as np
import scipy

from hologram import optics, scene
from quartet import plate_art

ANGLES = 64  # angular cells per quadrant
STRIP = 8  # adjacent radial bands per response bank
VIEW, TRAIN = scene.eyes()
EYES = VIEW[TRAIN]


def rotations():
    # For P=R P0, column j wants the row for R^-1 E_j at P0.
    indices = np.arange(625).reshape(25, 25)
    ranks = np.cumsum(TRAIN) - 1
    return [ranks[np.rot90(indices, -i).ravel()[TRAIN]] for i in range(4)]


PERM = rotations()


@dataclass(frozen=True)
class Grid:
    u: float
    v: float
    bit_nm: float
    handedness: int = -1
    seed: int = 123
    sectors: int = 12200000
    tracks: int = 576
    samples: int = 537
    exposure: float = 1.0

    def __post_init__(self):
        if not 0 < self.exposure <= 1:
            raise ValueError("Expected finite 0 < exposure <= 1")

    @property
    def T(self):
        return self.bit_nm * 1e-6

    @property
    def start(self):
        return math.floor((26 / self.T - self.u) / self.v)

    @property
    def count(self):
        return math.ceil(((56 / self.T - self.u) / self.v - self.start) / self.tracks)

    def turn(self, b):
        return self.start + b * self.tracks

    def radius(self, b):
        return self.T * (self.u + self.v * self.turn(b + 0.5))

    def tiles(self, b):
        return max(1, round(math.tau * self.radius(b) / (self.samples * 5 * self.T)))

    def model(self, b):
        # Exact mid-band angular cell width; core optics expresses step as 5*T.
        step = math.tau * self.radius(b) * 1000 / (self.tiles(b) * self.samples)
        return optics.Model(T=step / 5, pitch=self.v * self.T * 1000)

    def positions(self, b):
        n = self.tiles(b)
        turns = self.handedness * (np.arange(n) + 0.5) / n
        a = math.tau * turns
        points = self.radius(b) * np.column_stack((np.cos(a), np.sin(a)))
        # Nearest anchor on a periodic grid; wrap before splitting into quadrants.
        cell = np.rint(turns * (4 * ANGLES)).astype(int) % (4 * ANGLES)
        return points, cell % ANGLES, cell // ANGLES


def response(grid, base, cell):
    b = (base + min(base + STRIP, grid.count) - 1) / 2
    a = math.tau * cell / (4 * ANGLES)
    point = grid.radius(b) * np.array([math.cos(a), math.sin(a)])
    m = grid.model(b)
    freq, weights = optics.quadrature(point, EYES, m)
    bank = optics.carriers(point, EYES, m)
    K = optics.dictionary(freq, weights, bank, m)
    scale = K.mean(0).max()
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid diffraction normalization")
    return K, scale


def solve(grid, b, j, point, quadrant, target, reference):
    K, scale = reference
    # Invert permutation on the target instead of copying the full dictionary.
    linear = target[PERM[-int(quadrant)]].astype(float) * grid.exposure
    w = optics.fit(K, linear * scale)
    m = grid.model(b)
    bank = optics.carriers(point, EYES, m)
    rng = np.random.default_rng([grid.seed, grid.turn(b), int(j)])
    mask = optics.synthesize(grid.radius(b), bank, w, m, rng)
    return mask, scale


def pack(mask, handedness):
    return np.packbits(
        mask.reshape(-1, mask.shape[-1])[:, ::handedness], axis=-1, bitorder="big"
    )


def sha(path):
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def publish(path, data):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def prepare(args):
    fit = json.loads(args.fit.read_text())["fit"]
    grid = Grid(
        fit["u"],
        fit["v"],
        fit["bit_nm_assumed"],
        args.hand,
        args.seed,
        args.sectors,
        exposure=args.exposure,
    )
    if (
        not all(math.isfinite(x) and x > 0 for x in (grid.u, grid.v, grid.bit_nm))
        or grid.start < 0
    ):
        raise ValueError("Invalid spiral fit")
    if args.jobs < 1 or args.seed < 0 or args.sectors <= 0 or args.sectors % 32:
        raise ValueError("Check jobs, seed and whole RUB sector count")
    first, count = (0, grid.count) if args.full else args.bands or (0, 0)
    if not (args.check or args.paired) and not (
        0 <= first < first + count <= grid.count
    ):
        raise ValueError(f"Expected a contiguous subset of {grid.count} bands")
    config = dict(version=1, **asdict(grid), first_turn=grid.turn(first), bands=count)
    cv.setNumThreads(1)
    art, preview, marks = plate_art.compose(args.maps)
    meta = {
        "stage": "experimental only; unverified geometry, not a recording",
        "config": config,
        "first_index": first,
        "total_available": grid.count,
        "mode": "paired" if args.paired else "check" if args.check else "plate",
        "fit_sha256": sha(args.fit),
        "maps": {
            k: sha(args.maps / (k + ".png")) for k in ("color", "depth", "normal")
        },
        "code": {
            p.name: sha(p)
            for p in [
                *Path(__file__).parent.glob("plate*.py"),
                Path(scene.__file__),
                Path(optics.__file__),
            ]
        },
        "versions": [
            platform.python_version(),
            np.__version__,
            scipy.__version__,
            cv.__version__,
        ],
        "optical_model": asdict(
            replace(optics.Model(), T=grid.T * 1000, pitch=grid.T * grid.v * 1000)
        ),
        "step": "mid circumference / tiles / samples",
        "angles_per_quadrant": ANGLES,
        "strip": STRIP,
        "field_deg": [8, 8],
        "distance_mm": 530,
        "grid": 25,
        "train": "even checkerboard",
        "iterations": 100,
        "shade": 0.35,
        "portrait_z_mm": [-8, -1],
        "units": "mm, x right y up, z toward eye",
        "marks": marks,
    }
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    params = out / "design.json"
    if params.exists():
        if json.loads(params.read_text()) != meta:
            raise ValueError("Design or provenance changed; use a new output directory")
    elif any(out.iterdir()):
        raise ValueError("Expected a new or matching directory")
    else:
        publish(params, meta)
    tmp = out / "source.tmp.png"
    preview.save(tmp)
    tmp.replace(out / "source.png")
    print(
        json.dumps(
            dict(
                experimental=True,
                full_bands=grid.count,
                full_tiles=sum(grid.tiles(b) for b in range(grid.count)),
                **config,
            )
        ),
        flush=True,
    )
    return grid, art, config, first


def resume(out, config, grid, first):
    receipt = out / "progress.json"
    rows = json.loads(receipt.read_text()) if receipt.exists() else []
    if len(rows) > config["bands"]:
        raise ValueError("Excess progress rows")
    for i, row in enumerate(rows):
        path = out / f"band-{i:04}.npy"
        if row != {"band": i, "tiles": grid.tiles(first + i), "sha256": sha(path)}:
            raise ValueError(f"Corrupt receipt or band {i}")
    final = out / "plate.json"
    if final.exists() and (
        len(rows) != config["bands"]
        or json.loads(final.read_text()) != {**config, "rows": rows}
    ):
        raise ValueError("Inconsistent published plate")
    return rows


def generate(out, grid, art, config, first, jobs):
    rows = resume(out, config, grid, first)
    end = first + config["bands"]
    start = first + len(rows)
    with ThreadPoolExecutor(jobs) as pool:
        for base in range(start // STRIP * STRIP, end, STRIP):
            bands = range(max(start, base), min(base + STRIP, end))
            if not bands:
                continue
            before = time.monotonic()
            positions = [grid.positions(b) for b in bands]
            points = np.concatenate([p for p, _, _ in positions])
            targets = plate_art.targets(art, points, EYES)
            cache = {}
            offset = 0
            print(
                f"strip {base}: {len(points)} targets {time.monotonic() - before:.3f}s",
                flush=True,
            )
            for b, (p, cells, quadrants) in zip(bands, positions):
                tick = time.monotonic()
                data = np.zeros(
                    (len(p), grid.tracks, (grid.samples + 7) // 8), np.uint8
                )
                light = targets[offset : offset + len(p)]
                active = light.any(axis=1)

                def group(
                    cell,
                    active=active,
                    cells=cells,
                    cache=cache,
                    base=base,
                    b=b,
                    p=p,
                    quadrants=quadrants,
                    light=light,
                    data=data,
                ):
                    js = np.flatnonzero(active & (cells == cell))
                    if len(js) and cell not in cache:
                        cache[cell] = response(grid, base, cell)
                    for j in js:
                        mask, _ = solve(
                            grid, b, j, p[j], quadrants[j], light[j], cache[cell]
                        )
                        data[j] = pack(mask, grid.handedness)

                # One owner per cache entry and disjoint destination tiles.
                list(pool.map(group, range(ANGLES)))
                offset += len(p)
                i = b - first
                path = out / f"band-{i:04}.npy"
                tmp = path.with_suffix(".tmp.npy")
                np.save(tmp, data, allow_pickle=False)
                tmp.replace(path)
                rows.append({"band": i, "tiles": len(p), "sha256": sha(path)})
                publish(out / "progress.json", rows)
                print(
                    f"band {b}: {len(p)} tiles {active.sum()} active {len(cache)} banks {time.monotonic() - tick:.3f}s {rows[-1]['sha256']}",
                    flush=True,
                )
    publish(out / "plate.json", {**config, "rows": rows})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("maps", type=Path)
    parser.add_argument(
        "fit",
        type=Path,
        help="simulation summary.json with fit.u, v and bit_nm_assumed",
    )
    parser.add_argument("out", type=Path)
    parser.add_argument("--hand", type=int, choices=(-1, 1), default=-1)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--sectors", type=int, default=12200000)
    parser.add_argument(
        "--exposure",
        type=float,
        default=1.0,
        help="linear fit target multiplier (0 < E <= 1; default 1)",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--paired", action="store_true", help="fixed 1 vs 0.5 survey, no plate"
    )
    mode.add_argument(
        "--check", action="store_true", help="selected full-model hogels, no plate"
    )
    mode.add_argument("--bands", type=int, nargs=2, metavar=("FIRST", "COUNT"))
    mode.add_argument("--full", action="store_true", help="all bands (multi-GB)")
    args = parser.parse_args()
    if args.paired and args.exposure != 1:
        parser.error("--paired fixes both exposures; omit --exposure")
    grid, art, config, first = prepare(args)
    if args.paired:
        from quartet.plate_field import survey

        survey(args.out, grid, art, args.jobs)
    elif args.check:
        from quartet.plate_check import check

        check(args.out, grid, art)
    else:
        generate(args.out, grid, art, config, first, args.jobs)


if __name__ == "__main__":
    main()
