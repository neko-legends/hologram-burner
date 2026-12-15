"""Compass V: pinned, offline two-pupil Silver Dragon Plate v1 adapter."""
import argparse
import hashlib
import io
import json
import math
import platform
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from itertools import groupby
from pathlib import Path

import numpy as np
import scipy

from hologram import bulk, dualband, optics, postdc_channel
from hologram.bulk import require
from quartet import compass, plate, silver04

FIT = '7051f2e2e2c751bba25579420976034f67879e9c9fe1894107da88245b46a4e4'
SITES = 'f13397b722f9f119a387a4bfd165d920b135399c7052e8b16aa42cbb5c1f4fc9'
EYES = np.array([[-32., 0., 740.], [32., 0., 740.]])
SHIFT = .34 * 32 / 740 * 118
MODEL = optics.Model(height=110., emitter=1.5, pupil=4.)
WAVE = .556
SLOPE = .28
SEED = 7351


def mask(xy, address, step, pitch, active, duty):
    """Unpacked, unmirrored uint8 site. Position in mm; step and pitch in µm."""
    b, j, row, col = map(dualband._integer, dualband._vector(address, 4, 'address'))
    require(min(b, j) >= 0 and row in (0, 1) and col in (0, 1), 'Invalid site address')
    step = dualband._real(step, .36, .39, 'step')
    pitch = dualband._real(pitch, .31, .33, 'pitch')
    counts = tuple(map(dualband._integer, dualband._vector(active, 2, 'active')))
    require(all(n >= 0 and n % 2 == 0 for n in counts) and sum(counts) <= 288,
            'Invalid active rows')
    duty = dualband._integer(duty)
    half = sum(counts) // 2
    require(half <= duty <= 288 - half, 'Invalid duty')
    width = 268 + col
    if duty == 288:
        for value in dualband._vector(xy, 2, 'xy'):
            require(math.isfinite(dualband._real(value, -math.inf, math.inf, 'coordinate')),
                    'Nonfinite coordinate')
        return np.ones((288, width), np.uint8)
    point = dualband._point(xy)
    dst = np.zeros((288, width), np.uint8)
    start = duty - half
    dst[:start] = 1
    if not half:
        return dst

    radius = np.linalg.norm(point) * 1000
    angle = (np.arange(width) - (width - 1) / 2) * step / radius
    u = radius * np.sin(angle)
    sag = -2 * radius * np.sin(angle / 2)**2
    offsets = np.array([[SHIFT, 0., 0., 0., 0., 0.]])
    freq = optics.directions(point, EYES, MODEL, offsets)[:, 0] / WAVE
    rng = np.random.default_rng([SEED, b, j, row, col])
    phases = rng.random(2)
    order = (0, 1) if rng.random() < .5 else (1, 0)
    for eye in order:
        n = counts[eye]
        if n:
            ft, fr = freq[eye]
            t = (np.arange(n) - (n - 1) / 2)[:, None]
            phase = u*ft + fr*(sag + pitch*t) + .5*SLOPE/n*t*t + phases[eye]
            dst[start:start+n] = compass.balanced(phase)
            start += n
    return dst


def tile(grid, b, j, entries):
    """Pack one tile from its validated seven-column rows (omissions are zero)."""
    points = silver04.centers(grid, b, j)
    m = grid.model(b)
    data = np.zeros((576, 537), np.uint8)
    for band, index, row, col, left, right, duty in entries:
        require((band, index) == (b, j), 'Wrong tile')
        start = 288 * int(row)
        data[start:start+288, silver04.COLUMNS[col]] = mask(
            points[row, col], (b, j, row, col), m.step, m.pitch, (left, right), duty)
    return plate.pack(data, grid.handedness)


def _pinned(path, expected):
    path = Path(path)
    bulk.directory(path.parent)
    raw = bulk.regular(path).read_bytes()
    require(hashlib.sha256(raw).hexdigest() == expected, f'Unexpected SHA256: {path}')
    return raw


def _grid(fit, bands):
    values = [fit[k] for k in ('u', 'v', 'bit_nm_assumed')]
    require(all(type(v) in (int, float) and math.isfinite(v) and v > 0 for v in values),
            'Invalid spiral fit')
    grid = plate.Grid(*values)
    require(grid.start >= 0 and grid.count == 163, 'Expected Compass grid')
    first, count = (0, grid.count) if bands is None else bands
    require(type(first) is int and type(count) is int and 0 <= first < first + count <= grid.count,
            'Invalid bands')
    end = grid.turn(first + count)
    inner, outer = [(grid.u + grid.v*q)*grid.T for q in (grid.turn(first), end)]
    intervals = fit['coverage']['measured_intervals_mm']
    require(any(math.isfinite(lo) and math.isfinite(hi) and lo <= inner < outer <= hi
                for lo, hi in intervals), 'Outside measured interval')
    if count == grid.count:
        require(inner <= 26.52 and outer >= 55.78, 'Incomplete art annulus')
    # Upper bound in T: circumference integral plus radial travel.
    length = math.tau * end * (grid.u + grid.v * end / 2) + end * grid.v
    require(length <= grid.sectors // 32 * bulk.UNIT, 'Plate beyond spiral')
    return grid, first, count


def _validate(grid, sites):
    # Widen before any arithmetic, including invalid inputs near uint16 max.
    b, j, row, col, left, right, duty = sites.astype(np.int64).T
    sizes = np.array([grid.tiles(i) for i in range(grid.count)])
    require(np.all(b < grid.count) and np.all(j < sizes[b]) and np.all(row < 2)
            and np.all(col < 2), 'Invalid address')
    key = ((b * sizes.max() + j) * 2 + row) * 2 + col
    require(np.all(np.diff(key) > 0), 'Expected strictly sorted unique sites')
    half = (left + right) // 2
    require(np.all((left <= 88) & (right <= 184) & (left % 2 == 0) & (right % 2 == 0)
                   & (duty > 0) & (half <= duty) & (duty <= 288 - half)), 'Invalid site budget')
    for i in np.flatnonzero(duty != 288):
        x, y = silver04.centers(grid, int(b[i]), int(j[i]))[row[i], col[i]]
        require(abs(x) < 16 and abs(y - 40.5) < 16, 'Outside north portrait')


def _sites(raw, grid):
    stream = io.BytesIO(raw)
    data = np.load(stream, allow_pickle=False)
    require(isinstance(data, np.ndarray) and data.shape == (203260, 7) and data.dtype == '<u2'
            and data.flags.c_contiguous and stream.tell() == len(raw), 'Invalid sites layout')
    _validate(grid, data)
    return data


def build_plate(fit_path, sites_path, out, bands, jobs=1):
    require(type(jobs) is int and jobs > 0, 'Invalid jobs')
    fit = json.loads(_pinned(fit_path, FIT), object_pairs_hook=postdc_channel.unique_pairs)['fit']
    grid, first, count = _grid(fit, bands)
    sites = _sites(_pinned(sites_path, SITES), grid)
    config = dict(version=1, **asdict(grid), first_turn=grid.turn(first), bands=count)
    sources = [Path(__file__), *(Path(m.__file__) for m in
                (plate, silver04, compass, dualband, optics, bulk, postdc_channel))]
    design = dict(name='compass05', config=config, first_index=first, total_available=grid.count,
                  fit_sha256=FIT, sites_sha256=SITES, code={p.name: plate.sha(p) for p in sources},
                  versions=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__),
                  eyes_mm=EYES.tolist(), source_mm=[SHIFT, 0., MODEL.height], pupil_mm=MODEL.pupil,
                  emitter_mm=MODEL.emitter, wavelength_um=WAVE, phase_slope=SLOPE, phase_seed=SEED,
                  measured_intervals_mm=fit['coverage']['measured_intervals_mm'])
    out = bulk.directory(out, create=True)
    require(not any(out.iterdir()), 'Expected empty output directory')
    plate.publish(out / 'design.json', design)
    rows = []
    with ThreadPoolExecutor(jobs) as pool:
        for i, b in enumerate(range(first, first + count)):
            data = np.zeros((grid.tiles(b), 576, 68), np.uint8)
            lo, hi = sites[:, 0].searchsorted([b, b + 1])
            groups = groupby(sites[lo:hi], key=lambda entry: int(entry[1]))

            def render(group):
                j, entries = group
                data[j] = tile(grid, b, j, entries)

            list(pool.map(render, ((j, list(entries)) for j, entries in groups)))
            path = out / f'band-{i:04d}.npy'
            tmp = path.with_suffix('.tmp.npy')
            with tmp.open('xb') as fp:
                np.save(fp, data, allow_pickle=False)
            tmp.replace(path)
            rows.append(dict(band=i, tiles=len(data), sha256=plate.sha(path)))
            plate.publish(out / 'progress.json', rows)
            print(b, rows[-1], flush=True)
    plate.publish(out / 'plate.json', {**config, 'rows': rows})
    checked = bulk.Plate(out)
    print('plate v1', checked.hash, flush=True)
    return checked


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('fit', type=Path)
    parser.add_argument('sites', type=Path)
    parser.add_argument('out', type=Path)
    scope = parser.add_mutually_exclusive_group(required=True)
    scope.add_argument('--bands', type=int, nargs=2, metavar=('FIRST', 'COUNT'))
    scope.add_argument('--full', action='store_true')
    parser.add_argument('--jobs', type=int, default=1)
    args = parser.parse_args()
    build_plate(args.fit, args.sites, args.out, args.bands, args.jobs)


if __name__ == '__main__':
    main()
