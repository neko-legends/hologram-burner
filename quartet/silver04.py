"""Offline Silver Dragon horizontal-parallax Plate v1 experiment."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import platform
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
import scipy
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates

from hologram import bulk, optics, postdc_channel
from quartet import compass as c, plate

MAPS = Path(__file__).resolve().parents[1] / 'studio/public/samples/dragon'
ASSETS = {
    'color.png': '52c7f0be5d68bd695a09aa87093c48c2033047889df2620a9db60722e4c25571',
    'depth.png': '184e04e39748698180c008621d54d2d6172476531ffcf5246529849544c08440',
    'normal.png': '036074b6d19b19aabdae57fb861fdc9dd3a5d7c36fc75b4a7ba8a54e64ebbf55',
}
EYES = (-32., 0., 32.)
VIEWERS = np.array([(x, 0., c.D) for x in EYES])
COLUMNS = (slice(0, 268), slice(268, 537))


def _asset(maps, name):
    raw = bulk.regular(maps / name).read_bytes()
    bulk.require(hashlib.sha256(raw).hexdigest() == ASSETS[name], f'Unexpected {name}')
    with Image.open(io.BytesIO(raw)) as image:
        return np.asarray(image, dtype=float) / 255


class Portrait:
    def __init__(self, maps: Path = MAPS):
        color, depth, normal = (_asset(maps, name) for name in ASSETS)
        alpha = color[..., 3]
        yy, xx = np.nonzero(alpha)
        self.cx = (xx.min() + xx.max()) / 2
        self.cy = (yy.min() + yy.max()) / 2
        self.scale = 28 / (yy.max() - yy.min() + 1)
        rgb = color[..., :3]
        linear = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055)**2.4)
        lum = linear @ [.2126, .7152, .0722]
        n = normal * 2 - 1
        n /= np.linalg.norm(n, axis=-1, keepdims=True)
        light = np.clip(n @ [-.36, .48, .8], 0, 1)
        # Retain fine ink and catchlights against the pale face and hair.
        tone = lum**.78 * (.77 + .27 * light)
        self.art = alpha * np.clip(tone + .38 * (tone - gaussian_filter(tone, 1.6)), 0, 1)

        near = depth[yy, xx]
        distance = 14 - 12 * (depth - near.min()) / np.ptp(near)
        # Invert the projected scanlines, extending depth (not ink) across
        # transparent gaps. This sample has no folds; reject any non-invertible row.
        x = np.arange(depth.shape[1])
        self.inverse = np.zeros((3, *depth.shape))
        for y in np.unique(yy):
            valid = np.flatnonzero(alpha[y])
            d = np.interp(x, valid, distance[y, valid])
            for i in (0, 2):
                projected = x + d * EYES[i] / ((c.D + d) * self.scale)
                bulk.require(np.all(np.diff(projected) > 0), 'Folded depth projection')
                self.inverse[i, y] = np.interp(x, projected, x) - x

    def sample(self, x, y):
        x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
        bulk.require(np.isfinite(x).all() and np.isfinite(y).all(), 'Nonfinite position')
        u = self.cx + x.ravel() / self.scale
        v = self.cy + (41 - y.ravel()) / self.scale
        result = []
        for i in range(3):
            du = map_coordinates(self.inverse[i], (v, u), order=1) if i != 1 else 0
            result.append(map_coordinates(self.art, (v, u + du), order=1))
        return np.stack(result, axis=-1).reshape(x.shape + (3,))


def _frame(raw):
    with Image.open(io.BytesIO(raw)) as image:
        bulk.require(image.format == 'PNG' and image.mode == 'L' and image.size == (4800, 4800)
                     and image.n_frames == 1, 'Expected 4800x4800 grayscale PNG')
        image.verify()
    with Image.open(io.BytesIO(raw)) as image:
        return np.asarray(image) >= 128


def load_frame(path: Path):
    return _frame(bulk.regular(path).read_bytes())


def centers(grid, b, j):
    """Global mm [increasing radius, increasing CCW angle, xy], before packing."""
    n = grid.tiles(b)
    bulk.require(0 <= b < grid.count and 0 <= j < n, 'Tile outside grid')
    r = grid.radius(b) + np.array([-144., 144.]) * grid.v * grid.T
    a = math.tau / n * (grid.handedness * (j + .5) + np.array([-134.5, 134.]) / 537)
    return r[:, None, None] * np.column_stack((np.cos(a), np.sin(a)))


def _field(x, y):
    return (abs(x) <= 17) & (y >= 26) & (y <= 55.9)


def _inside(grid, b, j):
    a = math.tau * (grid.handedness * (j + .5) / grid.tiles(b))
    r = grid.radius(b)
    return _field(r * math.cos(a), r * math.sin(a))


def _counts(points, portrait):
    values = portrait.sample(points[..., 0], points[..., 1])
    return 2 * np.rint(48 * values).astype(int)


def levels(grid, b, j, portrait):
    points = centers(grid, b, j)
    return _counts(points, portrait) if _inside(grid, b, j) else np.zeros((2, 2, 3), int)


def _cell(point, width, counts, m, rng):
    frequencies = optics.directions(point, VIEWERS, m, np.zeros((1, 6)))[:, 0] / .556
    # Same arc as optics.arc, but centered between samples for the even width.
    radius = np.linalg.norm(point) * 1000
    angle = (np.arange(width) - (width - 1) / 2) * m.step / radius
    u, sag = radius * np.sin(angle), -2 * radius * np.sin(angle / 2)**2
    tracks = np.arange(96) - 47.5
    mask = np.empty((3, 96, width), bool)
    for i, (ft, fr) in enumerate(frequencies):
        radial = np.where(abs(tracks) < counts[i] / 2, fr * m.pitch, .5)
        phase = ft * u + fr * sag + (tracks * radial)[:, None] + rng.random()
        mask[i] = c.balanced(phase)
    return mask.reshape(288, width)


def tile(grid, b, j, portrait, frame=None):
    points = centers(grid, b, j)
    inside = _inside(grid, b, j)
    counts = _counts(points, portrait) if inside else np.zeros((2, 2, 3), int)
    marks = np.zeros((2, 2), bool)
    if frame is not None:
        col, row = np.floor(2400 + points * [40, -40]).astype(int).transpose(2, 0, 1)
        marks = frame[row, col] & ~counts.any(axis=2)
    if not inside and not marks.any():
        return np.zeros((576, 68), np.uint8)
    mask = np.zeros((576, 537), bool)
    rng = np.random.default_rng([grid.seed, grid.turn(b), int(j)])
    m = grid.model(b)
    for row in range(2):
        for col, sl in enumerate(COLUMNS):
            dst = mask[row*288:(row+1)*288, sl]
            if inside:
                dst[:] = _cell(points[row, col], dst.shape[1], counts[row, col], m, rng)
            if marks[row, col]:
                dst[:] = True
    return plate.pack(mask, grid.handedness)


def _json(raw):
    return json.loads(raw, object_pairs_hook=postdc_channel.unique_pairs)


def _resume(out, design, grid, first):
    params = out / 'design.json'
    config = design['config']
    files = {postdc_channel.single(p).name for p in out.iterdir()}
    if not files:
        plate.publish(params, design)
        return []
    bulk.require('design.json' in files and _json(params.read_bytes()) == design, 'Design mismatch')
    rows = _json((out / 'progress.json').read_bytes()) if 'progress.json' in files else []
    bulk.require(type(rows) is list and len(rows) <= config['bands'], 'Invalid progress')
    allowed = {'design.json', 'progress.json', 'plate.json'}
    allowed.update(f'band-{i:04d}.npy' for i in range(len(rows)))
    bulk.require(files <= allowed, 'Unknown or unreceipted output')
    # Check exact serialization too: reject duplicate keys and bool/int substitutions.
    for name, data in [('design.json', design), ('progress.json', rows),
                       ('plate.json', {**config, 'rows': rows})]:
        if name in files:
            bulk.require((out / name).read_bytes() == (json.dumps(data, indent=2, allow_nan=False) + '\n').encode(),
                         f'Invalid {name}')
    for row in rows:
        bulk.require(type(row) is dict and type(row.get('band')) is int and type(row.get('tiles')) is int,
                     'Invalid band receipt')
    rows = plate.resume(out, config, grid, first)
    for row in rows:
        path = out / f"band-{row['band']:04d}.npy"
        data = np.load(path, mmap_mode='r', allow_pickle=False)
        bulk.require(data.shape == (row['tiles'], 576, 68) and data.dtype == np.uint8
                     and data.flags.c_contiguous and path.stat().st_size == data.offset + data.nbytes
                     and not (data[:, :, -1] & 127).any(), 'Invalid band layout or padding')
    return rows


def build_plate(fit_path, out, bands, frame_path=None, jobs=1):
    raw = bulk.regular(fit_path).read_bytes()
    fit = _json(raw)['fit']
    values = [fit[k] for k in ('u', 'v', 'bit_nm_assumed')]
    bulk.require(all(type(x) in (int, float) and math.isfinite(x) and x > 0 for x in values),
                 'Invalid spiral fit')
    grid = plate.Grid(*values)
    bulk.require(grid.start >= 0 and grid.count == 163, 'Expected Compass grid')
    end = grid.turn(grid.count)
    # Upper bound spiral length by circumferential integral + radial travel (T).
    length = math.tau * end * (grid.u + grid.v * end / 2) + end * grid.v
    bulk.require(length <= grid.sectors // 32 * bulk.UNIT, 'Plate beyond spiral')
    first, count = (0, grid.count) if bands is None else bands
    bulk.require(0 <= first < first + count <= grid.count and jobs > 0, 'Invalid bands or jobs')
    portrait = Portrait()
    frame = frame_hash = None
    if frame_path is not None:
        data = bulk.regular(frame_path).read_bytes()
        frame, frame_hash = _frame(data), hashlib.sha256(data).hexdigest()
    config = dict(version=1, **asdict(grid), first_turn=grid.turn(first), bands=count)
    sources = [Path(p) for p in (__file__, plate.__file__, c.__file__, optics.__file__, bulk.__file__,
                                postdc_channel.__file__)]
    design = dict(name='silver04', config=config, first_index=first, total_available=grid.count,
                  fit_sha256=hashlib.sha256(raw).hexdigest(), maps_sha256=ASSETS, frame_sha256=frame_hash,
                  code={p.name: plate.sha(p) for p in sources}, eyes_mm=VIEWERS.tolist(),
                  versions=[platform.python_version(), np.__version__, scipy.__version__, Image.__version__])
    out = bulk.directory(out, create=True)
    rows = _resume(out, design, grid, first)
    with ThreadPoolExecutor(jobs) as pool:
        for i in range(len(rows), count):
            b = first + i
            points = grid.positions(b)[0]
            data = np.zeros((len(points), 576, 68), np.uint8)
            indices = range(len(points)) if frame is not None else np.flatnonzero(_field(*points.T))

            def render(j):
                data[j] = tile(grid, b, int(j), portrait, frame)

            list(pool.map(render, indices))
            path = out / f'band-{i:04d}.npy'
            tmp = path.with_suffix('.tmp.npy')
            with tmp.open('xb') as fp:
                np.save(fp, data, allow_pickle=False)
            tmp.replace(path)
            rows.append(dict(band=i, tiles=len(points), sha256=plate.sha(path)))
            plate.publish(out / 'progress.json', rows)
            print(b, rows[-1], flush=True)
    if not (out / 'plate.json').exists():
        plate.publish(out / 'plate.json', {**config, 'rows': rows})
    checked = bulk.Plate(out)
    print('plate v1', checked.hash, flush=True)
    return checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('fit', type=Path)
    parser.add_argument('out', type=Path)
    scope = parser.add_mutually_exclusive_group(required=True)
    scope.add_argument('--bands', type=int, nargs=2, metavar=('FIRST', 'COUNT'))
    scope.add_argument('--full', action='store_true')
    parser.add_argument('--frame', type=Path)
    parser.add_argument('--jobs', type=int, default=1)
    args = parser.parse_args()
    build_plate(args.fit, args.out, args.bands, args.frame, args.jobs)


if __name__ == '__main__':
    main()
