"""Sparse east Compass cube counterfactuals. No channel or medium model."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import scipy

from hologram import optics
from quartet import compass as c
from quartet import compass_replay as replay
from quartet import plate
from quartet.stealth_replay import FIT

VIEWS = 'aCb'
GRID = plate.Grid(321953.09774963674, 4.291508925283614, 74.5, handedness=-1, seed=123)
SOURCE_Y = 8.0
GATES = {'flat': (25e-6, 10), 'sigma1': (12.5e-6, 3)}
MODES = ('flat', 'sigma1', 'sigma3', 'independent')


def load_grid(path):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != FIT:
        raise ValueError('Expected historical Compass fit')
    fit = json.loads(data)['fit']
    return plate.Grid(fit['u'], fit['v'], fit['bit_nm_assumed'], handedness=-1, seed=123)


def sites(grid):
    targets = np.array(list(product((32, 36, 40), (-23, -19, -15))))
    candidates = []
    for b in range(grid.count):
        points = grid.positions(b)[0]
        inside = np.all(abs(points - c.BOX[VIEWS]) < [5.5, 5], axis=1)
        for j in np.flatnonzero(inside):
            if c.layout(*points[j])[0] == VIEWS:
                candidates.append((b, int(j), points[j]))
    xy = np.array([p for _, _, p in candidates])
    return [candidates[np.argmin(((xy - t) ** 2).sum(1))][:2] for t in targets]


def frequencies(point, model, *, centered=False, design=False):
    if design:
        offsets, wave = np.zeros((1, 6)), np.array([0.556])
    else:
        offsets, wave = replay.rays(model)
    if not centered:
        offsets[:, 1] += SOURCE_Y
    eyes = np.array([[*c.EYES[e], c.D] for e in VIEWS])
    return optics.directions(point, eyes, model, offsets) / wave[None, :, None]


def tile(grid, b, j, lit=None, *, centered=False):
    if grid != GRID or not 0 <= b < grid.count or not 0 <= j < grid.tiles(b):
        raise ValueError('Expected historical grid and valid indices')
    p = grid.positions(b)[0][j]
    panel, actual = c.layout(*p)
    if panel != VIEWS or p[0] <= abs(p[1]):
        raise ValueError('Expected east cube')
    if lit is None:
        lit = actual
    if not isinstance(lit, str) or lit != ''.join(e for e in VIEWS if e in lit):
        raise ValueError('Expected ordered cube membership')
    m = grid.model(b)
    orders = frequencies(p, m, centered=centered, design=True)[:, 0]
    u, sag = optics.arc(grid.radius(b), m)
    v = (np.arange(m.tracks) - m.tracks // 2)[:, None] * m.pitch
    rng = np.random.default_rng([grid.seed, grid.turn(b), int(j)])
    mask = np.empty((m.bands, m.tracks, m.samples), bool)
    for i, band in enumerate(mask):
        ft, fr = orders[i if i < 3 else 1]
        on = c.balanced(ft * u + fr * (v + sag) + rng.random())
        band[:] = on if i < 3 and VIEWS[i] in lit else on[:, ::-1]
    return plate.pack(mask, grid.handedness)


def integrate(freq, powers):
    coherent, independent = powers.transpose(2, 0, 1)
    values = {'flat': coherent, 'independent': independent}
    for sigma in (1, 3):
        eta = np.exp(-((2 * np.pi * sigma * freq[..., 0]) ** 2))
        values[f'sigma{sigma}'] = eta * coherent + (1 - eta) * independent
    return {mode: dict(zip(VIEWS, a.mean(1).tolist(), strict=True))
            for mode, a in values.items()}


def measure(grid, b, j):
    p, m = grid.positions(b)[0][j], grid.model(b)
    actual = c.layout(*p)[1]
    states = {}
    for centered in (False, True):
        freq = frequencies(p, m, centered=centered)
        if centered:
            masks = {'old': c.tile(grid, b, j, p),
                     'centerBlank': tile(grid, b, j, '', centered=True),
                     'centerC': tile(grid, b, j, 'C', centered=True)}
        else:
            masks = {s or 'blank': tile(grid, b, j, s) for s in ('', *VIEWS, VIEWS)}
            masks['actual'] = tile(grid, b, j)
        for state, packed in masks.items():
            powers = replay.power(packed, grid.radius(b), m, freq.reshape(-1, 2)).reshape(freq.shape)
            states[state] = {
                'sha256': hashlib.sha256(packed).hexdigest(),
                'full': integrate(freq, powers),
                'half': integrate(freq[:, :2048], powers[:, :2048]),
            }
    return {'band': b, 'tile': j, 'xy': p.tolist(), 'lit': actual, 'states': states}


def contrast(matrix, e, mode):
    target = matrix[e][e]
    refs = {'blank@' + e: matrix['blank'][e]}
    for other in VIEWS.replace(e, ''):
        refs[other + '@' + e] = matrix[other][e]
        refs[e + '@' + other] = matrix[e][other]
    worst = max(refs, key=refs.get)
    result = {'target': target, 'worst': worst,
              'ratios': {k: target / v if v else None for k, v in refs.items()}}
    if mode in GATES:
        floor, ratio = GATES[mode]
        result['passed'] = target >= floor and target >= ratio * refs[worst]
    return result


def summarize(rows, window, mode):
    matrices = [{s: data[window][mode] for s, data in row['states'].items()} for row in rows]
    means = {s: {e: float(np.mean([a[s][e] for a in matrices])) for e in VIEWS}
             for s in matrices[0]}
    views = {}
    for e in VIEWS:
        cases = [dict(band=r['band'], tile=r['tile'], **contrast(a, e, mode))
                 for r, a in zip(rows, matrices, strict=True)]
        views[e] = {
            'mean': contrast(means, e, mode),
            'weakest': min(cases, key=lambda x: x['target']),
            'least_contrast': min(cases, key=lambda x: x['ratios'][x['worst']]),
        }
    return {'means': means, 'views': views}


def run(grid):
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(lambda site: measure(grid, *site), sites(grid)))
    summary = {w: {mode: summarize(rows, w, mode) for mode in MODES} for w in ('half', 'full')}
    passed = all(summary['full'][mode]['views'][e]['mean']['passed']
                 for mode in GATES for e in VIEWS)
    return {
        'fit_sha256': FIT, 'numpy': np.__version__, 'scipy': scipy.__version__,
        'source_mm': [0, SOURCE_Y, grid.model(0).height], 'gates': GATES,
        'sites': rows, 'summary': summary, 'passed': passed,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('fit', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    grid = load_grid(args.fit)
    if args.output.exists():
        parser.error('Output already exists')
    result = run(grid)
    text = json.dumps(result, allow_nan=False, indent=2)
    with args.output.open('x') as f:
        f.write(text + '\n')
    print(args.output, 'optical gates passed:', result['passed'])


if __name__ == '__main__':
    main()
