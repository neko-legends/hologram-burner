"""Portable tests; run as a script with FIT SITES OUT to check a real band 80 slice."""
import io
import json
from pathlib import Path
import sys

import numpy as np
import pytest

from hologram import bulk, postdc_channel as channel
from quartet import compass05 as c, plate, silver04

GRID = plate.Grid(321953.09774963674, 4.291508925283614, 74.5)
SITE = dict(xy=(0., 40.5), address=(80, 960, 1, 0), step=.3725, pitch=.319717,
            active=(88, 184), duty=144)


@pytest.mark.parametrize('col', [0, 1])
@pytest.mark.parametrize('active,duty', [((0, 0), 0), ((0, 0), 53), ((0, 0), 288),
                                         ((88, 184), 136), ((88, 184), 152), ((0, 2), 1)])
def test_budget(active, duty, col):
    address = (80, 960, 1, col)
    m = c.mask(**(SITE | dict(active=active, duty=duty, address=address)))
    assert m.shape == (288, 268 + col) and m.dtype == np.uint8
    assert m.max() <= 1 and m.sum() == duty * (268 + col)
    start = duty - sum(active)//2
    assert m[:start].all()
    if np.random.default_rng([7351, *address]).random(3)[2] >= .5:
        active = active[::-1]
    for n in active:
        assert m[start:start+n].sum() == n * (268 + col) // 2
        start += n
    assert not m[start:].any()


def test_static_and_seed():
    assert c.mask((32, -40), (0, 0, 0, 1), .36, .33, (0, 0), 288).all()
    a = c.mask(**SITE)
    for address in [(81, 960, 1, 0), (80, 961, 1, 0), (80, 960, 0, 0)]:
        assert not np.array_equal(a, c.mask(**(SITE | dict(address=address))))
    np.testing.assert_array_equal(c.mask(**SITE), a)


@pytest.mark.parametrize('key,invalid', [
    ('xy', [(16, 40), (-16, 40), (0, 24.5), (0, 56.5), (0, np.nan), (True, 40)]),
    ('address', [(-1, 2, 0, 0), (0, -1, 1, 0), (1, 2, 2, 0), (1, 2, 0, 2), (1, 2, 0, False)]),
    ('step', [.359, .391, np.nan]), ('pitch', [.309, .331, np.inf]),
    ('active', [(1, 1), (-2, 0), (2., 4), (False, 0), (np.uint8(200), np.uint8(100))]),
    ('duty', [135, 153, 288, 144., True]),
])
def test_bad_mask(key, invalid):
    for value in invalid:
        with pytest.raises(ValueError):
            c.mask(**(SITE | {key: value}))


@pytest.mark.parametrize('address', [(80, 928, 0, 0), (80, 928, 0, 1)])
def test_independent_tracks(address):
    # Compute the two center rays directly, without the production directions or rank code.
    x, y = xy = silver04.centers(GRID, *address[:2])[address[2:]]
    r = np.hypot(x, y)
    m = GRID.model(80)
    data = c.mask(xy, address, m.step, m.pitch, (88, 184), 144)
    width = data.shape[1]
    angle = (np.arange(width) - (width-1)/2)*m.step/(r*1000)
    arc = r*1000*np.array([np.sin(angle), np.cos(angle)-1])

    def ray(pos, height):
        return np.array([pos-x, -y])/np.linalg.norm([pos-x, -y, height])

    light = ray(.34*32/740*118, 110)
    basis = np.array([[-y, x], [x, y]])/r
    freq = np.array([basis @ (light + ray(pos, 740))/.556 for pos in (-32, 32)])
    rng = np.random.default_rng([7351, *address])
    phases = rng.random(2)
    start = 8
    for eye in ([0, 1] if rng.random() < .5 else [1, 0]):
        n = (88, 184)[eye]
        rows = data[start:start+n]
        t = np.arange(n)[:, None] - (n-1)/2
        phi = freq[eye] @ arc + freq[eye, 1]*m.pitch*t + .14*t**2/n + phases[eye]
        score = np.cos(2*np.pi*phi)
        assert score[rows == 1].min() > score[rows == 0].max()
        # Incoherent row powers: no interference between independent tracks.
        power = abs((rows-.5) @ np.exp(-2j*np.pi*(freq @ arc)).T / width)**2
        assert power[:, eye].mean() > .05
        assert power[:, eye].mean() > 3*power[:, 1-eye].mean()
        start += n


def test_packing():
    entries = [[80, 928, 0, 0, 74, 146, 123], [80, 928, 1, 1, 0, 0, 37]]
    packed = c.tile(GRID, 80, 928, entries)
    bits = np.unpackbits(packed, axis=1)
    assert not bits[:, 537:].any()
    expected = np.zeros((576, 537), np.uint8)
    model = GRID.model(80)
    expected[:288, :268] = c.mask(silver04.centers(GRID, 80, 928)[0, 0], entries[0][:4],
                                  model.step, model.pitch, (74, 146), 123)
    expected[288:325, 268:] = 1
    np.testing.assert_array_equal(bits[:, :537], expected[:, ::-1])
    assert not c.tile(GRID, 80, 928, []).any()


def test_addresses_and_budgets():
    a = np.array([[0, 0, 0, 0, 0, 0, 288], [80, 928, 0, 1, 88, 184, 144]], '<u2')
    c._validate(GRID, a)
    for invalid in [a[::-1], a[[0, 0]]]:
        with pytest.raises(ValueError, match='sorted'):
            c._validate(GRID, invalid)
    for i, value in [(0, 163), (1, GRID.tiles(80)), (1, 0), (2, 2), (3, 2), (4, 90),
                     (4, 87), (5, 186), (5, 183), (5, 65534), (6, 135), (6, 153)]:
        bad = a.copy()
        bad[1, i] = value
        with pytest.raises(ValueError):
            c._validate(GRID, bad)
    for duty in (0, 287):
        bad = a.copy()
        bad[0, -1] = duty
        with pytest.raises(ValueError):
            c._validate(GRID, bad)


def test_npy_layout():
    for shape, dtype, suffix in [((1, 7), '<u2', b''), ((203260, 7), '>u2', b''),
                                 ((203260, 7), '<u2', b'x'), ((1,), object, b'')]:
        f = io.BytesIO()
        np.save(f, np.zeros(shape, dtype))
        with pytest.raises(ValueError, match='layout|allow_pickle'):
            c._sites(f.getvalue() + suffix, GRID)


def test_coverage():
    fit = dict(u=GRID.u, v=GRID.v, bit_nm_assumed=GRID.bit_nm,
               coverage=dict(measured_intervals_mm=[[24., 57.927]]))
    assert c._grid(fit, None) == (GRID, 0, 163)
    for bands in [(-1, 1), (163, 1), (80, 0), (162, 2), (True, 1)]:
        with pytest.raises(ValueError):
            c._grid(fit, bands)
    mid = GRID.radius(80)
    for intervals in [[[mid, 58]], [[24, mid]], [[24, mid-.01], [mid+.01, 58]]]:
        fit['coverage']['measured_intervals_mm'] = intervals
        with pytest.raises(ValueError, match='measured interval'):
            c._grid(fit, (80, 1))


def test_paths(tmp_path):
    raw = tmp_path / 'bad'
    raw.write_bytes(b'wrong pin')
    out = tmp_path / 'out'
    with pytest.raises(ValueError, match='SHA256'):
        c.build_plate(raw, raw, out, (80, 1))
    with pytest.raises(ValueError, match='jobs'):
        c.build_plate(raw, raw, out, (80, 1), 0)
    link = tmp_path / 'link'
    link.symlink_to(raw)
    with pytest.raises(ValueError, match='regular file'):
        c._pinned(link, c.FIT)
    parent = tmp_path / 'alias'
    parent.symlink_to(tmp_path)
    with pytest.raises(ValueError, match='plain directory'):
        c._pinned(parent / 'bad', c.SITES)
    assert not out.exists()


def check_partial(fit, sites, out):
    checked = bulk.Plate(out)
    design = json.loads((out / 'design.json').read_bytes())
    assert design['config'] == {k: v for k, v in checked.params.items() if k != 'rows'}
    assert design['fit_sha256'] == plate.sha(fit) == c.FIT
    assert design['sites_sha256'] == plate.sha(sites) == c.SITES
    assert checked.params['first_turn'] == GRID.turn(80) and checked.params['bands'] == 1
    a = np.load(sites, allow_pickle=False)
    a = a[a[:, 0] == 80]
    data = checked.load(0)
    for j in np.unique(a[:, 1]):
        np.testing.assert_array_equal(data[j], c.tile(GRID, 80, int(j), a[a[:, 1] == j]))
    assert not data[~np.isin(np.arange(len(data)), a[:, 1])].any()
    rub = int(checked.arc(GRID.turn(80) + 144 + 928.5/GRID.tiles(80)) // bulk.UNIT)
    info = channel.codebook_info()
    assert channel.parameters(checked, info, rub, 1, 1)['scope'] == 'partial demo'
    labels = checked.labels(rub, channel.CENTERS)
    assert labels.any() and not labels.all()
    target = channel.Writer(checked, info).target(rub)
    np.testing.assert_array_equal(target, channel.independent_request(checked, rub, channel.HIGH_BITS,
                                                                     channel.LOW_BITS))
    with pytest.raises(ValueError, match='SHA256'):
        c.build_plate(fit, fit, out, (80, 1))
    with pytest.raises(ValueError, match='empty output'):
        c.build_plate(fit, sites, out, (80, 1))
    print('band 80 checked:', len(a), 'sites; post-DC RUB', rub, 'matched; wrong sites and reuse rejected')


if __name__ == '__main__':
    check_partial(*map(Path, sys.argv[1:]))
