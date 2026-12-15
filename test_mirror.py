from dataclasses import replace
from itertools import combinations

import numpy as np
import pytest

from hologram import optics
from quartet import compass as c
from quartet import compass_replay as replay
from quartet import mirror as m

g = m.GRID
SITES = [(72, 122), (60, 99), (50, 77), (90, 121), (79, 98), (70, 76),
         (109, 120), (99, 98), (90, 76)]


def unpack(data):
    assert data.shape == (576, 68) and data.dtype == np.uint8
    assert not np.any(data[:, -1] & 127)
    bits = np.unpackbits(data, axis=1, count=537, bitorder='big')[:, ::-1].reshape(4, 144, 537)
    assert np.all(bits.sum((1, 2)) == 38664)
    return bits


def test_sites_and_coordinates():
    assert m.sites(g) == SITES
    for b, j in SITES:
        p = g.positions(b)[0][j]
        model = g.model(b)
        assert (model.height, model.emitter, model.pupil, c.D) == (109.6843, 3, 4, 530)
        assert c.layout(*p)[0] == 'aCb' and p[0] > abs(p[1])
        assert np.array_equal(m.tile(g, b, j), m.tile(g, b, j, c.layout(*p)[1]))
        for design in (False, True):
            offsets, wave = (np.zeros((1, 6)), [0.556]) if design else replay.rays(model)
            freq = m.frequencies(p, model, design=design)
            assert freq.shape == (3, 1 if design else 4096, 2)
            for k in (0,) if design else (0, 2048, 4095):
                s = [0, 8, 109.6843] + offsets[k, :3] - np.r_[p, 0]
                for i, x in enumerate((-32.5, 0, 32.5)):
                    v = [x, 0, 530] + offsets[k, 3:] - np.r_[p, 0]
                    q = s / np.linalg.norm(s) + v / np.linalg.norm(v)
                    expected = optics.basis(p) @ q[:2] / wave[k]
                    np.testing.assert_allclose(freq[i, k], expected, atol=1e-14)


@pytest.mark.parametrize('b,j', SITES)
def test_all_memberships(b, j):
    on = unpack(m.tile(g, b, j, 'aCb'))
    for n in range(4):
        for subset in combinations('aCb', n):
            mask = unpack(m.tile(g, b, j, ''.join(subset)))
            for i, e in enumerate('aCb'):
                np.testing.assert_array_equal(mask[i], on[i] if e in subset else on[i, :, ::-1])
            np.testing.assert_array_equal(mask[3], on[3])
    # Detect a reversed packing convention, wrong order, phase or control orientation.
    model = g.model(b)
    freq = m.frequencies(g.positions(b)[0][j], model, design=True)
    u, sag = optics.arc(g.radius(b), model)
    v = (np.arange(144) - 72)[:, None] * model.pitch
    phases = np.random.default_rng([123, g.turn(b), j]).random(4)
    for i, order in enumerate([0, 1, 2, 1]):
        ft, fr = freq[order, 0]
        bits = c.balanced(ft * u + fr * (v + sag) + phases[i])
        np.testing.assert_array_equal(on[i], bits if i < 3 else bits[:, ::-1])


def test_leak_and_lags(monkeypatch):
    b, j = SITES[4]
    p = g.positions(b)[0][j]
    old = []
    for lit in ('', 'aCb'):
        monkeypatch.setattr(c, 'layout', lambda x, y, lit=lit: ('aCb', lit))
        old.append(unpack(c.tile(g, b, j, p)))
    def changes(a):
        return (a[:, :, 1:] != a[:, :, :-1]).mean((1, 2))
    assert np.all(changes(old[0])[:3] - changes(old[1])[:3] > .25)
    off, on = [unpack(m.tile(g, b, j, lit)) for lit in ('', 'aCb')]
    for k in range(1, 537):
        def along(a, k=k):
            return (a[:, :, k:] != a[:, :, :-k]).sum(2)
        np.testing.assert_array_equal(along(off), along(on))
    for k in range(1, 144):
        def radial(a, k=k):
            return (a[:, k:] != a[:, :-k]).sum(2)
        np.testing.assert_array_equal(radial(off), radial(on))
    def diagonal(a):
        return (a[:, 1:, 1:] != a[:, :-1, :-1]).sum((1, 2))
    assert np.all(diagonal(off)[:3] != diagonal(on)[:3])


def test_centered_and_independent():
    b, j = SITES[4]
    model, p = g.model(b), g.positions(b)[0][j]
    freq = m.frequencies(p, model, centered=True, design=True)
    assert abs(freq[1, 0, 0]) < 1e-14
    blank, lit = [m.tile(g, b, j, s, centered=True) for s in ('', 'C')]
    np.testing.assert_array_equal(blank, lit)
    assert replay.power(blank, g.radius(b), model, freq[1])[0, 0] > .02
    # At zero radial frequency reversal conjugates each real row's transform.
    probes = np.array([[.05, 0], [.11, 0], [.16, 0]])
    a, z = [replay.power(m.tile(g, b, j, s), g.radius(b), model, probes)
            for s in ('', 'aCb')]
    np.testing.assert_allclose(a[:, 1], z[:, 1], rtol=1e-5)
    freq = m.frequencies(p, model)
    powers = replay.power(m.tile(g, b, j, 'b'), g.radius(b), model,
                          freq.reshape(-1, 2)).reshape(freq.shape)
    result = m.integrate(freq, powers)
    for i, e in enumerate('aCb'):
        assert result['independent'][e] == pytest.approx(powers[i, :, 1].mean())
        for sigma in (1, 3):
            eta = np.exp(-4 * np.pi**2 * sigma**2 * freq[i, :, 0]**2)
            expect = powers[i, :, 1] + eta * (powers[i, :, 0] - powers[i, :, 1])
            assert result[f'sigma{sigma}'][e] == pytest.approx(expect.mean(), abs=1e-15)
    assert result['flat']['b'] > 10 * result['flat']['C']
    assert result['independent']['b'] < result['independent']['C']


def test_reject(tmp_path):
    b, j = SITES[0]
    for bad in (replace(g, handedness=1), replace(g, seed=1), replace(g, samples=536)):
        with pytest.raises(ValueError):
            m.tile(bad, b, j)
    for i, k in ((-1, j), (b, -1), (g.count, j), (b, g.tiles(b)), (b, 0),
                 (b, j + g.tiles(b) // 4)):
        with pytest.raises(ValueError):
            m.tile(g, i, k)
    for state in ('aa', 'LR', 'ba', 'blank', 1):
        with pytest.raises(ValueError):
            m.tile(g, b, j, state)
    bad = tmp_path / 'bad.json'
    bad.write_text('{}')
    with pytest.raises(ValueError):
        m.load_grid(bad)


def test_gates():
    for mode, (floor, ratio) in m.GATES.items():
        matrix = {s: {e: floor / ratio for e in 'aCb'} for s in ('blank', *'aCb')}
        matrix['C']['C'] = floor
        assert m.contrast(matrix, 'C', mode)['passed']
        for s, e in [('blank', 'C'), ('a', 'C'), ('b', 'C'), ('C', 'a'), ('C', 'b')]:
            matrix[s][e] *= 1.01
            assert not m.contrast(matrix, 'C', mode)['passed']
            matrix[s][e] = floor / ratio
