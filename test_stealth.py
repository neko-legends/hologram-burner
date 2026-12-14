"""Independent sites, direct complex sums and negative controls for switch A/B."""

import numpy as np
import pytest

from hologram import optics
from quartet import compass as c
from quartet import compass_replay as old
from quartet import plate
from quartet import stealth as s
from quartet import stealth_replay as sr

GRID = plate.Grid(321953.09774963674, 4.291508925283614, 74.5)


def nearest(x, y):
    b = min(range(GRID.count), key=lambda i: abs(GRID.radius(i) - np.hypot(x, y)))
    points = GRID.positions(b)[0]
    j = np.argmin(np.linalg.norm(points - (x, y), axis=1))
    return GRID, b, j, points[j]


@pytest.mark.parametrize(
    "xy",
    [
        (34, 15.4),
        (36, 15.4),
        (36, 22.6),
        (41, -5),
        (42.2, -2.6),
        (42.2, -7.4),
        (36, -19),
        (37.5, 7),
        (45, 7),
        (40, 1),
        (29.5, 1.8),
        (29, 5.4),
    ],
)
def test_passthrough(xy):
    args = nearest(*xy)
    panel, lit = c.layout(*args[-1])
    assert panel not in s.PANELS or lit
    actual = c.tile(*args)
    for variant in s.BLANKS:
        np.testing.assert_array_equal(s.tile(*args, variant), actual)
    if panel in s.PANELS:
        np.testing.assert_array_equal(s.switch(*args, panel, lit), actual)


@pytest.mark.parametrize(
    "xy",
    [
        (32, 17),
        (40, 21),
        (37, -4),
        (45, -7),
        (-21, 40),
        (43.4, -2.6),
        (43.4, -7.4),
        (40, 0),
    ],
)
def test_paired_blanks(xy):
    args = nearest(*xy)
    panel, lit = c.layout(*args[-1])
    assert panel in s.PANELS and not lit
    noise = c.tile(*args)
    np.testing.assert_array_equal(noise, s.switch(*args, panel, "noise"))
    for variant in ("shift", "flip"):
        packed = s.tile(*args, variant)
        np.testing.assert_array_equal(packed, s.tile(*args, variant))
        bits = np.unpackbits(packed, axis=1)
        assert not bits[:, 537:].any()
        assert np.all(bits.reshape(4, -1).sum(1) == 38664)
        features = s.texture(packed)
        for eye in panel:
            stroke = s.texture(s.switch(*args, panel, eye))
            assert abs(stroke["t1"] - s.texture(noise)["t1"]) > 0.25
            assert abs(stroke["t1"] - features["t1"]) < 0.01
            assert abs(stroke["r1"] - features["r1"]) < 0.13
            if variant == "shift":
                for k, limit in sr.LIMITS.items():
                    assert abs(stroke[k] - features[k]) <= limit
    packed[0, -1] |= 1
    with pytest.raises(ValueError, match="packing"):
        s.texture(packed)
    with pytest.raises(ValueError, match="unbalanced"):
        s.texture(np.zeros_like(packed))


@pytest.mark.parametrize("xy", [(33, 20), (40, 16), (44.5, -8), (37, -2)])
def test_holdout_replay(xy):
    grid, b, j, p = nearest(*xy)
    panel, lit = c.layout(*p)
    assert panel in s.PANELS and not lit
    m = grid.model(b)
    offsets, wave = old.rays(m)
    eyes = np.array([[x, y, c.D] for x, y in c.EYES.values()])
    freq = optics.directions(p, eyes, m, offsets) / wave[None, :, None]
    states = {}
    blank = s.tile(grid, b, j, p)
    for state in ("shift", *panel):
        mask = s.switch(grid, b, j, p, panel, state)
        for k, limit in sr.LIMITS.items():
            assert abs(s.texture(mask)[k] - s.texture(blank)[k]) <= limit
        power = old.power(mask, grid.radius(b), m, freq.reshape(-1, 2))
        states[state] = sr.integrate(freq, power.reshape(freq.shape))
    for scores in sr.contrast(states, panel, "shift").values():
        assert scores["flat"]["passed"] and scores["sigma1"]["passed"]


def test_per_ray_mixture_and_clockwise_sum():
    grid, b, j, p = nearest(37, -4)
    m = grid.model(b)
    packed = s.tile(grid, b, j, p)
    a = np.unpackbits(packed, axis=1)[:, 536::-1].reshape(4, 144, 537) - 0.5
    u, sag = optics.arc(grid.radius(b), m)
    v = (np.arange(144)[:, None] - 72) * m.pitch + sag
    freq = np.array([[0, -0.5], [0.15, -0.51], [-0.15, 0.51]])
    direct = []
    for ft, fr in freq:
        rows = (a * np.exp(-2j * np.pi * (ft * u + fr * v))).sum(2) / (144 * 537)
        direct.append(
            [np.mean(abs(rows.sum(1)) ** 2), np.mean((abs(rows) ** 2).sum(1))]
        )
    power = old.power(packed, grid.radius(b), m, freq)
    np.testing.assert_allclose(power, direct, rtol=1e-4, atol=1e-11)
    result = sr.integrate(np.tile(freq, (7, 1, 1)), np.tile(power, (7, 1, 1)))
    for eye in c.EYES:
        assert result["flat"][eye] == pytest.approx(power[:, 0].mean())
        assert result["independent"][eye] == pytest.approx(power[:, 1].mean())
        for sigma in (1, 3):
            eta = np.exp(-((2 * np.pi * sigma * 0.15) ** 2))
            want = (
                power[0, 0] + eta * power[1:, 0].sum() + (1 - eta) * power[1:, 1].sum()
            ) / 3
            assert result[f"sigma{sigma}"][eye] == pytest.approx(want)


def test_signal_gate_rejects_deletion_and_unswitched():
    for level in (0.0, 0.001):
        data = {
            s: {m: {e: level for e in "LR"} for m in sr.MODES}
            for s in ("shift", "L", "R")
        }
        for scores in sr.contrast(data, "LR", "shift").values():
            assert not scores["flat"]["passed"] and not scores["sigma1"]["passed"]
    for eye in "LR":
        for m in sr.MODES:
            data[eye][m][eye] = 0.012
    for scores in sr.contrast(data, "LR", "shift").values():
        assert scores["flat"]["passed"] and scores["sigma1"]["passed"]
