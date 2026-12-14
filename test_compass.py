"""Independent geometry, scalar Fourier, packed data and negative controls."""

import math
from dataclasses import asdict

import numpy as np
import pytest

from hologram import bulk, master
from quartet import compass as c
from quartet import compass_replay as replay
from quartet import plate

G = plate.Grid(321953.09774963674, 4.291508925283614, 74.5)


def nearest(x, y):
    b = min(range(G.count), key=lambda i: abs(G.radius(i) - math.hypot(x, y)))
    ps = G.positions(b)[0]
    j = int(np.argmin(np.linalg.norm(ps - [x, y], axis=1)))
    return b, j, ps[j]


def test_article_and_signed_curved_scalar():
    m = G.model(81)
    ft, fr = c.carrier(np.array([40.9874, 0]), "C", m)
    assert ft == 0 and fr * 0.556 == pytest.approx(-0.42715, abs=0.00001)
    assert fr == pytest.approx(-0.7683, abs=0.0001)
    assert -1 / fr == pytest.approx(1.302, abs=0.001)
    # Known single-order fixture at the exact §10 radius (not a production tile).
    u, sag = c.optics.arc(40.9874, m)
    v = (np.arange(144) - 72)[:, None] * m.pitch
    grating = np.stack(
        [c.balanced(fr * (v + sag) + phase) for phase in (0.1, 0.2, 0.3, 0.4)]
    )
    green = replay.power(
        plate.pack(grating, -1), 40.9874, m, np.array([[0, fr], [0, fr + 0.1]])
    )[:, 0]
    assert green[0] == pytest.approx(1 / math.pi**2, abs=0.002)
    assert green[1] < green[0] / 50
    b, j, p = nearest(35, 15.4)
    assert c.layout(*p) == ("LR", "L")
    m = G.model(b)
    packed = c.tile(G, b, j, p)
    # Compute source + eye projections without the production basis/directions.
    r = math.hypot(*p)
    x, y = p / r
    q = -p / math.hypot(r, 109.6843)
    delta = np.array([-530 * math.tan(math.pi / 36), 0]) - p
    q += delta / math.hypot(*delta, 530)
    ft, fr = np.array([[-y, x], [x, y]]) @ q / 0.556
    assert ft > 0 > fr
    np.testing.assert_allclose(c.carrier(p, "L", m), [ft, fr])
    # Work directly in stored order. Clockwise means negative sag AND negative angle slope.
    angle = (268 - np.arange(537)) * math.tau / (537 * G.tiles(b))
    u = r * 1000 * np.sin(angle)
    v = (
        r * 1000 * (np.cos(angle) - 1)
        + (np.arange(144) - 72)[:, None] * G.v * G.T * 1000
    )
    bits = (
        np.unpackbits(packed, axis=1, count=537).reshape(4, 144, 537).astype(float)
        - 0.5
    )
    scalar = np.mean(
        [abs(np.mean(a * np.exp(-2j * np.pi * (ft * u + fr * v)))) ** 2 for a in bits]
    )
    peak, mirror, conjugate = replay.power(
        packed, r, m, np.array([[ft, fr], [-ft, fr], [-ft, -fr]])
    )[:, 0]
    assert scalar == pytest.approx(1 / math.pi**2, abs=0.001)
    assert peak == pytest.approx(scalar, abs=1e-6)
    assert mirror < peak / 1000 and conjugate == pytest.approx(peak)


def test_quadrants_axes_and_controls():
    for k in range(4):
        rotate = np.linalg.matrix_power(np.array([[0, -1], [1, 0]]), k)
        for x, y in [(35, 15.4), (41, -8), (36, -19), (35, 7), (45, 8)]:
            p = np.array([x, y])
            assert c.layout(*(rotate @ p)) == c.layout(*p)
            for e in c.EYES:
                np.testing.assert_allclose(
                    c.carrier(rotate @ p, e, G.model(80)),
                    c.carrier(p, e, G.model(80)),
                    atol=1e-14,
                )
        a = math.radians(41)
        assert (
            sum(
                c.layout(*(rotate @ (np.array([math.cos(a), math.sin(a)]) * r)))[0]
                == "index"
                for r in [34, 38, 42, 46]
            )
            == k + 1
        )
    for i, name in enumerate(c.COUPONS):
        a = math.radians(7 * i - 38.5)
        b, j, p = nearest(29.5 * math.cos(a), 29.5 * math.sin(a))
        assert c.layout(*p)[0] == name
        mask = np.unpackbits(c.tile(G, b, j, p), axis=1, count=537).reshape(4, 144, 537)
        if name in ("LOW", "HIGH"):
            assert np.all(mask == (name == "HIGH"))
        elif name.startswith(("T", "R")):
            axis = 2 if name.startswith("T") else 1
            period = int(name[1:])
            assert not np.any(np.diff(mask, axis=3 - axis))
            assert np.array_equal(
                np.take(mask, range(period), axis),
                np.take(mask, range(period, 2 * period), axis),
            )
            assert np.all(np.take(mask, range(period), axis).mean(axis) == 0.5)
        else:
            assert np.all(mask.mean((1, 2)) == 0.5)
    for e, edges in c.EDGES.items():
        assert len(edges) == 12
        assert np.all(np.abs(edges) < [5.5 - 0.22, 5 - 0.22])
    shifts = (np.array(c.EDGES["b"]) - np.array(c.EDGES["a"])).reshape(-1, 2)
    assert (
        shifts[:, 0].min() > 1
        and np.ptp(shifts[:, 0]) > 1
        and np.all(shifts[:, 1] == 0)
    )


@pytest.mark.parametrize(
    "panel,eye,target",
    [
        ("LR", "L", (35, 15.4)),
        ("LR", "R", (38.4, 21.4)),
        ("UD", "U", (43.4, -3.8)),
        ("UD", "D", (43.4, -6.2)),
    ],
)
def test_packed_spectral_discrimination(panel, eye, target):
    b, j, p = nearest(*target)
    assert c.layout(*p) == (panel, eye)
    packed = c.tile(G, b, j, p)
    row = replay.replay(G, {"xy": p, "band": b, "panel": panel}, packed)
    assert row["duty"] == 0.5
    for name in ("flat", "weighted", "green"):
        values = row[name]
        assert values[eye] > 100 * max(values[e] for e in "LRUDC" if e != eye)
    assert row["flat"][eye] > 1e-4
    assert row["independent"][eye] < row["flat"][eye] / 5


def test_dimensions_subset_resume_seam(tmp_path):
    assert G.start == 6300 and G.count == 163 and G.sectors == 12200000
    assert sum(map(G.tiles, range(G.count))) == 209962
    b = 81
    c.generate(G, tmp_path, b, 1)
    data = bulk.Plate(tmp_path)
    assert data.params == dict(
        version=1, **asdict(G), first_turn=G.turn(b), bands=1, rows=data.params["rows"]
    )
    assert data.arc(G.turn(G.count)) < G.sectors // 32 * bulk.UNIT
    assert (
        G.T * (G.u + G.v * G.start) <= 26.52
        and G.T * (G.u + G.v * G.turn(G.count)) >= 55.78
    )
    assert master.parameters(data, {}, 0, 1, 1)["scope"] == "partial demo"
    raw = data.load(0)
    # Probe actual labels either side of a turn boundary, not a wrapped preview.
    n = G.turn(b) + 8
    rub = int(data.arc(n) // bulk.UNIT)
    offset = float(data.arc(n) - rub * bulk.UNIT)
    expected = [raw[-1, 7, -1] >> 7, raw[0, 8, 0] >> 7]
    assert expected == [0, 1]
    assert np.array_equal(
        data.labels(rub, np.array([offset - 2, offset + 2])), expected
    )
    assert data.line(G.turn(b) - 1) is None and data.line(G.turn(b + 1)) is None
    seen = set()
    for j, p in enumerate(G.positions(b)[0]):
        name, _ = c.layout(*p)
        if name in ("LR", "UD", "aCb"):
            seen.add(name)
            assert np.all(
                np.unpackbits(raw[j], axis=1, count=537).reshape(4, -1).mean(1) == 0.5
            )
        if j in (0, G.tiles(b) - 1) or j % 89 == 0:
            np.testing.assert_array_equal(raw[j], c.tile(G, b, j, p))
    assert seen == {"LR", "UD", "aCb"}
    c.generate(G, tmp_path, b, 1)
    assert data.hash == bulk.Plate(tmp_path).hash
    with (tmp_path / "band-0000.npy").open("ab") as f:
        f.write(b"x")
    with pytest.raises(ValueError, match="Corrupt receipt"):
        c.generate(G, tmp_path, b, 1)
