"""Offline geometry, source registration, carrier and Plate v1 checks."""
import json
import math
from dataclasses import replace

import numpy as np
import pytest
from PIL import Image

from hologram import bulk, optics, postdc_channel as pc
from quartet import plate, silver04 as s

G = plate.Grid(321953.09774963674, 4.291508925283614, 74.5)
B = 90


@pytest.fixture(scope='module')
def portrait():
    return s.Portrait()


def north(grid):
    return int(grid.positions(B)[0][:, 1].argmax())


def test_registered_views(portrait):
    p = portrait
    # Lightdesk source: 450 x 434 nonzero-alpha box, left catchlight and pupil.
    assert p.art.shape == (512, 512)
    assert (p.cx, p.cy, p.scale) == (242.5, 260.5, 28/434)
    y = 41 + (260.5 - 228)*28/434
    x = (np.array([194, 200]) - 242.5)*28/434
    assert p.sample(x, y)[0, 1] > .95
    assert p.sample(x, y)[1, 1] < .35
    assert p.sample(0., 41.).shape == (3,)
    strip = p.sample(np.linspace(-18, 18, 721), np.linspace(56, 26, 601)[:, None])
    assert strip.shape == (601, 721, 3) and 0 <= strip.min() < strip.max() <= 1
    assert not strip[:, [0, -1]].any() and not strip[[0, -1]].any()
    assert not p.sample([-15.9, 15.9, 0, 0], [41, 41, 55.1, 26.9]).any()
    # Project a source landmark with its actual depth, not the implementation's LUT.
    depth = np.asarray(Image.open(s.MAPS / 'depth.png'))
    d = 14 - 12*(float(depth[228, 194])-37)/(244-37)
    shifted = x[0] + d*np.array([-32, 0, 32])/(530+d)
    assert np.all(np.diag(p.sample(shifted, y)) > .95)
    centroid = np.linspace(-18, 18, 721) @ strip.sum(0) / strip.sum((0, 1))
    assert np.all(np.diff(centroid) > .15)
    with pytest.raises(ValueError):
        p.sample(float('nan'), 0)


@pytest.mark.parametrize('hand', [-1, 1])
def test_centers_split_pack_and_duty(hand, portrait):
    grid = replace(G, handedness=hand)
    j = north(grid)
    for k in (0, j, grid.tiles(B)-1):
        points = s.centers(grid, B, k)
        assert points.shape == (2, 2, 2)
        for row in range(2):
            for col, (start, stop) in enumerate(((0, 268), (268, 537))):
                r = grid.T*(grid.u + grid.v*(grid.turn(B) + 144 + 288*row))
                a = math.tau*(hand*(k+.5) + ((start+stop)/2-268.5)/537)/grid.tiles(B)
                np.testing.assert_allclose(points[row, col], r*np.array([math.cos(a), math.sin(a)]), atol=1e-12)
    packed = s.tile(grid, B, j, portrait)
    assert packed.dtype == np.uint8 and packed.shape == (576, 68) and not (packed[:, -1] & 127).any()
    raw = np.unpackbits(packed, axis=1, count=537)[:, ::hand].reshape(2, 3, 96, 537)
    for part in (raw[..., :268], raw[..., 268:]):
        assert (part.sum((2, 3)) == 48*part.shape[-1]).all()
    pts = s.centers(grid, B, j)
    n = s.levels(grid, B, j, portrait)
    assert n.shape == (2, 2, 3) and n.dtype.kind in 'iu'
    assert np.all(n % 2 == 0) and np.any((n > 0) & (n < 96))
    np.testing.assert_array_equal(n, 2*np.rint(48*portrait.sample(pts[..., 0], pts[..., 1])))
    with pytest.raises(ValueError):
        s.centers(grid, B, grid.tiles(B))


def test_carrier_and_centered_active_rows():
    point = np.array([0., 41.])
    m = G.model(B)
    ftfr = optics.directions(point, np.array([[-32, 0, 530], [0, 0, 530], [32, 0, 530]]),
                             m, np.zeros((1, 6)))[:, 0] / .556
    assert ftfr[0, 0] > .1 and ftfr[1, 0] == 0 and ftfr[2, 0] < -.1
    u, sag = optics.arc(41, replace(m, samples=269))
    v = (np.arange(96)-47.5)[:, None]*m.pitch
    for n in (0, 2, 48, 94, 96):
        cells = s._cell(point, 269, [n]*3, m, np.random.default_rng(123)).reshape(3, 96, 269)
        assert (cells.sum((1, 2)) == 48*269).all()
        for i, (ft, fr) in enumerate(ftfr):
            # Radial Nyquist flanks alternate; coherent magnitude grows with area.
            flank = (96-n)//2
            if flank >= 2:
                assert (cells[i, :flank-1] != cells[i, 1:flank]).mean() > .97
                assert (cells[i, -flank:-1] != cells[i, -flank+1:]).mean() > .97
            amplitude = abs((cells[i]*np.exp(-2j*np.pi*(ft*u + fr*(v+sag)))).mean())
            assert amplitude == pytest.approx(n/96/math.pi, abs=.022)
            if i != 1 and n == 96:
                assert abs((cells[i]*np.exp(-2j*np.pi*ftfr[1, 1]*(v+sag))).mean()) < .015


def test_frame_and_field(tmp_path, portrait):
    assert s._field(17, 26) and s._field(-17, 55.9)
    assert not any(s._field(x, y) for x, y in [(17.001, 41), (0, 25.999), (0, 55.901)])
    pts = G.positions(B)[0]
    blank = int(np.linalg.norm(pts - [16, 39.5], axis=1).argmin())
    assert not s.levels(G, B, blank, portrait).any()
    detuned = s.tile(G, B, blank, portrait)
    assert np.unpackbits(detuned).sum() == 576*537//2
    assert not s.tile(G, B, 0, portrait).any()
    image = Image.new('L', (4800, 4800))
    for j in (blank, 0, north(G)):
        for col in (0, 1):
            x, y = s.centers(G, B, j)[1, col]
            image.putpixel((int(2400+40*x), int(2400-40*y)), 128-col)
    path = tmp_path/'frame.png'
    image.save(path)
    frame = s.load_frame(path)
    for j in (blank, 0, north(G)):
        actual = np.unpackbits(s.tile(G, B, j, portrait, frame), axis=1, count=537)[:, ::-1]
        expected = np.unpackbits(s.tile(G, B, j, portrait), axis=1, count=537)[:, ::-1]
        if j != north(G):
            expected[288:, :268] = 1
        np.testing.assert_array_equal(actual, expected)
    # Blank cells preceding live ones must not perturb the latter's RNG stream.
    b, j = 81, 1011  # Silhouette boundary visible only to the right eye.
    counts = s.levels(G, b, j, portrait)
    live = counts.any(axis=2)
    assert not live.flat[0] and live.any() and not counts[..., :2].any()
    frame.fill(True)
    plain = np.unpackbits(s.tile(G, b, j, portrait), axis=1, count=537)[:, ::-1]
    marked = np.unpackbits(s.tile(G, b, j, portrait, frame), axis=1, count=537)[:, ::-1]
    static = np.repeat(np.repeat(~live, 288, axis=0), [268, 269], axis=1)
    np.testing.assert_array_equal(marked, plain | static)
    Image.new('RGB', (4800, 4800)).save(path)
    with pytest.raises(ValueError):
        s.load_frame(path)


def fit_file(tmp_path):
    path = tmp_path/'fit.json'
    path.write_text(json.dumps({'fit': dict(u=G.u, v=G.v, bit_nm_assumed=G.bit_nm)}))
    return path


def test_real_partial_and_resume(tmp_path):
    fit = fit_file(tmp_path)
    out = tmp_path/'plate'
    frame = tmp_path/'frame.png'
    Image.new('L', (4800, 4800)).save(frame)
    checked = s.build_plate(fit, out, (B, 1), frame)
    assert checked.hash == s.build_plate(fit, tmp_path/'repeat', (B, 1), frame, jobs=2).hash
    assert checked.params['first_turn'] == G.turn(B)
    # Choose the RUB containing the north tile, not an all-LOW arc.
    rub = int(checked.arc(G.turn(B)+288.75)/bulk.UNIT)
    info = pc.codebook_info()
    assert pc.parameters(checked, info, rub, 1, 1)['scope'] == 'partial demo'
    writer = pc.Writer(checked, info)
    target = writer.target(rub)
    assert target.shape == (248, 304) and not np.array_equal(target, writer.target(0))
    np.testing.assert_array_equal(target, pc.independent_request(checked, rub, pc.HIGH_BITS, pc.LOW_BITS))
    (out/'plate.json').unlink()
    assert s.build_plate(fit, out, (B, 1), frame).hash == checked.hash
    with pytest.raises(ValueError, match='Design'):
        s.build_plate(fit, out, (B, 1))
    with pytest.raises(ValueError, match='Design'):
        s.build_plate(fit, out, (B+1, 1), frame)
    extra = out/'band-0001.npy'
    extra.write_bytes(b'untouched')
    with pytest.raises(ValueError, match='Unknown'):
        s.build_plate(fit, out, (B, 1), frame)
    assert extra.read_bytes() == b'untouched'
    extra.unlink()
    receipt = out/'progress.json'
    original = receipt.read_bytes()
    for bad in ('{}', '[]', '[{"band":false}]', original.decode().replace('sha256', 'hash')):
        receipt.write_text(bad)
        with pytest.raises(ValueError):
            s.build_plate(fit, out, (B, 1), frame)
    receipt.write_bytes(original)
    (out/'band-0000.npy').write_bytes(b'broken')
    with pytest.raises(ValueError, match='Corrupt'):
        s.build_plate(fit, out, (B, 1), frame)


def test_reject_input(tmp_path):
    path = fit_file(tmp_path)
    out = tmp_path/'out'
    for scope in [(-1, 1), (163, 1), (0, 0), (162, 2)]:
        with pytest.raises(ValueError):
            s.build_plate(path, out, scope)
    path.write_text(path.read_text().replace('74.5', 'NaN'))
    with pytest.raises(ValueError, match='spiral'):
        s.build_plate(path, out, (B, 1))
    assert not out.exists()
    (tmp_path/'color.png').write_bytes(b'changed')
    with pytest.raises(ValueError, match='color'):
        s.Portrait(tmp_path)
