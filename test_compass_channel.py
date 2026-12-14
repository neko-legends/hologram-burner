"""Offline Compass fixtures. The pinned external experiments are in docs/compass-channel.md."""
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from hologram import bulk, compass_channel as c, compass_train as train, compass_verify as v
from hologram import master, master_verify, parity, spectrum


def fixture(tmp_path):
    root = tmp_path/'plate'
    root.mkdir()
    p = dict(version=1, first_turn=0, tracks=576, samples=537, handedness=-1, seed=1,
             sectors=12200000, bands=1, u=32000, v=4, bit_nm=74.5)
    tiles = round(math.tau*(32000+4*288)/(537*5))
    file = root/'band-0000.npy'
    a = np.random.default_rng(1).integers(256, size=(tiles, 576, 68), dtype=np.uint8)
    a[:, :, -1] &= 128
    np.save(file, a)
    p['rows'] = [dict(band=0, tiles=tiles, sha256=bulk.digest(file))]
    (root/'plate.json').write_bytes(master.canonical(p))
    return bulk.Plate(root)


def test_boundary_and_source(tmp_path):
    plate = fixture(tmp_path)
    cuts = [float(plate.arc(i/8)) for i in (1, 3, 5, 7, 9)]
    offsets = np.ravel([[s-.01, s, s+.01] for s in cuts])
    actual = np.empty(len(offsets), int)
    for q, a, b in c.segments(plate, 0, offsets):
        actual[a:b] = q
    assert actual.tolist() == [0, 0, 3, 3, 3, 2, 2, 2, 1, 1, 1, 0, 0, 0, 3]
    # Quadrature and primitive can differ at floating-point equality.
    keep = np.arange(len(offsets)) % 3 != 1
    assert np.array_equal(v.quadrants(plate.params, 0, offsets[keep]), actual[keep])
    writer = c.Writer(plate, dict(pairs=c.PAIRS))
    edges = list(c.segments(plate, 0, writer.centers))
    assert len(edges) > 16 and any(a % 8 for _, a, _ in edges)
    for rub in (0, 23, 125):
        expected = v.request(plate, rub, c.PAIRS)
        assert np.array_equal(writer.target(rub), expected)
        wrong = v.request(plate, rub, c.PAIRS[::-1])
        assert parity.encode(expected, bulk.stream(rub)) != parity.encode(wrong, bulk.stream(rub))
    with pytest.raises(ValueError, match='codebook'):
        c.Writer(plate, dict(pairs=c.PAIRS[::-1]))


def test_inputs(tmp_path):
    fake = tmp_path/'fake'
    fake.write_bytes(master.canonical(dict(pairs=c.PAIRS, indexing=master.INDEX,
                                          probe_sha256=train.PROBE, passed=[dict(levels=False)]*4)))
    with pytest.raises(ValueError, match='measurement'):
        c.measurement(fake)
    with pytest.raises(ValueError, match='Probe'):
        train.pin(fake)
    plate = fixture(tmp_path)
    info = dict(pairs=c.PAIRS)
    path = plate.root/'plate.json'
    raw = path.read_bytes()
    path.write_bytes(b'{"u":0,'+raw[1:])
    with pytest.raises(ValueError, match='Ambiguous'):
        c.parameters(bulk.Plate(plate.root), info, 0, 1, 1)
    path.write_bytes(master.canonical(dict(plate.params, handedness=1)))
    with pytest.raises(ValueError, match='clockwise'):
        c.parameters(bulk.Plate(plate.root), info, 0, 1, 1)


def test_parts_and_image(tmp_path):
    plate = fixture(tmp_path)
    run = c.parameters(plate, dict(pairs=c.PAIRS), 2, 5, 2)
    out = tmp_path/'demo'
    first = c.build(plate, run, out, 2)
    path, digest = master_verify.inspect_image(out, run)
    assert digest == first['sha256'] and path.stat().st_size == 5*65536
    with pytest.raises(ValueError, match='Output exists'):
        c.build(plate, run, out, 1)
    with pytest.raises(ValueError, match='Unexpected inputs'):
        master_verify.inspect_image(out, dict(run, patterns=dict(pairs=c.PAIRS[::-1])))
    out.rename(tmp_path/'saved')
    parts = tmp_path/'demo.parts'
    (parts/'rub-00000004').rename(tmp_path/'missing')
    with pytest.raises(ValueError, match='Different run'):
        c.build(plate, dict(run, patterns=dict(pairs=c.PAIRS[::-1])), out, 1)
    resumed = c.build(plate, run, out, 1)
    assert resumed['resumed'] == 2 and resumed['sha256'] == digest
    assert (out/'manifest.json').read_bytes() == (tmp_path/'saved/manifest.json').read_bytes()
    with (out/'user.bin').open('r+b') as f:
        byte = f.read(1)
        f.seek(0)
        f.write(bytes([byte[0]^1]))
    with pytest.raises(ValueError, match='checksum'):
        master_verify.inspect_image(out, run)
    out.rename(tmp_path/'bad')
    meta = parts/'rub-00000002/meta.json'
    meta.write_bytes(master.canonical(dict(json.loads(meta.read_bytes()), run='0'*64)))
    with pytest.raises(ValueError, match='checksum'):
        c.build(plate, run, out, 1)
    assert not out.exists()


def test_locations_and_tones(tmp_path):
    plate = fixture(tmp_path)
    run = c.parameters(plate, dict(pairs=c.PAIRS), 0, 127, 10)
    selected, seams, patches = v.locations(plate.params, run, SimpleNamespace(random=3, sample=[33], seed=123))
    assert {0, 33, 126} <= set(selected) and len(seams) == 2
    assert set(patches) <= set(selected)
    assert {q for group in patches.values() for q, _, _ in group} == set(range(4))
    for period in train.PERIODS:
        x = np.arange(1932*64)+432*1932
        wave = (x % period < period/2).astype(np.uint8)
        stats = train.tone(np.stack((wave, 1-wave)), period, 432*1932)
        assert .636 < stats['edges']['signed'] < .637
        assert -.637 < stats['levels']['signed'] < -.636
    assert set(train.pool()).isdisjoint(train.ORIGINAL)
    assert len(train.pool()) == 54
    assert all(s in spectrum.candidates() for pair in c.PAIRS for s in pair)


def test_physical_projection():
    u = np.arange(-1320, 1321)*.0745
    rows = []
    for j in range(32):
        r = 41000+.3197*j
        vpos = r*np.cos(u/r)
        upos = r*np.sin(u/r)
        mask = np.cos(2*np.pi*(-.768*vpos+.12*upos)) > 0
        rows.append((upos, vpos, np.stack([mask]*5)))
    scores = v.carriers(rows)['cycles_per_um']
    assert scores[1]['amplitude']['mask'] > .31
    assert max(scores[i]['amplitude']['mask'] for i in (0, 2, 3)) < .01
