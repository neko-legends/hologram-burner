"""Synthetic complete bands, including a reproducible CLI throughput fixture."""
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import brentq

from hologram import bulk

U, V = 321953.0838151066, 4.291509090677204
HIGH, LOW = '1010011', '00101'


def fixture(root, first=0, bands=2, tracks=1, hand=-1):
    root.mkdir()
    p = dict(version=1, u=U, v=V, bit_nm=74.5, first_turn=first, bands=bands,
             tracks=tracks, samples=537, handedness=hand, seed=7, sectors=12200000, rows=[])
    for i in range(bands):
        radius = U + V * (first + (i + .5) * tracks)
        tiles = round(math.tau * radius / (537 * 5))
        mask = np.empty((tiles, tracks, 68), np.uint8)
        for t in range(tracks):
            # Asymmetric angular code in signed mathematical coordinates.
            phase = np.arange(tiles * 537)
            x = phase if hand == 1 else tiles * 537 - 1 - phase
            label = ((x % 17 < 6) ^ (x // 537 % 3 == 0) ^ ((i * tracks + t) % 2 == 1))
            mask[:, t] = np.packbits(label.reshape(tiles, 537), axis=1)
        path = root / f'band-{i:04d}.npy'
        np.save(path, mask)
        p['rows'].append(dict(band=i, tiles=tiles, sha256=bulk.digest(path)))
    (root / 'plate.json').write_text(json.dumps(p))
    return p


def exact(q):
    return quad(lambda z: math.hypot(math.tau * (U + V*z), V), 0, q)[0]


def scalar(s, p):
    q = brentq(lambda z: exact(z) - s, 0, 200000, xtol=1e-15)
    turn = math.floor(q)
    i, t = divmod(turn - p['first_turn'], p['tracks'])
    if not 0 <= i < p['bands']:
        return 0
    tiles = p['rows'][i]['tiles']
    j = math.floor((q - turn) * tiles)
    sample = math.floor(((q - turn) * tiles - j) * 537)
    x = j * 537 + sample
    if p['handedness'] < 0:
        x = tiles * 537 - 1 - x
    return int((x % 17 < 6) ^ (x // 537 % 3 == 0) ^ ((i*p['tracks'] + t) % 2 == 1))


def readback(user, mask, rub, p):
    # Invert from user address instead of using the mapper's source permutation.
    rng = np.random.default_rng(114)
    for pos in [0, 2047, 2048, 65535, *rng.integers(65536, size=80).tolist()]:
        sector, k = divmod(pos, 2048)
        col, row = divmod(sector*2052 + k, 216)
        f = 2*row + col % 2
        j = (col // 2 - 3*row) % 152
        slot = j + j // 38
        for bit in range(8):
            b = slot * 8 + bit
            dc = sum(x <= b for x in range(25, 1240, 45))
            s = rub*962136 + 2760 + 1932*f + 30 + 1.5*(b + dc + .5)
            pattern = HIGH if scalar(s, p) else LOW
            assert ((user[pos] ^ int(mask[sector, k])) >> (7-bit)) & 1 == int(pattern[b % len(pattern)])


@pytest.mark.parametrize('hand', [-1, 1])
def test_inverse(tmp_path, hand):
    root = tmp_path / 'plate'
    p = fixture(root, hand=hand)
    plate = bulk.Plate(root)
    mapper = bulk.Mapper(plate, HIGH, LOW)
    for rub in [0, 1, 2, 4, 381249]:
        mask = np.tile(bulk.stream(rub), (32, 1))
        readback(mapper.payload(rub), mask, rub, p)
    for q in [0, 1 / p['rows'][0]['tiles'], 1, 2, 8000, 100000]:
        assert abs(plate.arc(q) - exact(q)) < .0002
        s = exact(q)
        rub = int(s // 962136)
        points = np.array([s - .01, s + .01] if q else [0, .01])
        assert plate.labels(rub, points - rub*962136).tolist() == [scalar(x, p) for x in points]
    assert plate.turn(plate.arc(1)) == 1
    assert plate.turn(plate.arc(1) - .01) == 0


def test_coverage():
    dest, b, offsets = bulk.layout()
    assert np.array_equal(np.sort(dest), np.arange(65536))
    assert np.all(np.diff(offsets) > 0)
    assert not np.isin(b // 8, [38, 77, 116]).any()
    assert offsets[0] == 2790.75 and offsets[-1] < 2760 + 432 * 1932
    assert bulk.stream(381249)[:8].tobytes().hex() == '41e7b6724dd92a02'


def cli(monkeypatch, plate, out, chunk='2'):
    monkeypatch.setattr(sys, 'argv', ['bulk', str(plate), str(out), '--first', '1', '--count', '3',
                                     '--chunk', chunk, '--high-bits', HIGH, '--low-bits', LOW])
    bulk.main()


def test_chunks(tmp_path, monkeypatch, capsys):
    root, out = tmp_path / 'plate', tmp_path / 'out'
    fixture(root)
    cli(monkeypatch, root, out)
    capsys.readouterr()
    cli(monkeypatch, root, out)
    records = [json.loads(s) for s in capsys.readouterr().out.splitlines()][:-1]
    assert [(r['rub'], r['units'], r['psn'], r['resumed']) for r in records] == [
        (1, 2, 1048608, True), (3, 1, 1048672, True)]
    paths = sorted(out.glob('rub-*/user.bin'))
    actual = b''.join(path.read_bytes() for path in paths)
    cli(monkeypatch, root, tmp_path / 'other', '3')
    assert actual == (tmp_path / 'other/rub-00000001/user.bin').read_bytes()
    with pytest.raises(ValueError, match='parameters'):
        cli(monkeypatch, root, out, '1')
    paths[0].write_bytes(bytes(131072))
    with pytest.raises(ValueError, match='corrupt'):
        cli(monkeypatch, root, out)


@pytest.mark.parametrize('fault', ['missing', 'hash', 'tail', 'dtype', 'order', 'shape', 'link', 'fifo'])
def test_rejection(tmp_path, fault):
    root = tmp_path / 'plate'
    p = fixture(root)
    path = root / 'band-0001.npy'
    a = np.load(path)
    path.unlink()
    if fault == 'link':
        path.symlink_to(root / 'band-0000.npy')
    elif fault == 'fifo':
        bulk.os.mkfifo(path)
    elif fault != 'missing':
        if fault in ('tail', 'hash'):
            a[0, 0, -1] |= 1
        elif fault == 'dtype':
            a = a.astype(np.int16)
        elif fault == 'order':
            a = np.asfortranarray(a)
        else:
            a = a[:-1]
        np.save(path, a)
        if fault != 'hash':
            p['rows'][1]['sha256'] = sha256(path.read_bytes()).hexdigest()
            (root / 'plate.json').write_text(json.dumps(p))
    with pytest.raises((ValueError, FileNotFoundError)):
        bulk.Plate(root)


def test_paths_and_bounds(tmp_path):
    root = tmp_path / 'plate'
    fixture(root)
    plate = bulk.Plate(root)
    for path in ['/dev/not-a-file', '/proc/self/fd', '/sys', root / '..']:
        with pytest.raises(ValueError):
            bulk.directory(path)
    for invalid in ['', 'X', '0' * 33]:
        with pytest.raises(ValueError):
            bulk.Mapper(plate, invalid, '1')
    mapper = bulk.Mapper(plate, '1' * 32, '1')
    assert mapper.payload(0) == (bulk.stream(0)[:2048] ^ 255).tobytes() * 32
    for rub in (-1, 381250):
        with pytest.raises(ValueError):
            mapper.payload(rub)


if __name__ == '__main__':
    fixture(Path(sys.argv[1]), first=40000, bands=1, tracks=576)
    print('first whole RUB', math.ceil(exact(40000) / 962136),
          'exclusive end', math.floor(exact(40576) / 962136))
