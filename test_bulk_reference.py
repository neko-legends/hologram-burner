"""Explicit opt-in integration check with the separately built GPL probe."""
import json
import math
from hashlib import shake_256
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from hologram import bulk, channel, recording
from test_bulk import U, V, HIGH, LOW, fixture, readback


def inspect(command, user, rub, p):
    psn = 1048576 + 32*rub
    raw = subprocess.check_output([*command, str(psn), '0', '51', '431', '495'], input=user)
    result = json.loads(raw)
    assert (result['psn'], result['size']) == (psn, 962136)
    ecc, bis, mask, ldc, frames = [recording.unpack(result[k]) for k in ('ecc', 'bis', 'mask', 'ldc', 'frames')]
    ecc = ecc.reshape(496, 155)
    assert recording.verify_ecc(user, mask, ldc, bis.reshape(496, 3), ecc) == frames.tobytes()
    assert np.array_equal(mask.reshape(32, 2052), np.tile(bulk.stream(rub), (32, 1)))
    for strip in result['strips']:
        i = strip['i']
        assert strip['offset'] == 2760 + 1932*i
        assert np.array_equal(channel.insert_dc(np.unpackbits(ecc[i]), recording.unpack(strip['dc'])),
                              recording.unpack(strip['data']))
    # Compute the expected source directly from signed angular coordinates,
    # without reading the packed mask or using the mapper's inverse arc.
    b = np.arange(1240)
    f = np.arange(432)[:, None]
    s = rub*962136 + 2760 + 1932*f + 30 + 1.5*(np.searchsorted(channel.DC - np.arange(28), b, 'right') + b + .5)
    g = V/math.tau
    r = np.sqrt(U*U + 2*g*s)
    # Integral of r + g²/(2r); omitted terms O(g^4/r^4) relative.
    q = (2*s/(math.tau*(r+U))) - g*np.log(r/U)/(2*math.tau*r)
    turn = np.floor(q).astype(int)
    track = turn - p['first_turn']
    label = np.zeros_like(s, bool)
    for row in p['rows']:
        valid = track // p['tracks'] == row['band']
        size = row['tiles'] * 537
        x = np.floor((q[valid] - turn[valid]) * size).astype(int)
        if p['handedness'] < 0:
            x = size - 1 - x
        label[valid] = (x % 17 < 6) ^ (x // 537 % 3 == 0) ^ (track[valid] % 2 == 1)
    target = np.where(label, np.array(list(HIGH), int)[b % len(HIGH)], np.array(list(LOW), int)[b % len(LOW)])
    # User → frame, excluding reserved data by construction.
    pos = np.arange(65536)
    col, row = divmod(pos + (pos // 2048)*4, 216)
    j = (col//2 - 3*row) % 152
    frames = 2*row + col%2
    slots = j + j//38
    mismatch = np.unpackbits(ecc[frames, slots] ^ np.packbits(target, axis=1)[frames, slots]).sum()
    return int(mismatch), mask.reshape(32, 2052), int(label.sum())


def run(command, bench, output):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / 'seam'
        p = fixture(root)
        mapper = bulk.Mapper(bulk.Plate(root), HIGH, LOW)
        rng = np.random.default_rng(782)
        for rub in [0, 1, 2, 3, 4, 32767, 32768, 381249, *rng.integers(381250, size=3).tolist()]:
            user = mapper.payload(rub)
            errors, mask, high = inspect(command, user, rub, p)
            assert errors == 0, (rub, errors)
            readback(user, mask, rub, p)
            print('RUB', rub, 'mismatches', errors, 'high labels (432 frames incl reserved)', high)
            if rub == 2:
                control = shake_256(b'bulk control').digest(65536)
                count, _, _ = inspect(command, control, rub, p)
                flipped, _, _ = inspect(command, bytes([user[0] ^ 1]) + user[1:], rub, p)
                assert count > 0 and flipped == 1
                print('seam control mismatches', count, 'bit-flip mismatches', flipped)
    plate = bulk.Plate(bench)
    for rub in [106521, 107032, 107033, 108380, *rng.integers(106521, 108381, size=3).tolist()]:
        start = 106521 + (rub-106521)//512*512
        path = bulk.directory(output) / f'rub-{start:08d}'
        with bulk.regular(bulk.directory(path) / 'user.bin').open('rb') as f:
            f.seek((rub-start)*65536)
            user = f.read(65536)
        errors, mask, high = inspect(command, user, rub, plate.params)
        assert errors == 0, (rub, errors)
        readback(user, mask, rub, plate.params)
        print('CLI RUB', rub, 'mismatches', errors, 'high labels (432 frames incl reserved)', high)


if __name__ == '__main__':
    run(sys.argv[1:3], *sys.argv[3:])
