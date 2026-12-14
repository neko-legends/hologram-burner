"""Local strip experiment. Calls a separately built reference process via pipes."""
import argparse
from base64 import b64decode
from hashlib import sha256, shake_256
import json
from pathlib import Path
import subprocess

import numpy as np
from . import channel, coding


def require(condition, stage):
    if not condition:
        raise ValueError(stage)


def unpack(value):
    return np.frombuffer(b64decode(value, validate=True), np.uint8)


def permutation():
    # Hypothesis from matching byte signatures across six SHAKE probes.
    # Each pair of frames carries one row, even then odd columns.
    frame, slot = np.indices((496, 152))
    row = frame // 2
    return row * 304 + (2 * slot + 6 * row + frame % 2) % 304


def locate(point, track):
    """Nearest turn at the hogel's azimuth, then offset in whole pitches."""
    spiral = channel.Spiral()
    phase = np.arctan2(point[1], point[0]) / (2 * np.pi)
    turns = (np.linalg.norm(point) - spiral.r0) * 1000 / spiral.pitch
    r = spiral.r0 + (round(turns - phase) + phase + track) * spiral.pitch / 1000
    return spiral.address(r)


def region(strip, arc):
    """Source-bit centers and actual channel cells covering the same strip."""
    spiral = channel.Spiral()
    result = {}
    for i in range(496):
        start = 2760 + i * 1932 + 30
        indices = np.floor((start + np.arange(1902) + .5 - arc * 1000 / spiral.T) / 5
                           + len(strip) / 2).astype(int)
        valid = (indices >= 0) & (indices < len(strip))
        if valid.any():
            bits, pattern = spiral.envelope(strip, arc, i)
            result[i] = bits, pattern, valid, strip[indices[valid]]
    require(result, 'No overlap with frame bodies')
    return result


def constrain(user, stream, area):
    """Write requested scrambled bits directly at systematic non-EDC positions."""
    slots = np.full((496, 155), -1)
    row, col = divmod(permutation(), 304)
    slots[:, channel.LDC] = np.where(row < 216, col * 216 + row, -1)
    out = bytearray(user)
    constrained = {}
    for i, (bits, pattern, _, _) in area.items():
        constrained[i] = []
        for b, value in zip(bits, pattern):
            offset = slots[i, b // 8]
            sector, index = divmod(int(offset), 2052)
            if offset < 0 or index >= 2048:
                continue
            pos = sector * 2048 + index
            bit = 128 >> int(b % 8)
            desired = int(stream[offset]) ^ (255 if value else 0)
            out[pos] ^= (out[pos] ^ desired) & bit
            constrained[i].append((b, value))
    return bytes(out), constrained


def verify_ecc(user, stream, ldc, bis, ecc):
    frames = b''.join(coding.sector(user[k:k+2048]) for k in range(0, len(user), 2048))
    data = (np.frombuffer(frames, np.uint8) ^ stream).reshape(304, 216).T
    words = channel.deframe(ecc, permutation(), bis)
    require(np.array_equal(ecc[:, channel.LDC].ravel(), ldc), 'LDC slots')
    require(np.array_equal(data, words[:216]), 'Scrambled systematic bytes')
    require(np.array_equal(coding.product(coding.parity_map(), data), words[216:]), 'RS parity')
    require(not coding.syndromes(words).any(), 'RS syndromes')
    return frames


def forward(command, psn, user, area, constrained=None):
    raw = subprocess.check_output([*command, str(psn), *map(str, area)], input=user)
    a = json.loads(raw)
    require(a['psn'] == psn and a['size'] == 962136, 'PSN or unit size')
    stream, ldc, bis, ecc = (unpack(a[k]) for k in ('mask', 'ldc', 'bis', 'ecc'))
    ecc = ecc.reshape(496, 155)
    frames = verify_ecc(user, stream, ldc, bis.reshape(496, 3), ecc)
    require(frames == b64decode(a['frames'], validate=True), 'EDC bytes')
    require([s['i'] for s in a['strips']] == list(area), 'Selected frames')
    matches = total = 0
    edges = np.zeros(2, int)
    cells = np.zeros(2, int)
    for s in a['strips']:
        i = s['i']
        require(s['offset'] == 2760 + i * 1932, 'Frame address')
        dc, data, sync, pp, t, levels = (unpack(s[k]) for k in
                                         ('dc', 'data', 'sync', 'pp', 'transitions', 'levels'))
        source = np.unpackbits(ecc[i], bitorder='big')
        require(np.array_equal(channel.insert_dc(source, dc), data), 'Source order or DC')
        if constrained is not None:
            require(all(source[b] == value for b, value in constrained[i]), 'Constrained source bit')
        require(len(sync) == 30 and np.array_equal(np.r_[sync, pp], t), 'SYNC or 17PP')
        require(int(pp.sum()) % 2 == int(data.sum()) % 2, '17PP parity')
        # Check interior RLL; 1902 is a trivial upper bound, not an RMTR claim.
        channel.audit(pp, 1902)
        require(np.array_equal(np.bitwise_xor.accumulate(t) ^ s['initial'], levels), 'NRZI')
        bits, pattern, valid, labels = area[i]
        matches += int(np.sum(source[bits] == pattern))
        total += len(bits)
        changes = np.diff(levels[29:]) != 0
        for j in range(2):
            cells[j] += np.sum(labels == j)
            edges[j] += changes[valid][labels == j].sum()
    require(cells.min() > 0, 'Need both mask classes')
    return stream, bis, dict(user_sha256=sha256(user).hexdigest(), levels_sha256=a['hash'],
                             matches=matches, total=total, edges=edges.tolist(), cells=cells.tolist(),
                             edge_density=(edges / cells).tolist())


def experiment(command, path):
    with np.load(path) as patch:
        strip = patch['masks'][4, 0, 72]
        require(strip.shape == (537,) and strip.dtype == bool, 'Expected full binary strip')
        rub, psn, arc = locate(patch['points'][4], 0)
    area = region(strip, arc)
    control = shake_256(b'neko-recording-control').digest(65536)
    stream, bis, baseline = forward(command, psn, control, area)
    origin_stream, origin_bis, origin = forward(command, 0x100000, bytes(65536), area)
    require(not np.array_equal(stream, origin_stream) and not np.array_equal(bis, origin_bis),
            'Expected different masks and BIS at origin')
    user, constrained = constrain(control, stream, area)
    count = sum(map(len, constrained.values()))
    other, addresses, design = forward(command, psn, user, area, constrained)
    require(np.array_equal(stream, other) and np.array_equal(bis, addresses), 'PSN metadata drift')
    require(design['matches'] >= count > baseline['matches'], 'Strip not reproduced')
    # Preserve the PSN but flip one payload bit. A fresh forward LDC must
    # fail validation against the intended payload even though it is valid RS.
    corrupt = bytes([user[0] ^ 1]) + user[1:]
    ldc = np.frombuffer(subprocess.check_output([*command, str(psn)], input=corrupt), np.uint8)
    ecc = np.empty((496, 155), np.uint8)
    ecc[:, channel.LDC] = ldc.reshape(496, 152)
    ecc[:, channel.BIS] = bis.reshape(496, 3)
    verify_ecc(corrupt, stream, ldc, bis.reshape(496, 3), ecc)
    try:
        verify_ecc(user, stream, ldc, bis.reshape(496, 3), ecc)
    except ValueError as exc:
        if str(exc) != 'Scrambled systematic bytes':
            raise
    else:
        raise ArithmeticError('Corruption undetected')
    return dict(rub=rub, psn=psn, arc_mm=float(arc), size=962136, constrained=count,
                frames={i: [int(v[0][0]), int(v[0][-1])] for i, v in area.items()},
                strip_sha256=sha256(strip.tobytes()).hexdigest(), corrupt_rejected=True,
                zero_origin_levels_sha256=origin['levels_sha256'], control=baseline, design=design)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('patch', type=Path)
    parser.add_argument('dotnet')
    parser.add_argument('probe')
    args = parser.parse_args()
    print(json.dumps(experiment([args.dotnet, args.probe], args.patch)))
