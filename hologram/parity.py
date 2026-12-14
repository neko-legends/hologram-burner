"""Sparse column-major compensation; optional black-box recording experiment."""
import argparse
from functools import lru_cache
import json
import subprocess
from time import perf_counter
from typing import NamedTuple

import numpy as np

from . import coding


class Result(NamedTuple):
    user: bytes
    relaxed: tuple  # (matrix row, column, XOR mask) for each incompatible pair


def _lookup(matrix):
    # Each input byte contributes one packed vector of 32 GF products.
    vectors = coding.MUL[matrix[..., None, :], np.arange(256)[:, None]]
    return vectors.reshape(-1, 32).view(np.uint64)


def _apply(table, indices):
    # Unsigned bytes + fixed offsets are in range. Avoid take's raise-mode copy.
    return np.bitwise_xor.reduce(table.take(indices, axis=0, mode='clip'), axis=-2)


def _nullspace(pivots, inverses):
    # One pair = 19 complete columns. Spares in lightly loaded rows,
    # including the column straddling the sector boundary (column 9).
    cols = np.array([0, 2, 5, 7, 8, 9, 10, 12, 15, 17, 16])
    rows = np.array([1, 28, 55, 87, 114, 141, 168, 195, 22, 49, 71])
    moves = np.zeros((len(cols), 19, 216), np.uint8)
    for move, col, row in zip(moves, cols, rows):
        move[col, pivots[col]] = coding.product(inverses[col], coding.parity_map()[:, [row]])[:, 0]
        move[col, row] = 1
    if coding.syndromes(np.vstack((moves.reshape(-1, 216).T,
                                    np.zeros((32, len(cols)*19), np.uint8)))).any():
        raise ArithmeticError('Invalid RS null move')
    moves = moves.reshape(len(cols), -1)
    active = np.flatnonzero(moves.any(axis=0))
    if np.any(active % 2052 >= 2048):
        raise ArithmeticError('EDC overlap')
    changes = coding.MUL[1 << np.arange(8)[:, None], moves[:, None, active]].reshape(-1, len(active))
    effects = np.zeros((len(changes), 2), '<u4')
    for i in range(2):
        select = active // 2052 == i
        effects[:, i] = np.bitwise_xor.reduce(
            coding.influences()[active[select] % 2052, changes[:, select]], axis=1)
    # Each attainable residue has even popcount across both sectors. Add
    # one impossible unit vector to invert on all 64 bits; check its flag.
    columns = [1] + effects.view('<u8').ravel().tolist()
    responses = np.zeros((64, len(active)+1), np.uint8)
    for i in range(64):
        combo = coding.solve_bits(columns, 1 << i)
        responses[i, -1] = combo & 1
        for j, change in enumerate(changes):
            if combo & (2 << j):
                responses[i, :-1] ^= change
    lut = np.zeros((8, 256, len(active)+1), np.uint8)
    for bit in range(8):
        n = 1 << bit
        lut[:, n:2*n] = lut[:, :n] ^ responses[bit::8, None]
    return active, lut


@lru_cache(None)
def _plan():
    col, row = np.indices((19, 216))
    # Four phase turns per pair. Consecutive LDC slots advance two columns.
    pivots = np.nonzero((32*row + col*216*4//19) % 216 < 32)[1].reshape(19, 32)
    g = coding.parity_map()
    inv = np.stack([coding.inverse(g[:, p]) for p in pivots])
    active, lut = _nullspace(pivots, inv)
    return (_lookup(g.T), _lookup(inv.transpose(0, 2, 1)),
            (216*np.arange(19)[:, None] + pivots).ravel(), active, lut)


def compensate(target, stream):
    """Like encode, but also return the exact requested parity bits relaxed."""
    if not isinstance(target, np.ndarray) or target.dtype != np.uint8 or target.shape != (248, 304):
        raise ValueError('Expected uint8 target (248, 304)')
    if not isinstance(stream, np.ndarray) or stream.dtype != np.uint8 or stream.shape not in ((2052,), (65664,)):
        raise ValueError('Expected uint8 stream (2052,) or (65664,)')
    forward, solve, pivots, active, lut = _plan()
    data = target[:216].T.copy()
    defect = _apply(forward, data + 256*np.arange(216, dtype=np.int32)).view(np.uint8)
    defect ^= target[216:].T
    # RS has root 1; EDC has factor x+1. The XOR of the parity
    # request and mask must have even popcount in each pair.
    xor = np.bitwise_xor.reduce(target[216:].T.reshape(16, -1), axis=1)
    if stream.size == 65664:
        xor ^= np.bitwise_xor.reduce(stream.reshape(16, -1), axis=1)
    pairs = np.flatnonzero(np.bitwise_count(xor) & 1)
    columns = pairs*19 + 9
    defect[columns, pairs*2] ^= 1
    delta = _apply(solve, defect.reshape(16, 19, 32) +
                   256*np.arange(19*32, dtype=np.int32).reshape(19, 32))
    data = data.reshape(16, -1)
    data[:, pivots] ^= delta.view(np.uint8).reshape(16, -1)
    sectors = data.reshape(32, 2052)
    sectors ^= stream.reshape(-1, 2052)
    residual = np.bitwise_xor.reduce(coding.influences()[np.arange(2052), sectors], axis=1)
    patch = np.bitwise_xor.reduce(lut[np.arange(8), residual.astype('<u4').view(np.uint8).reshape(16, 8)], axis=1)
    if patch[:, -1].any():
        raise ArithmeticError('Incompatible pair after parity relaxation')
    data[:, active] ^= patch[:, :-1]
    return Result(sectors[:, :2048].tobytes(), tuple((216+2*int(p), int(c), 1) for p, c in zip(pairs, columns)))


def encode(target, stream):
    """Return 65536 user bytes for a scrambled (248,304) RS target."""
    return compensate(target, stream).user


def _grating(period=420):
    from . import channel, recording
    high = np.array(list('010011101111010101010001101'), np.uint8)
    low = np.array(list('0010'), np.uint8)
    b = np.arange(1240)
    dc = np.where(b < 25, 0, 1+(b-25)//45)
    center = 2760 + 1932*np.arange(496)[:, None] + 30 + 1.5*(b+dc+.5)
    # Period and half-period are whole numbers of 5T samples.
    on = center % period < period/2 if period else False
    bits = np.where(on, high[b % len(high)], low[b % len(low)])
    target = np.empty((248, 304), np.uint8)
    target.ravel()[recording.permutation()] = np.packbits(np.broadcast_to(bits, center.shape), axis=1)[:, channel.LDC]
    return target


def _tone(edges, first, end):
    # Include SYNC. Remove DC per frame for the shorter, non-integer windows.
    x = edges[first:end].astype(float)
    cells = 2760 + first*1932 + np.arange(x.size) + .5
    carrier = np.exp(-2j*np.pi*(cells % 420)/420)
    n = x.size//420*420
    tone = 2*np.mean(x.ravel()[:n]*carrier[:n])
    local = -2*np.mean((x-x.mean(axis=1, keepdims=True))*carrier.imag.reshape(x.shape), axis=1)
    return dict(signed=float(-tone.imag), amplitude=float(abs(tone)), min_frame=float(local.min()))


def experiment(command, psn):
    from . import recording
    from .recording import require, unpack, verify_ecc

    def probe(user, frames):
        raw = subprocess.check_output([*command, str(psn), *map(str, frames)], input=user)
        obj = json.loads(raw)
        require(obj['psn'] == psn and obj['size'] == 962136, 'Reference address')
        mask, ldc, bis, ecc = (unpack(obj[k]) for k in ('mask', 'ldc', 'bis', 'ecc'))
        bis, ecc = bis.reshape(496, 3), ecc.reshape(496, 155)
        require(verify_ecc(user, mask, ldc, bis, ecc) == unpack(obj['frames']).tobytes(), 'EDC')
        require([s['i'] for s in obj['strips']] == list(frames), 'Frame order')
        return mask, ldc, bis, ecc, obj['strips']

    stream, _, addresses, _, _ = probe(bytes(65536), [0])
    require(np.all(stream.reshape(32, 2052) == stream[:2052]), 'Expected repeated stream')
    target = _grating()
    user, relaxed = compensate(target, stream[:2052])
    expected = target.copy()
    for row, col, bit in relaxed:
        expected[row, col] ^= bit
    direct = (target[:216].T.ravel() ^ stream).reshape(32, 2052)[:, :2048].tobytes()
    corrupt = bytes([user[0] ^ 1]) + user[1:]
    cases = dict(design=user, direct=direct, flat=encode(_grating(None), stream),
                 wrong_period=encode(_grating(360), stream), random=np.random.default_rng(psn).bytes(65536),
                 corrupt=corrupt)
    results = {}
    for label, payload in cases.items():
        mask, ldc, bis, ecc, strips = probe(payload, range(496))
        require(np.array_equal(mask, stream) and np.array_equal(bis, addresses), 'Metadata drift')
        words = recording.channel.deframe(ecc, recording.permutation(), bis)
        if label == 'design':
            require(np.array_equal(words[216:], expected[216:]), 'Parity mismatch')
            edc = lambda a: a[:216].T.reshape(32, 2052)[:, 2048:]
            require(np.array_equal(edc(words), edc(target)), 'Requested EDC mismatch')
        if label == 'corrupt':
            require(not np.array_equal(words[216:], expected[216:]), 'Parity did not detect corruption')
            try:
                verify_ecc(user, mask, ldc, bis, ecc)
            except ValueError as exc:
                if str(exc) != 'Scrambled systematic bytes':
                    raise
            else:
                raise ArithmeticError('Corrupt input accepted')
        edges = np.stack([unpack(s['transitions']) for s in strips])
        require(edges.shape == (496, 1932), 'Transition count')
        results[label] = dict(systematic=_tone(edges, 0, 432), parity=_tone(edges, 432, 496))
    for span in ('systematic', 'parity'):
        design = results['design'][span]
        require(design['min_frame'] > 0 and design['signed'] > max(
            results[k][span]['amplitude'] for k in ('flat', 'random', 'wrong_period')), span)
    require(results['design']['parity']['signed'] > results['direct']['parity']['amplitude'], 'Parity hole')
    return dict(psn=psn, relaxed=relaxed, cases=results, corrupt_rejected=True)


def benchmark(count):
    rng = np.random.default_rng(123)
    targets = rng.integers(256, size=(32, 248, 304), dtype=np.uint8)
    streams = rng.integers(256, size=(32, 2052), dtype=np.uint8)
    start = perf_counter()
    encode(targets[0], streams[0])
    cold = perf_counter()-start
    start = perf_counter()
    for i in range(count):
        encode(targets[i % 32], streams[i % 32])
    elapsed = perf_counter()-start
    return dict(count=count, cold_s=cold, warm_s=elapsed, projected_s=elapsed*381250/count)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dotnet')
    parser.add_argument('probe')
    args = parser.parse_args()
    print(json.dumps(dict(benchmark=benchmark(1000), runs=[
        experiment([args.dotnet, args.probe], psn) for psn in (0x100000, 5666944, 9991744)])))
