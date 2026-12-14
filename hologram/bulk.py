"""Offline plate v1 → simulated user-sector chunks. No physical mapping claim."""
import argparse
import fcntl
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json
import math
import os
from pathlib import Path
import stat
import tempfile
import time

import numpy as np

from . import channel, recording

UNIT = 962136
BASE = 0x100000
SIZE = 32 * 2048
TAU = 2 * np.arccos(np.longdouble(-1))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def directory(path, create=False):
    # Local, stationary directory trees only. Don't resolve through symlinks.
    path = Path(path).absolute()
    require('..' not in path.parts and path.parts[1:2] not in [('dev',), ('sys',), ('proc',)],
            f'Not a local data directory: {path}')
    for part in [*reversed(path.parents), path]:
        if create:
            part.mkdir(exist_ok=True)
        require(stat.S_ISDIR(part.lstat().st_mode), f'Not a plain directory: {part}')
    return path


def regular(path):
    require(stat.S_ISREG(path.lstat().st_mode), f'Not a regular file: {path}')
    return path


def digest(path):
    h = sha256()
    with regular(path).open('rb') as f:
        for data in iter(lambda: f.read(1 << 20), b''):
            h.update(data)
    return h.hexdigest()


class Plate:
    def __init__(self, path):
        self.root = directory(path)
        raw = regular(self.root / 'plate.json').read_bytes()
        self.hash = sha256(raw).hexdigest()
        p = self.params = json.loads(raw)
        for key in ('version', 'first_turn', 'bands', 'tracks', 'samples', 'handedness', 'seed', 'sectors'):
            require(type(p[key]) is int, key)
        require(p['version'] == 1 and p['first_turn'] >= 0 and p['handedness'] in (-1, 1), 'plate v1')
        require(min(p[k] for k in ('bands', 'tracks', 'samples', 'sectors')) > 0 and
                p['sectors'] % 32 == 0, 'whole positive bands and RUBs required')
        for key in ('u', 'v', 'bit_nm'):
            require(type(p[key]) in (float, int) and math.isfinite(p[key]) and p[key] > 0, key)
        self.u, self.v = map(np.longdouble, (p['u'], p['v']))
        self.g = self.v / TAU
        require(isinstance(p['rows'], list) and len(p['rows']) == p['bands'], 'missing rows')
        for i, row in enumerate(p['rows']):
            mid = p['u'] + p['v'] * (p['first_turn'] + (i + .5) * p['tracks'])
            tiles = max(1, round(math.tau * mid / (p['samples'] * 5)))
            require(type(row['band']) is int and row['band'] == i and
                    type(row['tiles']) is int and row['tiles'] == tiles, 'band order or tiles')
            self.load(i)  # validate even bands outside the requested chunk
        self.cached = self.track = None

    def load(self, i):
        p = self.params
        row = p['rows'][i]
        raw = regular(self.root / f'band-{i:04d}.npy').read_bytes()
        require(sha256(raw).hexdigest() == row['sha256'], f'band {i} checksum')
        f = BytesIO(raw)
        version = np.lib.format.read_magic(f)
        header = {(1, 0): np.lib.format.read_array_header_1_0,
                  (2, 0): np.lib.format.read_array_header_2_0}
        require(version in header, 'expected npy version 1 or 2')
        shape, fortran, dtype = header[version](f)
        require(shape == (row['tiles'], p['tracks'], (p['samples'] + 7) // 8) and
                not fortran and dtype == np.uint8 and len(raw) - f.tell() == math.prod(shape),
                f'band {i} layout')
        data = np.frombuffer(raw, np.uint8, offset=f.tell()).reshape(shape)
        require(not np.any(data[:, :, -1] & ((1 << (-p['samples'] % 8)) - 1)), 'nonzero padding')
        return data

    def line(self, turn):
        if self.track != turn:
            p = self.params
            i, t = divmod(turn - p['first_turn'], p['tracks'])
            if not 0 <= i < p['bands']:
                return None
            if self.cached != i:
                self.data = self.load(i)
                self.cached = i
            # Phase and packed samples both advance WITH q, also when clockwise.
            self.bits = np.unpackbits(self.data[:, t], axis=1, count=p['samples']).ravel()
            self.track = turn
        return self.bits

    def arc(self, q):
        """Exact constant-pitch arc in T, rationalized near the origin."""
        r = self.u + self.v * q
        a, b = np.hypot(self.u, self.g), np.hypot(r, self.g)
        return (TAU * q * (b + self.u * (r + self.u) / (a + b)) +
                self.g * (np.arcsinh(r / self.g) - np.arcsinh(self.u / self.g))) / 2

    def turn(self, s):
        q = 2 * s / (TAU * (self.u + np.sqrt(self.u**2 + 2 * self.g * s)))
        for _ in range(3):
            q -= (self.arc(q) - s) / (TAU * np.hypot(self.u + q * self.v, self.g))
        n = max(0, math.floor(q))
        while self.arc(n) > s:
            n -= 1
        while self.arc(n + 1) <= s:
            n += 1
        return n

    def labels(self, rub, offsets):
        base = rub * UNIT
        result = np.zeros(len(offsets), np.uint8)
        n = self.turn(base)
        start = 0
        while start < len(offsets):
            end = offsets.searchsorted(float(self.arc(n + 1) - base))
            line = self.line(n)
            if line is not None and end > start:
                # Integrate speed linearized at this turn; invert the quadratic
                # without subtracting large radii. Check curvature error below.
                r = self.u + self.v * n
                h = np.hypot(r, self.g)
                slope = self.v * r / h
                delta = offsets[start:end] + float(base - self.arc(n))
                phase = delta * float(2 / TAU) / (float(h) + np.sqrt(
                    float(h*h) + float(2 * slope / TAU) * delta))
                x = phase * len(line)
                idx = x.astype(np.intp)
                # |speed''| <= tau*v²*g²/h³. Near a boundary compare
                # directly to the exact primitive (also for small toy radii).
                tol = float(len(line) * ((self.v*self.g/h**2)**2 / 6 + 4e-15))
                near = np.flatnonzero(np.abs(x - np.rint(x)) <= tol)
                for j in near:
                    s = np.longdouble(base) + offsets[start + j]
                    lo, hi = 0, len(line)
                    while hi - lo > 1:
                        m = (lo + hi) // 2
                        if self.arc(n + np.longdouble(m) / len(line)) <= s:
                            lo = m
                        else:
                            hi = m
                    idx[j] = lo
                result[start:end] = line[idx]
            start = end
            n += 1
        return result


@lru_cache(None)
def basis():
    """Linear state responses, derived from public probe output, not a table."""
    rows = []
    for bit in range(16):
        state = 1 << bit
        row = bytearray()
        for _ in range(2052):
            row.append(state & 255)
            for _ in range(8):
                state = ((state << 1) & 65535) | ((state & 0xd008).bit_count() & 1)
        rows.append(row)
    return np.array(rows, np.uint8)


def stream(rub):
    seed = 0x8000 | (rub & 0x7fff)
    return np.bitwise_xor.reduce(basis()[[i for i in range(16) if seed >> i & 1]])


@lru_cache(None)
def layout():
    row, col = divmod(recording.permutation(), 304)
    sector, byte = divmod(col * 216 + row, 2052)
    frame, slot = np.nonzero((row < 216) & (byte < 2048))
    dest = (sector * 2048 + byte)[frame, slot]
    require(np.array_equal(np.sort(dest), np.arange(SIZE)), 'payload coverage')
    b = (channel.LDC[slot, None] * 8 + np.arange(8)).ravel()
    dc = np.maximum(0, 1 + (b - 25) // 45)
    offsets = 2790 + 1932 * frame.repeat(8) + 1.5 * (b + dc + .5)
    return dest, b, offsets


class Mapper:
    def __init__(self, plate, high_bits, low_bits):
        self.plate = plate
        self.dest, b, offsets = layout()
        for bits in (high_bits, low_bits):
            require(1 <= len(bits) <= 32 and set(bits) <= {'0', '1'}, 'expected 1–32 binary digits')
        high, self.low = [np.array(list(bits), np.uint8)[b % len(bits)]
                          for bits in (high_bits, low_bits)]
        self.diff = np.flatnonzero(high != self.low)
        self.offsets = offsets[self.diff]

    def payload(self, rub):
        require(type(rub) is int and 0 <= rub < self.plate.params['sectors'] // 32, 'RUB range')
        bits = self.low.copy()
        bits[self.diff] ^= self.plate.labels(rub, self.offsets)
        user = np.empty(SIZE, np.uint8)
        user[self.dest] = np.packbits(bits)
        user.reshape(32, 2048)[:] ^= stream(rub)[:2048]
        return user.tobytes()


def publish(mapper, out, params):
    first, count, step = (params[k] for k in ('first', 'count', 'chunk'))
    require(first >= 0 and count > 0 and step > 0 and
            first + count <= mapper.plate.params['sectors'] // 32, 'chunk range')
    root = directory(out, create=True)
    fd = os.open(root, os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run = root / 'run.json'
        if run.exists() or run.is_symlink():
            require(json.loads(regular(run).read_bytes()) == params, 'different run parameters')
        else:
            require(not any(root.glob('rub-*')), 'missing run manifest')
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                temp = Path(tmp) / 'run.json'
                temp.write_text(json.dumps(params, sort_keys=True) + '\n')
                temp.rename(run)
        for start in range(first, first + count, step):
            units = min(step, first + count - start)
            dest = root / f'rub-{start:08d}'
            meta = dict(params, rub=start, units=units, psn=BASE + start * 32,
                        bytes=units * SIZE, sector=start * 32)
            if dest.exists() or dest.is_symlink():
                directory(dest)
                existing = json.loads(regular(dest / 'manifest.json').read_bytes())
                data = regular(dest / 'user.bin')
                require(data.stat().st_size == units * SIZE and
                        existing == dict(meta, sha256=digest(data)), f'incompatible or corrupt {dest}')
                yield dict(existing, resumed=True)
                continue
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                stage = Path(tmp) / 'chunk'
                stage.mkdir()
                h = sha256()
                with (stage / 'user.bin').open('xb') as f:
                    for rub in range(start, start + units):
                        data = mapper.payload(rub)
                        f.write(data)
                        h.update(data)
                meta['sha256'] = h.hexdigest()
                (stage / 'manifest.json').write_text(json.dumps(meta, sort_keys=True) + '\n')
                stage.rename(dest)
            yield dict(meta, resumed=False)
    finally:
        os.close(fd)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('plate')
    parser.add_argument('out')
    for name in ('first', 'count', 'chunk'):
        parser.add_argument('--' + name, type=int, required=True)
    for name in ('high-bits', 'low-bits'):
        parser.add_argument('--' + name, required=True)
    args = parser.parse_args()
    start, cpu = time.monotonic(), time.process_time()
    plate = Plate(args.plate)
    mapper = Mapper(plate, args.high_bits, args.low_bits)
    params = dict(version=1, geometry='simulated/unverified', plate_sha256=plate.hash,
                  plate={k: v for k, v in plate.params.items() if k != 'rows'},
                  **{k: v for k, v in vars(args).items() if k not in ('plate', 'out')})
    for record in publish(mapper, args.out, params):
        print(json.dumps(record), flush=True)
    print(json.dumps(dict(seconds=time.monotonic() - start, cpu=time.process_time() - cpu)))


if __name__ == '__main__':
    main()
