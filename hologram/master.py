"""Offline compensated user-sector simulation. No physical mapping validation."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import ctypes
import fcntl
from hashlib import sha256
from itertools import islice
import json
import math
import multiprocessing
import os
from pathlib import Path
import tempfile
import time

import numpy as np

from . import bulk, channel, parity, recording, spectrum
from .bulk import BASE, SIZE, UNIT, directory, regular, require

INDEX = 'frame-local MSB-first pre-DC b=0..1239 including BIS; bits[b % length]'
LIMITS = ('Offline simulation only; geometry unverified. Spectrum levels proxy FAILURE. '
          'Transitions are not brightness. No hardware, optical replay, cross-unit state '
          'or independent standards validation.')


def canonical(value):
    return (json.dumps(value, sort_keys=True, allow_nan=False) + '\n').encode()


def single(path):
    require(regular(path).stat().st_nlink == 1, f'File alias: {path}')
    return path


def publish(stage, dest):
    # Linux RENAME_NOREPLACE: even an empty directory at dest is a conflict.
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.renameat2(-100, os.fsencode(stage), -100, os.fsencode(dest), 1):
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code), dest)


def patterns(path):
    path = Path(path)
    raw = single(directory(path.parent) / path.name).read_bytes()
    a = json.loads(raw)
    canonical(a)  # reject nonfinite measurements
    require(a['indexing'] == INDEX and a['period_T'] == spectrum.PERIOD and
            a['thresholds'] == spectrum.GATES, 'Unsupported spectrum contract')
    pair = [a['high_bits'], a['low_bits']]
    for bits in pair:
        spectrum.pattern(bits)
    require(pair == ['010011101111010101010001101', '0010'], 'Unsupported 420T diagnostic pair')
    for key in ('probe_sha256', 'patch_sha256'):
        require(len(a[key]) == 64 and set(a[key]) <= set('0123456789abcdef'), key)
    training = a['training']
    trials = training['trials']
    require(tuple(t['psn'] for t in trials) == spectrum.TRAIN and
            training['candidates'] == spectrum.candidates(), 'Training set')
    order = sorted(range(len(training['candidates'])),
                   key=lambda i: sum(t['stats'][i]['edges']['mean'] for t in trials))
    ranked = [training['candidates'][i] for i in order]
    pairs = [[h, l] for h in ranked[-3:] for l in ranked[:3]]
    scores = [min(t['pair_stats'][i]['edges']['signed'] for t in trials) for i in range(9)]
    require(training['pairs'] == pairs and training['scores'] == scores and
            pair == pairs[np.argmax(scores)] and pair[0] != pair[1], 'Spectrum winner')
    held, strips = a['held'], a['strips']
    require(tuple(t['psn'] for t in held) == spectrum.HELD and
            [t['track'] for t in strips] == [71, 72, 73] and
            len(set(spectrum.TRAIN + spectrum.HELD + tuple(t['psn'] for t in strips))) == 7,
            'Held set')
    for key in ('edges', 'levels'):
        for t in held:
            require(set(t['cases']) == {'grating', 'random', 'wrong', 'flat_high', 'flat_low'} and
                    t['passed'][key] is spectrum.passes(t['cases'], key), 'Held gate')
        for t in strips:
            x, y = (t[k][key]['low_correlation'] for k in ('design', 'random'))
            ok = x is not None and y is not None and x >= spectrum.GATES['min_strip_correlation'] and x > abs(y)
            require(t['passed'][key] is ok, 'Strip gate')
        require(a['passed'][key] is all(t['passed'][key] for t in held + strips), 'Aggregate gate')
    require(a['passed']['edges'] and not a['passed']['levels'], 'Unsupported proxy results')
    return dict(spectrum_sha256=sha256(raw).hexdigest(), **{k: a[k] for k in
                ('high_bits', 'low_bits', 'probe_sha256', 'patch_sha256', 'indexing', 'passed', 'thresholds')})


def parameters(plate, info, first, count, chunk):
    p = plate.params
    single(plate.root / 'plate.json')
    for i in range(p['bands']):
        single(plate.root / f'band-{i:04d}.npy')
    stop = first + count
    require(0 <= first < stop <= p['sectors']//32 and chunk > 0, 'RUB range')
    full = first == 0 and stop*32 == p['sectors']
    start = p['first_turn']
    end = start + p['tracks']*p['bands']
    radii = [(p['u'] + p['v']*q)*p['bit_nm']*1e-6 for q in (start, end)]
    require(math.isfinite(radii[1]) and plate.arc(end) <= p['sectors']//32 * UNIT, 'Plate beyond spiral')
    if full:
        require(radii[0] <= 26.52 and radii[1] >= 55.78, 'Incomplete art annulus')
    return dict(version=1, scope='full simulation' if full else 'partial demo', limitations=LIMITS,
                plate_sha256=plate.hash, plate={k: v for k, v in p.items() if k != 'rows'},
                radii_mm=radii, patterns=info, first=first, stop=stop, chunk=chunk,
                sector=32*first, psn=BASE+32*first, bytes=count*SIZE,
                mapping='plate-v1 / frame-local LDC / pair-compensated parity v1')


class Writer:
    def __init__(self, plate, info):
        self.plate = plate
        b = (channel.LDC[:, None]*8 + np.arange(8)).ravel()
        high, low = [spectrum.pattern(info[key])[b] for key in ('high_bits', 'low_bits')]
        self.low = np.tile(low, 496)
        self.diff = np.flatnonzero(np.tile(high != low, 496))
        self.offset = (2760 + 1932*np.arange(496)[:, None] + spectrum.SOURCE[b]).ravel()[self.diff]
        self.dest = recording.permutation()

    def target(self, rub):
        bits = self.low.copy()
        bits[self.diff] ^= self.plate.labels(rub, self.offset)
        target = np.empty((248, 304), np.uint8)
        target.ravel()[self.dest] = np.packbits(bits).reshape(496, 152)
        return target


def ranges(run):
    for start in range(run['first'], run['stop'], run['chunk']):
        units = min(run['chunk'], run['stop']-start)
        yield dict(rub=start, units=units, sector=32*start, psn=BASE+32*start,
                   offset=(start-run['first'])*SIZE, bytes=units*SIZE)


def chunk_name(meta):
    return f"rub-{meta['rub']:08d}"


def init_worker(plate, info):
    global writer
    writer = Writer(plate, info)


def generate(job):
    root, meta, identity = job
    dest = root / chunk_name(meta)
    if dest.exists() or dest.is_symlink():
        directory(dest)
        return True
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp) / 'part'
        stage.mkdir()
        h = sha256()
        with (stage / 'user.bin').open('xb') as f:
            for rub in range(meta['rub'], meta['rub']+meta['units']):
                data = parity.encode(writer.target(rub), bulk.stream(rub))
                f.write(data)
                h.update(data)
        (stage / 'meta.json').write_bytes(canonical(dict(meta, run=identity, sha256=h.hexdigest())))
        publish(stage, dest)
    return False


@contextmanager
def locked(root):
    fd = os.open(root, os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        os.close(fd)


def copy_chunks(root, run, out):
    identity = sha256(canonical(run)).hexdigest()
    total = sha256()
    chunks = []
    require({p.name for p in root.glob('rub-*')} == {chunk_name(m) for m in ranges(run)},
            'Unexpected or missing chunk')
    for meta in ranges(run):
        folder = directory(root / chunk_name(meta))
        path = single(folder / 'user.bin')
        require(path.stat().st_size == meta['bytes'] and out.tell() == meta['offset'], 'Chunk extent')
        h = sha256()
        with path.open('rb') as src:
            for block in iter(lambda: src.read(1 << 20), b''):
                h.update(block)
                total.update(block)
                out.write(block)
        entry = dict(meta, sha256=h.hexdigest())
        require(single(folder / 'meta.json').read_bytes() == canonical(dict(entry, run=identity)),
                f'Chunk checksum or address: {folder}')
        chunks.append(entry)
    require(out.tell() == run['bytes'], 'Image extent')
    return dict(run, chunks=chunks, sha256=total.hexdigest())


def build(plate, run, output, workers):
    require(workers > 0, 'Positive worker count required')
    output = Path(output).absolute()
    parent = directory(output.parent)
    require(not output.exists() and not output.is_symlink(), 'Output exists')
    require(not output.is_relative_to(plate.root), 'Output inside plate')
    root = directory(parent / (output.name + '.parts'), create=True)
    require(not plate.root.is_relative_to(root), 'Parts directory overlaps plate')
    with locked(root):
        require(not output.exists() and not output.is_symlink(), 'Output exists')
        config = root / 'run.json'
        raw = canonical(run)
        if config.exists() or config.is_symlink():
            require(single(config).read_bytes() == raw, 'Different run')
        else:
            require(not any(root.glob('rub-*')), 'Missing run')
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                file = Path(tmp) / 'run'
                file.write_bytes(raw)
                publish(file, config)
        identity = sha256(raw).hexdigest()
        jobs = ((root, m, identity) for m in ranges(run))
        resumed = 0
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context('spawn'),
                                 initializer=init_worker, initargs=(plate, run['patterns'])) as pool:
            # Bound queued jobs on Python 3.13 as well as active working sets.
            while batch := list(islice(jobs, workers*4)):
                resumed += sum(pool.map(generate, batch))
        with tempfile.TemporaryDirectory(dir=parent) as tmp:
            stage = Path(tmp) / 'result'
            stage.mkdir()
            with (stage / 'user.bin').open('xb') as out:
                manifest = copy_chunks(root, run, out)
            (stage / 'manifest.json').write_bytes(canonical(manifest))
            require(not output.exists() and not output.is_symlink(), 'Output exists')
            publish(stage, output)
    return dict(sha256=manifest['sha256'], chunks=len(manifest['chunks']), resumed=resumed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    for name in ('build', 'verify'):
        cmd = sub.add_parser(name)
        for arg in ('plate', 'spectrum', 'output'):
            cmd.add_argument(arg, type=Path)
        for arg in ('first', 'count', 'chunk'):
            cmd.add_argument('--'+arg, type=int, required=True)
        if name == 'build':
            cmd.add_argument('--workers', type=int, default=1)
        else:
            cmd.add_argument('dotnet', type=Path)
            cmd.add_argument('probe', type=Path)
            cmd.add_argument('--sample', type=int, action='append', default=[])
            cmd.add_argument('--random', type=int, default=3)
            cmd.add_argument('--seed', type=int, default=123)
    args = parser.parse_args()
    start = time.monotonic()
    plate = bulk.Plate(args.plate)
    run = parameters(plate, patterns(args.spectrum), args.first, args.count, args.chunk)
    if args.action == 'build':
        result = build(plate, run, args.output, args.workers)
    else:
        from .master_verify import verify
        result = verify(plate, run, args)
    print(json.dumps(dict(scope=run['scope'], limitations=LIMITS, seconds=time.monotonic()-start,
                          **result), allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
