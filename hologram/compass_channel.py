"""Compass 02: offline, four-codebook user-sector simulation only."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import islice
import json
import multiprocessing
from pathlib import Path
import tempfile
import time

import numpy as np

from . import bulk, channel, compass_train as train, master, parity, recording, spectrum
from .bulk import UNIT, directory, require
from .master import canonical, publish, single

REPORT = '3eb954ddf5d87341210b6ba8f08720fbf0400985a414688d2c49e31ec1937ddc'
SPECTRUM = 'd00e0817ace366ccdb744732b2a1b856257c4c5829cd135b0f61139055e01a86'
PAIRS = (train.ORIGINAL, ('00000000001111111111', '1000'), ('1000', '10'), ('00000001111111', '10'))
MAP = 'Compass-02 v1: clockwise q; floor(0.5 - 4*q) mod 4; frame-local LDC; pair compensation v1'


def measurement(report):
    raw = single(directory(report.parent)/report.name).read_bytes()
    require(sha256(raw).hexdigest() == REPORT, 'Unexpected Compass measurement')
    data = json.loads(raw)
    require(canonical(data['pairs']) == canonical(PAIRS) and data['indexing'] == master.INDEX and
            data['probe_sha256'] == train.PROBE and not any(p['levels'] for p in data['passed']),
            'Wrong codebook or levels claim')
    return data


def patterns(spectrum_path, report):
    original = master.patterns(spectrum_path)
    require(original['spectrum_sha256'] == SPECTRUM and original['probe_sha256'] == train.PROBE,
            'Unexpected baseline experiment')
    data = measurement(report)
    return dict(original=original, report_sha256=REPORT, probe_sha256=train.PROBE,
                indexing=master.INDEX, pairs=data['pairs'], held_passed=data['passed'])


def unique(items):
    require(len(dict(items)) == len(items), 'Ambiguous plate JSON')
    return dict(items)


def parameters(plate, info, first, count, chunk):
    run = master.parameters(plate, info, first, count, chunk)
    p = plate.params
    raw = (plate.root/'plate.json').read_bytes()
    require(sha256(raw).hexdigest() == plate.hash and
            canonical(json.loads(raw, object_pairs_hook=unique)) == canonical(p), 'Plate changed')
    require((p['handedness'], p['sectors'], p['tracks'], p['samples']) == (-1, 12200000, 576, 537),
            'Expected clockwise Compass grid')
    if run['scope'] == 'full simulation':
        require(p['bands'] == 163, 'Expected 163 bands')
    return dict(run, mapping=MAP)


def segments(plate, rub, offsets):
    """Slices of sorted centers. At exact equality retain the CCW-side quadrant."""
    base = rub*UNIT
    turn = plate.turn(base)
    start = 0
    k = 4*turn
    while start < len(offsets):
        boundary = plate.arc(np.longdouble(2*k+1)/8)-base
        end = offsets.searchsorted(float(boundary), side='right')
        if end > start:
            yield (-k) % 4, start, end
            start = end
        k += 1


class Writer:
    def __init__(self, plate, info):
        require(canonical(info['pairs']) == canonical(PAIRS), 'Wrong codebook')
        self.plate = plate
        b = (channel.LDC[:, None]*8 + np.arange(8)).ravel()
        self.centers = (2760 + 1932*np.arange(496)[:, None] + spectrum.SOURCE[b]).ravel()
        self.templates = []
        for pair in PAIRS:
            high, low = [spectrum.pattern(s)[b] for s in pair]
            diff = np.flatnonzero(np.tile(high != low, 496))
            self.templates.append((np.tile(low, 496), diff, self.centers[diff]))
        self.dest = recording.permutation()

    def target(self, rub):
        bits = np.empty(len(self.centers), np.uint8)
        for q, a, b in segments(self.plate, rub, self.centers):
            low, diff, offsets = self.templates[q]
            bits[a:b] = low[a:b]
            i, j = diff.searchsorted([a, b])
            bits[diff[i:j]] ^= self.plate.labels(rub, offsets[i:j])
        result = np.empty((248, 304), np.uint8)
        result.ravel()[self.dest] = np.packbits(bits).reshape(496, 152)
        return result


def init(plate, info):
    global writer
    writer = Writer(plate, info)


def part(job):
    root, identity, meta = job
    dest = root/master.chunk_name(meta)
    if dest.exists() or dest.is_symlink():
        directory(dest)
        return True
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp)/'part'
        stage.mkdir()
        h = sha256()
        with (stage/'user.bin').open('xb') as f:
            for rub in range(meta['rub'], meta['rub']+meta['units']):
                data = parity.encode(writer.target(rub), bulk.stream(rub))
                f.write(data)
                h.update(data)
        (stage/'meta.json').write_bytes(canonical(dict(meta, run=identity, sha256=h.hexdigest())))
        publish(stage, dest)
    return False


def build(plate, run, output, workers):
    require(workers > 0, 'Positive worker count required')
    output = Path(output).absolute()
    parent = directory(output.parent)
    require(not output.exists() and not output.is_symlink(), 'Output exists')
    require(not output.is_relative_to(plate.root), 'Output inside plate')
    root = directory(parent/(output.name+'.parts'), create=True)
    require(not plate.root.is_relative_to(root), 'Parts directory overlaps plate')
    with master.locked(root):
        require(not output.exists() and not output.is_symlink(), 'Output exists')
        raw = canonical(run)
        config = root/'run.json'
        if config.exists() or config.is_symlink():
            require(single(config).read_bytes() == raw, 'Different run')
        else:
            require(not any(root.glob('rub-*')), 'Missing run')
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                file = Path(tmp)/'run'
                file.write_bytes(raw)
                publish(file, config)
        identity = sha256(raw).hexdigest()
        jobs = ((root, identity, m) for m in master.ranges(run))
        resumed = 0
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context('spawn'),
                                 initializer=init, initargs=(plate, run['patterns'])) as pool:
            while batch := list(islice(jobs, workers*4)):
                resumed += sum(pool.map(part, batch))
        with tempfile.TemporaryDirectory(dir=parent) as tmp:
            stage = Path(tmp)/'result'
            stage.mkdir()
            with (stage/'user.bin').open('xb') as out:
                manifest = master.copy_chunks(root, run, out)
            (stage/'manifest.json').write_bytes(canonical(manifest))
            publish(stage, output)
    return dict(sha256=manifest['sha256'], chunks=len(manifest['chunks']), resumed=resumed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    for name in ('build', 'verify'):
        cmd = sub.add_parser(name)
        for arg in ('plate', 'spectrum', 'report', 'output'):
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
    run = parameters(plate, patterns(args.spectrum, args.report), args.first, args.count, args.chunk)
    if args.action == 'build':
        result = build(plate, run, args.output, args.workers)
    else:
        from .compass_verify import verify
        result = verify(plate, run, args)
    print(json.dumps(dict(scope=run['scope'], limitations=master.LIMITS,
                          seconds=time.monotonic()-start, **result), allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
