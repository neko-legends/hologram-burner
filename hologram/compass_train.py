"""Frozen, offline four-pair screening and held-address reference measurements."""
import argparse
from hashlib import sha256
from pathlib import Path
import tempfile

import numpy as np

from . import bulk, channel, master, master_verify as audit, parity, recording, spectrum as sp
from .bulk import require

PROBE = '676f2e9801cf72c00143484fe2d2946d124adbb1dbd224bbb45a167fc5d64390'
ORIGINAL = ('010011101111010101010001101', '0010')
PERIODS = (420, 110)
CENTERS = np.arange(496)[:, None]*1932 + sp.SOURCE
SPANS = {'systematic': slice(0, 432*1932), 'parity': slice(432*1932, None)}


def pin(path):
    require(bulk.digest(master.single(bulk.directory(path.parent)/path.name)) == PROBE,
            'Unexpected Probe.dll')


def pool():
    return [s for s in sp.candidates() if s not in ORIGINAL and s not in (s+s)[1:-1]]


def assign(bits, start, count, pair, period):
    on = (CENTERS[start:start+count]-start*1932) % period < period/2
    bits[start:start+count] = np.where(on, *map(sp.pattern, pair))


def trial(command, psn, bits):
    target = np.empty((248, 304), np.uint8)
    target.ravel()[recording.permutation()] = np.packbits(bits, axis=1)[:, channel.LDC]
    mask = bulk.stream((psn-bulk.BASE)//32)
    user = parity.encode(target, mask)
    stream, _, words, signals, hashes = audit.forward(command, psn, user)
    require(np.all(stream.reshape(32, 2052) == mask), 'Wrong reference mask')
    source = audit.check_source(user, target, stream, words)
    return signals, dict(hashes=hashes, source=source)


def tone(signals, period, start=0):
    n = signals.shape[1]//period*period
    cells = (start+np.arange(n)+.5) % period
    wave = np.exp(-2j*np.pi*cells/period)
    result = sp.compare(signals, (start+np.arange(signals.shape[1])) % period < period/2)
    for key, x in zip(('edges', 'levels'), signals):
        z = 2*np.mean(x[:n]*wave)
        result[key].update(tone_cells=n, signed=float(-z.imag), amplitude=float(abs(z)))
    return result


def shortlist(stats):
    def delta(i, j, key, field):
        return sum(s[i][key][field]-s[j][key][field] for s in stats)/len(stats)
    ranks = [[], [], []]
    for i, high in enumerate(pool()):
        for j, low in enumerate(pool()):
            if i == j:
                continue
            edge = delta(i, j, 'edges', 'mean')
            level = delta(i, j, 'levels', 'low_power')
            entry = dict(pair=(high, low), edge=edge, power=level)
            ranks[0].append(entry)
            ranks[1].append(entry)
            if abs(edge) <= .015 and level > 0:
                ranks[2].append(entry)
    return [sorted(entries, key=lambda e: -e[field])[:9]
            for entries, field in zip(ranks, ('edge', 'power', 'power'))]


def train(command):
    bits = np.zeros(CENTERS.shape, np.uint8)
    for i, s in enumerate(pool()):
        bits[i*5:i*5+5] = sp.pattern(s)
    flats = []
    for psn in sp.TRAIN:
        sig, meta = trial(command, psn, bits)
        stats = [sp.compare(sig[:, i*9660:i*9660+9660]) for i in range(len(pool()))]
        flats.append(dict(psn=psn, stats=stats, **meta))
    pairs = [ORIGINAL]
    lists = []
    for q, entries in enumerate(shortlist([f['stats'] for f in flats]), 1):
        require(len(entries) == 9, 'Incomplete shortlist')
        trials = []
        for period in PERIODS:
            bits.fill(0)
            for i, entry in enumerate(entries):
                assign(bits, i*48, 48, entry['pair'], period)
            for psn in sp.TRAIN:
                sig, meta = trial(command, psn, bits)
                width = 48*1932
                stats = [tone(sig[:, i*width:(i+1)*width], period) for i in range(9)]
                trials.append(dict(psn=psn, period=period, stats=stats, **meta))
        key = 'edges' if q == 1 else 'levels'
        scores = [min(t['stats'][i][key]['signed'] for t in trials) for i in range(9)]
        eligible = [i for i, e in enumerate(entries) if set(e['pair']) not in [set(p) for p in pairs]]
        winner = max(eligible, key=scores.__getitem__)
        fallback = q == 2 and scores[winner] < .02
        if fallback:
            winner = eligible[0]
        pairs.append(entries[winner]['pair'])
        lists.append(dict(entries=entries, trials=trials, proxy=key, scores=scores,
                          power_fallback=fallback, winner=winner))
    return pairs, dict(candidates=pool(), flats=flats, lists=lists)


def held(command, psn, pairs):
    _, _, random, control = sp.baseline(command, psn)
    records = []
    bits = np.empty(CENTERS.shape, np.uint8)
    for pair in pairs:
        cases = {'random': (random, dict(hashes=control))}
        for name, s in zip(('flat_high', 'flat_low'), pair):
            bits[:] = sp.pattern(s)
            cases[name] = trial(command, psn, bits)
        for period in PERIODS:
            assign(bits, 0, 496, pair, period)
            cases[period] = trial(command, psn, bits)
        for period, wrong in (PERIODS, PERIODS[::-1]):
            spans = {}
            for name, sl in SPANS.items():
                stats = {label: tone(cases[k][0][:, sl], period, sl.start) for label, k in
                         [('grating', period), ('wrong', wrong), ('random', 'random'),
                          ('flat_high', 'flat_high'), ('flat_low', 'flat_low')]}
                spans[name] = dict(cases=stats, passed={key: sp.passes(stats, key)
                                                        for key in ('edges', 'levels')})
            records.append(dict(pair=pair, period=period, spans=spans,
                                evidence={str(k): v[1] for k, v in cases.items()}))
    return dict(psn=psn, records=records)


def experiment(command):
    pin(command[1])
    require(len(set(sp.TRAIN+sp.HELD)) == 4, 'Address overlap')
    pairs, training = train(command)
    tests = [held(command, psn, pairs) for psn in sp.HELD]
    passed = [{key: all(span['passed'][key] for t in tests for r in t['records']
                        if r['pair'] == pair for span in r['spans'].values())
               for key in ('edges', 'levels')} for pair in pairs]
    return dict(version=1, indexing=master.INDEX, probe_sha256=PROBE, periods_T=PERIODS,
                pairs=pairs, training=training, held=tests, passed=passed,
                thresholds={k: sp.GATES[k] for k in ('min_signed_amplitude', 'min_control_ratio')})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('dotnet', 'probe', 'report'):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    parent = bulk.directory(args.report.parent)
    result = experiment([args.dotnet, args.probe])
    raw = master.canonical(result)
    with tempfile.TemporaryDirectory(dir=parent) as tmp:
        file = Path(tmp)/'measurement'
        file.write_bytes(raw)
        master.publish(file, args.report)
    print(master.canonical(dict(pairs=result['pairs'], passed=result['passed'],
                                sha256=sha256(raw).hexdigest())).decode(), end='')


if __name__ == '__main__':
    main()
