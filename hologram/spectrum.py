"""Measure two channel proxies with the isolated recording-unit probe."""
import argparse
import json
import subprocess
from hashlib import sha256, shake_256
from pathlib import Path

import numpy as np

from . import channel, recording as rec
from .recording import require

TRAIN = (0x100000, 0x345660)
HELD = (0x567880, 0x987640)
PERIOD = 420  # T, exactly 23 cycles per five frames
GATES = dict(min_signed_amplitude=.02, min_control_ratio=3., min_strip_correlation=.1)
B = np.arange(1240)
SOURCE = 30 + 1.5 * (B + np.where(B < 25, 0, 1 + (B-25)//45) + .5)
N = 496 * 1932


def digest(data):
    return sha256(data).hexdigest()


def pattern(bits):
    require(isinstance(bits, str) and 1 <= len(bits) <= 32 and set(bits) <= set('01'),
            'Expected 1..32 binary digits')
    return np.array(list(bits), dtype=np.uint8)[B % len(bits)]


def candidates():
    # Include phase variants: phase resets every frame, not at mask boundaries.
    return ([format(i, f'0{n}b') for n in range(1, 5) for i in range(2**n)] +
            ['0'*k + '1'*k for k in range(3, 17)] +
            [format(int.from_bytes(shake_256(bytes([n])).digest(4)) % 2**n, f'0{n}b')
             for n in range(13, 33)])


def payload(base, stream, targets):
    """targets: frame -> 1240 bits (-1 keeps base); never assign reserved bytes."""
    rows, cols = divmod(rec.permutation(), 304)
    offsets = np.full((496, 155), -1)
    offsets[:, channel.LDC] = np.where(rows < 216, cols*216 + rows, -1)
    sector, index = divmod(offsets, 2052)
    wanted = np.full((496, 1240), -1, np.int8)
    for i, values in targets.items():
        require(0 <= i < 496 and values.shape == (1240,) and np.isin(values, [-1, 0, 1]).all(),
                'Invalid source target')
        wanted[i] = values
    wanted[(offsets < 0).repeat(8, axis=1) | (index >= 2048).repeat(8, axis=1)] = -1
    select = np.packbits(wanted >= 0, axis=1)
    use = select != 0
    pos = (sector*2048 + index)[use]
    desired = np.packbits(wanted == 1, axis=1)[use] ^ stream[offsets[use]]
    user = np.frombuffer(base, np.uint8).copy()
    user[pos] ^= (user[pos] ^ desired) & select[use]
    return user.tobytes(), wanted


def encode(command, psn, base, metadata=None, targets=None):
    user = base
    if targets is not None:
        user, wanted = payload(base, metadata[0], targets)
    a = json.loads(subprocess.check_output([*command, str(psn), *map(str, range(496))], input=user))
    require(a['psn'] == psn and a['size'] == 962136, 'Unit address or length')
    stream, ldc, bis, ecc = (rec.unpack(a[k]) for k in ('mask', 'ldc', 'bis', 'ecc'))
    ecc = ecc.reshape(496, 155)
    frames = rec.verify_ecc(user, stream, ldc, bis.reshape(496, 3), ecc)
    require(frames == rec.unpack(a['frames']).tobytes(), 'EDC mismatch')
    source = np.unpackbits(ecc, axis=1)
    if targets is not None:
        require(np.array_equal(metadata[0], stream) and np.array_equal(metadata[1], bis), 'PSN drift')
        require(np.all((wanted < 0) | (source == wanted)), 'Source mismatch')
    require([s['i'] for s in a['strips']] == list(range(496)), 'Missing or reordered frames')
    signals = np.empty((2, 496, 1932), np.uint8)
    for i, s in enumerate(a['strips']):
        dc, data, sync, pp, t, levels = (rec.unpack(s[k]) for k in
                                       ('dc', 'data', 'sync', 'pp', 'transitions', 'levels'))
        require(s['offset'] == 2760 + i*1932 and len(sync) == 30, 'Frame position')
        require(np.array_equal(channel.insert_dc(source[i], dc), data), 'DC order')
        require(np.array_equal(np.r_[sync, pp], t) and pp.sum()%2 == data.sum()%2, '17PP')
        initial = signals[1, i-1, -1] if i else s['initial']
        require(initial == s['initial'] and np.array_equal(np.bitwise_xor.accumulate(t)^initial, levels),
                'Level mismatch')
        channel.audit(pp, 1902)
        signals[:, i] = t, levels
    hashes = dict(user_sha256=digest(user), levels_sha256=a['hash'],
                  transitions_frames_sha256=digest(signals[0]),
                  assigned_bits=0 if targets is None else int((wanted >= 0).sum()))
    return (stream, bis), signals.reshape(2, N), hashes


def spectrum(x):
    """One-sided AC bin powers, normalized so sum equals variance."""
    power = abs(np.fft.rfft(x - x.mean()) / len(x))**2
    power[1:(len(x)+1)//2] *= 2
    power[0] = 0
    return power


def measure(x, reference=None):
    p = spectrum(x)
    end = len(x)//10 + 1
    peak = int(np.argmax(p[1:end])) + 1
    result = dict(mean=float(x.mean()), low_power=float(p[:end].sum()),
                  upper_power=float(p[end:].sum()), low_peak_bin=peak,
                  low_peak_power=float(p[peak]), cells=len(x))
    if reference is not None:
        ref = reference.astype(float) - reference.mean()
        require(ref.shape == x.shape and np.any(ref), 'Need aligned nonconstant reference')
        filtered = np.fft.rfft(x - x.mean())
        filtered[end:] = 0
        low = np.fft.irfft(filtered, n=len(x))
        norm = np.linalg.norm(low) * np.linalg.norm(ref)
        result['low_correlation'] = float(low @ ref / norm) if norm else None
        result['class_delta'] = float(x[reference].mean() - x[~reference].mean())
    return result


def compare(signals, reference=None, tone=False):
    result = {}
    for name, x in zip(('edges', 'levels'), signals):
        stats = measure(x, reference)
        if tone:
            # Project onto the exact square-wave fundamental, including sample phase.
            n = len(x) // PERIOD * PERIOD
            k = n // PERIOD
            z = np.fft.rfft(x[:n] - x[:n].mean())[k] * (2/n)
            r = np.fft.rfft(reference[:n].astype(float))[k]
            stats.update(tone_cells=n, amplitude=float(abs(z)),
                         signed=float((z * np.conj(r)/abs(r)).real))
        result[name] = stats
    return result


def grating(first, count, pair, period=PERIOD):
    high, low = map(pattern, pair)
    return {i: np.where(((i-first)*1932 + SOURCE) % period < period/2, high, low)
            for i in range(first, first + count)}


def square(n):
    return np.arange(n) % PERIOD < PERIOD//2


def baseline(command, psn):
    base = shake_256(f'neko-spectrum:{psn}'.encode()).digest(65536)
    meta, signals, hashes = encode(command, psn, base)
    return base, meta, signals, hashes


def search(command):
    pool = candidates()
    trials = []
    design = {5*j+k: pattern(bits) for j, bits in enumerate(pool) for k in range(5)}
    for psn in TRAIN:
        base, meta, _, control = baseline(command, psn)
        _, signals, hashes = encode(command, psn, base, meta, design)
        stats = [compare(signals[:, i*9660:(i+1)*9660]) for i in range(len(pool))]
        trials.append(dict(psn=psn, control=control, pure=hashes, stats=stats))
    order = sorted(range(len(pool)), key=lambda i: sum(t['stats'][i]['edges']['mean'] for t in trials))
    pairs = [(pool[h], pool[l]) for h in order[-3:] for l in order[:3]]
    mixed = {}
    for j, pair in enumerate(pairs):
        mixed.update(grating(10*j, 10, pair))
    for t in trials:
        base, meta, _, _ = baseline(command, t['psn'])
        _, signals, t['mixed'] = encode(command, t['psn'], base, meta, mixed)
        t['pair_stats'] = [compare(signals[:, j*19320:(j+1)*19320], square(19320), True)
                           for j in range(len(pairs))]
    scores = [min(t['pair_stats'][j]['edges']['signed'] for t in trials) for j in range(len(pairs))]
    return pairs[int(np.argmax(scores))], dict(candidates=pool, pairs=pairs, scores=scores, trials=trials)


def passes(cases, key):
    signed = cases['grating'][key]['signed']
    noise = max(c[key]['amplitude'] for name, c in cases.items() if name != 'grating')
    return signed >= GATES['min_signed_amplitude'] and signed >= GATES['min_control_ratio']*noise


def test_unit(command, psn, pair):
    base, meta, random, hashes = baseline(command, psn)
    ref = square(N)
    cases = {'random': dict(**hashes, **compare(random, ref, True))}
    for name, design in [('grating', grating(0, 496, pair)),
                         ('wrong', grating(0, 496, pair, PERIOD//2)),
                         ('flat_high', {i: pattern(pair[0]) for i in range(496)}),
                         ('flat_low', {i: pattern(pair[1]) for i in range(496)})]:
        _, signals, hashes = encode(command, psn, base, meta, design)
        cases[name] = dict(**hashes, **compare(signals, ref, True),
                           parity_only=compare(signals[:, 432*1932:], ref[432*1932:]))
    return dict(psn=psn, cases=cases, passed={k: passes(cases, k) for k in ('edges', 'levels')})


def strip_trial(command, point, track, strip, pair):
    require(strip.shape == (537,) and strip.dtype == bool, 'Expected full 5T mask')
    _, psn, arc = rec.locate(point, track-72)
    center = arc*1000/channel.Spiral.T - 2760
    start = int(np.ceil(center - len(strip)*2.5 - .5))
    stop = start + len(strip)*5
    require(0 <= start < stop <= N, 'Strip crosses frame area boundary')
    ref = np.repeat(strip, 5)
    high, low = map(pattern, pair)
    design = {}
    for i, (bits, labels, _, _) in rec.region(strip, arc).items():
        target = np.full(1240, -1, np.int8)
        target[bits] = np.where(labels, high[bits], low[bits])
        design[i] = target
    base, meta, random, control = baseline(command, psn)
    _, signals, hashes = encode(command, psn, base, meta, design)
    a = compare(signals[:, start:stop], ref)
    b = compare(random[:, start:stop], ref)
    passed = {}
    for key in a:
        score, noise = a[key]['low_correlation'], b[key]['low_correlation']
        passed[key] = (score is not None and noise is not None and
                       score >= GATES['min_strip_correlation'] and score > abs(noise))
    return dict(track=track, psn=psn, start_T=start+2760, strip_sha256=digest(strip),
                design=dict(**hashes, **a), random=dict(**control, **b), passed=passed)


def experiment(command, patch):
    pair, training = search(command)
    held = [test_unit(command, p, pair) for p in HELD]
    with np.load(patch, allow_pickle=False) as data:
        masks = data['masks']
        strips = [strip_trial(command, data['points'][4], j, masks[4, 0, j], pair)
                  for j in (71, 72, 73)]
    require(len(set(TRAIN + HELD + tuple(s['psn'] for s in strips))) == 7, 'Address overlap')
    return dict(high_bits=pair[0], low_bits=pair[1], period_T=PERIOD, thresholds=GATES,
                indexing='frame-local MSB-first pre-DC b=0..1239 including BIS; bits[b % length]',
                probe_sha256=digest(Path(command[1]).read_bytes()), patch_sha256=digest(patch.read_bytes()),
                training=training, held=held, strips=strips,
                passed={k: all(t['passed'][k] for t in held + strips) for k in ('edges', 'levels')})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('patch', type=Path)
    parser.add_argument('dotnet')
    parser.add_argument('probe')
    args = parser.parse_args()
    print(json.dumps(experiment([args.dotnet, args.probe], args.patch), allow_nan=False, sort_keys=True))
