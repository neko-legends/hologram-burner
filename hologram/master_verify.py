"""Read a published simulation, independently resample the plate, and run the probe."""
import hashlib
import json
import random
import subprocess

import numpy as np

from . import bulk, channel, coding, parity, spectrum
from .master import BASE, SIZE, UNIT, canonical, directory, ranges, require, single


def inspect_image(root, run):
    root = directory(root)
    raw = single(root / 'manifest.json').read_bytes()
    manifest = json.loads(raw)
    require(canonical({k: manifest[k] for k in run}) == canonical(run), 'Unexpected inputs or range')
    path = single(root / 'user.bin')
    require(path.stat().st_size == run['bytes'], 'Image length')
    total = hashlib.sha256()
    with path.open('rb') as f:
        for meta, entry in zip(ranges(run), manifest['chunks'], strict=True):
            h = hashlib.sha256()
            left = meta['bytes']
            require(f.tell() == meta['offset'], 'Chunk offset')
            while left:
                block = f.read(min(left, 1 << 20))
                require(block, 'Truncation')
                left -= len(block)
                h.update(block)
                total.update(block)
            require(canonical(entry) == canonical(dict(meta, sha256=h.hexdigest())),
                    'Chunk order, coverage or checksum')
    require(raw == canonical(dict(run, chunks=manifest['chunks'], sha256=total.hexdigest())),
            'Image manifest, inputs or SHA256')
    return path, total.hexdigest()


# Integrate the linear radius exactly; quadrature is only for the tiny correction.
X, W = np.polynomial.legendre.leggauss(16)
X = (X+1)/2
W = W/2
TAU = 8*np.arctan(np.longdouble(1))


def length(p, q):
    u, v, q = map(np.longdouble, (p['u'], p['v'], q))
    r = u + v*q*X.astype(np.longdouble)
    g = v/TAU
    return TAU*q*(u + v*q/2 + np.sum(W*g*g/(np.hypot(r, g)+r)))


def sample(plate, rub, offsets):
    """Inverse by Newton on turn-local arc; read packed tile bytes directly."""
    p = plate.params
    base = rub*UNIT
    u, v = p['u'], p['v']
    g = v/float(TAU)
    n = int((np.sqrt(u*u + 2*g*base)-u)/v)
    while length(p, n) > base:
        n -= 1
    result = np.zeros(offsets.size, bool)
    pos = 0
    while pos < offsets.size:
        end = offsets.searchsorted(float(length(p, n+1)-base))
        band, track = divmod(n-p['first_turn'], p['tracks'])
        if 0 <= band < p['bands'] and end > pos:
            array = np.load(plate.root / f'band-{band:04d}.npy', mmap_mode='r', allow_pickle=False)
            size = len(array)*p['samples']
            radius = u+v*n
            d = (offsets[pos:end]+float(base-length(p, n)))/float(TAU)
            phase = d/radius
            # Midpoint rule on the correction term; the linear term is exact.
            for _ in range(3):
                speed = np.hypot(radius + .5*v*phase, g)
                phase -= (phase*speed-d)/np.hypot(radius+v*phase, g)
            x = phase*size
            idx = np.floor(x).astype(int)
            # Confirm ambiguous boundaries by scalar quadrature. For extreme
            # pitch/radius ratios reject rather than trust a coarse estimate.
            error = size*((v*g/radius**2)**2/24 + 1e-14)
            require(error < .5 and np.all(np.abs(phase*speed-d)*size/radius < 1e-7),
                    'Unsupported inverse precision')
            for j in np.flatnonzero(abs(x-np.rint(x)) < error+1e-7):
                boundary = round(x[j])
                s = np.longdouble(base)+offsets[pos+j]
                idx[j] = boundary - int(length(p, n+np.longdouble(boundary)/size) > s)
            require(np.all((idx >= 0) & (idx < size)), 'Sample outside turn')
            tile, bit = divmod(idx, p['samples'])
            result[pos:end] = (array[tile, track, bit//8] >> (7-bit%8)) & 1
        pos = end
        n += 1
    return result


def request(plate, rub, info):
    b = np.arange(1240)
    dc = np.searchsorted(channel.DC-np.arange(28), b, side='right')
    centers = 2790 + 1932*np.arange(496)[:, None] + (2*(b+dc)+1)*.75
    labels = sample(plate, rub, centers.ravel()).reshape(centers.shape)
    high, low = [np.resize(np.array(list(info[k]), np.uint8), 1240) for k in ('high_bits', 'low_bits')]
    frame = np.packbits(np.where(labels, high, low), axis=1)
    row, col = np.indices((248, 304))
    slot = (col//2 - 3*row) % 152
    return frame[2*row+col%2, slot+slot//38]


def check_source(user, target, stream, words):
    # Determine unavoidable exceptions independently, including the exact bit.
    expected = target.copy()
    relaxed = []
    for pair in range(16):
        block = target[216:, pair*19:(pair+1)*19]
        if int(np.unpackbits(block).sum()) % 2:
            r, c = 216+2*pair, 19*pair+9
            expected[r, c] ^= 1
            relaxed.append((r, c, 1))
    require(np.array_equal(words[216:], expected[216:]), 'Requested parity or relaxation')
    delta = words[:216] ^ target[:216]
    require(not delta.T.reshape(32, 2052)[:, 2048:].any(), 'Requested EDC')
    rows, cols = np.indices(delta.shape)
    movable = (32*rows + (cols%19)*864//19) % 216 < 32
    for c, r in zip((0, 2, 5, 7, 8, 9, 10, 12, 15, 17, 16),
                    (1, 28, 55, 87, 114, 141, 168, 195, 22, 49, 71)):
        movable[r, c::19] = True
    require(not delta[~movable].any(), 'Changed fixed source')
    # Also pin the particular solution inside the free positions.
    solution = parity.compensate(target, stream)
    require(solution.user == user and solution.relaxed == tuple(relaxed), 'Compensation solution')
    return dict(relaxed=relaxed, systematic_bit_errors=int(np.unpackbits(delta).sum()),
                systematic_bits=216*304*8, parity_bits=32*304*8, edc_bit_errors=0)


def probe_words(command, psn, user):
    raw = subprocess.check_output([*command, str(psn)], input=user)
    ldc = np.frombuffer(raw, np.uint8).reshape(496, 152)
    row, col = np.indices((248, 304))
    return ldc[2*row+col%2, (col//2-3*row)%152]


def forward(command, psn, user):
    # The all-frame API checks EDC, syndrome, DC, NRZI and frame order. Ask
    # separately for raw LDC so the requested bits can be checked as well.
    (stream, bis), signals, hashes = spectrum.encode(command, psn, user)
    words = probe_words(command, psn, user)
    require(not coding.syndromes(words).any(), 'Raw LDC syndrome')
    sectors = b''.join(coding.sector(user[i:i+2048]) for i in range(0, SIZE, 2048))
    require(np.array_equal(words[:216].T.ravel() ^ stream, np.frombuffer(sectors, np.uint8)),
            'Raw LDC systematic mismatch')
    return stream, bis, words, signals, hashes


def metrics(ref, signals, control):
    frames = ref.reshape(-1, 1932)
    varied = frames.any(axis=1) & ~frames.all(axis=1)
    centered = frames - frames.mean(axis=1, keepdims=True)
    covariance = (centered*signals[0].reshape(frames.shape)).sum(axis=1)
    result = dict(cells=len(ref), high_cells=int(ref.sum()),
                  constant_frames=int((~varied).sum()),
                  nonpositive_edge_frames=int((varied & (covariance <= 0)).sum()))
    if not ref.any() or ref.all():
        return dict(result, correlation=None, reason='constant mask')
    # Choose the strongest AC bin of the mask alone, not of either output.
    phasors = np.fft.rfft(ref)
    k = int(np.argmax(abs(phasors[1:len(ref)//10+1])))+1
    result['mask_bin'] = k
    for name, pair in [('design', signals), ('random', control)]:
        result[name] = {}
        for key, x in zip(('edges', 'levels'), pair):
            m = spectrum.measure(x, ref)
            z = 2*np.fft.rfft(x)[k]/len(x)
            m['signed_at_mask_bin'] = float((z*np.conj(phasors[k])/abs(phasors[k])).real) if phasors[k] else None
            result[name][key] = m
    return result


def diagnose(plate, info, rub, user, command):
    psn = BASE+32*rub
    target = request(plate, rub, info)
    stream, bis, words, signals, hashes = forward(command, psn, user)
    require(np.all(stream.reshape(32, 2052) == bulk.stream(rub)), 'Address mask')
    source = check_source(user, target, stream, words)
    _, meta, random_signals, control = spectrum.baseline(command, psn)
    require(np.array_equal(meta[0], stream) and np.array_equal(meta[1], bis), 'Control metadata')
    ref = sample(plate, rub, 2760.5+np.arange(spectrum.N))
    split = 432*1932
    spans = {name: metrics(ref[s], signals[:, s], random_signals[:, s]) for name, s in
             [('all', slice(None)), ('systematic', slice(split)), ('parity', slice(split, None))]}
    corrupt = bytes([user[0] ^ 1])+user[1:]
    changed = probe_words(command, psn, corrupt)
    require(not np.array_equal(changed[216:], words[216:]), 'Corrupt parity unchanged')
    return dict(rub=rub, psn=psn, source=source, hashes=hashes, random=control,
                corrupt_parity_changed=True, spans=spans)


def locations(p, run, args):
    units = range(run['first'], run['stop'])
    require(args.random > 0 and all(i in units for i in args.sample), 'Sample range')
    selected = {units[0], units[-1], *args.sample}
    selected.update(random.Random(args.seed).sample(units, min(args.random, len(units))))
    seams = []
    for i in range(p['bands']+1):
        s = length(p, p['first_turn']+p['tracks']*i)
        rub = int(s//UNIT)
        if rub in units:
            seams.append(dict(boundary=i, rub=rub, offset_T=float(s-rub*UNIT)))
        selected.update(j for j in (rub-1, rub, rub+1) if j in units)
    return sorted(selected), seams


def verify(plate, run, args):
    path, digest = inspect_image(args.output, run)
    command = [args.dotnet, args.probe]
    info = run['patterns']
    require(bulk.digest(args.probe) == info['probe_sha256'], 'Spectrum probe mismatch')
    selected, seams = locations(plate.params, run, args)
    with path.open('rb') as f:
        for rub in selected:
            f.seek((rub-run['first'])*SIZE)
            user = f.read(SIZE)
            require(len(user) == SIZE, 'Short RUB')
            print(json.dumps(diagnose(plate, info, rub, user, command), allow_nan=False), flush=True)
    return dict(sha256=digest, sampled=selected, seams=seams, seed=args.seed,
                references='Separate software probe; synthetic 420T diagnostic is not the image',
                synthetic_420T=parity.experiment(command, BASE+32*selected[0]))
