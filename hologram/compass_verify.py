"""Independent meridian reconstruction and sampled reference readback of Compass files."""
import json
import numpy as np

from . import bulk, channel, compass_train as train, master_verify as audit, parity, spectrum
from .bulk import BASE, SIZE, UNIT, require


def turn(p, s):
    lo, hi = 0, 1
    while audit.length(p, hi) <= s:
        hi *= 2
    while hi-lo > 1:
        mid = (lo+hi)//2
        if audit.length(p, mid) <= s:
            lo = mid
        else:
            hi = mid
    return lo


def quadrants(p, rub, offsets):
    # Physical data-side meridians encountered in clockwise order. Compare
    # against quadrature, not the writer's analytic primitive or turn finder.
    base = rub*UNIT
    n = turn(p, base)
    out = np.zeros(len(offsets), np.uint8)
    while audit.length(p, n) <= base+offsets[-1]:
        for degrees, after in ((315, 3), (225, 2), (135, 1), (45, 0)):
            s = audit.length(p, n+(360-degrees)/360)-base
            out[offsets > float(s)] = after
        n += 1
    return out


def request(plate, rub, pairs):
    b = np.arange(1240)
    dc = np.searchsorted(channel.DC-np.arange(28), b, side='right')
    centers = 2790+1932*np.arange(496)[:, None]+.75*(2*(b+dc)+1)
    labels = audit.sample(plate, rub, centers.ravel()).reshape(centers.shape)
    q = quadrants(plate.params, rub, centers.ravel()).reshape(centers.shape)
    patterns = np.array([[np.resize(np.array(list(s), np.uint8), 1240) for s in pair]
                         for pair in pairs])
    frame = np.packbits(patterns[q, (~labels).astype(int), b], axis=1)
    row, col = np.indices((248, 304))
    slot = (col//2-3*row) % 152
    return frame[2*row+col%2, slot+slot//38]


def regions(p, rub, ref, signals, random):
    q = quadrants(p, rub, 2760.5+np.arange(spectrum.N))
    split = 432*1932
    cuts = sorted({0, split, len(q), *(np.flatnonzero(np.diff(q))+1).tolist()})
    result = []
    for a, b in zip(cuts, cuts[1:]):
        mask = ref[a:b]
        record = dict(quadrant=int(q[a]), span='systematic' if a < split else 'parity',
                      first_T=2760+a, cells=b-a, high_cells=int(mask.sum()))
        if b-a >= 10:
            target = mask if mask.any() and not mask.all() else None
            record.update(design=spectrum.compare(signals[:, a:b], target),
                          random=spectrum.compare(random[:, a:b], target))
            # A contiguous arc here is one-dimensional. Do not treat it as
            # independent radial evidence; that requires a stack of turns.
            length_um = (b-a)*p['bit_nm']*.001
            for name in ('design', 'random'):
                for m in record[name].values():
                    m['low_peak_cycles_per_um'] = m['low_peak_bin']/length_um
        else:
            record['reason'] = 'No AC bin through 0.1/T'
        result.append(record)
    return result


def diagnose(plate, pairs, rub, user, command):
    psn = BASE+32*rub
    target = request(plate, rub, pairs)
    stream, bis, words, signals, hashes = audit.forward(command, psn, user)
    require(np.all(stream.reshape(32, 2052) == bulk.stream(rub)), 'Address mask')
    source = audit.check_source(user, target, stream, words)
    _, meta, random, control = spectrum.baseline(command, psn)
    require(np.array_equal(meta[0], stream) and np.array_equal(meta[1], bis), 'Control metadata')
    ref = audit.sample(plate, rub, 2760.5+np.arange(spectrum.N))
    spans = {name: audit.metrics(ref[s], signals[:, s], random[:, s])
             for name, s in dict(all=slice(None), **train.SPANS).items()}
    changed = audit.probe_words(command, psn, bytes([user[0]^1])+user[1:])
    require(not np.array_equal(changed[216:], words[216:]), 'Corrupt parity unchanged')
    return dict(rub=rub, psn=psn, source=source, hashes=hashes, random=control,
                corrupt_parity_changed=True, spans=spans,
                regions=regions(plate.params, rub, ref, signals, random)), np.vstack((ref, signals, random))


def locations(p, run, args):
    selected, seams = audit.locations(p, run, args)
    selected = set(selected)
    left, right = run['first']*UNIT, run['stop']*UNIT
    start = max(p['first_turn'], turn(p, left))
    end = min(p['first_turn']+p['tracks']*p['bands'], turn(p, right)+1)
    middle = (start+end)//2
    patches = {}
    # 32 adjacent turns at the four cardinal directions. Also sample the
    # intervening meridians, including both units if a crossing hits a link.
    for n in range(max(start, middle-16), min(end, middle+16)):
        for q in range(4):
            center = n+(-q % 4)/4
            s = audit.length(p, center)
            rub = int(s//UNIT)
            local = float(s-rub*UNIT)
            if left <= s < right and 2760+1321 <= local <= 2760+spectrum.N-1321:
                patches.setdefault(rub, []).append((q, center, local))
                selected.add(rub)
            if middle-2 <= n <= middle+2:
                cross = audit.length(p, center+.125)
                if left <= cross < right:
                    selected.update(r for r in (int(cross//UNIT), int((cross-2760)//UNIT),
                                                int((cross+2760)//UNIT)) if left <= r*UNIT < right)
    return sorted(selected), seams, patches


def patch(p, center, local, signals):
    idx = int(local)+np.arange(-1320, 1321)
    delta = idx+.5-local
    r = p['u']+p['v']*center
    g = p['v']/(2*np.pi)
    phi = delta/r
    for _ in range(3):
        phi -= (phi*np.hypot(r+.5*g*phi, g)-delta)/np.hypot(r+g*phi, g)
    radius = (r+g*phi)*p['bit_nm']*.001
    return radius*np.sin(phi), radius*np.cos(phi), signals[:, idx-2760]


def carriers(rows):
    u, v, values = map(np.array, zip(*rows))
    v -= v.mean()
    x = values-values.mean(axis=(0, 2), keepdims=True)
    names = ('mask', 'edges', 'levels', 'random_edges', 'random_levels')
    scores = []
    for radial, tangent in ((-.768, 0), (-.768, .12), (-.768, -.12), (0, .12)):
        z = np.exp(-2j*np.pi*(radial*v+tangent*u))
        amp = abs((x*z[:, None, :]).mean(axis=(0, 2)))
        scores.append(dict(radial=radial, clockwise=tangent, amplitude=dict(zip(names, amp.tolist()))))
    return dict(rows=len(rows), width_T=u.shape[1], cycles_per_um=scores)


def verify(plate, run, args):
    train.pin(args.probe)
    path, digest = audit.inspect_image(args.output, run)
    command = [args.dotnet, args.probe]
    selected, seams, patches = locations(plate.params, run, args)
    rows = {q: dict(all=[], systematic=[], parity=[]) for q in range(4)}
    transitions = set()
    covered = set()
    with path.open('rb') as f:
        for rub in selected:
            f.seek((rub-run['first'])*SIZE)
            user = f.read(SIZE)
            require(len(user) == SIZE, 'Short RUB')
            record, signals = diagnose(plate, run['patterns']['pairs'], rub, user, command)
            groups = record['regions']
            covered.update((x['quadrant'], x['span']) for x in groups)
            transitions.update((a['quadrant'], b['quadrant']) for a, b in zip(groups, groups[1:])
                               if a['quadrant'] != b['quadrant'])
            record['patches'] = patches.get(rub, [])
            for q, center, local in record['patches']:
                row = patch(plate.params, center, local, signals)
                rows[q]['all'].append(row)
                # A window spanning the systematic/parity seam stays in all only.
                split = 2760+432*1932
                if int(local)+1320 < split:
                    rows[q]['systematic'].append(row)
                elif int(local)-1320 >= split:
                    rows[q]['parity'].append(row)
            print(json.dumps(record, allow_nan=False), flush=True)
    if run['scope'] == 'full simulation':
        require(transitions == {(0, 3), (3, 2), (2, 1), (1, 0)} and len(covered) == 8 and
                all(len(r['all']) >= 2 for r in rows.values()), 'Incomplete Compass sampling')
    return dict(sha256=digest, sampled=selected, seams=seams, seed=args.seed,
                transitions=sorted(transitions), covered=sorted(covered),
                patches={q: {name: carriers(group) for name, group in r.items() if group}
                         for q, r in rows.items() if r['all']},
                references='Software only; synthetic original 420T diagnostic is not the image',
                synthetic_420T=parity.experiment(command, BASE+32*selected[0]))
