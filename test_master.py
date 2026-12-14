"""Small software-only master fixtures; external probe invocation in docs/master.md."""
import json
from hashlib import sha256
import math
from types import SimpleNamespace

import numpy as np
import pytest

from hologram import bulk, coding, master as m, master_verify as v, spectrum


PAIR = dict(high_bits='010011101111010101010001101', low_bits='0010')


def plate(tmp_path):
    root = tmp_path / 'plate'
    root.mkdir()
    p = dict(version=1, u=26000, v=1500, bit_nm=1000, first_turn=0, bands=2, tracks=10,
             samples=53, seed=42, handedness=-1, sectors=32*6, rows=[])
    rng = np.random.default_rng(42)
    for i in range(2):
        tiles = round(math.tau*(26000+1500*(5+10*i))/265)
        file = root / f'band-{i:04d}.npy'
        np.save(file, np.packbits(rng.integers(2, size=(tiles, 10, 53), dtype=np.uint8), axis=-1))
        p['rows'].append(dict(band=i, tiles=tiles, sha256=sha256(file.read_bytes()).hexdigest()))
    (root / 'plate.json').write_bytes(m.canonical(p))
    return bulk.Plate(root)


def test_matrix(tmp_path):
    p = plate(tmp_path)
    writer = m.Writer(p, PAIR)
    for n in range(21):
        assert abs(p.arc(n)-v.length(p.params, n)) < 1e-8
    for rub in (0, 2, 5):
        target = v.request(p, rub, PAIR)
        assert np.array_equal(writer.target(rub), target)
        stream = np.tile(bulk.stream(rub), 32)
        user = m.parity.encode(target, stream)
        data = np.frombuffer(b''.join(coding.sector(user[i:i+2048]) for i in range(0, 65536, 2048)), np.uint8)
        words = (data ^ stream).reshape(304, 216).T
        words = np.vstack((words, coding.product(coding.parity_map(), words)))
        result = v.check_source(user, target, stream, words)
        assert 0 < result['systematic_bit_errors'] < result['systematic_bits']
        if rub == 5:
            # All parity centers past the plate: repeated LOW has even pair parity.
            assert v.length(p.params, 20) < 5*962136 + 432*1932
            assert result['relaxed'] == []
            r, c, bit = 216, 9, 1
        else:
            assert result['relaxed']
            r, c, bit = result['relaxed'][0]
        words[r, c] ^= bit
        with pytest.raises(ValueError, match='relaxation'):
            v.check_source(user, target, stream, words)


def test_full_and_resume(tmp_path):
    p = plate(tmp_path)
    run = m.parameters(p, PAIR, 0, 6, 2)
    assert run['scope'] == 'full simulation'
    out = tmp_path / 'image'
    first = m.build(p, run, out, 2)
    file, digest = v.inspect_image(out, run)
    assert file.stat().st_size == 6*65536 and first['sha256'] == digest
    assert v.locations(p.params, run, SimpleNamespace(random=1, sample=[4], seed=1))[0] == list(range(6))
    with pytest.raises(ValueError, match='Output exists'):
        m.build(p, run, out, 1)
    out.rename(tmp_path / 'published')
    parts = tmp_path / 'image.parts'
    (parts / 'rub-00000002').rename(tmp_path / 'missing')
    with pytest.raises(ValueError, match='Different run'):
        m.build(p, dict(run, chunk=3), out, 1)
    resumed = m.build(p, run, out, 1)
    assert resumed['resumed'] == 2 and resumed['sha256'] == digest
    assert (out / 'manifest.json').read_bytes() == (tmp_path / 'published/manifest.json').read_bytes()
    out.rename(tmp_path / 'second')
    bad = parts / 'rub-00000000/user.bin'
    bad.write_bytes(bytes(bad.stat().st_size))
    with pytest.raises(ValueError, match='checksum'):
        m.build(p, run, out, 1)
    assert not out.exists()
    (parts / 'rub-99999999').mkdir()
    with pytest.raises(ValueError, match='Unexpected'):
        m.build(p, run, out, 1)


def test_coverage_and_tamper(tmp_path):
    p = plate(tmp_path)
    run = m.parameters(p, PAIR, 1, 3, 2)
    assert run['scope'] == 'partial demo'
    out = tmp_path / 'demo'
    m.build(p, run, out, 1)
    file, _ = v.inspect_image(out, run)
    meta = out / 'manifest.json'
    good = json.loads(meta.read_bytes())
    a, b = good['chunks']
    assert (a['psn'], a['sector'], b['offset'], b['units']) == (1048608, 32, 131072, 1)
    for chunks in ([a], [a, a], [b, a], [a, b, b]):
        meta.write_bytes(m.canonical(dict(good, chunks=chunks)))
        with pytest.raises(ValueError):
            v.inspect_image(out, run)
    meta.write_bytes(m.canonical(good))
    for key in ('plate_sha256', 'patterns', 'first'):
        with pytest.raises(ValueError):
            v.inspect_image(out, dict(run, **{key: None}))
    data = file.read_bytes()
    file.write_bytes(bytes([data[0]^1])+data[1:])
    with pytest.raises(ValueError, match='checksum'):
        v.inspect_image(out, run)
    file.write_bytes(data[:-1])
    with pytest.raises(ValueError, match='length'):
        v.inspect_image(out, run)
    for args in [(-1, 1, 1), (0, 7, 1), (0, 1, 0), (0, 0, 1)]:
        with pytest.raises(ValueError, match='range'):
            m.parameters(p, PAIR, *args)
    p.params['bit_nm'] = 995
    with pytest.raises(ValueError, match='annulus'):
        m.parameters(p, PAIR, 0, 6, 1)
    p.params['sectors'] = 32
    with pytest.raises(ValueError, match='spiral'):
        m.parameters(p, PAIR, 0, 1, 1)


def test_aliases(tmp_path):
    p = plate(tmp_path)
    run = m.parameters(p, PAIR, 1, 1, 1)
    link = tmp_path / 'link'
    link.symlink_to(tmp_path)
    for out in (link, link / 'demo', tmp_path / '..' / 'demo', p.root / 'demo'):
        with pytest.raises(ValueError):
            m.build(p, run, out, 1)
    out = tmp_path / 'demo'
    out.mkdir()
    with pytest.raises(FileExistsError):
        m.publish(p.root, out)
    assert p.root.exists()
    (tmp_path / 'alias').hardlink_to(p.root / 'band-0000.npy')
    with pytest.raises(ValueError, match='alias'):
        m.parameters(p, PAIR, 1, 1, 1)


def test_proxy_contract(tmp_path):
    pool = spectrum.candidates()
    order = sorted(pool, key=lambda s: (s == PAIR['high_bits']) - (s == PAIR['low_bits']))
    pairs = [[h, l] for h in order[-3:] for l in order[:3]]
    scores = [float([h, l] == [PAIR['high_bits'], PAIR['low_bits']]) for h, l in pairs]
    trials = [dict(psn=psn, stats=[dict(edges=dict(mean=order.index(s)/64)) for s in pool],
                   pair_stats=[dict(edges=dict(signed=x)) for x in scores]) for psn in spectrum.TRAIN]
    training = dict(candidates=pool, pairs=pairs, scores=scores, trials=trials)
    passed = dict(edges=True, levels=False)
    cases = {k: dict(edges=dict(amplitude=.001), levels=dict(amplitude=.001))
             for k in ('flat_high', 'flat_low', 'random', 'wrong')}
    cases['grating'] = dict(edges=dict(signed=.1), levels=dict(signed=0))
    held = [dict(psn=x, passed=passed, cases=cases) for x in spectrum.HELD]
    control = dict(edges=dict(low_correlation=0), levels=dict(low_correlation=0))
    strips = [dict(psn=i, track=i, passed=passed, random=control,
                   design=dict(edges=dict(low_correlation=.5), levels=dict(low_correlation=0)))
              for i in (71, 72, 73)]
    a = dict(**PAIR, indexing=m.INDEX, period_T=420, passed=passed, thresholds=spectrum.GATES,
             training=training, held=held, strips=strips, patch_sha256='1'*64, probe_sha256='2'*64)
    file = tmp_path / 'results.json'
    file.write_bytes(m.canonical(a))
    assert m.patterns(file)['passed'] == passed
    for change in [dict(indexing='compact'), dict(period_T=210), dict(passed=dict(edges=True, levels=True)),
                   dict(high_bits='1'), dict(held=[]), dict(thresholds={})]:
        file.write_bytes(m.canonical(dict(a, **change)))
        with pytest.raises(ValueError):
            m.patterns(file)
    cases['grating']['edges']['signed'] = .001
    file.write_bytes(m.canonical(a))
    with pytest.raises(ValueError, match='Held gate'):
        m.patterns(file)
