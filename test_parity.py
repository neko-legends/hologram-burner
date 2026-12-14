"""Independent forward checks, without a reference installation."""
import numpy as np
import pytest

from hologram import coding, parity, recording


def reencode(user, stream):
    assert isinstance(user, bytes) and len(user) == 65536
    raw = b''.join(coding.sector(user[i:i+2048]) for i in range(0, len(user), 2048))
    frames = np.frombuffer(raw, np.uint8).reshape(32, 2052)
    data = (frames ^ stream.reshape(-1, 2052)).reshape(304, 216).T
    words = np.vstack((data, coding.product(coding.parity_map(), data)))
    assert not coding.syndromes(words).any()
    return words


def test_layout():
    _, _, pivots, active, _ = parity._plan()
    eligible = np.zeros((16, 4104), bool)
    eligible[:, pivots] = eligible[:, active] = True
    assert not eligible.reshape(32, 2052)[:, 2048:].any()
    slots = eligible.reshape(304, 216).T.ravel()[recording.permutation()[:432]]
    assert set(slots.sum(axis=1)) == {16, 24}
    assert not (slots & np.roll(slots, 1, axis=1)).any()


@pytest.mark.parametrize('length', [2052, 65664])
def test_random(length):
    rng = np.random.default_rng(length)
    target = rng.integers(256, size=(304, 248), dtype=np.uint8).T
    stream = rng.integers(256, size=length, dtype=np.uint8)
    target.flags.writeable = stream.flags.writeable = False
    user, relaxed = parity.compensate(target, stream)
    words = reencode(user, stream)
    expected = target.copy()
    for row, col, bit in relaxed:
        assert 216 <= row < 248 and bit.bit_count() == 1
        expected[row, col] ^= bit
    assert np.array_equal(expected[216:], words[216:])
    for i in range(16):
        cols = slice(19*i, 19*(i+1))
        mask = stream if length == 2052 else stream[4104*i:4104*(i+1)]
        odd = int(np.unpackbits(target[216:, cols]).sum()) % 2
        if length != 2052:
            odd ^= int(np.unpackbits(mask).sum()) % 2
        assert sum(col//19 == i for _, col, _ in relaxed) == odd
    changed = (words[:216] != target[:216]).T.reshape(32, 2052)
    assert not changed[:, 2048:].any()
    counts = (words != target).ravel()[recording.permutation()].sum(axis=1)
    assert counts[:432].min() > 0 and counts.max() <= 24
    assert counts[432:].max() <= 1
    assert parity.encode(words, stream) == user
    if length == 2052:
        assert parity.encode(target, np.tile(stream, 32)) == user


def test_global_even_does_not_imply_pair_even():
    target = np.zeros((248, 304), np.uint8)
    stream = np.zeros(65664, np.uint8)
    assert parity.compensate(target, stream) == (bytes(65536), ())
    target[217, 0] = 128
    stream[4104] = 4
    user, relaxed = parity.compensate(target, stream)
    assert [col//19 for _, col, _ in relaxed] == [0, 1]
    assert np.unpackbits(reencode(user, stream)[216:] ^ target[216:]).sum() == 2
    stream[4104] = 0
    assert len(parity.compensate(target, stream).relaxed) == 1
    target[217, 18] = 1
    user, relaxed = parity.compensate(target, stream)
    assert not relaxed
    assert np.array_equal(reencode(user, stream)[216:], target[216:])


def test_input_contract():
    target = np.zeros((248, 304), np.uint8)
    stream = np.zeros(2052, np.uint8)
    for t, s in [(target.T, stream), (target.astype(int), stream),
                 (target, stream[:-1]), (target, stream.astype(float))]:
        with pytest.raises(ValueError):
            parity.encode(t, s)


def test_grating_phase_and_controls():
    # First body starts at 2790T (LOW); b=98 is just inside the next HIGH.
    target = parity._grating()
    source = np.unpackbits(target.ravel()[recording.permutation()[0]])
    assert ''.join(map(str, source[:32])) == '0010'*8
    assert ''.join(map(str, source[96:100])) == '0010'[0:2] + '010011101111010101010001101'[17:19]
    assert ''.join(map(str, source[108:135])) == '010011101111010101010001101'
    t = 2760 + np.arange(496*1932) + .5
    edges = (t % 420 < 210).reshape(496, 1932)
    for lo, hi in [(0, 432), (432, 496)]:
        assert parity._tone(edges, lo, hi)['signed'] == pytest.approx(2/np.pi, abs=1e-5)
        assert parity._tone(~edges, lo, hi)['min_frame'] < 0
        assert parity._tone(np.ones_like(edges), lo, hi)['amplitude'] < 1e-12
