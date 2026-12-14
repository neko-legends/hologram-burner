import numpy as np
import pytest

from hologram import channel, recording


def test_dc_exact_finite_codebook():
    # Two reversible, even-parity words for testing the selector, NOT 17PP.
    source = np.zeros(1240, np.uint8)
    candidates = [np.zeros(28, np.uint8), np.ones(28, np.uint8)]
    messages = [channel.insert_dc(source, c) for c in candidates]
    words = [np.tile(np.array(block, np.uint8), 317) for block in
             ([1, 0, 1, 0, 0, 0], [1, 0, 0, 1, 0, 0])]
    enc = {x.tobytes(): y for x, y in zip(messages, words)}
    dec = {y.tobytes(): x for x, y in zip(messages, words)}

    def select(options):
        return channel.select_dc(source, options, lambda x: enc[x.tobytes()],
                                 lambda y: dec[y.tobytes()], 1)

    assert select(candidates[:1])[0] == (634, 634)
    for options in (candidates, candidates[::-1]):
        score, control, levels = select(options)
        assert score == (3, 0)
        np.testing.assert_array_equal(control, candidates[1])
        np.testing.assert_array_equal(levels, np.tile([1, 1, 1, 0, 0, 0], 317))
    with pytest.raises(ValueError, match='No DC'):
        select([])
    dec[words[0].tobytes()] = messages[1]
    with pytest.raises(ValueError, match='decoded'):
        select(candidates)
    words[0][-4] = 0
    with pytest.raises(ValueError, match='Parity'):
        select(candidates)


def test_strip_address_and_order():
    rub, psn, arc = recording.locate([-32.35, 29.72], 0)
    assert (rub, psn) == (185682, 0x6AAA40)
    assert arc == pytest.approx(46.001307875, abs=1e-7)
    area = recording.region(np.ones(537, bool), arc)
    assert list(area) == [317, 318]
    assert sum(len(v[0]) for v in area.values()) == 1731
    order = recording.permutation()
    channel.validate_order(order)
    assert order[0, 0] == 0 and order[1, 0] == 1 and order[2, 0] == 310
    assert order[432, 0] // 304 == 216


def test_constrain_skips_reserved_bytes_and_preserves_neighbors():
    # Sector 0 EDC begins at column 9, row 104 (2048 = 9*216 + 104).
    order = recording.permutation()
    row, j = np.argwhere(order == 104*304 + 9)[0]
    area = {0: ([0, 7, 38*8], [True]*3, None, None),
            row: ([channel.LDC[j]*8], [True], None, None),
            432: ([0], [True], None, None)}
    stream = np.zeros(65664, np.uint8)
    stream[0] = 1
    user, constrained = recording.constrain(bytes(65536), stream, area)
    assert user == b'\x80' + bytes(65535)
    assert constrained == {0: [(0, True), (7, True)], row: [], 432: []}
