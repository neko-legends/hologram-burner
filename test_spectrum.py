import numpy as np
import pytest

from hologram import recording, spectrum as sp


@pytest.mark.parametrize('bits', ['', '01x', '0'*33, 1])
def test_invalid_pattern(bits):
    with pytest.raises(ValueError, match='binary digits'):
        sp.pattern(bits)


def test_frame_phase_and_reserved_slots():
    high, low = '100', '011'
    targets = sp.grating(0, 433, (high, low))
    for i in (0, 1, 431, 432):
        centers = sp.channel.Spiral().source_arcs(i)*1000/sp.channel.Spiral.T - 2760
        expected = [int((high if x % 420 < 210 else low)[b % 3]) for b, x in enumerate(centers)]
        np.testing.assert_array_equal(targets[i], expected)
    base = bytes([0x65])*65536
    stream = np.arange(65664).astype(np.uint8)
    targets[1][:42] = 0
    partial = targets[1].astype(int)
    partial[:41] = -1
    targets[1] = partial
    user, wanted = sp.payload(base, stream, targets)
    area = {i: (np.flatnonzero(x >= 0), x[x >= 0], None, None) for i, x in targets.items()}
    expected, assigned = recording.constrain(base, stream, area)
    assert user == expected and user != base
    assert (wanted >= 0).sum() == sum(map(len, assigned.values()))
    assert (wanted[432] == -1).all()
    assert (wanted[:, 304:312] == -1).all()
    assert (wanted[1, :41] == -1).all()
    with pytest.raises(ValueError, match='source target'):
        sp.payload(base, stream, {0: np.full(1240, 2)})


@pytest.mark.parametrize('size', [2685, 9660])
def test_parseval_and_band_split(size):
    angle = 2*np.pi*np.arange(size)/size
    x = 3 + np.cos(12*angle) + 2*np.cos(1000*angle)
    result = sp.measure(x)
    assert result['low_peak_bin'] == 12
    assert result['low_power'] == pytest.approx(.5)
    assert result['upper_power'] == pytest.approx(2)
    assert sp.spectrum(x).sum() == pytest.approx(x.var())
    with pytest.raises(ValueError, match='nonconstant'):
        sp.measure(x, np.ones(size, bool))


def test_frequency_phase_and_control_rejection():
    ref = sp.square(9660)
    wrong = np.arange(len(ref)) % 210 < 105
    def results(x):
        return sp.compare(np.stack([x, ~x]), ref, True)
    cases = {'grating': results(ref), 'wrong': results(wrong), 'flat': results(np.zeros_like(ref))}
    assert cases['grating']['edges']['amplitude'] == pytest.approx(2/np.pi, rel=.0001)
    assert cases['wrong']['edges']['amplitude'] < 1e-12
    assert sp.passes(cases, 'edges') and not sp.passes(cases, 'levels')
    assert not sp.passes(dict(cases, random=results(ref)), 'edges')
    assert not sp.passes(dict(cases, grating=results(wrong)), 'edges')
