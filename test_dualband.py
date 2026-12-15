"""Portable checks of one sampled site, not an encoded channel."""
import numpy as np
import pytest
from scipy.stats import qmc

from hologram import optics
from hologram.dualband import carriers, mask


CENTER = (0., 40.5)
SITE = dict(xy=CENTER, address=(4, 7, 0, 1), step=.3725, pitch=.319717,
            active=(40, 80), duty=144)


@pytest.mark.parametrize('column', [0, 1])
@pytest.mark.parametrize('active,duty', [((0, 0), 0), ((0, 0), 288), ((0, 0), 37),
                                         ((2, 0), 1), ((0, 288), 144), ((144, 144), 144),
                                         ((40, 80), 60), ((40, 80), 228), ((40, 80), 144)])
def test_budget(column, active, duty):
    address = np.array([4, 7, 0, column])
    data = mask(CENTER, address, .3725, .319717, np.array(active), np.int64(duty))
    width = 268 + column
    assert data.shape == (288, width) and data.dtype == np.uint8
    assert data.max() <= 1 and data.sum() == duty * width
    start = duty - sum(active)//2
    assert data[:start].all()
    rng = np.random.default_rng([7351, *address])
    if rng.random(3)[2] >= .5:
        active = active[::-1]
    for n in active:
        assert data[start:start+n].sum() == n * width // 2
        start += n
    assert not data[start:].any()


def test_local_seed():
    before = np.random.get_state()
    data = mask(**SITE)
    for address in [(5, 7, 0, 1), (4, 8, 0, 1), (4, 7, 1, 1)]:
        assert not np.array_equal(data, mask(**(SITE | dict(address=address))))
    np.testing.assert_array_equal(data, mask(**SITE))
    np.testing.assert_equal(before, np.random.get_state())


@pytest.mark.parametrize('xy', [(16, 40), (-16, 40), (0, 24.5), (0, 56.5), (0, -40),
                                (True, 40), (0, np.inf), (np.nan, 40), ('0', 40),
                                (1j, 40), [0], [[0, 40]], None])
def test_invalid_position(xy):
    with pytest.raises(ValueError):
        carriers(xy)
    with pytest.raises(ValueError):
        mask(**(SITE | dict(xy=xy)))


@pytest.mark.parametrize('field,values', [
    ('address', [(-1, 0, 0, 0), (1, -1, 1, 0), (0, 0, 2, 0), (0, 0, 0, -1),
                 (0, 0, 0, 2), (1., 2, 0, 0), (1, 2, False, 0), (1, 2, 0), [[1, 2, 0, 0]]]),
    ('active', [(1, 1), (0, 3), (-2, 2), (290, 0), (144, 146), (0, 2.), (False, 0),
                (0, np.nan), (0,), [[0], [0]], (np.uint8(200), np.uint8(100))]),
    ('step', [.359, .391, np.inf, np.nan, True, [.3725], '.3725', .3725+0j]),
    ('pitch', [.309, .331, -1, np.nan, False, np.array(.32), '.32', np.timedelta64(1, 's')]),
    ('duty', [-1, 289, 59, 229, 144., np.bool_(True), np.inf, '144', [144]]),
])
def test_invalid_arguments(field, values):
    for value in values:
        with pytest.raises(ValueError):
            mask(**(SITE | {field: value}))


def test_centered_source_degeneracy():
    # At x=0 tangent points left. Moving the source right subtracts from both ft.
    y = CENTER[1]
    eyes = np.array([[-32., 0., 530.], [32., 0., 530.]])
    centered = optics.directions(np.array(CENTER), eyes, optics.Model(height=200), np.zeros((1, 6)))
    symmetric = centered[:, 0, 0] / .556
    assert abs(symmetric[0]) == abs(symmetric[1])
    shifted = carriers(CENTER)
    assert shifted.shape == (2, 2)
    np.testing.assert_allclose(shifted[:, 0], symmetric - 5/np.linalg.norm([5, y, 200])/.556)
    assert abs(shifted[1, 0]) > 2 * abs(shifted[0, 0])
    assert shifted[0, 1] == shifted[1, 1] < 0


def test_quadratic_phase():
    # Check the selected half by cosine rank, using an independent arc formula.
    rows = mask(**(SITE | dict(active=(0, 288))))
    radius = CENTER[1]*1000
    angle = np.arange(-134, 135)*SITE['step']/radius
    t = np.arange(288)[:, None] - 143.5
    ft, fr = carriers(CENTER)[1]
    phase = ft*radius*np.sin(angle) + fr*(radius*(np.cos(angle)-1) + SITE['pitch']*t)
    phase += .14*t**2/288 + np.random.default_rng([7351, *SITE['address']]).random(2)[1]
    score = np.cos(2*np.pi*phase)
    assert score[rows == 1].min() >= score[rows == 0].max()


def _response(xy):
    # Joint uniform-area emitter/pupil disks (4 mm diameters), flat white light
    # 400–700 nm with a Gaussian visual weight. Same Sobol rays for both masks.
    a, b, c, d, l = qmc.Sobol(5, seed=441193).random_base2(10).T

    def disk(r, angle):
        theta = 2*np.pi*angle
        return 2*np.sqrt(r[:, None])*np.column_stack((np.cos(theta), np.sin(theta), np.zeros_like(r)))

    offsets = np.hstack((disk(a, b), disk(c, d)))
    offsets[:, 0] += 5
    wave = .4 + .3*l
    weights = np.exp(-.5*((wave - .556)/.045)**2)
    eyes = np.array([[-32., 0., 530.], [32., 0., 530.]])
    rays = optics.directions(np.array(xy), eyes, optics.Model(height=200), offsets)
    freq = rays / wave[None, :, None]
    data = np.stack([mask(**(SITE | dict(xy=xy, active=counts))) for counts in [(104, 0), (0, 104)]])
    data = data - .5  # remove site DC at duty 144
    width = data.shape[-1]
    radius = np.linalg.norm(xy)*1000
    angle = (np.arange(width) - (width-1)/2)*SITE['step']/radius
    coords = np.stack((radius*np.sin(angle), radius*(np.cos(angle)-1)))
    # Direct curved-row DFT. A constant radial shift per row changes only
    # phase; square before summing rows so there are no cross-row terms.
    response = []
    for eye in freq:
        kernel = np.exp(-2j*np.pi*(eye @ coords)) / width
        power = abs(data @ kernel.T)**2
        response.append(np.average(power.mean(axis=1), axis=1, weights=weights))
    return np.array(response)


@pytest.mark.parametrize('xy', [CENTER, (-12., 32.), (12., 49.)])
def test_white_light_selectivity(xy):
    response = _response(xy)
    intended = response.diagonal()
    opposite = response[:, ::-1].diagonal()
    assert np.all(opposite > 0)
    assert np.all(intended >= 3 * opposite), response
