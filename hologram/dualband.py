"""Stationary north portrait: two scalar gratings at one logical site."""
from numbers import Integral, Real

import numpy as np

from . import optics


_EYES = np.array([[-32., 0., 530.], [32., 0., 530.]])
_MODEL = optics.Model(height=200., emitter=4., pupil=4.)


def _vector(values, size, name):
    if not isinstance(values, (tuple, list, np.ndarray)) or np.shape(values) != (size,):
        raise ValueError(f'{name} must be a vector of length {size}')
    return values


def _integer(value):
    if not isinstance(value, Integral) or isinstance(value, (bool, np.timedelta64)):
        raise ValueError('expected an integer')
    return int(value)


def _real(value, low, high, name):
    if (not isinstance(value, Real) or isinstance(value, (bool, np.timedelta64))
            or not low <= value <= high):
        raise ValueError(f'{name} must be finite and in [{low}, {high}]')
    return float(value)


def _point(xy):
    x, y = _vector(xy, 2, 'xy')
    point = np.array([_real(x, -16, 16, 'x'), _real(y, 24.5, 56.5, 'y')])
    if abs(point[0]) >= 16 or abs(point[1] - 40.5) >= 16:
        raise ValueError('xy must be strictly inside the north portrait')
    return point


def carriers(xy):
    """Return (left, right) × (tangent, radial) cycles/µm at xy in mm."""
    offsets = np.array([[5., 0., 0., 0., 0., 0.]])
    return optics.directions(_point(xy), _EYES, _MODEL, offsets)[:, 0] / .556


def mask(xy, address, step, pitch, active, duty):
    """Unmirrored binary site; step and pitch in µm, active and duty in rows."""
    freq = carriers(xy)
    band, tile, row, column = map(_integer, _vector(address, 4, 'address'))
    if min(band, tile) < 0 or row not in (0, 1) or column not in (0, 1):
        raise ValueError('invalid site address')
    step = _real(step, .36, .39, 'step')
    pitch = _real(pitch, .31, .33, 'pitch')
    counts = tuple(map(_integer, _vector(active, 2, 'active')))
    if any(n < 0 or n % 2 for n in counts) or sum(counts) > 288:
        raise ValueError('active rows must be nonnegative, even and fit the site')
    duty = _integer(duty)
    half = sum(counts) // 2
    if not half <= duty <= 288 - half:
        raise ValueError('duty incompatible with active rows')

    width = 268 + column
    radius = np.linalg.norm(np.asarray(xy, dtype=float)) * 1000
    angle = (np.arange(width) - (width - 1) / 2) * step / radius
    u = radius * np.sin(angle)
    sag = -2 * radius * np.sin(angle / 2)**2
    rng = np.random.default_rng([7351, band, tile, row, column])
    phases = rng.random(2)
    order = (0, 1) if rng.random() < .5 else (1, 0)
    result = np.zeros((288, width), dtype=np.uint8)
    start = duty - half
    result[:start] = 1
    for eye in order:
        n = counts[eye]
        if not n:
            continue
        ft, fr = freq[eye]
        t = (np.arange(n) - (n - 1) / 2)[:, None]
        phase = ft*u + fr*(sag + pitch*t) + .5*.28/n*t*t + phases[eye]
        # Rank across the whole sub-aperture, not separately per odd-width row.
        distance = np.abs(phase - np.rint(phase)).ravel()
        k = distance.size // 2
        result[start:start+n].flat[np.argpartition(distance, k)[:k]] = 1
        start += n
    return result
