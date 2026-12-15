import numpy as np
import pytest
from scipy.ndimage import gaussian_filter, shift

from hologram.stereo import match


def texture(shape=(96, 160)):
    return gaussian_filter(np.random.default_rng(17).normal(size=shape), 1.3)


def check_plane(result, region, expected):
    assert result.valid[region].mean() > .95
    errors = np.abs(result.disparity[region][result.valid[region]] - expected)
    assert np.quantile(errors, .95) < .15


@pytest.mark.parametrize('delta', [-4.35, 3.6])
def test_subpixel(delta):
    left = texture((350, 400))
    out = match(left, shift(left, (0, delta)))
    assert out.valid.dtype == bool
    assert all(field.shape == left.shape for field in out)
    assert np.array_equal(np.isfinite(out.disparity), out.valid)
    assert np.isnan(out.disparity[~out.valid]).all()
    check_plane(out, np.s_[8:-8, 26:-26], delta)
    assert np.isnan(out.score[:, :20]).all() and np.isnan(out.score[:, -20:]).all()
    assert np.isnan(out.score[:8]).all() and np.isnan(out.score[-8:]).all()
    assert not out.valid[:, :24].any() if delta < 0 else not out.valid[:, -23:].any()


def test_equal_with_gain_offset():
    left = texture()
    out = match(left, 3*left + 10, radius=5, max_shift=7)
    interior = np.s_[5:-5, 12:-12]
    check_plane(out, interior, 0)
    np.testing.assert_allclose(out.score[interior], 1, atol=1e-10)


def test_two_planes():
    left = texture()
    right = shift(left, (0, 5))
    right[48:] = shift(left, (0, -3))[48:]
    out = match(left, right)
    check_plane(out, np.s_[8:40, 25:-25], 5)
    check_plane(out, np.s_[56:-8, 25:-25], -3)


def test_ambiguous_and_weak():
    a = texture()
    for image in (np.ones_like(a), np.tile(a[:, :6], (1, 27)),
                  np.broadcast_to(np.arange(160) > 80, a.shape).astype(float)):
        assert not match(image, image).valid.any()
    a[:, :80] *= .001
    assert not match(a, a).valid[:, :72].any()


def test_missing_eye_and_occlusion():
    a = texture()
    blank = np.zeros_like(a)
    for left, right in ((a, blank), (blank, a)):
        assert not match(left, right).valid.any()
    b = a.copy()
    b[:, 45:115] = 0
    assert not match(a, b).valid[:, 65:95].any()
    assert not match(a, a[::-1, ::-1]).valid.any()


def test_reverse_ambiguity():
    # Two copies in the left search range compete for one right feature.
    left = texture()
    left[:, 85:94] = left[:, 67:76]
    right = np.zeros_like(left)
    right[:, 76:85] = left[:, 67:76]
    out = match(left, right, radius=4)
    np.testing.assert_allclose(out.score[4:-4, [71, 89]], 1)
    assert not out.valid[:, [71, 89]].any()


def test_invalid():
    a = texture()
    for bad in (a[1:], a[0], a[..., None], a[:0], a.astype(complex),
                np.full_like(a, np.nan), np.full_like(a, np.inf)):
        with pytest.raises(ValueError):
            match(a, bad)
    for key in ('radius', 'max_shift'):
        for value in (0, -1, True, 1.5):
            with pytest.raises(ValueError):
                match(a, a, **{key: value})
    assert not match(a, a, radius=100).valid.any()
