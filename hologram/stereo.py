"""Local horizontal correspondence on a common rectified pixel grid."""
from typing import NamedTuple

import numpy as np
from scipy.ndimage import uniform_filter


class Match(NamedTuple):
    disparity: np.ndarray
    valid: np.ndarray
    score: np.ndarray


def _image(a):
    a = np.asarray(a)
    if a.ndim != 2 or not a.size or a.dtype.kind not in 'iuf' or not np.isfinite(a).all():
        raise ValueError('expected a nonempty finite real luminance image')
    # Scale before subtracting to avoid overflow even for extreme finite values.
    scale = max(abs(a.min().item()), abs(a.max().item()))
    a = a.astype(np.result_type(a.dtype, np.float64))
    if scale:
        a /= scale
    a = np.asarray(a, dtype=float)
    a -= a.min()
    if a.max():
        a /= a.max()
    return a


def _features(a, r):
    n = 2*r + 1
    mean = uniform_filter(a, n)
    var = uniform_filter(a*a, n) - mean*mean
    # Reject one-dimensional edges. Both diagonal differences in each 2x2
    # cell stay inside the window: even filter spans [-r, r-1].
    u = a[1:, 1:] - a[:-1, :-1]
    v = a[1:, :-1] - a[:-1, 1:]
    uu, uv, vv = (uniform_filter(t, n-1) for t in (u*u, u*v, v*v))
    good = var >= .01**2
    good[:-1, :-1] &= uu*vv - uv*uv > .02*(uu + vv)**2
    return a, mean, np.sqrt(np.maximum(var, 0)), good


def _search(ref, other, r, m):
    """Stream shifts, keeping the best score, its neighbours and distant rival."""
    a, ma, sa, ga = ref
    b, mb, sb, gb = other
    w = a.shape[1]
    margin = r + m
    center = np.s_[r:-r, margin:-margin]
    best = np.full(a[center].shape, -np.inf)
    rival = before = after = prev = prefix = best
    shift = np.zeros_like(best)
    for k in range(-m, m+1):
        target = np.s_[r:-r, margin+k:w-margin+k]
        cross = uniform_filter(a[:, m:w-m] * b[:, m+k:w-m+k], 2*r+1)
        cov = cross[r:-r, r:-r] - ma[center]*mb[target]
        score = np.full_like(best, -np.inf)
        np.divide(cov, sa[center]*sb[target], out=score, where=ga[center] & gb[target])
        win = score > best
        # On replacement, prefix is the best through k-2. Otherwise k
        # competes only if it isn't adjacent to the current winner.
        rival = np.where(win, prefix, np.where(k > shift+1, np.maximum(rival, score), rival))
        before = np.where(win, prev, before)
        after = np.where(k == shift+1, score, after)
        shift = np.where(win, k, shift)
        prefix, best, prev = best, np.maximum(best, score), score

    ok = ((best >= .8) & (np.abs(shift) < m) & np.isfinite(before) & np.isfinite(after)
          & (best > rival + .05))
    y, x = np.nonzero(ok)
    lo, hi = before[y, x], after[y, x]
    curvature = 2*best[y, x] - lo - hi
    ok[y, x] = curvature > .01
    shift[y, x] += .5*(hi-lo)/np.maximum(curvature, .01)
    disparity = np.full(a.shape, np.nan)
    disparity[center] = np.where(ok, shift, np.nan)
    scores = np.full(a.shape, np.nan)
    scores[center] = np.where(np.isfinite(best), np.minimum(best, 1), np.nan)
    return disparity, scores


def match(left, right, *, radius=8, max_shift=12):
    """Return x_right - x_left in left pixels, validity and best integer ZNCC.

    Invalid disparity and unavailable score are NaN. Search endpoints are
    tested for ambiguity but not accepted as subpixel peaks.
    """
    for n in (radius, max_shift):
        if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1:
            raise ValueError('radius and max_shift must be positive integers')
    r, m = int(radius), int(max_shift)
    a, b = _image(left), _image(right)
    if a.shape != b.shape:
        raise ValueError('image shapes must match')
    h, w = a.shape
    if h <= 2*r or w <= 2*(r+m):
        empty = np.full(a.shape, np.nan)
        return Match(empty, np.zeros(a.shape, bool), empty.copy())
    left_f, right_f = _features(a, r), _features(b, r)
    d, score = _search(left_f, right_f, r, m)
    reverse, _ = _search(right_f, left_f, r, m)
    y, x = np.nonzero(np.isfinite(d))
    back = reverse[y, x + np.rint(d[y, x]).astype(int)]
    valid = np.zeros(a.shape, bool)
    valid[y, x] = np.abs(d[y, x] + back) <= .5
    d[~valid] = np.nan
    return Match(d, valid, score)
