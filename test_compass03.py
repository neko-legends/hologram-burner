"""Unit tests for Compass 03 cage-free 4-quadrant Plate v1 design."""
import math

import numpy as np
import pytest

from quartet import compass as c
from quartet import compass03 as c3
from quartet import compass_replay as replay
from quartet import plate

G = plate.Grid(321953.09774963674, 4.291508925283614, 74.5, handedness=-1, seed=123)


def _nearest(x: float, y: float):
    b = min(range(G.count), key=lambda i: abs(G.radius(i) - math.hypot(x, y)))
    pts = G.positions(b)[0]
    j = int(np.argmin(np.linalg.norm(pts - [x, y], axis=1)))
    return b, j, pts[j]


def test_quarter_indices_and_panels():
    # Each quarter k=0..3 has k+1 index pips at local +41 deg
    for k in range(4):
        rot = np.linalg.matrix_power(np.array([[0, -1], [1, 0]]), k)
        a = math.radians(41)
        pips = sum(
            c3.layout(*(rot @ (np.array([math.cos(a), math.sin(a)]) * r)))[1] == "index"
            for r in (34.0, 38.0, 42.0, 46.0)
        )
        assert pips == k + 1

    # Verify each quarter's hero panels exist inside [32.5, 49.5] mm
    assert c3.layout(36.0, 19.0)[:2] == (0, "LR")
    assert c3.layout(36.0, -19.0)[:2] == (0, "aCb")
    assert c3.layout(-19.0, 36.0)[:2] == (1, "wide_LR")
    assert c3.layout(19.0, 36.0)[:2] == (1, "s4cube")
    assert c3.layout(-41.0, 0.0)[:2] == (2, "q3_3d")
    assert c3.layout(0.0, -41.0)[:2] == (3, "chibi4")


def test_exact_50_duty_and_zero_static_texture_cue():
    chibi = c3.Chibi4View(None, res=64)
    # Sample blank & stroke tiles across Q1 (LR, aCb), Q2 (wide_LR, s4cube), Q3 (q3_3d), Q4 (chibi4)
    sample_pts = [
        (36.0, 19.0), (34.0, 15.5),  # Q1 LR
        (36.0, -19.0), (35.5, -18.5),  # Q1 aCb
        (-19.0, 36.0), (-15.5, 34.0),  # Q2 wide_LR
        (19.0, 36.0), (18.5, 35.5),    # Q2 s4cube
        (-41.0, 6.2), (-41.0, -5.8), (-41.0, 0.0),  # Q3 star, cube, blank
        (0.0, -41.0), (4.0, -41.0), (-4.0, -41.0),  # Q4 chibi lit & dark
    ]
    t1_vals = []
    for x, y in sample_pts:
        b, j, pt = _nearest(x, y)
        packed = c3.tile(G, b, j, pt, chibi)
        assert packed.shape == (576, 68) and packed.dtype == np.uint8
        assert not (packed[:, -1] & 127).any()
        bits = np.unpackbits(packed, axis=1, count=537).reshape(4, 144, 537)
        # Every single subaperture in every holographic panel MUST have exact 50% duty!
        assert np.all(bits.sum((1, 2)) == 38664), f"Duty mismatch at ({x},{y})"
        t1 = float((bits[:, :, 1:] != bits[:, :, :-1]).mean())
        t1_vals.append(t1)
    # No tile uses random 50% noise (which would have t1 ~ 0.50); all are smooth gratings (t1 < 0.16)
    assert max(t1_vals) < 0.16, f"Unexpected noise-like t1: {t1_vals}"


def test_q1_and_q2_signed_diffraction_and_wide_fan():
    # Verify Q1 LR L-only tile directs peak to L and rejects R & blank
    b, j, pt = _nearest(35.0, 15.4)
    assert c3.layout(*pt) == (0, "LR", "L")
    m = G.model(b)
    packed_L = c3.tile(G, b, j, pt)
    f_L = c.carrier(pt, "L", m)
    f_R = c.carrier(pt, "R", m)
    p_L, p_R, p_mirror = replay.power(
        packed_L, G.radius(b), m, np.array([f_L, f_R, [-f_L[0], f_L[1]]])
    )[:, 0]
    assert p_L == pytest.approx(1.0 / math.pi**2, abs=0.002)
    assert p_R < p_L / 500
    assert p_mirror < p_L / 500

    # Verify Q1 blank tile rejects BOTH L and R at 556 nm (f_r_off in {0, 1/(2p)})
    # Find a blank tile inside Q1 LR box
    pts = G.positions(b)[0]
    blanks = [jj for jj, xy in enumerate(pts) if c3.layout(*xy) == (0, "LR", "")]
    assert blanks
    jb = blanks[0]
    packed_B = c3.tile(G, b, jb, pts[jb])
    pb_L, pb_R = replay.power(
        packed_B, G.radius(b), m, np.array([c.carrier(pts[jb], "L", m), c.carrier(pts[jb], "R", m)])
    )[:, 0]
    assert pb_L < p_L / 500 and pb_R < p_L / 500

    # Verify Q2 wide_LR hits all 4 vertical fan stops Ey in {-15, -5, +5, +15} mm
    b2, j2, pt2 = _nearest(-15.4, 35.0)
    assert c3.layout(*pt2) == (1, "wide_LR", "L")
    m2 = G.model(b2)
    packed_W = c3.tile(G, b2, j2, pt2)
    fan_freqs = np.array([c3._carrier_xy(pt2, 1, c.EYES["L"][0], dy, m2) for dy in c3.WIDE_FAN])
    pw = replay.power(packed_W, G.radius(b2), m2, fan_freqs)[:, 0]
    # Each of the 4 fan stops gets 1 of 4 apertures (~0.25 / pi^2 ~ 0.0253)
    assert np.all(pw > 0.022) and np.all(pw < 0.030)
