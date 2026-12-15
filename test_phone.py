"""Offline checks; historical input checks run separately via python -m quartet.phone."""

import numpy as np
import pytest

from hologram import optics
from quartet import compass, compass_replay, phone


def test_first_order_and_motion():
    z, t = phone.solve()
    assert z == pytest.approx(181.75, abs=0.1)
    assert 7.9 < t < 8.1
    for e, axis in phone.AXES.items():
        p = np.array([40, 20])
        a, b = phone.Phone(z=z, travel=t, baseline=(9, -6)).pair(e)
        np.testing.assert_allclose(np.subtract(b, a), [9, -6, 0])
        np.testing.assert_allclose(np.mean([a, b], axis=0), [*(np.array(axis) * t), z])
        np.testing.assert_allclose(
            (np.array(a[:2]) + b[:2] - 2 * p) / z,
            -p / optics.Model().height + (np.array(compass.EYES[e]) - p) / compass.D,
        )


def test_exact_center_match_is_radius_dependent():
    for r in (29.5, 41, 52.5):
        z = phone.matched_height(r)
        point, offsets = np.array([r, 0]), np.zeros((1, 6))
        np.testing.assert_allclose(
            phone.directions(point, (0, 0, z), (0, 0, z), offsets),
            phone.directions(
                point, (0, 0, optics.Model().height), (0, 0, compass.D), offsets
            ),
        )
    assert phone.Phone().z == 187
    assert phone.matched_height(52.5) - phone.matched_height(29.5) > 6


def test_reciprocity_and_normal_symmetry():
    p = np.array([34.0, 19.0])
    offsets, _ = compass_replay.rays(optics.Model())
    a, b = phone.Phone(error=(-1, 2)).pair("D")
    np.testing.assert_array_equal(
        phone.directions(p, a, b, offsets),
        phone.directions(p, b, a, np.roll(offsets, 3, axis=1)),
    )
    zero = np.zeros((1, 6))
    # Endpoints straddling the tile give specular q=0, not a carrier.
    np.testing.assert_allclose(
        phone.directions(p, [30, 18, 187], [38, 20, 187], zero), 0
    )
    r = np.linalg.norm(p)
    np.testing.assert_allclose(
        phone.directions(p, [0, 0, 187], [0, 0, 187], zero),
        [[0, -2 * r / np.hypot(187, r)]],
        atol=1e-15,
    )


def test_original_convention():
    m = optics.Model()
    p = np.array([38.0, -6.0])
    offsets, _ = compass_replay.rays(m)
    for xy in compass.EYES.values():
        eye = np.array([*xy, compass.D])
        np.testing.assert_allclose(
            phone.directions(p, (0, 0, m.height), eye, offsets),
            optics.directions(p, eye[None], m, offsets)[0],
        )


def test_mix_per_ray_not_product_of_means():
    freq = np.array([[0.0, 1.0], [1 / (2 * np.pi), 0.0]])
    powers = np.array([[10.0, 1.0], [4.0, 2.0]])
    np.testing.assert_allclose(
        phone.integrate(freq, powers), [7.0, 6 + np.exp(-1), 1.5, 10.0]
    )


def test_screen_rejects_cross_leak_and_dim_strokes():
    means = {
        panel + ":" + s: dict.fromkeys(phone.AXES, 1e-6)
        for panel in ("LR", "UD")
        for s in (*panel, "-", panel)
    }
    for panel in ("LR", "UD"):
        for s in panel:
            means[panel + ":" + s][s] = 2e-4
    for ring in ("inner", "outer"):
        means[ring + " G"] = {"C": 1e-3, "L": 1e-3, "R": 1e-3, "U": 1e-6, "D": 1e-6}
        means[ring + " S"] = dict.fromkeys(phone.AXES, 1e-6)
    assert phone.screen(means, "coherent")["passed"]
    means["LR:R"]["D"] = 3e-5
    means["UD:D"]["D"] = 6e-5
    means["outer G"]["U"] = 2e-4
    result = phone.screen(means, "coherent")
    assert not result["passed"]
    assert not result["strokes"]["R"]["passed"]
    assert not result["strokes"]["D"]["passed"]
    assert not result["coupons"]["outer"]["passed"]
    assert phone.screen(means, "sigma1")["passed"]
