import math
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from hologram import optics
from hologram.channel import Spiral
from hologram.scene import project
from quartet import plate_art
from quartet.plate import EYES, PERM, Grid, pack, publish, resume, sha

# Synthetic constant pitch, not calibrated.
GRID = Grid(24 / 0.0000745, 0.320 / 0.0745, 74.5)


def test_periodic_coordinates():
    g = GRID
    assert g.radius(-0.5) <= 26 < g.radius(0)
    assert g.radius(g.count - 1) < 56 <= g.radius(g.count - 0.5)
    last = g.start
    for b in range(g.count):
        points, cells, quadrants = g.positions(b)
        assert g.turn(b) == last
        last += g.tracks
        n = len(points)
        assert n == round(math.tau * g.radius(b) / (537 * 5 * g.T))
        assert g.model(b).step * 537 * n == pytest.approx(math.tau * g.radius(b) * 1000)
        np.testing.assert_allclose(np.linalg.norm(points, axis=1), g.radius(b))
        phase = (-np.arctan2(points[:, 1], points[:, 0]) / math.tau) % 1
        np.testing.assert_allclose(phase, (np.arange(n) + 0.5) / n)
        assert cells[0] == cells[-1] == quadrants[0] == quadrants[-1] == 0
    for i, perm in enumerate(PERM):
        np.testing.assert_allclose(
            EYES[perm, :2], EYES[:, :2], atol=2e-13
        ) if i == 0 else None
        xy = EYES[:, :2]
        for _ in range(i):
            xy = xy[:, ::-1] * [1, -1]
        np.testing.assert_allclose(EYES[perm, :2], xy, atol=2e-13)


def test_arc_and_source_phase():
    g = GRID
    spiral = Spiral(g.u * g.T, g.v * g.T * 1000, g.T * 1000)
    errors = []
    for b in (0, 80, g.count - 1):
        n = g.tiles(b)
        for track in (0, 287, 575):
            q = g.turn(b) + track + np.arange(n + 1) / n
            exact = spiral.length((g.u + g.v * q) * g.T)
            # Actual edge-to-edge arcs vs the design's constant mid-band width.
            errors.extend(abs(np.diff(exact) * 1000 - g.model(b).step * g.samples))
            assert exact[-1] == spiral.length(
                (g.u + g.v * (g.turn(b) + track + 1)) * g.T
            )
            rub = math.ceil(exact[0] / spiral.block)
            bits = np.array([0, 24, 25, 69, 70, 1239])
            arcs = (
                962136 * rub
                + 2760
                + 1932 * 495
                + 30
                + 1.5 * (bits + [0, 0, 1, 1, 2, 27] + 0.5)
            ) * g.T
            np.testing.assert_allclose(
                arcs,
                spiral.block * rub + spiral.source_arcs(495)[bits],
                rtol=0,
                atol=1e-8,
            )
            for s in arcs:
                x, y = spiral.point(s)
                turns = (math.hypot(x, y) / g.T - g.u) / g.v
                assert abs(turns - (g.turn(b) + track)) < 1
                assert math.atan2(-y, x) == pytest.approx(
                    math.remainder(-turns * math.tau, math.tau), abs=1e-8
                )
    print("maximum tile arc difference (um)", max(errors))
    assert 0 < max(errors) < 0.72


@pytest.mark.parametrize("hand", [-1, 1])
def test_phase_orientation_and_packing(hand):
    m = GRID.model(82)
    radius = GRID.radius(82)
    carrier = np.array([[0.164, -0.76]])
    mask = optics.synthesize(radius, carrier, np.ones(1), m, np.random.default_rng(29))
    stored = pack(mask, hand)
    assert (
        stored.shape == (576, 68)
        and stored.dtype == np.uint8
        and stored.flags.c_contiguous
    )
    assert not (stored[:, -1] & 127).any()
    data = np.unpackbits(stored, axis=1, count=m.samples)
    np.testing.assert_array_equal(data, mask.reshape(576, 537)[:, ::hand])
    u, sag = optics.arc(radius, m)
    v = (np.arange(144) - 72) * m.pitch

    # Check peak on the stored q axis with the physical tangent sign, not just roundtrip.
    def amplitude(sign):
        arg = 0.164 * u * sign - 0.76 * (v[:, None] + sag)
        return abs(np.mean((data[:144] - 0.5) * np.exp(-2j * np.pi * arg)))

    assert amplitude(hand) > 0.31
    assert amplitude(-hand) < 0.005


def test_overlay_and_splat(tmp_path):
    color = Image.new("RGBA", (1920, 1920))
    ImageDraw.Draw(color).rectangle((450, 430, 520, 530), fill=(255, 125, 90, 255))
    color.save(tmp_path / "color.png")
    Image.new("RGB", color.size, (128, 128, 255)).save(tmp_path / "normal.png")
    Image.new("L", color.size, 120).save(tmp_path / "depth.png")
    scene, preview, marks = plate_art.compose(tmp_path)
    assert preview.getpixel((480, 480)) == (255, 125, 90)
    assert Counter(m["kind"] for m in marks) == {
        "rim": 2,
        "star": 4,
        "reference": 8,
        "north": 2,
        "spoke": 8,
        "tick": 56,
        "bar": 32,
    }
    stars = [m for m in marks if m["kind"] == "star"]
    assert [m["z"] for m in stars] == [0, -6, -6, -6]
    assert all(m["z"] == 0 for m in marks if m["kind"] != "star")
    assert all(m["xy"][0] < 0 for m in marks if m["kind"] == "north")
    eyes = EYES[[0, 80, 156, 220, -1]]
    for m in stars:
        xy = np.array([project(m["xy"], m["z"], eye) for eye in eyes])
        np.testing.assert_allclose(
            np.ptp(xy, axis=0), np.ptp(eyes[:, :2], axis=0) * (-m["z"]) / (530 - m["z"])
        )
    points = np.array(
        [
            [-30, 30],
            [-30, 30],
            [41.4, 0],
            [0, 41.4],
            [1.2, 41.4],
            [5.35, 41.4],
            [0, -41.4],
            [0, 30.15],
        ]
    )
    expected, _ = scene.targets(points, eyes, far=8, near=0)
    np.testing.assert_array_equal(plate_art.targets(scene, points, eyes), expected.T)


def test_resume_detects_corruption(tmp_path: Path):
    path = tmp_path / "band-0000.npy"
    np.save(path, np.zeros((GRID.tiles(0), 576, 68), np.uint8))
    row = {"band": 0, "tiles": GRID.tiles(0), "sha256": sha(path)}
    publish(tmp_path / "progress.json", [row])
    assert resume(tmp_path, {"bands": 2}, GRID, 0) == [row]
    publish(tmp_path / "plate.json", {"bands": 2, "rows": [row]})
    with pytest.raises(ValueError, match="Inconsistent"):
        resume(tmp_path, {"bands": 2}, GRID, 0)
    path.write_bytes(b"truncated")
    with pytest.raises(ValueError, match="Corrupt"):
        resume(tmp_path, {"bands": 2}, GRID, 0)
