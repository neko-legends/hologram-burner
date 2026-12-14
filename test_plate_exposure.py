import json
from argparse import Namespace
from dataclasses import replace

import numpy as np
import pytest
from PIL import Image

from hologram import optics
from quartet.plate import EYES, STRIP, TRAIN, VIEW, Grid, prepare, response, solve
from quartet.plate_check import replay, stored_mask
from quartet.plate_field import CENTERS, plan, summarize

GRID = Grid(24 / 0.0000745, 0.320 / 0.0745, 74.5)


@pytest.mark.parametrize("value", [0, -0.1, 1.001, np.nan, np.inf, -np.inf])
def test_invalid_exposure(value):
    with pytest.raises(ValueError, match="exposure"):
        replace(GRID, exposure=value)


def test_fit_and_replay_units():
    assert GRID.exposure == 1
    b, j = 83, 0
    points, cells, quadrants = GRID.positions(b)
    point = points[j]
    reference = response(GRID, b // STRIP * STRIP, cells[j])
    target = np.linspace(0.25, 0.9, len(EYES))
    original = target.copy()

    def fitted(grid, light):
        return solve(grid, b, j, point, quadrants[j], light, reference)

    mask, scale = fitted(replace(GRID, exposure=0.5), target)
    np.testing.assert_array_equal(target, original)
    expected, original_scale = fitted(GRID, original / 2)
    np.testing.assert_array_equal(mask, expected)
    assert scale == original_scale == reference[1]
    assert np.any(mask != fitted(GRID, original)[0])
    np.testing.assert_array_equal(stored_mask(mask, GRID), mask)
    viewers = VIEW[~TRAIN][:3]
    model = GRID.model(b)
    freq, weights = optics.quadrature(point, viewers, model)
    power = optics.power(mask, np.linalg.norm(point), freq, model) @ weights
    assert np.all(power > 0)
    np.testing.assert_allclose(
        replay(mask, point, model, scale, 0.5, viewers), 2 * power / scale
    )


@pytest.mark.parametrize("check", [False, True])
def test_exposure_resume(tmp_path, check):
    for name, mode in [("color", "RGB"), ("depth", "L"), ("normal", "RGB")]:
        Image.new(mode, (1920, 1920)).save(tmp_path / f"{name}.png")
    fit = tmp_path / "fit.json"
    fit.write_text(
        json.dumps({"fit": {"u": GRID.u, "v": GRID.v, "bit_nm_assumed": GRID.bit_nm}})
    )
    args = Namespace(
        fit=fit,
        maps=tmp_path,
        out=tmp_path / "out",
        seed=123,
        hand=-1,
        sectors=GRID.sectors,
        exposure=0.5,
        jobs=1,
        check=check,
        paired=False,
        full=False,
        bands=None if check else (83, 1),
    )
    prepare(args)
    assert prepare(args)[2]["exposure"] == 0.5
    args.exposure = 1.0
    with pytest.raises(ValueError, match="provenance"):
        prepare(args)


def test_paired_protocol():
    protocol = plan(GRID)
    assert protocol == plan(GRID)
    assert protocol["exposures"] == {"full": 1, "half": 0.5}
    assert protocol["rays"] == 128
    held = protocol["held"]
    assert len(set(held)) == len(held) == 64 and not TRAIN[held].any()
    sites = protocol["locations"]
    assert len(sites) == 64 + 4 + 3 + 8
    for name, signs in CENTERS.items():
        xy = np.array([site["requested"] for site in sites if site["group"] == name])
        cells = np.floor((xy - np.array(signs) * 41.08 / np.sqrt(2) + 8) / 4)
        np.testing.assert_array_equal(cells, np.indices((4, 4)).reshape(2, -1).T)
    # Keep exact flats and a single badly reconstructed tile in each pooled RMS.
    rows = [
        dict(site, rmse={"flat": 0, "full": 1, "half": int(i % 16 == 0)})
        for i, site in enumerate(sites)
    ]
    for result in summarize(rows).values():
        assert result == {"flat": 0, "full": 1, "half": 0.25}
