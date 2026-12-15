"""Unit and optical-bench verification tests for Compass VI (`quartet.compass06`)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from hologram import bulk, trellis_channel as tc
from quartet import compass06 as c6
from tools.burn.bd_burn import check_image_file


def test_bench_ray_matching_keeps_portrait_and_south_rgb_100pct_legal():
    bench = c6.Bench()
    # 12 o'clock portrait + diagnostic box
    xp, yp = np.meshgrid(np.linspace(-16.0, 16.0, 65), np.linspace(24.8, 55.6, 63))
    dt_l, dt_r, _ = bench.tangential_deltas(xp, yp)
    t_l = (bench.stereo_wave_um / dt_l) / tc.T_UM
    t_r = (bench.stereo_wave_um / dt_r) / tc.T_UM
    assert float(t_l.min()) >= 6.5 and float(t_l.max()) <= 15.95
    assert float(t_r.min()) >= 6.5 and float(t_r.max()) <= 15.95
    # Ensure cross-eye wavelengths stay outside visible green/gold core (< 432 nm or > 700 nm)
    lam_l_in_r = (bench.stereo_wave_um / dt_l) * dt_r * 1000.0
    lam_r_in_l = (bench.stereo_wave_um / dt_r) * dt_l * 1000.0
    assert float(lam_l_in_r.max()) < 432.0
    assert float(lam_r_in_l.min()) > 700.0

    # 6 o'clock RGB medallion + lettering box (simultaneous under same stationary lamp)
    xs, ys = np.meshgrid(np.linspace(-20.0, 20.0, 41), np.linspace(-53.5, -27.5, 27))
    _, _, dt_mid = bench.tangential_deltas(xs, ys)
    for cname, wl in c6.SOUTH_PRIMARIES_UM.items():
        t_c = (wl / dt_mid) / tc.T_UM
        assert float(t_c.min()) >= 6.5 and float(t_c.max()) <= 15.95, f"{cname} out of native-pit bounds"


def test_compass06_grid_roles_reciprocal_diagnostics_and_rgb_swatches():
    bench = c6.Bench()
    built = c6.build_compass06_grid(grid_n=800, bench=bench)
    grid = built["grid_rgba"]
    roles = built["roles"]

    # Every defined role must be populated
    for role_id in (
        c6.ROLE_DARK,
        c6.ROLE_PORTRAIT,
        c6.ROLE_STAR_L,
        c6.ROLE_STAR_R,
        c6.ROLE_GEM_NEAR,
        c6.ROLE_GEM_FAR,
        c6.ROLE_BEZEL,
        c6.ROLE_SOUTH_RGB,
        c6.ROLE_SWATCH,
        c6.ROLE_FRAME,
    ):
        assert built["role_counts"][role_id] > 0, f"Role {role_id} is empty"

    ph_l, rgb_l = c6.simulate_disc_view_rgb(grid, bench.eye_left_mm, bench.lamp_mm)
    ph_r, rgb_r = c6.simulate_disc_view_rgb(grid, bench.eye_right_mm, bench.lamp_mm)
    ph_m, rgb_m = c6.simulate_disc_view_rgb(grid, bench.eye_mid_mm, bench.lamp_mm)

    # 1. Reciprocal eye-exclusive diagnostic stars (> 30:1 photopic isolation)
    star_l_mask = roles == c6.ROLE_STAR_L
    star_r_mask = roles == c6.ROLE_STAR_R
    assert float(ph_l[star_l_mask].mean()) / max(1e-9, float(ph_r[star_l_mask].mean())) > 30.0
    assert float(ph_r[star_r_mask].mean()) / max(1e-9, float(ph_l[star_r_mask].mean())) > 30.0

    # 2. Opposite binocular shifts on floating depth gems vs stationary diamond bezels
    scale = 800 / 120.0
    xs = -60.0 + (np.arange(800, dtype=np.float64) + 0.5) / scale
    xx = np.broadcast_to(xs, (800, 800))

    near_mask = roles == c6.ROLE_GEM_NEAR
    far_mask = roles == c6.ROLE_GEM_FAR
    near_xl = float((xx[near_mask] * ph_l[near_mask]).sum() / ph_l[near_mask].sum())
    near_xr = float((xx[near_mask] * ph_r[near_mask]).sum() / ph_r[near_mask].sum())
    far_xl = float((xx[far_mask] * ph_l[far_mask]).sum() / ph_l[far_mask].sum())
    far_xr = float((xx[far_mask] * ph_r[far_mask]).sum() / ph_r[far_mask].sum())
    assert (near_xl - near_xr) > 0.85  # crossed positive near shift
    assert (far_xl - far_xr) < -0.85   # uncrossed negative far shift

    # 3. 6 o'clock unwarped calibration swatches: 6.0T dark vs 9.0T blue vs 14.8T crimson
    ys = 60.0 - (np.arange(800, dtype=np.float64) + 0.5) / scale
    xx_full, yy_full = np.meshgrid(xs, ys)
    sw_6 = (np.abs(xx_full - (-16.4)) <= 1.3) & (np.abs(yy_full - (-30.0)) <= 0.85)
    sw_9 = (np.abs(xx_full - (-16.4)) <= 1.3) & (np.abs(yy_full - (-34.2)) <= 0.85)
    sw_14 = (np.abs(xx_full - (+16.4)) <= 1.3) & (np.abs(yy_full - (-38.4)) <= 0.85)

    assert float(ph_m[sw_9].mean()) / max(1e-9, float(ph_m[sw_6].mean())) > 200.0
    rgb_9 = rgb_m[sw_9].mean(axis=0)
    rgb_14 = rgb_m[sw_14].mean(axis=0)
    assert rgb_9[2] > rgb_9[0] * 3.0   # 9.0T is strongly blue-dominant
    assert rgb_14[0] > rgb_14[2] * 3.0  # 14.8T is strongly red-dominant


def test_mixed_batch_master_build_resume_and_burn_validator(tmp_path: Path):
    fit_data = {
        "fit": {
            "u": 321953.09774963674,
            "v": 4.291508925283614,
            "bit_nm_assumed": 74.5,
        }
    }
    fit_path = tmp_path / "fit.json"
    fit_path.write_text(json.dumps(fit_data), encoding="utf-8")

    built = c6.build_compass06_grid(grid_n=400)
    grid = built["grid_rgba"]

    # Pick 6 RUBs crossing 12 o'clock portrait around r = 40.5 mm (RUB ~ 145987..145992)
    out_dir = tmp_path / "master"
    res = c6.build_master(
        fit_path,
        grid,
        out_dir,
        first_rub=145987,
        rub_count=6,
        chunk_rubs=3,
        threads=3,
        verify_fit_sha=False,
    )
    assert res["bytes"] == 6 * bulk.SIZE
    assert res["chunks"] == 2
    assert res["active_rubs"] >= 1

    sha_path = tmp_path / "master.sha256"
    sha_path.write_text(f"{res['sha256']}  user.bin\n", encoding="utf-8")
    chk = check_image_file(out_dir / "user.bin", sha256_path=sha_path, expected_sectors=6 * 32, verify_hash=True)
    assert chk["ok"] is True

    # Audit every synthesized RUB (including mixed L/R/dark portrait RUBs) across all 16 drive variants
    raw = (out_dir / "user.bin").read_bytes()
    for i in range(6):
        cluster = raw[i * bulk.SIZE : (i + 1) * bulk.SIZE]
        psn = bulk.BASE + (145987 + i) * 32
        rep = tc.analyze_cluster(cluster, psn)
        assert rep["rll_valid"] is True
        assert rep["max_end_pre_diffs"] == 0
        assert rep["max_peak_sumsq_diffs"] / rep["total_checked_bits"] < 0.005

    # Verify resume from existing parts produces identical SHA-256
    import shutil
    shutil.rmtree(out_dir)
    res2 = c6.build_master(
        fit_path,
        grid,
        out_dir,
        first_rub=145987,
        rub_count=6,
        chunk_rubs=3,
        threads=2,
        verify_fit_sha=False,
    )
    assert res2["resumed"] == 2
    assert res2["sha256"] == res["sha256"]


def test_grid_validation_rejects_overflow_weights():
    bad = np.zeros((400, 400, 4), dtype=np.uint8)
    bad[10, 10, 0] = 200
    bad[10, 10, 1] = 100
    with pytest.raises(ValueError, match="w_a \\+ w_b"):
        tc.validate_grid_rgba(bad, 400)
