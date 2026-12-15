"""Unit and channel-fidelity tests for `hologram.trellis_channel`."""
from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess

import numpy as np
import pytest

from hologram import bulk, trellis_channel as tc

DOTNET = Path("/home/jun/.dotnet/dotnet")
PROBE_DLL = Path("/mnt/scratch/kai-print-1214/cage/bin/Release/net8.0/Probe.dll")


def _exact_arc_t(u: float, v: float, q: float) -> float:
    tau = float(bulk.TAU)
    g = v / tau
    r = u + v * q
    a = math.hypot(u, g)
    b = math.hypot(r, g)
    return 0.5 * (tau * q * (b + u * (r + u) / (a + b)) + g * (math.asinh(r / g) - math.asinh(u / g)))


def test_spiral_kinematics_matches_exact_plate_primitive():
    spec = tc.SpiralSpec(u=321953.09774963674, v=4.291508925283614, bit_nm=74.5, handedness=-1)
    t_mm = spec.bit_nm * 1e-6

    for q_true in (0.0, 0.25, 125.75, 51653.75, 105123.125):
        s_cb = _exact_arc_t(spec.u, spec.v, q_true)
        x_mm, y_mm, q_est = spec.xy_of_bit(s_cb)
        assert abs(q_est - q_true) < 1e-10
        r_true = (spec.u + spec.v * q_true) * t_mm
        ang_true = -2.0 * math.pi * (q_true - math.floor(q_true))
        assert abs(x_mm - r_true * math.cos(ang_true)) < 1e-7
        assert abs(y_mm - r_true * math.sin(ang_true)) < 1e-7

    # Fractional turn 0.75 with clockwise handedness = -1 must land cleanly at 12 o'clock (+y, x = 0)
    s_north = _exact_arc_t(spec.u, spec.v, 51653.75)
    xn, yn, _ = spec.xy_of_bit(s_north)
    assert abs(xn) < 1e-6 and yn > 40.0

    # Fractional turn 0.25 with clockwise handedness = -1 must land cleanly at 6 o'clock (-y, x = 0)
    s_south = _exact_arc_t(spec.u, spec.v, 51653.25)
    xs, ys, _ = spec.xy_of_bit(s_south)
    assert abs(xs) < 1e-6 and ys < -40.0


def test_ladder_quantization_monotonic_and_bounded():
    ladder = tc.ladder_periods_um()
    assert ladder.shape == (tc.LADDER_STEPS,)
    assert abs(ladder[0] - tc.DARK_PERIOD_UM) < 1e-12
    assert abs(ladder[-1] - tc.MAX_PERIOD_UM) < 1e-12
    ratios = ladder[1:] / ladder[:-1]
    assert np.all(ratios > 1.0) and np.all(ratios < 1.022)

    samples = np.linspace(tc.DARK_PERIOD_UM, tc.MAX_PERIOD_UM, 500)
    q = tc.quantize_period_um(samples)
    assert q[0] == 0 and q[-1] == tc.LADDER_STEPS - 1
    assert np.all(np.diff(q) >= 0)
    rel_err = np.abs(ladder[q] - samples) / samples
    assert float(rel_err.max()) < 0.011


@pytest.mark.parametrize(
    ("period_t", "psn"),
    [
        (6.00, 0x100000),
        (9.56, 0x100020),
        (11.50, 0x100400),
        (12.49, 0x123440),
        (14.80, 0x200000),
    ],
)
def test_active_dc_lock_across_16_drive_variants_and_fourier_efficiency(period_t: float, psn: int):
    period_um = period_t * tc.T_UM
    user = tc.synthesize_uniform_cluster(psn, period_um, phase_diverse=False)
    assert len(user) == bulk.SIZE

    rep = tc.analyze_cluster(user, psn, target_period_um=period_um)
    assert rep["rll_valid"] is True
    assert rep["max_end_pre_diffs"] == 0
    assert rep["max_peak_sumsq_diffs"] / rep["total_checked_bits"] < 0.005
    assert rep["fourier_eff"] >= 0.88


def test_physical_nrzi_alignment_and_white_light_eye_isolation():
    p_left = 9.56 * tc.T_UM
    p_right = 12.49 * tc.T_UM
    psn0 = 0x100000

    # Verify physical NRZI ordering puts frame 0 at exact offset 2760 (after Run-In)
    user0 = tc.synthesize_uniform_cluster(psn0, p_left, phase_diverse=False)
    rows0 = tc.ecc_cluster(user0, psn0)
    trans0 = tc.modulate_cluster_transitions(rows0, strategy_code=0)
    phys0 = tc.modulate_physical_nrzi(user0, psn0, strategy_code=0)
    assert phys0.shape == (bulk.UNIT,)
    assert set(np.unique(phys0)).issubset({-1, 1})

    # Reconstruct transitions inside frames 0..495 from physical NRZI levels
    frame_lv = phys0[2760 : 2760 + 496 * 1932]
    prev_lv = phys0[2759 : 2759 + 496 * 1932]
    reconstructed_trans = (frame_lv != prev_lv).astype(np.uint8)
    assert np.array_equal(reconstructed_trans, trans0[: 496 * 1932])

    # White-light 2D replay across 32 phase-diverse tracks: L-only vs R-only vs 6.00T Dark
    n_trk = 32
    sl = slice(2760 + 1932, 2760 + 1932 + 2048)
    patch_l = np.stack(
        [
            tc.modulate_physical_nrzi(
                tc.synthesize_uniform_cluster(psn0 + t * 32, p_left, phase_diverse=True), psn0 + t * 32
            )[sl]
            for t in range(n_trk)
        ]
    )
    patch_r = np.stack(
        [
            tc.modulate_physical_nrzi(
                tc.synthesize_uniform_cluster(psn0 + t * 32, p_right, phase_diverse=True), psn0 + t * 32
            )[sl]
            for t in range(n_trk)
        ]
    )
    patch_d = np.stack(
        [
            tc.modulate_physical_nrzi(
                tc.synthesize_uniform_cluster(psn0 + t * 32, tc.DARK_PERIOD_UM, phase_diverse=False), psn0 + t * 32
            )[sl]
            for t in range(n_trk)
        ]
    )

    dt_l = 0.550 / p_left
    dt_r = 0.550 / p_right
    ll, _ = tc.replay_nrzi_patch(patch_l, dt_l)
    lr, _ = tc.replay_nrzi_patch(patch_l, dt_r)
    rr, _ = tc.replay_nrzi_patch(patch_r, dt_r)
    rl, _ = tc.replay_nrzi_patch(patch_r, dt_l)
    dl, _ = tc.replay_nrzi_patch(patch_d, dt_l)

    assert ll / max(1e-12, lr) > 30.0
    assert rr / max(1e-12, rl) > 30.0
    assert ll / max(1e-12, dl) > 250.0


@pytest.mark.skipif(not (DOTNET.is_file() and PROBE_DLL.is_file()), reason="Independent .NET Probe.dll not present")
def test_independent_dotnet_probe_bit_exact_parity():
    from hologram import channel, coding, master_verify, spectrum

    cmd = [str(DOTNET), str(PROBE_DLL)]
    psn = 0x100000
    user = tc.synthesize_uniform_cluster(psn, 10.20 * tc.T_UM, phase_diverse=True)
    c_rows = tc.ecc_cluster(user, psn)
    c_cbs = tc.modulate_cluster_transitions(c_rows, strategy_code=0)

    # Independent .NET Probe.dll checks EDC, RS(248,216) LDC, RS(62,30) BIS, DC insert, and 17PP RLL(1,7)
    (stream, bis), signals, _ = spectrum.encode(cmd, psn, user)
    words = master_verify.probe_words(cmd, psn, user)
    assert not coding.syndromes(words).any()

    # Reconstruct 496 x 155 ECC cluster from Probe.dll's LDC + BIS and verify bit-for-bit equality
    raw_ldc = np.frombuffer(subprocess.check_output([*cmd, str(psn)], input=user), dtype=np.uint8).reshape(496, 152)
    net_rows = np.empty((496, 155), dtype=np.uint8)
    net_rows[:, channel.LDC] = raw_ldc
    net_rows[:, [38, 77, 116]] = bis.reshape(496, 3)
    assert np.array_equal(c_rows, net_rows)

    # On active-DC-locked design frames 1..430 (minus final 12 lookahead cbs), C and .NET transitions match 100%
    net_trans = signals[0]
    sl = slice(1932, 431 * 1932 - 12)
    assert np.array_equal(c_cbs[sl], net_trans[sl])
